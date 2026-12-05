"""Pull live NBA and soccer data, then retrain the saved models.

Run from the backend directory:

    python -m etl.sync_live
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date

from sqlalchemy import delete
from sqlalchemy.orm import Session

from data_access import read_frame
from database import SessionLocal, init_db
from etl.nba_live import sync_nba
from etl.soccer_live import matches_target_date, normalize_match_date, sync_soccer
from ml.predictor import league_prior_soccer_projection, project_soccer_slate
from ml.train_models import ARTIFACT_DIR, load_history, print_metrics, train_all, train_nba_models, train_soccer_models
from models import Prediction, ScheduledMatchup, SoccerMatch


def refresh(sport: str = "all", session: Session | None = None) -> dict[str, object]:
    """Sync the requested sport and retrain the models that use that data."""
    if sport not in {"all", "nba", "soccer"}:
        raise ValueError("sport must be all, nba, or soccer")
    owns_session = session is None
    db = session or SessionLocal()
    payload: dict[str, object] = {"sport": sport}
    try:
        if sport in {"all", "nba"}:
            payload["nba"] = sync_nba(db)
            db.commit()
        if sport in {"all", "soccer"}:
            payload["soccer"] = sync_soccer(db)
            db.commit()
        payload["metrics"] = retrain(sport)
        if sport in {"all", "soccer"}:
            stored = store_soccer_predictions(db)
            db.commit()
            soccer_payload = payload.get("soccer")
            if isinstance(soccer_payload, dict):
                soccer_payload["predictions_stored"] = stored
    except Exception:
        db.rollback()
        raise
    finally:
        if owns_session:
            db.close()
    return payload


def retrain(sport: str) -> list[dict[str, object]]:
    """Refit the requested models on the database and clear the prediction cache."""
    from ml.predictor import _load_default_bundle

    if sport == "nba":
        player_logs, team_games, _matches = load_history()
        reports = train_nba_models(player_logs, team_games)
    elif sport == "soccer":
        _player_logs, _team_games, matches = load_history()
        reports = train_soccer_models(matches)
    else:
        reports = train_all()
    if sport != "all":
        _merge_metrics(sport, reports)
    _load_default_bundle.cache_clear()
    return [asdict(report) for report in reports]


def _merge_metrics(sport: str, reports: list[object]) -> None:
    path = ARTIFACT_DIR / "metrics.json"
    existing: list[dict[str, object]] = []
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
    kept = [row for row in existing if row.get("sport") != sport]
    payload = [*kept, *[asdict(report) for report in reports]]  # type: ignore[arg-type]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print_metrics(reports)  # type: ignore[arg-type]


def store_soccer_predictions(session: Session, today: date | None = None) -> int:
    """Write today's soccer projections, including the competition they belong to."""
    today = today or date.today()
    scheduled = read_frame(session, ScheduledMatchup)
    history = read_frame(session, SoccerMatch)
    session.execute(delete(Prediction).where(Prediction.sport == "soccer"))
    if scheduled.empty:
        session.flush()
        return 0
    scheduled = scheduled.loc[scheduled["sport"] == "soccer"].copy()
    if scheduled.empty:
        session.flush()
        return 0
    target = today.isoformat()
    days = list(scheduled["game_date"])
    kicks = list(scheduled["kickoff_time"]) if "kickoff_time" in scheduled.columns else [""] * len(days)
    visible = [matches_target_date(day, target, kick) for day, kick in zip(days, kicks, strict=True)]
    slate = scheduled.loc[visible].copy()
    if slate.empty:
        session.flush()
        return 0
    slate["game_date"] = slate["game_date"].map(normalize_match_date)
    stored = 0
    fixtures = [
        (str(row.home_team), str(row.away_team), str(row.referee or "Unlisted"), row.game_date)
        for row in slate.itertuples(index=False)
    ]
    if history.empty:
        projected_rows = [league_prior_soccer_projection() for _ in fixtures]
    else:
        try:
            projected_rows = project_soccer_slate(history, fixtures)
        except FileNotFoundError:
            projected_rows = [league_prior_soccer_projection() for _ in fixtures]
    for row, projected in zip(slate.itertuples(index=False), projected_rows, strict=False):
        if not isinstance(projected, dict):
            projected = league_prior_soccer_projection()
        predictions = projected["predictions"]
        if not isinstance(predictions, dict):
            continue
        for stat, projection in predictions.items():
            session.add(
                Prediction(
                    sport="soccer",
                    entity_name=f"{row.home_team} vs {row.away_team}",
                    stat_type=str(stat),
                    game_date=row.game_date,
                    predicted_value=float(projection.predicted_value),
                    confidence_low=float(projection.confidence_low),
                    confidence_high=float(projection.confidence_high),
                    model_version=str(projection.model_version),
                    competition=str(getattr(row, "competition", "") or ""),
                )
            )
            stored += 1
    session.flush()
    return stored


def main() -> None:
    """Sync both sports and print the holdout comparison."""
    init_db()
    result = refresh("all")
    nba = result.get("nba") or {}
    soccer = result.get("soccer") or {}
    print(
        f"NBA {nba.get('season')} via {nba.get('source', 'nba_api')}: {nba.get('player_games')} player games, "
        f"{nba.get('players')} rotation players, {nba.get('injuries')} injuries, "
        f"{nba.get('matchups')} scoreboard games."
    )
    print(
        f"Soccer via {soccer.get('provider')}: added {soccer.get('matches_added')} matches, "
        f"{soccer.get('fixtures')} fixtures on today's slate."
    )


if __name__ == "__main__":
    main()
