"""FastAPI application for NBA and soccer stat predictions."""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.orm import Session

from data_access import read_frame
from database import Base, SessionLocal, engine, get_db, init_db
from etl.competitions import COMPETITIONS, competition_group, competition_label, competition_name
from etl.live_tracker import build_nba_tracker, build_soccer_tracker, list_soccer_tracker
from etl.nba_features import compute_hit_rate, select_player_games
from etl.seed_data import player_slug
from etl.soccer_analysis import build_soccer_match_analysis
from etl.soccer_live import matches_target_date, normalize_match_date, slate_match_date, stored_date_text
from etl.sync_live import refresh
from ml.predictor import Projection, league_prior_soccer_projection, project_nba_stat, project_soccer_slate
from models import NbaGame, NbaInjury, NbaPlayerGame, ScheduledMatchup, SoccerMatch

DISCLAIMER = "Predictions are statistical estimates, not financial or betting advice."
logger = logging.getLogger(__name__)

_sync_lock = threading.Lock()
is_syncing = False
last_sync_time: str | None = None

SOCCER_LABELS = {
    "combined_shots": "Combined Total Shots",
    "combined_fouls": "Combined Total Fouls",
    "home_team_shots": "Home Team Shots",
    "away_team_shots": "Away Team Shots",
    "combined_corners": "Combined Total Corners",
    "home_team_corners": "Home Team Corners",
    "away_team_corners": "Away Team Corners",
}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Create tables on boot and fill an empty database without blocking startup."""
    import models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    init_db()
    _ensure_sqlite_upgrades()
    if _history_empty():
        start_background_sync("all")
    yield


app = FastAPI(
    title="Sports Predictor",
    description=(
        "Statistical estimates for NBA and soccer performance. "
        "Not financial or betting advice."
    ),
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    """Report that the API process is running."""
    return {"status": "ok"}


@app.get("/api/nba/players")
def list_nba_players(db: Session = Depends(get_db)) -> dict[str, object]:
    """List stored NBA players and today's scheduled matchups."""
    today = date.today()
    logs = read_frame(db, NbaPlayerGame)
    scheduled = _scheduled(db, "nba", today)
    roster = _latest_teams(logs)
    matchups = [_matchup_payload(row) for row in scheduled]
    players = []
    for name, team in roster.items():
        matchup = _matchup_for_team(scheduled, team)
        opponent = None
        is_home = None
        game_date = None
        if matchup is not None:
            is_home = team == matchup["home_team"]
            opponent = matchup["away_team"] if is_home else matchup["home_team"]
            game_date = _iso(matchup["game_date"])
        players.append(
            {
                "player_id": player_slug(name),
                "player": name,
                "team": team,
                "opponent": opponent,
                "is_home": is_home,
                "game_date": game_date,
            }
        )
    players.sort(key=lambda item: str(item["player"]))
    injuries = read_frame(db, NbaInjury)
    injury_rows = []
    if not injuries.empty:
        injuries = injuries.sort_values(["team", "player"], kind="mergesort")
        injury_rows = [
            {
                "team": str(row.team),
                "player": str(row.player),
                "status": str(row.status),
                "detail": str(row.detail or ""),
            }
            for row in injuries.itertuples(index=False)
        ]
    return {"players": players, "matchups": matchups, "injuries": injury_rows, "disclaimer": DISCLAIMER}


@app.get("/api/nba/player/{player_id}")
def nba_player_detail(
    player_id: str,
    stat: str = Query("PTS", description="PTS, REB, AST, 3PM, PRA, PR, PA, or RA"),
    line: float | None = Query(None, description="Prop line used for the hit rate"),
    last_n: int | None = Query(None, ge=1, description="Most recent matching games to keep"),
    is_home: bool | None = Query(None, description="Keep only home or only away games"),
    exclude_blowouts: bool = Query(False, description="Drop games decided by more than 15 points"),
    without_player: str | None = Query(None, description="Keep games where this teammate was out"),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    """Return filtered logs, hit rate, rolling averages, and the ML projection."""
    logs = read_frame(db, NbaPlayerGame)
    if logs.empty:
        raise HTTPException(status_code=404, detail=f"No NBA player matches {player_id!r}")
    names = sorted(logs["player"].astype(str).unique())
    player = _find_player(player_id, names)
    player_logs = logs.loc[logs["player"] == player].copy()
    team = _latest_teams(player_logs)[player]
    today = date.today()
    scheduled = _scheduled(db, "nba", today)
    matchup = _matchup_for_team(scheduled, team)
    upcoming_home = True
    opponent = str(player_logs.sort_values("game_date", kind="mergesort").iloc[-1]["opponent"])
    game_day = today
    if matchup is not None:
        upcoming_home = team == matchup["home_team"]
        opponent = matchup["away_team"] if upcoming_home else matchup["home_team"]
        game_day = _as_date(matchup["game_date"])

    try:
        selected = select_player_games(
            logs,
            player,
            stat,
            last_n=last_n,
            is_home=is_home,
            exclude_blowouts=exclude_blowouts,
            without_player=without_player,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    stat_key = stat.upper()
    chart = selected.loc[selected[stat_key].notna()].copy() if stat_key in selected.columns else selected
    rolling = _rolling_display(chart[stat_key] if stat_key in chart.columns else pd.Series(dtype=float))
    hit_payload = _hit_payload(logs, player, stat_key, line, last_n, is_home, exclude_blowouts, without_player, chart)

    try:
        projection, context = project_nba_stat(
            logs,
            read_frame(db, NbaGame),
            player,
            stat_key,
            game_date=game_day,
            is_home=upcoming_home,
            opponent=opponent,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    context["opponent"] = opponent
    context["is_home"] = upcoming_home
    return {
        "player_id": player_slug(player),
        "player": player,
        "team": team,
        "stat": stat_key,
        "line": line,
        "game_logs": [_game_log(row, stat_key, line) for _, row in chart.iterrows()],
        "rolling_averages": rolling,
        "projection": _projection_payload(projection),
        "context": context,
        "disclaimer": DISCLAIMER,
        **hit_payload,
    }


@app.get("/api/soccer/predictions")
def soccer_predictions(
    target_date: str | None = Query(None, alias="date"),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    """Return one day's soccer matches with projections for every fixture."""
    today = _parse_query_date(target_date)
    scheduled = _soccer_slate(db, today)
    history = read_frame(db, SoccerMatch)
    matches: list[dict[str, object]] = []
    model_version = None
    jobs: list[tuple[str, str, str, date]] = []
    for slate in scheduled:
        competition = str(slate.get("competition") or "")
        referee = str(slate.get("referee") or "").strip() or "Unlisted"
        jobs.append((str(slate["home_team"]), str(slate["away_team"]), referee, _as_date(slate["game_date"])))
        matches.append(
            {
                "match_id": _soccer_match_id(slate),
                "game_date": _iso(slate["game_date"]),
                "home_team": slate["home_team"],
                "away_team": slate["away_team"],
                "referee": slate.get("referee") or "",
                "competition": competition,
                "competition_name": competition_name(competition),
                "competition_label": competition_label(competition),
                "competition_group": competition_group(competition),
                "match_status": slate.get("match_status") or "Scheduled",
                "live_score": _blank_to_none(slate.get("live_score")),
                "live_home_shots": _optional_float(slate.get("live_home_shots")),
                "live_away_shots": _optional_float(slate.get("live_away_shots")),
                "live_home_fouls": _optional_float(slate.get("live_home_fouls")),
                "live_away_fouls": _optional_float(slate.get("live_away_fouls")),
                "live_home_corners": _optional_float(slate.get("live_home_corners")),
                "live_away_corners": _optional_float(slate.get("live_away_corners")),
                "kickoff_time": stored_date_text(slate.get("kickoff_time")),
                "home_averages": _empty_team_form(),
                "away_averages": _empty_team_form(),
                "referee_averages": {"fouls_per_game_L5": None, "fouls_per_game_L10": None},
                "predictions": None,
            }
        )
    try:
        projected_rows = project_soccer_slate(history, jobs)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    for match, projected in zip(matches, projected_rows, strict=True):
        if not isinstance(projected, dict):
            projected = league_prior_soccer_projection()
        model_version = projected["model_version"]
        match["home_averages"] = projected["home_averages"]
        match["away_averages"] = projected["away_averages"]
        match["referee_averages"] = projected["referee_averages"]
        predictions = projected["predictions"]
        if isinstance(predictions, dict):
            match["predictions"] = {
                key: _projection_payload(value, SOCCER_LABELS[key])
                for key, value in predictions.items()
            }

    matches.sort(key=_kickoff_sort_key)
    _log_soccer_fixture_counts(db, today)
    return {
        "game_date": today.isoformat(),
        "model_version": model_version,
        "matches": matches,
        "disclaimer": DISCLAIMER,
    }


@app.get("/api/soccer/counts")
def soccer_counts(db: Session = Depends(get_db)) -> dict[str, object]:
    """Fixture counts grouped by competition and calendar date."""
    counts = _soccer_fixture_count_rows(db)
    return {"counts": counts}


@app.get("/api/soccer/match/{match_id:path}/analysis")
def soccer_match_analysis(match_id: str, db: Session = Depends(get_db)) -> dict[str, object]:
    """Formation, availability, play-style tags, and L10 form for one soccer match."""
    try:
        return build_soccer_match_analysis(db, match_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/tracker/nba")
def nba_live_tracker(db: Session = Depends(get_db)) -> dict[str, object]:
    """Live and finished NBA games with rotation prop pace against the model line."""
    try:
        return build_nba_tracker(db)
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.get("/api/tracker/soccer")
def soccer_live_slate(db: Session = Depends(get_db)) -> dict[str, object]:
    """Today's soccer matches, including the id used by the event timeline."""
    return list_soccer_tracker(db)


@app.get("/api/tracker/soccer/{match_id:path}")
def soccer_live_tracker(match_id: str, db: Session = Depends(get_db)) -> dict[str, object]:
    """Shot and foul timeline for one match, with a pre-match board before kickoff."""
    try:
        return build_soccer_tracker(db, match_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/sync/refresh")
def sync_refresh(sport: str = Query("all", description="all, nba, or soccer")) -> dict[str, str]:
    """Start a sync on a daemon thread and return before Render's proxy timeout."""
    if sport not in {"all", "nba", "soccer"}:
        raise HTTPException(status_code=422, detail="sport must be all, nba, or soccer")
    if _begin_sync():
        threading.Thread(target=run_sync_job, args=(sport,), name="live-sync", daemon=True).start()
    return {"status": "syncing"}


@app.get("/api/sync/status")
def sync_status() -> dict[str, object]:
    """Report the background sync flag, the last finish time, and stored row counts."""
    with _sync_lock:
        syncing = is_syncing
        last_sync = last_sync_time
    return {
        "is_syncing": syncing,
        "last_sync": last_sync,
        "nba_rows": _count_rows("nba_player_games"),
        "soccer_rows": _count_rows("soccer_matches"),
    }


def start_background_sync(sport: str) -> bool:
    """Start sync on a daemon thread so application startup can finish immediately."""
    if not _begin_sync():
        return False
    threading.Thread(target=run_sync_job, args=(sport,), name="live-sync", daemon=True).start()
    return True


def run_sync_job(sport: str) -> None:
    """Pull live data and retrain models. The caller must already hold the sync flag."""
    try:
        refresh(sport)
        if sport in {"all", "soccer"}:
            db = SessionLocal()
            try:
                _log_soccer_fixture_counts(db, date.today())
            finally:
                db.close()
    except Exception:
        logger.exception("Background sync failed for sport=%s", sport)
    finally:
        _finish_sync()


def _begin_sync() -> bool:
    global is_syncing
    with _sync_lock:
        if is_syncing:
            return False
        is_syncing = True
        return True


def _finish_sync() -> None:
    global is_syncing, last_sync_time
    with _sync_lock:
        is_syncing = False
        last_sync_time = datetime.now(timezone.utc).isoformat()


def _history_empty() -> bool:
    """True when soccer history or NBA player logs have no rows yet."""
    return _count_rows("soccer_matches") == 0 or _count_rows("nba_player_games") == 0


def _count_rows(table_name: str) -> int:
    with engine.connect() as connection:
        count = connection.execute(text(f"SELECT COUNT(*) FROM {table_name}")).scalar()
    return int(count or 0)


def _soccer_slate(db: Session, game_day: date) -> list[dict[str, object]]:
    frame = read_frame(db, ScheduledMatchup)
    if frame.empty:
        return []
    frame = frame.loc[frame["sport"] == "soccer"].copy()
    if frame.empty:
        return []
    target = game_day.isoformat()
    if "kickoff_time" not in frame.columns:
        frame["kickoff_time"] = ""
    visible = [
        matches_target_date(day, target, kick)
        for day, kick in zip(frame["game_date"], frame["kickoff_time"], strict=True)
    ]
    frame = frame.loc[visible].copy()
    if frame.empty:
        return []
    kickoff = frame["kickoff_time"].map(stored_date_text)
    game_days = frame["game_date"].map(stored_date_text)
    frame["_kickoff_sort"] = [kick or day for kick, day in zip(kickoff, game_days, strict=True)]
    sort_columns = ["_kickoff_sort", "home_team"]
    frame = frame.sort_values(sort_columns, kind="mergesort").drop(columns="_kickoff_sort")
    return frame.to_dict(orient="records")


def _kickoff_sort_key(match: dict[str, object]) -> tuple[str, str]:
    kickoff = stored_date_text(match.get("kickoff_time")) or stored_date_text(match.get("game_date"))
    return kickoff, str(match.get("home_team") or "")


def _soccer_fixture_count_rows(db: Session) -> list[dict[str, object]]:
    """Count scheduled, live, and finished fixtures by competition and date."""
    rows = (
        db.query(ScheduledMatchup.competition, ScheduledMatchup.game_date, ScheduledMatchup.kickoff_time)
        .filter(ScheduledMatchup.sport == "soccer")
        .all()
    )
    grouped: dict[tuple[str, str], int] = {}
    for competition, game_date, kickoff_time in rows:
        text = stored_date_text(game_date) or stored_date_text(kickoff_time)
        day = text[:10]
        key = (str(competition or ""), day)
        grouped[key] = grouped.get(key, 0) + 1
    return [
        {"competition": competition, "date": day, "fixtures": count}
        for (competition, day), count in sorted(grouped.items())
    ]


def _log_soccer_fixture_counts(db: Session, game_day: date) -> None:
    """Log how many fixtures each competition has on `game_day`, including zeros."""
    target = game_day.isoformat()
    totals = {
        str(row["competition"]): int(row["fixtures"])
        for row in _soccer_fixture_count_rows(db)
        if str(row["date"]).startswith(target)
    }
    for competition in COMPETITIONS:
        count = totals.get(competition.slug, 0)
        logger.info(
            "soccer fixtures synced competition=%s date=%s count=%s",
            competition.slug,
            target,
            count,
        )
        totals.pop(competition.slug, None)
    for competition, count in sorted(totals.items()):
        logger.info(
            "soccer fixtures synced competition=%s date=%s count=%s",
            competition,
            target,
            count,
        )


def _ensure_sqlite_upgrades() -> None:
    """Add columns introduced after the first SQLite file was created.

    ``create_all`` does not alter an existing table. A missing ``corners``
    column would crash the next read, so each boot checks and applies
    ``ALTER TABLE`` only when the column is absent.
    """
    upgrades = (
        ("soccer_matches", "corners", "INTEGER NOT NULL DEFAULT 0"),
        ("scheduled_matchups", "live_home_corners", "FLOAT"),
        ("scheduled_matchups", "live_away_corners", "FLOAT"),
    )
    with engine.begin() as connection:
        for table, name, declaration in upgrades:
            existing = {
                row[1] for row in connection.execute(text(f"PRAGMA table_info({table})")).fetchall()
            }
            if existing and name not in existing:
                connection.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {declaration}"))
        _backfill_missing_corners(connection)


def _backfill_missing_corners(connection: object) -> None:
    """Give pre-corner history the 5.0 per-team fallback once.

    Adding the column fills every old row with 0. That is a missing stat, not a
    real corner count, and it would zero out every projection. After any match
    stores a non-zero corner total, later boots leave the table alone.
    """
    row = connection.execute(text("SELECT COUNT(*), COALESCE(SUM(corners), 0) FROM soccer_matches")).fetchone()  # type: ignore[attr-defined]
    if row is None or not row[0] or row[1]:
        return
    connection.execute(text("UPDATE soccer_matches SET corners = 5 WHERE corners = 0"))  # type: ignore[attr-defined]


def _parse_query_date(value: str | None) -> date:
    if value is None or not str(value).strip():
        return date.today()
    text = str(value).strip()
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="date must be YYYY-MM-DD") from exc


def _soccer_match_id(slate: dict[str, object]) -> str:
    external = str(slate.get("external_id") or "").strip()
    if external:
        return external
    competition = str(slate.get("competition") or "")
    return f"slate:{competition}:{player_slug(str(slate['home_team']))}:{player_slug(str(slate['away_team']))}"


def _empty_team_form() -> dict[str, None]:
    return {
        "shots_L5": None,
        "shots_L10": None,
        "shots_allowed_L5": None,
        "shots_allowed_L10": None,
        "fouls_L5": None,
        "fouls_L10": None,
        "fouls_drawn_L5": None,
        "fouls_drawn_L10": None,
        "corners_L5": None,
        "corners_L10": None,
        "corners_allowed_L5": None,
        "corners_allowed_L10": None,
    }


def _optional_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    return float(value)


def _blank_to_none(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _scheduled(db: Session, sport: str, game_day: date) -> list[dict[str, object]]:
    frame = read_frame(db, ScheduledMatchup)
    if frame.empty:
        return []
    frame = frame.loc[frame["sport"] == sport].copy()
    frame["game_date"] = frame["game_date"].map(lambda value: slate_match_date(value, game_day))
    frame = frame.loc[frame["game_date"] == game_day]
    return frame.to_dict(orient="records")


def _latest_teams(logs: pd.DataFrame) -> dict[str, str]:
    if logs.empty:
        return {}
    ordered = logs.copy()
    ordered["game_date"] = pd.to_datetime(ordered["game_date"])
    latest = ordered.sort_values(["player", "game_date"], kind="mergesort").groupby("player", sort=False).tail(1)
    return {str(row.player): str(row.team) for row in latest.itertuples(index=False)}


def _matchup_for_team(scheduled: list[dict[str, object]], team: str) -> dict[str, object] | None:
    for matchup in scheduled:
        if matchup["home_team"] == team or matchup["away_team"] == team:
            return matchup
    return None


def _matchup_payload(row: dict[str, object]) -> dict[str, object]:
    players = [name.strip() for name in str(row.get("players") or "").split(",") if name.strip()]
    return {
        "game_date": _iso(row["game_date"]),
        "home_team": row["home_team"],
        "away_team": row["away_team"],
        "referee": row.get("referee") or "",
        "players": players,
    }


def _find_player(player_id: str, names: list[str]) -> str:
    needle = player_id.strip().casefold()
    slug = player_slug(player_id)
    for name in names:
        if name.casefold() == needle or player_slug(name) == slug:
            return name
    raise HTTPException(status_code=404, detail=f"No NBA player matches {player_id!r}")


def _hit_payload(
    logs: pd.DataFrame,
    player: str,
    stat: str,
    line: float | None,
    last_n: int | None,
    is_home: bool | None,
    exclude_blowouts: bool,
    without_player: str | None,
    chart: pd.DataFrame,
) -> dict[str, object]:
    if line is None:
        return {"games": int(len(chart)), "hits": None, "hit_rate_percent": None}
    result = compute_hit_rate(
        logs,
        player,
        stat,
        line,
        last_n=last_n,
        is_home=is_home,
        exclude_blowouts=exclude_blowouts,
        without_player=without_player,
    )
    percent = 100.0 * result.hit_rate if result.games else 0.0
    return {"games": result.games, "hits": result.hits, "hit_rate_percent": percent}


def _rolling_display(values: pd.Series) -> dict[str, float | None]:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    if clean.empty:
        return {"L5": None, "L10": None, "L20": None, "season": None}

    def window(size: int) -> float:
        return float(clean.tail(size).mean())

    return {"L5": window(5), "L10": window(10), "L20": window(20), "season": float(clean.mean())}


def _game_log(row: pd.Series, stat: str, line: float | None) -> dict[str, object]:
    value = float(row[stat])
    hit = None if line is None else bool(value >= line)
    return {
        "game_id": None if "game_id" not in row or pd.isna(row["game_id"]) else str(row["game_id"]),
        "game_date": _iso(row["game_date"]),
        "opponent": None if "opponent" not in row or pd.isna(row["opponent"]) else str(row["opponent"]),
        "is_home": None if "is_home" not in row or pd.isna(row["is_home"]) else bool(row["is_home"]),
        "minutes": None if "minutes" not in row or pd.isna(row["minutes"]) else float(row["minutes"]),
        "margin": None if "margin" not in row or pd.isna(row["margin"]) else float(row["margin"]),
        "teammates_out": "" if "teammates_out" not in row or pd.isna(row["teammates_out"]) else str(row["teammates_out"]),
        "value": value,
        "hit": hit,
    }


def _projection_payload(projection: Projection, label: str | None = None) -> dict[str, object]:
    payload: dict[str, object] = {
        "stat": projection.stat,
        "predicted_value": projection.predicted_value,
        "confidence_low": projection.confidence_low,
        "confidence_high": projection.confidence_high,
        "model_version": projection.model_version,
    }
    if label is not None:
        payload["label"] = label
    return payload


def _iso(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    try:
        if pd.isna(value):
            return ""
    except TypeError:
        pass
    try:
        return normalize_match_date(value).isoformat()
    except (TypeError, ValueError):
        return str(value)[:10]


def _as_date(value: object) -> date:
    return normalize_match_date(value)
