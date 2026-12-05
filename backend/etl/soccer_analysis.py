"""Deep match analysis for soccer formations, availability, and recent form.

L5/L10 values use only completed matches dated strictly before the fixture, the
same prior-only rule as `.shift(1)` rolling features.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import date
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from data_access import read_frame
from etl.competitions import competition_label, competition_name
from etl.live_tracker import split_external_id
from etl.seed_data import player_slug
from etl.soccer_live import (
    SoccerFixture,
    SoccerInjury,
    SoccerPlayerBox,
    SoccerTeamSheet,
    decode_json_list,
    load_espn_summary,
    parse_espn_summary,
    regular_starters,
)
from ml.predictor import project_soccer_match
from models import ScheduledMatchup, SoccerMatch

DISCLAIMER = "Predictions are statistical estimates, not financial or betting advice."
RECENT_WINDOW = 10
SHOT_VOLUME_TAG = "High-Volume Shooters"
PRESS_TAG = "High-Press / Physical"
POSSESSION_TAG = "Possession Heavy"
LOW_BLOCK_TAG = "Low Block / Counter"
SHOTS_ALLOWED_TAG = "Concedes High Shots"
SOCCER_LABELS = {
    "combined_shots": "Combined Total Shots",
    "combined_fouls": "Combined Total Fouls",
    "home_team_shots": "Home Team Shots",
    "away_team_shots": "Away Team Shots",
}


def play_style_tags(
    *,
    shots_l10: float | None,
    fouls_l10: float | None,
    possession_l10: float | None,
    shots_allowed_l10: float | None,
    limit: int = 3,
) -> list[str]:
    """Return up to three tactical badges from prior L10 team form."""
    tags: list[str] = []
    if shots_l10 is not None and shots_l10 >= 14.5:
        tags.append(SHOT_VOLUME_TAG)
    if possession_l10 is not None and possession_l10 >= 57.0:
        tags.append(POSSESSION_TAG)
    elif possession_l10 is not None and possession_l10 <= 44.0:
        tags.append(LOW_BLOCK_TAG)
    if fouls_l10 is not None and fouls_l10 >= 12.5:
        tags.append(PRESS_TAG)
    if shots_allowed_l10 is not None and shots_allowed_l10 >= 14.0:
        tags.append(SHOTS_ALLOWED_TAG)
    return tags[:limit]


def player_form(
    player_boxes: Sequence[Sequence[SoccerPlayerBox | dict[str, Any]]],
    player_name: str,
) -> dict[str, float | None]:
    """Mean shots and fouls for one player across the last 10 team matches."""
    folded = player_name.strip().casefold()
    if not folded:
        return {"shots_l10": None, "fouls_l10": None}
    shots: list[float] = []
    fouls: list[float] = []
    for box in list(player_boxes)[-RECENT_WINDOW:]:
        matched = None
        for item in box:
            payload = item if isinstance(item, dict) else _player_box_payload(item)
            if str(payload.get("name") or "").strip().casefold() == folded:
                matched = payload
                break
        shots.append(float(matched.get("shots") or 0.0) if matched else 0.0)
        fouls.append(float(matched.get("fouls") or 0.0) if matched else 0.0)
    if not shots:
        return {"shots_l10": None, "fouls_l10": None}
    return {"shots_l10": sum(shots) / len(shots), "fouls_l10": sum(fouls) / len(fouls)}


def categorize_availability(
    injuries: Sequence[SoccerInjury | dict[str, Any]],
    bench: Sequence[str],
    current_starters: Sequence[str],
    prior_xi: Sequence[Sequence[str]],
    player_boxes: Sequence[Sequence[SoccerPlayerBox | dict[str, Any]]],
) -> dict[str, list[dict[str, object]]]:
    """Split today's absences into injured, suspended, and benched regulars."""
    injured: list[dict[str, object]] = []
    suspended: list[dict[str, object]] = []
    listed: set[str] = set()
    for item in injuries:
        payload = item if isinstance(item, dict) else {"player_name": item.player_name, "status": item.status, "reason": item.reason}
        name = str(payload.get("player_name") or "").strip()
        if not name:
            continue
        listed.add(name.casefold())
        row = {
            "player_name": name,
            "status": str(payload.get("status") or "").strip() or "Out",
            "reason": str(payload.get("reason") or "").strip(),
            **player_form(player_boxes, name),
        }
        if _is_suspended(str(row["status"]), str(row["reason"])):
            suspended.append(row)
        else:
            injured.append(row)

    starter_names = {name.strip().casefold() for name in current_starters if str(name).strip()}
    dropped: list[dict[str, object]] = []
    for name in regular_starters(prior_xi):
        folded = name.casefold()
        if folded in listed or folded in starter_names:
            continue
        on_bench = any(str(item).strip().casefold() == folded for item in bench)
        if not on_bench:
            continue
        dropped.append(
            {
                "player_name": name,
                "status": "Bench",
                "reason": "Regular starter listed among substitutes",
                **player_form(player_boxes, name),
            }
        )
    return {"injured": injured, "suspended": suspended, "dropped_to_bench": dropped}


def build_soccer_match_analysis(
    session: Session,
    match_id: str,
    *,
    summary: dict[str, Any] | None = None,
    summary_loader: Callable[[str, str], dict[str, Any]] | None = None,
) -> dict[str, object]:
    """Return the deep-analysis payload for one scheduled or completed match."""
    match = find_slate_match(session, match_id)
    if match is None:
        raise LookupError(f"No soccer match matches {match_id!r}")
    home_team = str(match.home_team)
    away_team = str(match.away_team)
    game_day = match.game_date if isinstance(match.game_date, date) else date.fromisoformat(str(match.game_date)[:10])
    history = read_frame(session, SoccerMatch)
    live_sheets = _live_sheets(match, summary=summary, summary_loader=summary_loader)
    home = _team_breakdown(
        history,
        team=home_team,
        opponent=away_team,
        is_home=True,
        game_date=game_day,
        live_sheet=live_sheets.get("home"),
    )
    away = _team_breakdown(
        history,
        team=away_team,
        opponent=home_team,
        is_home=False,
        game_date=game_day,
        live_sheet=live_sheets.get("away"),
    )
    predictions = _predictions(history, home_team, away_team, str(match.referee or "Unlisted"), game_day)
    return {
        "match_id": str(match.external_id or match_id),
        "game_date": game_day.isoformat(),
        "competition": match.competition or "",
        "competition_name": competition_name(match.competition or ""),
        "competition_label": competition_label(match.competition or ""),
        "home_team": home,
        "away_team": away,
        "predictions": predictions,
        "disclaimer": DISCLAIMER,
    }


def find_slate_match(session: Session, match_id: str) -> ScheduledMatchup | None:
    """Find a soccer slate row by external id or a synthesized home/away key."""
    wanted = match_id.strip()
    if not wanted:
        return None
    rows = session.query(ScheduledMatchup).filter(ScheduledMatchup.sport == "soccer").all()
    for row in rows:
        external = str(row.external_id or "").strip()
        competition = str(row.competition or "")
        synthetic = f"slate:{competition}:{player_slug(str(row.home_team))}:{player_slug(str(row.away_team))}"
        aliases = {external, synthetic, str(row.id)}
        if wanted in aliases:
            return row
        if external and (external.endswith(f":{wanted}") or wanted.endswith(external)):
            return row
        provider, _slug, event_id = split_external_id(external)
        if event_id and wanted in {event_id, f"{provider}:{event_id}"}:
            return row
    return None


def _live_sheets(
    match: ScheduledMatchup,
    *,
    summary: dict[str, Any] | None,
    summary_loader: Callable[[str, str], dict[str, Any]] | None,
) -> dict[str, SoccerTeamSheet]:
    payload = summary
    provider, slug, event_id = split_external_id(str(match.external_id or ""))
    if payload is None and provider == "espn" and slug and event_id:
        loader = summary_loader or load_espn_summary
        try:
            payload = loader(slug, event_id)
        except Exception:
            payload = None
    if not payload:
        return {}
    fixture = SoccerFixture(
        cache_key=str(match.external_id or ""),
        competition=str(match.competition or ""),
        game_date=match.game_date if isinstance(match.game_date, date) else date.today(),
        home_team=str(match.home_team),
        away_team=str(match.away_team),
        referee=str(match.referee or "Unlisted"),
        status=str(match.match_status or "Scheduled"),
        event_id=event_id,
        provider=provider or "espn",
    )
    updated = parse_espn_summary(fixture, payload)
    return {"home": updated.home_sheet, "away": updated.away_sheet}


def _team_breakdown(
    history: pd.DataFrame,
    *,
    team: str,
    opponent: str,
    is_home: bool,
    game_date: date,
    live_sheet: SoccerTeamSheet | None,
) -> dict[str, object]:
    prior = _prior_rows(history, team, game_date)
    prior_xi = [_string_list(row.get("starters")) for row in prior]
    player_boxes = [_player_boxes(row.get("player_stats")) for row in prior]
    form = _form_from_prior(history, prior)
    live = live_sheet or SoccerTeamSheet()
    formation = live.formation or _latest_formation(prior)
    availability = categorize_availability(live.injuries, live.bench, live.starters, prior_xi, player_boxes)
    return {
        "team": team,
        "opponent": opponent,
        "is_home": is_home,
        "formation": formation,
        "play_style_tags": play_style_tags(
            shots_l10=form["shots_l10"],
            fouls_l10=form["fouls_l10"],
            possession_l10=form["possession_l10"],
            shots_allowed_l10=form["shots_allowed_l10"],
        ),
        "availability": availability,
        "recent_games": _recent_games(history, prior, form["shots_l10"]),
    }


def _prior_rows(history: pd.DataFrame, team: str, game_date: date) -> list[dict[str, Any]]:
    if history.empty or "team" not in history.columns:
        return []
    frame = history.loc[history["team"].astype(str) == team].copy()
    if frame.empty:
        return []
    frame["date"] = pd.to_datetime(frame["date"])
    cutoff = pd.Timestamp(game_date)
    frame = frame.loc[frame["date"] < cutoff]
    if frame.empty:
        return []
    sort_columns = ["date"]
    if "match_id" in frame.columns:
        sort_columns.append("match_id")
    frame = frame.sort_values(sort_columns, kind="mergesort")
    return frame.tail(RECENT_WINDOW).to_dict(orient="records")


def _form_from_prior(history: pd.DataFrame, prior: Sequence[dict[str, Any]]) -> dict[str, float | None]:
    if not prior:
        return {"shots_l10": None, "fouls_l10": None, "possession_l10": None, "shots_allowed_l10": None}
    shots = [float(row["shots"]) for row in prior if row.get("shots") is not None]
    fouls = [float(row["fouls"]) for row in prior if row.get("fouls") is not None]
    possession = [
        float(row["possession"])
        for row in prior
        if row.get("possession") is not None and not _is_na(row.get("possession"))
    ]
    allowed = [_shots_allowed(history, row) for row in prior]
    allowed_values = [value for value in allowed if value is not None]
    return {
        "shots_l10": _mean(shots),
        "fouls_l10": _mean(fouls),
        "possession_l10": _mean(possession),
        "shots_allowed_l10": _mean(allowed_values),
    }


def _recent_games(
    history: pd.DataFrame,
    prior: Sequence[dict[str, Any]],
    shot_avg: float | None,
) -> list[dict[str, object]]:
    games: list[dict[str, object]] = []
    for row in reversed(list(prior)):
        shots = float(row.get("shots") or 0.0)
        possession = row.get("possession")
        games.append(
            {
                "date": _iso_date(row.get("date")),
                "opponent": str(row.get("opponent") or ""),
                "is_home": bool(row.get("is_home")),
                "score": _scoreline(history, row),
                "shots": shots,
                "shots_on_target": float(row.get("shots_on_target") or 0.0),
                "fouls": float(row.get("fouls") or 0.0),
                "possession": None if possession is None or _is_na(possession) else float(possession),
                "red_cards": int(row.get("red_cards") or 0),
                "missing_regulars": _string_list(row.get("missing_regulars")),
                "below_shot_avg": bool(shot_avg is not None and shots < shot_avg),
            }
        )
    return games


def _shots_allowed(history: pd.DataFrame, row: dict[str, Any]) -> float | None:
    partner = _partner_row(history, row)
    if partner is None:
        return None
    value = partner.get("shots")
    if value is None or _is_na(value):
        return None
    return float(value)


def _scoreline(history: pd.DataFrame, row: dict[str, Any]) -> str:
    goals = int(round(float(row.get("goals") or 0.0)))
    partner = _partner_row(history, row)
    if partner is None:
        return f"{goals}-?"
    conceded = int(round(float(partner.get("goals") or 0.0)))
    return f"{goals}-{conceded}"


def _partner_row(history: pd.DataFrame, row: dict[str, Any]) -> dict[str, Any] | None:
    if history.empty:
        return None
    match_id = str(row.get("match_id") or "")
    opponent = str(row.get("opponent") or "")
    if match_id.count(":") >= 2:
        cache_key = match_id.rsplit(":", 1)[0]
        partners = history.loc[
            history["match_id"].astype(str).str.startswith(f"{cache_key}:")
            & (history["team"].astype(str) == opponent)
        ]
        if not partners.empty:
            return partners.iloc[-1].to_dict()
    day = pd.to_datetime(row.get("date"))
    dates = pd.to_datetime(history["date"])
    partners = history.loc[
        (history["team"].astype(str) == opponent)
        & (history["opponent"].astype(str) == str(row.get("team") or ""))
        & (dates == day)
    ]
    if partners.empty:
        return None
    return partners.iloc[-1].to_dict()


def _latest_formation(prior: Sequence[dict[str, Any]]) -> str | None:
    for row in reversed(list(prior)):
        formation = str(row.get("formation") or "").strip()
        if formation:
            return formation
    return None


def _predictions(
    history: pd.DataFrame,
    home_team: str,
    away_team: str,
    referee: str,
    game_date: date,
) -> dict[str, object] | None:
    if history.empty:
        return None
    try:
        projected = project_soccer_match(
            history,
            home_team=home_team,
            away_team=away_team,
            referee=referee or "Unlisted",
            game_date=game_date,
        )
    except (FileNotFoundError, ValueError):
        return None
    predictions = projected.get("predictions") or {}
    payload: dict[str, object] = {}
    for key, label in SOCCER_LABELS.items():
        item = predictions.get(key)
        if item is None:
            continue
        payload[key] = {
            "stat": item.stat,
            "predicted_value": item.predicted_value,
            "confidence_low": item.confidence_low,
            "confidence_high": item.confidence_high,
            "model_version": item.model_version,
            "label": label,
        }
    return payload or None


def _player_boxes(value: object) -> list[SoccerPlayerBox]:
    rows: list[SoccerPlayerBox] = []
    for item in decode_json_list(value):
        if isinstance(item, str):
            rows.append(SoccerPlayerBox(name=item))
            continue
        if not isinstance(item, dict):
            continue
        rows.append(
            SoccerPlayerBox(
                name=str(item.get("name") or "").strip(),
                starter=bool(item.get("starter")),
                shots=float(item.get("shots") or 0.0),
                fouls=float(item.get("fouls") or 0.0),
                red_cards=int(item.get("red_cards") or 0),
            )
        )
    return rows


def _player_box_payload(item: SoccerPlayerBox) -> dict[str, Any]:
    return {
        "name": item.name,
        "starter": item.starter,
        "shots": item.shots,
        "fouls": item.fouls,
        "red_cards": item.red_cards,
    }


def _string_list(value: object) -> list[str]:
    parsed = decode_json_list(value)
    names: list[str] = []
    for item in parsed:
        if isinstance(item, dict):
            name = str(item.get("name") or item.get("player_name") or "").strip()
        else:
            name = str(item).strip()
        if name:
            names.append(name)
    return names


def _is_suspended(status: str, reason: str) -> bool:
    blob = f"{status} {reason}".casefold()
    return any(token in blob for token in ("suspend", "ban", "red card", "sending off"))


def _iso_date(value: object) -> str:
    if value is None or _is_na(value):
        return ""
    stamp = pd.to_datetime(value, errors="coerce")
    if pd.isna(stamp):
        return str(value)[:10]
    return stamp.date().isoformat()


def _mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _is_na(value: object) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False
