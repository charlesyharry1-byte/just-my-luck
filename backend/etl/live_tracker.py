"""Live NBA prop tracker and soccer shot/foul timelines.

NBA lines come from the same pre-game models as the props board. The live
projection then scales each player's current per-minute rate across the
minutes the model expected them to play. Soccer events are read from ESPN's
public summary and play-by-play, or from API-Football when a key is configured
for an API-Football fixture.
"""

from __future__ import annotations

import math
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from data_access import read_frame
from etl.competitions import competition_group, competition_label, competition_name
from etl.config import api_football_key
from etl.nba_live import (
    NBA_API_TIMEOUT,
    fetch_espn_live_box,
    fetch_scoreboard_games,
    nba_request_failed,
    rotation_player_names,
    scoreboard_status,
)
from etl.seed_data import player_slug
from etl.soccer_live import (
    API_FOOTBALL_BASE,
    ESPN_HEADERS,
    map_api_status,
    map_espn_status,
    normalize_match_date,
    parse_number,
    slate_match_date,
)
from ml.predictor import get_bundle, league_prior_soccer_projection, project_nba_from_row, project_soccer_match
from ml.train_models import build_nba_feature_frame
from models import NbaGame, NbaPlayerGame, ScheduledMatchup, SoccerMatch

DISCLAIMER = "Predictions are statistical estimates, not financial or betting advice."
TRACKER_MARKETS: tuple[str, ...] = ("PTS", "REB", "AST", "3PM", "PRA")
SHOT_EVENTS = frozenset({"shot", "shot_on_target", "goal"})
FOUL_EVENTS = frozenset({"foul", "card_foul"})
CORNER_EVENTS = frozenset({"corner"})
EVENT_KEYS = ("plays", "keyEvents", "commentary", "comments", "playByPlay", "allPlays")
ISO_DURATION = re.compile(r"PT(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+(?:\.\d+)?)S)?", re.IGNORECASE)
CLOCK_LABEL = re.compile(r"(?P<minute>\d+)\s*['′’]?\s*(?:\+\s*(?P<extra>\d+)\s*['′’]?)?")
STAT_COLUMNS = {
    "PTS": "points",
    "REB": "rebounds",
    "AST": "assists",
    "3PM": "threes",
}


def parse_iso_minutes(value: object) -> float:
    """Convert an NBA live duration such as ``PT25M01.00S`` into minutes."""
    if value is None:
        return 0.0
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if pd.isna(value):
            return 0.0
        return max(float(value), 0.0)
    text = str(value).strip()
    if not text or text.lower() in {"none", "nan"}:
        return 0.0
    matched = ISO_DURATION.fullmatch(text)
    if matched:
        hours = float(matched.group("hours") or 0)
        minutes = float(matched.group("minutes") or 0)
        seconds = float(matched.group("seconds") or 0)
        return hours * 60.0 + minutes + seconds / 60.0
    if ":" in text:
        minutes, seconds = text.split(":", maxsplit=1)
        return float(minutes) + float(seconds) / 60.0
    return max(float(text), 0.0)


def clock_display(value: object) -> str:
    """Render a period clock as ``M:SS``."""
    text = str(value or "").strip()
    if not text:
        return ""
    if re.fullmatch(r"\d+:\d{2}", text):
        return text
    minutes = parse_iso_minutes(text)
    if text.upper().startswith("PT"):
        whole = int(minutes)
        seconds = int(round((minutes - whole) * 60))
        if seconds == 60:
            whole += 1
            seconds = 0
        return f"{whole}:{seconds:02d}"
    return text


def game_status_label(status: str, period: int, clock: str, status_text: str) -> str:
    """Prefer the feed's status text, then build ``Q2 5:32`` from the clock."""
    text = status_text.strip()
    lowered = text.casefold()
    if status == "Final" or "final" in lowered:
        return "Final"
    if "halftime" in lowered or lowered in {"half", "ht"}:
        return "Halftime"
    if text:
        return text
    if status != "Live":
        return "Scheduled"
    if period <= 0:
        return "Live"
    quarter = f"Q{period}" if period <= 4 else ("OT" if period == 5 else f"OT{period - 4}")
    return f"{quarter} {clock}".strip()


def projection_line(value: float) -> float:
    """Round a model projection to one decimal for the default prop line."""
    return round(float(value), 1)


def live_pace(
    current: float,
    minutes_played: float,
    expected_minutes: float,
    *,
    finished: bool,
    fallback: float,
) -> float:
    """Project the final counting stat from the current per-minute pace.

    Until a player has logged half a minute, the pre-match projection is the
    pace. After that, the current rate is applied to the greater of minutes
    already played and the model's expected minutes.
    """
    if finished:
        return round(float(current), 1)
    if minutes_played < 0.5:
        return round(float(fallback), 1)
    target = max(float(minutes_played), float(expected_minutes))
    projected = float(current) / float(minutes_played) * target
    return round(max(projected, float(current)), 1)


def prop_status(current: float, line: float, projected_final: float) -> str:
    """Classify a live prop as cleared, on pace, or behind."""
    if current + 1e-9 >= line:
        return "cleared"
    if projected_final + 1e-9 >= line:
        return "on_pace"
    return "behind"


def normalize_person(name: str) -> str:
    """Compare player names without punctuation or spacing differences."""
    return "".join(character for character in name.casefold() if character.isalnum())


def parse_clock_label(value: object, extra: object = None) -> tuple[int, int, str]:
    """Return ``(minute, stoppage, label)`` for ``45'+2'`` or an API time object."""
    if isinstance(value, dict):
        display = value.get("displayValue") or value.get("display") or ""
        nested_extra = value.get("extra")
        if extra is None:
            extra = nested_extra
        if display:
            return parse_clock_label(display, extra)
        elapsed = value.get("elapsed", value.get("minute"))
        if elapsed is not None and not isinstance(elapsed, dict):
            return parse_clock_label(elapsed, extra)
        return 0, 0, "0'"
    text = str(value or "").strip()
    matched = CLOCK_LABEL.search(text.replace("′", "'").replace("’", "'"))
    minute = int(matched.group("minute")) if matched else 0
    stoppage = int(matched.group("extra") or 0) if matched else 0
    if extra not in (None, ""):
        try:
            if pd.isna(extra):
                extra = 0
        except TypeError:
            pass
        if extra not in (None, ""):
            stoppage = int(extra)
    label = f"{minute}+{stoppage}'" if stoppage else f"{minute}'"
    return minute, stoppage, label


def chart_minute(minute: int, stoppage: int) -> float:
    """Place stoppage time just after its regulation minute without passing the next one."""
    return round(minute + min(stoppage, 12) * 0.08, 2)


def classify_event(type_name: str, detail: str, description: str) -> str | None:
    """Map a feed row onto shot, shot_on_target, goal, foul, card_foul, or corner."""
    kind = type_name.casefold().strip()
    info = f"{detail} {description}".casefold()
    blob = f"{kind} {info}"
    if any(token in blob for token in ("substitution", "kick off", "kickoff", "end of ", "half time", "halftime", "full time", "var review")):
        if "card" not in blob and "foul" not in blob and "shot" not in blob and "goal" not in blob and "corner" not in blob:
            return None
    if "disallow" in blob or "no goal" in blob or "goal cancelled" in blob:
        return None
    if "goal kick" in blob or "goal-kick" in blob:
        return None
    if "corner" in kind or "corner" in info:
        return "corner"
    if "missed penalty" in blob:
        return "shot"
    if "yellow card" in blob or "red card" in blob or kind in {"card", "yellow card", "red card"}:
        return "card_foul"
    if kind == "goal" or " own goal" in f" {blob}" or re.search(r"\bgoal\b", blob):
        if "shot" in kind and "goal" not in kind:
            pass
        else:
            return "goal"
    if any(token in blob for token in ("shot on target", "on target", "saved shot", "shot saved")):
        return "shot_on_target"
    if "shot" in blob or "attempt" in kind or kind in {"miss", "blocked shot"}:
        if "foul" in kind and "shot" not in kind:
            return "foul"
        return "shot"
    if "foul" in blob:
        return "foul"
    return None


def _side(team_name: str, home_team: str, away_team: str) -> str | None:
    def norm(value: str) -> str:
        return "".join(character for character in value.casefold() if character.isalnum())

    name = norm(team_name)
    if not name:
        return None
    home = norm(home_team)
    away = norm(away_team)
    if name == home or name in home or home in name:
        return "home"
    if name == away or name in away or away in name:
        return "away"
    return None


def _type_text(node: dict[str, Any]) -> str:
    raw = node.get("type")
    if isinstance(raw, dict):
        return str(raw.get("text") or raw.get("type") or raw.get("name") or "")
    if isinstance(raw, str):
        return raw
    return str(node.get("typeText") or "")


def _description(node: dict[str, Any]) -> str:
    for key in ("text", "shortText", "description", "comments", "detail"):
        value = node.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _player_name(node: dict[str, Any]) -> str:
    player = node.get("player") or node.get("athlete") or {}
    if isinstance(player, dict):
        named = str(player.get("name") or player.get("displayName") or "").strip()
        if named:
            return named
    for participant in node.get("participants") or []:
        if not isinstance(participant, dict):
            continue
        athlete = participant.get("athlete") or participant
        if isinstance(athlete, dict):
            named = str(athlete.get("displayName") or athlete.get("name") or "").strip()
            if named:
                return named
    return ""


def _team_name(node: dict[str, Any]) -> str:
    team = node.get("team") or {}
    if isinstance(team, dict):
        return str(team.get("displayName") or team.get("name") or team.get("abbreviation") or team.get("shortDisplayName") or "")
    if isinstance(team, str):
        return team
    return str(node.get("teamName") or "")


def _flatten_events(value: object) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if isinstance(value, dict):
        if _has_clock(value) and (_type_text(value) or _description(value)):
            rows.append(value)
        for key, child in value.items():
            if key in {"statistics", "boxscore", "standings", "news", "odds", "winprobability"}:
                continue
            rows.extend(_flatten_events(child))
    elif isinstance(value, list):
        for child in value:
            rows.extend(_flatten_events(child))
    return rows


def _has_clock(node: dict[str, Any]) -> bool:
    return any(key in node for key in ("clock", "time", "minute"))


def extract_timeline_events(payload: object, home_team: str, away_team: str) -> list[dict[str, Any]]:
    """Pull shot and foul events out of an ESPN or API-Football payload."""
    if isinstance(payload, dict) and isinstance(payload.get("response"), list):
        nodes = [item for item in payload["response"] if isinstance(item, dict)]
    else:
        nodes = []
        if isinstance(payload, dict):
            for key in EVENT_KEYS:
                if key in payload:
                    nodes.extend(_flatten_events(payload[key]))
            if not nodes:
                nodes.extend(_flatten_events(payload))
        elif isinstance(payload, list):
            nodes = [item for item in payload if isinstance(item, dict)]
    events: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str, str]] = set()
    for order, node in enumerate(nodes):
        type_name = _type_text(node)
        detail = str(node.get("detail") or "")
        description = _description(node)
        event_type = classify_event(type_name, detail, description)
        if event_type is None:
            continue
        side = _side(_team_name(node), home_team, away_team)
        if side is None:
            side = _side(str(node.get("homeAway") or ""), home_team, away_team)
        if side is None:
            continue
        minute, stoppage, label = parse_clock_label(node.get("clock") or node.get("time") or node.get("minute"))
        player = _player_name(node) or "Unknown"
        text = description or type_name or event_type
        identity = (label, side, event_type, player.casefold(), text.casefold())
        if identity in seen:
            continue
        seen.add(identity)
        events.append(
            {
                "id": str(node.get("id") or f"{side}-{label}-{event_type}-{order}"),
                "minute": minute,
                "stoppage": stoppage,
                "minute_label": label,
                "chart_minute": chart_minute(minute, stoppage),
                "team": side,
                "event_type": event_type,
                "player_name": player,
                "description": text,
                "_order": order,
            }
        )
    return with_running_totals(events)


def with_running_totals(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort events and attach the shot, foul, and corner counts after each one."""
    ordered = sorted(events, key=lambda item: (item["chart_minute"], item["minute"], item["stoppage"], item.get("_order", 0)))
    home_shots = away_shots = home_fouls = away_fouls = home_corners = away_corners = 0
    stamped: list[dict[str, Any]] = []
    for event in ordered:
        if event["event_type"] in SHOT_EVENTS:
            if event["team"] == "home":
                home_shots += 1
            else:
                away_shots += 1
        if event["event_type"] in FOUL_EVENTS:
            if event["team"] == "home":
                home_fouls += 1
            else:
                away_fouls += 1
        if event["event_type"] in CORNER_EVENTS:
            if event["team"] == "home":
                home_corners += 1
            else:
                away_corners += 1
        running = {
            "home_shots": home_shots,
            "away_shots": away_shots,
            "combined_shots": home_shots + away_shots,
            "home_fouls": home_fouls,
            "away_fouls": away_fouls,
            "combined_fouls": home_fouls + away_fouls,
            "home_corners": home_corners,
            "away_corners": away_corners,
            "combined_corners": home_corners + away_corners,
        }
        stamped.append({key: value for key, value in event.items() if key != "_order"} | {"running": running})
    return stamped


def _corner_totals_from_summary(summary: dict[str, Any]) -> dict[str, int] | None:
    """Read live corner counts from ESPN team statistics when the feed has them."""
    teams = ((summary.get("boxscore") or {}).get("teams") or [])
    found: dict[str, float] = {}
    for team in teams:
        if not isinstance(team, dict):
            continue
        side = str(team.get("homeAway") or "")
        stats: dict[str, float | None] = {}
        for item in team.get("statistics") or []:
            if isinstance(item, dict):
                stats[str(item.get("name"))] = parse_number(item.get("displayValue", item.get("value")))
        value = next((stats[name] for name in ("wonCorners", "corners", "cornerKicks") if stats.get(name) is not None), None)
        if side in {"home", "away"} and value is not None:
            found[side] = float(value)
    if not found:
        return None
    home = int(round(found.get("home", 0.0)))
    away = int(round(found.get("away", 0.0)))
    return {"home_corners": home, "away_corners": away}


def _apply_corner_box(payload: dict[str, Any], corners: object) -> dict[str, Any]:
    if not isinstance(corners, dict):
        return payload
    home = int(corners.get("home_corners") or 0)
    away = int(corners.get("away_corners") or 0)
    payload["home_corners"] = home
    payload["away_corners"] = away
    payload["combined_corners"] = home + away
    return payload


def event_totals(events: list[dict[str, Any]]) -> dict[str, int]:
    """Return the live shot and foul totals implied by the timeline."""
    if not events:
        return {
            "home_shots": 0,
            "away_shots": 0,
            "combined_shots": 0,
            "home_fouls": 0,
            "away_fouls": 0,
            "combined_fouls": 0,
            "home_corners": 0,
            "away_corners": 0,
            "combined_corners": 0,
        }
    running = events[-1]["running"]
    return {
        key: int(running[key])
        for key in (
            "home_shots",
            "away_shots",
            "combined_shots",
            "home_fouls",
            "away_fouls",
            "combined_fouls",
            "home_corners",
            "away_corners",
            "combined_corners",
        )
    }


def cumulative_series(events: list[dict[str, Any]], end_minute: int) -> list[dict[str, int]]:
    """Step the combined shot, foul, and corner counts from kickoff through ``end_minute``."""
    end = max(int(end_minute), 0)
    shots_at: dict[int, int] = {}
    fouls_at: dict[int, int] = {}
    corners_at: dict[int, int] = {}
    for event in events:
        bucket = int(math.floor(event["chart_minute"]))
        shots_at[bucket] = int(event["running"]["combined_shots"])
        fouls_at[bucket] = int(event["running"]["combined_fouls"])
        corners_at[bucket] = int(event["running"]["combined_corners"])
    series: list[dict[str, int]] = []
    shots = 0
    fouls = 0
    corners = 0
    for minute in range(0, end + 1):
        if minute in shots_at:
            shots = shots_at[minute]
        if minute in fouls_at:
            fouls = fouls_at[minute]
        if minute in corners_at:
            corners = corners_at[minute]
        series.append({"minute": minute, "shots": shots, "fouls": fouls, "corners": corners})
    return series


def pre_match_timeline(
    match_id: str,
    home_team: str,
    away_team: str,
    *,
    competition: str = "",
    game_date: str = "",
    referee: str = "",
    projections: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Empty timeline used before kickoff so the board can show a pre-match state."""
    payload = _timeline_shell(
        match_id=match_id,
        home_team=home_team,
        away_team=away_team,
        competition=competition,
        game_date=game_date,
        referee=referee,
        status="Scheduled",
        state="pre_match",
        minute_label="0'",
        period=0,
        live_score=None,
        events=[],
        end_minute=90,
        projections=projections,
        event_source="pre_match",
    )
    payload["message"] = (
        f"{home_team} vs {away_team} has not kicked off. "
        "The shot and foul timeline will fill in once the match is live."
    )
    return payload


def _timeline_shell(
    *,
    match_id: str,
    home_team: str,
    away_team: str,
    competition: str,
    game_date: str,
    referee: str,
    status: str,
    state: str,
    minute_label: str,
    period: int,
    live_score: str | None,
    events: list[dict[str, Any]],
    end_minute: int,
    projections: dict[str, Any] | None,
    event_source: str,
) -> dict[str, Any]:
    totals = event_totals(events)
    return {
        "match_id": match_id,
        "game_date": game_date,
        "competition": competition,
        "competition_name": competition_name(competition),
        "competition_label": competition_label(competition),
        "competition_group": competition_group(competition),
        "home_team": home_team,
        "away_team": away_team,
        "referee": referee,
        "status": status,
        "state": state,
        "minute_label": minute_label,
        "period": period,
        "live_score": live_score,
        "event_source": event_source,
        "projections": projections,
        "events": events,
        "series": cumulative_series(events, end_minute),
        "disclaimer": DISCLAIMER,
        **totals,
    }


def split_external_id(external_id: str) -> tuple[str, str, str]:
    """Split ``espn:eng.1:401`` into provider, competition slug, and event id."""
    parts = external_id.split(":")
    if len(parts) >= 3 and parts[0] in {"espn", "apifootball"}:
        return parts[0], ":".join(parts[1:-1]), parts[-1]
    return "", "", ""


def _slate_frame(db: Session) -> pd.DataFrame:
    frame = read_frame(db, ScheduledMatchup)
    if frame.empty:
        return frame
    frame = frame.loc[frame["sport"] == "soccer"].copy()
    if frame.empty:
        return frame
    today = date.today()
    frame["game_date"] = frame["game_date"].map(lambda value: slate_match_date(value, today))
    status = frame["match_status"] if "match_status" in frame.columns else "Scheduled"
    return frame.loc[(frame["game_date"] == today) | (status == "Live")].copy()


def list_soccer_tracker(db: Session) -> dict[str, Any]:
    """Return today's soccer slate with the ids the timeline endpoint expects."""
    frame = _slate_frame(db)
    matches: list[dict[str, Any]] = []
    if not frame.empty:
        frame = frame.sort_values(["competition", "home_team"], kind="mergesort")
        for row in frame.to_dict(orient="records"):
            external = str(row.get("external_id") or "").strip()
            competition = str(row.get("competition") or "")
            if not external:
                external = f"slate:{competition}:{player_slug(str(row['home_team']))}:{player_slug(str(row['away_team']))}"
            score = str(row.get("live_score") or "").strip()
            matches.append(
                {
                    "match_id": external,
                    "game_date": _iso(row["game_date"]),
                    "home_team": row["home_team"],
                    "away_team": row["away_team"],
                    "referee": row.get("referee") or "",
                    "competition": competition,
                    "competition_name": competition_name(competition),
                    "competition_label": competition_label(competition),
                    "competition_group": competition_group(competition),
                    "match_status": row.get("match_status") or "Scheduled",
                    "live_score": score or None,
                }
            )
    return {"game_date": date.today().isoformat(), "matches": matches, "disclaimer": DISCLAIMER}


def build_soccer_tracker(db: Session, match_id: str) -> dict[str, Any]:
    """Build one match timeline, or a pre-match board when kickoff has not started."""
    match = _find_soccer_match(db, match_id)
    if match is None:
        raise LookupError(f"No soccer match matches {match_id!r}")
    projections = _soccer_projections(db, match)
    status = str(match.get("match_status") or "Scheduled")
    provider, slug, event_id = split_external_id(str(match.get("external_id") or match_id))
    if status == "Scheduled" and provider not in {"espn", "apifootball"}:
        return pre_match_timeline(
            str(match["match_id"]),
            str(match["home_team"]),
            str(match["away_team"]),
            competition=str(match.get("competition") or ""),
            game_date=_iso(match["game_date"]),
            referee=str(match.get("referee") or ""),
            projections=projections,
        )
    try:
        fetched = _fetch_match_events(provider, slug, event_id, str(match["home_team"]), str(match["away_team"]))
    except Exception as exc:
        if status == "Scheduled":
            return pre_match_timeline(
                str(match["match_id"]),
                str(match["home_team"]),
                str(match["away_team"]),
                competition=str(match.get("competition") or ""),
                game_date=_iso(match["game_date"]),
                referee=str(match.get("referee") or ""),
                projections=projections,
            )
        raise RuntimeError(f"Could not load match events: {exc}") from exc
    if fetched["state"] == "pre_match":
        payload = pre_match_timeline(
            str(match["match_id"]),
            str(match["home_team"]),
            str(match["away_team"]),
            competition=str(match.get("competition") or ""),
            game_date=_iso(match["game_date"]),
            referee=str(match.get("referee") or ""),
            projections=projections,
        )
        payload["event_source"] = fetched["event_source"]
        return payload
    end = _series_end(fetched["status"], fetched["minute_label"], fetched["events"])
    payload = _timeline_shell(
        match_id=str(match["match_id"]),
        home_team=str(match["home_team"]),
        away_team=str(match["away_team"]),
        competition=str(match.get("competition") or ""),
        game_date=_iso(match["game_date"]),
        referee=str(match.get("referee") or ""),
        status=fetched["status"],
        state="final" if fetched["status"] == "Final" else "live",
        minute_label=fetched["minute_label"],
        period=fetched["period"],
        live_score=fetched["live_score"] or _blank(match.get("live_score")),
        events=fetched["events"],
        end_minute=end,
        projections=projections,
        event_source=fetched["event_source"],
    )
    payload = _apply_corner_box(payload, fetched.get("corners"))
    if fetched["status"] == "Live" and not fetched["events"]:
        payload["message"] = "The match is live. Shot and foul events will appear as the feed posts them."
    elif fetched["status"] == "Final" and not fetched["events"]:
        payload["message"] = "This match is final, and the feed did not include shot or foul events."
    return payload


def _series_end(status: str, minute_label: str, events: list[dict[str, Any]]) -> int:
    minute, stoppage, _label = parse_clock_label(minute_label)
    cap = 90 if status == "Final" else max(minute + (1 if stoppage else 0), 0)
    if events:
        cap = max(cap, int(math.ceil(max(event["chart_minute"] for event in events))))
    if status == "Final":
        cap = max(cap, 90)
    return cap


def _find_soccer_match(db: Session, match_id: str) -> dict[str, Any] | None:
    frame = read_frame(db, ScheduledMatchup)
    if frame.empty:
        return None
    frame = frame.loc[frame["sport"] == "soccer"].copy()
    if frame.empty:
        return None
    wanted = match_id.strip()
    for row in frame.to_dict(orient="records"):
        external = str(row.get("external_id") or "").strip()
        competition = str(row.get("competition") or "")
        synthetic = f"slate:{competition}:{player_slug(str(row['home_team']))}:{player_slug(str(row['away_team']))}"
        if wanted in {external, synthetic} or (external and (external.endswith(f":{wanted}") or wanted.endswith(external))):
            row["match_id"] = external or synthetic
            row["external_id"] = external
            return row
    return None


def _soccer_projections(db: Session, match: dict[str, Any]) -> dict[str, Any] | None:
    history = read_frame(db, SoccerMatch)
    referee = str(match.get("referee") or "").strip() or "Unlisted"
    projected: dict[str, Any] | None
    if history.empty:
        projected = league_prior_soccer_projection()
    else:
        try:
            projected = project_soccer_match(
                history,
                home_team=str(match["home_team"]),
                away_team=str(match["away_team"]),
                referee=referee,
                game_date=_as_date(match["game_date"]),
            )
        except (FileNotFoundError, ValueError):
            projected = league_prior_soccer_projection()
    return {
        key: {
            "predicted_value": projection_line(value.predicted_value),
            "confidence_low": projection_line(value.confidence_low),
            "confidence_high": projection_line(value.confidence_high),
        }
        for key, value in projected["predictions"].items()
    }


def _fetch_match_events(
    provider: str,
    slug: str,
    event_id: str,
    home_team: str,
    away_team: str,
) -> dict[str, Any]:
    key = api_football_key()
    if key and provider == "apifootball" and event_id:
        return _fetch_api_football_events(event_id, home_team, away_team, key)
    if provider == "espn" and slug and event_id:
        return _fetch_espn_events(slug, event_id, home_team, away_team)
    if key and event_id.isdigit():
        return _fetch_api_football_events(event_id, home_team, away_team, key)
    return {
        "state": "pre_match",
        "status": "Scheduled",
        "minute_label": "0'",
        "period": 0,
        "live_score": None,
        "events": [],
        "event_source": "pre_match",
    }


def _fetch_espn_events(slug: str, event_id: str, home_team: str, away_team: str) -> dict[str, Any]:
    import httpx

    summary_url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/summary"
    plays_url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/playbyplay"
    with httpx.Client(headers=ESPN_HEADERS, timeout=20.0, follow_redirects=True) as client:
        summary_response = client.get(summary_url, params={"event": event_id})
        plays_response = client.get(plays_url, params={"event": event_id})
    summary: dict[str, Any] = summary_response.json() if summary_response.status_code == 200 else {}
    plays: dict[str, Any] = plays_response.json() if plays_response.status_code == 200 else {}
    if summary_response.status_code >= 400 and plays_response.status_code >= 400:
        raise RuntimeError(f"ESPN summary returned {summary_response.status_code}")
    state, status, minute_label, period, live_score = _espn_match_state(summary, home_team, away_team)
    events = extract_timeline_events(summary, home_team, away_team)
    extra = extract_timeline_events(plays, home_team, away_team)
    if extra:
        events = with_running_totals([{**event, "_order": index} for index, event in enumerate([*events, *extra])])
        events = _dedupe_stamped(events)
    if state == "pre":
        return {
            "state": "pre_match",
            "status": "Scheduled",
            "minute_label": "0'",
            "period": 0,
            "live_score": None,
            "events": [],
            "event_source": "espn",
            "corners": None,
        }
    return {
        "state": "live",
        "status": status,
        "minute_label": minute_label,
        "period": period,
        "live_score": live_score,
        "events": events,
        "event_source": "espn",
        "corners": _corner_totals_from_summary(summary),
    }


def _dedupe_stamped(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str, str, str]] = set()
    unique: list[dict[str, Any]] = []
    for event in events:
        identity = (event["minute_label"], event["team"], event["event_type"], event["player_name"].casefold())
        if identity in seen:
            continue
        seen.add(identity)
        unique.append(event)
    return with_running_totals([{**event, "_order": index} for index, event in enumerate(unique)])


def _espn_match_state(
    payload: dict[str, Any],
    home_team: str,
    away_team: str,
) -> tuple[str, str, str, int, str | None]:
    header = ((payload.get("header") or {}).get("competitions") or [{}])[0]
    status_block = header.get("status") or {}
    type_block = status_block.get("type") or {}
    state = str(type_block.get("state") or "")
    status = map_espn_status(state, bool(type_block.get("completed")))
    clock = str(status_block.get("displayClock") or "")
    detail = str(type_block.get("shortDetail") or type_block.get("detail") or "")
    minute_label = clock or detail or ("FT" if status == "Final" else "0'")
    if status == "Final" and not clock:
        minute_label = "FT"
    try:
        period = int(status_block.get("period") or 0)
    except (TypeError, ValueError):
        period = 0
    home_side, away_side = _header_sides(header.get("competitors") or [], home_team, away_team)
    home_goals = parse_number((home_side or {}).get("score"))
    away_goals = parse_number((away_side or {}).get("score"))
    live_score = None
    if status in {"Live", "Final"} and home_goals is not None and away_goals is not None:
        live_score = f"{int(home_goals)}-{int(away_goals)}"
    return state, status, minute_label, period, live_score


def _header_sides(competitors: list[dict[str, Any]], home_team: str, away_team: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    home = away = None
    for competitor in competitors:
        marker = str(competitor.get("homeAway") or "")
        if marker == "home":
            home = competitor
        elif marker == "away":
            away = competitor
    if home is None or away is None:
        for competitor in competitors:
            name = str((competitor.get("team") or {}).get("displayName") or "")
            side = _side(name, home_team, away_team)
            if side == "home":
                home = competitor
            elif side == "away":
                away = competitor
    return home, away


def _fetch_api_football_events(event_id: str, home_team: str, away_team: str, key: str) -> dict[str, Any]:
    import httpx

    headers = {"x-apisports-key": key}
    with httpx.Client(base_url=API_FOOTBALL_BASE, headers=headers, timeout=20.0, follow_redirects=True) as client:
        events_response = client.get("/fixtures/events", params={"fixture": event_id})
        fixture_response = client.get("/fixtures", params={"id": event_id})
    if events_response.status_code >= 400:
        raise RuntimeError(f"API-Football events returned {events_response.status_code}")
    events_payload = events_response.json()
    fixture_payload = fixture_response.json() if fixture_response.status_code == 200 else {}
    status, minute_label, live_score = _api_fixture_state(fixture_payload, home_team, away_team)
    if status == "Scheduled":
        return {
            "state": "pre_match",
            "status": "Scheduled",
            "minute_label": "0'",
            "period": 0,
            "live_score": None,
            "events": [],
            "event_source": "api-football",
        }
    events = extract_timeline_events(events_payload, home_team, away_team)
    return {
        "state": "live",
        "status": status,
        "minute_label": minute_label,
        "period": 1 if status == "Live" else 2,
        "live_score": live_score,
        "events": events,
        "event_source": "api-football",
    }


def _api_fixture_state(payload: dict[str, Any], home_team: str, away_team: str) -> tuple[str, str, str | None]:
    rows = payload.get("response") or []
    if not rows:
        return "Scheduled", "0'", None
    item = rows[0]
    fixture = item.get("fixture") or {}
    status_block = fixture.get("status") or {}
    short = str(status_block.get("short") or "NS")
    status = map_api_status(short)
    elapsed = status_block.get("elapsed")
    extra = status_block.get("extra")
    minute, _stoppage, label = parse_clock_label(elapsed if elapsed is not None else 0, extra)
    if status == "Final":
        label = "FT"
    elif status == "Scheduled":
        label = "0'"
    goals = item.get("goals") or {}
    home_goals = parse_number(goals.get("home"))
    away_goals = parse_number(goals.get("away"))
    live_score = None
    if status in {"Live", "Final"} and home_goals is not None and away_goals is not None:
        live_score = f"{int(home_goals)}-{int(away_goals)}"
    if not home_team and not away_team:
        return status, label, live_score
    return status, label, live_score


def build_nba_tracker(db: Session) -> dict[str, Any]:
    """Return today's live and finished NBA games with rotation prop pace."""
    try:
        games = [game for game in fetch_scoreboard_games() if _tracked_nba_status(game)]
    except Exception as exc:
        raise RuntimeError(f"Could not load the NBA scoreboard: {exc}") from exc
    logs = read_frame(db, NbaPlayerGame)
    team_games = read_frame(db, NbaGame)
    rotation = rotation_player_names(logs) if not logs.empty else set()
    canonical = {normalize_person(name): name for name in rotation}
    boxes = _load_box_scores(games)
    assignments = _prop_assignments(games, boxes, canonical)
    lines = project_prop_lines(logs, team_games, assignments, date.today())
    payload_games = [
        _nba_game_payload(game, boxes.get(str(game.get("gameId") or "")), canonical, lines)
        for game in games
    ]
    return {
        "game_date": date.today().isoformat(),
        "games": payload_games,
        "disclaimer": DISCLAIMER,
    }


def _tracked_nba_status(game: dict[str, Any]) -> bool:
    try:
        code = int(game.get("gameStatus") or 1)
    except (TypeError, ValueError):
        return False
    return scoreboard_status(code) in {"Live", "Final"}


def _load_box_scores(games: list[dict[str, Any]]) -> dict[str, dict[str, Any] | None]:
    tracked = [game for game in games if str(game.get("gameId") or "")]
    if not tracked:
        return {}

    def load(game: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        game_id = str(game.get("gameId") or "")
        home = str((game.get("homeTeam") or {}).get("teamTricode") or "")
        away = str((game.get("awayTeam") or {}).get("teamTricode") or "")
        try:
            from nba_api.live.nba.endpoints.boxscore import BoxScore

            box = BoxScore(game_id, timeout=NBA_API_TIMEOUT)
            payload = box.game.get_dict() if box.game is not None else None
            if isinstance(payload, dict):
                return game_id, payload
        except Exception as exc:
            if not nba_request_failed(exc):
                return game_id, None
        try:
            return game_id, fetch_espn_live_box(game_id, home_team=home, away_team=away)
        except Exception:
            return game_id, None

    with ThreadPoolExecutor(max_workers=6) as pool:
        return dict(pool.map(load, tracked))


def _prop_assignments(
    games: list[dict[str, Any]],
    boxes: dict[str, dict[str, Any] | None],
    canonical: dict[str, str],
) -> list[dict[str, Any]]:
    assignments: list[dict[str, Any]] = []
    seen: set[str] = set()
    for game in games:
        game_id = str(game.get("gameId") or "")
        box = boxes.get(game_id) or game
        home = str((box.get("homeTeam") or game.get("homeTeam") or {}).get("teamTricode") or "")
        away = str((box.get("awayTeam") or game.get("awayTeam") or {}).get("teamTricode") or "")
        for team_code, player in _box_players(box):
            name = _tracked_name(_player_display(player), canonical)
            if name is None or name in seen:
                continue
            if not _is_tracked(player):
                continue
            seen.add(name)
            assignments.append(
                {
                    "player": name,
                    "opponent": away if team_code == home else home,
                    "is_home": team_code == home,
                }
            )
    return assignments


_LINE_CACHE: dict[tuple[object, ...], dict[str, dict[str, Any]]] = {}


def project_prop_lines(
    logs: pd.DataFrame,
    team_games: pd.DataFrame,
    assignments: list[dict[str, Any]],
    game_date: date,
) -> dict[str, dict[str, Any]]:
    """Project PTS, REB, AST, 3PM, and PRA for each tracked player in one feature pass."""
    if not assignments:
        return {}
    if logs.empty:
        return {str(item["player"]): _zero_lines() for item in assignments}
    cache_key = (
        game_date.isoformat(),
        int(len(logs)),
        tuple(sorted((str(item["player"]), str(item["opponent"]), bool(item["is_home"])) for item in assignments)),
    )
    cached = _LINE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        lines = _project_with_model(logs, team_games, assignments, game_date)
    except Exception:
        lines = {str(item["player"]): _baseline_lines(logs, str(item["player"])) for item in assignments}
    _LINE_CACHE[cache_key] = lines
    return lines


def _project_with_model(
    logs: pd.DataFrame,
    team_games: pd.DataFrame,
    assignments: list[dict[str, Any]],
    game_date: date,
) -> dict[str, dict[str, Any]]:
    import numpy as np

    known = set(logs["player"].astype(str))
    placeholders: list[dict[str, Any]] = []
    targets: list[dict[str, Any]] = []
    for item in assignments:
        player = str(item["player"])
        if player not in known:
            continue
        history = logs.loc[logs["player"] == player].copy()
        history["game_date"] = pd.to_datetime(history["game_date"])
        placeholder = {column: np.nan for column in logs.columns}
        placeholder["player"] = player
        placeholder["game_date"] = game_date
        placeholder["opponent"] = item["opponent"]
        placeholder["is_home"] = bool(item["is_home"])
        placeholder["team"] = history.sort_values("game_date", kind="mergesort").iloc[-1]["team"]
        if "teammates_out" in placeholder:
            placeholder["teammates_out"] = ""
        placeholders.append(placeholder)
        targets.append(item)
    if not placeholders:
        return {str(item["player"]): _baseline_lines(logs, str(item["player"])) for item in assignments}
    combined = pd.concat([logs, pd.DataFrame(placeholders)], ignore_index=True)
    featured = build_nba_feature_frame(combined, team_games)
    featured["game_date"] = pd.to_datetime(featured["game_date"])
    bundle = get_bundle("nba")
    day = pd.Timestamp(game_date)
    lines: dict[str, dict[str, Any]] = {}
    for item in targets:
        player = str(item["player"])
        row = featured.loc[(featured["player"] == player) & (featured["game_date"] == day)].tail(1).copy()
        if row.empty:
            lines[player] = _baseline_lines(logs, player)
            continue
        prior = featured.loc[~((featured["player"] == player) & (featured["game_date"] == day))]
        for column in ("projected_minutes", "opp_def_rating"):
            if column in row.columns and row[column].isna().any():
                fallback = prior[column].mean(skipna=True) if column in prior.columns else np.nan
                row[column] = row[column].fillna(0.0 if pd.isna(fallback) else float(fallback))
        markets: dict[str, float] = {}
        try:
            for stat in TRACKER_MARKETS:
                markets[stat] = projection_line(project_nba_from_row(row, stat, bundle).predicted_value)
        except (FileNotFoundError, ValueError, KeyError):
            lines[player] = _baseline_lines(logs, player)
            continue
        expected = float(row.iloc[0]["projected_minutes"]) if "projected_minutes" in row.columns else 0.0
        if not math.isfinite(expected) or expected <= 0:
            expected = _baseline_lines(logs, player)["projected_minutes"]
        lines[player] = {"lines": markets, "projected_minutes": round(expected, 1)}
    for item in assignments:
        player = str(item["player"])
        lines.setdefault(player, _baseline_lines(logs, player))
    return lines


def _baseline_lines(logs: pd.DataFrame, player: str) -> dict[str, Any]:
    history = logs.loc[logs["player"].astype(str) == player] if not logs.empty else logs
    if history.empty:
        return _zero_lines()
    recent = history.tail(10)
    markets = {
        stat: projection_line(pd.to_numeric(recent[column], errors="coerce").mean())
        for stat, column in STAT_COLUMNS.items()
    }
    markets["PRA"] = projection_line(markets["PTS"] + markets["REB"] + markets["AST"])
    minutes = float(pd.to_numeric(recent["minutes"], errors="coerce").mean())
    return {"lines": markets, "projected_minutes": round(minutes if math.isfinite(minutes) else 0.0, 1)}


def _zero_lines() -> dict[str, Any]:
    return {"lines": {stat: 0.0 for stat in TRACKER_MARKETS}, "projected_minutes": 0.0}


def _nba_game_payload(
    game: dict[str, Any],
    box: dict[str, Any] | None,
    canonical: dict[str, str],
    lines: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    source = box or game
    status = scoreboard_status(int(game.get("gameStatus") or source.get("gameStatus") or 1))
    period = int(source.get("period") or game.get("period") or 0)
    clock = clock_display(source.get("gameClock") or game.get("gameClock"))
    status_text = game_status_label(status, period, clock, str(game.get("gameStatusText") or source.get("gameStatusText") or ""))
    home = source.get("homeTeam") or game.get("homeTeam") or {}
    away = source.get("awayTeam") or game.get("awayTeam") or {}
    players = []
    if box is None:
        player_rows: list[dict[str, Any]] = []
        error = "Box score unavailable"
    else:
        player_rows = _tracked_player_rows(source, canonical, lines, finished=status == "Final")
        error = None
    for row in player_rows:
        players.append(row)
    return {
        "game_id": str(game.get("gameId") or ""),
        "status": status,
        "status_text": status_text,
        "period": period,
        "game_clock": clock,
        "home_team": str(home.get("teamTricode") or ""),
        "away_team": str(away.get("teamTricode") or ""),
        "home_score": int(home.get("score") or 0),
        "away_score": int(away.get("score") or 0),
        "players": players,
        "error": error,
    }


def _tracked_player_rows(
    box: dict[str, Any],
    canonical: dict[str, str],
    lines: dict[str, dict[str, Any]],
    *,
    finished: bool,
) -> list[dict[str, Any]]:
    home = str((box.get("homeTeam") or {}).get("teamTricode") or "")
    rows: list[dict[str, Any]] = []
    for team_code, player in _box_players(box):
        display = _player_display(player)
        canonical_name = _tracked_name(display, canonical)
        if canonical_name is None or not _is_tracked(player):
            continue
        profile = lines.get(canonical_name) or _zero_lines()
        stats = player.get("statistics") or {}
        current = {
            "PTS": float(stats.get("points") or 0),
            "REB": float(stats.get("reboundsTotal") or 0),
            "AST": float(stats.get("assists") or 0),
            "3PM": float(stats.get("threePointersMade") or 0),
        }
        current["PRA"] = current["PTS"] + current["REB"] + current["AST"]
        minutes = parse_iso_minutes(stats.get("minutes"))
        expected = float(profile["projected_minutes"])
        markets = []
        for stat in TRACKER_MARKETS:
            line = float(profile["lines"][stat])
            projected = live_pace(current[stat], minutes, expected, finished=finished, fallback=line)
            markets.append(
                {
                    "stat": stat,
                    "current": round(current[stat], 1),
                    "line": line,
                    "projected_final": projected,
                    "status": prop_status(current[stat], line, projected),
                }
            )
        rows.append(
            {
                "player": canonical_name,
                "player_id": player_slug(canonical_name),
                "team": team_code,
                "is_home": team_code == home,
                "minutes": round(minutes, 1),
                "projected_minutes": expected,
                "markets": markets,
            }
        )
    rows.sort(key=lambda item: (-item["minutes"], item["player"]))
    return rows


def _box_players(box: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    rows: list[tuple[str, dict[str, Any]]] = []
    for side in ("homeTeam", "awayTeam"):
        team = box.get(side) or {}
        code = str(team.get("teamTricode") or "")
        for player in team.get("players") or []:
            if isinstance(player, dict):
                rows.append((code, player))
    return rows


def _player_display(player: dict[str, Any]) -> str:
    return str(player.get("name") or f"{player.get('firstName') or ''} {player.get('familyName') or ''}").strip()


def _tracked_name(display: str, canonical: dict[str, str]) -> str | None:
    """Use the stored rotation name, or the box-score name when no rotation exists."""
    if not display:
        return None
    matched = canonical.get(normalize_person(display))
    if matched:
        return matched
    if not canonical:
        return display
    return None


def _is_tracked(player: dict[str, Any]) -> bool:
    """Keep starters and anyone who has already checked into the game."""
    stats = player.get("statistics") or {}
    minutes = parse_iso_minutes(stats.get("minutes"))
    starter = str(player.get("starter") or "") == "1"
    on_court = str(player.get("oncourt") or "") == "1"
    played = str(player.get("played") or "") == "1"
    return minutes > 0 or starter or on_court or played


def _iso(value: object) -> str:
    try:
        return normalize_match_date(value).isoformat()
    except (TypeError, ValueError):
        return str(value)[:10]


def _as_date(value: object) -> date:
    return normalize_match_date(value)


def _blank(value: object) -> str | None:
    text = str(value or "").strip()
    return text or None
