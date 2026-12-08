"""Soccer fixtures, live shots and fouls, and a cache of completed matches.

When `API_FOOTBALL_KEY` is set, fixtures and statistics come from API-Football.
Otherwise the same records are read from ESPN's public scoreboard and match
summary JSON, so the app works with no key. Completed matches are written once.
Live scoreboards are polled at most once every 90 seconds.
"""

from __future__ import annotations

import asyncio
import gc
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, timezone
from typing import Any

import httpx
from sqlalchemy import delete, func, or_
from sqlalchemy.orm import Session

from etl.competitions import BY_API_ID, BY_SLUG, COMPETITIONS, LIVE_POLL_SECONDS, Competition, slugify
from etl.config import api_football_key
from etl.referee_resolver import resolve_missing_referees
from models import ScheduledMatchup, SoccerMatch, SyncCursor

ESPN_HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
API_FOOTBALL_BASE = "https://v3.football.api-sports.io"
UNLISTED_REFEREE = "Unlisted"
UPCOMING_DAYS = 7
RECENT_FALLBACK_DAYS = 7
ESPN_CONCURRENCY = 2
REGULAR_START_RATE = 0.60
MIN_REGULAR_SAMPLE = 3
HISTORICAL_CORNER_FALLBACK = 5.0
STARTER_LOOKBACK = 10
CONTEXT_BACKFILL_LIMIT = 20


@dataclass(frozen=True)
class SoccerInjury:
    """One unavailable player from a pre-match injury or suspension list."""

    player_name: str
    status: str
    reason: str = ""


@dataclass(frozen=True)
class SoccerPlayerBox:
    """One player's counting stats and whether they started."""

    name: str
    starter: bool = False
    shots: float = 0.0
    fouls: float = 0.0
    red_cards: int = 0


@dataclass(frozen=True)
class SoccerTeamSheet:
    """Formation, availability, and player box stats for one side."""

    formation: str | None = None
    red_cards: int = 0
    possession: float | None = None
    injuries: tuple[SoccerInjury, ...] = ()
    starters: tuple[str, ...] = ()
    bench: tuple[str, ...] = ()
    players: tuple[SoccerPlayerBox, ...] = ()


@dataclass(frozen=True)
class SoccerFixture:
    """One match, with live or final counting stats when they have been fetched."""

    cache_key: str
    competition: str
    game_date: date
    home_team: str
    away_team: str
    referee: str
    status: str
    live_score: str = ""
    home_goals: float | None = None
    away_goals: float | None = None
    home_shots: float | None = None
    away_shots: float | None = None
    home_shots_on_target: float | None = None
    away_shots_on_target: float | None = None
    home_fouls: float | None = None
    away_fouls: float | None = None
    home_corners: float | None = None
    away_corners: float | None = None
    home_xg: float | None = None
    away_xg: float | None = None
    event_id: str = ""
    provider: str = "espn"
    stats_checked: bool = False
    kickoff: datetime | None = None
    home_sheet: SoccerTeamSheet = SoccerTeamSheet()
    away_sheet: SoccerTeamSheet = SoccerTeamSheet()

    @property
    def has_box_score(self) -> bool:
        values = (self.home_shots, self.away_shots, self.home_fouls, self.away_fouls)
        return all(value is not None for value in values)


def live_poll_is_due(
    polled_at: datetime | None,
    now: datetime,
    seconds: int = LIVE_POLL_SECONDS,
) -> bool:
    """Return whether a live scoreboard poll is allowed."""
    if polled_at is None:
        return True
    left = polled_at if polled_at.tzinfo else polled_at.replace(tzinfo=timezone.utc)
    right = now if now.tzinfo else now.replace(tzinfo=timezone.utc)
    return (right - left).total_seconds() >= seconds


def cached_fixture_keys(match_ids: list[str]) -> set[str]:
    """Recover fixture cache keys from stored team-row ids.

    A stored id looks like `espn:eng.1:401878749:chelsea`. The cache key is
    everything before the final team slug.
    """
    keys: set[str] = set()
    for match_id in match_ids:
        if match_id.startswith(("espn:", "apifootball:")) and ":" in match_id:
            keys.add(match_id.rsplit(":", 1)[0])
    return keys


def football_season(day: date) -> int:
    """API-Football season year. In December 2026 the season is 2026."""
    return day.year if day.month >= 7 else day.year - 1


def scoreboard_dates(today: date) -> str:
    """ESPN scoreboard range covering yesterday through tomorrow.

    Callers send this `YYYYMMDD-YYYYMMDD` value as `?dates=`. When ESPN
    rejects the range, the same dates are loaded from each `YYYYMM` month
    scoreboard and clipped to the window.
    """
    start = today - timedelta(days=1)
    end = today + timedelta(days=1)
    return f"{start.strftime('%Y%m%d')}-{end.strftime('%Y%m%d')}"


def months_covering(dates_param: str) -> list[str]:
    """Calendar months, as `YYYYMM`, touched by a `YYYYMMDD-YYYYMMDD` range."""
    start_text, end_text = dates_param.split("-", 1)
    start = datetime.strptime(start_text, "%Y%m%d").date()
    end = datetime.strptime(end_text, "%Y%m%d").date()
    months: list[str] = []
    cursor = date(start.year, start.month, 1)
    while cursor <= end:
        months.append(f"{cursor.year}{cursor.month:02d}")
        if cursor.month == 12:
            cursor = date(cursor.year + 1, 1, 1)
        else:
            cursor = date(cursor.year, cursor.month + 1, 1)
    return months


def event_in_date_range(event: dict[str, Any], dates_param: str) -> bool:
    """Keep a scoreboard event whose UTC or local kickoff is inside the range."""
    start_text, end_text = dates_param.split("-", 1)
    start = datetime.strptime(start_text, "%Y%m%d").date()
    end = datetime.strptime(end_text, "%Y%m%d").date()
    kickoff = str(event.get("date") or "")
    if not kickoff:
        competitions = event.get("competitions") or []
        if competitions:
            kickoff = str((competitions[0] or {}).get("date") or "")
    if not kickoff:
        return False
    return dates_overlap_window(kickoff, start, end)


def kickoff_calendar_dates(value: object) -> tuple[date, date]:
    """Return `(utc_date, local_date)` for a kickoff or a plain calendar date."""
    moment = _parse_kickoff(value)
    if moment is None:
        day = _plain_date(value)
        return day, day
    return moment.astimezone(timezone.utc).date(), moment.astimezone().date()


def normalize_match_date(value: object) -> date:
    """Calendar date stored in SQLite, taken from the UTC kickoff.

    `2026-12-05T23:30:00Z` is 5 December, so a later local clock cannot hide
    the match from that day's slate.
    """
    utc_day, _local_day = kickoff_calendar_dates(value)
    return utc_day


def stored_date_text(value: object) -> str:
    """String form of a stored date or kickoff, safe for a prefix comparison."""
    if value is None:
        return ""
    if isinstance(value, float) and value != value:
        return ""
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    text = str(value).strip()
    if text.lower() in {"", "nat", "none", "nan", "null"}:
        return ""
    return text


def matches_target_date(value: object, target: str, kickoff_time: object = None) -> bool:
    """True when a stored date or ISO kickoff begins with `YYYY-MM-DD`."""
    if not target:
        return False
    if stored_date_text(value).startswith(target):
        return True
    return stored_date_text(kickoff_time).startswith(target)


def format_kickoff_iso(value: datetime | None) -> str:
    """UTC kickoff as `YYYY-MM-DDTHH:MM:SSZ`, or an empty string."""
    if value is None:
        return ""
    moment = value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def slate_match_date(value: object, today: date) -> date:
    """Prefer today's date when either the UTC or local kickoff date is today."""
    utc_day, local_day = kickoff_calendar_dates(value)
    if today in {utc_day, local_day}:
        return today
    return local_day


def dates_overlap_window(value: object, start: date, end: date) -> bool:
    """True when the UTC date or the local date falls inside the window."""
    utc_day, local_day = kickoff_calendar_dates(value)
    return any(start <= day <= end for day in (utc_day, local_day))


def merge_referee(existing: str | None, incoming: str | None, status: str) -> str:
    """Keep a real referee, and let a Scheduled fixture replace Unlisted."""
    current = str(existing or "").strip()
    updated = str(incoming or "").strip()
    if status == "Scheduled" and not _referee_missing(updated):
        return updated
    if _referee_missing(updated) and not _referee_missing(current):
        return current
    if _referee_missing(updated):
        return current or UNLISTED_REFEREE
    return updated


def map_espn_status(state: str, completed: bool) -> str:
    """Map an ESPN status state onto Scheduled, Live, or Final."""
    if state == "in":
        return "Live"
    if state == "post" or completed:
        return "Final"
    return "Scheduled"


def map_api_status(short: str) -> str:
    """Map an API-Football status code onto Scheduled, Live, or Final."""
    code = short.upper()
    if code in {"1H", "HT", "2H", "ET", "BT", "P", "LIVE", "INT"}:
        return "Live"
    if code in {"FT", "AET", "PEN"}:
        return "Final"
    return "Scheduled"


def parse_number(value: object) -> float | None:
    """Parse a stat that may be a number, a display string, or missing."""
    if isinstance(value, dict):
        value = value.get("displayValue", value.get("value"))
    if value is None:
        return None
    text = str(value).strip().replace("%", "")
    if text in {"", "-", "None", "null"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _stat_corner(stats: dict[str, float | None]) -> float | None:
    """Read ESPN's corner count from ``wonCorners`` or ``corners``."""
    for name in ("wonCorners", "corners", "cornerKicks"):
        value = stats.get(name)
        if value is not None:
            return value
    return None


def historical_corner_count(value: float | None) -> float:
    """Corners stored on a completed match, or 5.0 when the feed omitted them."""
    if value is None:
        return HISTORICAL_CORNER_FALLBACK
    return float(value)


def parse_espn_event(competition: Competition, event: dict[str, Any]) -> SoccerFixture:
    """Build a fixture from one ESPN scoreboard event, without shot counts."""
    block = (event.get("competitions") or [{}])[0]
    status_block = ((block.get("status") or event.get("status") or {}).get("type") or {})
    status = map_espn_status(str(status_block.get("state") or ""), bool(status_block.get("completed")))
    home, away = _sides(block.get("competitors") or [])
    home_name = _team_name(home)
    away_name = _team_name(away)
    home_goals = parse_number((home or {}).get("score"))
    away_goals = parse_number((away or {}).get("score"))
    live_score = ""
    if status in {"Live", "Final"} and home_goals is not None and away_goals is not None:
        live_score = f"{_whole(home_goals)}-{_whole(away_goals)}"
    event_id = str(event.get("id") or block.get("id") or "")
    kickoff_text = str(event.get("date") or block.get("date") or "")
    referee = _referee_from_block(block) or UNLISTED_REFEREE
    return SoccerFixture(
        cache_key=f"espn:{competition.slug}:{event_id}",
        competition=competition.slug,
        game_date=normalize_match_date(kickoff_text) if kickoff_text else date.today(),
        home_team=home_name,
        away_team=away_name,
        referee=referee,
        status=status,
        live_score=live_score,
        home_goals=home_goals,
        away_goals=away_goals,
        event_id=event_id,
        provider="espn",
        kickoff=_parse_kickoff(kickoff_text),
    )


def parse_espn_summary(fixture: SoccerFixture, payload: dict[str, Any]) -> SoccerFixture:
    """Copy shots, fouls, formation, injuries, and the referee out of an ESPN summary."""
    teams = ((payload.get("boxscore") or {}).get("teams") or [])
    by_side: dict[str, dict[str, float | None]] = {}
    for team in teams:
        side = str(team.get("homeAway") or "")
        stats = {
            str(item.get("name")): parse_number(item.get("displayValue", item.get("value")))
            for item in team.get("statistics") or []
        }
        by_side[side] = stats
    home = by_side.get("home") or {}
    away = by_side.get("away") or {}
    header = (payload.get("header") or {}).get("competitions") or [{}]
    header_block = header[0] if header else {}
    home_side, away_side = _sides(header_block.get("competitors") or [])
    home_goals = parse_number((home_side or {}).get("score"))
    away_goals = parse_number((away_side or {}).get("score"))
    if home_goals is None:
        home_goals = fixture.home_goals
    if away_goals is None:
        away_goals = fixture.away_goals
    status_block = (header_block.get("status") or {}).get("type") or {}
    status = fixture.status
    if status_block:
        status = map_espn_status(str(status_block.get("state") or ""), bool(status_block.get("completed")))
    game_info = payload.get("gameInfo") or {}
    referee = (
        _referee_from_officials(game_info.get("officials"))
        or _referee_from_officials(header_block.get("officials"))
        or fixture.referee
    )
    live_score = fixture.live_score
    if status in {"Live", "Final"} and home_goals is not None and away_goals is not None:
        live_score = f"{_whole(home_goals)}-{_whole(away_goals)}"
    home_sheet, away_sheet = parse_espn_team_sheets(payload, fixture.home_team, fixture.away_team)
    home_sheet = _merge_sheet_stats(home_sheet, home)
    away_sheet = _merge_sheet_stats(away_sheet, away)
    return replace(
        fixture,
        status=status,
        referee=referee or UNLISTED_REFEREE,
        live_score=live_score,
        home_goals=home_goals,
        away_goals=away_goals,
        home_shots=home.get("totalShots"),
        away_shots=away.get("totalShots"),
        home_shots_on_target=home.get("shotsOnTarget"),
        away_shots_on_target=away.get("shotsOnTarget"),
        home_fouls=home.get("foulsCommitted"),
        away_fouls=away.get("foulsCommitted"),
        home_corners=_stat_corner(home),
        away_corners=_stat_corner(away),
        home_xg=home.get("expectedGoals"),
        away_xg=away.get("expectedGoals"),
        home_sheet=home_sheet,
        away_sheet=away_sheet,
    )


def parse_espn_team_sheets(
    payload: dict[str, Any],
    home_team: str,
    away_team: str,
) -> tuple[SoccerTeamSheet, SoccerTeamSheet]:
    """Extract formations, injuries, and starting XI vs substitutes from a summary."""
    injuries = parse_espn_injuries(payload)
    sheets: dict[str, SoccerTeamSheet] = {"home": SoccerTeamSheet(), "away": SoccerTeamSheet()}
    for roster in payload.get("rosters") or []:
        if not isinstance(roster, dict):
            continue
        side = str(roster.get("homeAway") or "").casefold()
        if side not in sheets:
            team_name = _team_name(roster)
            side = _side_for_team(team_name, home_team, away_team)
        if side not in sheets:
            continue
        players = _roster_players(roster.get("roster") or [])
        starters = tuple(player.name for player in players if player.starter)
        bench = tuple(player.name for player in players if not player.starter)
        team_name = _team_name(roster) or (home_team if side == "home" else away_team)
        formation = str(roster.get("formation") or "").strip() or None
        team_injuries = injuries.get(side) or injuries.get(team_name.casefold()) or ()
        sheets[side] = SoccerTeamSheet(
            formation=formation,
            red_cards=sum(player.red_cards for player in players),
            injuries=tuple(team_injuries),
            starters=starters,
            bench=bench,
            players=players,
        )
    home_injuries = injuries.get("home") or injuries.get(home_team.casefold()) or ()
    away_injuries = injuries.get("away") or injuries.get(away_team.casefold()) or ()
    if home_injuries and not sheets["home"].injuries:
        sheets["home"] = replace(sheets["home"], injuries=tuple(home_injuries))
    if away_injuries and not sheets["away"].injuries:
        sheets["away"] = replace(sheets["away"], injuries=tuple(away_injuries))
    return sheets["home"], sheets["away"]


def parse_espn_injuries(payload: dict[str, Any]) -> dict[str, tuple[SoccerInjury, ...]]:
    """Group ESPN injury rows by home/away side or team name."""
    grouped: dict[str, list[SoccerInjury]] = {}
    for group in payload.get("injuries") or []:
        if not isinstance(group, dict):
            continue
        team = group.get("team") if isinstance(group.get("team"), dict) else {}
        team_name = str(
            team.get("displayName") or team.get("name") or group.get("displayName") or group.get("name") or ""
        ).strip()
        side = str(group.get("homeAway") or "").casefold()
        keys = [key for key in (side, team_name.casefold()) if key]
        rows = group.get("injuries") or group.get("items") or []
        if isinstance(group.get("athlete"), dict) or group.get("status"):
            rows = [group]
        for item in rows:
            injury = _injury_from_item(item)
            if injury is None:
                continue
            for key in keys or ["unknown"]:
                grouped.setdefault(key, []).append(injury)
    return {key: tuple(_unique_injuries(rows)) for key, rows in grouped.items()}


def load_espn_summary(slug: str, event_id: str) -> dict[str, Any]:
    """Fetch one ESPN match summary JSON document."""
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/summary"
    with httpx.Client(headers=ESPN_HEADERS, timeout=20.0, follow_redirects=True) as client:
        response = client.get(url, params={"event": event_id})
    if response.status_code != 200:
        raise RuntimeError(f"ESPN summary returned {response.status_code}")
    try:
        payload = response.json()
    except ValueError as exc:
        raise RuntimeError("ESPN summary was not JSON") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("ESPN summary was empty")
    return payload


def encode_json_list(value: Any) -> str:
    """Serialize a list for SQLite text columns."""
    if value is None:
        return "[]"
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return "[]"
        try:
            parsed = json.loads(text)
            return json.dumps(parsed, ensure_ascii=False)
        except json.JSONDecodeError:
            return json.dumps([item.strip() for item in text.split(",") if item.strip()], ensure_ascii=False)
    if isinstance(value, tuple):
        value = list(value)
    return json.dumps(value, ensure_ascii=False, default=_json_default)


def decode_json_list(value: object) -> list[Any]:
    """Parse a JSON list stored on a soccer match row."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    text = str(value).strip()
    if not text or text.lower() in {"none", "nan", "null"}:
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return [part.strip() for part in text.split(",") if part.strip()]
    if isinstance(parsed, list):
        return parsed
    return []


def regular_starters(prior_xi: list[list[str]] | tuple[tuple[str, ...], ...], *, rate: float = REGULAR_START_RATE) -> list[str]:
    """Players who started at least `rate` of the team's last 10 matches."""
    windows = [list(lineup) for lineup in prior_xi if lineup][-STARTER_LOOKBACK:]
    if len(windows) < MIN_REGULAR_SAMPLE:
        return []
    counts: dict[str, int] = {}
    for lineup in windows:
        seen: set[str] = set()
        for name in lineup:
            key = str(name).strip()
            if not key or key.casefold() in seen:
                continue
            seen.add(key.casefold())
            counts[key] = counts.get(key, 0) + 1
    games = len(windows)
    names = [name for name, count in counts.items() if count / games >= rate]
    names.sort(key=lambda name: (-counts[name], name))
    return names


def detect_missing_regulars(
    prior_xi: list[list[str]] | tuple[tuple[str, ...], ...],
    current_starters: list[str] | tuple[str, ...],
    sent_off: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    """Regular starters who did not start, plus regulars who were sent off."""
    regulars = regular_starters(prior_xi)
    current = {name.strip().casefold() for name in current_starters if str(name).strip()}
    missing = [name for name in regulars if name.casefold() not in current]
    regular_folded = {name.casefold() for name in regulars}
    for name in sent_off or []:
        cleaned = str(name).strip()
        if not cleaned or cleaned.casefold() not in regular_folded:
            continue
        if all(cleaned.casefold() != item.casefold() for item in missing):
            missing.append(cleaned)
    return missing


def parse_officials(payload: dict[str, Any]) -> str:
    """Return the head referee from an ESPN officials payload."""
    return _referee_from_officials(payload.get("items") or payload.get("officials") or [])


def parse_api_fixture(competition: Competition, item: dict[str, Any]) -> SoccerFixture:
    """Build a fixture from one API-Football fixture object."""
    fixture = item.get("fixture") or {}
    teams = item.get("teams") or {}
    goals = item.get("goals") or {}
    status = map_api_status(str((fixture.get("status") or {}).get("short") or "NS"))
    home_name = str((teams.get("home") or {}).get("name") or "")
    away_name = str((teams.get("away") or {}).get("name") or "")
    home_goals = parse_number(goals.get("home"))
    away_goals = parse_number(goals.get("away"))
    live_score = ""
    if status in {"Live", "Final"} and home_goals is not None and away_goals is not None:
        live_score = f"{_whole(home_goals)}-{_whole(away_goals)}"
    referee = str(fixture.get("referee") or "").split(",", maxsplit=1)[0].strip() or UNLISTED_REFEREE
    event_id = str(fixture.get("id") or "")
    kickoff_text = str(fixture.get("date") or "")
    return SoccerFixture(
        cache_key=f"apifootball:{competition.slug}:{event_id}",
        competition=competition.slug,
        game_date=normalize_match_date(kickoff_text) if kickoff_text else date.today(),
        home_team=home_name,
        away_team=away_name,
        referee=referee,
        status=status,
        live_score=live_score,
        home_goals=home_goals,
        away_goals=away_goals,
        event_id=event_id,
        provider="apifootball",
        kickoff=_parse_kickoff(kickoff_text),
    )


def apply_api_statistics(fixture: SoccerFixture, payload: dict[str, Any]) -> SoccerFixture:
    """Copy API-Football team statistics onto a fixture."""
    by_team: dict[str, dict[str, object]] = {}
    for block in payload.get("response") or []:
        name = str((block.get("team") or {}).get("name") or "")
        by_team[name] = {str(row.get("type")): row.get("value") for row in block.get("statistics") or []}

    def pick(team: str, label: str) -> float | None:
        return parse_number((by_team.get(team) or {}).get(label))

    home_possession = pick(fixture.home_team, "Ball Possession")
    away_possession = pick(fixture.away_team, "Ball Possession")
    home_reds = pick(fixture.home_team, "Red Cards")
    away_reds = pick(fixture.away_team, "Red Cards")
    return replace(
        fixture,
        home_shots=pick(fixture.home_team, "Total Shots"),
        away_shots=pick(fixture.away_team, "Total Shots"),
        home_shots_on_target=pick(fixture.home_team, "Shots on Goal"),
        away_shots_on_target=pick(fixture.away_team, "Shots on Goal"),
        home_fouls=pick(fixture.home_team, "Fouls"),
        away_fouls=pick(fixture.away_team, "Fouls"),
        home_corners=pick(fixture.home_team, "Corner Kicks"),
        away_corners=pick(fixture.away_team, "Corner Kicks"),
        home_xg=pick(fixture.home_team, "expected_goals"),
        away_xg=pick(fixture.away_team, "expected_goals"),
        home_sheet=replace(
            fixture.home_sheet,
            possession=home_possession,
            red_cards=int(round(home_reds)) if home_reds is not None else fixture.home_sheet.red_cards,
        ),
        away_sheet=replace(
            fixture.away_sheet,
            possession=away_possession,
            red_cards=int(round(away_reds)) if away_reds is not None else fixture.away_sheet.red_cards,
        ),
    )


def apply_api_lineups(fixture: SoccerFixture, payload: dict[str, Any]) -> SoccerFixture:
    """Copy formations and starting XI vs substitutes from API-Football lineups."""
    home_sheet = fixture.home_sheet
    away_sheet = fixture.away_sheet
    for block in payload.get("response") or []:
        team_name = str((block.get("team") or {}).get("name") or "")
        side = _side_for_team(team_name, fixture.home_team, fixture.away_team)
        if side not in {"home", "away"}:
            continue
        starters = tuple(
            _player_name(item.get("player") or item)
            for item in block.get("startXI") or []
            if _player_name(item.get("player") or item)
        )
        bench = tuple(
            _player_name(item.get("player") or item)
            for item in block.get("substitutes") or []
            if _player_name(item.get("player") or item)
        )
        players = tuple(
            SoccerPlayerBox(name=name, starter=True) for name in starters
        ) + tuple(SoccerPlayerBox(name=name, starter=False) for name in bench)
        formation = str(block.get("formation") or "").strip() or None
        sheet = home_sheet if side == "home" else away_sheet
        updated = replace(sheet, formation=formation or sheet.formation, starters=starters, bench=bench, players=players or sheet.players)
        if side == "home":
            home_sheet = updated
        else:
            away_sheet = updated
    return replace(fixture, home_sheet=home_sheet, away_sheet=away_sheet)


def apply_api_injuries(fixture: SoccerFixture, payload: dict[str, Any]) -> SoccerFixture:
    """Copy API-Football injury and suspension rows onto each team sheet."""
    home_rows: list[SoccerInjury] = list(fixture.home_sheet.injuries)
    away_rows: list[SoccerInjury] = list(fixture.away_sheet.injuries)
    for block in payload.get("response") or []:
        team_name = str((block.get("team") or {}).get("name") or "")
        player_name = _player_name(block.get("player") or {})
        if not player_name:
            continue
        reason = str(block.get("reason") or "").strip()
        kind = str(block.get("type") or "").strip()
        status = "Suspended" if _looks_suspended(kind, reason) else (kind or "Out")
        injury = SoccerInjury(player_name=player_name, status=status or "Out", reason=reason)
        side = _side_for_team(team_name, fixture.home_team, fixture.away_team)
        if side == "home":
            home_rows.append(injury)
        elif side == "away":
            away_rows.append(injury)
    return replace(
        fixture,
        home_sheet=replace(fixture.home_sheet, injuries=tuple(_unique_injuries(home_rows))),
        away_sheet=replace(fixture.away_sheet, injuries=tuple(_unique_injuries(away_rows))),
    )


def in_upcoming_window(game_day: date, status: str, today: date) -> bool:
    """Return whether a fixture belongs on the today-through-next-7-days slate."""
    if status == "Live":
        return True
    end = today + timedelta(days=UPCOMING_DAYS)
    return today <= game_day <= end


def has_upcoming_fixtures(fixtures: list[SoccerFixture], today: date) -> bool:
    """Return whether the slate has a live match or a scheduled match in the next week."""
    end = today + timedelta(days=UPCOMING_DAYS)
    return any(
        fixture.status == "Live" or (fixture.status == "Scheduled" and today <= fixture.game_date <= end)
        for fixture in fixtures
    )


def recent_completed_fixtures(session: Session, today: date) -> list[SoccerFixture]:
    """Rebuild the latest completed matches when the upcoming window is empty."""
    start = today - timedelta(days=RECENT_FALLBACK_DAYS)
    rows = (
        session.query(SoccerMatch)
        .filter(SoccerMatch.date <= today, SoccerMatch.date >= start)
        .all()
    )
    if not rows:
        latest = session.query(func.max(SoccerMatch.date)).filter(SoccerMatch.date <= today).scalar()
        if latest is None:
            return []
        rows = session.query(SoccerMatch).filter(SoccerMatch.date == latest).all()
    grouped: dict[str, list[SoccerMatch]] = {}
    for row in rows:
        grouped.setdefault(_fixture_cache_key(row.match_id), []).append(row)
    fixtures: list[SoccerFixture] = []
    for cache_key, sides in grouped.items():
        home = next((row for row in sides if row.is_home), None)
        away = next((row for row in sides if not row.is_home), None)
        if home is None:
            continue
        away_goals = away.goals if away is not None else 0.0
        fixtures.append(
            SoccerFixture(
                cache_key=cache_key,
                competition=home.competition or "",
                game_date=home.date,
                home_team=home.team,
                away_team=home.opponent,
                referee=home.referee or UNLISTED_REFEREE,
                status="Final",
                live_score=f"{_whole(home.goals)}-{_whole(away_goals)}",
                home_goals=float(home.goals),
                away_goals=float(away_goals),
                home_shots=float(home.shots),
                away_shots=float(away.shots) if away is not None else None,
                home_shots_on_target=float(home.shots_on_target),
                away_shots_on_target=float(away.shots_on_target) if away is not None else None,
                home_fouls=float(home.fouls),
                away_fouls=float(away.fouls) if away is not None else None,
                home_corners=float(home.corners),
                away_corners=float(away.corners) if away is not None else None,
                home_xg=float(home.xg),
                away_xg=float(away.xg) if away is not None else None,
                provider=cache_key.split(":", 1)[0] if ":" in cache_key else "espn",
            )
        )
    fixtures.sort(key=lambda fixture: (fixture.game_date, fixture.competition, fixture.home_team), reverse=True)
    return fixtures


def sync_soccer(session: Session, today: date | None = None, *, force: bool = False) -> dict[str, object]:
    """Cache completed matches and refresh today plus the next 7 days when the poll is due."""
    today = today or date.today()
    key = api_football_key()
    provider = "api-football" if key else "espn"
    _drop_sample_matches(session)
    cached = cached_fixture_keys([row[0] for row in session.query(SoccerMatch.match_id).all()])
    due = force or live_poll_is_due(_cursor_time(session, f"soccer-live:{provider}"), datetime.now(timezone.utc))
    if provider == "api-football":
        slate, added, skipped = _sync_api_football(session, today, cached, due, key)
    else:
        slate, added, skipped = _sync_espn(session, today, cached, due)
    used_fallback = False
    if due:
        slate = _fill_unlisted_referees(slate)
        if not has_upcoming_fixtures(slate, today):
            slate = recent_completed_fixtures(session, today)
            used_fallback = True
        _replace_slate(session, slate, today)
        _touch_cursor(session, f"soccer-live:{provider}", "polled")
    gc.collect()
    by_competition = count_fixtures_by_competition(session, today)
    slate_total = sum(by_competition.values())
    print(
        f"Soccer fixtures on {today.isoformat()}: "
        + ", ".join(f"{slug}={count}" for slug, count in by_competition.items()),
        flush=True,
    )
    return {
        "provider": provider,
        "live_polled": due,
        "throttled": not due,
        "matches_added": added,
        "matches_skipped": skipped,
        "cached_matches": len(cached) + added,
        "fixtures": slate_total,
        "slate_date": today.isoformat(),
        "fixtures_by_competition": by_competition,
        "used_recent_fallback": used_fallback,
    }


def count_fixtures_by_competition(session: Session, today: date) -> dict[str, int]:
    """Count stored soccer fixtures whose date or kickoff starts with `today`."""
    target = today.isoformat()
    counts = {competition.slug: 0 for competition in COMPETITIONS}
    rows = session.query(ScheduledMatchup).filter(ScheduledMatchup.sport == "soccer").all()
    for row in rows:
        kickoff = getattr(row, "kickoff_time", "")
        if not matches_target_date(row.game_date, target, kickoff):
            continue
        slug = str(row.competition or "")
        counts[slug] = counts.get(slug, 0) + 1
    return counts


def _sync_espn(
    session: Session,
    today: date,
    cached: set[str],
    live_due: bool,
) -> tuple[list[SoccerFixture], int, int]:
    dates = scoreboard_dates(today)
    jobs: list[tuple[Competition, str, date | None]] = []
    for competition in COMPETITIONS:
        # Yesterday is already inside the live scoreboard range.
        first_offset = 2 if live_due else 1
        for offset in range(first_offset, competition.history_days):
            day = today - timedelta(days=offset)
            if _day_is_complete(session, _day_key("espn", competition.slug, day)):
                continue
            jobs.append((competition, day.strftime("%Y%m%d"), day))
        if live_due:
            jobs.append((competition, dates, None))
    print(f"Fetching {len(jobs)} soccer scoreboards ({dates})...", flush=True)
    slate: list[SoccerFixture] = []
    pending: list[tuple[Competition, SoccerFixture]] = []
    pending_keys: set[str] = set()
    seen_slate: set[str] = set()
    finals_by_day: dict[tuple[str, date], list[str]] = {}
    for batch in _competition_batches(jobs):
        boards = _fetch_espn_boards(batch)
        _collect_espn_boards(
            boards,
            today,
            live_due,
            cached,
            slate,
            pending,
            pending_keys,
            seen_slate,
            finals_by_day,
        )
        del boards
        gc.collect()

    if live_due:
        for fixture in slate:
            if fixture.cache_key in pending_keys or not _needs_assigned_referee(fixture, today):
                continue
            competition = BY_SLUG.get(fixture.competition)
            if competition is None:
                continue
            pending.append((competition, fixture))
            pending_keys.add(fixture.cache_key)

    print(f"Fetching {len(pending)} soccer match summaries...", flush=True)
    enriched: list[SoccerFixture] = []
    for batch in _competition_batches(pending):
        enriched.extend(_enrich_espn(batch))
        gc.collect()
    added, skipped_keys = _store_completed(session, enriched, cached)
    if live_due:
        _backfill_espn_context(session)
    for (slug, day), final_ids in finals_by_day.items():
        if day >= today:
            continue
        resolved = all(final_id in cached or final_id in skipped_keys or final_id in added for final_id in final_ids)
        if resolved:
            _touch_cursor(session, _day_key("espn", slug, day), "complete")
    if live_due:
        slate = _overlay_live_stats(slate, enriched)
    return slate, len(added), len(skipped_keys)


def _competition_batches(items: list[Any]) -> list[list[Any]]:
    """Group scoreboard or summary jobs so only two competitions are in memory."""
    grouped: dict[str, list[Any]] = {}
    order: list[str] = []
    for item in items:
        slug = item[0].slug
        if slug not in grouped:
            order.append(slug)
            grouped[slug] = []
        grouped[slug].append(item)
    batches: list[list[Any]] = []
    for index in range(0, len(order), ESPN_CONCURRENCY):
        batch: list[Any] = []
        for slug in order[index : index + ESPN_CONCURRENCY]:
            batch.extend(grouped[slug])
        batches.append(batch)
    return batches


def _collect_espn_boards(
    boards: list[tuple[Competition, date | None, list[dict[str, Any]] | None]],
    today: date,
    live_due: bool,
    cached: set[str],
    slate: list[SoccerFixture],
    pending: list[tuple[Competition, SoccerFixture]],
    pending_keys: set[str],
    seen_slate: set[str],
    finals_by_day: dict[tuple[str, date], list[str]],
) -> None:
    """Fold one batch of scoreboards into the slate and the summary queue."""
    for competition, anchor, events in boards:
        if events is None:
            continue
        for event in events:
            fixture = parse_espn_event(competition, event)
            if not fixture.home_team or not fixture.away_team or not fixture.event_id:
                continue
            if _covers_slate(fixture, today) and fixture.cache_key not in seen_slate:
                slate.append(fixture)
                seen_slate.add(fixture.cache_key)
            if fixture.status == "Live" and live_due and fixture.cache_key not in pending_keys:
                pending.append((competition, fixture))
                pending_keys.add(fixture.cache_key)
            if fixture.status != "Final":
                continue
            bucket = anchor if anchor is not None else fixture.game_date
            finals_by_day.setdefault((competition.slug, bucket), []).append(fixture.cache_key)
            if fixture.cache_key in cached or fixture.cache_key in pending_keys:
                continue
            pending.append((competition, fixture))
            pending_keys.add(fixture.cache_key)
        if anchor is not None and (competition.slug, anchor) not in finals_by_day:
            finals_by_day[(competition.slug, anchor)] = []


def _sync_api_football(
    session: Session,
    today: date,
    cached: set[str],
    live_due: bool,
    key: str,
) -> tuple[list[SoccerFixture], int, int]:
    headers = {"x-apisports-key": key}
    season = football_season(today)
    slate: list[SoccerFixture] = []
    pending: list[SoccerFixture] = []
    with httpx.Client(base_url=API_FOOTBALL_BASE, headers=headers, timeout=40.0, follow_redirects=True) as client:
        for competition in COMPETITIONS:
            start = today - timedelta(days=competition.history_days)
            end = today + timedelta(days=UPCOMING_DAYS)
            response = client.get(
                "/fixtures",
                params={
                    "league": competition.api_football_id,
                    "season": season,
                    "from": start.isoformat(),
                    "to": end.isoformat(),
                },
            )
            if response.status_code == 204:
                continue
            response.raise_for_status()
            payload = response.json()
            for item in (payload.get("response") or []):
                league_id = int((item.get("league") or {}).get("id") or competition.api_football_id)
                comp = BY_API_ID.get(league_id, competition)
                fixture = parse_api_fixture(comp, item)
                if not fixture.home_team or not fixture.away_team:
                    continue
                if _covers_slate(fixture, today):
                    if live_due or fixture.status == "Final":
                        slate.append(fixture)
                if fixture.status == "Final" and fixture.cache_key not in cached:
                    pending.append(fixture)
                elif fixture.status == "Live" and live_due:
                    pending.append(fixture)
            del payload
            gc.collect()
        enriched = _enrich_api(client, pending)
        if live_due:
            slate = _overlay_live_stats(slate, enriched)
            slate = _refetch_api_referees(client, slate, today, season)
    added, skipped_keys = _store_completed(session, [item for item in enriched if item.status == "Final"], cached)
    return slate, len(added), len(skipped_keys)


def _fetch_espn_boards(
    jobs: list[tuple[Competition, str, date | None]],
) -> list[tuple[Competition, date | None, list[dict[str, Any]] | None]]:
    if not jobs:
        return []
    return _run_async(lambda: _fetch_espn_boards_async(jobs))


async def _fetch_espn_boards_async(
    jobs: list[tuple[Competition, str, date | None]],
) -> list[tuple[Competition, date | None, list[dict[str, Any]] | None]]:
    semaphore = asyncio.Semaphore(ESPN_CONCURRENCY)

    async with httpx.AsyncClient(headers=ESPN_HEADERS, timeout=30.0, follow_redirects=True) as client:

        async def fetch(
            job: tuple[Competition, str, date | None],
        ) -> tuple[Competition, date | None, list[dict[str, Any]] | None]:
            competition, dates_param, anchor = job
            url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{competition.slug}/scoreboard"
            async with semaphore:
                response = await _aget(client, url, {"dates": dates_param, "limit": "500"})
                if response is not None and response.status_code == 400 and "-" in dates_param:
                    # ESPN has rejected YYYYMMDD-YYYYMMDD since September 2026.
                    # The same window is read from each calendar month, then clipped.
                    events = await _events_for_months(client, url, dates_param)
                    return competition, anchor, events
            if response is None:
                return competition, anchor, None
            if response.status_code in {400, 404}:
                return competition, anchor, []
            if response.status_code != 200:
                print(f"Scoreboard {competition.slug} returned {response.status_code}", flush=True)
                return competition, anchor, []
            try:
                events = list(response.json().get("events") or [])
            except ValueError:
                return competition, anchor, []
            return competition, anchor, events

        return list(await asyncio.gather(*(fetch(job) for job in jobs)))


async def _events_for_months(client: httpx.AsyncClient, url: str, dates_param: str) -> list[dict[str, Any]] | None:
    """Load a rejected date range from the month scoreboards ESPN still accepts."""
    collected: list[dict[str, Any]] = []
    saw_success = False
    for month in months_covering(dates_param):
        response = await _aget(client, url, {"dates": month, "limit": "500"})
        if response is None or response.status_code != 200:
            continue
        saw_success = True
        try:
            events = list(response.json().get("events") or [])
        except ValueError:
            continue
        collected.extend(event for event in events if event_in_date_range(event, dates_param))
    if not saw_success:
        return None
    return collected


def _enrich_espn(pending: list[tuple[Competition, SoccerFixture]]) -> list[SoccerFixture]:
    if not pending:
        return []
    return _run_async(lambda: _enrich_espn_async(pending))


async def _enrich_espn_async(pending: list[tuple[Competition, SoccerFixture]]) -> list[SoccerFixture]:
    semaphore = asyncio.Semaphore(ESPN_CONCURRENCY)

    async with httpx.AsyncClient(headers=ESPN_HEADERS, timeout=30.0, follow_redirects=True) as client:

        async def fetch(item: tuple[Competition, SoccerFixture]) -> SoccerFixture:
            competition, fixture = item
            summary_url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{competition.slug}/summary"
            officials_url = (
                "https://sports.core.api.espn.com/v2/sports/soccer/leagues/"
                f"{competition.slug}/events/{fixture.event_id}/competitions/{fixture.event_id}/officials"
            )
            async with semaphore:
                summary = await _aget(client, summary_url, {"event": fixture.event_id})
                updated = fixture
                if summary is not None and summary.status_code == 200:
                    try:
                        updated = replace(parse_espn_summary(fixture, summary.json()), stats_checked=True)
                    except ValueError:
                        updated = fixture
                referee = ""
                if _referee_missing(updated.referee):
                    officials = await _aget(client, officials_url, None)
                    if officials is not None and officials.status_code == 200:
                        try:
                            payload = officials.json()
                        except ValueError:
                            payload = {}
                        referee = parse_officials(payload)
                        if not referee:
                            referee = await _follow_official_refs(client, payload)
                if referee and not _referee_missing(referee):
                    updated = replace(updated, referee=referee)
                return updated

        return list(await asyncio.gather(*(fetch(item) for item in pending)))


def _enrich_api(client: httpx.Client, pending: list[SoccerFixture]) -> list[SoccerFixture]:
    enriched: list[SoccerFixture] = []
    for fixture in pending:
        response = client.get("/fixtures/statistics", params={"fixture": fixture.event_id})
        if response.status_code != 200:
            updated = fixture
        else:
            updated = replace(apply_api_statistics(fixture, response.json()), stats_checked=True)
        lineups = client.get("/fixtures/lineups", params={"fixture": fixture.event_id})
        if lineups.status_code == 200:
            try:
                updated = apply_api_lineups(updated, lineups.json())
            except ValueError:
                pass
        injuries = client.get("/injuries", params={"fixture": fixture.event_id})
        if injuries.status_code == 200:
            try:
                updated = apply_api_injuries(updated, injuries.json())
            except ValueError:
                pass
        enriched.append(updated)
    return enriched


def _store_completed(
    session: Session,
    fixtures: list[SoccerFixture],
    cached: set[str],
) -> tuple[set[str], set[str]]:
    added: set[str] = set()
    skipped: set[str] = set()
    starter_history = _load_starter_history(session)
    ordered = sorted(fixtures, key=lambda item: (item.game_date, item.cache_key))
    for fixture in ordered:
        if fixture.status != "Final":
            continue
        if fixture.cache_key in cached or fixture.cache_key in added:
            continue
        if not fixture.has_box_score:
            if fixture.stats_checked:
                skipped.add(fixture.cache_key)
            continue
        session.add_all(_match_rows(fixture, starter_history))
        _remember_starters(starter_history, fixture)
        added.add(fixture.cache_key)
        cached.add(fixture.cache_key)
    session.flush()
    return added, skipped


def _match_rows(
    fixture: SoccerFixture,
    starter_history: dict[str, list[list[str]]] | None = None,
) -> list[SoccerMatch]:
    home_shots_on_target = fixture.home_shots_on_target if fixture.home_shots_on_target is not None else 0.0
    away_shots_on_target = fixture.away_shots_on_target if fixture.away_shots_on_target is not None else 0.0
    home_xg = fixture.home_xg if fixture.home_xg is not None else 0.0
    away_xg = fixture.away_xg if fixture.away_xg is not None else 0.0
    referee = fixture.referee or UNLISTED_REFEREE
    history = starter_history or {}
    pairs = (
        (
            fixture.home_team,
            fixture.away_team,
            True,
            fixture.home_goals or 0.0,
            fixture.home_shots or 0.0,
            fixture.home_fouls or 0.0,
            fixture.away_fouls or 0.0,
            historical_corner_count(fixture.home_corners),
            home_shots_on_target,
            home_xg,
            fixture.home_sheet,
        ),
        (
            fixture.away_team,
            fixture.home_team,
            False,
            fixture.away_goals or 0.0,
            fixture.away_shots or 0.0,
            fixture.away_fouls or 0.0,
            fixture.home_fouls or 0.0,
            historical_corner_count(fixture.away_corners),
            away_shots_on_target,
            away_xg,
            fixture.away_sheet,
        ),
    )
    rows: list[SoccerMatch] = []
    stored_day = normalize_match_date(fixture.kickoff or fixture.game_date)
    kickoff_time = format_kickoff_iso(fixture.kickoff)
    for team, opponent, is_home, goals, shots, fouls, fouled, corners, shots_on_target, xg, sheet in pairs:
        sent_off = [player.name for player in sheet.players if player.red_cards > 0]
        missing = detect_missing_regulars(history.get(team, []), sheet.starters, sent_off)
        rows.append(
            SoccerMatch(
                match_id=f"{fixture.cache_key}:{slugify(team)}",
                date=stored_day,
                team=team,
                opponent=opponent,
                is_home=is_home,
                goals=float(goals),
                shots=float(shots),
                corners=int(round(corners)),
                fouls=int(round(fouls)),
                fouled=float(fouled),
                shots_on_target=float(shots_on_target),
                xg=float(xg),
                referee=referee,
                competition=fixture.competition,
                kickoff_time=kickoff_time,
                red_cards=int(sheet.red_cards),
                possession=sheet.possession,
                formation=sheet.formation,
                missing_regulars=encode_json_list(missing),
                starters=encode_json_list(list(sheet.starters)),
                player_stats=encode_json_list([_player_payload(player) for player in sheet.players]),
            )
        )
    return rows


def _replace_slate(session: Session, fixtures: list[SoccerFixture], today: date) -> None:
    existing = session.query(ScheduledMatchup).filter(ScheduledMatchup.sport == "soccer").all()
    by_external = {row.external_id: row.referee for row in existing if row.external_id}
    by_sides = {(row.game_date, row.home_team, row.away_team): row.referee for row in existing}
    session.execute(delete(ScheduledMatchup).where(ScheduledMatchup.sport == "soccer"))
    seen: set[str] = set()
    for fixture in fixtures:
        if fixture.cache_key in seen:
            continue
        if fixture.status == "Scheduled" and not _scheduled_in_window(fixture, today):
            continue
        seen.add(fixture.cache_key)
        previous = by_external.get(fixture.cache_key) or by_sides.get(
            (fixture.game_date, fixture.home_team, fixture.away_team),
            "",
        )
        session.add(
            ScheduledMatchup(
                sport="soccer",
                game_date=normalize_match_date(fixture.kickoff or fixture.game_date),
                home_team=fixture.home_team,
                away_team=fixture.away_team,
                players="",
                referee=merge_referee(previous, fixture.referee, fixture.status),
                competition=fixture.competition,
                match_status=fixture.status,
                live_score=fixture.live_score,
                live_home_shots=fixture.home_shots,
                live_away_shots=fixture.away_shots,
                live_home_fouls=fixture.home_fouls,
                live_away_fouls=fixture.away_fouls,
                live_home_corners=fixture.home_corners,
                live_away_corners=fixture.away_corners,
                external_id=fixture.cache_key,
                kickoff_time=format_kickoff_iso(fixture.kickoff),
            )
        )


def _refetch_api_referees(
    client: httpx.Client,
    slate: list[SoccerFixture],
    today: date,
    season: int,
) -> list[SoccerFixture]:
    """Re-read today's API-Football fixtures and replace Unlisted referees."""
    needs_refresh = any(
        fixture.provider == "apifootball" and _referee_missing(fixture.referee) and _is_today_or_tomorrow(fixture, today)
        for fixture in slate
    )
    if not needs_refresh:
        return slate
    found: dict[str, str] = {}
    for day in (today, today + timedelta(days=1)):
        for competition in COMPETITIONS:
            try:
                response = client.get(
                    "/fixtures",
                    params={
                        "league": competition.api_football_id,
                        "season": season,
                        "date": day.isoformat(),
                    },
                )
            except httpx.HTTPError:
                continue
            if response.status_code != 200:
                continue
            try:
                payload = response.json()
            except ValueError:
                continue
            for item in payload.get("response") or []:
                fixture = item.get("fixture") or {}
                event_id = str(fixture.get("id") or "")
                referee = str(fixture.get("referee") or "").split(",", maxsplit=1)[0].strip()
                if event_id and not _referee_missing(referee):
                    found[event_id] = referee
    if not found:
        return slate
    refreshed: list[SoccerFixture] = []
    for fixture in slate:
        name = found.get(fixture.event_id, "")
        if (
            fixture.provider == "apifootball"
            and fixture.status == "Scheduled"
            and name
            and _referee_missing(fixture.referee)
        ):
            refreshed.append(replace(fixture, referee=name))
        else:
            refreshed.append(fixture)
    return refreshed


def _overlay_live_stats(slate: list[SoccerFixture], enriched: list[SoccerFixture]) -> list[SoccerFixture]:
    by_key = {fixture.cache_key: fixture for fixture in enriched}
    overlaid: list[SoccerFixture] = []
    for fixture in slate:
        updated = by_key.get(fixture.cache_key)
        overlaid.append(updated if updated is not None else fixture)
    return overlaid


def _drop_sample_matches(session: Session) -> None:
    session.execute(
        delete(SoccerMatch).where(
            ~or_(SoccerMatch.match_id.like("espn:%"), SoccerMatch.match_id.like("apifootball:%"))
        )
    )


def _fixture_cache_key(match_id: str) -> str:
    if match_id.startswith(("espn:", "apifootball:")) and match_id.count(":") >= 2:
        return match_id.rsplit(":", 1)[0]
    return match_id


def _day_key(provider: str, slug: str, day: date) -> str:
    return f"soccer-day:{provider}:{slug}:{day.isoformat()}"


def _day_is_complete(session: Session, key: str) -> bool:
    row = session.get(SyncCursor, key)
    return bool(row and row.note == "complete")


def _cursor_time(session: Session, key: str) -> datetime | None:
    row = session.get(SyncCursor, key)
    return None if row is None else row.polled_at


def _touch_cursor(session: Session, key: str, note: str) -> None:
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    row = session.get(SyncCursor, key)
    if row is None:
        session.add(SyncCursor(key=key, polled_at=now, note=note))
    else:
        row.polled_at = now
        row.note = note


def _run_async(factory: Any) -> Any:
    """Run a coroutine factory, even if this thread already has an event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(factory())
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(factory())).result()


def _covers_slate(fixture: SoccerFixture, today: date) -> bool:
    """Live matches always stay. Scheduled and final matches use UTC/local dates."""
    if fixture.status == "Live":
        return True
    return _scheduled_in_window(fixture, today)


def _scheduled_in_window(fixture: SoccerFixture, today: date) -> bool:
    end = today + timedelta(days=UPCOMING_DAYS)
    dates = {fixture.game_date}
    if fixture.kickoff is not None:
        dates.update(kickoff_calendar_dates(fixture.kickoff))
    return any(today <= day <= end for day in dates)


def _is_today_or_tomorrow(fixture: SoccerFixture, today: date) -> bool:
    dates = {fixture.game_date}
    if fixture.kickoff is not None:
        dates.update(kickoff_calendar_dates(fixture.kickoff))
    return bool(dates & {today, today + timedelta(days=1)})


def _needs_assigned_referee(fixture: SoccerFixture, today: date) -> bool:
    if fixture.provider != "espn" or not fixture.event_id:
        return False
    if not _referee_missing(fixture.referee):
        return False
    return _is_today_or_tomorrow(fixture, today)


def _referee_missing(name: str | None) -> bool:
    text = str(name or "").strip()
    return text == "" or text.casefold() == UNLISTED_REFEREE.casefold()


def _fill_unlisted_referees(slate: list[SoccerFixture]) -> list[SoccerFixture]:
    """Ask the other feeds for scheduled referees ESPN left as Unlisted.

    The updated fixtures are written by `_replace_slate` in the same sync.
    """
    if not any(fixture.status == "Scheduled" and _referee_missing(fixture.referee) for fixture in slate):
        return slate
    try:
        return resolve_missing_referees(slate)
    except Exception as exc:
        print(f"Referee lookup failed: {exc}", flush=True)
        return slate


async def _follow_official_refs(client: httpx.AsyncClient, payload: dict[str, Any]) -> str:
    for item in payload.get("items") or []:
        if not isinstance(item, dict) or "$ref" not in item:
            continue
        body = await _aget(client, str(item["$ref"]), None)
        if body is None or body.status_code != 200:
            continue
        try:
            name = parse_officials({"items": [body.json()]})
        except ValueError:
            continue
        if name:
            return name
    return ""


async def _aget(client: httpx.AsyncClient, url: str, params: dict[str, str] | None) -> httpx.Response | None:
    for _attempt in range(2):
        try:
            response = await client.get(url, params=params)
        except httpx.HTTPError:
            continue
        if response.status_code >= 500:
            continue
        return response
    return None


def _backfill_espn_context(session: Session, limit: int = CONTEXT_BACKFILL_LIMIT) -> int:
    """Re-fetch recent completed summaries that were stored before context columns existed."""
    rows = (
        session.query(SoccerMatch)
        .filter(SoccerMatch.match_id.like("espn:%"), SoccerMatch.possession.is_(None))
        .order_by(SoccerMatch.date.desc())
        .all()
    )
    fixtures: dict[str, list[SoccerMatch]] = {}
    for row in rows:
        fixtures.setdefault(_fixture_cache_key(row.match_id), []).append(row)
        if len(fixtures) >= limit:
            break
    if not fixtures:
        return 0
    starter_history = _load_starter_history(session)
    updated = 0
    pending: list[tuple[str, str, list[SoccerMatch]]] = []
    for cache_key, sides in fixtures.items():
        parts = cache_key.split(":")
        if len(parts) < 3:
            continue
        slug = ":".join(parts[1:-1])
        event_id = parts[-1]
        pending.append((slug, event_id, sides))
    for slug, event_id, sides in pending:
        try:
            payload = load_espn_summary(slug, event_id)
        except Exception as exc:
            print(f"Context backfill skipped {slug}:{event_id}: {exc}", flush=True)
            continue
        home = next((row for row in sides if row.is_home), sides[0])
        away = next((row for row in sides if not row.is_home), None)
        fixture = SoccerFixture(
            cache_key=_fixture_cache_key(home.match_id),
            competition=home.competition or slug,
            game_date=home.date,
            home_team=home.team,
            away_team=home.opponent if away is None else away.team,
            referee=home.referee or UNLISTED_REFEREE,
            status="Final",
            event_id=event_id,
            provider="espn",
        )
        parsed = parse_espn_summary(fixture, payload)
        by_home = {True: parsed.home_sheet, False: parsed.away_sheet}
        for row in sides:
            sheet = by_home.get(bool(row.is_home), SoccerTeamSheet())
            sent_off = [player.name for player in sheet.players if player.red_cards > 0]
            prior = [lineup for lineup in starter_history.get(row.team, [])]
            row.red_cards = int(sheet.red_cards)
            row.possession = sheet.possession
            row.formation = sheet.formation
            row.starters = encode_json_list(list(sheet.starters))
            row.player_stats = encode_json_list([_player_payload(player) for player in sheet.players])
            row.missing_regulars = encode_json_list(detect_missing_regulars(prior, sheet.starters, sent_off))
            updated += 1
        session.flush()
    return updated


def _load_starter_history(session: Session) -> dict[str, list[list[str]]]:
    history: dict[str, list[list[str]]] = {}
    rows = session.query(SoccerMatch).order_by(SoccerMatch.date.asc(), SoccerMatch.match_id.asc()).all()
    for row in rows:
        names = [str(item) for item in decode_json_list(row.starters) if str(item).strip()]
        if not names:
            continue
        bucket = history.setdefault(row.team, [])
        bucket.append(names)
        if len(bucket) > STARTER_LOOKBACK:
            del bucket[0 : len(bucket) - STARTER_LOOKBACK]
    return history


def _remember_starters(history: dict[str, list[list[str]]], fixture: SoccerFixture) -> None:
    for team, starters in (
        (fixture.home_team, list(fixture.home_sheet.starters)),
        (fixture.away_team, list(fixture.away_sheet.starters)),
    ):
        if not starters:
            continue
        bucket = history.setdefault(team, [])
        bucket.append(starters)
        if len(bucket) > STARTER_LOOKBACK:
            del bucket[0 : len(bucket) - STARTER_LOOKBACK]


def _merge_sheet_stats(sheet: SoccerTeamSheet, stats: dict[str, float | None]) -> SoccerTeamSheet:
    possession = stats.get("possessionPct")
    if possession is None:
        possession = stats.get("possession")
    red_cards = stats.get("redCards")
    if red_cards is None:
        red_cards = stats.get("redCard")
    player_reds = sum(player.red_cards for player in sheet.players)
    counted = int(round(red_cards)) if red_cards is not None else player_reds
    return replace(
        sheet,
        possession=possession if possession is not None else sheet.possession,
        red_cards=counted if counted else sheet.red_cards,
    )


def _roster_players(roster: object) -> tuple[SoccerPlayerBox, ...]:
    players: list[SoccerPlayerBox] = []
    if not isinstance(roster, list):
        return ()
    for item in roster:
        if not isinstance(item, dict):
            continue
        athlete = item.get("athlete") if isinstance(item.get("athlete"), dict) else {}
        name = str(athlete.get("displayName") or athlete.get("fullName") or item.get("displayName") or "").strip()
        if not name:
            continue
        stats = {
            str(stat.get("name")): parse_number(stat.get("displayValue", stat.get("value")))
            for stat in item.get("stats") or []
            if isinstance(stat, dict)
        }
        reds = stats.get("redCards")
        if reds is None:
            reds = stats.get("redCard")
        players.append(
            SoccerPlayerBox(
                name=name,
                starter=bool(item.get("starter")),
                shots=float(stats.get("totalShots") or 0.0),
                fouls=float(stats.get("foulsCommitted") or 0.0),
                red_cards=int(round(reds)) if reds is not None else 0,
            )
        )
    return tuple(players)


def _injury_from_item(item: object) -> SoccerInjury | None:
    if not isinstance(item, dict):
        return None
    athlete = item.get("athlete") if isinstance(item.get("athlete"), dict) else {}
    name = str(
        athlete.get("displayName")
        or athlete.get("fullName")
        or item.get("player_name")
        or item.get("displayName")
        or ""
    ).strip()
    if not name:
        return None
    details = item.get("details") if isinstance(item.get("details"), dict) else {}
    status = str(item.get("status") or item.get("type") or details.get("status") or "Out").strip() or "Out"
    reason = str(
        item.get("reason")
        or details.get("type")
        or item.get("shortComment")
        or item.get("longComment")
        or details.get("detail")
        or ""
    ).strip()
    return SoccerInjury(player_name=name, status=status, reason=reason)


def _unique_injuries(rows: list[SoccerInjury] | tuple[SoccerInjury, ...]) -> list[SoccerInjury]:
    seen: set[str] = set()
    unique: list[SoccerInjury] = []
    for injury in rows:
        key = injury.player_name.casefold()
        if key in seen:
            continue
        seen.add(key)
        unique.append(injury)
    return unique


def _side_for_team(team_name: str, home_team: str, away_team: str) -> str:
    folded = team_name.strip().casefold()
    if folded and folded == home_team.strip().casefold():
        return "home"
    if folded and folded == away_team.strip().casefold():
        return "away"
    if folded and folded in home_team.strip().casefold():
        return "home"
    if folded and folded in away_team.strip().casefold():
        return "away"
    return ""


def _player_name(value: object) -> str:
    if isinstance(value, dict):
        return str(value.get("name") or value.get("displayName") or value.get("fullName") or "").strip()
    return str(value or "").strip()


def _looks_suspended(status: str, reason: str) -> bool:
    blob = f"{status} {reason}".casefold()
    return any(token in blob for token in ("suspend", "ban", "red card", "sending off"))


def _player_payload(player: SoccerPlayerBox) -> dict[str, object]:
    return {
        "name": player.name,
        "starter": player.starter,
        "shots": player.shots,
        "fouls": player.fouls,
        "red_cards": player.red_cards,
    }


def _json_default(value: object) -> object:
    if isinstance(value, SoccerInjury):
        return {"player_name": value.player_name, "status": value.status, "reason": value.reason}
    if isinstance(value, SoccerPlayerBox):
        return _player_payload(value)
    if isinstance(value, tuple):
        return list(value)
    return str(value)


def _sides(competitors: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    home = None
    away = None
    for side in competitors:
        if side.get("homeAway") == "home":
            home = side
        elif side.get("homeAway") == "away":
            away = side
    return home, away


def _team_name(side: dict[str, Any] | None) -> str:
    if not side:
        return ""
    team = side.get("team") or {}
    return str(team.get("displayName") or team.get("name") or side.get("displayName") or "")


def _referee_from_block(block: dict[str, Any]) -> str:
    if not isinstance(block, dict):
        return ""
    return _referee_from_officials(block.get("officials") or [])


def _referee_from_officials(officials: object) -> str:
    """Head referee by position, otherwise the first official with a name."""
    if not isinstance(officials, list):
        return ""
    named: list[tuple[str, str]] = []
    for official in officials:
        if not isinstance(official, dict):
            continue
        if "$ref" in official and not official.get("displayName") and not official.get("fullName"):
            continue
        name = str(official.get("displayName") or official.get("fullName") or "").strip()
        if not name:
            continue
        named.append((name, _position_label(official)))
    for name, label in named:
        if _is_head_referee(label):
            return name
    return named[0][0] if named else ""


def _position_label(official: dict[str, Any]) -> str:
    position = official.get("position")
    if position is None:
        position = official.get("positionName") or ""
    if isinstance(position, dict):
        return str(position.get("displayName") or position.get("name") or position.get("abbreviation") or "")
    return str(position or "")


def _is_head_referee(label: str) -> bool:
    folded = label.casefold().strip()
    if not folded:
        return False
    if any(token in folded for token in ("assistant", "var", "fourth", "linesman")):
        return False
    return "referee" in folded or folded in {"ref", "r"}


def _parse_kickoff(value: object) -> datetime | None:
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in {"nat", "none", "null"}:
            return None
        if "T" not in text and not text.endswith("Z"):
            return None
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if moment.tzinfo is None:
            return moment.replace(tzinfo=timezone.utc)
        return moment
    if isinstance(value, datetime):
        if value.tzinfo is None:
            if value.hour == value.minute == value.second == value.microsecond == 0:
                return None
            return value.replace(tzinfo=timezone.utc)
        return value
    return None


def _plain_date(value: object) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value or "").strip()
    if not text or text.lower() in {"nat", "none", "null"}:
        return date.today()
    return date.fromisoformat(text[:10])


def _iso_date(value: str) -> date:
    if not value:
        return date.today()
    return normalize_match_date(value)


def _whole(value: float) -> int:
    return int(value)
