"""Live NBA game logs, today's scoreboard, and the ESPN injury report.

Player logs come from `nba_api` LeagueGameLog for the current season. Today's
matchups come from the live scoreboard. When `stats.nba.com` times out or
refuses the connection, the same logs and live box scores are read from ESPN's
public scoreboard and summary endpoints. Injured teammates come from ESPN's
public NBA injuries JSON so the Without Teammate filter can list real players.
"""

from __future__ import annotations

import gc
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from typing import Any

import httpx
import pandas as pd
from sqlalchemy import delete
from sqlalchemy.orm import Session

from models import NbaGame, NbaInjury, NbaPlayerGame, ScheduledMatchup

logger = logging.getLogger(__name__)

ESPN_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
ESPN_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
ESPN_SUMMARY_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary"
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
NBA_API_TIMEOUT = 8
ESPN_TIMEOUT = 20.0
ESPN_HISTORY_DAYS = 10
MIN_ROTATION_GAMES = 5
MIN_ROTATION_MINUTES = 12.0
ABSENCE_WINDOW_DAYS = 30
MADE_ATTEMPTED = re.compile(r"(\d+)\s*-\s*(\d+)")

# ESPN shortens several clubs. Logs and the live tracker store the nba_api codes.
ESPN_ABBREVIATION_ALIASES: dict[str, str] = {
    "BK": "BKN",
    "BRK": "BKN",
    "BKN": "BKN",
    "CHO": "CHA",
    "CHA": "CHA",
    "GS": "GSW",
    "GSW": "GSW",
    "NO": "NOP",
    "NOR": "NOP",
    "NOP": "NOP",
    "NY": "NYK",
    "NYK": "NYK",
    "PHO": "PHX",
    "PHX": "PHX",
    "SA": "SAS",
    "SAS": "SAS",
    "UTAH": "UTA",
    "UTA": "UTA",
    "WSH": "WAS",
    "WAS": "WAS",
}

NBA_TEAM_ABBREVIATIONS: dict[str, str] = {
    "Atlanta Hawks": "ATL",
    "Boston Celtics": "BOS",
    "Brooklyn Nets": "BKN",
    "Charlotte Hornets": "CHA",
    "Chicago Bulls": "CHI",
    "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL",
    "Denver Nuggets": "DEN",
    "Detroit Pistons": "DET",
    "Golden State Warriors": "GSW",
    "Houston Rockets": "HOU",
    "Indiana Pacers": "IND",
    "LA Clippers": "LAC",
    "Los Angeles Clippers": "LAC",
    "Los Angeles Lakers": "LAL",
    "Memphis Grizzlies": "MEM",
    "Miami Heat": "MIA",
    "Milwaukee Bucks": "MIL",
    "Minnesota Timberwolves": "MIN",
    "New Orleans Pelicans": "NOP",
    "New York Knicks": "NYK",
    "Oklahoma City Thunder": "OKC",
    "Orlando Magic": "ORL",
    "Philadelphia 76ers": "PHI",
    "Phoenix Suns": "PHX",
    "Portland Trail Blazers": "POR",
    "Sacramento Kings": "SAC",
    "San Antonio Spurs": "SAS",
    "Toronto Raptors": "TOR",
    "Utah Jazz": "UTA",
    "Washington Wizards": "WAS",
}


def nba_season_label(day: date) -> str:
    """Return the NBA season id, such as `2026-27` for December 2026."""
    start_year = day.year if day.month >= 10 else day.year - 1
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def previous_season_label(label: str) -> str:
    """Return the season before `label`."""
    start = int(label.split("-", maxsplit=1)[0]) - 1
    return f"{start}-{str(start + 1)[-2:]}"


def parse_minutes(value: object) -> float:
    """Convert a game-log minutes value to decimal minutes."""
    if value is None:
        return 0.0
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if pd.isna(value):
            return 0.0
        return float(value)
    text = str(value).strip()
    if not text or text.lower() in {"none", "nan"}:
        return 0.0
    if ":" in text:
        minutes, seconds = text.split(":", maxsplit=1)
        return float(minutes) + float(seconds) / 60.0
    return float(text)


def opponent_and_home(matchup: str) -> tuple[str, bool]:
    """Return the opponent abbreviation and whether the row is a home game.

    LeagueGameLog writes home games as `LAL vs. BOS` and road games as `LAL @ BOS`.
    """
    parts = str(matchup).split()
    opponent = parts[-1] if parts else ""
    home = "vs." in parts
    return opponent, home


def is_injured_status(status: str) -> bool:
    """Keep players who are not cleared to play a normal role."""
    text = status.strip().casefold()
    return text not in {"", "active", "probable"}


class NbaSourceError(RuntimeError):
    """`nba_api` timed out or the stats host could not be reached."""


def team_abbreviation(name: str, explicit: str | None = None) -> str:
    """Map an ESPN team name onto the abbreviation stored with game logs."""
    if explicit:
        return normalize_team_abbreviation(explicit, name)
    return NBA_TEAM_ABBREVIATIONS.get(name.strip(), "")


def normalize_team_abbreviation(value: str, display_name: str = "") -> str:
    """Return the club code stored on player logs.

    ESPN uses `SA`, `GS`, `NY`, `NO`, `WSH`, and `UTAH`. Game logs use `SAS`,
    `GSW`, `NYK`, `NOP`, `WAS`, and `UTA`.
    """
    text = str(value or "").strip().upper()
    mapped = ESPN_ABBREVIATION_ALIASES.get(text, text)
    known = set(NBA_TEAM_ABBREVIATIONS.values())
    if mapped in known:
        return mapped
    named = NBA_TEAM_ABBREVIATIONS.get(str(display_name or "").strip(), "")
    return named or mapped


def nba_request_failed(exc: BaseException) -> bool:
    """True when a stats.nba.com call timed out or the connection was refused."""
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    try:
        import requests

        if isinstance(exc, requests.RequestException):
            return True
    except ImportError:
        pass
    if isinstance(exc, httpx.HTTPError):
        return True
    name = type(exc).__name__.casefold()
    if "timeout" in name or "connection" in name:
        return True
    message = str(exc).casefold()
    return any(token in message for token in ("timed out", "timeout", "connection", "expecting value"))


def rotation_player_names(logs: pd.DataFrame) -> set[str]:
    """Players with enough games and minutes to count as rotation pieces."""
    if logs.empty:
        return set()
    summary = logs.groupby("player")["minutes"].agg(["size", "mean"])
    mask = (summary["size"] >= MIN_ROTATION_GAMES) & (summary["mean"] >= MIN_ROTATION_MINUTES)
    return set(summary.index[mask].astype(str))


def assign_teammate_absences(
    logs: pd.DataFrame,
    injured_by_team: dict[str, set[str]] | None = None,
) -> pd.DataFrame:
    """Mark rotation teammates who did not play a game.

    A teammate counts as out when they played for the team within
    `ABSENCE_WINDOW_DAYS` of the game, or they are on the current injury
    report and had already appeared for that team.
    """
    frame = logs.copy()
    if frame.empty:
        frame["teammates_out"] = ""
        return frame
    frame["game_date"] = pd.to_datetime(frame["game_date"]).dt.date
    injured_by_team = injured_by_team or {}
    played = {
        (str(team), str(game_id)): set(group["player"].astype(str))
        for (team, game_id), group in frame.groupby(["team", "game_id"], sort=False)
    }
    appearances: dict[tuple[str, str], list[date]] = {}
    for row in frame.loc[:, ["team", "player", "game_date"]].drop_duplicates().itertuples(index=False):
        appearances.setdefault((str(row.team), str(row.player)), []).append(row.game_date)

    def absent(row: pd.Series) -> str:
        team = str(row["team"])
        game_id = str(row["game_id"])
        day = row["game_date"]
        if not isinstance(day, date):
            day = pd.Timestamp(day).date()
        on_floor = played.get((team, game_id), set())
        names: list[str] = []
        injured = injured_by_team.get(team, set())
        candidates = {player for (roster_team, player) in appearances if roster_team == team}
        for player in candidates:
            if player in on_floor or player == str(row["player"]):
                continue
            played_on = appearances.get((team, player), [])
            recent = any(abs((played_day - day).days) <= ABSENCE_WINDOW_DAYS for played_day in played_on)
            already_on_team = any(played_day <= day for played_day in played_on)
            if recent or (player in injured and already_on_team):
                names.append(player)
        return ", ".join(sorted(names))

    frame["teammates_out"] = frame.apply(absent, axis=1)
    return frame


def scoreboard_status(game_status: int) -> str:
    """Map the live scoreboard status code onto Scheduled, Live, or Final."""
    if int(game_status) == 2:
        return "Live"
    if int(game_status) == 3:
        return "Final"
    return "Scheduled"


def fetch_league_game_log(season: str, player_or_team: str) -> pd.DataFrame:
    """Download one LeagueGameLog table. `player_or_team` is `P` or `T`.

    Cloud hosts that `stats.nba.com` blocks fail after `NBA_API_TIMEOUT`
    seconds instead of hanging on the default 90-second read.
    """
    try:
        return _download_league_game_log(season, player_or_team)
    except Exception as exc:
        if nba_request_failed(exc):
            raise NbaSourceError(str(exc)) from exc
        raise


def _download_league_game_log(season: str, player_or_team: str) -> pd.DataFrame:
    from nba_api.stats.endpoints import LeagueGameLog

    log = LeagueGameLog(
        season=season,
        player_or_team_abbreviation=player_or_team,
        season_type_all_star="Regular Season",
        timeout=NBA_API_TIMEOUT,
    )
    frames = log.get_data_frames()
    if not frames:
        return pd.DataFrame()
    return frames[0]


def fetch_scoreboard_games() -> list[dict[str, Any]]:
    """Return today's games from the NBA live scoreboard.

    A timeout or connection error falls back to ESPN's public scoreboard.
    """
    try:
        return _download_scoreboard_games()
    except Exception as exc:
        if not nba_request_failed(exc):
            raise
        logger.warning("NBA scoreboard request failed (%s); using ESPN", exc)
        return fetch_espn_scoreboard_games()


def _download_scoreboard_games() -> list[dict[str, Any]]:
    from nba_api.live.nba.endpoints import scoreboard

    board = scoreboard.ScoreBoard(timeout=NBA_API_TIMEOUT)
    games = board.games.get_dict()
    return list(games or [])


def fetch_espn_scoreboard_games(
    day: date | None = None,
    client: httpx.Client | None = None,
) -> list[dict[str, Any]]:
    """Return one slate from ESPN in the same shape as the NBA live scoreboard.

    `day=None` asks ESPN for the current NBA day. A date asks for that slate,
    which is how the historical sync walks the last 10 days.
    """
    owns_client = client is None
    http = client or _espn_client()
    try:
        payload = _read_espn_scoreboard(http, day)
    finally:
        if owns_client:
            http.close()
    games = [espn_event_to_scoreboard_game(event) for event in payload.get("events") or []]
    return [
        game
        for game in games
        if game["homeTeam"]["teamTricode"] and game["awayTeam"]["teamTricode"] and game["gameId"]
    ]


def fetch_espn_live_box(
    event_id: str,
    *,
    home_team: str = "",
    away_team: str = "",
    client: httpx.Client | None = None,
) -> dict[str, Any] | None:
    """Return one game's box score shaped like the NBA live box endpoint.

    `event_id` is tried first. When the id belongs to `nba_api` rather than
    ESPN, the current scoreboard is matched on the two team codes and the
    summary is loaded with `/summary?event={event_id}`.
    """
    owns_client = client is None
    http = client or _espn_client()
    try:
        summary = _read_espn_summary(http, event_id)
        box = espn_summary_to_live_box(summary) if summary else None
        if _live_box_has_players(box):
            if box is not None:
                box["gameId"] = event_id or box.get("gameId") or ""
            return box
        resolved = _resolve_espn_event_id(http, home_team, away_team)
        if not resolved or resolved == event_id:
            return box
        summary = _read_espn_summary(http, resolved)
        if summary is None:
            return box
        box = espn_summary_to_live_box(summary)
        box["gameId"] = event_id or box.get("gameId") or resolved
        return box
    finally:
        if owns_client:
            http.close()


def fetch_espn_season_frames(
    today: date,
    injured_by_team: dict[str, set[str]] | None = None,
    *,
    lookback_days: int = ESPN_HISTORY_DAYS,
    client: httpx.Client | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build player and team rows from ESPN box scores.

    The window is today plus the previous `lookback_days` slates. Only
    completed games are stored. Player rows are ready for `nba_player_games`.
    """
    owns_client = client is None
    http = client or _espn_client()
    try:
        events = _completed_espn_events(http, today, lookback_days)
        summaries = _load_espn_summaries(http, events)
    finally:
        if owns_client:
            http.close()

    player_records: list[dict[str, Any]] = []
    team_records: list[dict[str, Any]] = []
    for slate, summary in summaries:
        players, teams = espn_summary_to_log_rows(summary, slate)
        player_records.extend(players)
        team_records.extend(teams)
    del summaries
    if not player_records or not team_records:
        gc.collect()
        raise NbaSourceError("ESPN did not return completed NBA box scores")
    frames = build_nba_frames(pd.DataFrame(player_records), pd.DataFrame(team_records), injured_by_team)
    del player_records, team_records
    gc.collect()
    return frames


def espn_event_to_scoreboard_game(event: dict[str, Any]) -> dict[str, Any]:
    """Convert one ESPN scoreboard event into the NBA live scoreboard shape."""
    competition = _event_competition(event)
    status = competition.get("status") or event.get("status") or {}
    home, away = _competitor_pair(competition)
    detail = status.get("type") or {}
    return {
        "gameId": str(event.get("id") or competition.get("id") or ""),
        "gameStatus": espn_status_code(status),
        "gameStatusText": str(detail.get("shortDetail") or detail.get("detail") or ""),
        "gameTimeUTC": str(event.get("date") or competition.get("date") or ""),
        "period": int(status.get("period") or 0),
        "gameClock": str(status.get("displayClock") or ""),
        "homeTeam": {"teamTricode": home["abbreviation"], "score": home["score"]},
        "awayTeam": {"teamTricode": away["abbreviation"], "score": away["score"]},
    }


def espn_status_code(status: dict[str, Any] | None) -> int:
    """Map an ESPN status object onto the NBA codes 1, 2, and 3."""
    kind = (status or {}).get("type") or {}
    state = str(kind.get("state") or "").casefold()
    if state == "in":
        return 2
    if state == "post" or bool(kind.get("completed")):
        return 3
    return 1


def espn_summary_to_live_box(summary: dict[str, Any]) -> dict[str, Any]:
    """Convert an ESPN summary payload into the live box-score shape."""
    header = summary.get("header") or {}
    competition = _event_competition(header) or _event_competition(summary)
    status = competition.get("status") or {}
    home, away = _sides_from_summary(summary)
    grouped = _live_players_by_team(summary)
    detail = status.get("type") or {}
    return {
        "gameId": str(header.get("id") or competition.get("id") or ""),
        "gameStatus": espn_status_code(status),
        "gameStatusText": str(detail.get("shortDetail") or detail.get("detail") or ""),
        "period": int(status.get("period") or 0),
        "gameClock": str(status.get("displayClock") or ""),
        "homeTeam": {
            "teamTricode": home["abbreviation"],
            "score": home["score"],
            "players": grouped.get(home["abbreviation"], []),
        },
        "awayTeam": {
            "teamTricode": away["abbreviation"],
            "score": away["score"],
            "players": grouped.get(away["abbreviation"], []),
        },
    }


def espn_summary_to_log_rows(
    summary: dict[str, Any],
    game_date: date,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return LeagueGameLog-shaped player and team rows for one final game."""
    home, away = _sides_from_summary(summary)
    event_id = str((_event_competition(summary.get("header") or {}) or {}).get("id") or "")
    header = summary.get("header") or {}
    if not event_id:
        event_id = str(header.get("id") or "")
    if not event_id or not home["abbreviation"] or not away["abbreviation"]:
        return [], []

    lines = _box_player_lines(summary)
    if not lines:
        return [], []
    team_stats = _team_stat_index(summary)
    points = _final_points(home, away, lines)
    margins = {
        home["abbreviation"]: points[home["abbreviation"]] - points[away["abbreviation"]],
        away["abbreviation"]: points[away["abbreviation"]] - points[home["abbreviation"]],
    }
    opponents = {
        home["abbreviation"]: away["abbreviation"],
        away["abbreviation"]: home["abbreviation"],
    }
    player_rows: list[dict[str, Any]] = []
    team_rows: list[dict[str, Any]] = []
    for abbreviation, is_home in ((home["abbreviation"], True), (away["abbreviation"], False)):
        roster = [line for line in lines if line["team"] == abbreviation]
        played = [line for line in roster if parse_minutes(line["MIN"]) > 0]
        if not played:
            continue
        opponent = opponents[abbreviation]
        stats = team_stats.get(abbreviation, {})
        minutes = sum(parse_minutes(line["MIN"]) for line in played) or 240.0
        team_rows.append(
            {
                "TEAM_ABBREVIATION": abbreviation,
                "GAME_ID": event_id,
                "GAME_DATE": game_date.isoformat(),
                "MATCHUP": f"{abbreviation} vs. {opponent}" if is_home else f"{abbreviation} @ {opponent}",
                "MIN": minutes,
                "PTS": points[abbreviation],
                "REB": stats.get("rebounds", sum(line["REB"] for line in played)),
                "AST": stats.get("assists", sum(line["AST"] for line in played)),
                "PLUS_MINUS": margins[abbreviation],
                "FGA": stats.get("fga", 0.0),
                "FTA": stats.get("fta", 0.0),
                "OREB": stats.get("oreb", 0.0),
                "TOV": stats.get("tov", 0.0),
            }
        )
        for line in played:
            player_rows.append(
                {
                    "MIN": line["MIN"],
                    "PLAYER_NAME": line["player"],
                    "TEAM_ABBREVIATION": abbreviation,
                    "GAME_ID": event_id,
                    "GAME_DATE": game_date.isoformat(),
                    "MATCHUP": f"{abbreviation} vs. {opponent}" if is_home else f"{abbreviation} @ {opponent}",
                    "PTS": line["PTS"],
                    "REB": line["REB"],
                    "AST": line["AST"],
                    "FG3M": line["FG3M"],
                    "STL": line["STL"],
                    "BLK": line["BLK"],
                    "PLAYER_ID": line["player_id"],
                }
            )
    return player_rows, team_rows


def _espn_client() -> httpx.Client:
    return httpx.Client(headers=HTTP_HEADERS, timeout=ESPN_TIMEOUT, follow_redirects=True)


def _read_espn_scoreboard(client: httpx.Client, day: date | None) -> dict[str, Any]:
    params = {} if day is None else {"dates": day.strftime("%Y%m%d")}
    response = client.get(ESPN_SCOREBOARD_URL, params=params)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        return {}
    return payload


def _read_espn_summary(client: httpx.Client, event_id: str) -> dict[str, Any] | None:
    if not event_id:
        return None
    try:
        response = client.get(ESPN_SUMMARY_URL, params={"event": event_id})
        response.raise_for_status()
    except httpx.HTTPError:
        return None
    payload = response.json()
    if not isinstance(payload, dict) or not (payload.get("boxscore") or {}).get("players"):
        return None
    return payload


def _completed_espn_events(client: httpx.Client, today: date, lookback_days: int) -> list[tuple[date, str]]:
    found: list[tuple[date, str]] = []
    seen: set[str] = set()
    for offset in range(lookback_days + 1):
        slate = today - timedelta(days=offset)
        try:
            payload = _read_espn_scoreboard(client, slate)
        except httpx.HTTPError:
            continue
        for event in payload.get("events") or []:
            competition = _event_competition(event)
            status = competition.get("status") or event.get("status") or {}
            if espn_status_code(status) != 3:
                continue
            event_id = str(event.get("id") or competition.get("id") or "")
            if not event_id or event_id in seen:
                continue
            seen.add(event_id)
            found.append((slate, event_id))
    return found


def _load_espn_summaries(
    client: httpx.Client,
    events: list[tuple[date, str]],
) -> list[tuple[date, dict[str, Any]]]:
    if not events:
        return []

    def load(item: tuple[date, str]) -> tuple[date, dict[str, Any] | None]:
        slate, event_id = item
        return slate, _read_espn_summary(client, event_id)

    with ThreadPoolExecutor(max_workers=2) as pool:
        loaded = list(pool.map(load, events))
    return [(slate, summary) for slate, summary in loaded if summary is not None]


def _resolve_espn_event_id(client: httpx.Client, home_team: str, away_team: str) -> str:
    home = normalize_team_abbreviation(home_team)
    away = normalize_team_abbreviation(away_team)
    if not home or not away:
        return ""
    today = date.today()
    for slate in (None, today, today - timedelta(days=1)):
        try:
            payload = _read_espn_scoreboard(client, slate)
        except httpx.HTTPError:
            continue
        for event in payload.get("events") or []:
            game = espn_event_to_scoreboard_game(event)
            if game["homeTeam"]["teamTricode"] == home and game["awayTeam"]["teamTricode"] == away:
                return str(game["gameId"])
    return ""


def _live_box_has_players(box: dict[str, Any] | None) -> bool:
    if not box:
        return False
    for side in ("homeTeam", "awayTeam"):
        if (box.get(side) or {}).get("players"):
            return True
    return False


def _event_competition(payload: dict[str, Any]) -> dict[str, Any]:
    competitions = payload.get("competitions") or []
    if competitions and isinstance(competitions[0], dict):
        return competitions[0]
    return {}


def _competitor_pair(competition: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    home = {"abbreviation": "", "score": 0, "display_name": ""}
    away = {"abbreviation": "", "score": 0, "display_name": ""}
    for row in competition.get("competitors") or []:
        if not isinstance(row, dict):
            continue
        team = row.get("team") or {}
        slot = {
            "abbreviation": normalize_team_abbreviation(
                str(team.get("abbreviation") or ""),
                str(team.get("displayName") or ""),
            ),
            "score": int(_number(row.get("score"))),
            "display_name": str(team.get("displayName") or ""),
        }
        if row.get("homeAway") == "home":
            home = slot
        elif row.get("homeAway") == "away":
            away = slot
    return home, away


def _sides_from_summary(summary: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    header = summary.get("header") or {}
    home, away = _competitor_pair(_event_competition(header))
    if home["abbreviation"] and away["abbreviation"]:
        return home, away
    for block in (summary.get("boxscore") or {}).get("teams") or []:
        team = block.get("team") or {}
        slot = {
            "abbreviation": normalize_team_abbreviation(
                str(team.get("abbreviation") or ""),
                str(team.get("displayName") or ""),
            ),
            "score": 0,
            "display_name": str(team.get("displayName") or ""),
        }
        if block.get("homeAway") == "home" and not home["abbreviation"]:
            home = slot
        elif block.get("homeAway") == "away" and not away["abbreviation"]:
            away = slot
    return home, away


def _live_players_by_team(summary: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for line in _box_player_lines(summary):
        minutes = parse_minutes(line["MIN"])
        grouped.setdefault(line["team"], []).append(
            {
                "name": line["player"],
                "starter": "1" if line["starter"] else "0",
                "oncourt": "0",
                "played": "1" if minutes > 0 else "0",
                "statistics": {
                    "points": line["PTS"],
                    "reboundsTotal": line["REB"],
                    "assists": line["AST"],
                    "threePointersMade": line["FG3M"],
                    "minutes": line["MIN"],
                },
            }
        )
    return grouped


def _box_player_lines(summary: dict[str, Any]) -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = []
    for block in (summary.get("boxscore") or {}).get("players") or []:
        team = block.get("team") or {}
        abbreviation = normalize_team_abbreviation(
            str(team.get("abbreviation") or ""),
            str(team.get("displayName") or ""),
        )
        group = _stat_group(block.get("statistics") or [])
        if group is None or not abbreviation:
            continue
        names = [str(name) for name in (group.get("names") or group.get("labels") or [])]
        for athlete_row in group.get("athletes") or []:
            if not isinstance(athlete_row, dict) or athlete_row.get("didNotPlay"):
                continue
            athlete = athlete_row.get("athlete") or {}
            values = [str(item) for item in (athlete_row.get("stats") or [])]
            stats = {name: values[index] if index < len(values) else "" for index, name in enumerate(names)}
            player = str(athlete.get("displayName") or "").strip()
            if not player:
                continue
            lines.append(
                {
                    "team": abbreviation,
                    "player_id": str(athlete.get("id") or player),
                    "player": player,
                    "MIN": _safe_minutes(stats.get("MIN")),
                    "PTS": _number(stats.get("PTS")),
                    "REB": _number(stats.get("REB")),
                    "AST": _number(stats.get("AST")),
                    "FG3M": _made(stats.get("3PT")),
                    "STL": _number(stats.get("STL")),
                    "BLK": _number(stats.get("BLK")),
                    "starter": bool(athlete_row.get("starter")),
                }
            )
    return lines


def _team_stat_index(summary: dict[str, Any]) -> dict[str, dict[str, float]]:
    index: dict[str, dict[str, float]] = {}
    for block in (summary.get("boxscore") or {}).get("teams") or []:
        team = block.get("team") or {}
        abbreviation = normalize_team_abbreviation(
            str(team.get("abbreviation") or ""),
            str(team.get("displayName") or ""),
        )
        if not abbreviation:
            continue
        named = {
            str(item.get("name") or ""): str(item.get("displayValue") or "")
            for item in block.get("statistics") or []
            if isinstance(item, dict)
        }
        index[abbreviation] = {
            "rebounds": _number(named.get("totalRebounds")),
            "assists": _number(named.get("assists")),
            "fga": _attempted(named.get("fieldGoalsMade-fieldGoalsAttempted")),
            "fta": _attempted(named.get("freeThrowsMade-freeThrowsAttempted")),
            "oreb": _number(named.get("offensiveRebounds")),
            "tov": _number(named.get("totalTurnovers") or named.get("turnovers")),
        }
    return index


def _final_points(
    home: dict[str, Any],
    away: dict[str, Any],
    lines: list[dict[str, Any]],
) -> dict[str, float]:
    home_code = str(home["abbreviation"])
    away_code = str(away["abbreviation"])
    home_score = float(home["score"])
    away_score = float(away["score"])
    if home_score == 0 and away_score == 0:
        home_score = sum(line["PTS"] for line in lines if line["team"] == home_code)
        away_score = sum(line["PTS"] for line in lines if line["team"] == away_code)
    return {home_code: home_score, away_code: away_score}


def _stat_group(statistics: list[Any]) -> dict[str, Any] | None:
    groups = [group for group in statistics if isinstance(group, dict)]
    for group in groups:
        names = group.get("names") or group.get("labels") or []
        if "MIN" in names and "PTS" in names:
            return group
    return groups[0] if groups else None


def _safe_minutes(value: object) -> str:
    text = str(value or "").strip()
    if not text or text in {"--", "—", "DNP"}:
        return "0"
    try:
        parse_minutes(text)
    except (TypeError, ValueError):
        return "0"
    return text


def _number(value: object) -> float:
    text = str(value or "").strip().replace("+", "")
    if not text or text in {"--", "—", "DNP"}:
        return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


def _made(value: object) -> float:
    matched = MADE_ATTEMPTED.fullmatch(str(value or "").strip())
    if matched:
        return float(matched.group(1))
    return _number(value)


def _attempted(value: object) -> float:
    matched = MADE_ATTEMPTED.fullmatch(str(value or "").strip())
    if matched:
        return float(matched.group(2))
    return _number(value)


def fetch_injury_report(client: httpx.Client | None = None) -> list[dict[str, str]]:
    """Return injured players from ESPN's public NBA injuries feed."""
    owns_client = client is None
    http = client or httpx.Client(headers=HTTP_HEADERS, timeout=30.0, follow_redirects=True)
    try:
        response = http.get(ESPN_INJURIES_URL)
        response.raise_for_status()
        payload = response.json()
    finally:
        if owns_client:
            http.close()
    return parse_injury_report(payload)


def parse_injury_report(payload: dict[str, Any]) -> list[dict[str, str]]:
    """Flatten ESPN's team injury groups."""
    rows: list[dict[str, str]] = []
    for group in payload.get("injuries") or []:
        team_name = str(group.get("displayName") or "")
        abbreviation = team_abbreviation(team_name, group.get("abbreviation"))
        if not abbreviation:
            continue
        for item in group.get("injuries") or []:
            status = str(item.get("status") or "")
            if not is_injured_status(status):
                continue
            athlete = item.get("athlete") or {}
            player = str(athlete.get("displayName") or "").strip()
            if not player:
                continue
            detail = str(item.get("shortComment") or item.get("longComment") or "").strip()
            rows.append(
                {
                    "team": abbreviation,
                    "player": player,
                    "status": status,
                    "detail": detail[:240],
                }
            )
    return rows


def build_nba_frames(
    player_log: pd.DataFrame,
    team_log: pd.DataFrame,
    injured_by_team: dict[str, set[str]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Turn league game logs into player rows and team rows for SQLite."""
    if player_log.empty or team_log.empty:
        raise ValueError("NBA game logs were empty")

    players = player_log.copy()
    players["minutes"] = players["MIN"].map(parse_minutes)
    players = players.loc[players["minutes"] > 0].copy()
    players["player"] = players["PLAYER_NAME"].astype(str)
    players["team"] = players["TEAM_ABBREVIATION"].astype(str)
    players["game_id"] = players["GAME_ID"].astype(str)
    players["game_date"] = pd.to_datetime(players["GAME_DATE"]).dt.date
    venue = players["MATCHUP"].map(opponent_and_home)
    players["opponent"] = venue.map(lambda item: item[0])
    players["is_home"] = venue.map(lambda item: item[1])
    players["points"] = pd.to_numeric(players["PTS"], errors="coerce").fillna(0.0)
    players["rebounds"] = pd.to_numeric(players["REB"], errors="coerce").fillna(0.0)
    players["assists"] = pd.to_numeric(players["AST"], errors="coerce").fillna(0.0)
    players["threes"] = pd.to_numeric(players["FG3M"], errors="coerce").fillna(0.0)
    players["steals"] = pd.to_numeric(players["STL"], errors="coerce").fillna(0.0)
    players["blocks"] = pd.to_numeric(players["BLK"], errors="coerce").fillna(0.0)
    players["player_id"] = players["PLAYER_ID"].astype(str)

    teams = _team_frame(team_log)
    margin = teams.loc[:, ["game_id", "team", "margin", "is_back_to_back"]]
    players = players.merge(margin, on=["game_id", "team"], how="inner")
    # Team rows are keyed by official game id plus team. Player logs must use that
    # same id so defensive ratings can join without mixing the two teams.
    players["game_id"] = players["game_id"].astype(str) + "-" + players["team"]
    keep = rotation_player_names(players)
    players = players.loc[players["player"].isin(keep)].copy()
    if players.empty:
        raise ValueError("no rotation players were left after filtering the NBA game log")
    players = assign_teammate_absences(players, injured_by_team)
    players["id"] = players["game_id"] + "-" + players["player_id"]
    player_rows = players.loc[
        :,
        [
            "id",
            "game_id",
            "player",
            "game_date",
            "team",
            "opponent",
            "is_home",
            "minutes",
            "points",
            "rebounds",
            "assists",
            "threes",
            "steals",
            "blocks",
            "margin",
            "is_back_to_back",
            "teammates_out",
        ],
    ].drop_duplicates("id")
    return player_rows.reset_index(drop=True), teams.reset_index(drop=True)


def _team_frame(team_log: pd.DataFrame) -> pd.DataFrame:
    teams = team_log.copy()
    teams["team"] = teams["TEAM_ABBREVIATION"].astype(str)
    teams["official_game_id"] = teams["GAME_ID"].astype(str)
    teams["game_id"] = teams["official_game_id"] + "-" + teams["team"]
    teams["date"] = pd.to_datetime(teams["GAME_DATE"]).dt.date
    venue = teams["MATCHUP"].map(opponent_and_home)
    teams["opponent"] = venue.map(lambda item: item[0])
    teams["is_home"] = venue.map(lambda item: item[1])
    teams["minutes"] = teams["MIN"].map(parse_minutes)
    teams["points"] = pd.to_numeric(teams["PTS"], errors="coerce").fillna(0.0)
    teams["rebounds"] = pd.to_numeric(teams["REB"], errors="coerce").fillna(0.0)
    teams["assists"] = pd.to_numeric(teams["AST"], errors="coerce").fillna(0.0)
    teams["margin"] = pd.to_numeric(teams["PLUS_MINUS"], errors="coerce").fillna(0.0)
    possessions = (
        pd.to_numeric(teams["FGA"], errors="coerce").fillna(0.0)
        + 0.44 * pd.to_numeric(teams["FTA"], errors="coerce").fillna(0.0)
        - pd.to_numeric(teams["OREB"], errors="coerce").fillna(0.0)
        + pd.to_numeric(teams["TOV"], errors="coerce").fillna(0.0)
    )
    minutes = teams["minutes"].clip(lower=1.0)
    teams["pace"] = (possessions * 240.0 / minutes).clip(lower=85.0, upper=130.0).round(1)
    teams = teams.sort_values(["team", "date", "official_game_id"], kind="mergesort")
    previous = teams.groupby("team", sort=False)["date"].shift(1)
    gap = pd.to_datetime(teams["date"]) - pd.to_datetime(previous)
    teams["is_back_to_back"] = gap.dt.days.eq(1)
    clean = pd.DataFrame(
        {
            "game_id": teams["official_game_id"],
            "stored_game_id": teams["official_game_id"] + "-" + teams["team"],
            "date": teams["date"],
            "team": teams["team"],
            "opponent": teams["opponent"],
            "is_home": teams["is_home"],
            "minutes": teams["minutes"],
            "points": teams["points"],
            "rebounds": teams["rebounds"],
            "assists": teams["assists"],
            "pace": teams["pace"],
            "margin": teams["margin"],
            "is_back_to_back": teams["is_back_to_back"],
        }
    )
    return clean


def parse_scoreboard_game(game: dict[str, Any]) -> dict[str, object]:
    """Convert one live scoreboard game into a scheduled-matchup record."""
    home = game.get("homeTeam") or {}
    away = game.get("awayTeam") or {}
    status = scoreboard_status(int(game.get("gameStatus") or 1))
    home_score = home.get("score")
    away_score = away.get("score")
    live_score = ""
    if status in {"Live", "Final"} and home_score is not None and away_score is not None:
        live_score = f"{home_score}-{away_score}"
    game_time = str(game.get("gameTimeUTC") or game.get("gameEt") or "")
    game_day = date.today()
    if game_time:
        game_day = datetime.fromisoformat(game_time.replace("Z", "+00:00")).date()
    return {
        "sport": "nba",
        "game_date": game_day,
        "home_team": str(home.get("teamTricode") or ""),
        "away_team": str(away.get("teamTricode") or ""),
        "players": "",
        "referee": "",
        "competition": "nba",
        "match_status": status,
        "live_score": live_score,
        "external_id": str(game.get("gameId") or ""),
    }


def sync_nba(session: Session, today: date | None = None) -> dict[str, object]:
    """Replace NBA logs, today's scoreboard, and the injury table with live data.

    A timeout or connection error from `nba_api` loads completed box scores
    from ESPN for today and the previous 10 days, then upserts those rows
    into `nba_player_games`.
    """
    today = today or date.today()
    injuries = fetch_injury_report()
    injured_by_team: dict[str, set[str]] = {}
    for row in injuries:
        injured_by_team.setdefault(row["team"], set()).add(row["player"])
    try:
        season, player_rows, team_rows = _frames_from_nba_api(today, injured_by_team)
        source = "nba_api"
        raw_games = fetch_scoreboard_games()
    except NbaSourceError as exc:
        logger.warning("nba_api request failed (%s); loading NBA logs from ESPN", exc)
        season = nba_season_label(today)
        player_rows, team_rows = fetch_espn_season_frames(today, injured_by_team)
        source = "espn"
        raw_games = fetch_espn_scoreboard_games()
    games = [parse_scoreboard_game(game) for game in raw_games]
    games = [game for game in games if game["home_team"] and game["away_team"]]
    if not games:
        games = _slate_from_recent_games(team_rows, today)

    session.execute(delete(NbaPlayerGame))
    session.execute(delete(NbaGame))
    session.execute(delete(NbaInjury))
    session.execute(delete(ScheduledMatchup).where(ScheduledMatchup.sport == "nba"))
    session.add_all(_player_models(player_rows))
    session.add_all(_team_models(team_rows))
    session.add_all(NbaInjury(**row) for row in injuries)
    session.add_all(ScheduledMatchup(**game) for game in games)
    session.flush()
    payload = {
        "season": season,
        "source": source,
        "players": int(player_rows["player"].nunique()),
        "player_games": int(len(player_rows)),
        "team_games": int(len(team_rows)),
        "injuries": len(injuries),
        "matchups": len(games),
    }
    del player_rows, team_rows
    gc.collect()
    return payload


def _frames_from_nba_api(
    today: date,
    injured_by_team: dict[str, set[str]],
) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    season = nba_season_label(today)
    player_log = fetch_league_game_log(season, "P")
    team_log = fetch_league_game_log(season, "T")
    if player_log.empty or team_log.empty:
        season = previous_season_label(season)
        player_log = fetch_league_game_log(season, "P")
        team_log = fetch_league_game_log(season, "T")
    return season, *build_nba_frames(player_log, team_log, injured_by_team)


def _slate_from_recent_games(team_rows: pd.DataFrame, today: date) -> list[dict[str, object]]:
    """Use the latest stored games when the live board has not posted a slate yet."""
    if team_rows.empty:
        return []
    latest = max(team_rows["date"])
    if latest < today - timedelta(days=1):
        return []
    day = team_rows.loc[team_rows["date"] == latest]
    home = day.loc[day["is_home"].astype(bool)]
    slate: list[dict[str, object]] = []
    for row in home.itertuples(index=False):
        slate.append(
            {
                "sport": "nba",
                "game_date": today,
                "home_team": row.team,
                "away_team": row.opponent,
                "players": "",
                "referee": "",
                "competition": "nba",
                "match_status": "Final" if latest < today else "Scheduled",
                "live_score": "",
                "external_id": str(row.stored_game_id),
            }
        )
    return slate


def _player_models(frame: pd.DataFrame) -> list[NbaPlayerGame]:
    records = frame.to_dict(orient="records")
    models: list[NbaPlayerGame] = []
    for record in records:
        models.append(
            NbaPlayerGame(
                id=str(record["id"]),
                game_id=str(record["game_id"]),
                player=str(record["player"]),
                game_date=record["game_date"],
                team=str(record["team"]),
                opponent=str(record["opponent"]),
                is_home=bool(record["is_home"]),
                minutes=float(record["minutes"]),
                points=float(record["points"]),
                rebounds=float(record["rebounds"]),
                assists=float(record["assists"]),
                threes=float(record["threes"]),
                steals=float(record["steals"]),
                blocks=float(record["blocks"]),
                margin=float(record["margin"]),
                is_back_to_back=bool(record["is_back_to_back"]),
                teammates_out=str(record["teammates_out"] or ""),
            )
        )
    return models


def _team_models(frame: pd.DataFrame) -> list[NbaGame]:
    models: list[NbaGame] = []
    for record in frame.to_dict(orient="records"):
        models.append(
            NbaGame(
                game_id=str(record["stored_game_id"]),
                date=record["date"],
                team=str(record["team"]),
                opponent=str(record["opponent"]),
                is_home=bool(record["is_home"]),
                minutes=float(record["minutes"]),
                points=float(record["points"]),
                rebounds=float(record["rebounds"]),
                assists=float(record["assists"]),
                pace=float(record["pace"]),
            )
        )
    return models
