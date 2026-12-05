"""Live NBA game logs, today's scoreboard, and the ESPN injury report.

Player logs come from `nba_api` LeagueGameLog for the current season. Today's
matchups come from the live scoreboard. Injured teammates come from ESPN's
public NBA injuries JSON so the Without Teammate filter can list real players.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

import httpx
import pandas as pd
from sqlalchemy import delete
from sqlalchemy.orm import Session

from models import NbaGame, NbaInjury, NbaPlayerGame, ScheduledMatchup

ESPN_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
MIN_ROTATION_GAMES = 5
MIN_ROTATION_MINUTES = 12.0
ABSENCE_WINDOW_DAYS = 30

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


def team_abbreviation(name: str, explicit: str | None = None) -> str:
    """Map an ESPN team name onto the abbreviation stored with game logs."""
    if explicit:
        return explicit
    return NBA_TEAM_ABBREVIATIONS.get(name.strip(), "")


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
    """Download one LeagueGameLog table. `player_or_team` is `P` or `T`."""
    from nba_api.stats.endpoints import LeagueGameLog

    log = LeagueGameLog(
        season=season,
        player_or_team_abbreviation=player_or_team,
        season_type_all_star="Regular Season",
        timeout=90,
    )
    frames = log.get_data_frames()
    if not frames:
        return pd.DataFrame()
    return frames[0]


def fetch_scoreboard_games() -> list[dict[str, Any]]:
    """Return today's games from the NBA live scoreboard."""
    from nba_api.live.nba.endpoints import scoreboard

    board = scoreboard.ScoreBoard()
    games = board.games.get_dict()
    return list(games or [])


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
    """Replace NBA logs, today's scoreboard, and the injury table with live data."""
    today = today or date.today()
    season = nba_season_label(today)
    player_log = fetch_league_game_log(season, "P")
    team_log = fetch_league_game_log(season, "T")
    if player_log.empty or team_log.empty:
        season = previous_season_label(season)
        player_log = fetch_league_game_log(season, "P")
        team_log = fetch_league_game_log(season, "T")
    injuries = fetch_injury_report()
    injured_by_team: dict[str, set[str]] = {}
    for row in injuries:
        injured_by_team.setdefault(row["team"], set()).add(row["player"])
    player_rows, team_rows = build_nba_frames(player_log, team_log, injured_by_team)
    games = [parse_scoreboard_game(game) for game in fetch_scoreboard_games()]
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
    return {
        "season": season,
        "players": int(player_rows["player"].nunique()),
        "player_games": int(len(player_rows)),
        "team_games": int(len(team_rows)),
        "injuries": len(injuries),
        "matchups": len(games),
    }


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
