"""Sample NBA player logs, soccer matches, and today's scheduled matchups.

Run from the backend directory:

    python -m etl.seed_data

Historical soccer rows always include fouls and fouled for both teams.
Fouled on one side is the foul count committed by the opponent.
Each match, including today's upcoming slate, has one referee.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sqlalchemy import delete
from sqlalchemy.orm import Session

from models import NbaGame, NbaPlayerGame, ScheduledMatchup, SoccerMatch

NBA_SEASON_START = date(2026, 10, 21)
SOCCER_SEASON_START = date(2026, 8, 15)
SAMPLE_HISTORY_END = date(2026, 12, 4)
MIN_TEAM_GAMES = 26
MAX_TRACKED_ABSENCES = 4
ABSENCE_RATE = 0.12

NBA_TEAMS: tuple[str, ...] = (
    "ATL",
    "BOS",
    "BKN",
    "CHA",
    "CHI",
    "CLE",
    "DAL",
    "DEN",
    "DET",
    "GSW",
    "HOU",
    "IND",
    "LAC",
    "LAL",
    "MEM",
    "MIA",
    "MIL",
    "MIN",
    "NOP",
    "NYK",
    "OKC",
    "ORL",
    "PHI",
    "PHX",
    "POR",
    "SAC",
    "SAS",
    "TOR",
    "UTA",
    "WAS",
)

SOCCER_TEAMS: tuple[str, ...] = (
    "Arsenal",
    "Manchester City",
    "Liverpool",
    "Chelsea",
    "Manchester United",
    "Tottenham",
    "Newcastle",
    "Aston Villa",
    "Brighton",
    "West Ham",
    "Bournemouth",
    "Fulham",
)

NBA_SLATE: tuple[tuple[str, str], ...] = (
    ("DEN", "NYK"),
    ("DAL", "MIN"),
    ("OKC", "POR"),
    ("MIL", "PHI"),
    ("BOS", "LAL"),
    ("GSW", "PHX"),
    ("CLE", "SAS"),
    ("IND", "HOU"),
)

SOCCER_SLATE: tuple[tuple[str, str], ...] = (
    ("Arsenal", "Chelsea"),
    ("Liverpool", "Manchester City"),
    ("Tottenham", "Newcastle"),
    ("Aston Villa", "Brighton"),
)

REFEREES: tuple[str, ...] = (
    "Michael Oliver",
    "Anthony Taylor",
    "Paul Tierney",
    "Stuart Attwell",
    "Simon Hooper",
    "Chris Kavanagh",
    "Robert Jones",
    "Andy Madley",
)


@dataclass(frozen=True)
class PlayerProfile:
    """Season-average shape used to draw one player's box scores."""

    name: str
    team: str
    minutes: float
    points: float
    rebounds: float
    assists: float
    threes: float
    teammates: tuple[str, ...]


PLAYERS: tuple[PlayerProfile, ...] = (
    PlayerProfile("Nikola Jokic", "DEN", 35.0, 26.4, 12.4, 9.2, 1.1, ("Jamal Murray", "Aaron Gordon")),
    PlayerProfile("Luka Doncic", "DAL", 37.0, 33.0, 8.4, 9.0, 3.6, ("Kyrie Irving", "P.J. Washington")),
    PlayerProfile("Shai Gilgeous-Alexander", "OKC", 34.5, 31.2, 5.4, 6.2, 1.3, ("Jalen Williams", "Chet Holmgren")),
    PlayerProfile("Giannis Antetokounmpo", "MIL", 35.5, 30.4, 11.6, 6.1, 0.6, ("Damian Lillard", "Brook Lopez")),
    PlayerProfile("Jayson Tatum", "BOS", 36.5, 27.1, 8.5, 5.0, 3.1, ("Jaylen Brown", "Jrue Holiday")),
    PlayerProfile("Anthony Edwards", "MIN", 36.0, 26.8, 5.6, 4.6, 3.3, ("Rudy Gobert", "Julius Randle")),
    PlayerProfile("Stephen Curry", "GSW", 32.5, 25.5, 4.4, 5.6, 4.8, ("Draymond Green", "Andrew Wiggins")),
    PlayerProfile("Kevin Durant", "PHX", 36.0, 27.2, 6.6, 4.4, 2.2, ("Devin Booker", "Bradley Beal")),
    PlayerProfile("LeBron James", "LAL", 34.5, 24.2, 7.6, 8.2, 2.1, ("Anthony Davis", "Austin Reaves")),
    PlayerProfile("Joel Embiid", "PHI", 33.5, 28.4, 10.8, 4.4, 1.2, ("Tyrese Maxey", "Paul George")),
    PlayerProfile("Anthony Davis", "LAL", 35.0, 25.0, 11.8, 3.4, 0.4, ("LeBron James", "Austin Reaves")),
    PlayerProfile("Jaylen Brown", "BOS", 34.5, 23.2, 5.6, 4.2, 1.8, ("Jayson Tatum", "Jrue Holiday")),
    PlayerProfile("Donovan Mitchell", "CLE", 35.5, 24.8, 4.4, 4.8, 3.2, ("Darius Garland", "Evan Mobley")),
    PlayerProfile("Victor Wembanyama", "SAS", 32.5, 23.6, 10.8, 3.8, 1.9, ("De'Aaron Fox", "Chris Paul")),
    PlayerProfile("Tyrese Haliburton", "IND", 33.0, 18.8, 3.9, 9.4, 2.7, ("Pascal Siakam", "Myles Turner")),
)

PROFILES: dict[str, PlayerProfile] = {profile.name: profile for profile in PLAYERS}
TRACKED_TEAMS: frozenset[str] = frozenset(profile.team for profile in PLAYERS)
OPPONENTS: tuple[str, ...] = tuple(team for team in NBA_TEAMS if team not in TRACKED_TEAMS)


def build_nba_history(
    rng: np.random.Generator,
    today: date,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return player logs and team-game rows dated strictly before `today`."""
    end = history_cutoff(today)
    rosters = _rosters()
    absence_counts = {profile.name: 0 for profile in PLAYERS}
    player_rows: list[dict[str, object]] = []
    team_rows: list[dict[str, object]] = []

    for team in sorted(rosters):
        game_days = _game_dates(rng, NBA_SEASON_START, end, MIN_TEAM_GAMES)
        if len(game_days) < MIN_TEAM_GAMES:
            raise RuntimeError(f"{team} produced {len(game_days)} games before {end.isoformat()}")
        for game_day in game_days:
            opponent = str(rng.choice(np.array(OPPONENTS)))
            is_home = bool(float(rng.random()) < 0.5)
            home_points, away_points = _final_scores(rng)
            if is_home:
                team_points, opponent_points = home_points, away_points
            else:
                team_points, opponent_points = away_points, home_points
            margin = team_points - opponent_points
            game_id = f"{game_day.isoformat()}-{team}-{opponent}"
            team_rows.append(
                {
                    "game_id": game_id,
                    "date": game_day,
                    "team": team,
                    "opponent": opponent,
                    "is_home": is_home,
                    "minutes": 240.0,
                    "points": float(team_points),
                    "rebounds": float(_count(rng, 44, 4.0, 30, 60)),
                    "assists": float(_count(rng, 26, 3.0, 15, 40)),
                    "pace": round(float(np.clip(rng.normal(100.5, 2.4), 94, 108)), 1),
                }
            )

            absent: set[str] = set()
            for name in rosters[team]:
                for teammate in PROFILES[name].teammates:
                    roll = float(rng.random())
                    capped = teammate in absence_counts and absence_counts[teammate] >= MAX_TRACKED_ABSENCES
                    if roll < ABSENCE_RATE and not capped:
                        absent.add(teammate)
                        if teammate in absence_counts:
                            absence_counts[teammate] += 1

            for name in rosters[team]:
                if name in absent:
                    continue
                profile = PROFILES[name]
                teammates_out = ", ".join(teammate for teammate in profile.teammates if teammate in absent)
                player_rows.append(
                    {
                        "id": f"{game_id}-{_slug(name)}",
                        "game_id": game_id,
                        "player": name,
                        "game_date": game_day,
                        "team": team,
                        "opponent": opponent,
                        "is_home": is_home,
                        "margin": float(margin),
                        "teammates_out": teammates_out,
                        **_box_score(rng, profile, margin, bool(teammates_out)),
                    }
                )

    player_logs = pd.DataFrame(player_rows)
    player_logs = _mark_back_to_backs(player_logs)
    team_games = pd.DataFrame(team_rows)
    return player_logs, team_games


def build_soccer_history(rng: np.random.Generator, today: date) -> pd.DataFrame:
    """Return both sides of each historical match, always with fouls and fouled."""
    end = history_cutoff(today)
    pairs = [(home, away) for index, home in enumerate(SOCCER_TEAMS) for away in SOCCER_TEAMS[index + 1 :]]
    order = rng.permutation(len(pairs))
    used: dict[date, set[str]] = {}
    cursor = SOCCER_SEASON_START
    rows: list[dict[str, object]] = []

    for position in order:
        team_a, team_b = pairs[int(position)]
        match_day = _next_open_date(cursor, end, used, team_a, team_b)
        home_is_a = bool(float(rng.random()) < 0.5)
        home_team, away_team = (team_a, team_b) if home_is_a else (team_b, team_a)
        home_stats = _attacking_stats(rng)
        away_stats = _attacking_stats(rng)
        referee = str(rng.choice(np.array(REFEREES)))
        fixture_id = f"{match_day.isoformat()}-{_slug(home_team)}-{_slug(away_team)}"
        rows.append(
            _soccer_row(match_day, fixture_id, home_team, away_team, True, home_stats, away_stats["fouls"], referee)
        )
        rows.append(
            _soccer_row(match_day, fixture_id, away_team, home_team, False, away_stats, home_stats["fouls"], referee)
        )
        cursor = match_day

    matches = pd.DataFrame(rows)
    if matches.empty:
        raise RuntimeError("soccer history is empty")
    return matches.sort_values(["date", "fixture_id", "team"], kind="mergesort").reset_index(drop=True)


def build_scheduled_matchups(today: date) -> pd.DataFrame:
    """Return NBA and soccer matchups dated `today`, with no box score yet."""
    rows: list[dict[str, object]] = []
    for home_team, away_team in NBA_SLATE:
        names = _players_on(home_team) + _players_on(away_team)
        rows.append(
            {
                "sport": "nba",
                "game_date": today,
                "home_team": home_team,
                "away_team": away_team,
                "players": ", ".join(names),
                "referee": "",
            }
        )
    for (home_team, away_team), referee in zip(SOCCER_SLATE, REFEREES[: len(SOCCER_SLATE)], strict=True):
        rows.append(
            {
                "sport": "soccer",
                "game_date": today,
                "home_team": home_team,
                "away_team": away_team,
                "players": "",
                "referee": referee,
            }
        )
    return pd.DataFrame(rows)


def history_cutoff(today: date) -> date:
    """Last date allowed in the historical sample."""
    return min(today - timedelta(days=1), SAMPLE_HISTORY_END)


def assert_soccer_referees(matches: pd.DataFrame, scheduled: pd.DataFrame) -> None:
    """Raise when a historical or upcoming soccer match has no shared referee."""
    if "referee" not in matches.columns:
        raise ValueError("soccer matches must include a referee")
    names = matches["referee"].astype(str).str.strip()
    if names.eq("").any() or matches["referee"].isna().any():
        raise ValueError("every historical soccer row needs a referee")

    left = matches.loc[:, ["date", "team", "opponent", "referee"]]
    right = left.rename(columns={"team": "opponent", "opponent": "team", "referee": "opponent_referee"})
    paired = left.merge(right, on=["date", "team", "opponent"], how="left", validate="1:1")
    if paired["opponent_referee"].isna().any() or not paired["referee"].eq(paired["opponent_referee"]).all():
        raise ValueError("both teams in a match must share a referee")

    if "referee" not in scheduled.columns:
        raise ValueError("scheduled matchups must include a referee")
    upcoming = scheduled.loc[scheduled["sport"] == "soccer", "referee"].astype(str).str.strip()
    if upcoming.empty or upcoming.eq("").any():
        raise ValueError("today's soccer matches need a referee")


def assert_soccer_fouls_recorded(matches: pd.DataFrame) -> None:
    """Raise when any row omits fouls or fouled, or the two sides disagree."""
    required = ("fouls", "fouled")
    missing = [column for column in required if column not in matches.columns]
    if missing:
        raise ValueError(f"soccer matches must include {', '.join(missing)}")
    if matches.empty:
        raise ValueError("soccer matches must include fouls and fouled")
    if matches["fouls"].isna().any() or matches["fouled"].isna().any():
        raise ValueError("every soccer row needs numeric fouls and fouled")
    if (matches["fouls"] < 0).any() or (matches["fouled"] < 0).any():
        raise ValueError("fouls and fouled must be zero or positive")

    left = matches.loc[:, ["date", "team", "opponent", "fouls", "fouled"]]
    right = left.rename(
        columns={
            "team": "opponent",
            "opponent": "team",
            "fouls": "opponent_fouls",
            "fouled": "opponent_fouled",
        }
    )
    paired = left.merge(right, on=["date", "team", "opponent"], how="left", validate="1:1")
    if paired["opponent_fouls"].isna().any():
        raise ValueError("every soccer team row needs an opponent row so fouls and fouled stay paired")
    if not paired["fouled"].eq(paired["opponent_fouls"]).all():
        raise ValueError("fouled must equal the opponent's fouls")
    if not paired["fouls"].eq(paired["opponent_fouled"]).all():
        raise ValueError("fouls must equal the times the opponent was fouled")


def validate_sample(
    player_logs: pd.DataFrame,
    team_games: pd.DataFrame,
    matches: pd.DataFrame,
    scheduled: pd.DataFrame,
    today: date,
) -> None:
    """Raise when the generated sample misses a contract the feature layer needs."""
    assert_soccer_fouls_recorded(matches)
    if player_logs["player"].nunique() != len(PLAYERS):
        raise ValueError("expected logs for 15 NBA players")
    if len(team_games) < 40:
        raise ValueError("expected at least 40 NBA team games")
    if int(player_logs.groupby("player").size().min()) < 20:
        raise ValueError("each NBA player needs at least 20 historical games")
    if matches["fixture_id"].nunique() < 60:
        raise ValueError("expected at least 60 historical soccer matches")
    if player_logs["teammates_out"].astype(str).str.len().eq(0).all():
        raise ValueError("expected occasional teammate absences")
    if not player_logs["is_back_to_back"].astype(bool).any():
        raise ValueError("expected at least one back-to-back")
    if not player_logs["margin"].abs().gt(15).any():
        raise ValueError("expected at least one blowout margin")
    cutoff = history_cutoff(today)
    if pd.to_datetime(player_logs["game_date"]).dt.date.max() > cutoff:
        raise ValueError("NBA logs must stay on or before the history cutoff")
    if pd.to_datetime(matches["date"]).dt.date.max() > cutoff:
        raise ValueError("soccer matches must stay on or before the history cutoff")
    scheduled_dates = set(pd.to_datetime(scheduled["game_date"]).dt.date)
    if scheduled_dates != {today}:
        raise ValueError("scheduled matchups must be dated today")
    if set(scheduled["sport"]) != {"nba", "soccer"}:
        raise ValueError("today's slate needs both NBA and soccer matchups")
    assert_soccer_referees(matches, scheduled)
    if not matches["fouls"].between(8, 18).all():
        raise ValueError("soccer fouls must be between 8 and 18 per team")


def seed_database(session: Session, today: date | None = None, seed: int = 42) -> dict[str, int]:
    """Replace sample NBA and soccer rows, then insert a fresh draw."""
    today = today or date.today()
    rng = np.random.default_rng(seed)
    player_logs, team_games = build_nba_history(rng, today)
    matches = build_soccer_history(rng, today)
    scheduled = build_scheduled_matchups(today)
    validate_sample(player_logs, team_games, matches, scheduled, today)

    session.execute(delete(NbaPlayerGame))
    session.execute(delete(NbaGame))
    session.execute(delete(SoccerMatch))
    session.execute(delete(ScheduledMatchup))
    session.add_all(_nba_player_models(player_logs))
    session.add_all(_nba_team_models(team_games))
    session.add_all(_soccer_models(matches))
    session.add_all(_scheduled_models(scheduled))
    session.flush()
    return {
        "nba_player_games": int(len(player_logs)),
        "nba_players": int(player_logs["player"].nunique()),
        "nba_team_games": int(len(team_games)),
        "soccer_matches": int(matches["fixture_id"].nunique()),
        "soccer_rows": int(len(matches)),
        "scheduled_matchups": int(len(scheduled)),
    }


def main() -> None:
    """Recreate SQLite tables and write the sample into the database."""
    from database import SessionLocal, recreate_db

    today = date.today()
    recreate_db()
    session = SessionLocal()
    try:
        counts = seed_database(session, today=today)
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
    print(
        f"Seeded {counts['nba_player_games']} NBA player games "
        f"for {counts['nba_players']} players "
        f"({counts['nba_team_games']} team games)."
    )
    print(
        f"Seeded {counts['soccer_matches']} soccer matches "
        f"({counts['soccer_rows']} team rows) with fouls, fouled, and a referee on every row."
    )
    print(f"Seeded {counts['scheduled_matchups']} matchups for {today.isoformat()}.")


def _rosters() -> dict[str, list[str]]:
    rosters: dict[str, list[str]] = {}
    for profile in PLAYERS:
        rosters.setdefault(profile.team, []).append(profile.name)
    return rosters


def _players_on(team: str) -> list[str]:
    return [profile.name for profile in PLAYERS if profile.team == team]


def _game_dates(rng: np.random.Generator, start: date, end: date, minimum: int) -> list[date]:
    if end < start:
        return []
    dates: list[date] = []
    current = start
    while current <= end:
        dates.append(current)
        roll = float(rng.random())
        if roll < 0.20:
            gap = 1
        elif roll < 0.75:
            gap = 2
        else:
            gap = 3
        current += timedelta(days=gap)

    guard = 0
    while len(set(dates)) < minimum:
        guard += 1
        if guard > 500:
            break
        inserted = False
        ordered = sorted(set(dates))
        for index in range(len(ordered) - 1):
            if (ordered[index + 1] - ordered[index]).days >= 3:
                dates.append(ordered[index] + timedelta(days=1))
                inserted = True
                break
        if inserted:
            continue
        occupied = set(dates)
        probe = end
        while probe >= start and probe in occupied:
            probe -= timedelta(days=1)
        if probe < start:
            break
        dates.append(probe)
    return sorted(set(dates))


def _final_scores(rng: np.random.Generator) -> tuple[int, int]:
    home = int(np.clip(round(float(rng.normal(114, 7.5))), 92, 142))
    away = int(np.clip(round(float(rng.normal(111, 7.5))), 92, 142))
    if float(rng.random()) < 0.16:
        margin = int(rng.integers(16, 29))
        if float(rng.random()) < 0.5:
            home = min(150, away + margin)
        else:
            away = min(150, home + margin)
    return home, away


def _box_score(
    rng: np.random.Generator,
    profile: PlayerProfile,
    margin: int,
    teammate_missing: bool,
) -> dict[str, float]:
    usage = 1.08 if teammate_missing else 1.0
    minute_mean = profile.minutes - (5.0 if abs(margin) > 15 else 0.0)
    minutes = round(float(np.clip(rng.normal(minute_mean, 2.6), 22, 42)), 1)
    points = _count(rng, profile.points * usage, 6.0, 0, 70)
    rebounds = _count(rng, profile.rebounds, 2.8, 0, 24)
    assists = _count(rng, profile.assists * (1.05 if teammate_missing else 1.0), 2.4, 0, 20)
    threes = _count(rng, profile.threes, 1.3, 0, 12)
    threes = min(threes, points // 3 + 2)
    return {
        "minutes": minutes,
        "points": float(points),
        "rebounds": float(rebounds),
        "assists": float(assists),
        "threes": float(threes),
    }


def _mark_back_to_backs(player_logs: pd.DataFrame) -> pd.DataFrame:
    frame = player_logs.copy()
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    frame = frame.sort_values(["player", "game_date", "game_id"], kind="mergesort")
    previous = frame.groupby("player", sort=False)["game_date"].shift(1)
    frame["is_back_to_back"] = (frame["game_date"] - previous).dt.days.eq(1)
    frame["game_date"] = frame["game_date"].dt.date
    return frame.reset_index(drop=True)


def _attacking_stats(rng: np.random.Generator) -> dict[str, float]:
    goals = min(6, int(rng.poisson(1.35)))
    shots = max(goals, int(rng.integers(8, 22)))
    shots_on_target = int(rng.integers(goals, shots + 1))
    xg = round(
        float(np.clip(rng.normal(0.42 + 0.22 * goals + 0.05 * shots_on_target, 0.25), 0.05, 4.8)),
        2,
    )
    fouls = int(rng.integers(8, 19))
    return {
        "goals": float(goals),
        "shots": float(shots),
        "shots_on_target": float(shots_on_target),
        "xg": xg,
        "fouls": float(fouls),
        "corners": float(int(rng.integers(2, 12))),
    }


def _soccer_row(
    match_day: date,
    fixture_id: str,
    team: str,
    opponent: str,
    is_home: bool,
    stats: dict[str, float],
    fouled: float,
    referee: str,
) -> dict[str, object]:
    return {
        "match_id": f"{fixture_id}-{_slug(team)}",
        "fixture_id": fixture_id,
        "date": match_day,
        "team": team,
        "opponent": opponent,
        "is_home": is_home,
        "goals": stats["goals"],
        "shots": stats["shots"],
        "corners": int(stats.get("corners", 5)),
        "fouls": int(stats["fouls"]),
        "fouled": float(fouled),
        "shots_on_target": stats["shots_on_target"],
        "xg": stats["xg"],
        "referee": referee,
    }


def _next_open_date(
    cursor: date,
    end: date,
    used: dict[date, set[str]],
    team_a: str,
    team_b: str,
) -> date:
    match_day = cursor
    while match_day <= end:
        booked = used.setdefault(match_day, set())
        if team_a not in booked and team_b not in booked and len(booked) < 8:
            booked.add(team_a)
            booked.add(team_b)
            return match_day
        match_day += timedelta(days=1)
    raise RuntimeError("could not schedule the soccer sample before the history cutoff")


def _count(rng: np.random.Generator, mean: float, std: float, low: int, high: int) -> int:
    value = int(round(float(rng.normal(mean, std))))
    return max(low, min(high, value))


def player_slug(name: str) -> str:
    """Return the URL id for a player name."""
    return _slug(name)


def _slug(name: str) -> str:
    cleaned = name.lower().replace("'", "").replace(".", "")
    return "-".join(cleaned.split())


def _as_python(value: object) -> object:
    if isinstance(value, pd.Timestamp):
        return value.date()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _records(frame: pd.DataFrame, columns: list[str]) -> list[dict[str, object]]:
    records = frame.loc[:, columns].to_dict(orient="records")
    return [{key: _as_python(value) for key, value in record.items()} for record in records]


def _nba_player_models(player_logs: pd.DataFrame) -> list[NbaPlayerGame]:
    columns = [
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
        "margin",
        "is_back_to_back",
        "teammates_out",
    ]
    return [NbaPlayerGame(**record) for record in _records(player_logs, columns)]


def _nba_team_models(team_games: pd.DataFrame) -> list[NbaGame]:
    columns = [
        "game_id",
        "date",
        "team",
        "opponent",
        "is_home",
        "minutes",
        "points",
        "rebounds",
        "assists",
        "pace",
    ]
    return [NbaGame(**record) for record in _records(team_games, columns)]


def _soccer_models(matches: pd.DataFrame) -> list[SoccerMatch]:
    columns = [
        "match_id",
        "date",
        "team",
        "opponent",
        "is_home",
        "goals",
        "shots",
        "corners",
        "fouls",
        "fouled",
        "shots_on_target",
        "xg",
        "referee",
    ]
    return [SoccerMatch(**record) for record in _records(matches, columns)]


def _scheduled_models(scheduled: pd.DataFrame) -> list[ScheduledMatchup]:
    columns = ["sport", "game_date", "home_team", "away_team", "players", "referee"]
    return [ScheduledMatchup(**record) for record in _records(scheduled, columns)]


if __name__ == "__main__":
    main()
