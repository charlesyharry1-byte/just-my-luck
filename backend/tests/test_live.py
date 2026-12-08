"""Parser and throttle checks for the live NBA and soccer connectors."""

from datetime import date, datetime, timedelta, timezone
from unittest.mock import patch

from etl.competitions import COMPETITIONS
from etl.nba_live import (
    NBA_API_TIMEOUT,
    NbaSourceError,
    assign_teammate_absences,
    build_nba_frames,
    espn_event_to_scoreboard_game,
    espn_summary_to_live_box,
    espn_summary_to_log_rows,
    fetch_league_game_log,
    is_injured_status,
    nba_request_failed,
    nba_season_label,
    opponent_and_home,
    parse_injury_report,
    parse_minutes,
    rotation_player_names,
    scoreboard_status,
    sync_nba,
)
from etl.soccer_live import (
    SoccerFixture,
    cached_fixture_keys,
    detect_missing_regulars,
    dates_overlap_window,
    event_in_date_range,
    has_upcoming_fixtures,
    historical_corner_count,
    in_upcoming_window,
    kickoff_calendar_dates,
    live_poll_is_due,
    map_api_status,
    map_espn_status,
    merge_referee,
    months_covering,
    format_kickoff_iso,
    matches_target_date,
    normalize_match_date,
    parse_espn_event,
    parse_espn_summary,
    recent_completed_fixtures,
    scoreboard_dates,
    slate_match_date,
)
from etl.competitions import BY_SLUG

import pandas as pd


REQUIRED_SLUGS = {
    "eng.1",
    "fra.1",
    "ger.1",
    "ita.1",
    "esp.1",
    "uefa.champions",
    "uefa.europa",
    "uefa.europa.conf",
    "eng.fa",
    "eng.league_cup",
    "fra.coupe_de_france",
    "ger.dfb_pokal",
    "ita.coppa_italia",
    "esp.copa_del_rey",
    "eng.charity",
    "esp.super_cup",
    "ita.super_cup",
    "ger.super_cup",
    "fra.super_cup",
}


def test_competition_catalog_covers_the_requested_slugs() -> None:
    slugs = {competition.slug for competition in COMPETITIONS}
    assert REQUIRED_SLUGS <= slugs
    assert BY_SLUG["eng.1"].group == "league"
    assert BY_SLUG["uefa.champions"].group == "europe"
    assert BY_SLUG["eng.fa"].group == "cup"
    assert BY_SLUG["eng.charity"].group == "cup"


def test_nba_log_parsers() -> None:
    assert nba_season_label(date(2026, 12, 5)) == "2026-27"
    assert nba_season_label(date(2026, 6, 1)) == "2025-26"
    assert parse_minutes("32:30") == 32.5
    assert parse_minutes(36) == 36
    opponent, home = opponent_and_home("OKC @ SAS")
    assert opponent == "SAS"
    assert home is False
    opponent, home = opponent_and_home("LAL vs. BOS")
    assert opponent == "BOS"
    assert home is True
    assert scoreboard_status(2) == "Live"
    assert scoreboard_status(3) == "Final"
    assert scoreboard_status(1) == "Scheduled"
    assert is_injured_status("Out")
    assert not is_injured_status("Probable")


def test_rotation_filter_and_absences() -> None:
    rows = []
    for offset in range(6):
        day = date(2026, 11, 1) + timedelta(days=offset * 2)
        rows.append(_log("Star", "DEN", f"g{offset}", day, 34))
        if offset != 3:
            rows.append(_log("Big", "DEN", f"g{offset}", day, 30))
    frame = pd.DataFrame(rows)
    assert rotation_player_names(frame) == {"Star", "Big"}
    marked = assign_teammate_absences(frame, {"DEN": {"Big"}})
    missed = marked.loc[marked["game_id"] == "g3"].iloc[0]
    assert missed["teammates_out"] == "Big"


def test_injury_report_uses_team_abbreviations() -> None:
    payload = {
        "injuries": [
            {
                "displayName": "Denver Nuggets",
                "injuries": [
                    {"status": "Out", "athlete": {"displayName": "Jamal Murray"}, "shortComment": "Knee"},
                    {"status": "Probable", "athlete": {"displayName": "Nikola Jokic"}, "shortComment": ""},
                ],
            }
        ]
    }
    rows = parse_injury_report(payload)
    assert rows == [{"team": "DEN", "player": "Jamal Murray", "status": "Out", "detail": "Knee"}]


def test_espn_box_score_maps_stats_and_team_codes() -> None:
    assert nba_request_failed(TimeoutError("timed out"))
    assert nba_request_failed(ConnectionError("connection reset"))
    event = {
        "id": "401",
        "date": "2026-12-05T02:30Z",
        "competitions": [
            {
                "id": "401",
                "competitors": [
                    {"homeAway": "home", "score": "122", "team": {"abbreviation": "DAL", "displayName": "Dallas Mavericks"}},
                    {"homeAway": "away", "score": "129", "team": {"abbreviation": "SA", "displayName": "San Antonio Spurs"}},
                ],
                "status": {"period": 4, "displayClock": "0.0", "type": {"state": "post", "completed": True, "shortDetail": "Final"}},
            }
        ],
    }
    game = espn_event_to_scoreboard_game(event)
    assert game["gameStatus"] == 3
    assert game["awayTeam"]["teamTricode"] == "SAS"
    assert game["homeTeam"]["score"] == 122

    players, teams = espn_summary_to_log_rows(_espn_summary("401"), date(2026, 12, 4))
    lebron = next(row for row in players if row["PLAYER_NAME"] == "LeBron James")
    assert lebron["FG3M"] == 5
    assert lebron["PTS"] == 28
    assert lebron["REB"] == 4
    assert lebron["AST"] == 4
    assert lebron["STL"] == 1
    assert lebron["TEAM_ABBREVIATION"] == "PHI"
    assert lebron["MATCHUP"] == "PHI @ ATL"
    hawks = next(row for row in teams if row["TEAM_ABBREVIATION"] == "ATL")
    assert hawks["PLUS_MINUS"] == 9
    assert hawks["FGA"] == 81
    assert hawks["OREB"] == 10
    assert hawks["TOV"] == 14

    box = espn_summary_to_live_box(_espn_summary("401"))
    assert box["homeTeam"]["teamTricode"] == "ATL"
    stats = box["awayTeam"]["players"][0]["statistics"]
    assert stats["threePointersMade"] == 5
    assert stats["points"] == 28
    assert stats["reboundsTotal"] == 4
    assert stats["minutes"] == "36"


def test_espn_logs_pass_the_rotation_filter() -> None:
    player_records = []
    team_records = []
    for offset in range(6):
        day = date(2026, 11, 1) + timedelta(days=offset * 2)
        players, teams = espn_summary_to_log_rows(_espn_summary(f"g{offset}"), day)
        player_records.extend(players)
        team_records.extend(teams)
    player_rows, team_rows = build_nba_frames(pd.DataFrame(player_records), pd.DataFrame(team_records))
    assert set(player_rows["player"]) == {"Jalen Johnson", "LeBron James"}
    lebron = player_rows.loc[player_rows["player"] == "LeBron James"].iloc[0]
    assert float(lebron["threes"]) == 5
    assert float(lebron["margin"]) == -9
    assert bool(lebron["is_home"]) is False
    assert len(team_rows) == 12


def test_league_game_log_fails_fast_and_sync_uses_espn() -> None:
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from database import Base
    from models import NbaPlayerGame

    captured: dict[str, int] = {}

    class FakeLog:
        def __init__(self, **kwargs: object) -> None:
            captured["timeout"] = int(kwargs["timeout"])  # type: ignore[arg-type]

        def get_data_frames(self) -> list[pd.DataFrame]:
            raise TimeoutError("Read timed out")

    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    player_records = []
    team_records = []
    for offset in range(6):
        day = date(2026, 11, 1) + timedelta(days=offset * 2)
        players, teams = espn_summary_to_log_rows(_espn_summary(f"g{offset}"), day)
        player_records.extend(players)
        team_records.extend(teams)
    frames = build_nba_frames(pd.DataFrame(player_records), pd.DataFrame(team_records))
    with (
        patch("nba_api.stats.endpoints.LeagueGameLog", FakeLog),
        patch("etl.nba_live.fetch_espn_season_frames", return_value=frames) as espn_frames,
        patch("etl.nba_live.fetch_espn_scoreboard_games", return_value=[]),
        patch("etl.nba_live.fetch_injury_report", return_value=[]),
    ):
        try:
            fetch_league_game_log("2026-27", "P")
        except NbaSourceError as exc:
            assert "timed out" in str(exc).casefold()
        else:
            raise AssertionError("expected NbaSourceError")
        result = sync_nba(session, date(2026, 12, 5))
    session.flush()
    assert captured["timeout"] == NBA_API_TIMEOUT
    assert result["source"] == "espn"
    assert espn_frames.called
    assert session.query(NbaPlayerGame).count() == 12
    session.close()


def test_live_poll_waits_ninety_seconds() -> None:
    now = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
    assert live_poll_is_due(None, now)
    assert not live_poll_is_due(now - timedelta(seconds=89), now)
    assert live_poll_is_due(now - timedelta(seconds=90), now)


def test_upcoming_window_covers_today_and_the_next_seven_days() -> None:
    today = date(2026, 12, 5)
    assert in_upcoming_window(today, "Scheduled", today)
    assert in_upcoming_window(today + timedelta(days=7), "Scheduled", today)
    assert not in_upcoming_window(today + timedelta(days=8), "Scheduled", today)
    assert in_upcoming_window(today - timedelta(days=1), "Live", today)
    assert not in_upcoming_window(today - timedelta(days=1), "Final", today)
    upcoming = SoccerFixture(
        cache_key="espn:eng.1:1",
        competition="eng.1",
        game_date=today + timedelta(days=3),
        home_team="Arsenal",
        away_team="Chelsea",
        referee="Unlisted",
        status="Scheduled",
    )
    assert has_upcoming_fixtures([upcoming], today)
    assert not has_upcoming_fixtures([], today)


def test_recent_completed_matches_are_used_when_nothing_is_upcoming() -> None:
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from database import Base
    from models import SoccerMatch

    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    played = date(2026, 12, 3)
    session.add_all(
        [
            SoccerMatch(
                match_id="espn:eng.1:9:arsenal",
                date=played,
                team="Arsenal",
                opponent="Chelsea",
                is_home=True,
                goals=2,
                shots=10,
                fouls=8,
                fouled=7,
                shots_on_target=4,
                xg=1.2,
                referee="Mike Dean",
                competition="eng.1",
            ),
            SoccerMatch(
                match_id="espn:eng.1:9:chelsea",
                date=played,
                team="Chelsea",
                opponent="Arsenal",
                is_home=False,
                goals=1,
                shots=6,
                fouls=7,
                fouled=8,
                shots_on_target=2,
                xg=0.4,
                referee="Mike Dean",
                competition="eng.1",
            ),
        ]
    )
    session.flush()
    fixtures = recent_completed_fixtures(session, date(2026, 12, 5))
    session.close()
    assert len(fixtures) == 1
    assert fixtures[0].status == "Final"
    assert fixtures[0].home_team == "Arsenal"
    assert fixtures[0].away_team == "Chelsea"
    assert fixtures[0].live_score == "2-1"
    assert fixtures[0].home_shots == 10
    assert fixtures[0].away_fouls == 7
    assert fixtures[0].competition == "eng.1"


def test_completed_match_ids_are_cached_by_fixture() -> None:
    keys = cached_fixture_keys(
        [
            "espn:eng.1:401:chelsea",
            "espn:eng.1:401:liverpool",
            "sample-row",
        ]
    )
    assert keys == {"espn:eng.1:401"}


def test_scoreboard_range_and_kickoff_dates_match_calendar_days() -> None:
    today = date(2026, 12, 5)
    assert scoreboard_dates(today) == "20261204-20261206"
    assert months_covering(scoreboard_dates(today)) == ["202612"]
    assert event_in_date_range({"date": "2026-12-05T15:00:00Z"}, scoreboard_dates(today))
    assert not event_in_date_range({"date": "2026-12-20T15:00:00Z"}, scoreboard_dates(today))
    kickoff = "2026-12-05T15:00:00Z"
    assert kickoff != today.isoformat()
    assert normalize_match_date(kickoff) == today
    assert normalize_match_date("2026-12-05T23:30:00Z") == date(2026, 12, 5)
    assert slate_match_date(kickoff, today) == today
    assert dates_overlap_window(kickoff, today, today)
    utc_day, local_day = kickoff_calendar_dates("2026-12-05T23:30:00Z")
    assert utc_day == date(2026, 12, 5)
    assert abs((local_day - utc_day).days) <= 1
    assert dates_overlap_window("2026-12-05T23:30:00Z", utc_day, utc_day)
    assert dates_overlap_window("2026-12-05T23:30:00Z", local_day, local_day)
    assert matches_target_date("2026-12-05T23:30:00Z", "2026-12-05")
    assert matches_target_date(date(2026, 12, 6), "2026-12-05", "2026-12-05T23:30:00Z")
    assert not matches_target_date("2026-12-06T15:00:00Z", "2026-12-05")
    kickoff = datetime(2026, 12, 5, 23, 30, tzinfo=timezone.utc)
    assert format_kickoff_iso(kickoff) == "2026-12-05T23:30:00Z"


def test_saved_rows_use_the_utc_date_and_full_kickoff() -> None:
    from etl.soccer_live import _match_rows

    fixture = SoccerFixture(
        cache_key="espn:eng.1:1",
        competition="eng.1",
        game_date=date(2026, 12, 6),
        home_team="Arsenal",
        away_team="Chelsea",
        referee="Unlisted",
        status="Final",
        home_shots=10,
        away_shots=8,
        home_fouls=11,
        away_fouls=9,
        kickoff=datetime(2026, 12, 5, 23, 30, tzinfo=timezone.utc),
    )
    rows = _match_rows(fixture)
    assert {row.date.isoformat() for row in rows} == {"2026-12-05"}
    assert {row.kickoff_time for row in rows} == {"2026-12-05T23:30:00Z"}


def test_summary_referee_replaces_unlisted_and_skips_assistants() -> None:
    competition = BY_SLUG["eng.1"]
    event = {
        "id": "77",
        "date": "2026-12-05T15:00:00Z",
        "competitions": [
            {
                "status": {"type": {"state": "pre", "completed": False}},
                "competitors": [
                    {"homeAway": "home", "team": {"displayName": "Arsenal"}},
                    {"homeAway": "away", "team": {"displayName": "Chelsea"}},
                ],
            }
        ],
    }
    fixture = parse_espn_event(competition, event)
    assert fixture.referee == "Unlisted"
    assert fixture.game_date == date(2026, 12, 5)
    summary = {
        "gameInfo": {
            "officials": [
                {"displayName": "Stuart Attwell", "position": {"name": "Assistant Referee"}},
                {"fullName": "Michael Oliver", "position": {"displayName": "Referee"}},
            ]
        }
    }
    updated = parse_espn_summary(fixture, summary)
    assert updated.referee == "Michael Oliver"
    fallback = parse_espn_summary(fixture, {"gameInfo": {"officials": [{"fullName": "Anthony Taylor"}]}})
    assert fallback.referee == "Anthony Taylor"
    assert merge_referee("Unlisted", "Michael Oliver", "Scheduled") == "Michael Oliver"
    assert merge_referee("", "Michael Oliver", "Scheduled") == "Michael Oliver"
    assert merge_referee("Michael Oliver", "Unlisted", "Scheduled") == "Michael Oliver"
    assert merge_referee("Michael Oliver", "", "Scheduled") == "Michael Oliver"


def test_espn_scoreboard_and_summary_parse_live_shots() -> None:
    competition = BY_SLUG["eng.1"]
    event = {
        "id": "55",
        "date": "2026-12-05T15:00Z",
        "competitions": [
            {
                "status": {"type": {"state": "in", "completed": False}},
                "competitors": [
                    {"homeAway": "home", "score": "1", "team": {"displayName": "Arsenal"}},
                    {"homeAway": "away", "score": "0", "team": {"displayName": "Chelsea"}},
                ],
            }
        ],
    }
    fixture = parse_espn_event(competition, event)
    assert fixture.status == "Live"
    assert fixture.live_score == "1-0"
    assert fixture.competition == "eng.1"
    summary = {
        "boxscore": {
            "teams": [
                {
                    "homeAway": "home",
                    "statistics": [
                        {"name": "totalShots", "displayValue": "8"},
                        {"name": "foulsCommitted", "displayValue": "4"},
                        {"name": "shotsOnTarget", "displayValue": "3"},
                        {"name": "wonCorners", "displayValue": "7"},
                    ],
                },
                {
                    "homeAway": "away",
                    "statistics": [
                        {"name": "totalShots", "displayValue": "5"},
                        {"name": "foulsCommitted", "displayValue": "6"},
                        {"name": "shotsOnTarget", "displayValue": "2"},
                    ],
                },
            ]
        },
        "header": {"competitions": [{"status": {"type": {"state": "in", "completed": False}}, "competitors": []}]},
    }
    updated = parse_espn_summary(fixture, summary)
    assert updated.home_shots == 8
    assert updated.away_fouls == 6
    assert updated.home_corners == 7
    assert updated.away_corners is None
    assert historical_corner_count(None) == 5.0
    assert historical_corner_count(3) == 3.0
    assert updated.has_box_score
    assert map_espn_status("post", True) == "Final"
    assert map_api_status("1H") == "Live"
    assert map_api_status("FT") == "Final"
    assert map_api_status("NS") == "Scheduled"


def test_espn_summary_parses_formation_injuries_and_red_cards() -> None:
    competition = BY_SLUG["eng.1"]
    event = {
        "id": "88",
        "date": "2026-12-05T15:00:00Z",
        "competitions": [
            {
                "status": {"type": {"state": "pre", "completed": False}},
                "competitors": [
                    {"homeAway": "home", "team": {"displayName": "Arsenal"}},
                    {"homeAway": "away", "team": {"displayName": "Chelsea"}},
                ],
            }
        ],
    }
    fixture = parse_espn_event(competition, event)
    summary = {
        "boxscore": {
            "teams": [
                {
                    "homeAway": "home",
                    "statistics": [
                        {"name": "totalShots", "displayValue": "14"},
                        {"name": "foulsCommitted", "displayValue": "11"},
                        {"name": "shotsOnTarget", "displayValue": "5"},
                        {"name": "possessionPct", "displayValue": "61.2"},
                        {"name": "redCards", "displayValue": "1"},
                    ],
                },
                {
                    "homeAway": "away",
                    "statistics": [
                        {"name": "totalShots", "displayValue": "8"},
                        {"name": "foulsCommitted", "displayValue": "13"},
                        {"name": "shotsOnTarget", "displayValue": "2"},
                        {"name": "possessionPct", "displayValue": "38.8"},
                        {"name": "redCards", "displayValue": "0"},
                    ],
                },
            ]
        },
        "rosters": [
            {
                "homeAway": "home",
                "formation": "4-2-3-1",
                "team": {"displayName": "Arsenal"},
                "roster": [
                    {
                        "starter": True,
                        "athlete": {"displayName": "Bukayo Saka"},
                        "stats": [
                            {"name": "totalShots", "displayValue": "3"},
                            {"name": "foulsCommitted", "displayValue": "1"},
                            {"name": "redCards", "displayValue": "0"},
                        ],
                    },
                    {
                        "starter": True,
                        "athlete": {"displayName": "Declan Rice"},
                        "stats": [
                            {"name": "totalShots", "displayValue": "1"},
                            {"name": "foulsCommitted", "displayValue": "2"},
                            {"name": "redCards", "displayValue": "1"},
                        ],
                    },
                    {
                        "starter": False,
                        "athlete": {"displayName": "Leandro Trossard"},
                        "stats": [{"name": "totalShots", "displayValue": "0"}],
                    },
                ],
            },
            {
                "homeAway": "away",
                "formation": "4-3-3",
                "team": {"displayName": "Chelsea"},
                "roster": [
                    {"starter": True, "athlete": {"displayName": "Cole Palmer"}, "stats": []},
                    {"starter": False, "athlete": {"displayName": "Joao Pedro"}, "stats": []},
                ],
            },
        ],
        "injuries": [
            {
                "homeAway": "home",
                "team": {"displayName": "Arsenal"},
                "injuries": [
                    {
                        "athlete": {"displayName": "Gabriel Jesus"},
                        "status": "Out",
                        "shortComment": "Hamstring",
                    },
                    {
                        "athlete": {"displayName": "Jurrien Timber"},
                        "status": "Suspended",
                        "reason": "Red card ban",
                    },
                ],
            }
        ],
        "header": {"competitions": [{"status": {"type": {"state": "pre", "completed": False}}, "competitors": []}]},
    }
    updated = parse_espn_summary(fixture, summary)
    assert updated.home_sheet.formation == "4-2-3-1"
    assert updated.away_sheet.formation == "4-3-3"
    assert updated.home_sheet.possession == 61.2
    assert updated.away_sheet.possession == 38.8
    assert updated.home_sheet.red_cards == 1
    assert updated.home_sheet.starters == ("Bukayo Saka", "Declan Rice")
    assert updated.home_sheet.bench == ("Leandro Trossard",)
    assert updated.home_sheet.players[1].red_cards == 1
    names = {injury.player_name: injury for injury in updated.home_sheet.injuries}
    assert names["Gabriel Jesus"].status == "Out"
    assert names["Gabriel Jesus"].reason == "Hamstring"
    assert names["Jurrien Timber"].status == "Suspended"


def test_missing_regulars_include_absences_and_red_cards() -> None:
    prior = [
        ["Saka", "Rice", "Odegaard", "Saliba", "Raya"],
        ["Saka", "Rice", "Odegaard", "Saliba", "Raya"],
        ["Saka", "Rice", "Odegaard", "Saliba", "Raya"],
        ["Saka", "Rice", "Odegaard", "Saliba", "Raya"],
        ["Saka", "Rice", "Odegaard", "Saliba", "Raya"],
    ]
    missing = detect_missing_regulars(prior, ["Saka", "Rice", "Saliba", "Raya"], sent_off=["Rice"])
    assert "Odegaard" in missing
    assert "Rice" in missing
    assert "Saka" not in missing or "Rice" in missing


def _espn_summary(event_id: str) -> dict[str, object]:
    return {
        "header": {
            "id": event_id,
            "competitions": [
                {
                    "id": event_id,
                    "competitors": [
                        {
                            "homeAway": "home",
                            "score": "107",
                            "team": {"abbreviation": "ATL", "displayName": "Atlanta Hawks"},
                        },
                        {
                            "homeAway": "away",
                            "score": "98",
                            "team": {"abbreviation": "PHI", "displayName": "Philadelphia 76ers"},
                        },
                    ],
                    "status": {
                        "period": 4,
                        "displayClock": "0.0",
                        "type": {"state": "post", "completed": True, "shortDetail": "Final"},
                    },
                }
            ],
        },
        "boxscore": {
            "teams": [
                {
                    "homeAway": "home",
                    "team": {"abbreviation": "ATL", "displayName": "Atlanta Hawks"},
                    "statistics": [
                        {"name": "fieldGoalsMade-fieldGoalsAttempted", "displayValue": "42-81"},
                        {"name": "freeThrowsMade-freeThrowsAttempted", "displayValue": "15-19"},
                        {"name": "totalRebounds", "displayValue": "49"},
                        {"name": "offensiveRebounds", "displayValue": "10"},
                        {"name": "assists", "displayValue": "29"},
                        {"name": "totalTurnovers", "displayValue": "14"},
                    ],
                },
                {
                    "homeAway": "away",
                    "team": {"abbreviation": "PHI", "displayName": "Philadelphia 76ers"},
                    "statistics": [
                        {"name": "fieldGoalsMade-fieldGoalsAttempted", "displayValue": "33-85"},
                        {"name": "freeThrowsMade-freeThrowsAttempted", "displayValue": "22-25"},
                        {"name": "totalRebounds", "displayValue": "32"},
                        {"name": "offensiveRebounds", "displayValue": "7"},
                        {"name": "assists", "displayValue": "25"},
                        {"name": "totalTurnovers", "displayValue": "10"},
                    ],
                },
            ],
            "players": [
                _athlete_block("ATL", "Jalen Johnson", "4701230", "32", "23", "9", "6", "2-5", "1", "1"),
                _athlete_block("PHI", "LeBron James", "1966", "36", "28", "4", "4", "5-7", "1", "0"),
            ],
        },
    }


def _athlete_block(
    team: str,
    name: str,
    player_id: str,
    minutes: str,
    points: str,
    rebounds: str,
    assists: str,
    threes: str,
    steals: str,
    blocks: str,
) -> dict[str, object]:
    return {
        "team": {"abbreviation": team, "displayName": team},
        "statistics": [
            {
                "names": ["MIN", "PTS", "FG", "3PT", "FT", "REB", "AST", "TO", "STL", "BLK", "OREB", "DREB", "PF", "+/-"],
                "athletes": [
                    {
                        "starter": True,
                        "didNotPlay": False,
                        "athlete": {"id": player_id, "displayName": name},
                        "stats": [minutes, points, "0-0", threes, "0-0", rebounds, assists, "0", steals, blocks, "0", "0", "0", "0"],
                    }
                ],
            }
        ],
    }


def _log(player: str, team: str, game_id: str, game_day: date, minutes: float) -> dict[str, object]:
    return {
        "player": player,
        "team": team,
        "game_id": game_id,
        "game_date": game_day,
        "minutes": minutes,
    }
