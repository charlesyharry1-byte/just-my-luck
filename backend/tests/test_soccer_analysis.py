"""Deep soccer match analysis helpers and API payload."""

from datetime import date, timedelta

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from database import Base
from etl.soccer_analysis import build_soccer_match_analysis, categorize_availability, play_style_tags
from etl.soccer_live import SoccerInjury, detect_missing_regulars
from models import ScheduledMatchup, SoccerMatch


def test_play_style_tags_use_l10_thresholds() -> None:
    tags = play_style_tags(shots_l10=15.0, fouls_l10=13.0, possession_l10=60.0, shots_allowed_l10=9.0)
    assert tags == ["High-Volume Shooters", "Possession Heavy", "High-Press / Physical"]
    counter = play_style_tags(shots_l10=9.0, fouls_l10=8.0, possession_l10=40.0, shots_allowed_l10=15.0)
    assert "Low Block / Counter" in counter
    assert "Concedes High Shots" in counter
    assert "Possession Heavy" not in counter


def test_dropped_regulars_are_separated_from_injuries() -> None:
    prior = [["Saka", "Rice", "Odegaard"]] * 5
    availability = categorize_availability(
        [SoccerInjury(player_name="Gabriel Jesus", status="Out", reason="Hamstring")],
        bench=["Odegaard", "Trossard"],
        current_starters=["Saka", "Rice"],
        prior_xi=prior,
        player_boxes=[[{"name": "Odegaard", "shots": 2, "fouls": 1, "starter": True}]] * 5,
    )
    assert availability["injured"][0]["player_name"] == "Gabriel Jesus"
    assert availability["dropped_to_bench"][0]["player_name"] == "Odegaard"
    assert availability["dropped_to_bench"][0]["shots_l10"] == 2


def test_detect_missing_regulars_requires_a_stable_xi() -> None:
    assert detect_missing_regulars([["Saka"]], ["Rice"]) == []


def test_analysis_builds_from_stored_history() -> None:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    today = date(2026, 12, 5)
    for offset in range(10):
        day = today - timedelta(days=offset + 1)
        shots = 16 if offset else 9
        session.add_all(
            [
                SoccerMatch(
                    match_id=f"espn:eng.1:{100 + offset}:arsenal",
                    date=day,
                    team="Arsenal",
                    opponent="Chelsea",
                    is_home=True,
                    goals=2,
                    shots=shots,
                    fouls=13,
                    fouled=8,
                    shots_on_target=5,
                    xg=1.4,
                    referee="Michael Oliver",
                    competition="eng.1",
                    red_cards=1 if offset == 0 else 0,
                    possession=59.0,
                    formation="4-2-3-1",
                    missing_regulars='["Odegaard"]' if offset == 0 else "[]",
                    starters='["Saka", "Rice", "Odegaard"]' if offset else '["Saka", "Rice"]',
                    player_stats='[{"name": "Saka", "starter": true, "shots": 3, "fouls": 1, "red_cards": 0}]',
                ),
                SoccerMatch(
                    match_id=f"espn:eng.1:{100 + offset}:chelsea",
                    date=day,
                    team="Chelsea",
                    opponent="Arsenal",
                    is_home=False,
                    goals=1,
                    shots=8,
                    fouls=11,
                    fouled=13,
                    shots_on_target=2,
                    xg=0.7,
                    referee="Michael Oliver",
                    competition="eng.1",
                    red_cards=0,
                    possession=41.0,
                    formation="4-3-3",
                    missing_regulars="[]",
                    starters='["Palmer", "Jackson"]',
                    player_stats="[]",
                ),
            ]
        )
    session.add(
        ScheduledMatchup(
            sport="soccer",
            game_date=today,
            home_team="Arsenal",
            away_team="Chelsea",
            players="",
            referee="Michael Oliver",
            competition="eng.1",
            external_id="espn:eng.1:88",
        )
    )
    session.flush()
    payload = build_soccer_match_analysis(
        session,
        "espn:eng.1:88",
        summary={
            "rosters": [
                {
                    "homeAway": "home",
                    "formation": "4-2-3-1",
                    "team": {"displayName": "Arsenal"},
                    "roster": [
                        {"starter": True, "athlete": {"displayName": "Bukayo Saka"}},
                        {"starter": False, "athlete": {"displayName": "Martin Odegaard"}},
                    ],
                },
                {
                    "homeAway": "away",
                    "formation": "4-3-3",
                    "team": {"displayName": "Chelsea"},
                    "roster": [{"starter": True, "athlete": {"displayName": "Cole Palmer"}}],
                },
            ],
            "injuries": [
                {
                    "homeAway": "home",
                    "team": {"displayName": "Arsenal"},
                    "injuries": [{"athlete": {"displayName": "Gabriel Jesus"}, "status": "Out", "reason": "Knee"}],
                }
            ],
        },
    )
    session.close()
    assert payload["home_team"]["formation"] == "4-2-3-1"
    assert payload["home_team"]["availability"]["injured"][0]["player_name"] == "Gabriel Jesus"
    assert any(game["below_shot_avg"] for game in payload["home_team"]["recent_games"])
    assert payload["home_team"]["recent_games"][0]["score"] == "2-1"
    assert payload["disclaimer"]
