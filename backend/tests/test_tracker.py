"""Unit checks for live prop pace and the soccer shot/foul timeline."""

from unittest.mock import patch

from etl.live_tracker import (
    chart_minute,
    classify_event,
    cumulative_series,
    event_totals,
    extract_timeline_events,
    game_status_label,
    live_pace,
    parse_clock_label,
    parse_iso_minutes,
    pre_match_timeline,
    prop_status,
    with_running_totals,
)
from main import app


def test_tracker_routes_are_registered() -> None:
    paths = {getattr(route, "path", "") for route in app.routes}
    assert "/api/tracker/nba" in paths
    assert "/api/tracker/soccer" in paths
    assert "/api/tracker/soccer/{match_id:path}" in paths


def test_iso_minutes_and_game_label() -> None:
    assert parse_iso_minutes("PT25M01.00S") == 25 + 1 / 60
    assert parse_iso_minutes("PT12M") == 12
    assert parse_iso_minutes("PT48.00S") == 0.8
    assert parse_iso_minutes(None) == 0
    assert game_status_label("Live", 2, "5:32", "") == "Q2 5:32"
    assert game_status_label("Final", 4, "0:00", "Final") == "Final"
    assert game_status_label("Live", 2, "0:00", "Halftime") == "Halftime"


def test_live_pace_and_hit_status() -> None:
    assert live_pace(8, 10, 34, finished=False, fallback=26.4) == 27.2
    assert live_pace(0, 0, 34, finished=False, fallback=26.4) == 26.4
    assert live_pace(22, 36, 32, finished=False, fallback=26.4) == 22.0
    assert live_pace(18, 30, 34, finished=True, fallback=26.4) == 18.0
    assert prop_status(27, 26.5, 30) == "cleared"
    assert prop_status(12, 26.5, 28) == "on_pace"
    assert prop_status(8, 26.5, 18) == "behind"


def test_stoppage_labels_sort_before_the_next_minute() -> None:
    minute, stoppage, label = parse_clock_label("45'+2'")
    assert (minute, stoppage, label) == (45, 2, "45+2'")
    assert chart_minute(45, 2) < 46
    minute, stoppage, label = parse_clock_label({"elapsed": 90, "extra": 4})
    assert (minute, stoppage, label) == (90, 4, "90+4'")
    assert chart_minute(90, 4) > 90


def test_espn_and_api_football_events_become_a_timeline() -> None:
    payload = {
        "keyEvents": [
            {
                "id": "goal-1",
                "type": {"text": "Goal"},
                "clock": {"displayValue": "23'"},
                "team": {"displayName": "Arsenal"},
                "participants": [{"athlete": {"displayName": "Bukayo Saka"}}],
                "text": "Goal! Saka scores.",
            },
            {
                "id": "card-1",
                "type": {"text": "Yellow Card"},
                "clock": {"displayValue": "45'+2'"},
                "team": {"displayName": "Chelsea"},
                "participants": [{"athlete": {"displayName": "Moises Caicedo"}}],
                "shortText": "Caicedo yellow card",
            },
        ],
        "plays": [
            {
                "id": "shot-1",
                "type": {"text": "Shot"},
                "clock": {"displayValue": "12'"},
                "team": {"displayName": "Arsenal"},
                "text": "Shot on target by Martinelli",
                "participants": [{"athlete": {"displayName": "Gabriel Martinelli"}}],
            },
            {
                "id": "foul-1",
                "type": {"text": "Foul"},
                "clock": {"displayValue": "30'"},
                "team": {"displayName": "Arsenal"},
                "text": "Foul by Rice",
                "participants": [{"athlete": {"displayName": "Declan Rice"}}],
            },
            {
                "id": "kick-1",
                "type": {"text": "Goal Kick"},
                "clock": {"displayValue": "15'"},
                "team": {"displayName": "Chelsea"},
                "text": "Goal kick",
            },
        ],
    }
    events = extract_timeline_events(payload, "Arsenal", "Chelsea")
    kinds = [event["event_type"] for event in events]
    assert kinds == ["shot_on_target", "goal", "foul", "card_foul"]
    assert events[1]["player_name"] == "Bukayo Saka"
    assert events[-1]["minute_label"] == "45+2'"
    assert events[-1]["team"] == "away"
    totals = event_totals(events)
    assert totals["home_shots"] == 2
    assert totals["away_shots"] == 0
    assert totals["combined_shots"] == 2
    assert totals["home_fouls"] == 1
    assert totals["away_fouls"] == 1
    assert totals["combined_fouls"] == 2
    assert classify_event("Card", "Yellow Card", "") == "card_foul"
    assert classify_event("Corner", "", "Corner taken by Saka") == "corner"
    api_events = extract_timeline_events(
        {
            "response": [
                {
                    "time": {"elapsed": 45, "extra": 2},
                    "team": {"name": "Chelsea"},
                    "player": {"name": "Cole Palmer"},
                    "type": "Goal",
                    "detail": "Normal Goal",
                    "comments": None,
                }
            ]
        },
        "Arsenal",
        "Chelsea",
    )
    assert api_events[0]["event_type"] == "goal"
    assert api_events[0]["minute_label"] == "45+2'"
    assert api_events[0]["team"] == "away"
    series = cumulative_series(events, 45)
    assert series[0] == {"minute": 0, "shots": 0, "fouls": 0, "corners": 0}
    assert series[12]["shots"] == 1
    assert series[-1]["fouls"] == 2


def test_box_score_timeout_uses_espn_summary() -> None:
    from etl.live_tracker import _load_box_scores
    from etl.nba_live import NBA_API_TIMEOUT

    captured: dict[str, int] = {}

    class FakeBox:
        def __init__(self, game_id: str, timeout: int = 30, **kwargs: object) -> None:
            captured["timeout"] = timeout
            raise TimeoutError("Read timed out")

    espn_box = {
        "gameId": "0022500001",
        "homeTeam": {"teamTricode": "ATL", "score": 80, "players": []},
        "awayTeam": {"teamTricode": "PHI", "score": 77, "players": []},
    }
    game = {
        "gameId": "0022500001",
        "gameStatus": 2,
        "homeTeam": {"teamTricode": "ATL"},
        "awayTeam": {"teamTricode": "PHI"},
    }
    with (
        patch("nba_api.live.nba.endpoints.boxscore.BoxScore", FakeBox),
        patch("etl.live_tracker.fetch_espn_live_box", return_value=espn_box) as espn,
    ):
        loaded = _load_box_scores([game])
    assert captured["timeout"] == NBA_API_TIMEOUT
    assert loaded["0022500001"] == espn_box
    espn.assert_called_once()
    assert espn.call_args.kwargs["home_team"] == "ATL"
    assert espn.call_args.kwargs["away_team"] == "PHI"


def test_pre_match_timeline_is_empty_through_ninety() -> None:
    payload = pre_match_timeline("espn:eng.1:1", "Arsenal", "Chelsea", competition="eng.1")
    assert payload["state"] == "pre_match"
    assert payload["status"] == "Scheduled"
    assert payload["events"] == []
    assert payload["combined_shots"] == 0
    assert payload["combined_fouls"] == 0
    assert payload["combined_corners"] == 0
    assert payload["home_corners"] == 0
    assert payload["away_corners"] == 0
    assert payload["series"][0]["minute"] == 0
    assert payload["series"][-1]["minute"] == 90
    assert payload["message"]
    assert with_running_totals([]) == []
