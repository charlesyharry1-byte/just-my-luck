"""Team-name matching and the three-tier referee lookup."""

from dataclasses import dataclass
from datetime import date, datetime, timezone

import httpx
import pytest

from etl.referee_resolver import normalize_team_name, resolve_missing_referees
from etl.soccer_live import SoccerFixture, _fill_unlisted_referees


@dataclass(frozen=True)
class _Row:
    game_date: date
    home_team: str
    away_team: str
    referee: str
    status: str
    kickoff: datetime | None = None


def test_normalizer_strips_designations_accents_and_aliases() -> None:
    assert normalize_team_name("Manchester United FC") == normalize_team_name("Man Utd")
    assert normalize_team_name("Man United") == "manchester united"
    assert normalize_team_name("Chelsea FC") == normalize_team_name("Chelsea")
    assert normalize_team_name("AFC Bournemouth") == "bournemouth"
    assert normalize_team_name("SC Freiburg") == "freiburg"
    assert normalize_team_name("CF Montréal") == normalize_team_name("Montreal")
    assert normalize_team_name("Atlético Madrid") == normalize_team_name("Atletico de Madrid")
    assert normalize_team_name("Brighton & Hove Albion") == normalize_team_name("Brighton")
    assert normalize_team_name("Wolves") == normalize_team_name("Wolverhampton Wanderers")
    assert normalize_team_name("Nott'm Forest") == "nottingham forest"
    assert normalize_team_name("Le Havre AC") == normalize_team_name("Le Havre")
    assert normalize_team_name("AJ Auxerre") == normalize_team_name("Auxerre")
    assert normalize_team_name("TSG Hoffenheim") == normalize_team_name("Hoffenheim")
    assert normalize_team_name("FC Cologne") == normalize_team_name("1. FC Köln")
    assert normalize_team_name("Hamburg SV") == normalize_team_name("Hamburger SV")
    assert normalize_team_name("Dover Athletic") == normalize_team_name("Dover")
    assert normalize_team_name("Deportivo") == normalize_team_name("Deportivo A Coruña")


def test_api_football_fills_a_date_with_one_call(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        assert request.headers["x-apisports-key"] == "test-key"
        assert request.url.params["date"] == "2026-12-05"
        return httpx.Response(
            200,
            json={
                "paging": {"current": 1, "total": 1},
                "response": [
                    {
                        "fixture": {
                            "id": 1,
                            "date": "2026-12-05T12:30:00+00:00",
                            "referee": "Simon Hooper, England",
                        },
                        "teams": {"home": {"name": "Chelsea FC"}, "away": {"name": "Liverpool"}},
                    },
                    {
                        "fixture": {
                            "id": 2,
                            "date": "2026-12-05T15:00:00+00:00",
                            "referee": "Michael Oliver",
                        },
                        "teams": {"home": {"name": "Man Utd"}, "away": {"name": "Arsenal"}},
                    },
                ],
            },
        )

    monkeypatch.setattr("etl.referee_resolver.api_football_key", lambda: "test-key")
    monkeypatch.setattr("etl.referee_resolver.football_data_key", lambda: "should-not-be-used")
    slate = [
        _row("Chelsea", "Liverpool", "Unlisted"),
        _row("Manchester United", "Arsenal", ""),
        _row("Everton", "Brentford", "Anthony Taylor"),
    ]
    updated = resolve_missing_referees(slate, client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert [row.referee for row in updated] == ["Simon Hooper", "Michael Oliver", "Anthony Taylor"]
    assert len(calls) == 1
    assert "football-data.org" not in calls[0]


def test_football_data_uses_the_referee_role_only(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        assert request.headers["x-auth-token"] == "fd-key"
        return httpx.Response(
            200,
            json={
                "matches": [
                    {
                        "utcDate": "2026-12-05T17:30:00Z",
                        "homeTeam": {"name": "Real Madrid CF"},
                        "awayTeam": {"name": "Sevilla FC"},
                        "referees": [
                            {"name": "Assistant One", "type": "ASSISTANT_REFEREE_N1"},
                            {"name": "Jesus Gil Manzano", "type": "REFEREE"},
                        ],
                    }
                ]
            },
        )

    monkeypatch.setattr("etl.referee_resolver.api_football_key", lambda: "")
    monkeypatch.setattr("etl.referee_resolver.football_data_key", lambda: "fd-key")
    updated = resolve_missing_referees(
        [_row("Real Madrid", "Sevilla", "Unlisted")],
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert updated[0].referee == "Jesus Gil Manzano"
    assert len(calls) == 1
    assert "fotmob" not in calls[0]


def test_fotmob_reads_the_match_page_when_no_keys_are_set(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if request.url.path.endswith("/matches"):
            return httpx.Response(
                200,
                json={
                    "leagues": [
                        {
                            "name": "Premier League",
                            "matches": [
                                {
                                    "id": 5795548,
                                    "home": {"name": "Chelsea"},
                                    "away": {"name": "Liverpool"},
                                }
                            ],
                        }
                    ]
                },
            )
        assert request.url.params["matchId"] == "5795548"
        return httpx.Response(
            200,
            json={"content": {"matchFacts": {"infoBox": {"Referee": {"text": "Simon Hooper"}}}}},
        )

    monkeypatch.setattr("etl.referee_resolver.api_football_key", lambda: "")
    monkeypatch.setattr("etl.referee_resolver.football_data_key", lambda: "")
    updated = resolve_missing_referees(
        [_row("Chelsea FC", "Liverpool", "Unlisted"), _row("Arsenal", "Everton", "Unlisted")],
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert updated[0].referee == "Simon Hooper"
    assert updated[1].referee == "Unlisted"
    assert len(calls) == 2
    assert calls[1].endswith("/api/data/matchDetails?matchId=5795548")


def test_completed_matches_are_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        raise AssertionError("completed matches should not be looked up")

    monkeypatch.setattr("etl.referee_resolver.api_football_key", lambda: "test-key")
    fixture = _row("Chelsea", "Liverpool", "Unlisted", status="Final")
    updated = resolve_missing_referees([fixture], client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert updated[0].referee == "Unlisted"


def test_sync_sends_unlisted_scheduled_matches_to_the_resolver(monkeypatch: pytest.MonkeyPatch) -> None:
    fixture = SoccerFixture(
        cache_key="espn:eng.1:1",
        competition="eng.1",
        game_date=date(2026, 12, 5),
        home_team="Chelsea",
        away_team="Liverpool",
        referee="Unlisted",
        status="Scheduled",
    )
    named = SoccerFixture(
        cache_key="espn:eng.1:2",
        competition="eng.1",
        game_date=date(2026, 12, 5),
        home_team="Arsenal",
        away_team="Everton",
        referee="Michael Oliver",
        status="Scheduled",
    )

    def fake(matches: list[SoccerFixture]) -> list[SoccerFixture]:
        assert [item.home_team for item in matches] == ["Chelsea", "Arsenal"]
        return [item if item.referee != "Unlisted" else item.__class__(**{**item.__dict__, "referee": "Simon Hooper"}) for item in matches]

    monkeypatch.setattr("etl.soccer_live.resolve_missing_referees", fake)
    updated = _fill_unlisted_referees([fixture, named])
    assert updated[0].referee == "Simon Hooper"
    assert updated[1].referee == "Michael Oliver"
    assert _fill_unlisted_referees([named])[0].referee == "Michael Oliver"


def _row(home: str, away: str, referee: str, status: str = "Scheduled") -> _Row:
    return _Row(
        game_date=date(2026, 12, 5),
        home_team=home,
        away_team=away,
        referee=referee,
        status=status,
        kickoff=datetime(2026, 12, 5, 15, 0, tzinfo=timezone.utc),
    )
