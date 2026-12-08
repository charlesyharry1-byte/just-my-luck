"""API checks for NBA player props and soccer match projections."""

import threading
import time
from datetime import date

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError

from data_access import read_frame
from database import SessionLocal, init_db, recreate_db
from etl.nba_features import compute_hit_rate
from etl.seed_data import seed_database
from main import DISCLAIMER, app
from ml.predictor import _load_default_bundle
from ml.train_models import ARTIFACT_DIR, train_all
from models import NbaPlayerGame, ScheduledMatchup, SoccerMatch


@pytest.fixture(scope="module")
def client() -> TestClient:
    _ensure_database()
    _ensure_models()
    _load_default_bundle.cache_clear()
    with TestClient(app) as test_client:
        yield test_client


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_nba_players_lists_today_slate(client: TestClient) -> None:
    response = client.get("/api/nba/players")
    assert response.status_code == 200
    body = response.json()
    assert DISCLAIMER in body["disclaimer"]
    assert body["players"]
    assert isinstance(body["injuries"], list)
    assert isinstance(body["matchups"], list)
    player = body["players"][0]
    assert player["player_id"]
    assert player["team"]


def test_nba_player_endpoint_returns_logs_hit_rate_and_projection(client: TestClient) -> None:
    roster = client.get("/api/nba/players").json()["players"]
    player = next((item for item in roster if item["player_id"] == "nikola-jokic"), roster[0])
    response = client.get(
        f"/api/nba/player/{player['player_id']}",
        params={"stat": "PTS", "line": 20, "last_n": 10},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["stat"] == "PTS"
    assert body["player_id"] == player["player_id"]
    assert body["games"] == len(body["game_logs"])
    assert body["games"] <= 10
    assert body["hits"] <= body["games"]
    assert body["hit_rate_percent"] == pytest.approx(100 * body["hits"] / body["games"])
    assert set(body["rolling_averages"]) == {"L5", "L10", "L20", "season"}
    projection = body["projection"]
    assert projection["confidence_low"] <= projection["predicted_value"] <= projection["confidence_high"]
    assert isinstance(body["context"]["is_home"], bool)
    assert body["context"]["opponent"]
    assert DISCLAIMER in body["disclaimer"]
    dates = [row["game_date"] for row in body["game_logs"]]
    assert dates == sorted(dates)

    logs = _player_logs()
    expected = compute_hit_rate(logs, body["player"], "PTS", 20, last_n=10)
    assert body["hits"] == expected.hits
    assert body["games"] == expected.games


def test_nba_filters_and_combo_projection(client: TestClient) -> None:
    roster = client.get("/api/nba/players").json()["players"]
    filtered_player = next((item for item in roster if item["player_id"] == "luka-doncic"), roster[0])
    combo_player = next((item for item in roster if item["player_id"] == "nikola-jokic"), roster[0])
    filtered = client.get(
        f"/api/nba/player/{filtered_player['player_id']}",
        params={"stat": "PTS", "line": 25, "exclude_blowouts": True, "is_home": True},
    )
    assert filtered.status_code == 200
    body = filtered.json()
    assert all(abs(row["margin"]) <= 15 for row in body["game_logs"])
    assert all(row["is_home"] is True for row in body["game_logs"])

    pra = client.get(f"/api/nba/player/{combo_player['player_id']}", params={"stat": "PRA", "line": 40})
    pts = client.get(f"/api/nba/player/{combo_player['player_id']}", params={"stat": "PTS", "line": 20})
    reb = client.get(f"/api/nba/player/{combo_player['player_id']}", params={"stat": "REB", "line": 10})
    ast = client.get(f"/api/nba/player/{combo_player['player_id']}", params={"stat": "AST", "line": 8})
    assert pra.status_code == 200
    total = (
        pts.json()["projection"]["predicted_value"]
        + reb.json()["projection"]["predicted_value"]
        + ast.json()["projection"]["predicted_value"]
    )
    assert pra.json()["projection"]["predicted_value"] == pytest.approx(total)

    missing = client.get("/api/nba/player/not-a-player", params={"stat": "PTS", "line": 10})
    assert missing.status_code == 404
    unknown_stat = client.get(
        f"/api/nba/player/{combo_player['player_id']}",
        params={"stat": "STL", "line": 1},
    )
    assert unknown_stat.status_code == 422
    rejected = client.post("/api/sync/refresh", params={"sport": "hockey"})
    assert rejected.status_code == 422


def test_sync_refresh_returns_before_the_job_finishes(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    started = threading.Event()
    release = threading.Event()

    def fake_job(sport: str) -> None:
        started.set()
        assert sport == "nba"
        release.wait(5)
        from main import _finish_sync

        _finish_sync()

    monkeypatch.setattr("main.run_sync_job", fake_job)
    try:
        response = client.post("/api/sync/refresh", params={"sport": "nba"})
        assert response.status_code == 200
        assert response.json() == {"status": "syncing"}
        assert started.wait(2)
        status = client.get("/api/sync/status")
        assert status.status_code == 200
        body = status.json()
        assert body["is_syncing"] is True
        assert "last_sync" in body
        assert isinstance(body["nba_rows"], int)
        assert isinstance(body["soccer_rows"], int)
    finally:
        release.set()
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if client.get("/api/sync/status").json()["is_syncing"] is False:
                break
            time.sleep(0.05)
        assert client.get("/api/sync/status").json()["is_syncing"] is False


def test_soccer_predictions_cover_shots_and_fouls(client: TestClient) -> None:
    response = client.get("/api/soccer/predictions")
    assert response.status_code == 200
    body = response.json()
    assert DISCLAIMER in body["disclaimer"]
    assert body["game_date"] == date.today().isoformat()
    assert body["matches"]
    labels = {
        "combined_shots": "Combined Total Shots",
        "combined_fouls": "Combined Total Fouls",
        "home_team_shots": "Home Team Shots",
        "away_team_shots": "Away Team Shots",
        "combined_corners": "Combined Total Corners",
        "home_team_corners": "Home Team Corners",
        "away_team_corners": "Away Team Corners",
    }
    for match in body["matches"]:
        assert match["match_id"]
        assert match["home_team"]
        assert match["away_team"]
        assert match["match_status"] in {"Scheduled", "Live", "Final"}
        assert "competition" in match
        assert "live_score" in match
        assert "live_home_shots" in match
        assert "live_away_shots" in match
        assert "live_home_fouls" in match
        assert "live_away_fouls" in match
        assert "live_home_corners" in match
        assert "live_away_corners" in match
        assert match["predictions"] is not None
        for side in ("home_averages", "away_averages"):
            assert match[side]["shots_L5"] is not None
            assert match[side]["shots_L10"] is not None
            assert match[side]["fouls_L5"] is not None
            assert match[side]["fouls_L10"] is not None
            assert match[side]["corners_L5"] is not None
            assert match[side]["corners_L10"] is not None
        assert match["referee_averages"]["fouls_per_game_L5"] is not None
        assert match["referee_averages"]["fouls_per_game_L10"] is not None
        for key, label in labels.items():
            projection = match["predictions"][key]
            assert projection["label"] == label
            assert projection["confidence_low"] <= projection["predicted_value"] <= projection["confidence_high"]
    assert any(match["predictions"] for match in body["matches"])


def test_soccer_counts_group_fixtures_and_date_query_is_a_prefix(client: TestClient) -> None:
    counts = client.get("/api/soccer/counts")
    assert counts.status_code == 200
    body = counts.json()["counts"]
    assert isinstance(body, list)
    assert body
    for row in body:
        assert "competition" in row
        assert row["date"]
        assert row["fixtures"] >= 1
    today = date.today().isoformat()
    dated = client.get("/api/soccer/predictions", params={"date": today})
    assert dated.status_code == 200
    assert dated.json()["game_date"] == today
    assert dated.json()["matches"]
    for match in dated.json()["matches"]:
        assert str(match["game_date"]).startswith(today) or str(match.get("kickoff_time") or "").startswith(today)
        assert match["predictions"]["combined_shots"]["predicted_value"] >= 0
    missing = client.get("/api/soccer/predictions", params={"date": "not-a-date"})
    assert missing.status_code == 422


def test_soccer_match_analysis_covers_both_teams(client: TestClient) -> None:
    slate = client.get("/api/soccer/predictions").json()["matches"]
    assert slate
    match_id = slate[0]["match_id"]
    response = client.get(f"/api/soccer/match/{match_id}/analysis")
    assert response.status_code == 200
    body = response.json()
    assert DISCLAIMER in body["disclaimer"]
    assert body["match_id"]
    for side in ("home_team", "away_team"):
        team = body[side]
        assert team["team"]
        assert isinstance(team["play_style_tags"], list)
        assert set(team["availability"]) == {"injured", "suspended", "dropped_to_bench"}
        assert isinstance(team["recent_games"], list)
        assert len(team["recent_games"]) <= 10
        for game in team["recent_games"]:
            assert "shots" in game
            assert "fouls" in game
            assert "red_cards" in game
            assert "missing_regulars" in game
            assert "below_shot_avg" in game
    missing = client.get("/api/soccer/match/not-a-match/analysis")
    assert missing.status_code == 404


def _ensure_database() -> None:
    init_db()
    if _database_ready():
        return
    recreate_db()
    session = SessionLocal()
    try:
        seed_database(session, today=date.today(), seed=42)
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def _database_ready() -> bool:
    session = SessionLocal()
    try:
        count = session.query(SoccerMatch).count()
        sample = session.query(SoccerMatch).first() if count else None
        upcoming = session.query(ScheduledMatchup).filter_by(sport="soccer").count()
        return bool(sample and sample.referee and sample.fouls is not None and upcoming)
    except SQLAlchemyError:
        return False
    finally:
        session.close()


def _ensure_models() -> None:
    nba = ARTIFACT_DIR / "nba_models.joblib"
    soccer = ARTIFACT_DIR / "soccer_models.joblib"
    if nba.exists() and soccer.exists():
        return
    train_all(n_estimators=30)


def _player_logs() -> pd.DataFrame:
    session = SessionLocal()
    try:
        return read_frame(session, NbaPlayerGame)
    finally:
        session.close()
