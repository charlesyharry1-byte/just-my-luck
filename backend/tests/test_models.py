"""Schema checks for the SQLAlchemy tables."""

from sqlalchemy import Integer, String

from models import NbaGame, Prediction, ScheduledMatchup, SoccerMatch


def test_nba_games_columns() -> None:
    assert NbaGame.__tablename__ == "nba_games"
    assert set(NbaGame.__table__.columns.keys()) == {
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
    }


def test_soccer_matches_columns() -> None:
    assert SoccerMatch.__tablename__ == "soccer_matches"
    assert set(SoccerMatch.__table__.columns.keys()) == {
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
        "competition",
        "red_cards",
        "possession",
        "formation",
        "missing_regulars",
        "starters",
        "player_stats",
        "kickoff_time",
    }
    assert isinstance(SoccerMatch.__table__.c.fouls.type, Integer)
    assert isinstance(SoccerMatch.__table__.c.corners.type, Integer)
    assert isinstance(SoccerMatch.__table__.c.referee.type, String)


def test_predictions_columns() -> None:
    assert Prediction.__tablename__ == "predictions"
    assert set(Prediction.__table__.columns.keys()) == {
        "id",
        "sport",
        "entity_name",
        "stat_type",
        "game_date",
        "predicted_value",
        "confidence_low",
        "confidence_high",
        "model_version",
        "competition",
    }


def test_scheduled_matchups_include_referee() -> None:
    assert "referee" in ScheduledMatchup.__table__.columns
    assert "competition" in ScheduledMatchup.__table__.columns
    assert "match_status" in ScheduledMatchup.__table__.columns
    assert "kickoff_time" in ScheduledMatchup.__table__.columns
