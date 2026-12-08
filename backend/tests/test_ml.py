"""Leakage checks and baseline comparisons for the NBA and soccer models."""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from etl.nba_features import COMBO_COMPONENTS
from etl.seed_data import build_soccer_history
from ml.predictor import (
    LEAGUE_AVG_CORNERS,
    LEAGUE_AVG_FOULS,
    LEAGUE_AVG_SHOTS,
    SoccerFormIndex,
    project_nba_stat,
    project_soccer_match,
    project_soccer_slate,
)
from ml.train_models import (
    NBA_COMBOS,
    NBA_TARGETS,
    SOCCER_TARGETS,
    MetricReport,
    build_nba_feature_frame,
    print_metrics,
    soccer_upcoming_frames,
    train_nba_models,
    train_soccer_models,
)

TODAY = date(2026, 12, 5)


def test_model_targets_cover_the_combo_props() -> None:
    assert set(NBA_TARGETS) | set(NBA_COMBOS) == set(COMBO_COMPONENTS)
    assert set(SOCCER_TARGETS) == {
        "combined_shots",
        "combined_fouls",
        "team_shots",
        "combined_corners",
        "team_corners",
    }


def test_nba_features_exclude_the_current_game_and_same_day_defense() -> None:
    logs, team_games = _defense_sample()
    featured = build_nba_feature_frame(logs, team_games)
    featured["game_date"] = pd.to_datetime(featured["game_date"])
    shooter = featured.loc[featured["player"] == "Shooter"].sort_values("game_date")
    game_three = shooter.loc[shooter["game_date"] == pd.Timestamp("2026-11-03")].iloc[0]
    game_four = shooter.loc[shooter["game_date"] == pd.Timestamp("2026-11-04")].iloc[0]
    guest = featured.loc[featured["player"] == "Guest"].iloc[0]

    assert game_three["points"] == 99
    assert game_three["PTS_L5"] == pytest.approx(15)
    assert game_three["projected_minutes"] == pytest.approx(33)
    assert game_three["opp_def_rating"] == pytest.approx(105)
    assert game_three["is_b2b"] == 1

    assert game_four["PTS_L5"] == pytest.approx((10 + 20 + 99) / 3)
    assert game_four["projected_minutes"] == pytest.approx((30 + 36 + 10) / 3)
    assert game_four["opp_def_rating"] == pytest.approx((100 + 110 + 130) / 3)
    assert guest["opp_def_rating"] == pytest.approx(115)


def test_soccer_upcoming_form_uses_prior_matches_only() -> None:
    matches = build_soccer_history(np.random.default_rng(42), TODAY)
    referee = matches.groupby("referee").size().idxmax()
    match_row, home_row, _away_row = soccer_upcoming_frames(
        matches,
        "Arsenal",
        "Chelsea",
        str(referee),
        TODAY,
    )

    arsenal = matches.loc[matches["team"] == "Arsenal"].sort_values("date")
    assert home_row.iloc[0]["shots_for_L5"] == pytest.approx(arsenal["shots"].tail(5).mean())
    assert home_row.iloc[0]["fouls_committed_L5"] == pytest.approx(arsenal["fouls"].tail(5).mean())
    assert pd.isna(home_row.iloc[0]["shots"])

    totals = (
        matches.loc[matches["referee"] == referee, ["fixture_id", "date", "fouls", "fouled"]]
        .drop_duplicates("fixture_id")
        .sort_values("date")
    )
    expected = (totals["fouls"] + totals["fouled"]).tail(5).mean()
    assert match_row.iloc[0]["referee_avg_total_fouls_L5"] == pytest.approx(expected)

    index = SoccerFormIndex(matches)
    fast = index._team_form("Arsenal", TODAY)
    assert fast["shots_L5"] == pytest.approx(arsenal["shots"].tail(5).mean())
    assert fast["fouls_L5"] == pytest.approx(arsenal["fouls"].tail(5).mean())
    fast_l5, _fast_l10 = index._referee_form(str(referee), TODAY)
    assert fast_l5 == pytest.approx(expected)
    missing = index._team_form("Newly Promoted", TODAY)
    assert missing["shots_L5"] == LEAGUE_AVG_SHOTS
    assert missing["shots_L10"] == LEAGUE_AVG_SHOTS
    assert missing["fouls_L5"] == LEAGUE_AVG_FOULS
    assert missing["fouls_L10"] == LEAGUE_AVG_FOULS
    empty = project_soccer_slate(pd.DataFrame(), [("Cup Home", "Cup Away", "Unlisted", TODAY)])
    assert len(empty) == 1
    assert empty[0] is not None
    assert empty[0]["predictions"]["combined_shots"].predicted_value == pytest.approx(LEAGUE_AVG_SHOTS * 2)
    assert empty[0]["predictions"]["combined_fouls"].predicted_value == pytest.approx(LEAGUE_AVG_FOULS * 2)
    assert empty[0]["predictions"]["home_team_shots"].predicted_value == pytest.approx(LEAGUE_AVG_SHOTS)
    assert empty[0]["predictions"]["away_team_shots"].predicted_value == pytest.approx(LEAGUE_AVG_SHOTS)
    assert empty[0]["predictions"]["combined_corners"].predicted_value == pytest.approx(LEAGUE_AVG_CORNERS * 2)
    assert empty[0]["predictions"]["home_team_corners"].predicted_value == pytest.approx(LEAGUE_AVG_CORNERS)
    with_history = project_soccer_slate(
        matches,
        [("Newly Promoted", "Also New", "Unlisted", TODAY)],
        artifact_dir=Path("missing-soccer-models"),
    )
    assert with_history[0] is not None
    assert with_history[0]["home_averages"]["shots_L5"] == LEAGUE_AVG_SHOTS
    assert with_history[0]["away_averages"]["fouls_L5"] == LEAGUE_AVG_FOULS
    assert with_history[0]["predictions"]["home_team_shots"].predicted_value == pytest.approx(LEAGUE_AVG_SHOTS)
    assert with_history[0]["predictions"]["combined_fouls"].predicted_value == pytest.approx(LEAGUE_AVG_FOULS * 2)


def test_print_metrics_names_the_baseline(capsys: pytest.CaptureFixture[str]) -> None:
    print_metrics(
        [
            MetricReport(
                sport="nba",
                target="PTS",
                train_rows=20,
                test_rows=8,
                model_mae=4.2,
                baseline_mae=5.1,
                model_rmse=5.4,
                baseline_rmse=6.2,
                baseline_name="season average",
            )
        ]
    )
    output = capsys.readouterr().out
    assert "model_mae" in output
    assert "baseline_mae" in output
    assert "model_rmse" in output
    assert "season average" in output
    assert "PTS" in output


def test_trained_models_predict_ordered_intervals(tmp_path) -> None:
    from etl.seed_data import build_nba_history

    rng = np.random.default_rng(7)
    player_logs, team_games = build_nba_history(rng, TODAY)
    matches = build_soccer_history(np.random.default_rng(7), TODAY)
    nba_reports = train_nba_models(player_logs, team_games, tmp_path, n_estimators=12)
    soccer_reports = train_soccer_models(matches, tmp_path, n_estimators=12)
    assert {report.target for report in nba_reports} == set(NBA_TARGETS)
    assert {report.target for report in soccer_reports} == set(SOCCER_TARGETS)
    for report in [*nba_reports, *soccer_reports]:
        assert report.model_mae >= 0
        assert report.baseline_mae >= 0
        assert report.model_rmse >= 0
        assert report.baseline_rmse >= 0
        assert report.test_rows > 0

    projection, context = project_nba_stat(
        player_logs,
        team_games,
        "Nikola Jokic",
        "PRA",
        game_date=TODAY,
        is_home=True,
        opponent="NYK",
        artifact_dir=tmp_path,
    )
    assert context["is_home"] is True
    assert projection.confidence_low <= projection.predicted_value <= projection.confidence_high
    parts = [
        project_nba_stat(
            player_logs,
            team_games,
            "Nikola Jokic",
            stat,
            game_date=TODAY,
            is_home=True,
            opponent="NYK",
            artifact_dir=tmp_path,
        )[0]
        for stat in ("PTS", "REB", "AST")
    ]
    assert projection.predicted_value == pytest.approx(sum(part.predicted_value for part in parts))

    referee = str(matches["referee"].iloc[0])
    soccer = project_soccer_match(
        matches,
        home_team="Arsenal",
        away_team="Chelsea",
        referee=referee,
        game_date=TODAY,
        artifact_dir=tmp_path,
    )
    for key in ("combined_shots", "combined_fouls", "home_team_shots", "away_team_shots"):
        item = soccer["predictions"][key]
        assert item.confidence_low <= item.predicted_value <= item.confidence_high
    assert soccer["home_averages"]["shots_L5"] is not None
    assert soccer["home_averages"]["fouls_L5"] is not None
    assert soccer["referee_averages"]["fouls_per_game_L5"] is not None
    assert (tmp_path / "nba_models.joblib").exists()
    assert (tmp_path / "soccer_models.joblib").exists()
    import joblib

    point_model = joblib.load(tmp_path / "nba_models.joblib")["models"]["PTS"]["point"]
    assert point_model.n_jobs == 1
    assert point_model.max_depth == 4

    missing = tmp_path / "no-models"
    missing.mkdir()
    fallback, _context = project_nba_stat(
        player_logs,
        team_games,
        "Nikola Jokic",
        "PTS",
        game_date=TODAY,
        is_home=True,
        opponent="NYK",
        artifact_dir=missing,
    )
    from ml.train_models import build_nba_upcoming_row

    upcoming = build_nba_upcoming_row(
        player_logs,
        team_games,
        player="Nikola Jokic",
        game_date=TODAY,
        is_home=True,
        opponent="NYK",
    )
    expected = 0.6 * float(upcoming.iloc[0]["PTS_L5"]) + 0.4 * float(upcoming.iloc[0]["PTS_L10"])
    assert fallback.model_version == "weighted-l5-l10"
    assert fallback.predicted_value == pytest.approx(expected)
    assert fallback.confidence_low <= fallback.predicted_value <= fallback.confidence_high
    soccer_fallback = project_soccer_match(
        matches,
        home_team="Arsenal",
        away_team="Chelsea",
        referee=referee,
        game_date=TODAY,
        artifact_dir=missing,
    )
    assert soccer_fallback["model_version"] == "weighted-l5-l10"
    assert soccer_fallback["predictions"]["home_team_shots"].predicted_value > 0


def _defense_sample() -> tuple[pd.DataFrame, pd.DataFrame]:
    start = date(2026, 11, 1)
    team_rows = [
        ("opp-1", start, "OPP", 100.0),
        ("opp-2", start + timedelta(days=1), "OPP", 110.0),
        ("opp-3", start + timedelta(days=2), "OPP", 130.0),
        ("other-1", start, "OTHER", 140.0),
    ]
    team_games = pd.DataFrame(
        [
            {
                "game_id": game_id,
                "date": game_day,
                "team": team,
                "opponent": "DEN",
                "is_home": True,
                "minutes": 240.0,
                "points": points,
                "rebounds": 40.0,
                "assists": 20.0,
                "pace": 100.0,
            }
            for game_id, game_day, team, points in team_rows
        ]
    )
    player_rows = []
    for game_id, game_day, team, points in team_rows:
        player_rows.append(_player_row("Defender", game_id, game_day, team, "DEN", 20.0, 0.0, 30.0))
    shooter_games = [
        ("shoot-1", start, 10.0, 30.0),
        ("shoot-2", start + timedelta(days=1), 20.0, 36.0),
        ("shoot-3", start + timedelta(days=2), 99.0, 10.0),
        ("shoot-4", start + timedelta(days=3), 7.0, 40.0),
    ]
    for game_id, game_day, points, minutes in shooter_games:
        player_rows.append(_player_row("Shooter", game_id, game_day, "DEN", "OPP", points, 4.0, minutes))
    player_rows.append(
        _player_row("Guest", "guest-1", start + timedelta(days=2), "DEN", "UNKNOWN", 5.0, 1.0, 28.0)
    )
    return pd.DataFrame(player_rows), team_games


def _player_row(
    player: str,
    game_id: str,
    game_day: date,
    team: str,
    opponent: str,
    points: float,
    margin: float,
    minutes: float,
) -> dict[str, object]:
    return {
        "player": player,
        "game_id": game_id,
        "game_date": game_day,
        "team": team,
        "opponent": opponent,
        "is_home": True,
        "minutes": minutes,
        "points": points,
        "rebounds": 0.0,
        "assists": 0.0,
        "threes": 0.0,
        "margin": margin,
    }
