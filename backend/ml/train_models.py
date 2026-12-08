"""Train separate NBA and soccer LightGBM models and compare them with baselines.

NBA targets are PTS, REB, AST, and 3PM. Combo props are sums of those models.
Soccer targets are combined shots, combined fouls, combined corners, one team's shots, and one team's corners.
Soccer point models use a Poisson objective because the targets are counts.

Every comparison is a chronological holdout. The saved artifacts are then
refit on every usable row. Rolling features used here already exclude the
current game via `.shift(1)`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from data_access import read_frame
from etl.nba_features import add_rolling_averages as add_nba_rolling_averages
from etl.soccer_features import REFEREE_FOUL_COLUMNS, add_rolling_averages as add_soccer_rolling_averages

MODEL_VERSION = "lgbm-v1"
ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
HOLDOUT_FRACTION = 0.25
LOW_QUANTILE = 0.15
HIGH_QUANTILE = 0.85

NBA_TARGETS: tuple[str, ...] = ("PTS", "REB", "AST", "3PM")
NBA_COMBOS: dict[str, tuple[str, ...]] = {
    "PRA": ("PTS", "REB", "AST"),
    "PR": ("PTS", "REB"),
    "PA": ("PTS", "AST"),
    "RA": ("REB", "AST"),
}

SOCCER_TARGETS: tuple[str, ...] = (
    "combined_shots",
    "combined_fouls",
    "team_shots",
    "combined_corners",
    "team_corners",
)

COMBINED_SHOT_FEATURES: tuple[str, ...] = (
    "home_shots_L5",
    "home_shots_L10",
    "away_shots_L5",
    "away_shots_L10",
    "home_shots_allowed_L5",
    "home_shots_allowed_L10",
    "away_shots_allowed_L5",
    "away_shots_allowed_L10",
    "referee_avg_total_fouls_L5",
    "referee_avg_total_fouls_L10",
)
COMBINED_FOUL_FEATURES: tuple[str, ...] = (
    "home_fouls_L5",
    "home_fouls_L10",
    "away_fouls_L5",
    "away_fouls_L10",
    "home_fouls_drawn_L5",
    "home_fouls_drawn_L10",
    "away_fouls_drawn_L5",
    "away_fouls_drawn_L10",
    "referee_avg_total_fouls_L5",
    "referee_avg_total_fouls_L10",
)
TEAM_SHOT_FEATURES: tuple[str, ...] = (
    "shots_for_L5",
    "shots_for_L10",
    "shots_allowed_L5",
    "shots_allowed_L10",
    "opp_shots_for_L5",
    "opp_shots_for_L10",
    "opp_shots_allowed_L5",
    "opp_shots_allowed_L10",
    "is_home",
)
COMBINED_CORNER_FEATURES: tuple[str, ...] = (
    "home_corners_L5",
    "home_corners_L10",
    "away_corners_L5",
    "away_corners_L10",
    "home_corners_allowed_L5",
    "home_corners_allowed_L10",
    "away_corners_allowed_L5",
    "away_corners_allowed_L10",
    "referee_avg_total_fouls_L5",
    "referee_avg_total_fouls_L10",
)
TEAM_CORNER_FEATURES: tuple[str, ...] = (
    "corners_for_L5",
    "corners_for_L10",
    "corners_allowed_L5",
    "corners_allowed_L10",
    "opp_corners_for_L5",
    "opp_corners_for_L10",
    "opp_corners_allowed_L5",
    "opp_corners_allowed_L10",
    "is_home",
)

SOCCER_FEATURE_COLUMNS: dict[str, tuple[str, ...]] = {
    "combined_shots": COMBINED_SHOT_FEATURES,
    "combined_fouls": COMBINED_FOUL_FEATURES,
    "team_shots": TEAM_SHOT_FEATURES,
    "combined_corners": COMBINED_CORNER_FEATURES,
    "team_corners": TEAM_CORNER_FEATURES,
}
SOCCER_BASELINES: dict[str, str] = {
    "combined_shots": "L5 shots for, both teams",
    "combined_fouls": "L5 fouls committed, both teams",
    "team_shots": "L5 shots for",
    "combined_corners": "L5 corners for, both teams",
    "team_corners": "L5 corners for",
}


@dataclass(frozen=True)
class MetricReport:
    """Holdout error for one target against its rolling or season baseline."""

    sport: str
    target: str
    train_rows: int
    test_rows: int
    model_mae: float
    baseline_mae: float
    model_rmse: float
    baseline_rmse: float
    baseline_name: str


def nba_feature_columns(stat: str) -> list[str]:
    """Columns used to predict one NBA counting stat."""
    return [
        f"{stat}_L5",
        f"{stat}_L10",
        f"{stat}_L20",
        f"{stat}_season",
        "projected_minutes",
        "is_home",
        "is_b2b",
        "opp_def_rating",
    ]


def load_history() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load NBA player logs, NBA team games, and soccer matches from SQLite."""
    from database import SessionLocal
    from models import NbaGame, NbaPlayerGame, SoccerMatch

    session = SessionLocal()
    try:
        player_logs = read_frame(session, NbaPlayerGame)
        team_games = read_frame(session, NbaGame)
        matches = read_frame(session, SoccerMatch)
    finally:
        session.close()
    return player_logs, team_games, matches


def build_defense_lookup(
    team_games: pd.DataFrame,
    player_logs: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return each team's defense to date, and the league's defense to date.

    Defensive rating is points allowed per 100 possessions. The stored value
    includes that game. Callers must look up the latest row strictly before
    the game being predicted, so the current game stays out of the rating.
    """
    required_team = ["game_id", "date", "team", "points", "pace"]
    required_player = ["game_id", "margin"]
    _require_columns(team_games, required_team)
    _require_columns(player_logs, required_player)

    margins = (
        player_logs.dropna(subset=["game_id"])
        .groupby("game_id", as_index=False)["margin"]
        .first()
    )
    teams = team_games.merge(margins, on="game_id", how="inner")
    if teams.empty:
        empty_team = pd.DataFrame(columns=["team", "date", "def_rating_to_date"])
        empty_league = pd.DataFrame(columns=["date", "league_def_rating"])
        return empty_team, empty_league

    teams = teams.copy()
    teams["date"] = pd.to_datetime(teams["date"])
    pace = teams["pace"].astype(float).clip(lower=1.0)
    points_allowed = teams["points"].astype(float) - teams["margin"].astype(float)
    teams["def_rating"] = 100.0 * points_allowed / pace
    teams = teams.sort_values(["team", "date", "game_id"], kind="mergesort")

    pieces: list[pd.DataFrame] = []
    for _, group in teams.groupby("team", sort=False):
        group = group.copy()
        group["def_rating_to_date"] = group["def_rating"].expanding(min_periods=1).mean()
        pieces.append(group)
    team_prior = pd.concat(pieces, ignore_index=True)
    team_prior = team_prior.loc[:, ["team", "date", "def_rating_to_date"]]
    team_prior = team_prior.drop_duplicates(["team", "date"], keep="last")

    daily = (
        teams.groupby("date", as_index=False)["def_rating"]
        .mean()
        .sort_values("date", kind="mergesort")
    )
    daily["league_def_rating"] = daily["def_rating"].expanding(min_periods=1).mean()
    league = daily.loc[:, ["date", "league_def_rating"]]
    return team_prior, league


def build_nba_feature_frame(
    player_logs: pd.DataFrame,
    team_games: pd.DataFrame,
) -> pd.DataFrame:
    """Return leak-free NBA model rows, including opponent defense and minutes."""
    if player_logs.empty:
        raise ValueError("NBA feature frame needs player logs")
    featured = add_nba_rolling_averages(player_logs)
    featured = _add_nba_schedule_features(featured)
    team_prior, league = build_defense_lookup(team_games, player_logs)
    featured = _attach_opp_def_rating(featured, team_prior, league)
    featured["is_home"] = featured["is_home"].astype(int)
    return featured


def build_nba_upcoming_row(
    player_logs: pd.DataFrame,
    team_games: pd.DataFrame,
    *,
    player: str,
    game_date: date,
    is_home: bool,
    opponent: str,
) -> pd.DataFrame:
    """Build the pre-game feature row for a player who has not played `game_date`."""
    history = player_logs.loc[player_logs["player"] == player].copy()
    if history.empty:
        raise ValueError(f"no NBA games stored for {player}")

    placeholder = {column: np.nan for column in player_logs.columns}
    placeholder["player"] = player
    placeholder["game_date"] = game_date
    placeholder["opponent"] = opponent
    placeholder["is_home"] = bool(is_home)
    latest = history.copy()
    latest["game_date"] = pd.to_datetime(latest["game_date"])
    placeholder["team"] = latest.sort_values("game_date", kind="mergesort").iloc[-1]["team"]
    if "teammates_out" in placeholder:
        placeholder["teammates_out"] = ""

    combined = pd.concat([player_logs, pd.DataFrame([placeholder])], ignore_index=True)
    featured = build_nba_feature_frame(combined, team_games)
    featured["game_date"] = pd.to_datetime(featured["game_date"])
    day = pd.Timestamp(game_date)
    row = featured.loc[(featured["player"] == player) & (featured["game_date"] == day)].tail(1).copy()
    if row.empty:
        raise ValueError(f"could not build a feature row for {player} on {game_date.isoformat()}")

    prior = featured.loc[~((featured["player"] == player) & (featured["game_date"] == day))]
    for column in ("projected_minutes", "opp_def_rating"):
        if row[column].isna().any():
            fallback = prior[column].mean(skipna=True) if column in prior.columns else np.nan
            if pd.isna(fallback):
                fallback = 0.0
            row[column] = row[column].fillna(float(fallback))
    return row


def build_team_shot_frame(featured: pd.DataFrame) -> pd.DataFrame:
    """One row per team-match with opponent shot form attached."""
    required = [
        "date",
        "team",
        "opponent",
        "is_home",
        "shots",
        "shots_for_L5",
        "shots_for_L10",
        "shots_allowed_L5",
        "shots_allowed_L10",
    ]
    _require_columns(featured, required)
    opponent_form = featured.loc[
        :,
        ["date", "team", "shots_for_L5", "shots_for_L10", "shots_allowed_L5", "shots_allowed_L10"],
    ].rename(
        columns={
            "team": "opponent",
            "shots_for_L5": "opp_shots_for_L5",
            "shots_for_L10": "opp_shots_for_L10",
            "shots_allowed_L5": "opp_shots_allowed_L5",
            "shots_allowed_L10": "opp_shots_allowed_L10",
        }
    )
    opponent_form = opponent_form.drop_duplicates(["date", "opponent"], keep="last")
    merged = featured.merge(opponent_form, on=["date", "opponent"], how="left", validate="m:1")
    corner_columns = ["corners_for_L5", "corners_for_L10", "corners_allowed_L5", "corners_allowed_L10"]
    if all(column in featured.columns for column in corner_columns):
        opponent_corners = featured.loc[:, ["date", "team", *corner_columns]].rename(
            columns={
                "team": "opponent",
                "corners_for_L5": "opp_corners_for_L5",
                "corners_for_L10": "opp_corners_for_L10",
                "corners_allowed_L5": "opp_corners_allowed_L5",
                "corners_allowed_L10": "opp_corners_allowed_L10",
            }
        )
        opponent_corners = opponent_corners.drop_duplicates(["date", "opponent"], keep="last")
        merged = merged.merge(opponent_corners, on=["date", "opponent"], how="left", validate="m:1")
    merged["is_home"] = merged["is_home"].astype(int)
    return merged


def build_match_frame(featured: pd.DataFrame) -> pd.DataFrame:
    """One row per match with home and away prior form side by side."""
    _require_columns(featured, ["date", "team", "opponent", "is_home", "shots", "fouls", "referee"])
    home_rows = featured.loc[featured["is_home"].astype(bool)].copy()
    away_rows = featured.loc[~featured["is_home"].astype(bool)].copy()
    home = _side_table(home_rows, "home")
    away = _side_table(away_rows, "away")
    merged = home.merge(
        away,
        left_on=["date", "home_team", "home_opponent"],
        right_on=["date", "away_opponent", "away_team"],
        how="inner",
        validate="1:1",
    )
    merged["away_team"] = merged["home_opponent"]
    merged["combined_shots"] = merged["home_shots"].astype(float) + merged["away_shots"].astype(float)
    merged["combined_fouls"] = merged["home_fouls"].astype(float) + merged["away_fouls"].astype(float)
    merged["combined_corners"] = merged["home_corners"].astype(float) + merged["away_corners"].astype(float)
    return merged


def soccer_upcoming_frames(
    history: pd.DataFrame,
    home_team: str,
    away_team: str,
    referee: str,
    game_date: date,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return match, home, and away feature rows for a match that has not been played.

    The unplayed match is appended with empty counting stats. Rolling averages
    then `.shift(1)`, so those empty stats cannot enter the features.
    """
    if history.empty:
        raise ValueError("soccer history is empty")
    history = _without_current_match(history, home_team, away_team, game_date)
    blanks = pd.DataFrame(
        [
            _blank_soccer_row(history, game_date, home_team, away_team, True, referee),
            _blank_soccer_row(history, game_date, away_team, home_team, False, referee),
        ]
    )
    combined = pd.concat([history, blanks], ignore_index=True)
    featured = add_soccer_rolling_averages(combined)
    featured["date"] = pd.to_datetime(featured["date"])
    matches = build_match_frame(featured)
    teams = build_team_shot_frame(featured)
    day = pd.Timestamp(game_date)
    match_row = matches.loc[
        matches["date"].eq(day) & matches["home_team"].eq(home_team) & matches["away_team"].eq(away_team)
    ].copy()
    home_row = teams.loc[
        teams["date"].eq(day) & teams["team"].eq(home_team) & teams["opponent"].eq(away_team)
    ].copy()
    away_row = teams.loc[
        teams["date"].eq(day) & teams["team"].eq(away_team) & teams["opponent"].eq(home_team)
    ].copy()
    if match_row.empty or home_row.empty or away_row.empty:
        raise ValueError(f"could not featurize {home_team} vs {away_team} on {game_date.isoformat()}")

    history_matches = matches.loc[matches["date"] < day]
    for column in REFEREE_FOUL_COLUMNS:
        if match_row[column].isna().any():
            fallback = history_matches[column].mean(skipna=True)
            if pd.isna(fallback):
                fallback = history_matches["combined_fouls"].mean(skipna=True)
            if pd.isna(fallback):
                fallback = 0.0
            match_row[column] = match_row[column].fillna(float(fallback))
    return match_row, home_row, away_row


def train_all(
    artifact_dir: Path | None = None,
    n_estimators: int = 40,
    player_logs: pd.DataFrame | None = None,
    team_games: pd.DataFrame | None = None,
    matches: pd.DataFrame | None = None,
) -> list[MetricReport]:
    """Train both sports, print the holdout comparison, and save artifacts."""
    if player_logs is None or team_games is None or matches is None:
        loaded_players, loaded_teams, loaded_matches = load_history()
        player_logs = loaded_players if player_logs is None else player_logs
        team_games = loaded_teams if team_games is None else team_games
        matches = loaded_matches if matches is None else matches

    directory = _directory(artifact_dir)
    reports = [
        *train_nba_models(player_logs, team_games, directory, n_estimators=n_estimators),
        *train_soccer_models(matches, directory, n_estimators=n_estimators),
    ]
    _write_metrics(reports, directory)
    print_metrics(reports)
    print(f"Saved refit artifacts to {directory}")
    return reports


def train_nba_models(
    player_logs: pd.DataFrame,
    team_games: pd.DataFrame,
    artifact_dir: Path | None = None,
    n_estimators: int = 40,
) -> list[MetricReport]:
    """Fit PTS, REB, AST, and 3PM regressors plus 15th and 85th percentile models."""
    featured = build_nba_feature_frame(player_logs, team_games)
    directory = _directory(artifact_dir)
    models: dict[str, dict[str, object]] = {}
    reports: list[MetricReport] = []
    for stat in NBA_TARGETS:
        columns = nba_feature_columns(stat)
        usable = _usable(featured, columns, stat)
        train, test = _holdout(usable, "game_date")
        point = _fit_regressor(train.loc[:, columns], train[stat], objective=None, alpha=None, n_estimators=n_estimators)
        report = _report(
            sport="nba",
            target=stat,
            train=train,
            test=test,
            features=columns,
            model=point,
            baseline_name="season average",
            baseline_column=f"{stat}_season",
        )
        full_point = _fit_regressor(usable.loc[:, columns], usable[stat], objective=None, alpha=None, n_estimators=n_estimators)
        low = _fit_regressor(
            usable.loc[:, columns],
            usable[stat],
            objective="quantile",
            alpha=LOW_QUANTILE,
            n_estimators=n_estimators,
        )
        high = _fit_regressor(
            usable.loc[:, columns],
            usable[stat],
            objective="quantile",
            alpha=HIGH_QUANTILE,
            n_estimators=n_estimators,
        )
        models[stat] = {
            "point": full_point,
            "low": low,
            "high": high,
            "features": columns,
            "objective": "regression",
        }
        reports.append(report)

    _dump_bundle(directory / "nba_models.joblib", "nba", models, reports)
    return reports


def train_soccer_models(
    matches: pd.DataFrame,
    artifact_dir: Path | None = None,
    n_estimators: int = 40,
) -> list[MetricReport]:
    """Fit combined shots, fouls, corners, and team shot and corner models."""
    featured = add_soccer_rolling_averages(matches)
    match_frame = build_match_frame(featured)
    team_frame = build_team_shot_frame(featured)
    frames = {
        "combined_shots": (match_frame, "combined_shots", "date"),
        "combined_fouls": (match_frame, "combined_fouls", "date"),
        "team_shots": (team_frame, "shots", "date"),
        "combined_corners": (match_frame, "combined_corners", "date"),
        "team_corners": (team_frame, "corners", "date"),
    }
    directory = _directory(artifact_dir)
    models: dict[str, dict[str, object]] = {}
    reports: list[MetricReport] = []
    for target, (frame, label, date_column) in frames.items():
        columns = list(SOCCER_FEATURE_COLUMNS[target])
        usable = _usable(frame, columns, label)
        train, test = _holdout(usable, date_column)
        point = _fit_regressor(
            train.loc[:, columns],
            train[label],
            objective="poisson",
            alpha=None,
            n_estimators=n_estimators,
        )
        baseline = _soccer_baseline(test, target)
        predicted = point.predict(test.loc[:, columns])
        model_mae, model_rmse = _scores(test[label], predicted)
        baseline_mae, baseline_rmse = _scores(test[label], baseline)
        report = MetricReport(
            sport="soccer",
            target=target,
            train_rows=int(len(train)),
            test_rows=int(len(test)),
            model_mae=model_mae,
            baseline_mae=baseline_mae,
            model_rmse=model_rmse,
            baseline_rmse=baseline_rmse,
            baseline_name=SOCCER_BASELINES[target],
        )
        full_point = _fit_regressor(
            usable.loc[:, columns],
            usable[label],
            objective="poisson",
            alpha=None,
            n_estimators=n_estimators,
        )
        low = _fit_regressor(
            usable.loc[:, columns],
            usable[label],
            objective="quantile",
            alpha=LOW_QUANTILE,
            n_estimators=n_estimators,
        )
        high = _fit_regressor(
            usable.loc[:, columns],
            usable[label],
            objective="quantile",
            alpha=HIGH_QUANTILE,
            n_estimators=n_estimators,
        )
        models[target] = {
            "point": full_point,
            "low": low,
            "high": high,
            "features": columns,
            "objective": "poisson",
        }
        reports.append(report)

    _dump_bundle(directory / "soccer_models.joblib", "soccer", models, reports)
    return reports


def print_metrics(reports: list[MetricReport]) -> None:
    """Print holdout MAE and RMSE against the baseline."""
    print("Holdout comparison against a leak-free rolling or season-average baseline")
    header = (
        f"{'sport':<8} {'target':<16} {'model_mae':>10} {'baseline_mae':>13} "
        f"{'model_rmse':>11} {'baseline_rmse':>14}  baseline"
    )
    print(header)
    for report in reports:
        print(
            f"{report.sport:<8} {report.target:<16} "
            f"{report.model_mae:10.3f} {report.baseline_mae:13.3f} "
            f"{report.model_rmse:11.3f} {report.baseline_rmse:14.3f}  "
            f"{report.baseline_name} "
            f"(train {report.train_rows}, test {report.test_rows})"
        )


def _add_nba_schedule_features(frame: pd.DataFrame) -> pd.DataFrame:
    featured = frame.copy()
    featured["game_date"] = pd.to_datetime(featured["game_date"])
    sort_columns = ["player", "game_date"]
    if "game_id" in featured.columns:
        sort_columns.append("game_id")
    featured = featured.sort_values(sort_columns, kind="mergesort")
    pieces: list[pd.DataFrame] = []
    for _, group in featured.groupby("player", sort=False):
        group = group.copy()
        previous = group["game_date"].shift(1)
        group["is_b2b"] = (group["game_date"] - previous).dt.days.eq(1).astype(int)
        prior_minutes = group["minutes"].shift(1)
        group["projected_minutes"] = prior_minutes.rolling(5, min_periods=1).mean()
        pieces.append(group)
    if not pieces:
        raise ValueError("no NBA rows to featurize")
    return pd.concat(pieces, ignore_index=True)


def _attach_opp_def_rating(
    frame: pd.DataFrame,
    team_prior: pd.DataFrame,
    league: pd.DataFrame,
) -> pd.DataFrame:
    featured = frame.copy()
    featured["game_date"] = pd.to_datetime(featured["game_date"])
    if league.empty:
        featured["opp_def_rating"] = np.nan
        featured["league_def_rating"] = np.nan
        return featured

    pieces: list[pd.DataFrame] = []
    for _, group in featured.groupby("opponent", sort=False):
        group = group.sort_values(["game_date", "player"], kind="mergesort")
        opponent = group["opponent"].iloc[0]
        history = team_prior.loc[team_prior["team"] == opponent, ["date", "def_rating_to_date"]]
        history = history.rename(columns={"date": "game_date", "def_rating_to_date": "opp_def_rating"})
        history = history.drop_duplicates("game_date", keep="last").sort_values("game_date", kind="mergesort")
        if history.empty:
            group["opp_def_rating"] = np.nan
            pieces.append(group)
            continue
        pieces.append(
            pd.merge_asof(
                group,
                history,
                on="game_date",
                direction="backward",
                allow_exact_matches=False,
            )
        )
    featured = pd.concat(pieces, ignore_index=True).sort_values(["game_date", "player"], kind="mergesort")
    league_lookup = (
        league.rename(columns={"date": "game_date"})
        .drop_duplicates("game_date", keep="last")
        .sort_values("game_date", kind="mergesort")
    )
    featured = pd.merge_asof(
        featured,
        league_lookup,
        on="game_date",
        direction="backward",
        allow_exact_matches=False,
    )
    featured["opp_def_rating"] = featured["opp_def_rating"].fillna(featured["league_def_rating"])
    return featured


def _without_current_match(
    history: pd.DataFrame,
    home_team: str,
    away_team: str,
    game_date: date,
) -> pd.DataFrame:
    """Drop a match that is already stored so its result cannot enter the pre-match features."""
    frame = history.copy()
    days = pd.to_datetime(frame["date"]).dt.date
    same_match = days.eq(game_date) & (
        ((frame["team"] == home_team) & (frame["opponent"] == away_team))
        | ((frame["team"] == away_team) & (frame["opponent"] == home_team))
    )
    return frame.loc[~same_match].copy()


def _side_table(rows: pd.DataFrame, prefix: str) -> pd.DataFrame:
    columns = {
        "date": "date",
        "team": f"{prefix}_team",
        "opponent": f"{prefix}_opponent",
        "shots": f"{prefix}_shots",
        "fouls": f"{prefix}_fouls",
        "corners": f"{prefix}_corners",
        "shots_for_L5": f"{prefix}_shots_L5",
        "shots_for_L10": f"{prefix}_shots_L10",
        "shots_allowed_L5": f"{prefix}_shots_allowed_L5",
        "shots_allowed_L10": f"{prefix}_shots_allowed_L10",
        "corners_for_L5": f"{prefix}_corners_L5",
        "corners_for_L10": f"{prefix}_corners_L10",
        "corners_allowed_L5": f"{prefix}_corners_allowed_L5",
        "corners_allowed_L10": f"{prefix}_corners_allowed_L10",
        "fouls_committed_L5": f"{prefix}_fouls_L5",
        "fouls_committed_L10": f"{prefix}_fouls_L10",
        "fouls_drawn_L5": f"{prefix}_fouls_drawn_L5",
        "fouls_drawn_L10": f"{prefix}_fouls_drawn_L10",
    }
    if prefix == "home":
        columns["referee"] = "referee"
        columns["referee_avg_total_fouls_L5"] = "referee_avg_total_fouls_L5"
        columns["referee_avg_total_fouls_L10"] = "referee_avg_total_fouls_L10"
    missing = [column for column in columns if column not in rows.columns]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
    return rows.loc[:, list(columns)].rename(columns=columns)


def _blank_soccer_row(
    history: pd.DataFrame,
    game_date: date,
    team: str,
    opponent: str,
    is_home: bool,
    referee: str,
) -> dict[str, object]:
    row: dict[str, object] = {column: np.nan for column in history.columns}
    row["date"] = game_date
    row["team"] = team
    row["opponent"] = opponent
    row["is_home"] = is_home
    row["referee"] = referee
    if "match_id" in row:
        row["match_id"] = f"upcoming-{game_date.isoformat()}-{team}"
    if "fixture_id" in row:
        row["fixture_id"] = np.nan
    return row


def _soccer_baseline(frame: pd.DataFrame, target: str) -> pd.Series:
    if target == "combined_shots":
        return frame["home_shots_L5"].astype(float) + frame["away_shots_L5"].astype(float)
    if target == "combined_fouls":
        return frame["home_fouls_L5"].astype(float) + frame["away_fouls_L5"].astype(float)
    if target == "team_shots":
        return frame["shots_for_L5"].astype(float)
    if target == "combined_corners":
        return frame["home_corners_L5"].astype(float) + frame["away_corners_L5"].astype(float)
    if target == "team_corners":
        return frame["corners_for_L5"].astype(float)
    raise ValueError(f"unknown soccer target {target!r}")


def _usable(frame: pd.DataFrame, features: list[str], target: str) -> pd.DataFrame:
    columns = [*features, target]
    _require_columns(frame, columns)
    usable = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=columns).copy()
    if usable.empty:
        raise ValueError(f"no complete rows for {target}")
    return usable


def _holdout(frame: pd.DataFrame, date_column: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    ordered = frame.sort_values(date_column, kind="mergesort").reset_index(drop=True)
    if len(ordered) < 8:
        raise ValueError(f"need at least 8 rows to compare a model with a baseline, found {len(ordered)}")
    cut = int(len(ordered) * (1.0 - HOLDOUT_FRACTION))
    cut = min(max(cut, 1), len(ordered) - 1)
    return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()


def _fit_regressor(
    features: pd.DataFrame,
    target: pd.Series,
    *,
    objective: str | None,
    alpha: float | None,
    n_estimators: int,
) -> LGBMRegressor:
    params: dict[str, object] = {
        "n_estimators": n_estimators,
        "learning_rate": 0.08,
        "max_depth": 4,
        "num_leaves": 15,
        "min_child_samples": 5,
        "subsample": 0.9,
        "subsample_freq": 1,
        "colsample_bytree": 0.9,
        "random_state": 42,
        "n_jobs": 1,
        "verbosity": -1,
    }
    if objective is not None:
        params["objective"] = objective
    if alpha is not None:
        params["alpha"] = alpha
    model = LGBMRegressor(**params)
    model.fit(features.astype(float), target.astype(float))
    return model


def _report(
    *,
    sport: str,
    target: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    features: list[str],
    model: LGBMRegressor,
    baseline_name: str,
    baseline_column: str,
) -> MetricReport:
    predicted = model.predict(test.loc[:, features].astype(float))
    model_mae, model_rmse = _scores(test[target], predicted)
    baseline_mae, baseline_rmse = _scores(test[target], test[baseline_column])
    return MetricReport(
        sport=sport,
        target=target,
        train_rows=int(len(train)),
        test_rows=int(len(test)),
        model_mae=model_mae,
        baseline_mae=baseline_mae,
        model_rmse=model_rmse,
        baseline_rmse=baseline_rmse,
        baseline_name=baseline_name,
    )


def _scores(y_true: pd.Series, y_pred: pd.Series | np.ndarray) -> tuple[float, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    return mae, rmse


def _dump_bundle(
    path: Path,
    sport: str,
    models: dict[str, dict[str, object]],
    reports: list[MetricReport],
) -> None:
    bundle = {
        "model_version": MODEL_VERSION,
        "sport": sport,
        "metrics": [asdict(report) for report in reports],
        "models": models,
    }
    joblib.dump(bundle, path)


def _write_metrics(reports: list[MetricReport], directory: Path) -> None:
    payload = [asdict(report) for report in reports]
    (directory / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _directory(path: Path | None) -> Path:
    directory = path or ARTIFACT_DIR
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _require_columns(frame: pd.DataFrame, columns: list[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")


def main() -> None:
    """Train from the seeded database and save artifacts."""
    train_all()


if __name__ == "__main__":
    main()
