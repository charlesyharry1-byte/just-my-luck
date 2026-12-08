"""Load saved models and project NBA props and soccer match stats.

Combo NBA props are sums of the PTS, REB, and AST models. Intervals are the
15th and 85th percentile models, clipped so the point prediction stays inside.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ml.train_models import (
    ARTIFACT_DIR,
    NBA_COMBOS,
    NBA_TARGETS,
    build_nba_upcoming_row,
    soccer_upcoming_frames,
)

FALLBACK_MODEL_VERSION = "weighted-l5-l10"
L5_WEIGHT = 0.6
L10_WEIGHT = 0.4
LEAGUE_AVG_SHOTS = 12.5
LEAGUE_AVG_FOULS = 11.5
LEAGUE_AVG_CORNERS = 5.0

SHOT_AND_FOUL_AVERAGES: dict[str, str] = {
    "shots_L5": "shots_for_L5",
    "shots_L10": "shots_for_L10",
    "shots_allowed_L5": "shots_allowed_L5",
    "shots_allowed_L10": "shots_allowed_L10",
    "fouls_L5": "fouls_committed_L5",
    "fouls_L10": "fouls_committed_L10",
    "fouls_drawn_L5": "fouls_drawn_L5",
    "fouls_drawn_L10": "fouls_drawn_L10",
    "corners_L5": "corners_for_L5",
    "corners_L10": "corners_for_L10",
    "corners_allowed_L5": "corners_allowed_L5",
    "corners_allowed_L10": "corners_allowed_L10",
}


@dataclass(frozen=True)
class Projection:
    """A point prediction and its 15th/85th percentile bounds."""

    stat: str
    predicted_value: float
    confidence_low: float
    confidence_high: float
    model_version: str


def project_nba_stat(
    player_logs: pd.DataFrame,
    team_games: pd.DataFrame,
    player: str,
    stat: str,
    *,
    game_date: date,
    is_home: bool,
    opponent: str,
    artifact_dir: Path | None = None,
) -> tuple[Projection, dict[str, object]]:
    """Project one player stat for an upcoming game and return the model context."""
    row = build_nba_upcoming_row(
        player_logs,
        team_games,
        player=player,
        game_date=game_date,
        is_home=is_home,
        opponent=opponent,
    )
    bundle = _bundle_or_none("nba", artifact_dir)
    projection = project_nba_from_rolling(row, stat) if bundle is None else project_nba_from_row(row, stat, bundle)
    context = {
        "opponent": str(row.iloc[0]["opponent"]),
        "is_home": bool(int(row.iloc[0]["is_home"])),
        "is_back_to_back": bool(int(row.iloc[0]["is_b2b"])),
        "projected_minutes": float(row.iloc[0]["projected_minutes"]),
    }
    return projection, context


def project_nba_from_row(row: pd.DataFrame, stat: str, bundle: dict[str, object]) -> Projection:
    """Project a stat, summing component models for PRA, PR, PA, and RA."""
    stat_key = stat.upper()
    if stat_key in NBA_COMBOS:
        parts = [_predict_target(bundle, part, row) for part in NBA_COMBOS[stat_key]]
        return Projection(
            stat=stat_key,
            predicted_value=sum(part.predicted_value for part in parts),
            confidence_low=sum(part.confidence_low for part in parts),
            confidence_high=sum(part.confidence_high for part in parts),
            model_version=str(bundle["model_version"]),
        )
    if stat_key not in NBA_TARGETS:
        known = ", ".join([*NBA_TARGETS, *NBA_COMBOS])
        raise ValueError(f"unknown stat {stat!r}; expected one of {known}")
    return _predict_target(bundle, stat_key, row)


def project_nba_from_rolling(row: pd.DataFrame, stat: str) -> Projection:
    """Project a stat from the weighted L5 and L10 averages already on the feature row."""
    stat_key = stat.upper()
    if stat_key in NBA_COMBOS:
        parts = [project_nba_from_rolling(row, part) for part in NBA_COMBOS[stat_key]]
        return Projection(
            stat=stat_key,
            predicted_value=sum(part.predicted_value for part in parts),
            confidence_low=sum(part.confidence_low for part in parts),
            confidence_high=sum(part.confidence_high for part in parts),
            model_version=FALLBACK_MODEL_VERSION,
        )
    if stat_key not in NBA_TARGETS:
        known = ", ".join([*NBA_TARGETS, *NBA_COMBOS])
        raise ValueError(f"unknown stat {stat!r}; expected one of {known}")
    return _projection_from_windows(stat_key, _cell(row, f"{stat_key}_L5"), _cell(row, f"{stat_key}_L10"))


def project_soccer_match(
    history: pd.DataFrame,
    *,
    home_team: str,
    away_team: str,
    referee: str,
    game_date: date,
    artifact_dir: Path | None = None,
) -> dict[str, object]:
    """Project combined shots, fouls, corners, and each team's shots and corners."""
    match_row, home_row, away_row = soccer_upcoming_frames(
        history,
        home_team,
        away_team,
        referee,
        game_date,
    )
    bundle = _bundle_or_none("soccer", artifact_dir)
    if bundle is None:
        return _soccer_rolling_payload(match_row, home_row, away_row)
    predictions = {
        "combined_shots": _predict_target(bundle, "combined_shots", match_row),
        "combined_fouls": _predict_target(bundle, "combined_fouls", match_row),
        "home_team_shots": _predict_target(bundle, "team_shots", home_row),
        "away_team_shots": _predict_target(bundle, "team_shots", away_row),
        **_corner_predictions(bundle, match_row, home_row, away_row),
    }
    return {
        "predictions": predictions,
        "home_averages": team_form(home_row),
        "away_averages": team_form(away_row),
        "referee_averages": referee_form(match_row),
        "model_version": str(bundle["model_version"]),
    }


class SoccerFormIndex:
    """Prior-only shot and foul form, computed once for a whole slate.

    Each lookup uses games strictly before the match date, which is the same
    rule as `.shift(1)` on a row appended after that team's history.
    """

    def __init__(self, history: pd.DataFrame) -> None:
        if history.empty:
            raise ValueError("soccer history is empty")
        frame = history.copy()
        frame["date"] = pd.to_datetime(frame["date"])
        if frame.duplicated(["date", "team", "opponent"]).any():
            frame = frame.drop_duplicates(["date", "team", "opponent"], keep="last")
        if "corners" not in frame.columns:
            frame["corners"] = LEAGUE_AVG_CORNERS
        opponent = frame.loc[:, ["date", "team", "opponent", "shots", "fouls", "corners"]].rename(
            columns={
                "team": "opponent",
                "opponent": "team",
                "shots": "shots_against",
                "fouls": "fouls_against",
                "corners": "corners_against",
            }
        )
        merged = frame.merge(opponent, on=["date", "team", "opponent"], how="left")
        sort_columns = ["date", "match_id"] if "match_id" in merged.columns else ["date"]
        self.teams: dict[str, dict[str, np.ndarray]] = {}
        for team, group in merged.groupby("team", sort=False):
            ordered = group.sort_values(sort_columns, kind="mergesort")
            self.teams[str(team)] = {
                "dates": ordered["date"].to_numpy(dtype="datetime64[ns]"),
                "shots": ordered["shots"].to_numpy(dtype=float),
                "shots_against": ordered["shots_against"].to_numpy(dtype=float),
                "fouls": ordered["fouls"].to_numpy(dtype=float),
                "fouled": ordered["fouled"].to_numpy(dtype=float),
                "corners": ordered["corners"].to_numpy(dtype=float),
                "corners_against": ordered["corners_against"].to_numpy(dtype=float),
            }
        home = merged.loc[merged["is_home"].astype(bool)].copy()
        home["total_fouls"] = home["fouls"].astype(float) + home["fouled"].astype(float)
        home = home.sort_values(["date"], kind="mergesort")
        self._all_dates = home["date"].to_numpy(dtype="datetime64[ns]")
        self._all_totals = home["total_fouls"].to_numpy(dtype=float)
        self.referees: dict[str, dict[str, np.ndarray]] = {}
        for referee, group in home.groupby("referee", sort=False):
            ordered = group.sort_values(["date"], kind="mergesort")
            self.referees[str(referee)] = {
                "dates": ordered["date"].to_numpy(dtype="datetime64[ns]"),
                "totals": ordered["total_fouls"].to_numpy(dtype=float),
            }

    def project(
        self,
        bundle: dict[str, object] | None,
        home_team: str,
        away_team: str,
        referee: str,
        game_date: date,
    ) -> dict[str, object]:
        """Project one match from the precomputed prior-only form."""
        home_form = self._team_form(home_team, game_date)
        away_form = self._team_form(away_team, game_date)
        referee_l5, referee_l10 = self._referee_form(referee, game_date)
        match_row = pd.DataFrame(
            [
                {
                    "home_shots_L5": home_form["shots_L5"],
                    "home_shots_L10": home_form["shots_L10"],
                    "away_shots_L5": away_form["shots_L5"],
                    "away_shots_L10": away_form["shots_L10"],
                    "home_shots_allowed_L5": home_form["shots_allowed_L5"],
                    "home_shots_allowed_L10": home_form["shots_allowed_L10"],
                    "away_shots_allowed_L5": away_form["shots_allowed_L5"],
                    "away_shots_allowed_L10": away_form["shots_allowed_L10"],
                    "home_fouls_L5": home_form["fouls_L5"],
                    "home_fouls_L10": home_form["fouls_L10"],
                    "away_fouls_L5": away_form["fouls_L5"],
                    "away_fouls_L10": away_form["fouls_L10"],
                    "home_fouls_drawn_L5": home_form["fouls_drawn_L5"],
                    "home_fouls_drawn_L10": home_form["fouls_drawn_L10"],
                    "away_fouls_drawn_L5": away_form["fouls_drawn_L5"],
                    "away_fouls_drawn_L10": away_form["fouls_drawn_L10"],
                    "referee_avg_total_fouls_L5": referee_l5,
                    "referee_avg_total_fouls_L10": referee_l10,
                    "home_corners_L5": home_form["corners_L5"],
                    "home_corners_L10": home_form["corners_L10"],
                    "away_corners_L5": away_form["corners_L5"],
                    "away_corners_L10": away_form["corners_L10"],
                    "home_corners_allowed_L5": home_form["corners_allowed_L5"],
                    "home_corners_allowed_L10": home_form["corners_allowed_L10"],
                    "away_corners_allowed_L5": away_form["corners_allowed_L5"],
                    "away_corners_allowed_L10": away_form["corners_allowed_L10"],
                }
            ]
        )
        home_row = self._team_row(home_form, away_form, is_home=1)
        away_row = self._team_row(away_form, home_form, is_home=0)
        if not bundle or "models" not in bundle:
            return _soccer_rolling_payload(match_row, home_row, away_row)
        predictions = {
            "combined_shots": _predict_target(bundle, "combined_shots", match_row),
            "combined_fouls": _predict_target(bundle, "combined_fouls", match_row),
            "home_team_shots": _predict_target(bundle, "team_shots", home_row),
            "away_team_shots": _predict_target(bundle, "team_shots", away_row),
            **_corner_predictions(bundle, match_row, home_row, away_row),
        }
        return {
            "predictions": predictions,
            "home_averages": team_form(home_row),
            "away_averages": team_form(away_row),
            "referee_averages": {
                "fouls_per_game_L5": None if np.isnan(referee_l5) else float(referee_l5),
                "fouls_per_game_L10": None if np.isnan(referee_l10) else float(referee_l10),
            },
            "model_version": str(bundle["model_version"]),
        }

    def _team_row(self, side: dict[str, float], opponent: dict[str, float], is_home: int) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "shots_for_L5": side["shots_L5"],
                    "shots_for_L10": side["shots_L10"],
                    "shots_allowed_L5": side["shots_allowed_L5"],
                    "shots_allowed_L10": side["shots_allowed_L10"],
                    "fouls_committed_L5": side["fouls_L5"],
                    "fouls_committed_L10": side["fouls_L10"],
                    "fouls_drawn_L5": side["fouls_drawn_L5"],
                    "fouls_drawn_L10": side["fouls_drawn_L10"],
                    "opp_shots_for_L5": opponent["shots_L5"],
                    "opp_shots_for_L10": opponent["shots_L10"],
                    "opp_shots_allowed_L5": opponent["shots_allowed_L5"],
                    "opp_shots_allowed_L10": opponent["shots_allowed_L10"],
                    "corners_for_L5": side["corners_L5"],
                    "corners_for_L10": side["corners_L10"],
                    "corners_allowed_L5": side["corners_allowed_L5"],
                    "corners_allowed_L10": side["corners_allowed_L10"],
                    "opp_corners_for_L5": opponent["corners_L5"],
                    "opp_corners_for_L10": opponent["corners_L10"],
                    "opp_corners_allowed_L5": opponent["corners_allowed_L5"],
                    "opp_corners_allowed_L10": opponent["corners_allowed_L10"],
                    "is_home": is_home,
                }
            ]
        )

    def _team_form(self, team: str, game_date: date) -> dict[str, float]:
        block = self.teams.get(team)
        if block is None:
            prior = {
                name: np.array([], dtype=float)
                for name in ("shots", "shots_against", "fouls", "fouled", "corners", "corners_against")
            }
        else:
            cutoff = int(np.searchsorted(block["dates"], np.datetime64(game_date), side="left"))
            prior = {name: values[:cutoff] for name, values in block.items() if name != "dates"}
        return {
            "shots_L5": _window_mean(prior["shots"], 5, LEAGUE_AVG_SHOTS),
            "shots_L10": _window_mean(prior["shots"], 10, LEAGUE_AVG_SHOTS),
            "shots_allowed_L5": _window_mean(prior["shots_against"], 5, LEAGUE_AVG_SHOTS),
            "shots_allowed_L10": _window_mean(prior["shots_against"], 10, LEAGUE_AVG_SHOTS),
            "fouls_L5": _window_mean(prior["fouls"], 5, LEAGUE_AVG_FOULS),
            "fouls_L10": _window_mean(prior["fouls"], 10, LEAGUE_AVG_FOULS),
            "fouls_drawn_L5": _window_mean(prior["fouled"], 5, LEAGUE_AVG_FOULS),
            "fouls_drawn_L10": _window_mean(prior["fouled"], 10, LEAGUE_AVG_FOULS),
            "corners_L5": _window_mean(prior["corners"], 5, LEAGUE_AVG_CORNERS),
            "corners_L10": _window_mean(prior["corners"], 10, LEAGUE_AVG_CORNERS),
            "corners_allowed_L5": _window_mean(prior["corners_against"], 5, LEAGUE_AVG_CORNERS),
            "corners_allowed_L10": _window_mean(prior["corners_against"], 10, LEAGUE_AVG_CORNERS),
        }

    def _referee_form(self, referee: str, game_date: date) -> tuple[float, float]:
        block = self.referees.get(referee or "Unlisted")
        if block is not None:
            cutoff = int(np.searchsorted(block["dates"], np.datetime64(game_date), side="left"))
            prior = block["totals"][:cutoff]
            if prior.size and np.isfinite(prior).any():
                return _window_mean(prior, 5, LEAGUE_AVG_FOULS * 2), _window_mean(prior, 10, LEAGUE_AVG_FOULS * 2)
        fallback_cutoff = int(np.searchsorted(self._all_dates, np.datetime64(game_date), side="left"))
        fallback_values = self._all_totals[:fallback_cutoff]
        fallback = float(fallback_values[np.isfinite(fallback_values)].mean()) if np.isfinite(fallback_values).any() else LEAGUE_AVG_FOULS * 2
        if not np.isfinite(fallback):
            fallback = LEAGUE_AVG_FOULS * 2
        return fallback, fallback


def project_soccer_slate(
    history: pd.DataFrame,
    fixtures: list[tuple[str, str, str, date]],
    artifact_dir: Path | None = None,
) -> list[dict[str, object] | None]:
    """Project many matches from one pass over the match history."""
    if not fixtures:
        return []
    if history.empty:
        return [league_prior_soccer_projection() for _ in fixtures]
    index = SoccerFormIndex(history)
    bundle = _bundle_or_none("soccer", artifact_dir)
    projected: list[dict[str, object] | None] = []
    for home_team, away_team, referee, game_date in fixtures:
        played = game_date if isinstance(game_date, date) else pd.Timestamp(game_date).date()
        try:
            projected.append(index.project(bundle, home_team, away_team, referee or "Unlisted", played))
        except ValueError:
            try:
                projected.append(index.project(None, home_team, away_team, referee or "Unlisted", played))
            except ValueError:
                projected.append(league_prior_soccer_projection())
    return projected


def _bundle_or_none(sport: str, artifact_dir: Path | None) -> dict[str, object] | None:
    """Load a saved bundle, or return None when the artifact is not on disk yet."""
    try:
        return get_bundle(sport, artifact_dir)
    except FileNotFoundError:
        return None


def _cell(row: pd.DataFrame, column: str) -> float | None:
    if column not in row.columns or row.empty:
        return None
    value = row.iloc[0][column]
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return number


def _weighted_l5_l10(l5: float | None, l10: float | None) -> float:
    if l5 is None and l10 is None:
        return 0.0
    if l5 is None:
        return float(l10)
    if l10 is None:
        return float(l5)
    return L5_WEIGHT * l5 + L10_WEIGHT * l10


def _projection_from_windows(stat: str, l5: float | None, l10: float | None) -> Projection:
    point = _weighted_l5_l10(l5, l10)
    anchors = [value for value in (l5, l10, point) if value is not None]
    low = min(anchors) if anchors else 0.0
    high = max(anchors) if anchors else 0.0
    point = max(0.0, point)
    return Projection(
        stat=stat,
        predicted_value=point,
        confidence_low=max(0.0, min(low, point)),
        confidence_high=max(high, point),
        model_version=FALLBACK_MODEL_VERSION,
    )


def _sum_optional(left: float | None, right: float | None) -> float | None:
    if left is None and right is None:
        return None
    return float(left or 0.0) + float(right or 0.0)


def _soccer_rolling_payload(
    match_row: pd.DataFrame,
    home_row: pd.DataFrame,
    away_row: pd.DataFrame,
) -> dict[str, object]:
    """Shots and fouls from each side's weighted L5/L10 form, with no saved model."""
    predictions = {
        "combined_shots": _projection_from_windows(
            "combined_shots",
            _sum_optional(_cell(match_row, "home_shots_L5"), _cell(match_row, "away_shots_L5")),
            _sum_optional(_cell(match_row, "home_shots_L10"), _cell(match_row, "away_shots_L10")),
        ),
        "combined_fouls": _projection_from_windows(
            "combined_fouls",
            _sum_optional(_cell(match_row, "home_fouls_L5"), _cell(match_row, "away_fouls_L5")),
            _sum_optional(_cell(match_row, "home_fouls_L10"), _cell(match_row, "away_fouls_L10")),
        ),
        "home_team_shots": _projection_from_windows(
            "home_team_shots",
            _cell(home_row, "shots_for_L5"),
            _cell(home_row, "shots_for_L10"),
        ),
        "away_team_shots": _projection_from_windows(
            "away_team_shots",
            _cell(away_row, "shots_for_L5"),
            _cell(away_row, "shots_for_L10"),
        ),
        **_corner_rolling_predictions(match_row, home_row, away_row),
    }
    referee_l5 = _cell(match_row, "referee_avg_total_fouls_L5")
    referee_l10 = _cell(match_row, "referee_avg_total_fouls_L10")
    return {
        "predictions": predictions,
        "home_averages": team_form(home_row),
        "away_averages": team_form(away_row),
        "referee_averages": {
            "fouls_per_game_L5": referee_l5,
            "fouls_per_game_L10": referee_l10,
        },
        "model_version": FALLBACK_MODEL_VERSION,
    }


def league_prior_form() -> dict[str, float]:
    """League-average shot and foul rates used when a team has no prior games."""
    return {
        "shots_L5": LEAGUE_AVG_SHOTS,
        "shots_L10": LEAGUE_AVG_SHOTS,
        "shots_allowed_L5": LEAGUE_AVG_SHOTS,
        "shots_allowed_L10": LEAGUE_AVG_SHOTS,
        "fouls_L5": LEAGUE_AVG_FOULS,
        "fouls_L10": LEAGUE_AVG_FOULS,
        "fouls_drawn_L5": LEAGUE_AVG_FOULS,
        "fouls_drawn_L10": LEAGUE_AVG_FOULS,
        "corners_L5": LEAGUE_AVG_CORNERS,
        "corners_L10": LEAGUE_AVG_CORNERS,
        "corners_allowed_L5": LEAGUE_AVG_CORNERS,
        "corners_allowed_L10": LEAGUE_AVG_CORNERS,
    }


def league_prior_soccer_projection() -> dict[str, object]:
    """Combined and team projections from 12.5 shots and 11.5 fouls per side."""
    home_shots = _projection_from_windows("home_team_shots", LEAGUE_AVG_SHOTS, LEAGUE_AVG_SHOTS)
    away_shots = _projection_from_windows("away_team_shots", LEAGUE_AVG_SHOTS, LEAGUE_AVG_SHOTS)
    predictions = {
        "combined_shots": _projection_from_windows(
            "combined_shots",
            LEAGUE_AVG_SHOTS * 2,
            LEAGUE_AVG_SHOTS * 2,
        ),
        "combined_fouls": _projection_from_windows(
            "combined_fouls",
            LEAGUE_AVG_FOULS * 2,
            LEAGUE_AVG_FOULS * 2,
        ),
        "home_team_shots": home_shots,
        "away_team_shots": away_shots,
        "combined_corners": _projection_from_windows(
            "combined_corners",
            LEAGUE_AVG_CORNERS * 2,
            LEAGUE_AVG_CORNERS * 2,
        ),
        "home_team_corners": _projection_from_windows("home_team_corners", LEAGUE_AVG_CORNERS, LEAGUE_AVG_CORNERS),
        "away_team_corners": _projection_from_windows("away_team_corners", LEAGUE_AVG_CORNERS, LEAGUE_AVG_CORNERS),
    }
    form = league_prior_form()
    return {
        "predictions": predictions,
        "home_averages": form,
        "away_averages": dict(form),
        "referee_averages": {
            "fouls_per_game_L5": LEAGUE_AVG_FOULS * 2,
            "fouls_per_game_L10": LEAGUE_AVG_FOULS * 2,
        },
        "model_version": FALLBACK_MODEL_VERSION,
    }


def _relabel(projection: Projection, stat: str) -> Projection:
    return Projection(
        stat=stat,
        predicted_value=projection.predicted_value,
        confidence_low=projection.confidence_low,
        confidence_high=projection.confidence_high,
        model_version=projection.model_version,
    )


def _corner_rolling_predictions(
    match_row: pd.DataFrame,
    home_row: pd.DataFrame,
    away_row: pd.DataFrame,
) -> dict[str, Projection]:
    return {
        "combined_corners": _projection_from_windows(
            "combined_corners",
            _sum_optional(_cell(match_row, "home_corners_L5"), _cell(match_row, "away_corners_L5")),
            _sum_optional(_cell(match_row, "home_corners_L10"), _cell(match_row, "away_corners_L10")),
        ),
        "home_team_corners": _projection_from_windows(
            "home_team_corners",
            _cell(home_row, "corners_for_L5"),
            _cell(home_row, "corners_for_L10"),
        ),
        "away_team_corners": _projection_from_windows(
            "away_team_corners",
            _cell(away_row, "corners_for_L5"),
            _cell(away_row, "corners_for_L10"),
        ),
    }


def _corner_predictions(
    bundle: dict[str, object] | None,
    match_row: pd.DataFrame,
    home_row: pd.DataFrame,
    away_row: pd.DataFrame,
) -> dict[str, Projection]:
    """Use saved corner models when the artifact includes them, otherwise L5/L10 form."""
    rolling = _corner_rolling_predictions(match_row, home_row, away_row)
    models = bundle.get("models") if isinstance(bundle, dict) else None
    if not isinstance(models, dict) or "combined_corners" not in models or "team_corners" not in models:
        return rolling
    try:
        return {
            "combined_corners": _predict_target(bundle, "combined_corners", match_row),
            "home_team_corners": _relabel(_predict_target(bundle, "team_corners", home_row), "home_team_corners"),
            "away_team_corners": _relabel(_predict_target(bundle, "team_corners", away_row), "away_team_corners"),
        }
    except ValueError:
        return rolling


def _empty_soccer_projection() -> dict[str, object]:
    """Slate row used when no match history has been stored yet."""
    return league_prior_soccer_projection()


def _window_mean(values: np.ndarray, window: int, fallback: float) -> float:
    """Mean of the last finite values, or the league prior when the window is empty."""
    finite = values[np.isfinite(values)] if values.size else values
    if finite.size == 0:
        return fallback
    return float(finite[-window:].mean())


def _tail_mean(values: np.ndarray, window: int) -> float:
    if values.size == 0:
        return float("nan")
    return float(values[-window:].mean())


def team_form(row: pd.DataFrame) -> dict[str, float | None]:
    """L5 and L10 shot and foul averages entering the match."""
    current = row.iloc[0]
    form: dict[str, float | None] = {}
    for label, column in SHOT_AND_FOUL_AVERAGES.items():
        value = current[column]
        form[label] = None if pd.isna(value) else float(value)
    return form


def referee_form(row: pd.DataFrame) -> dict[str, float | None]:
    """Referee's prior average total fouls per game."""
    current = row.iloc[0]
    form: dict[str, float | None] = {}
    for label, column in (
        ("fouls_per_game_L5", "referee_avg_total_fouls_L5"),
        ("fouls_per_game_L10", "referee_avg_total_fouls_L10"),
    ):
        value = current[column] if column in row.columns else None
        form[label] = None if value is None or pd.isna(value) else float(value)
    return form


def get_bundle(sport: str, artifact_dir: Path | None = None) -> dict[str, object]:
    """Load a saved NBA or soccer bundle."""
    directory = artifact_dir or ARTIFACT_DIR
    if artifact_dir is None:
        return _load_default_bundle(sport)
    return _read_bundle(directory / f"{sport}_models.joblib")


@lru_cache(maxsize=2)
def _load_default_bundle(sport: str) -> dict[str, object]:
    return _read_bundle(ARTIFACT_DIR / f"{sport}_models.joblib")


def _read_bundle(path: Path) -> dict[str, object]:
    if not path.exists():
        raise FileNotFoundError(f"trained model file was not found at {path}")
    import joblib

    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "models" not in bundle:
        raise FileNotFoundError(f"trained model file at {path} is unreadable")
    return bundle


def _predict_target(bundle: dict[str, object], target: str, row: pd.DataFrame) -> Projection:
    models = bundle["models"]
    if not isinstance(models, dict) or target not in models:
        raise ValueError(f"saved models do not include {target}")
    spec = models[target]
    features = list(spec["features"])
    missing = [column for column in features if column not in row.columns]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
    matrix = row.loc[:, features].astype(float)
    if matrix.isna().any().any():
        absent = matrix.columns[matrix.isna().any()].tolist()
        raise ValueError(f"{target} features are missing values: {', '.join(absent)}")
    point = _nonnegative(spec["point"].predict(matrix)[0])
    low = _nonnegative(spec["low"].predict(matrix)[0])
    high = _nonnegative(spec["high"].predict(matrix)[0])
    low = min(low, point)
    high = max(high, point)
    return Projection(
        stat=target,
        predicted_value=point,
        confidence_low=low,
        confidence_high=high,
        model_version=str(bundle["model_version"]),
    )


def _nonnegative(value: object) -> float:
    return max(0.0, float(value))
