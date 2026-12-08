"""Leak-free soccer rolling averages, including fouls, fouls drawn, and referees.

Every counting stat is tracked for the team and against the team. Fouls and
fouled are required, same as goals, shots, corners, shots on target, and xG.
Averages use `.shift(1)` after sorting by team and match date, so the current
match stays out of L5 and L10.

When a `referee` column is present, match-level total fouls (both teams) are
sorted by referee and date and shifted the same way. That produces the
referee's prior average total fouls per match.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

# Order is stable for column checks. Fouls and fouled are never optional.
COUNTING_STATS: tuple[str, ...] = (
    "goals",
    "shots",
    "corners",
    "fouls",
    "fouled",
    "shots_on_target",
    "xg",
)

ROLLING_WINDOWS: dict[str, int] = {"L5": 5, "L10": 10}

# Friendly names used by the soccer models. Values are the source rolling stat.
FORM_ALIASES: dict[str, str] = {
    "shots_for": "shots",
    "shots_allowed": "shots_against",
    "corners_for": "corners",
    "corners_allowed": "corners_against",
    "fouls_committed": "fouls",
    "fouls_drawn": "fouled",
}

REFEREE_FOUL_COLUMNS: tuple[str, ...] = (
    "referee_avg_total_fouls_L5",
    "referee_avg_total_fouls_L10",
)


def add_opponent_stats(logs: pd.DataFrame) -> pd.DataFrame:
    """Attach the opponent's counting stats as `*_against` columns.

    Fouls against and fouled against are included with the other match stats.
    """
    frame = logs.copy()
    if "corners" not in frame.columns:
        frame["corners"] = 5.0
    _require_columns(frame, ["date", "team", "opponent", *COUNTING_STATS])
    frame["date"] = pd.to_datetime(frame["date"])
    if frame.duplicated(["date", "team", "opponent"]).any():
        raise ValueError("soccer logs must contain one row per team, opponent, and date")

    against_columns = [f"{stat}_against" for stat in COUNTING_STATS]
    frame = frame.drop(columns=[column for column in against_columns if column in frame.columns])

    opponent = frame.loc[:, ["date", "team", "opponent", *COUNTING_STATS]].rename(
        columns={
            "team": "opponent",
            "opponent": "team",
            **{stat: f"{stat}_against" for stat in COUNTING_STATS},
        }
    )
    merged = frame.merge(opponent, on=["date", "team", "opponent"], how="left", validate="1:1")
    return merged


def add_rolling_averages(logs: pd.DataFrame) -> pd.DataFrame:
    """Add prior-only L5 and L10 means for each counting stat, for and against.

    The match being featurized is excluded with `.shift(1)`. Fouls, fouled,
    fouls against, and fouled against each get L5 and L10 columns.
    """
    frame = add_opponent_stats(logs)
    sort_columns = ["team", "date"]
    if "match_id" in frame.columns:
        sort_columns.append("match_id")
    frame = frame.sort_values(sort_columns, kind="mergesort")

    tracked = [*COUNTING_STATS, *[f"{stat}_against" for stat in COUNTING_STATS]]
    feature_columns = [f"{stat}_{label}" for stat in tracked for label in ROLLING_WINDOWS]
    feature_columns.extend(_alias_column_names())
    if frame.empty:
        featured = _with_empty_features(frame, feature_columns)
    else:
        pieces: list[pd.DataFrame] = []
        for _, group in frame.groupby("team", sort=False):
            group = group.copy()
            for stat in tracked:
                prior = group[stat].shift(1)
                for label, window in ROLLING_WINDOWS.items():
                    group[f"{stat}_{label}"] = prior.rolling(window, min_periods=1).mean()
            pieces.append(group)
        featured = pd.concat(pieces, ignore_index=True)

    featured = _add_form_aliases(featured)
    if "referee" in featured.columns:
        featured = _add_referee_foul_averages(featured)
    return featured


def _alias_column_names() -> list[str]:
    return [f"{alias}_{label}" for alias in FORM_ALIASES for label in ROLLING_WINDOWS]


def _add_form_aliases(frame: pd.DataFrame) -> pd.DataFrame:
    """Copy rolling columns onto shots-for, shots-allowed, fouls-committed, and fouls-drawn names."""
    featured = frame.copy()
    for alias, source in FORM_ALIASES.items():
        for label in ROLLING_WINDOWS:
            featured[f"{alias}_{label}"] = featured[f"{source}_{label}"]
    return featured


def _add_referee_foul_averages(frame: pd.DataFrame) -> pd.DataFrame:
    """Add leak-free L5 and L10 referee averages of total fouls per match.

    Total fouls are the two teams' foul counts. Rows are collapsed to one row
    per match, sorted by referee and date, then `.shift(1)` drops the current
    match before the rolling mean. Both team rows receive that same prior average.
    """
    _require_columns(frame, ["date", "team", "opponent", "referee", "fouls", "fouled"])
    if frame.empty:
        empty = frame.copy()
        return _with_empty_features(empty, REFEREE_FOUL_COLUMNS)

    work = frame.copy()
    work["date"] = pd.to_datetime(work["date"])
    work["_match_key"] = _match_keys(work)
    work["_total_fouls"] = work["fouls"].astype(float) + work["fouled"].astype(float)

    matches = (
        work.groupby("_match_key", sort=False)
        .agg(
            date=("date", "min"),
            referee=("referee", "first"),
            total_fouls=("_total_fouls", "mean"),
        )
        .reset_index()
        .sort_values(["referee", "date", "_match_key"], kind="mergesort")
    )

    pieces: list[pd.DataFrame] = []
    for _, group in matches.groupby("referee", sort=False):
        group = group.copy()
        prior = group["total_fouls"].shift(1)
        group["referee_avg_total_fouls_L5"] = prior.rolling(5, min_periods=1).mean()
        group["referee_avg_total_fouls_L10"] = prior.rolling(10, min_periods=1).mean()
        pieces.append(group)

    averages = pd.concat(pieces, ignore_index=True)
    averages = averages.loc[:, ["_match_key", *REFEREE_FOUL_COLUMNS]]
    merged = work.merge(averages, on="_match_key", how="left", validate="m:1")
    return merged.drop(columns=["_match_key", "_total_fouls"])


def _match_keys(frame: pd.DataFrame) -> pd.Series:
    """Return a stable id shared by the two team rows of one match."""
    if "fixture_id" in frame.columns and frame["fixture_id"].notna().all():
        return frame["fixture_id"].astype(str)
    dates = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
    team = frame["team"].astype(str)
    opponent = frame["opponent"].astype(str)
    first = team.where(team <= opponent, opponent)
    second = opponent.where(team <= opponent, team)
    return dates + "|" + first + "|" + second


def _with_empty_features(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    for column in columns:
        frame[column] = pd.Series(dtype="float64")
    return frame.reset_index(drop=True)


def _require_columns(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
