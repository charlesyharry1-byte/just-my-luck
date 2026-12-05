"""NBA combo stats, leak-free rolling averages, and hit rates.

Rolling windows are prior games only. Logs are sorted by player and game date,
then each stat is shifted by one row before the mean is taken.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

# Component columns behind each prop. Combo props are sums of these columns.
COMBO_COMPONENTS: dict[str, tuple[str, ...]] = {
    "PTS": ("points",),
    "REB": ("rebounds",),
    "AST": ("assists",),
    "3PM": ("threes",),
    "PRA": ("points", "rebounds", "assists"),
    "PR": ("points", "rebounds"),
    "PA": ("points", "assists"),
    "RA": ("rebounds", "assists"),
}

ROLLING_WINDOWS: dict[str, int] = {"L5": 5, "L10": 10, "L20": 20}

# A game whose absolute margin is above this value is a blowout.
BLOWOUT_MARGIN = 15

RAW_STAT_COLUMNS: tuple[str, ...] = ("points", "rebounds", "assists", "threes")


@dataclass(frozen=True)
class HitRateResult:
    """How often a player's stat cleared a line inside a filtered sample."""

    player: str
    stat: str
    line: float
    games: int
    hits: int
    hit_rate: float


def add_combo_stats(logs: pd.DataFrame) -> pd.DataFrame:
    """Add PTS, REB, AST, 3PM, PRA, PR, PA, and RA columns from the box score."""
    _require_columns(logs, RAW_STAT_COLUMNS)
    frame = logs.copy()
    for stat, columns in COMBO_COMPONENTS.items():
        frame[stat] = frame.loc[:, list(columns)].sum(axis=1)
    return frame


def add_rolling_averages(logs: pd.DataFrame) -> pd.DataFrame:
    """Add L5, L10, L20, and season means that exclude the current game.

    The frame is sorted by player and game_date before `.shift(1)`. The current
    game's box score therefore cannot enter its own rolling or season average.
    """
    frame = add_combo_stats(logs)
    _require_columns(frame, ["player", "game_date"])
    frame["game_date"] = pd.to_datetime(frame["game_date"])
    sort_columns = ["player", "game_date"]
    if "game_id" in frame.columns:
        sort_columns.append("game_id")
    frame = frame.sort_values(sort_columns, kind="mergesort")

    feature_columns = _rolling_column_names()
    if frame.empty:
        return _with_empty_features(frame, feature_columns)

    pieces: list[pd.DataFrame] = []
    for _, group in frame.groupby("player", sort=False):
        group = group.copy()
        for stat in COMBO_COMPONENTS:
            prior = group[stat].shift(1)
            for label, window in ROLLING_WINDOWS.items():
                group[f"{stat}_{label}"] = prior.rolling(window, min_periods=1).mean()
            group[f"{stat}_season"] = prior.expanding(min_periods=1).mean()
        pieces.append(group)
    return pd.concat(pieces, ignore_index=True)


def select_player_games(
    logs: pd.DataFrame,
    player: str,
    stat: str,
    last_n: int | None = None,
    is_home: bool | None = None,
    exclude_blowouts: bool = False,
    without_player: str | None = None,
) -> pd.DataFrame:
    """Return one player's games after the chart filters, oldest first.

    Situational filters run first. `last_n` then keeps the most recent matching
    games. `exclude_blowouts` drops games with absolute margin greater than 15.
    `without_player` keeps games whose `teammates_out` list names that teammate.
    The requested stat is added as a column so charts and hit rates share a sample.
    """
    stat_key = stat.upper()
    if stat_key not in COMBO_COMPONENTS:
        known = ", ".join(COMBO_COMPONENTS)
        raise ValueError(f"unknown stat {stat!r}; expected one of {known}")
    if last_n is not None and last_n <= 0:
        raise ValueError("last_n must be a positive integer")

    _require_columns(logs, ["player", "game_date", *RAW_STAT_COLUMNS])
    frame = logs.loc[logs["player"] == player].copy()
    if is_home is not None:
        _require_columns(frame, ["is_home"])
        home_flags = frame["is_home"].astype(bool)
        frame = frame.loc[home_flags == is_home]
    if exclude_blowouts:
        _require_columns(frame, ["margin"])
        frame = frame.loc[frame["margin"].abs() <= BLOWOUT_MARGIN]
    if without_player is not None and without_player.strip():
        _require_columns(frame, ["teammates_out"])
        absent = frame["teammates_out"].map(lambda value: _teammate_is_out(value, without_player))
        frame = frame.loc[absent]

    sort_columns = ["game_date"]
    if "game_id" in frame.columns:
        sort_columns.append("game_id")
    frame = frame.sort_values(sort_columns, kind="mergesort")
    if last_n is not None:
        frame = frame.tail(last_n)
    frame = add_combo_stats(frame)
    return frame.reset_index(drop=True)


def compute_hit_rate(
    logs: pd.DataFrame,
    player: str,
    stat: str,
    line: float,
    last_n: int | None = None,
    is_home: bool | None = None,
    exclude_blowouts: bool = False,
    without_player: str | None = None,
) -> HitRateResult:
    """Return the share of games where `stat` is greater than or equal to `line`."""
    stat_key = stat.upper()
    frame = select_player_games(
        logs,
        player,
        stat_key,
        last_n=last_n,
        is_home=is_home,
        exclude_blowouts=exclude_blowouts,
        without_player=without_player,
    )
    if frame.empty:
        return HitRateResult(player, stat_key, float(line), 0, 0, 0.0)

    values = frame[stat_key]
    values = values.loc[values.notna()]
    games = int(values.shape[0])
    hits = int((values >= line).sum()) if games else 0
    hit_rate = hits / games if games else 0.0
    return HitRateResult(player, stat_key, float(line), games, hits, hit_rate)


def _rolling_column_names() -> list[str]:
    names: list[str] = []
    for stat in COMBO_COMPONENTS:
        names.extend(f"{stat}_{label}" for label in ROLLING_WINDOWS)
        names.append(f"{stat}_season")
    return names


def _with_empty_features(frame: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    for column in columns:
        frame[column] = pd.Series(dtype="float64")
    return frame.reset_index(drop=True)


def _teammate_is_out(value: object, missing_player: str) -> bool:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return False
    target = missing_player.strip().casefold()
    if not target:
        return False
    names = {part.strip().casefold() for part in str(value).split(",") if part.strip()}
    return target in names


def _require_columns(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
