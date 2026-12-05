"""Leakage checks for rolling averages and accuracy checks for hit-rate filters."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from etl import nba_features, soccer_features
from etl.nba_features import compute_hit_rate
from etl.seed_data import (
    PLAYERS,
    REFEREES,
    assert_soccer_fouls_recorded,
    build_nba_history,
    build_scheduled_matchups,
    build_soccer_history,
    validate_sample,
)
from etl.soccer_features import COUNTING_STATS

TODAY = date(2026, 12, 5)


def test_rolling_averages_use_shift_and_ignore_the_current_game() -> None:
    logs = _nba_window_logs()
    featured = nba_features.add_rolling_averages(logs.iloc[::-1].copy())
    player = featured.loc[featured["player"] == "Window Tester"].sort_values("game_date")
    values = list(range(1, 23))
    last = player.iloc[-1]
    prior = values[:-1]

    assert last["points"] == 22
    assert last["PTS_L5"] == pytest.approx(_mean(prior[-5:]))
    assert last["PTS_L10"] == pytest.approx(_mean(prior[-10:]))
    assert last["PTS_L20"] == pytest.approx(_mean(prior[-20:]))
    assert last["PTS_season"] == pytest.approx(_mean(prior))
    assert last["PRA_L5"] == pytest.approx(_mean(prior[-5:]))
    assert last["threes"] == 9
    assert last["3PM_L5"] == pytest.approx(0)
    assert last["3PM_L20"] == pytest.approx(0)
    assert last["3PM_season"] == pytest.approx(0)

    assert pd.isna(player.iloc[0]["PTS_L5"])
    assert pd.isna(player.iloc[0]["PTS_season"])
    assert player.iloc[1]["PTS_L5"] == pytest.approx(1)
    assert player.iloc[1]["PTS_L10"] == pytest.approx(1)

    other_season = featured.loc[featured["player"] == "Other Player", "PTS_season"]
    assert other_season.dropna().eq(100).all()
    assert last["PTS_season"] == pytest.approx(_mean(prior))


def test_hit_rate_last_n_keeps_the_most_recent_games() -> None:
    logs = _hit_rate_logs()
    result = compute_hit_rate(logs, "Luka Doncic", "PTS", 20, last_n=3)
    assert result.games == 3
    assert result.hits == 2
    assert result.hit_rate == pytest.approx(2 / 3)

    latest_home = compute_hit_rate(logs, "Luka Doncic", "PTS", 20, last_n=1, is_home=True)
    assert latest_home.games == 1
    assert latest_home.hits == 0


def test_hit_rate_home_filter() -> None:
    result = compute_hit_rate(_hit_rate_logs(), "Luka Doncic", "PTS", 20, is_home=True)
    assert result.games == 3
    assert result.hits == 1
    assert result.hit_rate == pytest.approx(1 / 3)


def test_hit_rate_excludes_blowout_wins_and_losses() -> None:
    result = compute_hit_rate(_hit_rate_logs(), "Luka Doncic", "PTS", 20, exclude_blowouts=True)
    assert result.games == 4
    assert result.hits == 2
    assert result.hit_rate == pytest.approx(0.5)

    boundary = compute_hit_rate(_margin_boundary_logs(), "Tester", "PTS", 1, exclude_blowouts=True)
    assert boundary.games == 2
    assert boundary.hits == 0


def test_hit_rate_without_player_matches_full_teammate_names() -> None:
    logs = _hit_rate_logs()
    missing = compute_hit_rate(logs, "Luka Doncic", "PTS", 20, without_player="kyrie irving")
    assert missing.games == 3
    assert missing.hits == 2
    assert missing.hit_rate == pytest.approx(2 / 3)

    partial = compute_hit_rate(logs, "Luka Doncic", "PTS", 20, without_player="Kyrie")
    assert partial.games == 0
    assert partial.hit_rate == 0


def test_hit_rate_filters_compose_before_last_n() -> None:
    logs = _hit_rate_logs()
    result = compute_hit_rate(
        logs,
        "Luka Doncic",
        "PTS",
        20,
        last_n=5,
        is_home=True,
        exclude_blowouts=True,
        without_player="Kyrie Irving",
    )
    assert result.games == 1
    assert result.hits == 0
    assert result.hit_rate == 0


def test_hit_rate_combo_stats_clear_on_the_sum() -> None:
    frame = pd.DataFrame(
        [
            {
                "player": "Nikola Jokic",
                "game_date": "2026-11-01",
                "points": 20,
                "rebounds": 10,
                "assists": 5,
                "threes": 4,
                "is_home": True,
                "margin": 6,
                "teammates_out": "",
            }
        ]
    )
    assert compute_hit_rate(frame, "Nikola Jokic", "PTS", 20).hits == 1
    assert compute_hit_rate(frame, "Nikola Jokic", "REB", 11).hits == 0
    assert compute_hit_rate(frame, "Nikola Jokic", "AST", 5).hits == 1
    assert compute_hit_rate(frame, "Nikola Jokic", "3PM", 4).hits == 1
    assert compute_hit_rate(frame, "Nikola Jokic", "PRA", 35).hits == 1
    assert compute_hit_rate(frame, "Nikola Jokic", "PRA", 35.5).hits == 0
    assert compute_hit_rate(frame, "Nikola Jokic", "PR", 30).hits == 1
    assert compute_hit_rate(frame, "Nikola Jokic", "PA", 25).hits == 1
    assert compute_hit_rate(frame, "Nikola Jokic", "RA", 15).hits == 1
    assert compute_hit_rate(frame, "Nobody", "PTS", 10).games == 0

    with pytest.raises(ValueError, match="unknown stat"):
        compute_hit_rate(frame, "Nikola Jokic", "STL", 1)
    with pytest.raises(ValueError, match="last_n"):
        compute_hit_rate(frame, "Nikola Jokic", "PTS", 10, last_n=0)


def test_foul_rolling_averages_are_leak_free() -> None:
    logs = _soccer_window_logs()
    featured = soccer_features.add_rolling_averages(logs.iloc[::-1].copy())
    arsenal = featured.loc[featured["team"] == "Arsenal"].sort_values("date")
    last = arsenal.iloc[-1]
    game_numbers = list(range(1, 13))
    prior_games = game_numbers[:-1]

    for stat in COUNTING_STATS:
        offset = COUNTING_STATS.index(stat) + 1
        prior_values = [game * offset for game in prior_games]
        assert last[stat] == pytest.approx(12 * offset)
        assert last[f"{stat}_L5"] == pytest.approx(_mean(prior_values[-5:]))
        assert last[f"{stat}_L10"] == pytest.approx(_mean(prior_values[-10:]))
        assert last[f"{stat}_against_L5"] == pytest.approx(float(offset))
        assert last[f"{stat}_against_L10"] == pytest.approx(float(offset))
        assert pd.isna(arsenal.iloc[0][f"{stat}_L5"])
        assert pd.isna(arsenal.iloc[0][f"{stat}_against_L10"])

    for side in ("fouls", "fouled", "fouls_against", "fouled_against"):
        assert f"{side}_L5" in featured.columns
        assert f"{side}_L10" in featured.columns

    assert last["shots_for_L5"] == pytest.approx(last["shots_L5"])
    assert last["shots_allowed_L5"] == pytest.approx(last["shots_against_L5"])
    assert last["fouls_committed_L5"] == pytest.approx(last["fouls_L5"])
    assert last["fouls_drawn_L5"] == pytest.approx(last["fouled_L5"])


def test_referee_foul_average_excludes_the_current_match() -> None:
    logs = _referee_logs()
    featured = soccer_features.add_rolling_averages(logs.iloc[::-1].copy())
    arsenal = featured.loc[featured["team"] == "Arsenal"].sort_values("date")

    assert pd.isna(arsenal.iloc[0]["referee_avg_total_fouls_L5"])
    assert arsenal.iloc[1]["referee_avg_total_fouls_L5"] == pytest.approx(10)
    assert arsenal.iloc[2]["referee_avg_total_fouls_L5"] == pytest.approx(15)
    assert arsenal.iloc[3]["referee_avg_total_fouls_L5"] == pytest.approx(20)
    assert arsenal.iloc[3]["referee_avg_total_fouls_L10"] == pytest.approx(20)
    chelsea = featured.loc[
        (featured["team"] == "Chelsea") & (featured["date"] == arsenal.iloc[3]["date"])
    ]
    assert chelsea.iloc[0]["referee_avg_total_fouls_L5"] == pytest.approx(20)

    other = featured.loc[featured["team"] == "Liverpool"]
    assert pd.isna(other.iloc[0]["referee_avg_total_fouls_L5"])


def test_soccer_pipeline_rejects_logs_without_fouls_or_fouled() -> None:
    base = _soccer_pair(date(2026, 11, 1), {stat: 1.0 for stat in COUNTING_STATS})
    for missing in ("fouls", "fouled"):
        broken = base.drop(columns=[missing])
        with pytest.raises(ValueError, match=rf"\b{missing}\b"):
            soccer_features.add_rolling_averages(broken)


def test_sample_covers_players_matches_and_fouls() -> None:
    rng = np.random.default_rng(42)
    player_logs, team_games = build_nba_history(rng, TODAY)
    matches = build_soccer_history(np.random.default_rng(42), TODAY)
    scheduled = build_scheduled_matchups(TODAY)

    assert player_logs["player"].nunique() == len(PLAYERS) == 15
    assert len(team_games) >= 40
    assert len(player_logs) >= 40
    assert player_logs["minutes"].between(22, 42).all()
    assert matches["fixture_id"].nunique() >= 60
    assert matches["fouls"].between(8, 18).all()
    assert matches["fouled"].notna().all()
    assert matches["referee"].isin(REFEREES).all()
    assert scheduled.loc[scheduled["sport"] == "soccer", "referee"].isin(REFEREES).all()
    assert set(pd.to_datetime(scheduled["game_date"]).dt.date) == {TODAY}
    assert pd.to_datetime(player_logs["game_date"]).dt.date.max() < TODAY
    assert pd.to_datetime(matches["date"]).dt.date.max() < TODAY
    assert_soccer_fouls_recorded(matches)

    shared_rng = np.random.default_rng(42)
    validate_sample(
        *build_nba_history(shared_rng, TODAY),
        build_soccer_history(shared_rng, TODAY),
        scheduled,
        TODAY,
    )


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values))


def _nba_window_logs() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    start = date(2026, 10, 21)
    for index, points in enumerate(range(1, 23)):
        rows.append(
            {
                "player": "Window Tester",
                "game_id": f"w-{index}",
                "game_date": start + timedelta(days=index),
                "points": float(points),
                "rebounds": 0.0,
                "assists": 0.0,
                "threes": 9.0 if index == 21 else 0.0,
            }
        )
    for index in range(22):
        rows.append(
            {
                "player": "Other Player",
                "game_id": f"o-{index}",
                "game_date": start + timedelta(days=index),
                "points": 100.0,
                "rebounds": 0.0,
                "assists": 0.0,
                "threes": 0.0,
            }
        )
    return pd.DataFrame(rows)


def _hit_rate_logs() -> pd.DataFrame:
    specs = [
        ("2026-11-01", 10, True, 4, ""),
        ("2026-11-03", 30, True, 20, ""),
        ("2026-11-05", 28, False, -4, "Kyrie Irving"),
        ("2026-11-07", 12, True, 3, "Kyrie Irving, P.J. Washington"),
        ("2026-11-09", 40, False, -22, ""),
        ("2026-11-11", 22, False, 8, "Kyrie Irving"),
    ]
    rows = []
    for game_date, points, is_home, margin, teammates_out in reversed(specs):
        rows.append(
            {
                "player": "Luka Doncic",
                "game_id": game_date,
                "game_date": game_date,
                "team": "DAL",
                "opponent": "NYK",
                "is_home": is_home,
                "points": float(points),
                "rebounds": 0.0,
                "assists": 0.0,
                "threes": 0.0,
                "margin": float(margin),
                "teammates_out": teammates_out,
            }
        )
    return pd.DataFrame(rows)


def _margin_boundary_logs() -> pd.DataFrame:
    rows = []
    for index, margin in enumerate((-16, -15, 15, 16)):
        rows.append(
            {
                "player": "Tester",
                "game_date": date(2026, 11, 1) + timedelta(days=index),
                "points": 30.0 if abs(margin) > 15 else 0.0,
                "rebounds": 0.0,
                "assists": 0.0,
                "threes": 0.0,
                "is_home": True,
                "margin": float(margin),
                "teammates_out": "",
            }
        )
    return pd.DataFrame(rows)


def _referee_logs() -> pd.DataFrame:
    """Four Oliver matches with totals 10, 20, 30, 40, plus one Taylor match on the last day."""
    rows: list[dict[str, object]] = []
    start = date(2026, 9, 1)
    totals = (10, 20, 30, 200)
    for index, total in enumerate(totals):
        match_day = start + timedelta(days=index)
        arsenal_fouls = 4 if index < 3 else 80
        chelsea_fouls = total - arsenal_fouls
        rows.extend(
            [
                {
                    "match_id": f"{match_day.isoformat()}-arsenal",
                    "date": match_day,
                    "team": "Arsenal",
                    "opponent": "Chelsea",
                    "is_home": True,
                    "referee": "Michael Oliver",
                    **_counting(goals=1, shots=10, fouls=arsenal_fouls, fouled=chelsea_fouls),
                },
                {
                    "match_id": f"{match_day.isoformat()}-chelsea",
                    "date": match_day,
                    "team": "Chelsea",
                    "opponent": "Arsenal",
                    "is_home": False,
                    "referee": "Michael Oliver",
                    **_counting(goals=1, shots=8, fouls=chelsea_fouls, fouled=arsenal_fouls),
                },
            ]
        )
    last_day = start + timedelta(days=3)
    rows.extend(
        [
            {
                "match_id": f"{last_day.isoformat()}-liverpool",
                "date": last_day,
                "team": "Liverpool",
                "opponent": "Newcastle",
                "is_home": True,
                "referee": "Anthony Taylor",
                **_counting(goals=2, shots=12, fouls=40, fouled=60),
            },
            {
                "match_id": f"{last_day.isoformat()}-newcastle",
                "date": last_day,
                "team": "Newcastle",
                "opponent": "Liverpool",
                "is_home": False,
                "referee": "Anthony Taylor",
                **_counting(goals=0, shots=7, fouls=60, fouled=40),
            },
        ]
    )
    return pd.DataFrame(rows)


def _counting(goals: float, shots: float, fouls: float, fouled: float) -> dict[str, float]:
    return {
        "goals": float(goals),
        "shots": float(shots),
        "fouls": float(fouls),
        "fouled": float(fouled),
        "shots_on_target": float(min(shots, 4)),
        "xg": 1.0,
    }


def _soccer_window_logs() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    start = date(2026, 8, 15)
    for game_number in range(1, 13):
        match_day = start + timedelta(days=game_number - 1)
        arsenal = {stat: float(game_number * (COUNTING_STATS.index(stat) + 1)) for stat in COUNTING_STATS}
        chelsea = {
            stat: (100.0 + COUNTING_STATS.index(stat) + 1)
            if game_number == 12
            else float(COUNTING_STATS.index(stat) + 1)
            for stat in COUNTING_STATS
        }
        rows.extend(_soccer_pair_stats(match_day, arsenal, chelsea))
    return pd.DataFrame(rows)


def _soccer_pair(match_day: date, stats: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame(_soccer_pair_stats(match_day, stats, stats))


def _soccer_pair_stats(
    match_day: date,
    arsenal: dict[str, float],
    chelsea: dict[str, float],
) -> list[dict[str, object]]:
    return [
        {
            "match_id": f"{match_day.isoformat()}-arsenal",
            "date": match_day,
            "team": "Arsenal",
            "opponent": "Chelsea",
            "is_home": True,
            **arsenal,
        },
        {
            "match_id": f"{match_day.isoformat()}-chelsea",
            "date": match_day,
            "team": "Chelsea",
            "opponent": "Arsenal",
            "is_home": False,
            **chelsea,
        },
    ]
