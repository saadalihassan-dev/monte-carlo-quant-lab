"""Tests for gambler's ruin: closed forms vs simulation."""

import numpy as np

from mcquant.gamblers_ruin import (
    ruin_expected_duration,
    ruin_win_probability,
    simulate_ruin,
)


def test_fair_coin_win_probability():
    # Fair coin: P(win) = start / target.
    assert ruin_win_probability(3, 5, p=0.5) == 0.6
    assert ruin_win_probability(1, 2, p=0.5) == 0.5
    assert ruin_win_probability(9, 10, p=0.5) == 0.9


def test_biased_coin_win_probability():
    # p = 0.55: (1 - (9/11)^3) / (1 - (9/11)^5) = 0.7141...
    assert abs(ruin_win_probability(3, 5, p=0.55) - 0.7141) < 1e-3
    # A favourable coin helps, an unfavourable one hurts.
    assert ruin_win_probability(3, 5, p=0.55) > ruin_win_probability(3, 5, p=0.5)
    assert ruin_win_probability(3, 5, p=0.45) < ruin_win_probability(3, 5, p=0.5)


def test_win_probability_boundaries():
    assert ruin_win_probability(0, 5, p=0.55) == 0.0
    assert ruin_win_probability(5, 5, p=0.55) == 1.0


def test_expected_duration_closed_forms():
    # Fair coin: E[T] = start * (target - start) = 3 * 2 = 6.
    assert ruin_expected_duration(3, 5, p=0.5) == 6.0
    # Biased toward the target: absorption comes a little faster.
    biased = ruin_expected_duration(3, 5, p=0.55)
    assert 5.0 < biased < 6.0


def test_simulation_matches_fair_coin():
    rng = np.random.default_rng(42)
    result = simulate_ruin(3, 5, p=0.5, n_walks=50_000, rng=rng)
    assert abs(result["win_rate"] - 0.6) < 5 * result["win_se"]
    assert abs(result["mean_duration"] - 6.0) < 5 * result["duration_se"]


def test_simulation_matches_biased_coin():
    rng = np.random.default_rng(42)
    result = simulate_ruin(3, 5, p=0.55, n_walks=50_000, rng=rng)
    exact_p = ruin_win_probability(3, 5, p=0.55)
    exact_t = ruin_expected_duration(3, 5, p=0.55)
    assert abs(result["win_rate"] - exact_p) < 5 * result["win_se"]
    assert abs(result["mean_duration"] - exact_t) < 5 * result["duration_se"]
