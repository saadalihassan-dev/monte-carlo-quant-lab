"""Tests for pattern waiting times: autocorrelation formula vs simulation."""

import numpy as np
import pytest

from mcquant.pattern_waiting import expected_waiting_time, simulate_waiting_times


def test_headline_patterns():
    # The interview classic: HH takes 6 flips on average, HT takes 4,
    # even though both have probability 1/4 per pair of flips.
    assert expected_waiting_time("HH") == 6.0
    assert expected_waiting_time("HT") == 4.0


def test_longer_patterns():
    assert expected_waiting_time("H") == 2.0  # geometric with p = 1/2
    assert expected_waiting_time("HHH") == 14.0  # borders H, HH, HHH: 2 + 4 + 8
    assert expected_waiting_time("HTH") == 10.0  # borders H, HTH: 2 + 8
    assert expected_waiting_time("THT") == 10.0  # borders T, THT: 2 + 8
    assert expected_waiting_time("HTT") == 8.0  # only itself: 8


def test_biased_coin():
    # Single H with p = 0.3: geometric mean 1/p.
    assert abs(expected_waiting_time("H", p_heads=0.3) - 1 / 0.3) < 1e-12
    # HH with p = 0.3: borders H and HH give 1/p + 1/p^2.
    assert abs(expected_waiting_time("HH", p_heads=0.3) - (1 / 0.3 + 1 / 0.09)) < 1e-9


def test_invalid_pattern_rejected():
    with pytest.raises(ValueError):
        expected_waiting_time("HX")
    with pytest.raises(ValueError):
        expected_waiting_time("")


def test_simulation_matches_hh_and_ht():
    rng = np.random.default_rng(42)
    hh = simulate_waiting_times("HH", p_heads=0.5, n_trials=50_000, rng=rng)
    ht = simulate_waiting_times("HT", p_heads=0.5, n_trials=50_000, rng=rng)
    assert abs(hh["mean"] - 6.0) < 5 * hh["standard_error"]
    assert abs(ht["mean"] - 4.0) < 5 * ht["standard_error"]
    # The whole point of the exercise: HH really is slower.
    assert hh["mean"] > ht["mean"]


def test_simulation_matches_longer_pattern():
    rng = np.random.default_rng(7)
    result = simulate_waiting_times("HTH", p_heads=0.5, n_trials=50_000, rng=rng)
    assert abs(result["mean"] - 10.0) < 5 * result["standard_error"]
