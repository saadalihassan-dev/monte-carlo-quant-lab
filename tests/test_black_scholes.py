"""Tests for the Black-Scholes / Monte Carlo pricing module.

Strategy: pin the closed form to a known textbook value, check its
qualitative behaviour (limits, monotonicity), then verify the Monte
Carlo estimator lands within a few standard errors of the exact
price. All simulations use fixed seeds, so these tests are
deterministic.
"""

import math

import numpy as np

from mcquant.black_scholes import (
    black_scholes_call,
    convergence_study,
    mc_call_price,
    norm_cdf,
)

# Standard textbook parameters used across this file.
S0, K, R, SIGMA, T = 100.0, 100.0, 0.05, 0.20, 1.0


def test_norm_cdf_reference_values():
    assert norm_cdf(0.0) == 0.5
    assert abs(norm_cdf(1.0) - 0.8413447461) < 1e-9
    assert abs(norm_cdf(-1.96) - 0.0249978951) < 1e-9


def test_black_scholes_textbook_value():
    # S=K=100, r=5%, sigma=20%, T=1 is the canonical example:
    # d1 = 0.35, d2 = 0.15, price = 10.4506...
    price = black_scholes_call(S0, K, R, SIGMA, T)
    assert abs(price - 10.4506) < 1e-3


def test_black_scholes_at_expiry_is_payoff():
    assert black_scholes_call(120.0, K, R, SIGMA, 0.0) == 20.0
    assert black_scholes_call(80.0, K, R, SIGMA, 0.0) == 0.0


def test_black_scholes_increases_with_volatility_and_spot():
    base = black_scholes_call(S0, K, R, SIGMA, T)
    assert black_scholes_call(S0, K, R, 0.40, T) > base  # vega > 0
    assert black_scholes_call(110.0, K, R, SIGMA, T) > base  # delta > 0
    assert black_scholes_call(S0, 110.0, R, SIGMA, T) < base  # higher strike, cheaper


def test_mc_price_matches_black_scholes():
    exact = black_scholes_call(S0, K, R, SIGMA, T)
    rng = np.random.default_rng(42)
    price, se = mc_call_price(S0, K, R, SIGMA, T, n_paths=1_000_000, rng=rng)
    # 5 standard errors is a ~1-in-1.7-million interval under the CLT;
    # with a fixed seed this is a deterministic check, not a coin flip.
    assert abs(price - exact) < 5 * se
    assert abs(price - exact) < 0.05  # and small in absolute terms


def test_antithetic_reduces_standard_error():
    rng_plain = np.random.default_rng(42)
    _, se_plain = mc_call_price(S0, K, R, SIGMA, T, n_paths=200_000, rng=rng_plain)
    rng_anti = np.random.default_rng(42)
    price_anti, se_anti = mc_call_price(
        S0, K, R, SIGMA, T, n_paths=200_000, rng=rng_anti, antithetic=True
    )
    exact = black_scholes_call(S0, K, R, SIGMA, T)
    assert se_anti < se_plain
    assert abs(price_anti - exact) < 5 * se_anti


def test_convergence_error_shrinks_like_inverse_sqrt_n():
    study = convergence_study(S0, K, R, SIGMA, T, max_paths=1_000_000, seed=42)
    paths, ses, errors = study["paths"], study["standard_errors"], study["errors"]

    # The standard error should fall like 1/sqrt(N), i.e. slope -1/2
    # on a log-log plot. Fit that slope over checkpoints with
    # N >= 1000: at smaller N the payoff-variance estimate itself is
    # noisy (the payoff distribution is skewed), which would distort
    # a naive endpoint-to-endpoint ratio.
    mask = paths >= 1000
    slope, _ = np.polyfit(np.log10(paths[mask]), np.log10(ses[mask]), 1)
    assert -0.6 < slope < -0.4

    # Quadrupling paths should about halve the standard error:
    # compare N ~ 10^4 against N = 10^6 (theoretical ratio 10).
    mid = int(np.argmin(np.abs(paths - 1e4)))
    ratio = ses[mid] / ses[-1]
    assert 7.0 < ratio < 14.0

    # Final estimate within 5 standard errors of the exact price, and
    # a smaller absolute error than the earliest checkpoint.
    assert errors[-1] < 5 * ses[-1]
    assert errors[-1] < errors[0]
