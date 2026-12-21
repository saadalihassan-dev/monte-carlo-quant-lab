"""Tests for the Bayes base-rate module."""

import numpy as np

from mcquant.bayes import posterior_probability, simulate_posterior

# The headline scenario: 1% prevalence, 99% sensitivity, 5% false alarms.
PREVALENCE, SENSITIVITY, FPR = 0.01, 0.99, 0.05


def test_posterior_is_one_sixth():
    # (0.99 * 0.01) / (0.99 * 0.01 + 0.05 * 0.99) = 0.0099 / 0.0594 = 1/6.
    posterior = posterior_probability(PREVALENCE, SENSITIVITY, FPR)
    assert abs(posterior - 1 / 6) < 1e-12


def test_posterior_other_base_rates():
    # Common disease: the same test is now trustworthy.
    # (0.99 * 0.5) / (0.99 * 0.5 + 0.05 * 0.5) = 0.99 / 1.04 ≈ 0.9519.
    assert abs(posterior_probability(0.5, SENSITIVITY, FPR) - 0.99 / 1.04) < 1e-12
    # Rarer disease: posterior collapses toward zero.
    rare = posterior_probability(0.001, SENSITIVITY, FPR)
    assert rare < 0.02
    # Posterior increases with prevalence.
    assert (
        posterior_probability(0.001, SENSITIVITY, FPR)
        < posterior_probability(0.01, SENSITIVITY, FPR)
        < posterior_probability(0.1, SENSITIVITY, FPR)
    )


def test_perfect_test_gives_certainty():
    # No false positives: a positive result settles it.
    assert posterior_probability(0.01, 0.99, 0.0) == 1.0


def test_simulation_matches_bayes():
    rng = np.random.default_rng(42)
    result = simulate_posterior(
        PREVALENCE, SENSITIVITY, FPR, n_people=2_000_000, rng=rng
    )
    assert abs(result["estimate"] - 1 / 6) < 5 * result["standard_error"]
    # Sanity: about 5.94% of two million people test positive.
    assert abs(result["n_positive"] / 2_000_000 - 0.0594) < 0.002
