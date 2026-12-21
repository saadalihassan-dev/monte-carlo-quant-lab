"""European call option pricing: Monte Carlo vs Black-Scholes.

The setup
---------
A European call option pays ``max(S_T - K, 0)`` at expiry: the stock
price ``S_T`` minus the strike ``K``, or nothing if that is negative.
Under the Black-Scholes model the stock follows geometric Brownian
motion, and the option's price today is the *discounted expected
payoff* under risk-neutral dynamics:

    S_T = S0 * exp((r - sigma^2 / 2) * T + sigma * sqrt(T) * Z),  Z ~ N(0, 1)
    price = exp(-r T) * E[max(S_T - K, 0)]

That expectation also has a closed form (the Black-Scholes formula),
which makes this the perfect Monte Carlo test case: simulate the
expectation, then check it against the exact answer and watch the
error shrink like ``1 / sqrt(N)`` as the number of paths ``N`` grows.

Why the drift is ``r`` and not the stock's real expected return is the
risk-neutral pricing idea; LEARN.md explains it from scratch.
"""

from __future__ import annotations

import math

import numpy as np


def norm_cdf(x: float) -> float:
    """Standard normal CDF, computed with ``math.erf``.

    Using ``erf`` keeps this module free of a scipy dependency:
    Phi(x) = 0.5 * (1 + erf(x / sqrt(2))).
    """
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def black_scholes_call(
    spot: float,
    strike: float,
    rate: float,
    volatility: float,
    expiry: float,
) -> float:
    """Exact Black-Scholes price of a European call option.

    Parameters
    ----------
    spot : current stock price S0.
    strike : strike price K.
    rate : continuously compounded risk-free rate r (e.g. 0.05 for 5%).
    volatility : annualised volatility sigma (e.g. 0.20 for 20%).
    expiry : time to expiry T in years.

    Formula
    -------
        d1 = [ln(S0 / K) + (r + sigma^2 / 2) T] / (sigma sqrt(T))
        d2 = d1 - sigma sqrt(T)
        C  = S0 * Phi(d1) - K * exp(-r T) * Phi(d2)

    Intuition: Phi(d2) is the risk-neutral probability the option
    finishes in the money; S0 * Phi(d1) is the expected stock value
    received in those states (see LEARN.md).
    """
    if expiry <= 0:
        # At expiry the option is worth its payoff, nothing more.
        return max(spot - strike, 0.0)
    d1 = (math.log(spot / strike) + (rate + 0.5 * volatility**2) * expiry) / (
        volatility * math.sqrt(expiry)
    )
    d2 = d1 - volatility * math.sqrt(expiry)
    return spot * norm_cdf(d1) - strike * math.exp(-rate * expiry) * norm_cdf(d2)


def _payoffs(
    spot: float,
    strike: float,
    rate: float,
    volatility: float,
    expiry: float,
    z: np.ndarray,
) -> np.ndarray:
    """Undiscounted call payoffs for standard-normal draws ``z``."""
    drift = (rate - 0.5 * volatility**2) * expiry
    diffusion = volatility * math.sqrt(expiry)
    terminal = spot * np.exp(drift + diffusion * z)
    return np.maximum(terminal - strike, 0.0)


def mc_call_price(
    spot: float,
    strike: float,
    rate: float,
    volatility: float,
    expiry: float,
    n_paths: int,
    rng: np.random.Generator,
    antithetic: bool = False,
) -> tuple[float, float]:
    """Monte Carlo call price with its standard error.

    Returns ``(price, standard_error)`` where the standard error is
    the standard deviation of the discounted payoffs divided by
    ``sqrt(n_paths)`` -- the typical size of the simulation's error.
    The exact price should lie within a few standard errors of the
    estimate; the tests assert exactly that.

    ``antithetic=True`` pairs every draw Z with -Z. The call payoff is
    an increasing function of Z, so the two payoffs in a pair are
    negatively correlated and their average has lower variance than
    two independent draws: the same accuracy for fewer paths. The
    standard error is then computed from the pair averages, which is
    the correct way to account for the pairing.
    """
    discount = math.exp(-rate * expiry)
    if antithetic:
        n_pairs = n_paths // 2
        z = rng.standard_normal(n_pairs)
        pair_average = 0.5 * (
            _payoffs(spot, strike, rate, volatility, expiry, z)
            + _payoffs(spot, strike, rate, volatility, expiry, -z)
        )
        samples = pair_average
    else:
        z = rng.standard_normal(n_paths)
        samples = _payoffs(spot, strike, rate, volatility, expiry, z)

    price = discount * float(samples.mean())
    standard_error = discount * float(samples.std(ddof=1)) / math.sqrt(len(samples))
    return price, standard_error


def convergence_study(
    spot: float,
    strike: float,
    rate: float,
    volatility: float,
    expiry: float,
    max_paths: int = 1_000_000,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Track the Monte Carlo error as paths accumulate.

    Simulates ``max_paths`` payoffs once, then reports the running
    estimate, its absolute error against Black-Scholes, and its
    standard error at log-spaced checkpoints. Because the standard
    error is proportional to ``1 / sqrt(N)``, both series should fall
    with slope -1/2 on a log-log plot (see figures/).
    """
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(max_paths)
    payoff = _payoffs(spot, strike, rate, volatility, expiry, z)
    discount = math.exp(-rate * expiry)
    exact = black_scholes_call(spot, strike, rate, volatility, expiry)

    # Running sums let us evaluate the estimate at any checkpoint N
    # without re-simulating: mean_N = cumsum / N, and the sample
    # variance comes from the cumulative sum of squares.
    cum_sum = np.cumsum(payoff)
    cum_sq = np.cumsum(payoff**2)

    checkpoints = np.unique(
        np.round(np.logspace(2, math.log10(max_paths), num=40)).astype(int)
    )
    estimates, errors, standard_errors = [], [], []
    for n in checkpoints:
        mean = cum_sum[n - 1] / n
        variance = (cum_sq[n - 1] - n * mean**2) / (n - 1)
        estimate = discount * mean
        estimates.append(estimate)
        errors.append(abs(estimate - exact))
        standard_errors.append(discount * math.sqrt(variance / n))

    return {
        "paths": checkpoints.astype(float),
        "estimates": np.array(estimates),
        "errors": np.array(errors),
        "standard_errors": np.array(standard_errors),
        "exact": np.array([exact]),
    }
