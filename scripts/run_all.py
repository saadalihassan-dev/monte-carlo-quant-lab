"""Print the headline analytic-vs-simulated results for every module.

Run from the repo root:

    python scripts/run_all.py

All simulations use seed 42, so the output is reproducible -- the
numbers in README.md come from this script.
"""

import sys
from pathlib import Path

# Make `import mcquant` work when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from mcquant.bayes import posterior_probability, simulate_posterior
from mcquant.black_scholes import black_scholes_call, mc_call_price
from mcquant.gamblers_ruin import (
    ruin_expected_duration,
    ruin_win_probability,
    simulate_ruin,
)
from mcquant.pattern_waiting import expected_waiting_time, simulate_waiting_times

SEED = 42


def row(label: str, analytic: float, estimate: float, se: float, fmt: str = ".4f") -> None:
    z = abs(estimate - analytic) / se if se > 0 else 0.0
    print(
        f"{label:<46} analytic {analytic:{fmt}}   "
        f"simulated {estimate:{fmt}} +/- {se:{fmt}}   (|z| = {z:.2f})"
    )


def main() -> None:
    print("Monte Carlo quant lab -- analytic vs simulated (seed 42)\n")

    # 1. European call: Black-Scholes vs Monte Carlo.
    S0, K, r, sigma, T = 100.0, 100.0, 0.05, 0.20, 1.0
    exact = black_scholes_call(S0, K, r, sigma, T)
    rng = np.random.default_rng(SEED)
    price, se = mc_call_price(S0, K, r, sigma, T, n_paths=1_000_000, rng=rng)
    row("Call price, 1,000,000 paths", exact, price, se)

    rng = np.random.default_rng(SEED)
    price_a, se_a = mc_call_price(
        S0, K, r, sigma, T, n_paths=1_000_000, rng=rng, antithetic=True
    )
    row("Call price, antithetic variates", exact, price_a, se_a)

    # 2. Gambler's ruin, start 3 target 5.
    for p, label in [(0.5, "fair"), (0.55, "biased p=0.55")]:
        rng = np.random.default_rng(SEED)
        result = simulate_ruin(3, 5, p=p, n_walks=50_000, rng=rng)
        row(
            f"Ruin win prob, {label} (3 -> 5)",
            ruin_win_probability(3, 5, p),
            result["win_rate"],
            result["win_se"],
        )
        row(
            f"Ruin expected duration, {label}",
            ruin_expected_duration(3, 5, p),
            result["mean_duration"],
            result["duration_se"],
            fmt=".3f",
        )

    # 3. Pattern waiting times.
    for pattern in ["HH", "HT", "HTH"]:
        rng = np.random.default_rng(SEED)
        result = simulate_waiting_times(pattern, 0.5, n_trials=50_000, rng=rng)
        row(
            f"E[waiting time for {pattern}]",
            expected_waiting_time(pattern),
            result["mean"],
            result["standard_error"],
            fmt=".3f",
        )

    # 4. Bayes base rate.
    rng = np.random.default_rng(SEED)
    result = simulate_posterior(0.01, 0.99, 0.05, n_people=2_000_000, rng=rng)
    row(
        "P(disease | positive), 2M people",
        posterior_probability(0.01, 0.99, 0.05),
        result["estimate"],
        result["standard_error"],
    )


if __name__ == "__main__":
    main()
