# Monte Carlo Quant Probability Lab

Four classic probability problems from quantitative-finance interviews,
each solved **two ways**: an exact analytic answer, and a Monte Carlo
simulation that is checked against it. Every simulation reports a
standard error, so "the simulation agrees with the theory" is always a
measured statement (a z-score), never an eyeball.

I built this to learn the probability that quant screens actually
test — expectation, Bayes, random walks, martingale intuition, and
risk-neutral pricing — by implementing each idea and verifying it
numerically. [LEARN.md](LEARN.md) explains the mathematics behind
every module from scratch, including likely interview questions with
model answers.

## Results (seed 42, reproducible via `scripts/run_all.py`)

| Quantity | Analytic | Simulated ± SE |
|---|---|---|
| European call price, 1,000,000 paths | 10.4506 | 10.4532 ± 0.0147 |
| Call price with antithetic variates | 10.4506 | 10.4565 ± 0.0104 |
| Gambler's ruin win prob, fair coin (start 3 → target 5) | 0.6000 | 0.5993 ± 0.0022 |
| Ruin expected duration, fair | 6.000 | 6.043 ± 0.021 |
| Ruin win prob, biased coin p = 0.55 | 0.7141 | 0.7133 ± 0.0020 |
| Ruin expected duration, p = 0.55 | 5.706 | 5.720 ± 0.021 |
| E[waiting time for HH] | 6.000 | 6.005 ± 0.021 |
| E[waiting time for HT] | 4.000 | 4.000 ± 0.009 |
| E[waiting time for HTH] | 10.000 | 9.982 ± 0.034 |
| P(disease \| positive test), 2M simulated people | 0.1667 (1/6) | 0.1655 ± 0.0011 |

Every simulated value lies within ~2 standard errors of its analytic
counterpart. The test suite asserts agreement within 5 standard
errors, plus exact checks of the closed forms themselves.

## Figures

Monte Carlo pricing error falls like 1/√N (log-log slope −0.49,
fitted), tracking the theoretical standard-error line:

![Black-Scholes convergence](figures/black_scholes_convergence.png)

Gambler's ruin: simulated win rates (points, ±2 SE) sit on the
analytic curves for fair and biased coins:

![Gambler's ruin curves](figures/gamblers_ruin_curve.png)

Two more figures (pattern waiting-time histograms, Bayes posterior
vs prevalence) are in [figures/](figures/).

## Modules

| Module | Question it answers | Analytic tool |
|---|---|---|
| `mcquant/black_scholes.py` | What is a European call worth, and how fast does Monte Carlo converge to it? | Black-Scholes formula; MC under geometric Brownian motion; antithetic variates |
| `mcquant/gamblers_ruin.py` | Starting at $3 betting $1/flip, how likely am I to reach $5 before $0 — and how long does it take? | First-step analysis; closed forms for fair and biased coins |
| `mcquant/pattern_waiting.py` | Why does HH take 6 flips on average but HT only 4? | State equations; autocorrelation (border) formula for any pattern |
| `mcquant/bayes.py` | A 99%-sensitive test with 5% false alarms comes back positive — how likely is the disease? | Bayes' theorem; base-rate analysis |

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/run_all.py     # analytic vs simulated results table
python scripts/make_plots.py  # regenerate figures/
pytest                        # 23 tests: closed forms + seeded simulations
```

Requires Python ≥ 3.10. Dependencies: NumPy, matplotlib, pytest
(Black-Scholes uses `math.erf`, so no scipy).

## Repo layout

```
mcquant/            the four modules (analytic + simulation pairs)
tests/              pytest suite; simulations use fixed seeds and
                    standard-error tolerances
scripts/run_all.py  prints the results table above
scripts/make_plots.py  generates figures/
figures/            committed plots
LEARN.md            the probability, explained from scratch,
                    plus interview Q&A
```

## Testing approach

Simulations are tested the way a quant would test a pricer: pin the
closed form to known values first (e.g. the textbook Black-Scholes
price 10.4506 for S=K=100, r=5%, σ=20%, T=1), check qualitative
behaviour (limits, monotonicity), then require the seeded Monte Carlo
estimate to fall within 5 standard errors of the exact answer. The
convergence test fits the log-log slope of standard error vs paths
and requires ≈ −1/2, rather than trusting a single endpoint.

## Scope and limitations

Educational project. The option pricer implements the textbook
Black-Scholes assumptions (constant volatility and rates, no
dividends, frictionless continuous trading) and European exercise
only; it is a learning and verification tool, not production pricing
code. All simulation results are reproducible from the fixed seeds
in `scripts/run_all.py` and the tests.
