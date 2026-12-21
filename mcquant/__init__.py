"""Monte Carlo quant probability lab.

Four classic probability problems from quantitative-finance interviews,
each solved two ways: an exact analytic answer, and a Monte Carlo
simulation that is checked against it.

Modules
-------
black_scholes    European call pricing: Monte Carlo vs the Black-Scholes formula
gamblers_ruin    Random-walk absorption probabilities vs closed forms
pattern_waiting  Expected waiting time for coin patterns (HH vs HT and beyond)
bayes            Bayes' theorem and the base-rate fallacy, simulated

Every simulation returns a standard error alongside its estimate, so
"close to the analytic answer" is always a measured statement, not a
vibe. See LEARN.md for the probability behind each module.
"""

__all__ = ["black_scholes", "gamblers_ruin", "pattern_waiting", "bayes"]
