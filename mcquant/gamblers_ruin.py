"""Gambler's ruin: how likely is a random walk to hit the target?

A gambler starts with ``start`` dollars, bets $1 on each coin flip
(win with probability ``p``), and stops at ``target`` dollars (success)
or $0 (ruin). Two quantities have closed forms:

Win probability
    fair coin (p = 1/2):  P(win) = start / target
    biased coin:          P(win) = (1 - (q/p)^start) / (1 - (q/p)^target),
                          where q = 1 - p

Expected duration (number of flips until absorption)
    fair coin:  E[T] = start * (target - start)
    biased:     E[T] = (start - target * P(win)) / (q - p)

Both formulas come from first-step analysis: condition on the first
flip, write an equation for the unknown, and solve. LEARN.md derives
them; the martingale shortcut (for a fair coin your fortune is a
martingale, so E[final fortune] = start forces P(win) = start/target)
is in there too.

Headline case used throughout: start 3, target 5. Fair coin gives
P(win) = 3/5 = 0.6; a coin biased to p = 0.55 gives about 0.714 --
a 5-point edge in the coin buys 11 extra points of win probability.
"""

from __future__ import annotations

import math

import numpy as np


def ruin_win_probability(start: int, target: int, p: float = 0.5) -> float:
    """Exact probability of reaching ``target`` before 0.

    Derived by first-step analysis. Let f(i) be the win probability
    from fortune i. Then f(0) = 0, f(target) = 1, and conditioning on
    the first flip gives f(i) = p * f(i+1) + q * f(i-1). Solving that
    recurrence yields the formulas below.
    """
    if start <= 0:
        return 0.0
    if start >= target:
        return 1.0
    if p == 0.5:
        return start / target
    ratio = (1.0 - p) / p
    return (1.0 - ratio**start) / (1.0 - ratio**target)


def ruin_expected_duration(start: int, target: int, p: float = 0.5) -> float:
    """Exact expected number of flips until absorption at 0 or target.

    Same first-step trick: with g(i) the expected remaining flips,
    g(i) = 1 + p * g(i+1) + q * g(i-1), with g(0) = g(target) = 0.
    """
    if start <= 0 or start >= target:
        return 0.0
    if p == 0.5:
        return float(start * (target - start))
    q = 1.0 - p
    return (start - target * ruin_win_probability(start, target, p)) / (q - p)


def simulate_ruin(
    start: int,
    target: int,
    p: float,
    n_walks: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Simulate ``n_walks`` gamblers simultaneously, one flip per step.

    All walks advance in lockstep with NumPy boolean masks: at each
    step, every still-active walk flips once; walks that reach 0 or
    ``target`` drop out. Returns the empirical win rate and mean
    duration, each with its standard error (binomial SE for the win
    rate, sample SE for the duration).
    """
    positions = np.full(n_walks, start, dtype=int)
    steps = np.zeros(n_walks, dtype=int)
    active = np.ones(n_walks, dtype=bool)

    while active.any():
        idx = np.flatnonzero(active)
        draws = rng.random(len(idx))
        positions[idx] += np.where(draws < p, 1, -1)
        steps[idx] += 1
        active[idx] = (positions[idx] > 0) & (positions[idx] < target)

    wins = positions == target
    win_rate = float(wins.mean())
    win_se = math.sqrt(win_rate * (1.0 - win_rate) / n_walks)
    mean_duration = float(steps.mean())
    duration_se = float(steps.std(ddof=1)) / math.sqrt(n_walks)
    return {
        "win_rate": win_rate,
        "win_se": win_se,
        "mean_duration": mean_duration,
        "duration_se": duration_se,
    }
