"""Pattern waiting times: why HH takes longer than HT.

Flip a fair coin until a target pattern appears. Both HH and HT have
probability 1/4 on any given pair of flips, yet the expected waiting
times differ: E[HH] = 6 flips, E[HT] = 4 flips. This is a favourite
quant-interview question because the naive answer ("both are 4") is
wrong, and the reason -- self-overlap -- is easy to explain once seen.

State-equation derivation (fair coin)
-------------------------------------
Track the longest suffix of the flips so far that is a prefix of the
pattern. For HH there are two states: state 0 (no pending H) and
state 1 (last flip was H). Let E0, E1 be the expected remaining flips.

    E0 = 1 + (1/2) E1 + (1/2) E0    (from 0: H moves to state 1, T stays)
    E1 = 1 + (1/2) * 0 + (1/2) E0   (from 1: H finishes, T resets to 0)

Solving: E0 = 2 + E1 and E1 = 1 + E0 / 2, so E0 = 6.

For HT the second equation changes: from state 1, another H keeps you
in state 1 instead of resetting you:

    E0 = 1 + (1/2) E1 + (1/2) E0
    E1 = 1 + (1/2) E1 + (1/2) * 0

so E1 = 2 and E0 = 4. The difference: HH "wastes" progress when a
tail follows a head, because the pattern's prefix H is also its
suffix. HT has no such overlap.

General formula
---------------
For any pattern, the expected waiting time is

    E = sum over k of 1 / P(first k symbols),

summed over every k where the pattern's prefix of length k equals its
suffix of length k (its "borders", including the full pattern). HH has
borders "H" and "HH": 1/(1/2) + 1/(1/4) = 2 + 4 = 6. HT has only
itself: 1/(1/4) = 4. This is the autocorrelation formula; LEARN.md
shows where it comes from (a martingale argument).
"""

from __future__ import annotations

import math

import numpy as np


def _prefix_probability(prefix: str, p_heads: float) -> float:
    """Probability that the next len(prefix) flips equal ``prefix``."""
    prob = 1.0
    for symbol in prefix:
        prob *= p_heads if symbol == "H" else (1.0 - p_heads)
    return prob


def expected_waiting_time(pattern: str, p_heads: float = 0.5) -> float:
    """Exact expected flips until ``pattern`` first appears.

    Implements the autocorrelation formula described in the module
    docstring: sum 1 / P(prefix) over every border of the pattern
    (every k where the length-k prefix equals the length-k suffix).
    """
    pattern = pattern.upper()
    if not pattern or any(c not in "HT" for c in pattern):
        raise ValueError("pattern must be a non-empty string of 'H' and 'T'")
    total = 0.0
    m = len(pattern)
    for k in range(1, m + 1):
        if pattern[:k] == pattern[m - k :]:
            total += 1.0 / _prefix_probability(pattern[:k], p_heads)
    return total


def simulate_waiting_times(
    pattern: str,
    p_heads: float,
    n_trials: int,
    rng: np.random.Generator,
    max_flips: int = 300,
) -> dict[str, object]:
    """Simulate waiting times for ``pattern`` across ``n_trials`` runs.

    Generates a (n_trials x max_flips) matrix of flips and finds the
    first position where the pattern occurs, using sliding-window
    boolean matching. With max_flips = 300 the chance a trial has not
    seen the pattern is astronomically small for the patterns here
    (the waiting-time tail decays geometrically); the function raises
    if that ever happens rather than silently dropping trials.

    Returns the sample mean, its standard error, and the raw waiting
    times (used for the histogram in figures/).
    """
    pattern = pattern.upper()
    m = len(pattern)
    flips = rng.random((n_trials, max_flips)) < p_heads  # True = heads
    target = np.array([c == "H" for c in pattern])

    # hits[i, j] is True when flips[i, j:j+m] equals the pattern.
    hits = np.ones((n_trials, max_flips - m + 1), dtype=bool)
    for j in range(m):
        hits &= flips[:, j : j + max_flips - m + 1] == target[j]

    if not hits.any(axis=1).all():
        raise RuntimeError(
            f"some trials never saw {pattern!r} in {max_flips} flips; "
            "increase max_flips"
        )

    # argmax finds the first True; the pattern completes m-1 flips
    # after it starts, so the waiting time is start_index + m.
    waiting = np.argmax(hits, axis=1) + m
    mean = float(waiting.mean())
    standard_error = float(waiting.std(ddof=1)) / math.sqrt(n_trials)
    return {"mean": mean, "standard_error": standard_error, "waiting_times": waiting}
