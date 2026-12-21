"""Bayes' theorem and the base-rate fallacy.

A disease affects 1% of a population. A test detects it with 99%
probability when present (sensitivity) and false-alarms 5% of the
time when absent (false-positive rate). You test positive. What is
the probability you actually have the disease?

The tempting answer is "about 99%". The correct answer is 1/6:

    P(D | +) = P(+ | D) P(D) / [P(+ | D) P(D) + P(+ | not D) P(not D)]
             = (0.99 * 0.01) / (0.99 * 0.01 + 0.05 * 0.99)
             = 0.0099 / 0.0594
             = 1/6  ≈ 16.7%

The intuition: false positives come from the 99% of people without
the disease, so even a small false-positive rate produces five false
alarms for every true positive. The prior (base rate) dominates.
This is the single most-tested Bayes idea in quant interviews, and
the simulation below makes it tangible: simulate two million people
and count.
"""

from __future__ import annotations

import math

import numpy as np


def posterior_probability(
    prevalence: float,
    sensitivity: float,
    false_positive_rate: float,
) -> float:
    """P(disease | positive test) by Bayes' theorem.

    prevalence : P(D), the base rate.
    sensitivity : P(+ | D), true-positive rate.
    false_positive_rate : P(+ | not D).
    """
    true_positives = sensitivity * prevalence
    false_positives = false_positive_rate * (1.0 - prevalence)
    return true_positives / (true_positives + false_positives)


def simulate_posterior(
    prevalence: float,
    sensitivity: float,
    false_positive_rate: float,
    n_people: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Estimate P(D | +) by simulating ``n_people`` test-takers.

    Each person is diseased with probability ``prevalence``; the test
    is positive with probability ``sensitivity`` if diseased and
    ``false_positive_rate`` otherwise. The estimate is the fraction
    of positive testers who are actually diseased. Its standard error
    uses the number of positive tests (the effective sample size),
    not the total number of people.
    """
    diseased = rng.random(n_people) < prevalence
    draws = rng.random(n_people)
    positive = np.where(diseased, draws < sensitivity, draws < false_positive_rate)

    n_positive = int(positive.sum())
    estimate = float((diseased & positive).sum()) / n_positive
    standard_error = math.sqrt(estimate * (1.0 - estimate) / n_positive)
    return {
        "estimate": estimate,
        "standard_error": standard_error,
        "n_positive": float(n_positive),
    }
