"""Generate the figures in figures/.

Run from the repo root:

    python scripts/make_plots.py

Figures
-------
black_scholes_convergence.png  MC error vs paths, log-log, with the
                               1/sqrt(N) standard-error line.
gamblers_ruin_curve.png        Win probability vs starting capital:
                               analytic curves + simulated points.
pattern_waiting_hist.png       Waiting-time histograms for HH vs HT.
bayes_base_rate.png            Posterior P(D|+) vs disease prevalence.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")  # headless: write files, never open a window
import matplotlib.pyplot as plt
import numpy as np

from mcquant.bayes import posterior_probability
from mcquant.black_scholes import convergence_study
from mcquant.gamblers_ruin import ruin_win_probability, simulate_ruin
from mcquant.pattern_waiting import simulate_waiting_times

FIGURES = Path(__file__).resolve().parent.parent / "figures"
SEED = 42


def plot_convergence() -> None:
    study = convergence_study(100.0, 100.0, 0.05, 0.20, 1.0, max_paths=1_000_000, seed=SEED)
    paths, errors, ses = study["paths"], study["errors"], study["standard_errors"]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(paths, errors, "o-", ms=3, lw=1, label="|MC estimate - Black-Scholes|")
    ax.loglog(paths, 2 * ses, "--", lw=1.2, label="2 x standard error (theory)")
    # Reference line with slope -1/2 through the last SE point.
    ref = 2 * ses[-1] * np.sqrt(paths[-1] / paths)
    ax.loglog(paths, ref, ":", color="gray", lw=1, label="slope -1/2 reference")
    ax.set_xlabel("number of paths N")
    ax.set_ylabel("absolute pricing error")
    ax.set_title("Monte Carlo call pricing converges like 1/sqrt(N)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "black_scholes_convergence.png", dpi=150)
    plt.close(fig)


def plot_ruin_curve() -> None:
    target = 10
    starts = np.arange(0, target + 1)
    fig, ax = plt.subplots(figsize=(7, 5))
    for p, style in [(0.5, "-"), (0.55, "-"), (0.45, "-")]:
        analytic = [ruin_win_probability(int(s), target, p) for s in starts]
        ax.plot(starts, analytic, style, label=f"analytic, p = {p}")
        # Simulated points for interior starts only (0 and target are trivial).
        sim_x, sim_y, sim_err = [], [], []
        for s in range(1, target):
            rng = np.random.default_rng(SEED)
            result = simulate_ruin(s, target, p=p, n_walks=20_000, rng=rng)
            sim_x.append(s)
            sim_y.append(result["win_rate"])
            sim_err.append(2 * result["win_se"])
        ax.errorbar(sim_x, sim_y, yerr=sim_err, fmt="o", ms=4, capsize=2,
                    label=f"simulated, p = {p}")
    ax.set_xlabel("starting capital")
    ax.set_ylabel("probability of reaching 10 before 0")
    ax.set_title("Gambler's ruin: analytic curves vs simulation (target 10)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "gamblers_ruin_curve.png", dpi=150)
    plt.close(fig)


def plot_pattern_hist() -> None:
    rng = np.random.default_rng(SEED)
    hh = simulate_waiting_times("HH", 0.5, n_trials=50_000, rng=rng)
    ht = simulate_waiting_times("HT", 0.5, n_trials=50_000, rng=rng)

    fig, ax = plt.subplots(figsize=(7, 5))
    bins = np.arange(1.5, 31.5, 1.0)
    ax.hist(hh["waiting_times"], bins=bins, alpha=0.55, density=True,
            label=f"HH (sim mean {hh['mean']:.2f}, analytic 6)")
    ax.hist(ht["waiting_times"], bins=bins, alpha=0.55, density=True,
            label=f"HT (sim mean {ht['mean']:.2f}, analytic 4)")
    ax.axvline(6, color="tab:blue", ls="--", lw=1)
    ax.axvline(4, color="tab:orange", ls="--", lw=1)
    ax.set_xlabel("flips until pattern first appears")
    ax.set_ylabel("density")
    ax.set_title("Waiting times: HH (mean 6) vs HT (mean 4)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "pattern_waiting_hist.png", dpi=150)
    plt.close(fig)


def plot_bayes() -> None:
    prevalence = np.logspace(-4, -0.3, 200)  # 0.01% to ~50%
    posterior = [posterior_probability(pv, 0.99, 0.05) for pv in prevalence]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.semilogx(prevalence * 100, posterior, lw=1.5,
                label="P(D | +), sensitivity 99%, FPR 5%")
    ax.plot([1.0], [1 / 6], "o", ms=7, label="prevalence 1% -> posterior 1/6")
    ax.annotate("1% prevalence:\nposterior = 1/6 ≈ 16.7%",
                xy=(1.0, 1 / 6), xytext=(3.0, 0.35),
                arrowprops={"arrowstyle": "->", "lw": 0.8})
    ax.set_xlabel("disease prevalence (%)")
    ax.set_ylabel("P(disease | positive test)")
    ax.set_title("The base rate dominates: posterior vs prevalence")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "bayes_base_rate.png", dpi=150)
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    plot_convergence()
    plot_ruin_curve()
    plot_pattern_hist()
    plot_bayes()
    print(f"Wrote 4 figures to {FIGURES}")


if __name__ == "__main__":
    main()
