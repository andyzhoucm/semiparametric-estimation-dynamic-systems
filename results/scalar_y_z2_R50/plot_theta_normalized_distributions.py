#!/usr/bin/env python3
"""Plot truth-centered, sample-SD-normalized theta estimates for four N values."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde, norm


HERE = Path(__file__).resolve().parent
INPUT = HERE / "individual_estimates.csv"
OUTPUT = HERE / "theta_normalized_distributions_4N.png"
SAMPLE_SIZES = (2000, 5000, 7000, 10000)
THETA0 = 2.0
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")


def main() -> None:
    estimates = pd.read_csv(INPUT)
    grid = np.linspace(-4.0, 4.0, 801)

    fig, ax = plt.subplots(figsize=(8.4, 5.2), constrained_layout=True)
    ax.plot(
        grid,
        norm.pdf(grid),
        color="black",
        linestyle="--",
        linewidth=2.0,
        label=r"$N(0,1)$ reference",
        zorder=1,
    )

    for n, color in zip(SAMPLE_SIZES, COLORS):
        theta = estimates.loc[estimates["N"] == n, "theta"].to_numpy(dtype=float)
        if theta.size != 50:
            raise ValueError(f"Expected 50 estimates for N={n}, found {theta.size}.")
        sample_sd = theta.std(ddof=1)
        if not np.isfinite(sample_sd) or sample_sd <= 0:
            raise ValueError(f"Invalid sample standard deviation for N={n}: {sample_sd}.")
        z = (theta - THETA0) / sample_sd
        density = gaussian_kde(z)(grid)
        ax.plot(
            grid,
            density,
            color=color,
            linewidth=2.2,
            label=fr"$N={n:,}$",
            zorder=2,
        )

    ax.set(
        xlabel=r"$(\widehat{\theta}-\theta_0)/s_N$",
        ylabel="Density",
        title=r"Truth-centered normalized estimates ($R=50$ per sample size)",
        xlim=(-4, 4),
        ylim=(0, None),
    )
    ax.grid(alpha=0.2, linewidth=0.7)
    ax.legend(frameon=False, ncol=2)
    fig.savefig(OUTPUT, dpi=300, bbox_inches="tight")
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
