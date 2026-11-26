#!/usr/bin/env python
"""Create a manuscript-ready near/far scaling summary for an intersection run."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--p_log", type=float, default=4.0)
    parser.add_argument("--theory_slope", type=float, default=-2.0 / 3.0)
    return parser.parse_args()


def fit_slope(n: np.ndarray, error: np.ndarray, p_log: float) -> tuple[float, float]:
    x = np.log10(n)
    y = np.log10(error / np.log(n) ** p_log)
    return tuple(np.polyfit(x, y, 1))


def main() -> None:
    args = parse_args()
    data = np.load(args.npz)
    n = data["n_list"]

    series = {
        "Overall": (data["err_mean"], data["err_std"], "#4c78a8"),
        "Near intersection": (
            data["err_near_mean"],
            data["err_near_std"],
            "#e45756",
        ),
        "Away from intersection": (
            data["err_far_mean"],
            data["err_far_std"],
            "#54a24b",
        ),
    }

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.7))

    ax = axes[0]
    for label, (mean, std, color) in series.items():
        ax.errorbar(
            n,
            mean,
            yerr=std,
            marker="o",
            linewidth=2,
            capsize=3,
            color=color,
            label=label,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Training sample size $n$")
    ax.set_ylabel("Test MSE")
    ax.set_title("(a) Regional denoising error")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    ax = axes[1]
    x = np.log10(n)
    fits: dict[str, tuple[float, float, str]] = {}
    for label, (mean, _std, color) in series.items():
        y = np.log10(mean / np.log(n) ** args.p_log)
        slope, intercept = fit_slope(n, mean, args.p_log)
        fits[label] = (slope, intercept, color)
        ax.plot(x, y, "o", color=color)
        ax.plot(
            x,
            slope * x + intercept,
            linewidth=2,
            color=color,
            label=f"{label}: slope={slope:.3f}",
        )

    far_y0 = np.log10(series["Away from intersection"][0][0] / np.log(n[0]) ** args.p_log)
    theory = far_y0 + args.theory_slope * (x - x[0])
    ax.plot(
        x,
        theory,
        linestyle="--",
        linewidth=2,
        color="black",
        label=rf"Theory: slope $={args.theory_slope:g}$",
    )
    ax.set_xlabel(r"$\log_{10}(n)$")
    ax.set_ylabel(r"$\log_{10}\!\left(\mathrm{MSE}/\log^4 n\right)$")
    ax.set_title("(b) Corrected scaling fit")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=220, bbox_inches="tight")
    plt.close(fig)

    for label, (slope, _intercept, _color) in fits.items():
        print(f"{label}: corrected slope={slope:.6f}")
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()
