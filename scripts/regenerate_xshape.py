"""Render Figures 8 and 9 using the original plot functions and saved arrays."""

import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
sys.path.insert(0, str(ROOT / "src"))

from analyze_xshape_intersection import plot_distance_diagnostics, plot_scaling


def main():
    out = ROOT / "figures/generated"
    out.mkdir(parents=True, exist_ok=True)
    with np.load(ROOT / "results/xshape_regional.npz") as data:
        plot_distance_diagnostics(
            data["distance"], data["pointwise_mse"], data["pointwise_noisy_mse"],
            data["pointwise_switch_rate"], float(data["eval_radius"]),
            out / "xshape_error_and_switch_vs_distance.png", 16,
        )
        slopes = plot_scaling(
            data["n_values"],
            {label: data[key] for label, key in zip(
                ("Overall", "Near intersection", "Away from intersection"),
                ("overall", "near", "away"), strict=True)},
            4, out / "xshape_near_away_scaling.png",
        )
    expected = json.loads((ROOT / "results/xshape_analysis.json").read_text())
    for label, value in slopes.items():
        np.testing.assert_allclose(value, expected["corrected_slopes"][label], atol=1e-12, rtol=0)
    print(slopes)


if __name__ == "__main__":
    main()
