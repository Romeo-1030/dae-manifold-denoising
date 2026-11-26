#!/usr/bin/env python3
"""Combine the three paper intersection reconstruction panels."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt


PANELS = [
    (
        "X-shape",
        Path("runs/intersection_nsweep/xshape_D2_analysis_pointwise64/xshape_clean_noisy_denoised.png"),
    ),
    (
        "Two circles",
        Path(
            "runs/intersection_nsweep/"
            "two_circles_D2_d1_R1_offset0p65_sigma0p12_reval0p25_m2_h64x32_K3_ep150_lr0p001_n300-8000_main/"
            "n_8000/run_0/intersecting_circles_overview.png"
        ),
    ),
    (
        "Two spheres",
        Path("runs/latent_space_vis/intersecting_spheres_3d_best.png"),
    ),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    images = [(label, mpimg.imread(path)) for label, path in PANELS]
    ratios = [image.shape[0] / image.shape[1] for _, image in images]
    fig, axes = plt.subplots(
        3,
        1,
        figsize=(13.0, 13.0 * sum(ratios)),
        gridspec_kw={"height_ratios": ratios},
    )
    for axis, (label, image) in zip(axes, images):
        axis.imshow(image)
        axis.axis("off")
        axis.text(
            -0.002,
            0.5,
            label,
            transform=axis.transAxes,
            rotation=90,
            ha="right",
            va="center",
            fontsize=16,
            fontweight="bold",
        )
    fig.subplots_adjust(left=0.058, right=0.995, top=0.995, bottom=0.005, hspace=0.035)
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, facecolor="white")
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
