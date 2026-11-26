#!/usr/bin/env python3
"""Regenerate the paper sphere overview from an existing checkpoint."""

import json
from pathlib import Path

import numpy as np
import torch

from run_circle_nsweep import DAE, add_scaled_gaussian_noise, parse_int_list
from run_intersecting_circles_nsweep import predict
from run_intersecting_spheres_nsweep import (
    distance_to_intersection_circle,
    plot_meridional_overview,
    plot_overview,
    sample_intersecting_spheres,
)


EXP_DIR = Path(
    "runs/intersection_nsweep/"
    "two_spheres_D3_d2_R1_offset0p65_sigma0p12_reval0p25_m3_h64x32_K3_"
    "ep180_lr0p001_n500-15000_main"
)
RUN_DIR = EXP_DIR / "n_15000" / "run_0"


def squared_distance_to_sphere_union(
    points: np.ndarray, radius: float, center_offset: float
) -> np.ndarray:
    centers = np.array(
        [[-center_offset, 0.0, 0.0], [center_offset, 0.0, 0.0]],
        dtype=np.float32,
    )
    distances = [
        np.abs(np.linalg.norm(points[:, :3] - center, axis=1) - radius)
        for center in centers
    ]
    return np.minimum.reduce(distances) ** 2


def main() -> None:
    with (EXP_DIR / "config.json").open("r", encoding="utf-8") as handle:
        cfg = json.load(handle)
    clean, component = sample_intersecting_spheres(
        int(cfg["n_test"]),
        int(cfg["D"]),
        120_000,
        float(cfg["radius"]),
        float(cfg["center_offset"]),
        float(cfg["component_prob"]),
    )
    noisy = add_scaled_gaussian_noise(
        clean,
        float(cfg["sigma"]),
        float(cfg["c"]),
        int(cfg["D"]),
        140_000,
    )
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    evaluations = []
    best = None
    for run_dir in sorted((EXP_DIR / "n_15000").glob("run_*")):
        model = DAE(
            D=int(cfg["D"]),
            m=int(cfg["m"]),
            hidden_dims=parse_int_list(cfg["hidden_dims"]),
        ).to(device)
        model.load_state_dict(
            torch.load(run_dir / "best_model.pt", map_location=device, weights_only=True)
        )
        candidate = predict(model, noisy, device)
        mse = float(((candidate - clean) ** 2).mean())
        evaluations.append({"run": run_dir.name, "mse": mse})
        if best is None or mse < best[0]:
            best = (mse, run_dir, candidate)

    _, selected_run_dir, denoised = best
    near = distance_to_intersection_circle(
        clean, float(cfg["radius"]), float(cfg["center_offset"])
    ) <= float(cfg["eval_radius"])
    pointwise_noisy = ((noisy - clean) ** 2).mean(axis=1)
    pointwise_denoised = ((denoised - clean) ** 2).mean(axis=1)
    diagnostics = {
        "selected_run": selected_run_dir.name,
        "checkpoint_comparison": evaluations,
        "clean_target_mse": {
            "noisy_overall": float(pointwise_noisy.mean()),
            "denoised_overall": float(pointwise_denoised.mean()),
            "noisy_near": float(pointwise_noisy[near].mean()),
            "denoised_near": float(pointwise_denoised[near].mean()),
            "noisy_away": float(pointwise_noisy[~near].mean()),
            "denoised_away": float(pointwise_denoised[~near].mean()),
        },
        "squared_distance_to_union": {
            "noisy": float(
                squared_distance_to_sphere_union(
                    noisy, float(cfg["radius"]), float(cfg["center_offset"])
                ).mean()
            ),
            "denoised": float(
                squared_distance_to_sphere_union(
                    denoised, float(cfg["radius"]), float(cfg["center_offset"])
                ).mean()
            ),
        },
    }
    diagnostic_path = Path("runs/latent_space_vis/intersecting_spheres_best_metrics.json")
    diagnostic_path.parent.mkdir(parents=True, exist_ok=True)
    with diagnostic_path.open("w", encoding="utf-8") as handle:
        json.dump(diagnostics, handle, indent=2)

    out_path = Path("runs/latent_space_vis/intersecting_spheres_3d_best.png")
    plot_overview(
        clean,
        noisy,
        denoised,
        component,
        float(cfg["radius"]),
        float(cfg["center_offset"]),
        float(cfg["eval_radius"]),
        str(out_path),
        int(cfg["n_plot"]),
    )
    meridional_path = Path(
        "runs/latent_space_vis/intersecting_spheres_meridional_best.png"
    )
    plot_meridional_overview(
        clean,
        noisy,
        denoised,
        component,
        float(cfg["radius"]),
        float(cfg["center_offset"]),
        float(cfg["eval_radius"]),
        str(meridional_path),
        int(cfg["n_plot"]),
    )
    print(out_path)
    print(meridional_path)
    print(diagnostic_path)
    print(json.dumps(diagnostics, indent=2))


if __name__ == "__main__":
    main()
