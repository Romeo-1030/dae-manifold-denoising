#!/usr/bin/env python3
"""Re-evaluate trained X-shape DAEs by distance to the intersection."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle

from run_circle_nsweep import DAE, parse_int_list
from run_intersection_sanity import sample_xshape


def parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def choose_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@torch.no_grad()
def predict_batched(
    model: DAE,
    values: np.ndarray,
    device: str,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    output = []
    for start in range(0, len(values), batch_size):
        batch = torch.from_numpy(values[start : start + batch_size]).to(device)
        output.append(model(batch).cpu().numpy())
    return np.concatenate(output, axis=0).astype(np.float32)


def nearest_branch(points: np.ndarray, angle_deg: float) -> np.ndarray:
    theta = np.deg2rad(angle_deg)
    directions = np.asarray(
        [[np.cos(theta), np.sin(theta)], [np.cos(theta), -np.sin(theta)]],
        dtype=np.float32,
    )
    points2 = points[..., :2]
    norm_sq = np.sum(points2**2, axis=-1, keepdims=True)
    projection_sq = np.stack(
        [(points2 @ direction) ** 2 for direction in directions],
        axis=-1,
    )
    residual_sq = norm_sq - projection_sq
    return np.argmin(residual_sq, axis=-1).astype(np.int64)


def evaluate_model(
    model: DAE,
    clean: np.ndarray,
    branch: np.ndarray,
    sigma: float,
    c: float,
    noise_reps: int,
    noise_seed: int,
    angle_deg: float,
    device: str,
    batch_size: int,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(noise_seed)
    std = sigma / np.sqrt(c * clean.shape[1])
    noise = rng.normal(
        0.0,
        std,
        size=(noise_reps, *clean.shape),
    ).astype(np.float32)
    noisy = clean[None, :, :] + noise
    denoised = predict_batched(
        model,
        noisy.reshape(-1, clean.shape[1]),
        device=device,
        batch_size=batch_size,
    ).reshape(noise_reps, len(clean), clean.shape[1])

    squared_error = np.sum((denoised - clean[None, :, :]) ** 2, axis=2)
    noisy_squared_error = np.sum(noise**2, axis=2)
    predicted_branch = nearest_branch(denoised, angle_deg=angle_deg)
    switched = predicted_branch != branch[None, :]
    return {
        "pointwise_mse": squared_error.mean(axis=0),
        "pointwise_noisy_mse": noisy_squared_error.mean(axis=0),
        "pointwise_switch_rate": switched.mean(axis=0),
        "noisy_first": noisy[0],
        "denoised_first": denoised[0],
    }


def mean_std(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ddof = 1 if values.shape[-1] > 1 else 0
    return values.mean(axis=-1), values.std(axis=-1, ddof=ddof)


def fit_corrected_slope(
    n_values: np.ndarray,
    errors: np.ndarray,
    log_power: float,
) -> tuple[float, float]:
    x = np.log10(n_values)
    y = np.log10(errors / np.log(n_values) ** log_power)
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept)


def plot_overview(
    clean: np.ndarray,
    noisy: np.ndarray,
    denoised: np.ndarray,
    branch: np.ndarray,
    eval_radius: float,
    out_path: Path,
    n_plot: int,
) -> None:
    count = min(n_plot, len(clean))
    colors = np.where(branch[:count] == 0, "#00798c", "#d1495b")
    panels = [
        ("Clean", clean[:count, :2]),
        ("Noisy", noisy[:count, :2]),
        ("Denoised", denoised[:count, :2]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.9))
    for axis, (title, points) in zip(axes, panels):
        axis.scatter(points[:, 0], points[:, 1], c=colors, s=8, alpha=0.72)
        axis.scatter([0.0], [0.0], marker="x", s=75, c="black", linewidths=2)
        axis.add_patch(
            Circle(
                (0.0, 0.0),
                eval_radius,
                fill=False,
                color="black",
                linestyle="--",
                linewidth=1.5,
            )
        )
        axis.set_title(title, fontsize=16, fontweight="bold")
        axis.set_xlim(-1.2, 1.2)
        axis.set_ylim(-1.2, 1.2)
        axis.set_aspect("equal")
        axis.set_xticks([])
        axis.set_yticks([])
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def binned_mean(
    distance: np.ndarray,
    values: np.ndarray,
    edges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centers = 0.5 * (edges[:-1] + edges[1:])
    means = np.full(len(centers), np.nan)
    standard_errors = np.full(len(centers), np.nan)
    for index, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
        mask = (distance >= left) & (distance < right)
        if mask.any():
            means[index] = values[mask].mean()
            standard_errors[index] = values[mask].std(ddof=1) / np.sqrt(mask.sum())
    return centers, means, standard_errors


def plot_distance_diagnostics(
    distance: np.ndarray,
    mse: np.ndarray,
    noisy_mse: np.ndarray,
    switch_rate: np.ndarray,
    eval_radius: float,
    out_path: Path,
    n_bins: int,
) -> None:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers, mse_mean, mse_se = binned_mean(distance, mse, edges)
    _, noisy_mean, noisy_se = binned_mean(distance, noisy_mse, edges)
    _, switch_mean, switch_se = binned_mean(distance, switch_rate, edges)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    axes[0].errorbar(
        centers,
        noisy_mean,
        yerr=noisy_se,
        marker="o",
        linestyle="--",
        color="#777777",
        capsize=2,
        label="Noisy input",
    )
    axes[0].errorbar(
        centers,
        mse_mean,
        yerr=mse_se,
        marker="o",
        color="#00798c",
        capsize=2,
        label="Denoised",
    )
    axes[0].axvline(eval_radius, color="black", linestyle=":", linewidth=1.5)
    axes[0].set_xlabel("Distance to intersection")
    axes[0].set_ylabel("Pointwise average squared error")
    axes[0].set_title("(a) Denoising error")
    axes[0].grid(alpha=0.22)
    axes[0].legend(frameon=False)

    axes[1].errorbar(
        centers,
        switch_mean,
        yerr=switch_se,
        marker="o",
        color="#d1495b",
        capsize=2,
    )
    axes[1].axvline(
        eval_radius,
        color="black",
        linestyle=":",
        linewidth=1.5,
        label=rf"$r={eval_radius:g}$",
    )
    axes[1].set_xlabel("Distance to intersection")
    axes[1].set_ylabel("Branch-switch probability")
    axes[1].set_ylim(bottom=0.0)
    axes[1].set_title("(b) Component ambiguity")
    axes[1].grid(alpha=0.22)
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_pointwise_maps(
    clean: np.ndarray,
    mse: np.ndarray,
    switch_rate: np.ndarray,
    eval_radius: float,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.4))
    panels = [
        (mse, "viridis", "Pointwise average MSE"),
        (switch_rate, "magma", "Branch-switch probability"),
    ]
    for axis, (values, cmap, title) in zip(axes, panels):
        order = np.argsort(values)
        scatter = axis.scatter(
            clean[order, 0],
            clean[order, 1],
            c=values[order],
            cmap=cmap,
            s=10,
            linewidths=0,
        )
        axis.scatter([0.0], [0.0], marker="x", s=70, c="black", linewidths=2)
        axis.add_patch(
            Circle(
                (0.0, 0.0),
                eval_radius,
                fill=False,
                color="black",
                linestyle="--",
                linewidth=1.5,
            )
        )
        axis.set_title(title, fontsize=14)
        axis.set_xlim(-1.08, 1.08)
        axis.set_ylim(-1.08, 1.08)
        axis.set_aspect("equal")
        axis.set_xticks([])
        axis.set_yticks([])
        fig.colorbar(scatter, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_scaling(
    n_values: np.ndarray,
    metric_arrays: dict[str, np.ndarray],
    log_power: float,
    out_path: Path,
) -> dict[str, float]:
    colors = {
        "Overall": "#4c78a8",
        "Near intersection": "#e45756",
        "Away from intersection": "#54a24b",
    }
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    slopes = {}
    for label, values in metric_arrays.items():
        mean, std = mean_std(values)
        axes[0].errorbar(
            n_values,
            mean,
            yerr=std,
            marker="o",
            linewidth=2,
            capsize=3,
            color=colors[label],
            label=label,
        )
        slope, intercept = fit_corrected_slope(n_values, mean, log_power)
        slopes[label] = slope
        x = np.log10(n_values)
        y = np.log10(mean / np.log(n_values) ** log_power)
        axes[1].plot(x, y, "o", color=colors[label])
        axes[1].plot(
            x,
            slope * x + intercept,
            linewidth=2,
            color=colors[label],
            label=f"{label}: {slope:.3f}",
        )

    axes[0].set_xscale("log")
    axes[0].set_xlabel("Training sample size $n$")
    axes[0].set_ylabel("Test MSE")
    axes[0].set_title("(a) Regional denoising error")
    axes[0].grid(alpha=0.22)
    axes[0].legend(frameon=False)

    x = np.log10(n_values)
    far_mean = mean_std(metric_arrays["Away from intersection"])[0]
    far_y0 = np.log10(far_mean[0] / np.log(n_values[0]) ** log_power)
    theory = far_y0 - (2.0 / 3.0) * (x - x[0])
    axes[1].plot(
        x,
        theory,
        linestyle="--",
        color="black",
        linewidth=1.8,
        label=r"Reference slope $-2/3$",
    )
    axes[1].set_xlabel(r"$\log_{10}(n)$")
    axes[1].set_ylabel(r"$\log_{10}(\mathrm{MSE}/\log^4 n)$")
    axes[1].set_title("(b) Corrected scaling fit")
    axes[1].grid(alpha=0.22)
    axes[1].legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return slopes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--n_test", type=int, default=5000)
    parser.add_argument("--noise_reps", type=int, default=64)
    parser.add_argument("--eval_radius", type=float, default=0.25)
    parser.add_argument("--r_values", default="0.1,0.2,0.3")
    parser.add_argument("--n_bins", type=int, default=16)
    parser.add_argument("--batch_size", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=8675309)
    parser.add_argument("--log_power", type=float, default=4.0)
    args = parser.parse_args()

    with (args.run_dir / "config.json").open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    n_values = np.asarray(config["n_list_parsed"], dtype=np.int64)
    hidden_dims = parse_int_list(config["hidden_dims"])
    dimension = int(config["D"])
    bottleneck = int(config["m"])
    sigma = float(config["sigma"])
    c = float(config["c"])
    angle_deg = float(config["angle_deg"])
    run_count = int(config["K"])
    r_values = parse_float_list(args.r_values)
    if args.eval_radius not in r_values:
        r_values = sorted([*r_values, args.eval_radius])

    clean, branch = sample_xshape(
        n=args.n_test,
        D=dimension,
        seed=args.seed,
        angle_deg=angle_deg,
        branch_prob=float(config["branch_prob"]),
        margin=0.0,
    )
    distance = np.linalg.norm(clean[:, :2], axis=1)
    device = choose_device()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[device] {device}")

    overall = np.empty((len(n_values), run_count), dtype=np.float64)
    near = np.empty_like(overall)
    away = np.empty_like(overall)
    switch_overall = np.empty_like(overall)
    per_radius = {
        radius: {
            "near": np.empty_like(overall),
            "away": np.empty_like(overall),
            "switch_near": np.empty_like(overall),
            "switch_away": np.empty_like(overall),
        }
        for radius in r_values
    }
    representative = None

    for n_index, n_train in enumerate(n_values):
        for run_index in range(run_count):
            checkpoint = (
                args.run_dir
                / f"n_{int(n_train)}"
                / f"run_{run_index}"
                / "best_model.pt"
            )
            model = DAE(
                D=dimension,
                m=bottleneck,
                hidden_dims=hidden_dims,
            ).to(device)
            model.load_state_dict(torch.load(checkpoint, map_location=device))
            result = evaluate_model(
                model,
                clean,
                branch,
                sigma=sigma,
                c=c,
                noise_reps=args.noise_reps,
                noise_seed=args.seed + 100_000 * n_index + run_index,
                angle_deg=angle_deg,
                device=device,
                batch_size=args.batch_size,
            )
            pointwise_mse = result["pointwise_mse"]
            switch_rate = result["pointwise_switch_rate"]
            overall[n_index, run_index] = pointwise_mse.mean()
            switch_overall[n_index, run_index] = switch_rate.mean()
            primary_near = distance <= args.eval_radius
            near[n_index, run_index] = pointwise_mse[primary_near].mean()
            away[n_index, run_index] = pointwise_mse[~primary_near].mean()
            for radius in r_values:
                near_mask = distance <= radius
                per_radius[radius]["near"][n_index, run_index] = pointwise_mse[
                    near_mask
                ].mean()
                per_radius[radius]["away"][n_index, run_index] = pointwise_mse[
                    ~near_mask
                ].mean()
                per_radius[radius]["switch_near"][n_index, run_index] = (
                    switch_rate[near_mask].mean()
                )
                per_radius[radius]["switch_away"][n_index, run_index] = (
                    switch_rate[~near_mask].mean()
                )
            if n_index == len(n_values) - 1 and run_index == 0:
                representative = result
            print(
                f"n={n_train:5d} run={run_index} overall={overall[n_index, run_index]:.6f} "
                f"near={near[n_index, run_index]:.6f} "
                f"away={away[n_index, run_index]:.6f}"
            )

    if representative is None:
        raise RuntimeError("No representative model was evaluated.")

    plot_overview(
        clean,
        representative["noisy_first"],
        representative["denoised_first"],
        branch,
        args.eval_radius,
        args.out_dir / "xshape_clean_noisy_denoised.png",
        n_plot=1800,
    )
    plot_distance_diagnostics(
        distance,
        representative["pointwise_mse"],
        representative["pointwise_noisy_mse"],
        representative["pointwise_switch_rate"],
        args.eval_radius,
        args.out_dir / "xshape_error_and_switch_vs_distance.png",
        n_bins=args.n_bins,
    )
    plot_pointwise_maps(
        clean,
        representative["pointwise_mse"],
        representative["pointwise_switch_rate"],
        args.eval_radius,
        args.out_dir / "xshape_pointwise_residual_maps.png",
    )
    slopes = plot_scaling(
        n_values,
        {
            "Overall": overall,
            "Near intersection": near,
            "Away from intersection": away,
        },
        args.log_power,
        args.out_dir / "xshape_near_away_scaling.png",
    )

    np.savez(
        args.out_dir / "xshape_regional_results.npz",
        n_values=n_values,
        overall=overall,
        near=near,
        away=away,
        switch_overall=switch_overall,
        distance=distance,
        pointwise_mse=representative["pointwise_mse"],
        pointwise_noisy_mse=representative["pointwise_noisy_mse"],
        pointwise_switch_rate=representative["pointwise_switch_rate"],
        eval_radius=args.eval_radius,
        noise_reps=args.noise_reps,
    )

    table_rows = []
    final_index = len(n_values) - 1
    for radius in r_values:
        values = per_radius[radius]
        table_rows.append(
            {
                "r": radius,
                "near_fraction": float((distance <= radius).mean()),
                "mse_near_mean": float(values["near"][final_index].mean()),
                "mse_near_std": float(values["near"][final_index].std(ddof=1)),
                "mse_away_mean": float(values["away"][final_index].mean()),
                "mse_away_std": float(values["away"][final_index].std(ddof=1)),
                "switch_near_mean": float(
                    values["switch_near"][final_index].mean()
                ),
                "switch_away_mean": float(
                    values["switch_away"][final_index].mean()
                ),
            }
        )
    with (args.out_dir / "xshape_radius_table.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=table_rows[0].keys())
        writer.writeheader()
        writer.writerows(table_rows)

    summary = {
        "source_run_dir": str(args.run_dir),
        "n_test": args.n_test,
        "noise_reps": args.noise_reps,
        "sigma": sigma,
        "per_coordinate_noise_std": sigma / np.sqrt(c * dimension),
        "eval_radius": args.eval_radius,
        "corrected_slopes": slopes,
        "radius_table_at_n_max": table_rows,
    }
    with (args.out_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
