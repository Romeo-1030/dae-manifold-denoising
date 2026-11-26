#!/usr/bin/env python3

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle
from torch.utils.data import DataLoader, TensorDataset

from run_circle_nsweep import (
    DAE,
    _fmt_float,
    add_scaled_gaussian_noise,
    parse_int_list,
    plot_loss_curves,
    plot_n_aggregate_loss,
)
from run_intersection_sanity import train_one


def sample_intersecting_circles(
    n: int,
    D: int,
    seed: int,
    radius: float,
    center_offset: float,
    component_prob: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    if D < 2:
        raise ValueError("Intersecting circles require D >= 2.")
    if center_offset <= 0.0:
        raise ValueError("Need center_offset > 0.")

    rng = np.random.default_rng(seed)
    component = (rng.random(n) >= component_prob).astype(np.int64)
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n).astype(np.float32)
    centers_x = np.where(component == 0, -center_offset, center_offset).astype(np.float32)

    points = np.zeros((n, D), dtype=np.float32)
    points[:, 0] = centers_x + radius * np.cos(theta)
    points[:, 1] = radius * np.sin(theta)
    return points, component


def critical_points(radius: float, center_offset: float, D: int) -> np.ndarray:
    """Return intersections, or the closest points when the circles are disjoint."""
    tolerance = 1e-10
    if center_offset < radius - tolerance:
        y_intersection = np.sqrt(radius**2 - center_offset**2)
        points = np.zeros((2, D), dtype=np.float32)
        points[:, 1] = np.asarray(
            [y_intersection, -y_intersection],
            dtype=np.float32,
        )
        return points
    if abs(center_offset - radius) <= tolerance:
        return np.zeros((1, D), dtype=np.float32)

    points = np.zeros((2, D), dtype=np.float32)
    points[:, 0] = np.asarray(
        [-center_offset + radius, center_offset - radius],
        dtype=np.float32,
    )
    return points


def intersection_points(radius: float, center_offset: float, D: int) -> np.ndarray:
    """Backward-compatible alias for the geometry's critical points."""
    return critical_points(radius, center_offset, D)


def distance_to_intersection(
    points: np.ndarray,
    radius: float,
    center_offset: float,
) -> np.ndarray:
    intersections = critical_points(radius, center_offset, points.shape[1])
    distances = np.linalg.norm(points[:, None, :] - intersections[None, :, :], axis=2)
    return distances.min(axis=1)


@torch.no_grad()
def predict(model: DAE, x: np.ndarray, device: str) -> np.ndarray:
    model.eval()
    return (
        model(torch.from_numpy(x.astype(np.float32)).to(device))
        .cpu()
        .numpy()
        .astype(np.float32)
    )


def region_metrics(
    denoised: np.ndarray,
    noisy: np.ndarray,
    clean: np.ndarray,
    distance: np.ndarray,
    eval_radius: float,
) -> dict[str, float]:
    squared_error = np.sum((denoised - clean) ** 2, axis=1)
    noisy_squared_error = np.sum((noisy - clean) ** 2, axis=1)
    near = distance <= eval_radius
    far = ~near
    if not np.any(near) or not np.any(far):
        raise ValueError(
            f"Evaluation radius {eval_radius} produced an empty near or far region."
        )
    return {
        "err": float(squared_error.mean()),
        "err_near": float(squared_error[near].mean()),
        "err_far": float(squared_error[far].mean()),
        "err_noisy": float(noisy_squared_error.mean()),
        "err_noisy_near": float(noisy_squared_error[near].mean()),
        "err_noisy_far": float(noisy_squared_error[far].mean()),
        "near_fraction": float(near.mean()),
    }


def plot_overview(
    clean: np.ndarray,
    noisy: np.ndarray,
    denoised: np.ndarray,
    component: np.ndarray,
    radius: float,
    center_offset: float,
    eval_radius: float,
    out_png: str,
    n_plot: int,
) -> None:
    count = min(n_plot, len(clean))
    colors = np.where(component[:count] == 0, "#1677a6", "#e06b2d")
    panels = [
        ("Clean", clean[:count, :2]),
        ("Noisy", noisy[:count, :2]),
        ("Denoised", denoised[:count, :2]),
    ]
    intersections = critical_points(radius, center_offset, clean.shape[1])[:, :2]
    limit_x = radius + center_offset + 0.35
    limit_y = radius + 0.35

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2))
    for axis, (title, points) in zip(axes, panels):
        axis.scatter(
            points[:, 0],
            points[:, 1],
            c=colors,
            s=8,
            alpha=0.76,
            linewidths=0,
        )
        axis.scatter(
            intersections[:, 0],
            intersections[:, 1],
            marker="x",
            c="black",
            s=70,
            linewidths=2.0,
            zorder=5,
        )
        for intersection in intersections:
            axis.add_patch(
                Circle(
                    intersection,
                    eval_radius,
                    fill=False,
                    linestyle="--",
                    linewidth=1.2,
                    color="black",
                    alpha=0.65,
                )
            )
        axis.set_title(title, fontsize=15)
        axis.set_xlim(-limit_x, limit_x)
        axis.set_ylim(-limit_y, limit_y)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xticks([])
        axis.set_yticks([])
    fig.tight_layout()
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_error_by_distance(
    clean: np.ndarray,
    noisy: np.ndarray,
    denoised: np.ndarray,
    distance: np.ndarray,
    eval_radius: float,
    out_png: str,
    n_bins: int = 12,
) -> None:
    denoised_error = np.sum((denoised - clean) ** 2, axis=1)
    noisy_error = np.sum((noisy - clean) ** 2, axis=1)
    edges = np.linspace(0.0, np.quantile(distance, 0.99), n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    denoised_means = []
    noisy_means = []
    valid_centers = []
    for left, right, center in zip(edges[:-1], edges[1:], centers):
        mask = (distance >= left) & (distance < right)
        if np.any(mask):
            valid_centers.append(center)
            denoised_means.append(float(denoised_error[mask].mean()))
            noisy_means.append(float(noisy_error[mask].mean()))

    fig, axis = plt.subplots(figsize=(6.2, 4.2))
    axis.plot(valid_centers, noisy_means, "o--", label="Noisy input")
    axis.plot(valid_centers, denoised_means, "o-", label="Denoised")
    axis.axvline(
        eval_radius,
        color="black",
        linestyle=":",
        linewidth=1.6,
        label=rf"near region $r={eval_radius:g}$",
    )
    axis.set_xlabel("Distance to nearest intersection")
    axis.set_ylabel("Mean squared error")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def build_auto_out_dir(
    args: argparse.Namespace,
    n_list: list[int],
    hidden_dims: list[int],
) -> str:
    hidden_tag = "x".join(str(value) for value in hidden_dims)
    experiment = (
        f"two_circles_D{args.D}_d1"
        f"_R{_fmt_float(args.radius)}"
        f"_offset{_fmt_float(args.center_offset)}"
        f"_sigma{_fmt_float(args.sigma)}"
        f"_reval{_fmt_float(args.eval_radius)}"
        f"_m{args.m}_h{hidden_tag}"
        f"_K{args.K}_ep{args.epochs}"
        f"_lr{_fmt_float(args.lr)}"
        f"_n{min(n_list)}-{max(n_list)}"
    )
    if args.exp_suffix:
        experiment = f"{experiment}_{args.exp_suffix}"
    return os.path.join("runs", "intersection_nsweep", experiment)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sample-size sweep for two transversely intersecting circles."
    )
    parser.add_argument("--out_dir", default="auto")
    parser.add_argument("--exp_suffix", default="")
    parser.add_argument("--D", type=int, default=2)
    parser.add_argument("--d", type=int, default=1)
    parser.add_argument("--radius", type=float, default=1.0)
    parser.add_argument("--center_offset", type=float, default=0.65)
    parser.add_argument("--component_prob", type=float, default=0.5)
    parser.add_argument("--sigma", type=float, default=0.12)
    parser.add_argument("--c", type=float, default=1.0)
    parser.add_argument("--eval_radius", type=float, default=0.25)
    parser.add_argument("--m", type=int, default=2)
    parser.add_argument("--hidden_dims", default="64,32")
    parser.add_argument("--n_list", required=True)
    parser.add_argument("--n_test", type=int, default=4000)
    parser.add_argument("--K", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--print_every", type=int, default=25)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--n_plot", type=int, default=1600)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    n_list = parse_int_list(args.n_list)
    hidden_dims = parse_int_list(args.hidden_dims)
    if args.d != 1:
        raise ValueError("Each circle has intrinsic dimension d=1.")
    if not n_list or not hidden_dims:
        raise ValueError("--n_list and --hidden_dims must be non-empty.")
    if args.out_dir in ("", "auto"):
        args.out_dir = build_auto_out_dir(args, n_list, hidden_dims)
    os.makedirs(args.out_dir, exist_ok=True)

    config = vars(args).copy()
    config["dataset"] = "two_intersecting_circles"
    config["n_list_parsed"] = n_list
    config["hidden_dims_parsed"] = hidden_dims
    config["critical_points"] = critical_points(
        args.radius,
        args.center_offset,
        args.D,
    ).tolist()
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"[device] using {device}")

    metric_names = [
        "err",
        "err_near",
        "err_far",
        "err_noisy",
        "err_noisy_near",
        "err_noisy_far",
        "near_fraction",
    ]
    metrics_by_n = {name: [] for name in metric_names}

    for n_train in n_list:
        run_metrics = {name: [] for name in metric_names}
        train_histories = []
        val_histories = []

        for run_index in range(args.K):
            run_dir = os.path.join(args.out_dir, f"n_{n_train}", f"run_{run_index}")
            os.makedirs(run_dir, exist_ok=True)
            summary_path = os.path.join(run_dir, "summary.json")
            if args.resume and os.path.exists(summary_path):
                with open(summary_path, "r", encoding="utf-8") as handle:
                    summary = json.load(handle)
                for name in metric_names:
                    run_metrics[name].append(float(summary[name]))
                history_path = os.path.join(run_dir, "loss_history.json")
                if os.path.exists(history_path):
                    with open(history_path, "r", encoding="utf-8") as handle:
                        history = json.load(handle)
                    train_histories.append(history["train_loss"])
                    val_histories.append(history["val_loss"])
                continue

            seed_clean_train = 10_000 + 17 * n_train + run_index
            seed_clean_test = 20_000 + run_index
            seed_noise_train = 30_000 + 17 * n_train + run_index
            seed_noise_test = 40_000 + run_index
            seed_model = 50_000 + 17 * n_train + run_index
            seed_split = 60_000 + 17 * n_train + run_index

            clean_train, _ = sample_intersecting_circles(
                n_train,
                args.D,
                seed_clean_train,
                args.radius,
                args.center_offset,
                args.component_prob,
            )
            clean_test, component_test = sample_intersecting_circles(
                args.n_test,
                args.D,
                seed_clean_test,
                args.radius,
                args.center_offset,
                args.component_prob,
            )
            noisy_train = add_scaled_gaussian_noise(
                clean_train,
                args.sigma,
                args.c,
                args.D,
                seed_noise_train,
            )
            noisy_test = add_scaled_gaussian_noise(
                clean_test,
                args.sigma,
                args.c,
                args.D,
                seed_noise_test,
            )

            rng = np.random.default_rng(seed_split)
            permutation = rng.permutation(n_train)
            n_val = max(1, int(round(args.val_ratio * n_train)))
            val_indices = permutation[:n_val]
            train_indices = permutation[n_val:]
            train_loader = DataLoader(
                TensorDataset(
                    torch.from_numpy(noisy_train[train_indices]),
                    torch.from_numpy(clean_train[train_indices]),
                ),
                batch_size=args.batch_size,
                shuffle=True,
            )
            val_loader = DataLoader(
                TensorDataset(
                    torch.from_numpy(noisy_train[val_indices]),
                    torch.from_numpy(clean_train[val_indices]),
                ),
                batch_size=max(args.batch_size, 1024),
                shuffle=False,
            )

            torch.manual_seed(seed_model)
            np.random.seed(seed_model)
            model = DAE(D=args.D, m=args.m, hidden_dims=hidden_dims)
            best_val, best_epoch, train_history, val_history = train_one(
                model,
                train_loader,
                val_loader,
                args.epochs,
                args.lr,
                device,
                args.print_every,
            )
            train_histories.append(train_history)
            val_histories.append(val_history)

            denoised_test = predict(model, noisy_test, device)
            intersection_distance = distance_to_intersection(
                clean_test,
                args.radius,
                args.center_offset,
            )
            metrics = region_metrics(
                denoised_test,
                noisy_test,
                clean_test,
                intersection_distance,
                args.eval_radius,
            )
            for name in metric_names:
                run_metrics[name].append(metrics[name])

            torch.save(model.state_dict(), os.path.join(run_dir, "best_model.pt"))
            with open(
                os.path.join(run_dir, "loss_history.json"),
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(
                    {
                        "epochs": args.epochs,
                        "train_loss": train_history,
                        "val_loss": val_history,
                    },
                    handle,
                    indent=2,
                )
            plot_loss_curves(
                train_history,
                val_history,
                os.path.join(run_dir, "loss_curves.png"),
            )
            if run_index == 0:
                plot_overview(
                    clean_test,
                    noisy_test,
                    denoised_test,
                    component_test,
                    args.radius,
                    args.center_offset,
                    args.eval_radius,
                    os.path.join(run_dir, "intersecting_circles_overview.png"),
                    args.n_plot,
                )
                plot_error_by_distance(
                    clean_test,
                    noisy_test,
                    denoised_test,
                    intersection_distance,
                    args.eval_radius,
                    os.path.join(run_dir, "error_by_intersection_distance.png"),
                )

            summary = {
                "n_train": n_train,
                "run": run_index,
                "best_val": float(best_val),
                "best_epoch": int(best_epoch),
                "sigma": args.sigma,
                "eval_radius": args.eval_radius,
                **metrics,
                "checkpoint": "best_model.pt",
            }
            with open(summary_path, "w", encoding="utf-8") as handle:
                json.dump(summary, handle, indent=2)
            print(
                f"[two-circles] n={n_train:6d} run={run_index} "
                f"overall={metrics['err']:.6f} near={metrics['err_near']:.6f} "
                f"far={metrics['err_far']:.6f} baseline={metrics['err_noisy']:.6f}"
            )

        for name in metric_names:
            metrics_by_n[name].append(np.asarray(run_metrics[name], dtype=np.float64))
        if train_histories and val_histories:
            plot_n_aggregate_loss(
                train_histories,
                val_histories,
                os.path.join(args.out_dir, f"n_{n_train}", "loss_curves_aggregate.png"),
            )

    arrays = {
        name: np.stack(values, axis=0)
        for name, values in metrics_by_n.items()
    }
    output = {
        **config,
        "n_list_cli": config["n_list"],
        "n_list": np.asarray(n_list, dtype=np.int64),
    }
    output.pop("n_list_parsed", None)
    output.pop("n_list_cli", None)
    for name, values in arrays.items():
        output[f"{name}_all"] = values
        output[f"{name}_mean"] = values.mean(axis=1)
        output[f"{name}_std"] = (
            values.std(axis=1, ddof=1)
            if args.K > 1
            else np.zeros(len(n_list), dtype=np.float64)
        )
    output["err_mean"] = output["err_mean"]
    output["err_std"] = output["err_std"]

    output_npz = os.path.join(args.out_dir, "nsweep_results.npz")
    np.savez(output_npz, **output)
    print(f"saved: {output_npz}")


if __name__ == "__main__":
    main()
