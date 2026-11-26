#!/usr/bin/env python3

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from run_circle_nsweep import (
    DAE,
    _fmt_float,
    add_scaled_gaussian_noise,
    parse_int_list,
    plot_loss_curves,
    plot_n_aggregate_loss,
)
from run_intersecting_circles_nsweep import (
    plot_error_by_distance,
    predict,
    region_metrics,
)
from run_intersection_sanity import train_one


def sample_intersecting_spheres(
    n: int,
    D: int,
    seed: int,
    radius: float,
    center_offset: float,
    component_prob: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    if D < 3:
        raise ValueError("Intersecting 2-spheres require D >= 3.")
    if not (0.0 < center_offset < radius):
        raise ValueError("Need 0 < center_offset < radius for transverse intersection.")

    rng = np.random.default_rng(seed)
    component = (rng.random(n) >= component_prob).astype(np.int64)
    directions = rng.normal(size=(n, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    points = np.zeros((n, D), dtype=np.float32)
    points[:, :3] = (radius * directions).astype(np.float32)
    points[:, 0] += np.where(component == 0, -center_offset, center_offset)
    return points, component


def intersection_radius(radius: float, center_offset: float) -> float:
    return float(np.sqrt(radius**2 - center_offset**2))


def distance_to_intersection_circle(
    points: np.ndarray,
    radius: float,
    center_offset: float,
) -> np.ndarray:
    rho = np.linalg.norm(points[:, 1:3], axis=1)
    radial_error = rho - intersection_radius(radius, center_offset)
    squared_distance = points[:, 0] ** 2 + radial_error**2
    if points.shape[1] > 3:
        squared_distance += np.sum(points[:, 3:] ** 2, axis=1)
    return np.sqrt(squared_distance)


def set_equal_3d_limits(
    axis: plt.Axes,
    center_offset: float,
    radius: float,
    padding: float,
) -> None:
    extent = radius + center_offset + padding
    axis.set_xlim(-extent, extent)
    axis.set_ylim(-extent, extent)
    axis.set_zlim(-extent, extent)
    axis.set_box_aspect((1, 1, 1))


def set_tight_3d_limits(
    axis: plt.Axes,
    center_offset: float,
    radius: float,
    padding: float,
) -> None:
    x_extent = radius + center_offset + padding
    yz_extent = radius + padding
    axis.set_xlim(-x_extent, x_extent)
    axis.set_ylim(-yz_extent, yz_extent)
    axis.set_zlim(-yz_extent, yz_extent)
    try:
        axis.set_box_aspect((x_extent, yz_extent, yz_extent), zoom=1.3)
    except TypeError:
        axis.set_box_aspect((x_extent, yz_extent, yz_extent))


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
        ("Clean", clean[:count, :3]),
        ("Noisy", noisy[:count, :3]),
        ("Denoised", denoised[:count, :3]),
    ]
    angle = np.linspace(0.0, 2.0 * np.pi, 400)
    r_intersection = intersection_radius(radius, center_offset)
    circle_y = r_intersection * np.cos(angle)
    circle_z = r_intersection * np.sin(angle)

    fig = plt.figure(figsize=(13.2, 4.5))
    for index, (title, points) in enumerate(panels, start=1):
        axis = fig.add_subplot(1, 3, index, projection="3d")
        axis.scatter(
            points[:, 0],
            points[:, 1],
            points[:, 2],
            c=colors,
            s=6,
            alpha=0.43,
            linewidths=0,
            depthshade=False,
        )
        axis.plot(
            np.zeros_like(angle),
            circle_y,
            circle_z,
            color="black",
            linewidth=2.8,
            label="Intersection",
        )
        near = (
            distance_to_intersection_circle(
                clean[:count],
                radius,
                center_offset,
            )
            <= eval_radius
        )
        if np.any(near):
            for component_id, marker, color in (
                (0, "^", "#1677a6"),
                (1, "s", "#e06b2d"),
            ):
                selected = near & (component[:count] == component_id)
                selected_indices = np.flatnonzero(selected)
                if selected_indices.size > 110:
                    selected_indices = selected_indices[
                        np.linspace(0, selected_indices.size - 1, 110, dtype=int)
                    ]
                near_points = points[selected_indices]
                axis.scatter(
                    near_points[:, 0],
                    near_points[:, 1],
                    near_points[:, 2],
                    c=color,
                    marker=marker,
                    edgecolors="black",
                    s=24,
                    linewidths=0.45,
                    alpha=0.92,
                    depthshade=False,
                )
        axis.set_title(title, fontsize=15)
        axis.view_init(elev=18, azim=-62)
        axis.set_proj_type("ortho")
        set_tight_3d_limits(axis, center_offset, radius, padding=0.06)
        axis.set_axis_off()
    fig.tight_layout()
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_meridional_overview(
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
    """Show sphere denoising in axial/radial coordinates.

    Rotational symmetry maps each sphere surface to an upper semicircle, so
    off-manifold dispersion remains visible instead of being hidden by 3D
    occlusion.
    """
    count = min(n_plot, len(clean))
    colors = np.where(component[:count] == 0, "#1677a6", "#e06b2d")
    panels = [
        ("Clean", clean[:count]),
        ("Noisy", noisy[:count]),
        ("Denoised", denoised[:count]),
    ]
    near = (
        distance_to_intersection_circle(clean[:count], radius, center_offset)
        <= eval_radius
    )
    r_intersection = intersection_radius(radius, center_offset)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), sharex=True, sharey=True)
    for axis, (title, points) in zip(axes, panels):
        radial = np.linalg.norm(points[:, 1:3], axis=1)
        axis.scatter(
            points[:, 0],
            radial,
            c=colors,
            s=8,
            alpha=0.48,
            linewidths=0,
        )
        for component_id, marker, color in (
            (0, "^", "#1677a6"),
            (1, "s", "#e06b2d"),
        ):
            selected_indices = np.flatnonzero(
                near & (component[:count] == component_id)
            )
            if selected_indices.size > 90:
                selected_indices = selected_indices[
                    np.linspace(0, selected_indices.size - 1, 90, dtype=int)
                ]
            selected_points = points[selected_indices]
            selected_radial = np.linalg.norm(selected_points[:, 1:3], axis=1)
            axis.scatter(
                selected_points[:, 0],
                selected_radial,
                c=color,
                marker=marker,
                edgecolors="black",
                s=27,
                linewidths=0.45,
                alpha=0.95,
                zorder=3,
            )
        axis.scatter(
            [0.0],
            [r_intersection],
            marker="x",
            color="black",
            s=75,
            linewidths=2.2,
            zorder=4,
        )
        axis.set_title(title, fontsize=15, fontweight="bold")
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlim(-(radius + center_offset + 0.12), radius + center_offset + 0.12)
        axis.set_ylim(-0.04, radius + 0.18)
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_linewidth(0.8)
    fig.tight_layout(w_pad=1.4)
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_auto_out_dir(
    args: argparse.Namespace,
    n_list: list[int],
    hidden_dims: list[int],
) -> str:
    hidden_tag = "x".join(str(value) for value in hidden_dims)
    experiment = (
        f"two_spheres_D{args.D}_d2"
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
        description="Sample-size sweep for two transversely intersecting 2-spheres."
    )
    parser.add_argument("--out_dir", default="auto")
    parser.add_argument("--exp_suffix", default="")
    parser.add_argument("--D", type=int, default=3)
    parser.add_argument("--d", type=int, default=2)
    parser.add_argument("--radius", type=float, default=1.0)
    parser.add_argument("--center_offset", type=float, default=0.65)
    parser.add_argument("--component_prob", type=float, default=0.5)
    parser.add_argument("--sigma", type=float, default=0.12)
    parser.add_argument("--c", type=float, default=1.0)
    parser.add_argument("--eval_radius", type=float, default=0.25)
    parser.add_argument("--m", type=int, default=3)
    parser.add_argument("--hidden_dims", default="64,32")
    parser.add_argument("--n_list", required=True)
    parser.add_argument("--n_test", type=int, default=5000)
    parser.add_argument("--K", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--print_every", type=int, default=25)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--n_plot", type=int, default=1800)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    n_list = parse_int_list(args.n_list)
    hidden_dims = parse_int_list(args.hidden_dims)
    if args.d != 2:
        raise ValueError("Each sphere has intrinsic dimension d=2.")
    if not n_list or not hidden_dims:
        raise ValueError("--n_list and --hidden_dims must be non-empty.")
    if args.out_dir in ("", "auto"):
        args.out_dir = build_auto_out_dir(args, n_list, hidden_dims)
    os.makedirs(args.out_dir, exist_ok=True)

    config = vars(args).copy()
    config["dataset"] = "two_intersecting_2_spheres"
    config["n_list_parsed"] = n_list
    config["hidden_dims_parsed"] = hidden_dims
    config["intersection_radius"] = intersection_radius(
        args.radius,
        args.center_offset,
    )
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

            seed_clean_train = 110_000 + 17 * n_train + run_index
            seed_clean_test = 120_000 + run_index
            seed_noise_train = 130_000 + 17 * n_train + run_index
            seed_noise_test = 140_000 + run_index
            seed_model = 150_000 + 17 * n_train + run_index
            seed_split = 160_000 + 17 * n_train + run_index

            clean_train, _ = sample_intersecting_spheres(
                n_train,
                args.D,
                seed_clean_train,
                args.radius,
                args.center_offset,
                args.component_prob,
            )
            clean_test, component_test = sample_intersecting_spheres(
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
            intersection_distance = distance_to_intersection_circle(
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
                    os.path.join(run_dir, "intersecting_spheres_overview.png"),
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
                f"[two-spheres] n={n_train:6d} run={run_index} "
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
        "n_list": np.asarray(n_list, dtype=np.int64),
    }
    output.pop("n_list_parsed", None)
    for name, values in arrays.items():
        output[f"{name}_all"] = values
        output[f"{name}_mean"] = values.mean(axis=1)
        output[f"{name}_std"] = (
            values.std(axis=1, ddof=1)
            if args.K > 1
            else np.zeros(len(n_list), dtype=np.float64)
        )

    output_npz = os.path.join(args.out_dir, "nsweep_results.npz")
    np.savez(output_npz, **output)
    print(f"saved: {output_npz}")


if __name__ == "__main__":
    main()
