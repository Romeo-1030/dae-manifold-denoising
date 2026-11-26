#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset.genus_implicit import sample_genus2_implicit
from dataset.swissroll import sample_swissroll
from run_circle_nsweep import DAE, add_scaled_gaussian_noise, sample_clean_manifold


@dataclass
class ExampleSpec:
    label: str
    run_dir: str


DEFAULT_SPECS = [
    ExampleSpec(
        label="Sphere",
        run_dir=(
            "runs/sphere_nsweep/"
            "sphere_D6_d2_sigma0p14935_c1_m3_h128x64x32_K5_ep200_lr0p003_n500-15000_"
            "sphere_d2_m3_h128x64x32_n500_15000_K5_ep200_lr3e3"
        ),
    ),
    ExampleSpec(
        label="Genus-2",
        run_dir=(
            "runs/genus_nsweep/"
            "genus2_D3_d2_sigma0p150787_c1_m3_h128x64x32_K5_ep150_lr0p001_n500-40000_"
            "a2p8_clevel1_box3p2_genus2_m3_h128x64x32_n500_40000_K5_ep150_lr1e3"
        ),
    ),
    ExampleSpec(
        label="Swiss Roll",
        run_dir=(
            "runs/swissroll_nsweep/"
            "swissroll_D3_d2_sigma0p259257_c1_t1p5-4p5pi_h-1-1_m4_h128x64x32_K5_ep150_lr0p001_"
            "n500-15000_swissroll_m4_h128x64x32_n500_15000_K5_ep150_lr1e3"
        ),
    ),
]


def choose_best_run(exp_dir: str) -> tuple[str, dict, int]:
    cfg_path = os.path.join(exp_dir, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    n_train = max(int(x) for x in cfg["n_list_parsed"])
    n_dir = os.path.join(exp_dir, f"n_{n_train}")
    best_summary = None
    best_js = None
    for run_name in sorted(os.listdir(n_dir)):
        summary_path = os.path.join(n_dir, run_name, "summary.json")
        if not os.path.exists(summary_path):
            continue
        with open(summary_path, "r", encoding="utf-8") as f:
            js = json.load(f)
        if best_js is None or float(js["best_eval"]) < float(best_js["best_eval"]):
            best_js = js
            best_summary = summary_path
    if best_summary is None or best_js is None:
        raise FileNotFoundError(f"No summary.json found under {n_dir}")
    return best_summary, cfg, n_train


def load_model(cfg: dict, ckpt_path: str, device: str) -> DAE:
    model = DAE(
        D=int(cfg["D"]),
        m=int(cfg["m"]),
        hidden_dims=[int(x) for x in cfg["hidden_dims_parsed"]],
    )
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def make_sphere_data(cfg: dict, n_points: int, run_idx: int, n_train: int) -> tuple[np.ndarray, np.ndarray]:
    y = sample_clean_manifold(
        n=n_points,
        D=int(cfg["D"]),
        d=int(cfg["d"]),
        manifold=str(cfg["manifold"]),
        seed=999,
        circle_embed_matrix=None,
    ).astype(np.float32)
    x = add_scaled_gaussian_noise(
        y,
        sigma=float(cfg["sigma"]),
        c=float(cfg["c"]),
        D=int(cfg["D"]),
        seed=30000 + 17 * int(n_train) + int(run_idx),
    )
    return y, x


def make_genus_data(
    cfg: dict, n_points: int, run_idx: int, n_train: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y3_raw = sample_genus2_implicit(
        n=n_points,
        seed=999,
        a=float(cfg["a"]),
        c_level=float(cfg["c_level"]),
        box_radius=float(cfg["box_radius"]),
        band=float(cfg["band"]),
        project_steps=int(cfg["project_steps"]),
        batch_size=int(cfg["sample_batch"]),
        axis_normalize=False,
    ).astype(np.float32)
    scale = np.max(np.abs(y3_raw), axis=0, keepdims=True) + 1e-12
    y3 = y3_raw / scale
    y = np.zeros((n_points, int(cfg["D"])), dtype=np.float32)
    y[:, :3] = y3
    x = add_scaled_gaussian_noise(
        y,
        sigma=float(cfg["sigma"]),
        c=float(cfg["c"]),
        D=int(cfg["D"]),
        seed=30000 + 17 * int(n_train) + int(run_idx),
    )
    scale_full = np.ones((1, int(cfg["D"])), dtype=np.float32)
    scale_full[:, :3] = scale.astype(np.float32)
    return y, x, scale_full


def make_swissroll_data(cfg: dict, n_points: int, run_idx: int, n_train: int) -> tuple[np.ndarray, np.ndarray]:
    y = sample_swissroll(
        n=n_points,
        D=int(cfg["D"]),
        seed=999,
        t_min_pi=float(cfg["t_min_pi"]),
        t_max_pi=float(cfg["t_max_pi"]),
        h_min=float(cfg["h_min"]),
        h_max=float(cfg["h_max"]),
        axis_normalize=not bool(cfg.get("disable_axis_normalize", False)),
    ).astype(np.float32)
    x = add_scaled_gaussian_noise(
        y,
        sigma=float(cfg["sigma"]),
        c=float(cfg["c"]),
        D=int(cfg["D"]),
        seed=30000 + 17 * int(n_train) + int(run_idx),
    )
    return y, x


def color_values(label: str, y: np.ndarray) -> np.ndarray:
    z = y[:, :3]
    if label == "Sphere":
        return z[:, 2]
    if label == "Genus-2":
        return np.arctan2(z[:, 1], z[:, 0])
    return np.arctan2(z[:, 2], z[:, 0])


def set_equal_3d(ax: plt.Axes, pts3: np.ndarray) -> None:
    mins = pts3.min(axis=0)
    maxs = pts3.max(axis=0)
    ctr = 0.5 * (mins + maxs)
    rad = 0.5 * np.max(maxs - mins)
    if rad <= 0:
        rad = 1.0
    ax.set_xlim(ctr[0] - rad, ctr[0] + rad)
    ax.set_ylim(ctr[1] - rad, ctr[1] + rad)
    ax.set_zlim(ctr[2] - rad, ctr[2] + rad)
    try:
        ax.set_box_aspect((1, 1, 1))
    except Exception:
        pass


def project_2d(label: str, pts3: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if label == "Sphere":
        return pts3[:, 0], pts3[:, 2]
    if label == "Genus-2":
        return pts3[:, 0], pts3[:, 1]
    return pts3[:, 0], pts3[:, 2]


def set_equal_2d(ax: plt.Axes, xs: np.ndarray, ys: np.ndarray, pad_scale: float = 1.0) -> None:
    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())
    x_ctr = 0.5 * (x_min + x_max)
    y_ctr = 0.5 * (y_min + y_max)
    rad = 0.5 * max(x_max - x_min, y_max - y_min) * pad_scale
    if rad <= 0:
        rad = 1.0
    ax.set_xlim(x_ctr - rad, x_ctr + rad)
    ax.set_ylim(y_ctr - rad, y_ctr + rad)
    ax.set_aspect("equal", adjustable="box")


def style_2d(ax: plt.Axes) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for spine in ax.spines.values():
        spine.set_visible(False)


def fixed_range_for_2d(label: str, cfg: dict, xs: np.ndarray, ys: np.ndarray) -> tuple[float, float, float, float] | None:
    return None


def pad_scale_for_2d(label: str) -> float:
    if label == "Genus-2":
        return 1.32
    if label == "Swiss Roll":
        return 1.06
    return 1.02


def main() -> None:
    p = argparse.ArgumentParser(description="Create synthetic clean/noisy/denoised overview figure.")
    p.add_argument(
        "--out_png",
        type=str,
        default="runs/latent_space_vis/synthetic_recon_overview_3x3.png",
    )
    p.add_argument("--n_plot", type=int, default=2000)
    p.add_argument("--cmap", type=str, default="viridis")
    p.add_argument("--title_fs", type=float, default=18.0)
    p.add_argument("--label_fs", type=float, default=18.0)
    p.add_argument("--projection", choices=["3d", "2d"], default="3d")
    args = p.parse_args()

    device = (
        "cuda" if torch.cuda.is_available()
        else "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        else "cpu"
    )

    fig = plt.figure(figsize=(12, 12))
    col_titles = ["Clean", "Noisy", "Denoised"]

    for row, spec in enumerate(DEFAULT_SPECS):
        best_summary, cfg, n_train = choose_best_run(spec.run_dir)
        run_dir = os.path.dirname(best_summary)
        run_idx = int(os.path.basename(run_dir).split("_")[-1])
        n_points = min(int(cfg.get("n_test", args.n_plot)), int(args.n_plot))
        if spec.label == "Sphere":
            clean, noisy = make_sphere_data(cfg, n_points=n_points, run_idx=run_idx, n_train=n_train)
        elif spec.label == "Genus-2":
            clean, noisy, genus_scale = make_genus_data(
                cfg, n_points=n_points, run_idx=run_idx, n_train=n_train
            )
        else:
            clean, noisy = make_swissroll_data(cfg, n_points=n_points, run_idx=run_idx, n_train=n_train)

        model = load_model(cfg, os.path.join(run_dir, "best_model.pt"), device=device)
        with torch.no_grad():
            denoised = model(torch.from_numpy(noisy).to(device)).cpu().numpy()

        if spec.label == "Genus-2":
            clean = clean * genus_scale
            noisy = noisy * genus_scale
            denoised = denoised * genus_scale

        colors = color_values(spec.label, clean)
        pts_list = [clean[:, :3], noisy[:, :3], denoised[:, :3]]

        for col, pts3 in enumerate(pts_list):
            if args.projection == "3d":
                ax = fig.add_subplot(3, 3, row * 3 + col + 1, projection="3d")
                ax.scatter(pts3[:, 0], pts3[:, 1], pts3[:, 2], c=colors, cmap=args.cmap, s=3, alpha=0.9)
                set_equal_3d(ax, clean[:, :3])
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_zticks([])
                ax.set_xlabel("")
                ax.set_ylabel("")
                ax.set_zlabel("")
                ax.view_init(elev=18, azim=-60)
            else:
                ax = fig.add_subplot(3, 3, row * 3 + col + 1)
                xs, ys = project_2d(spec.label, pts3)
                clean_xs, clean_ys = project_2d(spec.label, clean[:, :3])
                ax.scatter(xs, ys, c=colors, cmap=args.cmap, s=6, alpha=0.9, linewidths=0)
                fixed_range = fixed_range_for_2d(spec.label, cfg, clean_xs, clean_ys)
                if fixed_range is not None:
                    x0, x1, y0, y1 = fixed_range
                    ax.set_xlim(x0, x1)
                    ax.set_ylim(y0, y1)
                    ax.set_aspect("equal", adjustable="box")
                else:
                    set_equal_2d(ax, clean_xs, clean_ys, pad_scale=pad_scale_for_2d(spec.label))
                style_2d(ax)
            if row == 0:
                ax.set_title(col_titles[col], fontsize=args.title_fs)
            if col == 0:
                if args.projection == "3d":
                    ax.text2D(
                        -0.15,
                        0.5,
                        spec.label,
                        transform=ax.transAxes,
                        rotation=90,
                        va="center",
                        ha="center",
                        fontsize=args.label_fs,
                    )
                else:
                    ax.text(
                        -0.15,
                        0.5,
                        spec.label,
                        transform=ax.transAxes,
                        rotation=90,
                        va="center",
                        ha="center",
                        fontsize=args.label_fs,
                    )

    fig.tight_layout()
    out_dir = os.path.dirname(args.out_png)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(args.out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {args.out_png}")


if __name__ == "__main__":
    main()
