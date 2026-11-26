#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from run_circle_nsweep import DAE, add_scaled_gaussian_noise, parse_int_list
from run_yaleb_nsweep import (
    load_yaleb_pool,
    load_yaleb_subject_pools,
    sample_from_pool,
    split_pool_random_image,
    split_subject_pools_balanced,
)


def _load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp_dir", type=str, required=True, help="Experiment root dir containing config.json and n_*/run_*.")
    p.add_argument("--n_train", type=int, required=True)
    p.add_argument("--run", type=int, default=0)
    p.add_argument("--num_show", type=int, default=8)
    p.add_argument("--out_png", type=str, default="")
    p.add_argument("--rows", type=str, default="clean,noisy,denoised,noisy-clean,denoised-clean")
    p.add_argument("--show_row_labels", action="store_true")
    p.add_argument("--title", type=str, default="")
    args = p.parse_args()

    cfg = _load_json(os.path.join(args.exp_dir, "config.json"))
    run_dir = os.path.join(args.exp_dir, f"n_{args.n_train}", f"run_{args.run}")
    summ_path = os.path.join(run_dir, "summary.json")
    ckpt_path = os.path.join(run_dir, "best_model.pt")
    if not os.path.exists(summ_path):
        raise FileNotFoundError(f"Missing summary: {summ_path}")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    summary = _load_json(summ_path)
    hidden_dims = parse_int_list(cfg["hidden_dims"])
    resize_h = int(cfg["resize_h"])
    resize_w = int(cfg["resize_w"])
    D = int(cfg["D"])
    sigma = float(cfg["sigma"])
    c = float(cfg["c"])
    n_test = int(cfg["n_test"])
    split_mode = cfg.get("split_mode", "heldout_subject")
    train_subjects = list(cfg["train_subjects_resolved"])
    test_subjects = list(cfg["test_subjects_resolved"])

    if split_mode == "heldout_subject":
        train_pool = load_yaleb_pool(
            data_root=cfg["data_root"],
            subjects=train_subjects,
            resize_h=resize_h,
            resize_w=resize_w,
            include_ambient=bool(cfg["include_ambient"]),
            max_items=int(cfg["max_train"]),
        )
        test_pool = load_yaleb_pool(
            data_root=cfg["data_root"],
            subjects=test_subjects,
            resize_h=resize_h,
            resize_w=resize_w,
            include_ambient=bool(cfg["include_ambient"]),
            max_items=int(cfg["max_test"]),
        )
    elif split_mode == "random_image":
        full_pool = load_yaleb_pool(
            data_root=cfg["data_root"],
            subjects=train_subjects,
            resize_h=resize_h,
            resize_w=resize_w,
            include_ambient=bool(cfg["include_ambient"]),
            max_items=0,
        )
        train_pool, test_pool = split_pool_random_image(
            full_pool,
            test_ratio=float(cfg["test_ratio"]),
            seed=12345,
        )
    elif split_mode == "balanced_subject_random":
        subject_pools = load_yaleb_subject_pools(
            data_root=cfg["data_root"],
            subjects=train_subjects,
            resize_h=resize_h,
            resize_w=resize_w,
            include_ambient=bool(cfg["include_ambient"]),
        )
        train_pool, test_pool = split_subject_pools_balanced(
            subject_pools,
            test_ratio=float(cfg["test_ratio"]),
            seed=12345,
        )
    else:
        raise ValueError(f"Unknown split_mode: {split_mode}")

    k = int(args.run)
    n_train = int(args.n_train)
    seed_split = 10000 + 17 * n_train + k
    seed_test = 900000 + k
    seed_noise_te = 300000 + k
    seed_model = 40000 + 17 * n_train + k

    torch.manual_seed(seed_model)
    np.random.seed(seed_model)

    ytr = sample_from_pool(train_pool, n=n_train, seed=seed_split)
    yte = sample_from_pool(test_pool, n=n_test, seed=seed_test)
    xte = add_scaled_gaussian_noise(yte, sigma=sigma, c=c, D=D, seed=seed_noise_te)
    center_mu = ytr.mean(axis=0, keepdims=True).astype(np.float32) if bool(cfg["center_by_train_mean"]) else None
    if center_mu is not None:
        xte_fit = xte - center_mu
    else:
        xte_fit = xte

    model = DAE(D=D, m=int(cfg["m"]), hidden_dims=hidden_dims)
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()

    with torch.no_grad():
        yhat = model(torch.from_numpy(xte_fit.astype(np.float32))).cpu().numpy()
    if center_mu is not None:
        yhat = yhat + center_mu

    num_show = min(int(args.num_show), len(yte))
    y = yte[:num_show].reshape(num_show, resize_h, resize_w)
    x = xte[:num_show].reshape(num_show, resize_h, resize_w)
    yh = yhat[:num_show].reshape(num_show, resize_h, resize_w)
    noise_res = x - y
    denoise_res = yh - y
    res_lim = float(max(np.abs(noise_res).max(), np.abs(denoise_res).max(), 1e-6))

    valid_rows = {"clean", "noisy", "denoised", "noisy-clean", "denoised-clean"}
    rows = [s.strip() for s in str(args.rows).split(",") if s.strip()]
    if not rows:
        raise ValueError("--rows must be non-empty.")
    bad = [r for r in rows if r not in valid_rows]
    if bad:
        raise ValueError(f"Invalid rows: {bad}. Valid rows: {sorted(valid_rows)}")

    row_map = {
        "clean": (y, "gray", 0.0, 1.0),
        "noisy": (x, "gray", 0.0, 1.0),
        "denoised": (yh, "gray", 0.0, 1.0),
        "noisy-clean": (noise_res, "bwr", -res_lim, res_lim),
        "denoised-clean": (denoise_res, "bwr", -res_lim, res_lim),
    }

    n_rows = len(rows)
    fig, axes = plt.subplots(n_rows, num_show, figsize=(1.8 * num_show, 1.8 * n_rows))
    axes = np.asarray(axes, dtype=object)
    if axes.ndim == 1:
        axes = axes.reshape(n_rows, num_show)

    for i, row_name in enumerate(rows):
        arr, cmap, vmin, vmax = row_map[row_name]
        for j in range(num_show):
            ax = axes[i, j]
            panel = arr[j]
            if cmap == "gray":
                ax.imshow(np.clip(panel, 0.0, 1.0), cmap=cmap, vmin=vmin, vmax=vmax)
            else:
                ax.imshow(panel, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            if args.show_row_labels and j == 0:
                ax.set_ylabel(row_name, fontsize=10)

    title = args.title.strip()
    if title:
        fig.suptitle(title, fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
    else:
        fig.tight_layout()

    out_png = args.out_png or os.path.join(run_dir, "reconstruction_grid.png")
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(out_png)


if __name__ == "__main__":
    main()
