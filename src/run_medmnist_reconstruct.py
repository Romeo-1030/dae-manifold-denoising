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
from run_medmnist_nsweep import load_medmnist_pool_multi, parse_split_list, sample_from_pool


def _load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _infer_hw(D: int):
    side = int(round(np.sqrt(D)))
    if side * side != D:
        raise ValueError(f"Cannot infer image size from D={D}.")
    return side, side


def _parse_label_filter(text: str):
    return parse_int_list(text) if str(text).strip() else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp_dir", type=str, required=True, help="Experiment root dir containing config.json and n_*/run_*.")
    p.add_argument("--n_train", type=int, required=True)
    p.add_argument("--run", type=int, default=0)
    p.add_argument("--num_show", type=int, default=10)
    p.add_argument("--seed_vis", type=int, default=123)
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
    D = int(cfg["D"])
    H, W = _infer_hw(D)
    sigma = float(cfg["sigma"])
    c = float(cfg["c"])
    n_test = int(cfg["n_test"])

    train_pool = load_medmnist_pool_multi(
        dataset_name=str(cfg["dataset"]),
        splits=parse_split_list(str(cfg.get("train_splits", "train"))),
        size=int(cfg["size"]),
        download=False,
        data_root=str(cfg["data_root"]),
        max_items=int(cfg.get("max_train", 0)),
        allowed_labels=_parse_label_filter(str(cfg.get("train_labels", ""))),
    )
    test_pool = load_medmnist_pool_multi(
        dataset_name=str(cfg["dataset"]),
        splits=parse_split_list(str(cfg.get("test_splits", "test"))),
        size=int(cfg["size"]),
        download=False,
        data_root=str(cfg["data_root"]),
        max_items=int(cfg.get("max_test", 0)),
        allowed_labels=_parse_label_filter(str(cfg.get("test_labels", ""))),
    )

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
    center_mu = ytr.mean(axis=0, keepdims=True).astype(np.float32) if bool(cfg.get("center_by_train_mean", False)) else None
    xte_fit = xte - center_mu if center_mu is not None else xte

    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    model = DAE(D=D, m=int(cfg["m"]), hidden_dims=hidden_dims).to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    with torch.no_grad():
        yhat = model(torch.from_numpy(xte_fit.astype(np.float32)).to(device)).cpu().numpy()
    if center_mu is not None:
        yhat = yhat + center_mu

    rng = np.random.default_rng(args.seed_vis)
    num_show = min(int(args.num_show), len(yte))
    idx = rng.choice(len(yte), size=num_show, replace=False)

    y = yte[idx].reshape(num_show, H, W)
    x = xte[idx].reshape(num_show, H, W)
    yh = yhat[idx].reshape(num_show, H, W)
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
    fig, axes = plt.subplots(n_rows, num_show, figsize=(2.0 * num_show, 1.9 * n_rows), squeeze=False)
    for i, row_name in enumerate(rows):
        arr, cmap, vmin, vmax = row_map[row_name]
        for j in range(num_show):
            ax = axes[i, j]
            panel = arr[j]
            if cmap == "gray":
                ax.imshow(np.clip(panel, 0.0, 1.0), cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
            else:
                ax.imshow(panel, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if args.show_row_labels and j == 0:
                ax.set_ylabel(row_name, fontsize=11)

    title = args.title.strip()
    if title:
        fig.suptitle(title, fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
    else:
        fig.tight_layout()

    out_png = args.out_png or os.path.join("runs", "latent_space_vis", f"{str(cfg['dataset']).lower()}_sigma{str(sigma).replace('.', 'p')}_recon_5x{num_show}.png")
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(out_png)


if __name__ == "__main__":
    main()
