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
from run_medmnist_nsweep import parse_split_list
from analyze_medmnist_anomaly import load_medmnist_xy_multi


def _load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _infer_hw(D: int):
    side = int(round(np.sqrt(D)))
    if side * side != D:
        raise ValueError(f"Cannot infer image size from D={D}.")
    return side, side


def _pick_per_class(y: np.ndarray, classes: list[int], per_class: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx_all = []
    for lab in classes:
        idx = np.where(y == lab)[0]
        if len(idx) < per_class:
            raise ValueError(f"Label {lab} has only {len(idx)} samples, need {per_class}.")
        pick = rng.choice(idx, size=per_class, replace=False)
        idx_all.extend(int(v) for v in pick)
    return np.asarray(idx_all, dtype=np.int64)


def main():
    p = argparse.ArgumentParser(description="Visualize MedMNIST anomaly reconstructions with fixed samples per class.")
    p.add_argument("--exp_dir", type=str, required=True)
    p.add_argument("--n_train", type=int, required=True)
    p.add_argument("--run", type=int, default=0)
    p.add_argument("--eval_splits", type=str, default="val,test")
    p.add_argument("--classes", type=str, default="0,1,2,3")
    p.add_argument("--per_class", type=int, default=1)
    p.add_argument("--seed_vis", type=int, default=123)
    p.add_argument("--download", action="store_true")
    p.add_argument("--out_png", type=str, default="")
    p.add_argument("--row_label_fs", type=float, default=16.0)
    p.add_argument("--col_label_fs", type=float, default=15.0)
    p.add_argument(
        "--compact_rows",
        action="store_true",
        help="Omit the injected-noise row and keep clean, noisy, denoised, and residual rows.",
    )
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

    D = int(cfg["D"])
    H, W = _infer_hw(D)
    sigma = float(cfg["sigma"])
    c = float(cfg["c"])
    hidden_dims = parse_int_list(cfg["hidden_dims"])
    classes = [int(s.strip()) for s in args.classes.split(",") if s.strip()]

    train_x, _ = load_medmnist_xy_multi(
        dataset_name=str(cfg["dataset"]),
        splits=parse_split_list(str(cfg.get("train_splits", "train"))),
        size=int(cfg["size"]),
        download=args.download,
        data_root=str(cfg["data_root"]),
        allowed_labels=[int(v) for v in parse_int_list(str(cfg.get("train_labels", "")))] if str(cfg.get("train_labels", "")).strip() else None,
    )
    eval_x, eval_y = load_medmnist_xy_multi(
        dataset_name=str(cfg["dataset"]),
        splits=parse_split_list(args.eval_splits),
        size=int(cfg["size"]),
        download=args.download,
        data_root=str(cfg["data_root"]),
        allowed_labels=classes,
    )

    k = int(args.run)
    n_train = int(args.n_train)
    seed_split = 10000 + 17 * n_train + k
    seed_model = 40000 + 17 * n_train + k
    seed_noise = 777000 + k

    torch.manual_seed(seed_model)
    np.random.seed(seed_model)

    rng = np.random.default_rng(seed_split)
    if len(train_x) < n_train:
        raise ValueError(f"Train pool has only {len(train_x)} samples, need {n_train}.")
    idx_tr = rng.choice(len(train_x), size=n_train, replace=False)
    ytr = train_x[idx_tr]
    center_mu = ytr.mean(axis=0, keepdims=True).astype(np.float32) if bool(cfg.get("center_by_train_mean", False)) else None

    idx_show = _pick_per_class(eval_y, classes=classes, per_class=int(args.per_class), seed=int(args.seed_vis))
    clean = eval_x[idx_show].astype(np.float32, copy=False)
    labels = eval_y[idx_show]
    noisy = add_scaled_gaussian_noise(clean, sigma=sigma, c=c, D=D, seed=seed_noise)
    noisy_fit = noisy - center_mu if center_mu is not None else noisy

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
        denoised = model(torch.from_numpy(noisy_fit.astype(np.float32)).to(device)).cpu().numpy()
    if center_mu is not None:
        denoised = denoised + center_mu

    num_show = clean.shape[0]
    y = clean.reshape(num_show, H, W)
    x = noisy.reshape(num_show, H, W)
    yh = denoised.reshape(num_show, H, W)
    noise_res = x - y
    denoise_res = yh - y
    res_lim = float(max(np.abs(noise_res).max(), np.abs(denoise_res).max(), 1e-6))

    label_names = {0: "CNV", 1: "DME", 2: "Drusen", 3: "Normal"}
    if args.compact_rows:
        row_titles = ["Clean", "Noisy", "Denoised", "Residual"]
        panel_rows = [y, x, yh, denoise_res]
    else:
        row_titles = ["Clean", "Noisy", "Denoised", "Injected noise", "Residual"]
        panel_rows = [y, x, yh, noise_res, denoise_res]
    fig, axes = plt.subplots(
        len(row_titles), num_show,
        figsize=(2.4 * num_show, 2.08 * len(row_titles)),
        squeeze=False,
    )
    for j in range(num_show):
        panels = [row[j] for row in panel_rows]
        for i, panel in enumerate(panels):
            ax = axes[i, j]
            if row_titles[i] != "Residual" and row_titles[i] != "Injected noise":
                ax.imshow(np.clip(panel, 0.0, 1.0), cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
            else:
                ax.imshow(panel, cmap="bwr", vmin=-res_lim, vmax=res_lim, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(row_titles[i], fontsize=args.row_label_fs)
            if i == 0:
                ax.set_title(label_names.get(int(labels[j]), str(int(labels[j]))), fontsize=args.col_label_fs)

    fig.tight_layout()

    out_png = args.out_png or os.path.join(
        "runs",
        "latent_space_vis",
        f"{str(cfg['dataset']).lower()}_anomaly_recon_5x{num_show}.png",
    )
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(out_png)


if __name__ == "__main__":
    main()
