#!/usr/bin/env python3
"""Build the paper OCTMNIST panel with examples, metrics table, and boxplot."""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from analyze_medmnist_anomaly import load_medmnist_xy_multi, per_sample_l2sq, predict_numpy
from run_circle_nsweep import DAE, add_scaled_gaussian_noise, parse_int_list
from run_medmnist_nsweep import load_medmnist_pool_multi, parse_split_list, sample_from_pool


DEFAULT_EXP = (
    "runs/medmnist_nsweep/"
    "octmnist_D784_sigma1_c1_m64_h256x128_K1_ep1000_lr0p001_n4000-4000_"
    "size28_normalonly_sigma1_smoke_valtest_ep1000_es_lr1e3"
)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp_dir", default=DEFAULT_EXP)
    p.add_argument("--n_train", type=int, default=4000)
    p.add_argument("--run", type=int, default=0)
    p.add_argument("--left_png", default="runs/latent_space_vis/octmnist_anomaly_recon_5x4.png")
    p.add_argument("--out_png", default="runs/latent_space_vis/octmnist_anomaly_combined.png")
    p.add_argument("--out_json", default="runs/latent_space_vis/octmnist_anomaly_metrics.json")
    args = p.parse_args()

    cfg = load_json(os.path.join(args.exp_dir, "config.json"))
    D, sigma, c = int(cfg["D"]), float(cfg["sigma"]), float(cfg["c"])
    labels = parse_int_list(str(cfg.get("train_labels", ""))) or None
    train_pool = load_medmnist_pool_multi(
        str(cfg["dataset"]), parse_split_list(cfg.get("train_splits", "train")), int(cfg["size"]),
        False, str(cfg["data_root"]), int(cfg.get("max_train", 0)), labels,
    )
    clean, y = load_medmnist_xy_multi(
        str(cfg["dataset"]), ["val", "test"], int(cfg["size"]), False,
        str(cfg["data_root"]), [0, 1, 2, 3],
    )

    seed_split = 10000 + 17 * args.n_train + args.run
    seed_model = 40000 + 17 * args.n_train + args.run
    ytr = sample_from_pool(train_pool, args.n_train, seed_split)
    center_mu = ytr.mean(axis=0, keepdims=True).astype(np.float32) if cfg.get("center_by_train_mean") else None
    noisy = add_scaled_gaussian_noise(clean, sigma, c, D, 777000 + args.run)
    noisy_fit = noisy - center_mu if center_mu is not None else noisy

    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    torch.manual_seed(seed_model)
    model = DAE(D, int(cfg["m"]), parse_int_list(cfg["hidden_dims"])).to(device)
    ckpt = os.path.join(args.exp_dir, f"n_{args.n_train}", f"run_{args.run}", "best_model.pt")
    model.load_state_dict(torch.load(ckpt, map_location=device))
    pred = predict_numpy(model, noisy_fit, device)
    if center_mu is not None:
        pred += center_mu
    error = per_sample_l2sq(pred, clean)

    names = {0: "CNV", 1: "DME", 2: "Drusen", 3: "Normal"}
    order = [0, 1, 2, 3]
    rows = []
    for label in order:
        mask = (y == label) | (y == 3)
        auc = None if label == 3 else float(roc_auc_score((y[mask] == label).astype(int), error[mask]))
        own = y == label
        rows.append({
            "group": names[label], "n": int(own.sum()),
            "median_error": float(np.median(error[own])), "auroc_vs_normal": auc,
        })
    abnormal = y != 3
    pooled_auc = float(roc_auc_score(abnormal.astype(int), error))
    pooled_ap = float(average_precision_score(abnormal.astype(int), error))
    rows.append({
        "group": "All pathology", "n": int(abnormal.sum()),
        "median_error": float(np.median(error[abnormal])), "auroc_vs_normal": pooled_auc,
    })
    metrics = {"sigma": sigma, "rows": rows, "pooled_auroc": pooled_auc, "pooled_auprc": pooled_ap}
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    fig, (ax_examples, ax_box) = plt.subplots(
        1, 2, figsize=(11.2, 5.3), gridspec_kw={"width_ratios": [1.05, 1.0]}
    )

    ax_examples.imshow(mpimg.imread(args.left_png))
    ax_examples.axis("off")
    ax_examples.set_title("(a) Reconstructions and residuals")

    data = [error[y == label] for label in order]
    colors = ["#d1495b", "#e07a5f", "#e9c46a", "#00798c"]
    boxes = ax_box.boxplot(
        data, tick_labels=[names[v] for v in order], showfliers=False,
        patch_artist=True, widths=0.55,
    )
    for patch, color in zip(boxes["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.72)
    for median in boxes["medians"]:
        median.set_color("black")
        median.set_linewidth(1.5)
    ax_box.set_title("(b) Residual score distributions")
    ax_box.set_ylabel("Per-sample squared error")
    ax_box.grid(alpha=0.22, axis="y")
    auc_lines = [
        f'CNV: {rows[0]["auroc_vs_normal"]:.3f}',
        f'DME: {rows[1]["auroc_vs_normal"]:.3f}',
        f'Drusen: {rows[2]["auroc_vs_normal"]:.3f}',
        f'All pathology: {pooled_auc:.3f}',
    ]
    ax_box.text(
        0.98, 0.97, "AUROC vs normal\n" + "\n".join(auc_lines),
        transform=ax_box.transAxes, ha="right", va="top", fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 4},
    )
    fig.subplots_adjust(left=0.02, right=0.985, top=0.92, bottom=0.12, wspace=0.18)
    fig.savefig(args.out_png, dpi=240)
    out_pdf = os.path.splitext(args.out_png)[0] + ".pdf"
    fig.savefig(out_pdf)
    plt.close(fig)
    print(args.out_json)
    print(args.out_png)
    print(out_pdf)


if __name__ == "__main__":
    main()
