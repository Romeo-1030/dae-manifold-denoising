#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
from collections import defaultdict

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


def _parse_label_filter(text: str):
    return parse_int_list(text) if str(text).strip() else None


def load_medmnist_xy_multi(
    dataset_name: str,
    splits: list[str],
    size: int,
    download: bool,
    data_root: str,
    allowed_labels: list[int] | None = None,
):
    import medmnist

    key = dataset_name.lower()
    info = medmnist.INFO[key]
    py_class = getattr(medmnist, info["python_class"])
    xs, ys = [], []
    for sp in splits:
        ds = py_class(split=sp, download=download, size=size, root=data_root)
        x = np.asarray(ds.imgs).astype(np.float32) / 255.0
        y = np.asarray(ds.labels).reshape(-1).astype(np.int64)
        if allowed_labels is not None:
            mask = np.isin(y, np.asarray(sorted(set(int(v) for v in allowed_labels)), dtype=np.int64))
            x, y = x[mask], y[mask]
        if x.ndim == 3:
            x = x[..., None]
        x = x.reshape(x.shape[0], -1)
        xs.append(x.astype(np.float32, copy=False))
        ys.append(y)
    x_all = np.concatenate(xs, axis=0) if len(xs) > 1 else xs[0]
    y_all = np.concatenate(ys, axis=0) if len(ys) > 1 else ys[0]
    return x_all, y_all


def predict_numpy(model, x_np: np.ndarray, device: str) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(x_np.astype(np.float32)).to(device)).cpu().numpy().astype(np.float32)


def per_sample_l2sq(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sum((a - b) ** 2, axis=1).astype(np.float64)


def main():
    p = argparse.ArgumentParser(description="Compare class-wise reconstruction errors for a MedMNIST checkpoint.")
    p.add_argument("--exp_dir", type=str, required=True)
    p.add_argument("--n_train", type=int, required=True)
    p.add_argument("--run", type=int, default=0)
    p.add_argument("--eval_splits", type=str, default="val,test")
    p.add_argument("--eval_labels", type=str, default="0,1,2,3")
    p.add_argument("--download", action="store_true")
    p.add_argument("--out_json", type=str, default="")
    p.add_argument("--out_png", type=str, default="")
    p.add_argument("--plot_mode", choices=["both", "noisy_only"], default="both")
    p.add_argument("--label_fs", type=float, default=15.0)
    p.add_argument("--title_fs", type=float, default=18.0)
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
    sigma = float(cfg["sigma"])
    c = float(cfg["c"])
    eval_splits = parse_split_list(args.eval_splits)
    eval_labels = _parse_label_filter(args.eval_labels)

    train_pool = load_medmnist_pool_multi(
        dataset_name=str(cfg["dataset"]),
        splits=parse_split_list(str(cfg.get("train_splits", "train"))),
        size=int(cfg["size"]),
        download=args.download,
        data_root=str(cfg["data_root"]),
        max_items=int(cfg.get("max_train", 0)),
        allowed_labels=_parse_label_filter(str(cfg.get("train_labels", ""))),
    )
    x_eval_clean, y_eval = load_medmnist_xy_multi(
        dataset_name=str(cfg["dataset"]),
        splits=eval_splits,
        size=int(cfg["size"]),
        download=args.download,
        data_root=str(cfg["data_root"]),
        allowed_labels=eval_labels,
    )

    k = int(args.run)
    n_train = int(args.n_train)
    seed_split = 10000 + 17 * n_train + k
    seed_model = 40000 + 17 * n_train + k
    seed_noise_eval = 777000 + k

    torch.manual_seed(seed_model)
    np.random.seed(seed_model)

    ytr = sample_from_pool(train_pool, n=n_train, seed=seed_split)
    center_mu = ytr.mean(axis=0, keepdims=True).astype(np.float32) if bool(cfg.get("center_by_train_mean", False)) else None

    x_eval_noisy = add_scaled_gaussian_noise(x_eval_clean, sigma=sigma, c=c, D=D, seed=seed_noise_eval)
    x_clean_fit = x_eval_clean - center_mu if center_mu is not None else x_eval_clean
    x_noisy_fit = x_eval_noisy - center_mu if center_mu is not None else x_eval_noisy

    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    model = DAE(D=D, m=int(cfg["m"]), hidden_dims=hidden_dims).to(device)
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)

    pred_clean = predict_numpy(model, x_clean_fit, device=device)
    pred_noisy = predict_numpy(model, x_noisy_fit, device=device)
    if center_mu is not None:
        pred_clean = pred_clean + center_mu
        pred_noisy = pred_noisy + center_mu

    err_clean = per_sample_l2sq(pred_clean, x_eval_clean)
    err_noisy = per_sample_l2sq(pred_noisy, x_eval_clean)

    label_names = {
        0: "CNV",
        1: "DME",
        2: "Drusen",
        3: "Normal",
    }
    by_class = {}
    abnormal_mask = (y_eval != 3).astype(np.int64)
    try:
        from sklearn.metrics import roc_auc_score  # type: ignore

        auroc_clean = float(roc_auc_score(abnormal_mask, err_clean))
        auroc_noisy = float(roc_auc_score(abnormal_mask, err_noisy))
    except Exception:
        auroc_clean = None
        auroc_noisy = None

    for lab in sorted(np.unique(y_eval)):
        mask = y_eval == lab
        by_class[int(lab)] = {
            "label_name": label_names.get(int(lab), str(int(lab))),
            "count": int(mask.sum()),
            "clean_recon_mean": float(np.mean(err_clean[mask])),
            "clean_recon_median": float(np.median(err_clean[mask])),
            "noisy_denoise_mean": float(np.mean(err_noisy[mask])),
            "noisy_denoise_median": float(np.median(err_noisy[mask])),
        }

    out = {
        "exp_dir": args.exp_dir,
        "n_train": int(args.n_train),
        "run": int(args.run),
        "dataset": str(cfg["dataset"]),
        "sigma": sigma,
        "eval_splits": eval_splits,
        "eval_labels": eval_labels,
        "checkpoint_summary_best_eval": float(summary["best_eval"]),
        "checkpoint_summary_err_noisy": float(summary["err_noisy"]),
        "auroc_clean_recon_abnormal_vs_normal": auroc_clean,
        "auroc_noisy_denoise_abnormal_vs_normal": auroc_noisy,
        "by_class": by_class,
    }

    out_json = args.out_json or os.path.join(args.exp_dir, f"anomaly_eval_n{args.n_train}_run{args.run}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    order = [lab for lab in [0, 1, 2, 3] if lab in set(int(v) for v in np.unique(y_eval))]
    clean_data = [err_clean[y_eval == lab] for lab in order]
    noisy_data = [err_noisy[y_eval == lab] for lab in order]
    xticklabels = [label_names.get(lab, str(lab)) for lab in order]

    if args.plot_mode == "both":
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        axes[0].boxplot(clean_data, labels=xticklabels, showfliers=False)
        axes[0].set_title("Clean Reconstruction Error by Class", fontsize=args.title_fs)
        axes[0].set_ylabel("Per-sample squared error", fontsize=args.label_fs)
        axes[0].grid(alpha=0.25, axis="y")
        axes[0].tick_params(axis="both", labelsize=args.label_fs - 1)

        axes[1].boxplot(noisy_data, labels=xticklabels, showfliers=False)
        axes[1].set_title("Noisy Denoising Error by Class", fontsize=args.title_fs)
        axes[1].set_ylabel("Per-sample squared error", fontsize=args.label_fs)
        axes[1].grid(alpha=0.25, axis="y")
        axes[1].tick_params(axis="both", labelsize=args.label_fs - 1)
        fig.tight_layout()
    else:
        fig, ax = plt.subplots(1, 1, figsize=(7.2, 5.2))
        ax.boxplot(noisy_data, labels=xticklabels, showfliers=False)
        ax.set_title("Noisy Denoising Error by Class", fontsize=args.title_fs)
        ax.set_ylabel("Per-sample squared error", fontsize=args.label_fs)
        ax.grid(alpha=0.25, axis="y")
        ax.tick_params(axis="both", labelsize=args.label_fs - 1)
        fig.tight_layout()

    out_png = args.out_png or os.path.join(args.exp_dir, f"anomaly_eval_n{args.n_train}_run{args.run}.png")
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    print(out_json)
    print(out_png)


if __name__ == "__main__":
    main()
