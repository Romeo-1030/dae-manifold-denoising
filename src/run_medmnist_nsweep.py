#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from run_circle_nsweep import (
    DAE,
    _fmt_float,
    add_scaled_gaussian_noise,
    eval_per_sample_l2sq,
    parse_int_list,
    plot_loss_curves,
)


def build_auto_out_dir(args, n_list, hidden_dims, D: int):
    n_min = int(min(n_list))
    n_max = int(max(n_list))
    h_tag = "x".join(str(int(h)) for h in hidden_dims)
    exp = (
        f"{args.dataset}_D{int(D)}"
        f"_sigma{_fmt_float(float(args.sigma))}"
        f"_c{_fmt_float(float(args.c))}"
        f"_m{int(args.m)}"
        f"_h{h_tag}"
        f"_K{int(args.K)}"
        f"_ep{int(args.epochs)}"
        f"_lr{_fmt_float(float(args.lr))}"
        f"_n{n_min}-{n_max}"
        f"_size{int(args.size)}"
    )
    if args.exp_suffix:
        exp = f"{exp}_{args.exp_suffix}"
    return os.path.join("runs", "medmnist_nsweep", exp)


def parse_split_list(text: str) -> list[str]:
    parts = [s.strip().lower() for s in str(text).split(",") if s.strip()]
    if not parts:
        raise ValueError("Expected a non-empty comma-separated split list.")
    valid = {"train", "val", "test"}
    bad = [s for s in parts if s not in valid]
    if bad:
        raise ValueError(f"Invalid split(s) {bad}; expected subset of {sorted(valid)}.")
    return parts


def make_loss_fn(loss_type: str):
    if loss_type == "mean":
        return lambda out, tgt: (out - tgt).pow(2).mean(dim=1).mean()
    return lambda out, tgt: (out - tgt).pow(2).sum(dim=1).mean()


def eval_per_sample_l2sq_np(
    model,
    x_np: np.ndarray,
    y_np: np.ndarray,
    device: str,
    center_mu: np.ndarray | None = None,
) -> float:
    if center_mu is not None:
        x_np = x_np - center_mu
        y_np = y_np - center_mu
    return eval_per_sample_l2sq(
        model,
        torch.from_numpy(x_np.astype(np.float32)),
        torch.from_numpy(y_np.astype(np.float32)),
        device=device,
    )


def load_medmnist_pool(
    dataset_name: str,
    split: str,
    size: int,
    download: bool,
    data_root: str,
    max_items: int,
    allowed_labels: list[int] | None = None,
) -> np.ndarray:
    try:
        import medmnist
    except ImportError as e:
        raise ImportError(
            "medmnist is required. Install with: conda run -n dae python -m pip install medmnist"
        ) from e

    info = medmnist.INFO
    key = dataset_name.lower()
    if key not in info:
        raise ValueError(f"Unknown MedMNIST dataset: {dataset_name}")
    py_class = getattr(medmnist, info[key]["python_class"])
    ds = py_class(split=split, download=download, size=size, root=data_root)
    x = np.asarray(ds.imgs)
    y = np.asarray(ds.labels).reshape(-1).astype(np.int64)
    if allowed_labels is not None:
        allowed = np.asarray(sorted(set(int(v) for v in allowed_labels)), dtype=np.int64)
        mask = np.isin(y, allowed)
        x = x[mask]
    x = x.astype(np.float32) / 255.0
    if x.ndim == 3:
        x = x[..., None]
    x = x.reshape(x.shape[0], -1)
    if max_items > 0:
        x = x[:max_items]
    return x.astype(np.float32, copy=False)


def load_medmnist_pool_multi(
    dataset_name: str,
    splits: list[str],
    size: int,
    download: bool,
    data_root: str,
    max_items: int,
    allowed_labels: list[int] | None = None,
) -> np.ndarray:
    pools = [
        load_medmnist_pool(
            dataset_name=dataset_name,
            split=sp,
            size=size,
            download=download,
            data_root=data_root,
            max_items=0,
            allowed_labels=allowed_labels,
        )
        for sp in splits
    ]
    x = np.concatenate(pools, axis=0) if len(pools) > 1 else pools[0]
    if max_items > 0:
        x = x[:max_items]
    return x.astype(np.float32, copy=False)


def sample_from_pool(pool: np.ndarray, n: int, seed: int) -> np.ndarray:
    if pool.ndim != 2:
        raise ValueError(f"Expected 2D pool [N, D], got shape={pool.shape}.")
    rng = np.random.default_rng(seed)
    if len(pool) >= n:
        idx = rng.choice(len(pool), size=n, replace=False)
    else:
        idx = rng.choice(len(pool), size=n, replace=True)
    return pool[idx].astype(np.float32, copy=False)


def eval_loader_loss(model, loader, device: str, loss_fn) -> float:
    model.eval()
    s = 0.0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            s += loss_fn(model(xb), yb).item() * xb.size(0)
    return s / len(loader.dataset)


def plot_n_aggregate_loss_variable(train_hist_all, val_hist_all, out_path: str):
    if not train_hist_all or not val_hist_all:
        return
    max_len = max(len(hist) for hist in train_hist_all + val_hist_all)

    def _pad_with_nan(histories):
        arr = np.full((len(histories), max_len), np.nan, dtype=np.float64)
        for i, hist in enumerate(histories):
            arr[i, : len(hist)] = np.asarray(hist, dtype=np.float64)
        return arr

    tr = _pad_with_nan(train_hist_all)
    va = _pad_with_nan(val_hist_all)
    epochs = np.arange(1, max_len + 1)

    tr_mean = np.nanmean(tr, axis=0)
    va_mean = np.nanmean(va, axis=0)
    tr_std = np.nanstd(tr, axis=0, ddof=1) if tr.shape[0] > 1 else np.zeros(max_len)
    va_std = np.nanstd(va, axis=0, ddof=1) if va.shape[0] > 1 else np.zeros(max_len)

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, tr_mean, label="train mean")
    axes[0].fill_between(epochs, tr_mean - tr_std, tr_mean + tr_std, alpha=0.2)
    axes[0].plot(epochs, va_mean, label="val mean")
    axes[0].fill_between(epochs, va_mean - va_std, va_mean + va_std, alpha=0.2)
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_title("Loss Mean±Std")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    tr_log = np.log(np.maximum(tr, 1e-12))
    va_log = np.log(np.maximum(va, 1e-12))
    tr_log_mean = np.nanmean(tr_log, axis=0)
    va_log_mean = np.nanmean(va_log, axis=0)
    tr_log_std = np.nanstd(tr_log, axis=0, ddof=1) if tr.shape[0] > 1 else np.zeros(max_len)
    va_log_std = np.nanstd(va_log, axis=0, ddof=1) if va.shape[0] > 1 else np.zeros(max_len)
    axes[1].plot(epochs, tr_log_mean, label="train log-loss mean")
    axes[1].fill_between(epochs, tr_log_mean - tr_log_std, tr_log_mean + tr_log_std, alpha=0.2)
    axes[1].plot(epochs, va_log_mean, label="val log-loss mean")
    axes[1].fill_between(epochs, va_log_mean - va_log_std, va_log_mean + va_log_std, alpha=0.2)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("log(loss)")
    axes[1].set_title("Log-Loss Mean±Std")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train_one(
    model,
    train_loader,
    val_loader,
    epochs: int,
    lr: float,
    device: str,
    print_every: int,
    loss_fn,
    early_stop_patience: int = 0,
    early_stop_min_delta: float = 0.0,
):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.to(device)
    best_val = float("inf")
    best_epoch = -1
    best_state = None
    train_hist, val_hist = [], []
    no_improve = 0
    for ep in range(epochs):
        model.train()
        tr_sum = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            tr_sum += loss.item() * xb.size(0)
        tr = tr_sum / len(train_loader.dataset)
        train_hist.append(float(tr))

        va = eval_loader_loss(model, val_loader, device=device, loss_fn=loss_fn)
        val_hist.append(float(va))
        if (best_val - va) > early_stop_min_delta:
            best_val = va
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if (ep + 1) % print_every == 0:
            print(f"[{ep+1:4d}] train={tr:.6f} val={va:.6f} best_val={best_val:.6f}")
        if early_stop_patience > 0 and no_improve >= early_stop_patience:
            print(
                f"[early-stop] epoch={ep+1} no_improve={no_improve} "
                f"patience={early_stop_patience} best_epoch={best_epoch+1} best_val={best_val:.6f}"
            )
            break

    model.load_state_dict(best_state)
    return best_val, best_epoch, train_hist, val_hist


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, default="octmnist")
    p.add_argument("--data_root", type=str, default="data")
    p.add_argument("--download", action="store_true")
    p.add_argument("--size", type=int, default=28)
    p.add_argument("--max_train", type=int, default=0)
    p.add_argument("--max_test", type=int, default=0)
    p.add_argument("--train_splits", type=str, default="train", help="Comma-separated official MedMNIST splits used to build the training pool.")
    p.add_argument("--test_splits", type=str, default="test", help="Comma-separated official MedMNIST splits used to build the evaluation pool.")
    p.add_argument("--train_labels", type=str, default="", help="Comma-separated labels to keep in the train split, e.g. '3'. Empty means all labels.")
    p.add_argument("--test_labels", type=str, default="", help="Comma-separated labels to keep in the test split. Empty means all labels.")
    p.add_argument("--out_dir", type=str, default="auto")
    p.add_argument("--exp_suffix", type=str, default="")
    p.add_argument("--sigma", type=float, required=True)
    p.add_argument("--c", type=float, default=1.0)
    p.add_argument("--m", type=int, default=64)
    p.add_argument("--hidden_dims", type=str, default="256,128")
    p.add_argument("--n_list", type=str, default="2000,4000,6000")
    p.add_argument("--n_test", type=int, default=1000)
    p.add_argument("--K", type=int, default=3)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--print_every", type=int, default=20)
    p.add_argument("--loss_type", type=str, default="sum", choices=["sum", "mean"])
    p.add_argument("--center_by_train_mean", action="store_true")
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--early_stop_patience", type=int, default=20)
    p.add_argument("--early_stop_min_delta", type=float, default=0.0)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    n_list = parse_int_list(args.n_list)
    hidden_dims = parse_int_list(args.hidden_dims)
    train_splits = parse_split_list(args.train_splits)
    test_splits = parse_split_list(args.test_splits)
    train_labels = parse_int_list(args.train_labels) if str(args.train_labels).strip() else None
    test_labels = parse_int_list(args.test_labels) if str(args.test_labels).strip() else None

    train_pool = load_medmnist_pool_multi(
        dataset_name=args.dataset,
        splits=train_splits,
        size=args.size,
        download=args.download,
        data_root=args.data_root,
        max_items=args.max_train,
        allowed_labels=train_labels,
    )
    test_pool = load_medmnist_pool_multi(
        dataset_name=args.dataset,
        splits=test_splits,
        size=args.size,
        download=args.download,
        data_root=args.data_root,
        max_items=args.max_test,
        allowed_labels=test_labels,
    )
    D = int(train_pool.shape[1])
    if D != int(test_pool.shape[1]):
        raise ValueError(f"Train/test D mismatch: {D} vs {int(test_pool.shape[1])}.")
    if any(n > len(train_pool) for n in n_list):
        max_n = max(n_list)
        raise ValueError(
            f"n_list contains n={max_n}, but train pool has only {len(train_pool)} samples. "
            "Reduce n_list or increase max_train."
        )
    if args.n_test <= 0:
        raise ValueError("--n_test must be positive.")
    if args.n_test > len(test_pool):
        raise ValueError(
            f"--n_test={args.n_test} exceeds test pool size={len(test_pool)}. "
            "Reduce n_test or increase max_test."
        )
    if not (0.0 < args.val_ratio < 0.5):
        raise ValueError(f"val_ratio must be in (0, 0.5), got {args.val_ratio}.")

    print(
        f"[medmnist clean stats] dataset={args.dataset} train={tuple(train_pool.shape)} "
        f"test={tuple(test_pool.shape)} train_splits={train_splits} test_splits={test_splits} "
        f"train_labels={train_labels} test_labels={test_labels} "
        f"min={train_pool.min():.6f} max={train_pool.max():.6f} "
        f"mean={train_pool.mean():.6f} std={train_pool.std():.6f}"
    )

    if args.out_dir in ("", "auto"):
        args.out_dir = build_auto_out_dir(args, n_list=n_list, hidden_dims=hidden_dims, D=D)
    os.makedirs(args.out_dir, exist_ok=True)

    cfg = vars(args).copy()
    cfg["dataset_name"] = args.dataset
    cfg["D"] = D
    cfg["n_list_parsed"] = [int(x) for x in n_list]
    cfg["hidden_dims_parsed"] = [int(x) for x in hidden_dims]
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"[device] using {device}")
    loss_fn = make_loss_fn(args.loss_type)
    err_all, l2_rmse_all, l2_rmse_noisy_all, err_noisy_all = [], [], [], []

    for n_train in n_list:
        vals, l2_rmses, l2_rmses_noisy, errs_noisy = [], [], [], []
        train_hist_n, val_hist_n = [], []
        for k in range(args.K):
            run_dir = os.path.join(args.out_dir, f"n_{n_train}", f"run_{k}")
            os.makedirs(run_dir, exist_ok=True)
            summ = os.path.join(run_dir, "summary.json")
            if args.resume and os.path.exists(summ):
                with open(summ, "r", encoding="utf-8") as f:
                    js = json.load(f)
                vals.append(float(js["best_eval"]))
                l2_rmses.append(float(js["l2_rmse_orig"]))
                l2_rmses_noisy.append(float(js["l2_rmse_noisy"]))
                errs_noisy.append(float(js["err_noisy"]))
                hist_json = os.path.join(run_dir, "loss_history.json")
                if os.path.exists(hist_json):
                    with open(hist_json, "r", encoding="utf-8") as f:
                        hist = json.load(f)
                    train_hist_n.append([float(v) for v in hist["train_loss"]])
                    val_hist_n.append([float(v) for v in hist["val_loss"]])
                continue

            seed_split = 10000 + 17 * n_train + k
            seed_test = 900000 + k
            seed_noise_tr = 20000 + 17 * n_train + k
            seed_noise_te = 300000 + k
            seed_model = 40000 + 17 * n_train + k
            torch.manual_seed(seed_model)
            np.random.seed(seed_model)

            ytr = sample_from_pool(train_pool, n=n_train, seed=seed_split)
            yte = sample_from_pool(test_pool, n=args.n_test, seed=seed_test)
            xtr = add_scaled_gaussian_noise(ytr, sigma=args.sigma, c=args.c, D=D, seed=seed_noise_tr)
            xte = add_scaled_gaussian_noise(yte, sigma=args.sigma, c=args.c, D=D, seed=seed_noise_te)
            center_mu = ytr.mean(axis=0, keepdims=True).astype(np.float32) if args.center_by_train_mean else None
            if center_mu is not None:
                ytr_fit, yte_fit = ytr - center_mu, yte - center_mu
                xtr_fit, xte_fit = xtr - center_mu, xte - center_mu
            else:
                ytr_fit, yte_fit, xtr_fit, xte_fit = ytr, yte, xtr, xte

            n_val = max(1, int(round(args.val_ratio * n_train)))
            if n_val >= n_train:
                n_val = n_train - 1
            n_opt = n_train - n_val
            idx = np.random.default_rng(seed_split + 1_000_000).permutation(n_train)
            idx_val = idx[:n_val]
            idx_opt = idx[n_val:]
            xtr_opt, ytr_opt = xtr_fit[idx_opt], ytr_fit[idx_opt]
            xtr_val, ytr_val = xtr_fit[idx_val], ytr_fit[idx_val]

            if k == 0:
                theory_eps2 = float(args.sigma ** 2 / max(args.c, 1e-12))
                emp_eps2_tr = float(np.mean(np.sum((xtr - ytr) ** 2, axis=1)))
                emp_eps2_te = float(np.mean(np.sum((xte - yte) ** 2, axis=1)))
                print(
                    f"[sanity] theory E||eps||^2={theory_eps2:.6f} "
                    f"emp_tr={emp_eps2_tr:.6f} emp_te={emp_eps2_te:.6f}"
                )
                print(f"[medmnist noisy stats] xtr min={xtr.min():.6f} max={xtr.max():.6f}")

            train_loader = DataLoader(
                TensorDataset(torch.from_numpy(xtr_opt), torch.from_numpy(ytr_opt)),
                batch_size=args.batch_size,
                shuffle=True,
            )
            val_loader = DataLoader(
                TensorDataset(torch.from_numpy(xtr_val), torch.from_numpy(ytr_val)),
                batch_size=max(args.batch_size, 1024),
                shuffle=False,
            )

            model = DAE(D=D, m=args.m, hidden_dims=hidden_dims)
            best_val, best_epoch, train_hist, val_hist = train_one(
                model,
                train_loader,
                val_loader,
                epochs=args.epochs,
                lr=args.lr,
                device=device,
                print_every=args.print_every,
                loss_fn=loss_fn,
                early_stop_patience=args.early_stop_patience,
                early_stop_min_delta=args.early_stop_min_delta,
            )
            train_hist_n.append(train_hist)
            val_hist_n.append(val_hist)
            epochs_trained = len(train_hist)
            early_stopped = bool(epochs_trained < args.epochs)

            best_eval = eval_per_sample_l2sq_np(model, xte, yte, device=device, center_mu=center_mu)
            best_eval_tr = eval_per_sample_l2sq_np(model, xtr, ytr, device=device, center_mu=center_mu)
            l2_rmse_orig = float(np.sqrt(best_eval))
            err_noisy = float(np.mean(np.sum((xte - yte) ** 2, axis=1)))
            l2_rmse_noisy = float(np.sqrt(err_noisy))
            denoise_gain = float(err_noisy - best_eval)
            denoise_gain_ratio = float(denoise_gain / max(err_noisy, 1e-12))
            err_per_dim = float(best_eval / D)
            rmse_per_pixel = float(np.sqrt(err_per_dim))

            with open(summ, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "n_train": int(n_train),
                        "n_train_opt": int(n_opt),
                        "n_val": int(n_val),
                        "run": int(k),
                        "best_eval": float(best_eval),
                        "best_eval_train": float(best_eval_tr),
                        "l2_rmse_orig": float(l2_rmse_orig),
                        "l2_rmse_noisy": float(l2_rmse_noisy),
                        "err_noisy": float(err_noisy),
                        "denoise_gain": denoise_gain,
                        "denoise_gain_ratio": denoise_gain_ratio,
                        "err_per_dim": err_per_dim,
                        "rmse_per_pixel": rmse_per_pixel,
                        "epochs_trained": int(epochs_trained),
                        "early_stopped": early_stopped,
                        "best_ckpt_epoch": int(best_epoch + 1),
                        "best_ckpt_val": float(best_val),
                        "best_ckpt_test": float(best_eval),
                        "checkpoint": "best_model.pt",
                    },
                    f,
                    indent=2,
                )
            torch.save(model.state_dict(), os.path.join(run_dir, "best_model.pt"))
            with open(os.path.join(run_dir, "loss_history.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "epochs": int(args.epochs),
                        "epochs_trained": int(epochs_trained),
                        "early_stopped": early_stopped,
                        "train_loss": train_hist,
                        "val_loss": val_hist,
                        "loss_history_note": "This file stores training and validation loss only. Test-set performance is recorded in summary.json as best_eval.",
                    },
                    f,
                    indent=2,
                )
            plot_loss_curves(train_hist, val_hist, os.path.join(run_dir, "loss_curves.png"))

            vals.append(best_eval)
            l2_rmses.append(l2_rmse_orig)
            l2_rmses_noisy.append(l2_rmse_noisy)
            errs_noisy.append(err_noisy)
            print(
                f"[medmnist] dataset={args.dataset} sigma={args.sigma} n={n_train:6d} run={k} "
                f"err_tr={best_eval_tr:.6f} err={best_eval:.6f} baseline={err_noisy:.6f} "
                f"gain={denoise_gain:.6f} l2_RMSE={l2_rmse_orig:.6f} "
                f"noisy_l2_RMSE={l2_rmse_noisy:.6f} rmse_per_pixel={rmse_per_pixel:.6f}"
            )

        err_all.append(np.array(vals, dtype=np.float64))
        l2_rmse_all.append(np.array(l2_rmses, dtype=np.float64))
        l2_rmse_noisy_all.append(np.array(l2_rmses_noisy, dtype=np.float64))
        err_noisy_all.append(np.array(errs_noisy, dtype=np.float64))
        if train_hist_n and val_hist_n:
            n_dir = os.path.join(args.out_dir, f"n_{n_train}")
            os.makedirs(n_dir, exist_ok=True)
            plot_n_aggregate_loss_variable(
                train_hist_n,
                val_hist_n,
                os.path.join(n_dir, "loss_curves_aggregate.png"),
            )

    err_all = np.stack(err_all, axis=0)
    l2_rmse_all = np.stack(l2_rmse_all, axis=0)
    l2_rmse_noisy_all = np.stack(l2_rmse_noisy_all, axis=0)
    err_noisy_all = np.stack(err_noisy_all, axis=0)

    out_npz = os.path.join(args.out_dir, "nsweep_results.npz")
    cfg_npz = cfg.copy()
    cfg_npz["n_list_cli"] = cfg_npz.pop("n_list")
    err_std = err_all.std(axis=1, ddof=1) if args.K > 1 else np.zeros(len(n_list))
    l2_rmse_std = l2_rmse_all.std(axis=1, ddof=1) if args.K > 1 else np.zeros(len(n_list))
    np.savez(
        out_npz,
        **cfg_npz,
        n_list=np.array(n_list, dtype=np.int64),
        err_all=err_all,
        err_mean=err_all.mean(axis=1),
        err_std=err_std,
        l2_rmse_all=l2_rmse_all,
        l2_rmse_mean=l2_rmse_all.mean(axis=1),
        l2_rmse_std=l2_rmse_std,
        l2_rmse_noisy_all=l2_rmse_noisy_all,
        l2_rmse_noisy_mean=l2_rmse_noisy_all.mean(axis=1),
        err_noisy_mean=err_noisy_all.mean(axis=1),
    )
    print(f"saved: {out_npz}")


if __name__ == "__main__":
    main()
