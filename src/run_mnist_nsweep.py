#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import gzip
import hashlib
import json
import os
import shutil
import urllib.error
import urllib.request

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

from run_circle_nsweep import (
    DAE,
    _fmt_float,
    add_scaled_gaussian_noise,
    eval_per_sample_l2sq,
    parse_int_list,
    plot_loss_curves,
)


def parse_digits(s: str) -> list[int]:
    if not s.strip():
        return []
    digits = sorted({int(x.strip()) for x in s.split(",") if x.strip()})
    if any((d < 0 or d > 9) for d in digits):
        raise ValueError(f"digits must be in [0,9], got: {digits}")
    return digits


def build_auto_out_dir(args, n_list, hidden_dims, D: int):
    n_min = int(min(n_list))
    n_max = int(max(n_list))
    h_tag = "x".join(str(int(h)) for h in hidden_dims)
    digit_tag = "all" if not args.digits else "".join(str(d) for d in parse_digits(args.digits))
    exp = (
        f"mnist_D{int(D)}"
        f"_sigma{_fmt_float(float(args.sigma))}"
        f"_c{_fmt_float(float(args.c))}"
        f"_m{int(args.m)}"
        f"_h{h_tag}"
        f"_K{int(args.K)}"
        f"_ep{int(args.epochs)}"
        f"_lr{_fmt_float(float(args.lr))}"
        f"_n{n_min}-{n_max}"
        f"_digits{digit_tag}"
    )
    if args.exp_suffix:
        exp = f"{exp}_{args.exp_suffix}"
    return os.path.join("runs", "mnist_nsweep", exp)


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


def load_mnist_pool(
    data_root: str,
    train_split: bool,
    digits: list[int],
    max_items: int,
    download: bool,
) -> np.ndarray:
    try:
        from torchvision import datasets
    except ImportError as e:
        raise ImportError(
            "torchvision is required for MNIST experiments. "
            "Install with: python -m pip install torchvision"
        ) from e

    if download:
        ensure_mnist_raw_files(data_root)
    ds = datasets.MNIST(root=data_root, train=train_split, download=False)
    x = ds.data.numpy().astype(np.float32) / 255.0
    y = ds.targets.numpy().astype(np.int64)
    if digits:
        mask = np.isin(y, np.asarray(digits, dtype=np.int64))
        x = x[mask]
    if max_items > 0:
        x = x[:max_items]
    x = x.reshape(x.shape[0], -1)
    return x.astype(np.float32, copy=False)


def _md5_file(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_with_mirrors(urls: list[str], out_path: str, expected_md5: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp_path = out_path + ".part"
    last_err = None
    for url in urls:
        try:
            urllib.request.urlretrieve(url, tmp_path)
            md5 = _md5_file(tmp_path)
            if md5 != expected_md5:
                raise RuntimeError(
                    f"MD5 mismatch for {os.path.basename(out_path)} from {url}. "
                    f"expected={expected_md5}, got={md5}"
                )
            os.replace(tmp_path, out_path)
            return
        except Exception as e:
            last_err = e
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    raise RuntimeError(f"Failed to download {os.path.basename(out_path)} from all mirrors. Last error: {last_err}")


def _extract_gz(gz_path: str, out_path: str):
    with gzip.open(gz_path, "rb") as f_in, open(out_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)


def ensure_mnist_raw_files(data_root: str):
    raw_dir = os.path.join(data_root, "MNIST", "raw")
    os.makedirs(raw_dir, exist_ok=True)

    # Matches torchvision MNIST resources.
    resources = [
        ("train-images-idx3-ubyte.gz", "f68b3c2dcbeaaa9fbdd348bbdeb94873"),
        ("train-labels-idx1-ubyte.gz", "d53e105ee54ea40749a09fcbcd1e9432"),
        ("t10k-images-idx3-ubyte.gz", "9fb629c4189551a2d022fa330f9573f3"),
        ("t10k-labels-idx1-ubyte.gz", "ec29112dd5afa0611ce80d1b7f02629c"),
    ]
    mirrors = [
        "https://storage.googleapis.com/cvdf-datasets/mnist/",
        "https://ossci-datasets.s3.amazonaws.com/mnist/",
        "http://yann.lecun.com/exdb/mnist/",
    ]

    for fname, md5 in resources:
        gz_path = os.path.join(raw_dir, fname)
        raw_path = os.path.join(raw_dir, fname[:-3])

        need_download = True
        if os.path.exists(gz_path):
            try:
                need_download = (_md5_file(gz_path) != md5)
            except OSError:
                need_download = True
        if need_download:
            urls = [m + fname for m in mirrors]
            print(f"[mnist] downloading {fname} ...")
            _download_with_mirrors(urls, gz_path, md5)

        if not os.path.exists(raw_path):
            print(f"[mnist] extracting {fname} ...")
            _extract_gz(gz_path, raw_path)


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


def train_one_mnist(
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
    p.add_argument("--data_root", type=str, default="data")
    p.add_argument("--download", action="store_true")
    p.add_argument("--digits", type=str, default="", help="Subset digits, e.g., 0,1,2. Empty means all digits.")
    p.add_argument("--max_train", type=int, default=0, help="Cap train pool size; 0 means all available.")
    p.add_argument("--max_test", type=int, default=0, help="Cap test pool size; 0 means all available.")
    p.add_argument("--out_dir", type=str, default="auto")
    p.add_argument("--exp_suffix", type=str, default="")
    p.add_argument("--sigma", type=float, required=True)
    p.add_argument("--c", type=float, default=1.0)
    p.add_argument("--m", type=int, default=16)
    p.add_argument("--hidden_dims", type=str, default="512,256,64")
    p.add_argument("--n_list", type=str, default="1000,2000,5000,10000,20000")
    p.add_argument("--n_test", type=int, default=5000)
    p.add_argument("--K", type=int, default=3)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--print_every", type=int, default=20)
    p.add_argument("--loss_type", type=str, default="sum", choices=["sum", "mean"])
    p.add_argument("--center_by_train_mean", action="store_true")
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--early_stop_patience", type=int, default=0, help="<=0 disables early stopping.")
    p.add_argument("--early_stop_min_delta", type=float, default=0.0, help="Required val improvement to reset patience.")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    n_list = parse_int_list(args.n_list)
    hidden_dims = parse_int_list(args.hidden_dims)
    digits = parse_digits(args.digits)

    train_pool = load_mnist_pool(
        data_root=args.data_root,
        train_split=True,
        digits=digits,
        max_items=args.max_train,
        download=args.download,
    )
    test_pool = load_mnist_pool(
        data_root=args.data_root,
        train_split=False,
        digits=digits,
        max_items=args.max_test,
        download=args.download,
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
    if args.early_stop_patience < 0:
        raise ValueError("--early_stop_patience must be >= 0.")
    if args.early_stop_min_delta < 0.0:
        raise ValueError("--early_stop_min_delta must be >= 0.")

    print(
        f"[mnist clean stats] train={tuple(train_pool.shape)} test={tuple(test_pool.shape)} "
        f"min={train_pool.min():.6f} max={train_pool.max():.6f} "
        f"mean={train_pool.mean():.6f} std={train_pool.std():.6f}"
    )

    if args.out_dir in ("", "auto"):
        args.out_dir = build_auto_out_dir(args, n_list=n_list, hidden_dims=hidden_dims, D=D)
    os.makedirs(args.out_dir, exist_ok=True)

    cfg = vars(args).copy()
    cfg["dataset"] = "mnist"
    cfg["D"] = D
    cfg["digits_parsed"] = digits
    cfg["n_list_parsed"] = [int(x) for x in n_list]
    cfg["hidden_dims_parsed"] = [int(x) for x in hidden_dims]
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    device = "cuda" if torch.cuda.is_available() else "cpu"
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
                    if "val_loss" in hist:
                        val_hist_n.append([float(v) for v in hist["val_loss"]])
                    else:
                        val_hist_n.append([float(v) for v in hist["test_loss"]])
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
                print(f"[mnist noisy stats] xtr min={xtr.min():.6f} max={xtr.max():.6f}")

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
            test_loader = DataLoader(
                TensorDataset(torch.from_numpy(xte_fit), torch.from_numpy(yte_fit)),
                batch_size=max(args.batch_size, 2048),
                shuffle=False,
            )

            model = DAE(D=D, m=args.m, hidden_dims=hidden_dims)
            best_val, best_epoch, train_hist, val_hist = train_one_mnist(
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
                        "test_loss": val_hist,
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
                f"[mnist] sigma={args.sigma} n={n_train:6d} run={k} "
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
