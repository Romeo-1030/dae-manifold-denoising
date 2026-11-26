#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_int_list(s: str):
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _fmt_float(x: float) -> str:
    s = f"{x:.10g}"
    return s.replace(".", "p")


def random_orthonormal_matrix(D: int, d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(0.0, 1.0, size=(D, d)).astype(np.float64)
    q, _ = np.linalg.qr(a)
    return q[:, :d].astype(np.float32)


def build_auto_out_dir(args, n_list, hidden_dims):
    n_min = int(min(n_list))
    n_max = int(max(n_list))
    h_tag = "x".join(str(int(h)) for h in hidden_dims)
    exp = (
        f"{args.manifold}_D{int(args.D)}_d{int(args.d)}"
        f"_sigma{_fmt_float(float(args.sigma))}"
        f"_c{_fmt_float(float(args.c))}"
        f"_m{int(args.m)}"
        f"_h{h_tag}"
        f"_K{int(args.K)}"
        f"_ep{int(args.epochs)}"
        f"_lr{_fmt_float(float(args.lr))}"
        f"_n{n_min}-{n_max}"
    )
    if getattr(args, "exp_suffix", ""):
        exp = f"{exp}_{args.exp_suffix}"
    return os.path.join("runs", f"{args.manifold}_nsweep", exp)


def sample_clean_circle(
    n: int, D: int, seed: int, embed_matrix: np.ndarray | None = None
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0.0, 2.0 * np.pi, size=n)
    xy = np.stack([np.cos(theta), np.sin(theta)], axis=1).astype(np.float32)
    x = np.zeros((n, D), dtype=np.float32)
    if embed_matrix is None:
        x[:, 0] = xy[:, 0]
        x[:, 1] = xy[:, 1]
    else:
        x = (xy @ embed_matrix.T).astype(np.float32)
    return x


def sample_clean_sphere(n: int, D: int, d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.0, size=(n, d + 1)).astype(np.float32)
    z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-12
    x = np.zeros((n, D), dtype=np.float32)
    x[:, : d + 1] = z
    return x


def sample_clean_manifold(
    n: int,
    D: int,
    d: int,
    manifold: str,
    seed: int,
    circle_embed_matrix: np.ndarray | None = None,
) -> np.ndarray:
    if manifold == "circle":
        if d != 1:
            raise ValueError(f"circle requires d=1, got d={d}")
        return sample_clean_circle(n=n, D=D, seed=seed, embed_matrix=circle_embed_matrix)
    if manifold == "sphere":
        if d < 1:
            raise ValueError(f"sphere requires d>=1, got d={d}")
        if d + 1 > D:
            raise ValueError(f"sphere S^{d} requires D >= d+1, got D={D}")
        return sample_clean_sphere(n=n, D=D, d=d, seed=seed)
    raise ValueError(f"Unknown manifold: {manifold}")


def add_scaled_gaussian_noise(y: np.ndarray, sigma: float, c: float, D: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    std = sigma / np.sqrt(max(c * D, 1e-12))
    eps = rng.normal(0.0, std, size=y.shape).astype(np.float32)
    return y + eps


class DAE(nn.Module):
    def __init__(self, D: int, m: int, hidden_dims):
        super().__init__()
        if not hidden_dims:
            raise ValueError("hidden_dims must be non-empty")
        enc = []
        last = D
        for h in hidden_dims:
            enc += [nn.Linear(last, h), nn.ReLU()]
            last = h
        enc += [nn.Linear(last, m)]
        self.encoder = nn.Sequential(*enc)

        dec = []
        last = m
        for h in reversed(hidden_dims):
            dec += [nn.Linear(last, h), nn.ReLU()]
            last = h
        dec += [nn.Linear(last, D)]
        self.decoder = nn.Sequential(*dec)

    def forward(self, x):
        return self.decoder(self.encoder(x))


def loss_per_sample_l2sq(out, tgt):
    return (out - tgt).pow(2).sum(dim=1).mean()


@torch.no_grad()
def eval_per_sample_l2sq(model, x, y, device: str) -> float:
    model.eval()
    x = x.to(device)
    y = y.to(device)
    out = model(x)
    return float(((out - y) ** 2).sum(dim=1).mean().item())


def eval_loader_loss(model, loader, device: str) -> float:
    model.eval()
    s = 0.0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            s += loss_per_sample_l2sq(model(xb), yb).item() * xb.size(0)
    return s / len(loader.dataset)


def plot_loss_curves(loss_train, loss_val, out_path: str):
    epochs = np.arange(1, len(loss_train) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(epochs, loss_train, label="train")
    axes[0].plot(epochs, loss_val, label="val")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_title("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    # Add log-loss view to highlight late-stage convergence.
    axes[1].plot(epochs, np.log(np.maximum(loss_train, 1e-12)), label="train log-loss")
    axes[1].plot(epochs, np.log(np.maximum(loss_val, 1e-12)), label="val log-loss")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("log(loss)")
    axes[1].set_title("Log-Loss")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_n_aggregate_loss(train_hist_all, val_hist_all, out_path: str):
    tr = np.asarray(train_hist_all, dtype=np.float64)
    va = np.asarray(val_hist_all, dtype=np.float64)
    tr_mean, tr_std = tr.mean(axis=0), tr.std(axis=0, ddof=1) if tr.shape[0] > 1 else np.zeros(tr.shape[1])
    va_mean, va_std = va.mean(axis=0), va.std(axis=0, ddof=1) if va.shape[0] > 1 else np.zeros(va.shape[1])
    epochs = np.arange(1, tr.shape[1] + 1)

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
    tr_log_mean = tr_log.mean(axis=0)
    tr_log_std = tr_log.std(axis=0, ddof=1) if tr_log.shape[0] > 1 else np.zeros(tr_log.shape[1])
    va_log_mean = va_log.mean(axis=0)
    va_log_std = va_log.std(axis=0, ddof=1) if va_log.shape[0] > 1 else np.zeros(va_log.shape[1])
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


def train_one(model, train_loader, val_loader, epochs: int, lr: float, device: str, print_every: int):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.to(device)
    best_val = float("inf")
    best_epoch = -1
    best_state = None
    train_hist, val_hist = [], []
    for ep in range(epochs):
        model.train()
        tr_sum = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(xb)
            loss = loss_per_sample_l2sq(out, yb)
            loss.backward()
            opt.step()
            tr_sum += loss.item() * xb.size(0)
        tr = tr_sum / len(train_loader.dataset)
        train_hist.append(float(tr))

        va = eval_loader_loss(model, val_loader, device=device)
        val_hist.append(float(va))

        if va < best_val:
            best_val = va
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if (ep + 1) % print_every == 0:
            print(f"[{ep+1:4d}] train={tr:.6f} val={va:.6f} best_val={best_val:.6f}")

    model.load_state_dict(best_state)
    return best_val, best_epoch, train_hist, val_hist


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifold", type=str, default="circle", choices=["circle", "sphere"])
    p.add_argument(
        "--out_dir",
        type=str,
        default="auto",
        help="Output directory. Use 'auto' for runs/<manifold>_nsweep/<hyperparam_name>.",
    )
    p.add_argument("--exp_suffix", type=str, default="", help="Optional suffix appended to auto run folder name.")
    p.add_argument("--D", type=int, default=6)
    p.add_argument("--d", type=int, default=1)
    p.add_argument("--sigma", type=float, default=0.3)
    p.add_argument("--c", type=float, default=1.0)
    p.add_argument("--m", type=int, default=8)
    p.add_argument("--hidden_dims", type=str, default="512,256,64")
    p.add_argument("--n_list", type=str, required=True)
    p.add_argument("--n_test", type=int, default=2000)
    p.add_argument("--K", type=int, default=5)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument(
        "--random_embed",
        action="store_true",
        help="For circle only: sample a random orthonormal embedding U in R^{D x 2} per run.",
    )
    p.add_argument("--print_every", type=int, default=20)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.manifold == "circle" and args.d != 1:
        raise ValueError(f"circle requires d=1, got d={args.d}.")
    if args.manifold == "sphere" and args.d < 1:
        raise ValueError(f"sphere requires d>=1, got d={args.d}.")
    if args.manifold == "sphere" and args.D < args.d + 1:
        raise ValueError(f"sphere S^{args.d} requires D >= d+1, got D={args.D}.")
    if not (0.0 < args.val_ratio < 0.5):
        raise ValueError(f"val_ratio must be in (0, 0.5), got {args.val_ratio}.")
    if args.random_embed and args.manifold != "circle":
        raise ValueError("random_embed is currently supported for manifold=circle only.")

    n_list = parse_int_list(args.n_list)
    hidden_dims = parse_int_list(args.hidden_dims)
    if args.out_dir in ("", "auto"):
        args.out_dir = build_auto_out_dir(args, n_list=n_list, hidden_dims=hidden_dims)

    os.makedirs(args.out_dir, exist_ok=True)
    cfg = vars(args).copy()
    cfg["n_list_parsed"] = [int(x) for x in n_list]
    cfg["hidden_dims_parsed"] = [int(x) for x in hidden_dims]
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    device = "cuda" if torch.cuda.is_available() else "cpu"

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
                if "l2_rmse_orig" in js:
                    l2_rmses.append(float(js["l2_rmse_orig"]))
                else:
                    l2_rmses.append(float(js["rmse_orig"]))
                if "l2_rmse_noisy" in js:
                    l2_rmses_noisy.append(float(js["l2_rmse_noisy"]))
                else:
                    l2_rmses_noisy.append(float(js["rmse_noisy"]))
                errs_noisy.append(float(js["err_noisy"]))
                hist_json = os.path.join(run_dir, "loss_history.json")
                if os.path.exists(hist_json):
                    with open(hist_json, "r", encoding="utf-8") as f:
                        hist = json.load(f)
                    train_hist_n.append([float(v) for v in hist["train_loss"]])
                    if "val_loss" in hist:
                        val_hist_n.append([float(v) for v in hist["val_loss"]])
                    else:
                        # Backward compatibility for old runs.
                        val_hist_n.append([float(v) for v in hist["test_loss"]])
                continue

            seed_train = 10000 + 17 * n_train + k
            seed_test = 999
            seed_noise_tr = 20000 + 17 * n_train + k
            seed_noise_te = 30000 + 17 * n_train + k
            seed_model = 40000 + 17 * n_train + k
            torch.manual_seed(seed_model)
            np.random.seed(seed_model)

            circle_embed = None
            if args.manifold == "circle" and args.random_embed:
                seed_embed = 50000 + 17 * n_train + k
                circle_embed = random_orthonormal_matrix(D=args.D, d=2, seed=seed_embed)

            ytr = sample_clean_manifold(
                n=n_train,
                D=args.D,
                d=args.d,
                manifold=args.manifold,
                seed=seed_train,
                circle_embed_matrix=circle_embed,
            )
            yte = sample_clean_manifold(
                n=args.n_test,
                D=args.D,
                d=args.d,
                manifold=args.manifold,
                seed=seed_test,
                circle_embed_matrix=circle_embed,
            )
            xtr = add_scaled_gaussian_noise(ytr, sigma=args.sigma, c=args.c, D=args.D, seed=seed_noise_tr)
            xte = add_scaled_gaussian_noise(yte, sigma=args.sigma, c=args.c, D=args.D, seed=seed_noise_te)

            n_val = max(1, int(round(args.val_ratio * n_train)))
            if n_val >= n_train:
                n_val = n_train - 1
            n_opt = n_train - n_val
            idx = np.random.default_rng(seed_train + 1_000_000).permutation(n_train)
            idx_val = idx[:n_val]
            idx_opt = idx[n_val:]
            xtr_opt, ytr_opt = xtr[idx_opt], ytr[idx_opt]
            xtr_val, ytr_val = xtr[idx_val], ytr[idx_val]

            # sanity checks for Setting 1
            theory_eps2 = (args.sigma ** 2) / args.c
            emp_eps2_tr = float(np.mean(np.sum((xtr - ytr) ** 2, axis=1)))
            emp_eps2_te = float(np.mean(np.sum((xte - yte) ** 2, axis=1)))
            ytr_norm2 = float(np.mean(np.sum(ytr ** 2, axis=1)))
            print(
                f"[sanity] theory E||eps||^2={theory_eps2:.6f} "
                f"emp_tr={emp_eps2_tr:.6f} emp_te={emp_eps2_te:.6f} "
                f"mean||y||^2={ytr_norm2:.6f}"
            )

            train_loader = DataLoader(
                TensorDataset(torch.from_numpy(xtr_opt), torch.from_numpy(ytr_opt)),
                batch_size=args.batch_size, shuffle=True
            )
            val_loader = DataLoader(
                TensorDataset(torch.from_numpy(xtr_val), torch.from_numpy(ytr_val)),
                batch_size=max(args.batch_size, 1024), shuffle=False
            )
            test_loader = DataLoader(
                TensorDataset(torch.from_numpy(xte), torch.from_numpy(yte)),
                batch_size=max(args.batch_size, 2048), shuffle=False
            )

            model = DAE(D=args.D, m=args.m, hidden_dims=hidden_dims)
            best_val, best_epoch, train_hist, val_hist = train_one(
                model, train_loader, val_loader,
                epochs=args.epochs, lr=args.lr, device=device, print_every=args.print_every
            )
            train_hist_n.append(train_hist)
            val_hist_n.append(val_hist)

            best_eval = eval_per_sample_l2sq(
                model, torch.from_numpy(xte), torch.from_numpy(yte), device=device
            )
            l2_rmse_orig = float(np.sqrt(best_eval))
            err_noisy = float(np.mean(np.sum((xte - yte) ** 2, axis=1)))
            l2_rmse_noisy = float(np.sqrt(err_noisy))
            gain = float(err_noisy - best_eval)
            gain_ratio = float(gain / max(err_noisy, 1e-12))

            with open(summ, "w", encoding="utf-8") as f:
                json.dump({
                    "n_train": int(n_train),
                    "n_train_opt": int(n_opt),
                    "n_val": int(n_val),
                    "run": int(k),
                    "best_eval": float(best_eval),
                    "l2_rmse_orig": float(l2_rmse_orig),
                    "l2_rmse_noisy": float(l2_rmse_noisy),
                    "err_noisy": float(err_noisy),
                    "gain": float(gain),
                    "gain_ratio": float(gain_ratio),
                    "best_ckpt_epoch": int(best_epoch + 1),
                    "best_ckpt_val": float(best_val),
                    # Backward compatibility key used by older analysis scripts.
                    "best_ckpt_test": float(best_eval),
                    "checkpoint": "best_model.pt",
                }, f, indent=2)
            ckpt_path = os.path.join(run_dir, "best_model.pt")
            torch.save(model.state_dict(), ckpt_path)
            hist_json = os.path.join(run_dir, "loss_history.json")
            with open(hist_json, "w", encoding="utf-8") as f:
                json.dump({
                    "epochs": int(args.epochs),
                    "train_loss": [float(v) for v in train_hist],
                    "val_loss": [float(v) for v in val_hist],
                    # Backward compatibility key used by older analysis scripts.
                    "test_loss": [float(v) for v in val_hist],
                }, f, indent=2)
            plot_loss_curves(train_hist, val_hist, os.path.join(run_dir, "loss_curves.png"))

            vals.append(best_eval)
            l2_rmses.append(l2_rmse_orig)
            l2_rmses_noisy.append(l2_rmse_noisy)
            errs_noisy.append(err_noisy)

            print(
                f"[{args.manifold}] sigma={args.sigma} n={n_train:6d} run={k} "
                f"err={best_eval:.6f} gain={gain:.6f} gain_ratio={gain_ratio:.6f} "
                f"l2_RMSE={l2_rmse_orig:.6f} noisy_l2_RMSE={l2_rmse_noisy:.6f}"
            )

        err_all.append(np.array(vals, dtype=np.float64))
        l2_rmse_all.append(np.array(l2_rmses, dtype=np.float64))
        l2_rmse_noisy_all.append(np.array(l2_rmses_noisy, dtype=np.float64))
        err_noisy_all.append(np.array(errs_noisy, dtype=np.float64))
        if train_hist_n and val_hist_n:
            n_dir = os.path.join(args.out_dir, f"n_{n_train}")
            os.makedirs(n_dir, exist_ok=True)
            plot_n_aggregate_loss(train_hist_n, val_hist_n, os.path.join(n_dir, "loss_curves_aggregate.png"))

    err_all = np.stack(err_all, axis=0)
    l2_rmse_all = np.stack(l2_rmse_all, axis=0)
    l2_rmse_noisy_all = np.stack(l2_rmse_noisy_all, axis=0)
    err_noisy_all = np.stack(err_noisy_all, axis=0)

    err_mean = err_all.mean(axis=1)
    err_std = err_all.std(axis=1, ddof=1) if args.K > 1 else np.zeros_like(err_mean)
    l2_rmse_mean = l2_rmse_all.mean(axis=1)
    l2_rmse_std = l2_rmse_all.std(axis=1, ddof=1) if args.K > 1 else np.zeros_like(l2_rmse_mean)
    l2_rmse_noisy_mean = l2_rmse_noisy_all.mean(axis=1)
    err_noisy_mean = err_noisy_all.mean(axis=1)

    out_npz = os.path.join(args.out_dir, "nsweep_results.npz")
    cfg_npz = cfg.copy()
    # Avoid duplicate key with parsed numeric n_list below.
    cfg_npz["n_list_cli"] = cfg_npz.pop("n_list")
    np.savez(
        out_npz,
        **cfg_npz,
        n_list=np.array(n_list, dtype=np.int64),
        err_all=err_all, err_mean=err_mean, err_std=err_std,
        l2_rmse_all=l2_rmse_all, l2_rmse_mean=l2_rmse_mean, l2_rmse_std=l2_rmse_std,
        l2_rmse_noisy_all=l2_rmse_noisy_all, l2_rmse_noisy_mean=l2_rmse_noisy_mean,
        err_noisy_mean=err_noisy_mean
    )
    print(f"saved: {out_npz}")


if __name__ == "__main__":
    main()
