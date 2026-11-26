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
from torch.utils.data import DataLoader, TensorDataset

from run_circle_nsweep import DAE, _fmt_float, add_scaled_gaussian_noise


def parse_int_list(s: str) -> list[int]:
    return [int(x.strip()) for x in str(s).split(",") if x.strip()]


def build_auto_out_dir(args, hidden_dims: list[int]) -> str:
    h_tag = "x".join(str(int(h)) for h in hidden_dims)
    return os.path.join(
        "runs",
        "intersection_nsweep",
        (
            f"xshape_D{int(args.D)}_d1"
            f"_sigma{_fmt_float(float(args.sigma))}"
            f"_c{_fmt_float(float(args.c))}"
            f"_m{int(args.m)}"
            f"_h{h_tag}"
            f"_n{int(args.n_train)}"
            f"_ntest{int(args.n_test)}"
            f"_K{int(args.K)}"
            f"_ep{int(args.epochs)}"
            f"_lr{_fmt_float(float(args.lr))}"
        ),
    )


def sample_xshape(
    n: int,
    D: int,
    seed: int,
    angle_deg: float = 45.0,
    branch_prob: float = 0.5,
    margin: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    branch = (rng.random(n) >= branch_prob).astype(np.int64)
    t = rng.uniform(-1.0, 1.0, size=n).astype(np.float32)
    if margin > 0:
        mask = np.abs(t) < margin
        while np.any(mask):
            t[mask] = rng.uniform(-1.0, 1.0, size=int(mask.sum())).astype(np.float32)
            mask = np.abs(t) < margin
    theta = np.deg2rad(angle_deg)
    v1 = np.array([np.cos(theta), np.sin(theta)], dtype=np.float32)
    v2 = np.array([np.cos(theta), -np.sin(theta)], dtype=np.float32)
    pts2 = np.empty((n, 2), dtype=np.float32)
    pts2[branch == 0] = t[branch == 0, None] * v1[None, :]
    pts2[branch == 1] = t[branch == 1, None] * v2[None, :]
    x = np.zeros((n, D), dtype=np.float32)
    x[:, :2] = pts2
    return x, branch


def loss_per_sample_l2sq(out: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    return (out - tgt).pow(2).sum(dim=1).mean()


@torch.no_grad()
def eval_per_sample_l2sq(model: DAE, x: np.ndarray, y: np.ndarray, device: str) -> float:
    model.eval()
    xb = torch.from_numpy(x.astype(np.float32)).to(device)
    yb = torch.from_numpy(y.astype(np.float32)).to(device)
    out = model(xb)
    return float(((out - yb) ** 2).sum(dim=1).mean().item())


def eval_loader_loss(model: DAE, loader: DataLoader, device: str) -> float:
    model.eval()
    total = 0.0
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            total += loss_per_sample_l2sq(model(xb), yb).item() * xb.size(0)
    return total / len(loader.dataset)


def train_one(
    model: DAE,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float,
    device: str,
    print_every: int,
) -> tuple[float, int, list[float], list[float]]:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.to(device)
    best_val = float("inf")
    best_epoch = -1
    best_state = None
    train_hist: list[float] = []
    val_hist: list[float] = []
    for ep in range(epochs):
        model.train()
        train_sum = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_per_sample_l2sq(model(xb), yb)
            loss.backward()
            opt.step()
            train_sum += loss.item() * xb.size(0)
        tr = train_sum / len(train_loader.dataset)
        va = eval_loader_loss(model, val_loader, device=device)
        train_hist.append(float(tr))
        val_hist.append(float(va))
        if va < best_val:
            best_val = va
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (ep + 1) % print_every == 0:
            print(f"[{ep+1:4d}] train={tr:.6f} val={va:.6f} best_val={best_val:.6f}")
    if best_state is None:
        raise RuntimeError("Training failed to produce a best state.")
    model.load_state_dict(best_state)
    return best_val, best_epoch, train_hist, val_hist


def plot_loss_curves(train_hist: list[float], val_hist: list[float], out_png: str) -> None:
    epochs = np.arange(1, len(train_hist) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, train_hist, label="train")
    axes[0].plot(epochs, val_hist, label="val")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_title("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[1].plot(epochs, np.log(np.maximum(train_hist, 1e-12)), label="train log-loss")
    axes[1].plot(epochs, np.log(np.maximum(val_hist, 1e-12)), label="val log-loss")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("log(loss)")
    axes[1].set_title("Log-Loss")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def plot_xshape_overview(
    clean: np.ndarray,
    noisy: np.ndarray,
    den: np.ndarray,
    branch: np.ndarray,
    out_png: str,
    n_plot: int,
) -> None:
    idx = np.arange(min(n_plot, len(clean)))
    clean2 = clean[idx, :2]
    noisy2 = noisy[idx, :2]
    den2 = den[idx, :2]
    branch2 = branch[idx]
    colors = np.where(branch2 == 0, "#1f77b4", "#d62728")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    panels = [("Clean", clean2), ("Noisy", noisy2), ("Denoised", den2)]
    for ax, (title, pts) in zip(axes, panels):
        ax.scatter(pts[:, 0], pts[:, 1], c=colors, s=8, alpha=0.8, linewidths=0)
        ax.set_title(title)
        ax.set_aspect("equal", adjustable="box")
        lim = 1.35
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Sanity-check DAE on an intersecting X-shape dataset.")
    p.add_argument("--D", type=int, default=2)
    p.add_argument("--d", type=int, default=1)
    p.add_argument("--sigma", type=float, default=0.12)
    p.add_argument("--c", type=float, default=1.0)
    p.add_argument("--m", type=int, default=2)
    p.add_argument("--hidden_dims", type=str, default="64,32")
    p.add_argument("--n_train", type=int, default=4000)
    p.add_argument("--n_test", type=int, default=2000)
    p.add_argument("--K", type=int, default=1)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--print_every", type=int, default=20)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--angle_deg", type=float, default=45.0)
    p.add_argument("--branch_prob", type=float, default=0.5)
    p.add_argument("--intersection_margin", type=float, default=0.0)
    p.add_argument("--n_plot", type=int, default=1200)
    p.add_argument("--out_dir", type=str, default="auto")
    args = p.parse_args()

    hidden_dims = parse_int_list(args.hidden_dims)
    if not hidden_dims:
        raise ValueError("--hidden_dims must be non-empty.")
    if args.out_dir in ("", "auto"):
        args.out_dir = build_auto_out_dir(args, hidden_dims=hidden_dims)
    os.makedirs(args.out_dir, exist_ok=True)

    device = (
        "cuda" if torch.cuda.is_available()
        else "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"[device] using {device}")

    results = []
    for k in range(args.K):
        seed_clean_tr = 10000 + k
        seed_clean_te = 20000 + k
        seed_noise_tr = 30000 + k
        seed_noise_te = 40000 + k
        seed_model = 50000 + k

        ytr, _ = sample_xshape(
            n=args.n_train,
            D=args.D,
            seed=seed_clean_tr,
            angle_deg=args.angle_deg,
            branch_prob=args.branch_prob,
            margin=args.intersection_margin,
        )
        yte, branch_te = sample_xshape(
            n=args.n_test,
            D=args.D,
            seed=seed_clean_te,
            angle_deg=args.angle_deg,
            branch_prob=args.branch_prob,
            margin=args.intersection_margin,
        )
        xtr = add_scaled_gaussian_noise(ytr, sigma=args.sigma, c=args.c, D=args.D, seed=seed_noise_tr)
        xte = add_scaled_gaussian_noise(yte, sigma=args.sigma, c=args.c, D=args.D, seed=seed_noise_te)

        rng = np.random.default_rng(60000 + k)
        perm = rng.permutation(args.n_train)
        n_val = max(1, int(round(args.val_ratio * args.n_train)))
        idx_val = perm[:n_val]
        idx_tr = perm[n_val:]
        xtr_fit = xtr[idx_tr]
        ytr_fit = ytr[idx_tr]
        xval = xtr[idx_val]
        yval = ytr[idx_val]

        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(xtr_fit), torch.from_numpy(ytr_fit)),
            batch_size=args.batch_size,
            shuffle=True,
        )
        val_loader = DataLoader(
            TensorDataset(torch.from_numpy(xval), torch.from_numpy(yval)),
            batch_size=max(args.batch_size, 1024),
            shuffle=False,
        )

        torch.manual_seed(seed_model)
        np.random.seed(seed_model)
        model = DAE(D=args.D, m=args.m, hidden_dims=hidden_dims)
        best_val, best_epoch, train_hist, val_hist = train_one(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=args.epochs,
            lr=args.lr,
            device=device,
            print_every=args.print_every,
        )

        err = eval_per_sample_l2sq(model, xte, yte, device=device)
        err_noisy = float(np.mean(np.sum((xte - yte) ** 2, axis=1)))
        run_dir = os.path.join(args.out_dir, f"run_{k}")
        os.makedirs(run_dir, exist_ok=True)
        with torch.no_grad():
            pred = model(torch.from_numpy(xte.astype(np.float32)).to(device)).cpu().numpy().astype(np.float32)

        torch.save(model.state_dict(), os.path.join(run_dir, "best_model.pt"))
        plot_loss_curves(train_hist, val_hist, os.path.join(run_dir, "loss_curves.png"))
        plot_xshape_overview(
            clean=yte,
            noisy=xte,
            den=pred,
            branch=branch_te,
            out_png=os.path.join(run_dir, "xshape_overview.png"),
            n_plot=args.n_plot,
        )
        js = {
            "run": int(k),
            "best_val": float(best_val),
            "best_epoch": int(best_epoch),
            "err": float(err),
            "err_noisy": float(err_noisy),
            "denoise_gain": float(err_noisy - err),
            "sigma": float(args.sigma),
            "n_train": int(args.n_train),
            "n_test": int(args.n_test),
            "angle_deg": float(args.angle_deg),
            "intersection_margin": float(args.intersection_margin),
        }
        with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(js, f, indent=2)
        results.append(js)
        print(
            f"[xshape] run={k} err={err:.6f} baseline={err_noisy:.6f} "
            f"gain={err_noisy - err:.6f} best_val={best_val:.6f}"
        )

    cfg = vars(args).copy()
    cfg["hidden_dims_parsed"] = hidden_dims
    cfg["results"] = results
    cfg["err_mean"] = float(np.mean([r["err"] for r in results]))
    cfg["err_noisy_mean"] = float(np.mean([r["err_noisy"] for r in results]))
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    print(
        f"[xshape-summary] err_mean={cfg['err_mean']:.6f} "
        f"baseline_mean={cfg['err_noisy_mean']:.6f}"
    )


if __name__ == "__main__":
    main()
