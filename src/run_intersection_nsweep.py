#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from run_circle_nsweep import (
    DAE,
    _fmt_float,
    add_scaled_gaussian_noise,
    parse_int_list,
    plot_loss_curves,
    plot_n_aggregate_loss,
)
from run_intersection_sanity import plot_xshape_overview, sample_xshape, train_one


def build_auto_out_dir(args, n_list: list[int], hidden_dims: list[int]) -> str:
    n_min = int(min(n_list))
    n_max = int(max(n_list))
    h_tag = "x".join(str(int(h)) for h in hidden_dims)
    exp = (
        f"xshape_D{int(args.D)}_d1"
        f"_sigma{_fmt_float(float(args.sigma))}"
        f"_c{_fmt_float(float(args.c))}"
        f"_angle{_fmt_float(float(args.angle_deg))}"
        f"_margin{_fmt_float(float(args.intersection_margin))}"
        f"_m{int(args.m)}"
        f"_h{h_tag}"
        f"_K{int(args.K)}"
        f"_ep{int(args.epochs)}"
        f"_lr{_fmt_float(float(args.lr))}"
        f"_n{n_min}-{n_max}"
    )
    if args.exp_suffix:
        exp = f"{exp}_{args.exp_suffix}"
    return os.path.join("runs", "intersection_nsweep", exp)


@torch.no_grad()
def eval_per_sample_l2sq_np(model: DAE, x: np.ndarray, y: np.ndarray, device: str) -> float:
    model.eval()
    xb = torch.from_numpy(x.astype(np.float32)).to(device)
    yb = torch.from_numpy(y.astype(np.float32)).to(device)
    out = model(xb)
    return float(((out - yb) ** 2).sum(dim=1).mean().item())


def main() -> None:
    p = argparse.ArgumentParser(description="n-sweep for intersecting X-shape manifolds.")
    p.add_argument("--out_dir", type=str, default="auto")
    p.add_argument("--exp_suffix", type=str, default="")
    p.add_argument("--D", type=int, default=2)
    p.add_argument("--d", type=int, default=1)
    p.add_argument("--sigma", type=float, default=0.12)
    p.add_argument("--c", type=float, default=1.0)
    p.add_argument("--m", type=int, default=2)
    p.add_argument("--hidden_dims", type=str, default="64,32")
    p.add_argument("--n_list", type=str, required=True)
    p.add_argument("--n_test", type=int, default=2000)
    p.add_argument("--K", type=int, default=3)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--print_every", type=int, default=20)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--angle_deg", type=float, default=45.0)
    p.add_argument("--branch_prob", type=float, default=0.5)
    p.add_argument("--intersection_margin", type=float, default=0.0)
    p.add_argument("--n_plot", type=int, default=1200)
    args = p.parse_args()

    n_list = parse_int_list(args.n_list)
    hidden_dims = parse_int_list(args.hidden_dims)
    if not n_list:
        raise ValueError("--n_list must be non-empty.")
    if not hidden_dims:
        raise ValueError("--hidden_dims must be non-empty.")
    if args.out_dir in ("", "auto"):
        args.out_dir = build_auto_out_dir(args, n_list=n_list, hidden_dims=hidden_dims)

    os.makedirs(args.out_dir, exist_ok=True)
    cfg = vars(args).copy()
    cfg["dataset"] = "xshape"
    cfg["n_list_parsed"] = [int(x) for x in n_list]
    cfg["hidden_dims_parsed"] = [int(x) for x in hidden_dims]
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    device = (
        "cuda" if torch.cuda.is_available()
        else "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"[device] using {device}")

    err_all = []
    err_noisy_all = []

    for n_train in n_list:
        vals = []
        errs_noisy = []
        train_hist_n = []
        val_hist_n = []

        for k in range(args.K):
            run_dir = os.path.join(args.out_dir, f"n_{n_train}", f"run_{k}")
            os.makedirs(run_dir, exist_ok=True)
            summ = os.path.join(run_dir, "summary.json")
            if args.resume and os.path.exists(summ):
                with open(summ, "r", encoding="utf-8") as f:
                    js = json.load(f)
                vals.append(float(js["err"]))
                errs_noisy.append(float(js["err_noisy"]))
                hist_json = os.path.join(run_dir, "loss_history.json")
                if os.path.exists(hist_json):
                    with open(hist_json, "r", encoding="utf-8") as f:
                        hist = json.load(f)
                    train_hist_n.append([float(v) for v in hist["train_loss"]])
                    val_hist_n.append([float(v) for v in hist["val_loss"]])
                continue

            seed_clean_tr = 10000 + 17 * n_train + k
            seed_clean_te = 20000 + k
            seed_noise_tr = 30000 + 17 * n_train + k
            seed_noise_te = 40000 + 17 * n_train + k
            seed_model = 50000 + 17 * n_train + k
            seed_split = 60000 + 17 * n_train + k

            ytr, _ = sample_xshape(
                n=n_train,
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

            rng = np.random.default_rng(seed_split)
            perm = rng.permutation(n_train)
            n_val = max(1, int(round(args.val_ratio * n_train)))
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
            train_hist_n.append(train_hist)
            val_hist_n.append(val_hist)

            err = eval_per_sample_l2sq_np(model, xte, yte, device=device)
            err_noisy = float(np.mean(np.sum((xte - yte) ** 2, axis=1)))
            with torch.no_grad():
                pred = model(torch.from_numpy(xte.astype(np.float32)).to(device)).cpu().numpy().astype(np.float32)

            torch.save(model.state_dict(), os.path.join(run_dir, "best_model.pt"))
            with open(os.path.join(run_dir, "loss_history.json"), "w", encoding="utf-8") as f:
                json.dump({"epochs": int(args.epochs), "train_loss": train_hist, "val_loss": val_hist}, f, indent=2)
            plot_loss_curves(train_hist, val_hist, os.path.join(run_dir, "loss_curves.png"))
            if k == 0:
                plot_xshape_overview(
                    clean=yte,
                    noisy=xte,
                    den=pred,
                    branch=branch_te,
                    out_png=os.path.join(run_dir, "xshape_overview.png"),
                    n_plot=args.n_plot,
                )

            js = {
                "n_train": int(n_train),
                "run": int(k),
                "best_val": float(best_val),
                "best_epoch": int(best_epoch),
                "err": float(err),
                "err_noisy": float(err_noisy),
                "denoise_gain": float(err_noisy - err),
                "sigma": float(args.sigma),
                "n_test": int(args.n_test),
                "angle_deg": float(args.angle_deg),
                "intersection_margin": float(args.intersection_margin),
                "branch_prob": float(args.branch_prob),
                "checkpoint": "best_model.pt",
            }
            with open(summ, "w", encoding="utf-8") as f:
                json.dump(js, f, indent=2)

            vals.append(err)
            errs_noisy.append(err_noisy)
            print(
                f"[xshape] sigma={args.sigma} n={n_train:6d} run={k} "
                f"err={err:.6f} baseline={err_noisy:.6f} gain={err_noisy - err:.6f}"
            )

        err_all.append(np.array(vals, dtype=np.float64))
        err_noisy_all.append(np.array(errs_noisy, dtype=np.float64))
        if train_hist_n and val_hist_n:
            n_dir = os.path.join(args.out_dir, f"n_{n_train}")
            plot_n_aggregate_loss(train_hist_n, val_hist_n, os.path.join(n_dir, "loss_curves_aggregate.png"))

    err_all = np.stack(err_all, axis=0)
    err_noisy_all = np.stack(err_noisy_all, axis=0)
    out_npz = os.path.join(args.out_dir, "nsweep_results.npz")
    cfg_npz = cfg.copy()
    cfg_npz["n_list_cli"] = cfg_npz.pop("n_list")
    np.savez(
        out_npz,
        **cfg_npz,
        n_list=np.array(n_list, dtype=np.int64),
        err_all=err_all,
        err_mean=err_all.mean(axis=1),
        err_std=err_all.std(axis=1, ddof=1) if args.K > 1 else np.zeros(len(n_list)),
        err_noisy_all=err_noisy_all,
        err_noisy_mean=err_noisy_all.mean(axis=1),
        err_noisy_std=err_noisy_all.std(axis=1, ddof=1) if args.K > 1 else np.zeros(len(n_list)),
    )
    print(f"saved: {out_npz}")


if __name__ == "__main__":
    main()
