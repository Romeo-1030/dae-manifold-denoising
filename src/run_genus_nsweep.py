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
    eval_per_sample_l2sq,
    parse_int_list,
    plot_loss_curves,
    plot_n_aggregate_loss,
    train_one,
)
from dataset.genus_implicit import sample_genus2_implicit


def sample_clean_from_pool(pool: np.ndarray, n: int, seed: int) -> np.ndarray:
    if pool.ndim != 2:
        raise ValueError("clean_npy must be a 2D array [N, D].")
    rng = np.random.default_rng(seed)
    if len(pool) >= n:
        idx = rng.choice(len(pool), size=n, replace=False)
    else:
        idx = rng.choice(len(pool), size=n, replace=True)
    return pool[idx].astype(np.float32, copy=False)


def build_auto_out_dir(args, n_list, hidden_dims):
    n_min = int(min(n_list))
    n_max = int(max(n_list))
    h_tag = "x".join(str(int(h)) for h in hidden_dims)
    exp = (
        f"genus{int(args.genus)}_D{int(args.D)}_d2"
        f"_sigma{_fmt_float(float(args.sigma))}"
        f"_c{_fmt_float(float(args.c))}"
        f"_m{int(args.m)}"
        f"_h{h_tag}"
        f"_K{int(args.K)}"
        f"_ep{int(args.epochs)}"
        f"_lr{_fmt_float(float(args.lr))}"
        f"_n{n_min}-{n_max}"
        f"_a{_fmt_float(float(args.a))}"
        f"_clevel{_fmt_float(float(args.c_level))}"
        f"_box{_fmt_float(float(args.box_radius))}"
    )
    if args.exp_suffix:
        exp = f"{exp}_{args.exp_suffix}"
    return os.path.join("runs", "genus_nsweep", exp)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=str, default="auto")
    p.add_argument("--exp_suffix", type=str, default="")
    p.add_argument("--genus", type=int, default=2, choices=[2])
    p.add_argument("--clean_npy", type=str, default="", help="Optional clean manifold point cloud [N, D].")
    p.add_argument("--a", type=float, default=2.8, help="Implicit surface parameter a.")
    p.add_argument("--c_level", type=float, default=1.0, help="Implicit level-set constant.")
    p.add_argument("--box_radius", type=float, default=3.2, help="Sampling box half-width for implicit surface.")
    p.add_argument("--band", type=float, default=0.05, help="Acceptance band around implicit level set.")
    p.add_argument("--project_steps", type=int, default=4)
    p.add_argument("--sample_batch", type=int, default=30000)
    p.add_argument("--disable_axis_normalize", action="store_true")
    p.add_argument("--D", type=int, default=3)
    p.add_argument("--sigma", type=float, default=0.08)
    p.add_argument("--c", type=float, default=1.0)
    p.add_argument("--m", type=int, default=8)
    p.add_argument("--hidden_dims", type=str, default="512,256,64")
    p.add_argument("--n_list", type=str, required=True)
    p.add_argument("--n_test", type=int, default=2000)
    p.add_argument("--K", type=int, default=2)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--print_every", type=int, default=20)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.D < 3:
        raise ValueError(f"Genus experiment requires D>=3, got D={args.D}.")

    n_list = parse_int_list(args.n_list)
    hidden_dims = parse_int_list(args.hidden_dims)
    if args.out_dir in ("", "auto"):
        args.out_dir = build_auto_out_dir(args, n_list, hidden_dims)

    clean_pool = None
    if args.clean_npy:
        clean_pool = np.load(args.clean_npy)
        if clean_pool.ndim != 2 or clean_pool.shape[1] != args.D:
            raise ValueError(f"clean_npy shape must be [N, {args.D}]. Got {clean_pool.shape}.")

    os.makedirs(args.out_dir, exist_ok=True)
    cfg = vars(args).copy()
    cfg["dataset"] = f"genus{args.genus}"
    cfg["d"] = 2
    cfg["n_list_parsed"] = [int(x) for x in n_list]
    cfg["hidden_dims_parsed"] = [int(x) for x in hidden_dims]
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    err_all, l2_rmse_all, l2_rmse_noisy_all, err_noisy_all = [], [], [], []

    for n_train in n_list:
        vals, l2_rmses, l2_rmses_noisy, errs_noisy = [], [], [], []
        train_hist_n, test_hist_n = [], []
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
                    test_hist_n.append([float(v) for v in hist["test_loss"]])
                continue

            seed_train = 10000 + 17 * n_train + k
            seed_test = 999
            seed_noise_tr = 20000 + 17 * n_train + k
            seed_noise_te = 30000 + 17 * n_train + k
            seed_model = 40000 + 17 * n_train + k
            torch.manual_seed(seed_model)
            np.random.seed(seed_model)

            if clean_pool is None:
                ytr3 = sample_genus2_implicit(
                    n=n_train,
                    seed=seed_train,
                    a=args.a,
                    c_level=args.c_level,
                    box_radius=args.box_radius,
                    band=args.band,
                    project_steps=args.project_steps,
                    batch_size=args.sample_batch,
                    axis_normalize=not args.disable_axis_normalize,
                )
                yte3 = sample_genus2_implicit(
                    n=args.n_test,
                    seed=seed_test,
                    a=args.a,
                    c_level=args.c_level,
                    box_radius=args.box_radius,
                    band=args.band,
                    project_steps=args.project_steps,
                    batch_size=args.sample_batch,
                    axis_normalize=not args.disable_axis_normalize,
                )
                ytr = np.zeros((n_train, args.D), dtype=np.float32)
                yte = np.zeros((args.n_test, args.D), dtype=np.float32)
                ytr[:, :3] = ytr3.astype(np.float32)
                yte[:, :3] = yte3.astype(np.float32)
            else:
                ytr = sample_clean_from_pool(clean_pool, n=n_train, seed=seed_train)
                yte = sample_clean_from_pool(clean_pool, n=args.n_test, seed=seed_test)

            xtr = add_scaled_gaussian_noise(ytr, sigma=args.sigma, c=args.c, D=args.D, seed=seed_noise_tr)
            xte = add_scaled_gaussian_noise(yte, sigma=args.sigma, c=args.c, D=args.D, seed=seed_noise_te)

            train_loader = DataLoader(
                TensorDataset(torch.from_numpy(xtr), torch.from_numpy(ytr)),
                batch_size=args.batch_size, shuffle=True
            )
            test_loader = DataLoader(
                TensorDataset(torch.from_numpy(xte), torch.from_numpy(yte)),
                batch_size=max(args.batch_size, 2048), shuffle=False
            )

            model = DAE(D=args.D, m=args.m, hidden_dims=hidden_dims)
            best_test, best_epoch, train_hist, test_hist = train_one(
                model, train_loader, test_loader,
                epochs=args.epochs, lr=args.lr, device=device, print_every=args.print_every
            )
            train_hist_n.append(train_hist)
            test_hist_n.append(test_hist)

            best_eval = eval_per_sample_l2sq(model, torch.from_numpy(xte), torch.from_numpy(yte), device=device)
            l2_rmse_orig = float(np.sqrt(best_eval))
            err_noisy = float(np.mean(np.sum((xte - yte) ** 2, axis=1)))
            l2_rmse_noisy = float(np.sqrt(err_noisy))
            denoise_gain = float(err_noisy - best_eval)
            denoise_gain_ratio = float(denoise_gain / max(err_noisy, 1e-12))

            with open(summ, "w", encoding="utf-8") as f:
                json.dump({
                    "n_train": int(n_train),
                    "run": int(k),
                    "best_eval": float(best_eval),
                    "l2_rmse_orig": float(l2_rmse_orig),
                    "l2_rmse_noisy": float(l2_rmse_noisy),
                    "err_noisy": float(err_noisy),
                    "denoise_gain": denoise_gain,
                    "denoise_gain_ratio": denoise_gain_ratio,
                    "best_ckpt_epoch": int(best_epoch),
                    "best_ckpt_test": float(best_test),
                    "checkpoint": "best_model.pt",
                }, f, indent=2)
            torch.save(model.state_dict(), os.path.join(run_dir, "best_model.pt"))
            with open(os.path.join(run_dir, "loss_history.json"), "w", encoding="utf-8") as f:
                json.dump({"epochs": int(args.epochs), "train_loss": train_hist, "test_loss": test_hist}, f, indent=2)
            plot_loss_curves(train_hist, test_hist, os.path.join(run_dir, "loss_curves.png"))

            vals.append(best_eval)
            l2_rmses.append(l2_rmse_orig)
            l2_rmses_noisy.append(l2_rmse_noisy)
            errs_noisy.append(err_noisy)
            print(
                f"[genus{args.genus}] sigma={args.sigma} n={n_train:6d} run={k} "
                f"err={best_eval:.6f} baseline={err_noisy:.6f} gain={denoise_gain:.6f} "
                f"l2_RMSE={l2_rmse_orig:.6f} noisy_l2_RMSE={l2_rmse_noisy:.6f}"
            )

        err_all.append(np.array(vals, dtype=np.float64))
        l2_rmse_all.append(np.array(l2_rmses, dtype=np.float64))
        l2_rmse_noisy_all.append(np.array(l2_rmses_noisy, dtype=np.float64))
        err_noisy_all.append(np.array(errs_noisy, dtype=np.float64))
        if train_hist_n and test_hist_n:
            n_dir = os.path.join(args.out_dir, f"n_{n_train}")
            plot_n_aggregate_loss(train_hist_n, test_hist_n, os.path.join(n_dir, "loss_curves_aggregate.png"))

    err_all = np.stack(err_all, axis=0)
    l2_rmse_all = np.stack(l2_rmse_all, axis=0)
    l2_rmse_noisy_all = np.stack(l2_rmse_noisy_all, axis=0)
    err_noisy_all = np.stack(err_noisy_all, axis=0)

    out_npz = os.path.join(args.out_dir, "nsweep_results.npz")
    cfg_npz = cfg.copy()
    cfg_npz["n_list_cli"] = cfg_npz.pop("n_list")
    np.savez(
        out_npz,
        **cfg_npz,
        n_list=np.array(n_list, dtype=np.int64),
        err_all=err_all, err_mean=err_all.mean(axis=1), err_std=err_all.std(axis=1, ddof=1) if args.K > 1 else np.zeros(len(n_list)),
        l2_rmse_all=l2_rmse_all, l2_rmse_mean=l2_rmse_all.mean(axis=1), l2_rmse_std=l2_rmse_all.std(axis=1, ddof=1) if args.K > 1 else np.zeros(len(n_list)),
        l2_rmse_noisy_all=l2_rmse_noisy_all, l2_rmse_noisy_mean=l2_rmse_noisy_all.mean(axis=1),
        err_noisy_mean=err_noisy_all.mean(axis=1),
    )
    print(f"saved: {out_npz}")


if __name__ == "__main__":
    main()
