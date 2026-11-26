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
from dataset.swissroll import sample_swissroll


def build_auto_out_dir(args, n_list, hidden_dims):
    n_min = int(min(n_list))
    n_max = int(max(n_list))
    h_tag = "x".join(str(int(h)) for h in hidden_dims)
    exp = (
        f"swissroll_D{int(args.D)}_d2"
        f"_sigma{_fmt_float(float(args.sigma))}"
        f"_c{_fmt_float(float(args.c))}"
        f"_t{_fmt_float(float(args.t_min_pi))}-{_fmt_float(float(args.t_max_pi))}pi"
        f"_h{_fmt_float(float(args.h_min))}-{_fmt_float(float(args.h_max))}"
        f"_m{int(args.m)}"
        f"_h{h_tag}"
        f"_K{int(args.K)}"
        f"_ep{int(args.epochs)}"
        f"_lr{_fmt_float(float(args.lr))}"
        f"_n{n_min}-{n_max}"
    )
    if args.exp_suffix:
        exp = f"{exp}_{args.exp_suffix}"
    return os.path.join("runs", "swissroll_nsweep", exp)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=str, default="auto")
    p.add_argument("--exp_suffix", type=str, default="")
    p.add_argument("--D", type=int, default=3)
    p.add_argument("--t_min_pi", type=float, default=1.5, help="Lower bound of t/pi.")
    p.add_argument("--t_max_pi", type=float, default=4.5, help="Upper bound of t/pi.")
    p.add_argument("--h_min", type=float, default=-1.0)
    p.add_argument("--h_max", type=float, default=1.0)
    p.add_argument("--disable_axis_normalize", action="store_true")
    p.add_argument("--sigma", type=float, default=0.06)
    p.add_argument("--c", type=float, default=1.0)
    p.add_argument("--m", type=int, default=8)
    p.add_argument("--hidden_dims", type=str, default="512,256,64")
    p.add_argument("--n_list", type=str, required=True)
    p.add_argument("--n_test", type=int, default=2000)
    p.add_argument("--K", type=int, default=2)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--print_every", type=int, default=20)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.D < 3:
        raise ValueError(f"Swiss roll requires D>=3, got D={args.D}.")
    if args.t_min_pi >= args.t_max_pi:
        raise ValueError("Need t_min_pi < t_max_pi.")
    if args.h_min >= args.h_max:
        raise ValueError("Need h_min < h_max.")

    n_list = parse_int_list(args.n_list)
    hidden_dims = parse_int_list(args.hidden_dims)
    if args.out_dir in ("", "auto"):
        args.out_dir = build_auto_out_dir(args, n_list, hidden_dims)

    os.makedirs(args.out_dir, exist_ok=True)
    cfg = vars(args).copy()
    cfg["dataset"] = "swissroll"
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

            ytr = sample_swissroll(
                n=n_train, D=args.D, seed=seed_train,
                t_min_pi=args.t_min_pi, t_max_pi=args.t_max_pi,
                h_min=args.h_min, h_max=args.h_max,
                axis_normalize=not args.disable_axis_normalize,
            ).astype(np.float32)
            yte = sample_swissroll(
                n=args.n_test, D=args.D, seed=seed_test,
                t_min_pi=args.t_min_pi, t_max_pi=args.t_max_pi,
                h_min=args.h_min, h_max=args.h_max,
                axis_normalize=not args.disable_axis_normalize,
            ).astype(np.float32)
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

            with open(summ, "w", encoding="utf-8") as f:
                json.dump({
                    "n_train": int(n_train),
                    "run": int(k),
                    "best_eval": float(best_eval),
                    "l2_rmse_orig": float(l2_rmse_orig),
                    "l2_rmse_noisy": float(l2_rmse_noisy),
                    "err_noisy": float(err_noisy),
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
                f"[swissroll] sigma={args.sigma} n={n_train:6d} run={k} "
                f"err={best_eval:.6f} l2_RMSE={l2_rmse_orig:.6f} noisy_l2_RMSE={l2_rmse_noisy:.6f}"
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
