#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from run_circle_nsweep import DAE, add_scaled_gaussian_noise, parse_int_list


def load_mnist_test(data_root: str) -> tuple[np.ndarray, np.ndarray]:
    from torchvision import datasets

    dataset = datasets.MNIST(root=data_root, train=False, download=False)
    images = dataset.data.numpy().astype(np.float32) / 255.0
    labels = dataset.targets.numpy().astype(np.int64)
    return images.reshape(len(images), -1), labels


def select_one_per_digit(labels: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    selected = []
    for digit in range(10):
        candidates = np.flatnonzero(labels == digit)
        if candidates.size == 0:
            raise ValueError(f"No test sample found for digit {digit}.")
        selected.append(int(rng.choice(candidates)))
    return np.asarray(selected, dtype=np.int64)


def choose_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a label-free 3x10 MNIST denoising figure from one all-digits DAE."
    )
    parser.add_argument("--run_dir", required=True, help="Experiment path ending in n_*/run_*.")
    parser.add_argument("--seed_vis", type=int, default=123)
    parser.add_argument("--seed_noise", type=int, default=300000)
    parser.add_argument(
        "--sigma_vis",
        type=float,
        default=None,
        help="Optional visualization noise level; defaults to the training sigma.",
    )
    parser.add_argument(
        "--out_png",
        default="runs/latent_space_vis/mnist_sigma5_recon_3x10_intro_nolabels.png",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    exp_dir = run_dir.parent.parent
    with (exp_dir / "config.json").open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    with (run_dir / "summary.json").open("r", encoding="utf-8") as handle:
        summary = json.load(handle)

    if str(config.get("digits", "")).strip():
        raise ValueError("This figure requires an all-digits experiment.")

    dimension = int(config["D"])
    bottleneck = int(config["m"])
    hidden_dims = parse_int_list(config["hidden_dims"])
    sigma_train = float(config["sigma"])
    sigma_vis = sigma_train if args.sigma_vis is None else args.sigma_vis
    scale_c = float(config["c"])

    clean_all, labels = load_mnist_test(str(config.get("data_root", "data")))
    selected = select_one_per_digit(labels, seed=args.seed_vis)
    clean = clean_all[selected]
    noisy = add_scaled_gaussian_noise(
        clean,
        sigma=sigma_vis,
        c=scale_c,
        D=dimension,
        seed=args.seed_noise,
    )

    device = choose_device()
    model = DAE(D=dimension, m=bottleneck, hidden_dims=hidden_dims).to(device)
    state = torch.load(run_dir / "best_model.pt", map_location=device)
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        denoised = model(torch.from_numpy(noisy).to(device)).cpu().numpy()

    side = int(round(np.sqrt(dimension)))
    if side * side != dimension:
        raise ValueError(f"Expected square images, got D={dimension}.")
    rows = [
        clean.reshape(10, side, side),
        noisy.reshape(10, side, side),
        denoised.reshape(10, side, side),
    ]

    fig, axes = plt.subplots(3, 10, figsize=(20, 6), squeeze=False)
    for row_idx, row in enumerate(rows):
        for col_idx in range(10):
            axes[row_idx, col_idx].imshow(
                row[col_idx],
                cmap="gray",
                vmin=0.0,
                vmax=1.0,
                interpolation="nearest",
            )
            axes[row_idx, col_idx].set_xticks([])
            axes[row_idx, col_idx].set_yticks([])

    fig.tight_layout(pad=0.08, w_pad=0.55, h_pad=0.55)
    output = Path(args.out_png)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    pixel_noise_std = sigma_vis / np.sqrt(scale_c * dimension)
    print(f"saved: {output}")
    print(
        f"checkpoint={run_dir / 'best_model.pt'} n_train={summary['n_train']} "
        f"architecture={dimension}-{hidden_dims}-{bottleneck}-"
        f"{list(reversed(hidden_dims))}-{dimension} "
        f"sigma_train={sigma_train:g} sigma_vis={sigma_vis:g} "
        f"pixel_noise_std={pixel_noise_std:.6f} device={device}"
    )


if __name__ == "__main__":
    main()
