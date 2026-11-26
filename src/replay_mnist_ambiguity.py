"""Replay Figure 4's selected noise draws without fitting the selection classifier."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from run_circle_nsweep import DAE
from visualize_mnist_all_digits_intro import load_mnist_test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads(Path("results/mnist_17_candidate.json").read_text())
    test, labels = load_mnist_test("data")
    model = DAE(784, 64, [256, 128])
    model.load_state_dict(torch.load(metadata["checkpoint"], map_location="cpu", weights_only=True))
    model.eval()
    fig, axes = plt.subplots(2, 5, figsize=(11.8, 4.7))
    titles = ("Clean", "Noisy A", "Denoised A", "Noisy B", "Denoised B")
    for row, sample in enumerate(metadata["candidates"]):
        index = sample["test_index"]
        assert labels[index] == sample["source_class"]
        clean = test[index]
        trials = [sample["source_realization_index"], sample["target_realization_index"]]
        rng = np.random.default_rng(sample["replay_noise_seed"])
        noise = rng.normal(0, metadata["pixel_noise_std"], (max(trials)+1, 784)).astype(np.float32)
        noisy = clean + noise[trials]
        with torch.inference_mode():
            denoised = model(torch.from_numpy(noisy)).numpy()
        panels = (clean, noisy[0], denoised[0], noisy[1], denoised[1])
        for col, panel in enumerate(panels):
            axis = axes[row, col]
            axis.imshow(panel.reshape(28, 28), cmap="gray", vmin=0, vmax=1,
                        interpolation="nearest")
            axis.set_axis_off()
            if row == 0:
                axis.set_title(titles[col], fontsize=16, fontweight="bold")
    fig.subplots_adjust(left=.003, right=.997, bottom=.005, top=.93, wspace=.09, hspace=.005)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
