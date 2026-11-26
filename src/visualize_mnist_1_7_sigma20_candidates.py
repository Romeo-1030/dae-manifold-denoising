#!/usr/bin/env python3
"""Generate contact sheets of visually distinct MNIST 1/7 reconstructions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from run_circle_nsweep import DAE, parse_int_list
from visualize_mnist_1_7_ambiguity import choose_device, load_mnist
from visualize_mnist_1_7_fixed_sigma import evaluate_realizations


def score_candidate(
    model: DAE,
    classifier,
    clean: np.ndarray,
    source_class: int,
    sigma: float,
    trials: int,
    seed: int,
    device: str,
) -> dict | None:
    target_class = 7 if source_class == 1 else 1
    noisy, denoised, probabilities = evaluate_realizations(
        model,
        classifier,
        clean,
        sigma=sigma,
        count=trials,
        seed=seed,
        device=device,
    )
    predicted = classifier.classes_[np.argmax(probabilities, axis=1)]
    source_mask = predicted == source_class
    target_mask = predicted == target_class
    if not source_mask.any() or not target_mask.any():
        return None

    switch_rate = float(target_mask.mean())
    source_mean = denoised[source_mask].mean(axis=0)
    target_mean = denoised[target_mask].mean(axis=0)
    mean_separation = float(np.linalg.norm(source_mean - target_mean))
    balance = 4.0 * switch_rate * (1.0 - switch_rate)
    return {
        "score": mean_separation * np.sqrt(balance),
        "switch_rate_screen": switch_rate,
        "mean_separation_screen": mean_separation,
        "noisy": noisy,
        "denoised": denoised,
        "probabilities": probabilities,
        "predicted": predicted,
    }


def select_realization(
    result: dict,
    classifier,
    desired_class: int,
) -> int:
    class_to_column = {
        int(label): column for column, label in enumerate(classifier.classes_)
    }
    candidates = np.flatnonzero(result["predicted"] == desired_class)
    confidence = result["probabilities"][
        candidates, class_to_column[desired_class]
    ]
    return int(candidates[np.argmax(confidence)])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--sigma", type=float, default=20.0)
    parser.add_argument("--per_class", type=int, default=6)
    parser.add_argument("--candidate_count", type=int, default=160)
    parser.add_argument("--screen_trials", type=int, default=256)
    parser.add_argument("--rows_per_page", type=int, default=4)
    parser.add_argument("--seed", type=int, default=202007)
    parser.add_argument(
        "--selected_ids",
        default="",
        help="Optional comma-separated candidate IDs to include after ranking.",
    )
    parser.add_argument(
        "--simple_labels",
        action="store_true",
        help="Hide row labels and use larger bold column titles.",
    )
    parser.add_argument(
        "--competing_only",
        action="store_true",
        help="Plot only clean, competing-class noisy, and denoised panels.",
    )
    parser.add_argument(
        "--out_prefix",
        default="runs/latent_space_vis/mnist_1_7_sigma20_candidates",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    exp_dir = run_dir.parent.parent
    with (exp_dir / "config.json").open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    sigma_train = float(config["sigma"])
    if not np.isclose(args.sigma, sigma_train):
        raise ValueError(
            f"Matched experiment requires sigma={sigma_train:g}, got {args.sigma:g}."
        )

    dimension = int(config["D"])
    hidden_dims = parse_int_list(config["hidden_dims"])
    bottleneck = int(config["m"])
    device = choose_device()
    model = DAE(D=dimension, m=bottleneck, hidden_dims=hidden_dims).to(device)
    model.load_state_dict(torch.load(run_dir / "best_model.pt", map_location=device))
    model.eval()

    train_images, train_labels = load_mnist(
        str(config.get("data_root", "data")),
        train=True,
    )
    test_images, test_labels = load_mnist(
        str(config.get("data_root", "data")),
        train=False,
    )
    train_mask = np.isin(train_labels, [1, 7])
    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=2000, random_state=args.seed),
    )
    classifier.fit(train_images[train_mask], train_labels[train_mask])
    class_to_column = {
        int(label): column for column, label in enumerate(classifier.classes_)
    }

    rng = np.random.default_rng(args.seed)
    candidates = []
    for source_class in (1, 7):
        source_indices = np.flatnonzero(test_labels == source_class)
        clean_probabilities = classifier.predict_proba(test_images[source_indices])
        clean_predictions = classifier.classes_[
            np.argmax(clean_probabilities, axis=1)
        ]
        source_confidence = clean_probabilities[:, class_to_column[source_class]]
        eligible = source_indices[
            (clean_predictions == source_class) & (source_confidence >= 0.8)
        ]
        rng.shuffle(eligible)
        eligible = eligible[: min(args.candidate_count, eligible.size)]

        scored = []
        for rank, test_index in enumerate(eligible):
            result = score_candidate(
                model,
                classifier,
                test_images[test_index],
                source_class=source_class,
                sigma=args.sigma,
                trials=args.screen_trials,
                seed=args.seed + source_class * 1_000_000 + rank,
                device=device,
            )
            if result is None:
                continue
            result.update(
                {
                    "source_class": source_class,
                    "target_class": 7 if source_class == 1 else 1,
                    "test_index": int(test_index),
                    "clean": test_images[test_index],
                    "clean_source_probability": float(
                        classifier.predict_proba(test_images[test_index][None, :])[
                            0, class_to_column[source_class]
                        ]
                    ),
                }
            )
            scored.append(result)

        scored.sort(key=lambda item: item["score"], reverse=True)
        candidates.extend(scored[: args.per_class])

    candidates.sort(
        key=lambda item: (item["source_class"], -item["score"])
    )
    for candidate_id, candidate in enumerate(candidates, start=1):
        source_index = select_realization(
            candidate,
            classifier,
            candidate["source_class"],
        )
        target_index = select_realization(
            candidate,
            classifier,
            candidate["target_class"],
        )
        candidate["candidate_id"] = candidate_id
        candidate["source_index"] = source_index
        candidate["target_index"] = target_index

    if args.selected_ids:
        selected_id_order = [
            int(value) for value in args.selected_ids.split(",") if value.strip()
        ]
        selected_ids = set(selected_id_order)
        candidates = [
            candidate
            for candidate in candidates
            if candidate["candidate_id"] in selected_ids
        ]
        candidates.sort(
            key=lambda candidate: selected_id_order.index(candidate["candidate_id"])
        )
        if len(candidates) != len(selected_ids):
            found = {candidate["candidate_id"] for candidate in candidates}
            raise ValueError(f"Candidate IDs not found: {sorted(selected_ids - found)}")

    output_prefix = Path(args.out_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    page_paths = []
    for page_index, start in enumerate(
        range(0, len(candidates), args.rows_per_page),
        start=1,
    ):
        page = candidates[start : start + args.rows_per_page]
        column_count = 3 if args.competing_only else 5
        fig, axes = plt.subplots(
            len(page),
            column_count,
            figsize=(11.8 * column_count / 5.0, 2.35 * len(page)),
            squeeze=False,
        )
        mixed_sources = len(
            {candidate["source_class"] for candidate in page}
        ) > 1
        for row_index, candidate in enumerate(page):
            source = candidate["source_class"]
            target = candidate["target_class"]
            source_index = candidate["source_index"]
            target_index = candidate["target_index"]
            if args.competing_only:
                panels = [
                    ("Clean", candidate["clean"]),
                    ("Noisy", candidate["noisy"][target_index]),
                    ("Denoised", candidate["denoised"][target_index]),
                ]
            else:
                panels = [
                    ("Clean", candidate["clean"]),
                    ("Noisy A", candidate["noisy"][source_index]),
                    (
                        "Denoised A"
                        if mixed_sources
                        else f"Denoised A ({source}-like)",
                        candidate["denoised"][source_index],
                    ),
                    ("Noisy B", candidate["noisy"][target_index]),
                    (
                        "Denoised B"
                        if mixed_sources
                        else f"Denoised B ({target}-like)",
                        candidate["denoised"][target_index],
                    ),
                ]
            for column_index, (title, image) in enumerate(panels):
                axis = axes[row_index, column_index]
                axis.imshow(
                    image.reshape(28, 28),
                    cmap="gray",
                    vmin=0.0,
                    vmax=1.0,
                    interpolation="nearest",
                )
                axis.set_xticks([])
                axis.set_yticks([])
                if row_index == 0:
                    axis.set_title(
                        title,
                        fontsize=16 if args.simple_labels else 12,
                        fontweight="bold" if args.simple_labels else "normal",
                        pad=10 if args.simple_labels else 6,
                    )
                if column_index == 0 and not args.simple_labels:
                    axis.set_ylabel(
                        f"C{candidate['candidate_id']:02d}\n"
                        f"source {source}\nA:{source}, B:{target}",
                        fontsize=12,
                    )
        fig.tight_layout(pad=0.35, w_pad=0.65, h_pad=0.65)
        page_path = Path(f"{output_prefix}_page{page_index}.png")
        fig.savefig(page_path, dpi=220, bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)
        page_paths.append(str(page_path))

    metadata = {
        "checkpoint": str(run_dir / "best_model.pt"),
        "sigma_train": sigma_train,
        "sigma_test": args.sigma,
        "pixel_noise_std": args.sigma / np.sqrt(dimension),
        "selection": (
            "Clean samples are correctly classified with probability at least 0.8. "
            "Candidates are ranked by separation between the mean source-class and "
            "competing-class reconstructions, weighted toward nondegenerate switch rates."
        ),
        "pages": page_paths,
        "candidates": [
            {
                "candidate_id": candidate["candidate_id"],
                "source_class": candidate["source_class"],
                "target_class": candidate["target_class"],
                "test_index": candidate["test_index"],
                "score": candidate["score"],
                "switch_rate_screen": candidate["switch_rate_screen"],
                "mean_separation_screen": candidate["mean_separation_screen"],
                "clean_source_probability": candidate[
                    "clean_source_probability"
                ],
                "source_realization_index": candidate["source_index"],
                "target_realization_index": candidate["target_index"],
            }
            for candidate in candidates
        ],
    }
    metadata_path = Path(f"{output_prefix}.json")
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    for page_path in page_paths:
        print(f"saved: {page_path}")
    print(f"saved: {metadata_path}")
    for candidate in metadata["candidates"]:
        print(
            f"C{candidate['candidate_id']:02d}: "
            f"source={candidate['source_class']} "
            f"test_index={candidate['test_index']} "
            f"switch_rate={candidate['switch_rate_screen']:.3f} "
            f"separation={candidate['mean_separation_screen']:.3f}"
        )


if __name__ == "__main__":
    main()
