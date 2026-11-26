#!/usr/bin/env python3
"""Show correct and switched 1/7 reconstructions at one matched noise level."""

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
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from run_circle_nsweep import DAE, parse_int_list
from visualize_mnist_1_7_ambiguity import (
    choose_device,
    load_mnist,
    reconstruct,
)


def evaluate_realizations(
    model: DAE,
    classifier,
    clean: np.ndarray,
    sigma: float,
    count: int,
    seed: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pixel_std = sigma / np.sqrt(clean.size)
    noisy = clean[None, :] + rng.normal(
        0.0,
        pixel_std,
        size=(count, clean.size),
    ).astype(np.float32)
    denoised = reconstruct(model, noisy, device=device)
    probabilities = classifier.predict_proba(denoised)
    return noisy, denoised, probabilities


def select_boundary_sample(
    model: DAE,
    classifier,
    images: np.ndarray,
    labels: np.ndarray,
    source_class: int,
    sigma: float,
    candidate_count: int,
    screen_trials: int,
    seed: int,
    device: str,
) -> tuple[int, dict[str, float]]:
    indices = np.flatnonzero(labels == source_class)
    clean_probabilities = classifier.predict_proba(images[indices])
    class_to_column = {
        int(label): column
        for column, label in enumerate(classifier.classes_)
    }
    source_column = class_to_column[source_class]
    predicted = classifier.classes_[np.argmax(clean_probabilities, axis=1)]
    eligible = np.flatnonzero(predicted == source_class)
    source_confidence = clean_probabilities[:, source_column]
    ranked = eligible[np.argsort(np.abs(source_confidence[eligible] - 0.5))]
    ranked = ranked[: min(candidate_count, len(ranked))]

    best = None
    for rank, local_index in enumerate(ranked):
        _, _, probabilities = evaluate_realizations(
            model,
            classifier,
            images[indices[local_index]],
            sigma=sigma,
            count=screen_trials,
            seed=seed + rank,
            device=device,
        )
        trial_predictions = classifier.classes_[np.argmax(probabilities, axis=1)]
        switch_rate = float(np.mean(trial_predictions != source_class))
        if switch_rate <= 0.0 or switch_rate >= 1.0:
            continue
        score = abs(switch_rate - 0.5)
        if best is None or score < best["score"]:
            best = {
                "score": score,
                "global_index": int(indices[local_index]),
                "clean_source_probability": float(source_confidence[local_index]),
                "screen_switch_rate": switch_rate,
            }

    if best is None:
        raise RuntimeError(
            f"No class-{source_class} sample produced both outcomes at sigma={sigma}."
        )
    return best["global_index"], best


def select_example(
    probabilities: np.ndarray,
    predicted: np.ndarray,
    desired_class: int,
    class_to_column: dict[int, int],
) -> int:
    candidates = np.flatnonzero(predicted == desired_class)
    if candidates.size == 0:
        raise RuntimeError(f"No realization was classified as {desired_class}.")
    confidence = probabilities[candidates, class_to_column[desired_class]]
    return int(candidates[np.argmax(confidence)])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--sigma", type=float, default=5.0)
    parser.add_argument("--candidate_count", type=int, default=80)
    parser.add_argument("--screen_trials", type=int, default=256)
    parser.add_argument("--final_trials", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=1707)
    parser.add_argument(
        "--source_classes",
        default="1,7",
        help="Comma-separated source classes to display; choices are 1 and 7.",
    )
    parser.add_argument(
        "--hide_probabilities",
        action="store_true",
        help="Do not annotate classifier probabilities on denoised panels.",
    )
    parser.add_argument(
        "--out_png",
        default="runs/latent_space_vis/mnist_1_7_fixed_sigma_ambiguity.png",
    )
    parser.add_argument(
        "--out_json",
        default="runs/latent_space_vis/mnist_1_7_fixed_sigma_ambiguity.json",
    )
    args = parser.parse_args()
    source_classes = [int(value) for value in args.source_classes.split(",")]
    if not source_classes or any(value not in (1, 7) for value in source_classes):
        raise ValueError("--source_classes must contain only 1 and/or 7.")

    run_dir = Path(args.run_dir)
    exp_dir = run_dir.parent.parent
    with (exp_dir / "config.json").open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    with (run_dir / "summary.json").open("r", encoding="utf-8") as handle:
        summary = json.load(handle)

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
    test_mask = np.isin(test_labels, [1, 7])
    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=2000, random_state=args.seed),
    )
    classifier.fit(train_images[train_mask], train_labels[train_mask])

    test_probabilities = classifier.predict_proba(test_images[test_mask])
    test_predictions = classifier.predict(test_images[test_mask])
    classifier_accuracy = float(
        accuracy_score(test_labels[test_mask], test_predictions)
    )
    class_to_column = {
        int(label): column
        for column, label in enumerate(classifier.classes_)
    }
    classifier_auroc = float(
        roc_auc_score(
            (test_labels[test_mask] == 7).astype(np.int64),
            test_probabilities[:, class_to_column[7]],
        )
    )

    selected = {}
    display_rows = []
    for source_class in source_classes:
        target_class = 7 if source_class == 1 else 1
        sample_index, screen = select_boundary_sample(
            model,
            classifier,
            test_images,
            test_labels,
            source_class=source_class,
            sigma=args.sigma,
            candidate_count=args.candidate_count,
            screen_trials=args.screen_trials,
            seed=args.seed + source_class * 100_000,
            device=device,
        )
        clean = test_images[sample_index]
        noisy, denoised, probabilities = evaluate_realizations(
            model,
            classifier,
            clean,
            sigma=args.sigma,
            count=args.final_trials,
            seed=args.seed + source_class * 1_000_000,
            device=device,
        )
        predicted = classifier.classes_[np.argmax(probabilities, axis=1)]
        switch_rate = float(np.mean(predicted == target_class))
        correct_index = select_example(
            probabilities,
            predicted,
            desired_class=source_class,
            class_to_column=class_to_column,
        )
        switched_index = select_example(
            probabilities,
            predicted,
            desired_class=target_class,
            class_to_column=class_to_column,
        )
        display_rows.append(
            {
                "source_class": source_class,
                "target_class": target_class,
                "clean": clean,
                "correct_noisy": noisy[correct_index],
                "correct_denoised": denoised[correct_index],
                "switched_noisy": noisy[switched_index],
                "switched_denoised": denoised[switched_index],
                "correct_source_probability": float(
                    probabilities[correct_index, class_to_column[source_class]]
                ),
                "switched_target_probability": float(
                    probabilities[switched_index, class_to_column[target_class]]
                ),
            }
        )
        selected[str(source_class)] = {
            "test_index": sample_index,
            "clean_source_probability": screen["clean_source_probability"],
            "screen_switch_rate": screen["screen_switch_rate"],
            "final_trials": args.final_trials,
            "switch_count": int(np.sum(predicted == target_class)),
            "switch_rate": switch_rate,
            "correct_realization_index": correct_index,
            "switched_realization_index": switched_index,
            "correct_source_probability": display_rows[-1][
                "correct_source_probability"
            ],
            "switched_target_probability": display_rows[-1][
                "switched_target_probability"
            ],
        }

    figure_height = 2.8 if len(display_rows) == 1 else 4.8
    fig, axes = plt.subplots(
        len(display_rows),
        5,
        figsize=(11.5, figure_height),
        squeeze=False,
    )
    for row_index, row in enumerate(display_rows):
        source = row["source_class"]
        target = row["target_class"]
        denoised_a_title = (
            f"Denoised A ({source}-like)"
            if args.hide_probabilities
            else "Denoised A"
        )
        denoised_b_title = (
            f"Denoised B ({target}-like)"
            if args.hide_probabilities
            else "Denoised B"
        )
        panels = [
            ("Clean", row["clean"], None),
            ("Noisy A", row["correct_noisy"], None),
            (
                denoised_a_title,
                row["correct_denoised"],
                rf"$P({source})={row['correct_source_probability']:.2f}$",
            ),
            ("Noisy B", row["switched_noisy"], None),
            (
                denoised_b_title,
                row["switched_denoised"],
                rf"$P({target})={row['switched_target_probability']:.2f}$",
            ),
        ]
        for column_index, (title, image, annotation) in enumerate(panels):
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
                axis.set_title(title, fontsize=12)
            if column_index == 0:
                axis.set_ylabel(f"Source: {source}", fontsize=13)
            if annotation is not None and not args.hide_probabilities:
                axis.text(
                    0.96,
                    0.04,
                    annotation,
                    transform=axis.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=11,
                    color="white",
                    bbox={
                        "facecolor": "black",
                        "alpha": 0.62,
                        "edgecolor": "none",
                        "pad": 2.0,
                    },
                )

    fig.text(
        0.30,
        0.01,
        "A: reconstructed to source class",
        ha="center",
        fontsize=11,
    )
    fig.text(
        0.76,
        0.01,
        "B: reconstructed to competing class",
        ha="center",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 1), pad=0.35, w_pad=0.7, h_pad=0.7)
    output_png = Path(args.out_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=220, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

    metadata = {
        "checkpoint": str(run_dir / "best_model.pt"),
        "n_train": int(summary["n_train"]),
        "architecture": [
            dimension,
            *hidden_dims,
            bottleneck,
            *reversed(hidden_dims),
            dimension,
        ],
        "sigma_train": sigma_train,
        "sigma_test": args.sigma,
        "pixel_noise_std": args.sigma / np.sqrt(dimension),
        "relative_noise": (
            args.sigma / np.sqrt(dimension) / float(train_images.std())
        ),
        "selection_note": (
            "Boundary-like clean test samples were selected before the final trial. "
            "Displayed A/B realizations were selected from independent matched-noise "
            "trials to illustrate correct and switched outcomes."
        ),
        "source_classes": source_classes,
        "diagnostic_classifier": {
            "features": "clean raw pixels",
            "test_accuracy": classifier_accuracy,
            "test_auroc": classifier_auroc,
        },
        "samples": selected,
    }
    output_json = Path(args.out_json)
    with output_json.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    print(f"saved: {output_png}")
    print(f"saved: {output_json}")
    print(
        f"classifier accuracy={classifier_accuracy:.6f} "
        f"AUROC={classifier_auroc:.6f}"
    )
    for source_class in source_classes:
        result = selected[str(source_class)]
        print(
            f"source={source_class} test_index={result['test_index']} "
            f"switch_rate={result['switch_rate']:.6f} "
            f"({result['switch_count']}/{result['final_trials']})"
        )


if __name__ == "__main__":
    main()
