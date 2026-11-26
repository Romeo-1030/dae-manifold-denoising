#!/usr/bin/env python3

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


def load_mnist(data_root: str, train: bool) -> tuple[np.ndarray, np.ndarray]:
    from torchvision import datasets

    dataset = datasets.MNIST(root=data_root, train=train, download=False)
    images = dataset.data.numpy().astype(np.float32) / 255.0
    labels = dataset.targets.numpy().astype(np.int64)
    return images.reshape(len(images), -1), labels


def choose_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def encode(model: DAE, values: np.ndarray, device: str, batch_size: int = 2048) -> np.ndarray:
    outputs = []
    with torch.no_grad():
        for start in range(0, len(values), batch_size):
            batch = torch.from_numpy(values[start : start + batch_size]).to(device)
            outputs.append(model.encoder(batch).cpu().numpy())
    return np.concatenate(outputs, axis=0)


def reconstruct(model: DAE, values: np.ndarray, device: str, batch_size: int = 2048) -> np.ndarray:
    outputs = []
    with torch.no_grad():
        for start in range(0, len(values), batch_size):
            batch = torch.from_numpy(values[start : start + batch_size]).to(device)
            outputs.append(model(batch).cpu().numpy())
    return np.concatenate(outputs, axis=0)


def nearest_cross_class_pairs(
    z_one: np.ndarray,
    z_seven: np.ndarray,
    count: int,
) -> list[tuple[int, int, float]]:
    distances = torch.cdist(torch.from_numpy(z_one), torch.from_numpy(z_seven))
    count = min(count, distances.numel())
    values, flat_indices = torch.topk(distances.flatten(), k=count, largest=False)
    n_seven = z_seven.shape[0]
    return [
        (
            int(flat_idx // n_seven),
            int(flat_idx % n_seven),
            float(distance),
        )
        for flat_idx, distance in zip(flat_indices.tolist(), values.tolist())
    ]


def normalized_gaussian_directions(
    count: int,
    dimension: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(count, dimension)).astype(np.float32)
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    return directions * (np.sqrt(dimension) / np.maximum(norms, 1e-12))


def search_direction(
    model: DAE,
    clean: np.ndarray,
    classifier,
    source_class: int,
    target_class: int,
    raw_sigma: float,
    direction_count: int,
    seed: int,
    device: str,
) -> tuple[np.ndarray, int, float, float, np.ndarray]:
    dimension = clean.size
    directions = normalized_gaussian_directions(direction_count, dimension, seed)
    noisy = clean[None, :] + (raw_sigma / np.sqrt(dimension)) * directions
    denoised = reconstruct(model, noisy.astype(np.float32), device=device)
    latent = encode(model, denoised.astype(np.float32), device=device)
    probabilities = classifier.predict_proba(latent)
    class_to_column = {
        int(class_label): column
        for column, class_label in enumerate(classifier.classes_)
    }
    source_probabilities = probabilities[:, class_to_column[source_class]]
    target_probabilities = probabilities[:, class_to_column[target_class]]
    selected = int(np.argmax(target_probabilities))
    return (
        directions[selected],
        seed + selected,
        float(source_probabilities[selected]),
        float(target_probabilities[selected]),
        denoised[selected],
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a cherry-picked MNIST 1/7 ambiguity figure with increasing noise."
    )
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--raw_sigmas", default="0,1.25,2.5,3.75,5")
    parser.add_argument("--ambiguous_per_class", type=int, default=200)
    parser.add_argument("--pair_count", type=int, default=40)
    parser.add_argument("--direction_count", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1707)
    parser.add_argument(
        "--show_classifier_scores",
        action="store_true",
        help="Annotate denoised panels with the diagnostic opposite-class probability.",
    )
    parser.add_argument(
        "--out_png",
        default="runs/latent_space_vis/mnist_1_7_increasing_noise_ambiguity.png",
    )
    parser.add_argument(
        "--out_json",
        default="runs/latent_space_vis/mnist_1_7_increasing_noise_ambiguity.json",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    exp_dir = run_dir.parent.parent
    with (exp_dir / "config.json").open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    with (run_dir / "summary.json").open("r", encoding="utf-8") as handle:
        summary = json.load(handle)

    dimension = int(config["D"])
    hidden_dims = parse_int_list(config["hidden_dims"])
    bottleneck = int(config["m"])
    raw_sigmas = [float(value) for value in args.raw_sigmas.split(",") if value.strip()]
    if not raw_sigmas or raw_sigmas[0] != 0:
        raise ValueError("--raw_sigmas must begin with 0.")

    device = choose_device()
    model = DAE(D=dimension, m=bottleneck, hidden_dims=hidden_dims).to(device)
    state = torch.load(run_dir / "best_model.pt", map_location=device)
    model.load_state_dict(state)
    model.eval()

    train_images, train_labels = load_mnist(str(config.get("data_root", "data")), train=True)
    test_images, test_labels = load_mnist(str(config.get("data_root", "data")), train=False)
    train_std = float(train_images.std())

    train_one = train_images[train_labels == 1]
    train_seven = train_images[train_labels == 7]
    latent_train_one = encode(model, train_one, device=device)
    latent_train_seven = encode(model, train_seven, device=device)
    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=2000, random_state=args.seed),
    )
    classifier.fit(
        np.concatenate([latent_train_one, latent_train_seven], axis=0),
        np.concatenate(
            [
                np.full(len(latent_train_one), 1, dtype=np.int64),
                np.full(len(latent_train_seven), 7, dtype=np.int64),
            ]
        ),
    )

    test_one_indices = np.flatnonzero(test_labels == 1)
    test_seven_indices = np.flatnonzero(test_labels == 7)
    test_one = test_images[test_one_indices]
    test_seven = test_images[test_seven_indices]
    latent_one = encode(model, test_one, device=device)
    latent_seven = encode(model, test_seven, device=device)
    probability_one = classifier.predict_proba(latent_one)
    probability_seven = classifier.predict_proba(latent_seven)
    class_to_column = {
        int(class_label): column
        for column, class_label in enumerate(classifier.classes_)
    }
    one_ambiguity = np.abs(probability_one[:, class_to_column[1]] - 0.5)
    seven_ambiguity = np.abs(probability_seven[:, class_to_column[7]] - 0.5)
    ambiguous_count_one = min(args.ambiguous_per_class, len(test_one))
    ambiguous_count_seven = min(args.ambiguous_per_class, len(test_seven))
    ambiguous_one_indices = np.argsort(one_ambiguity)[:ambiguous_count_one]
    ambiguous_seven_indices = np.argsort(seven_ambiguity)[:ambiguous_count_seven]

    candidate_pairs_local = nearest_cross_class_pairs(
        latent_one[ambiguous_one_indices],
        latent_seven[ambiguous_seven_indices],
        count=args.pair_count,
    )
    candidate_pairs = [
        (
            int(ambiguous_one_indices[one_local]),
            int(ambiguous_seven_indices[seven_local]),
            pair_distance,
        )
        for one_local, seven_local, pair_distance in candidate_pairs_local
    ]

    max_sigma = max(raw_sigmas)
    best = None
    for pair_rank, (one_local, seven_local, pair_distance) in enumerate(candidate_pairs):
        clean_one = test_one[one_local]
        clean_seven = test_seven[seven_local]
        one_result = search_direction(
            model,
            clean_one,
            classifier=classifier,
            source_class=1,
            target_class=7,
            raw_sigma=max_sigma,
            direction_count=args.direction_count,
            seed=args.seed + pair_rank * 10_000,
            device=device,
        )
        seven_result = search_direction(
            model,
            clean_seven,
            classifier=classifier,
            source_class=7,
            target_class=1,
            raw_sigma=max_sigma,
            direction_count=args.direction_count,
            seed=args.seed + pair_rank * 10_000 + 5_000,
            device=device,
        )
        clean_ambiguity = (
            one_ambiguity[one_local]
            + seven_ambiguity[seven_local]
        )
        combined_margin = (
            -(one_result[3] + seven_result[3])
            + 0.02 * pair_distance
            + 0.1 * clean_ambiguity
        )
        if best is None or combined_margin < best["combined_margin"]:
            best = {
                "pair_rank": pair_rank,
                "one_local": one_local,
                "seven_local": seven_local,
                "pair_distance": pair_distance,
                "combined_margin": combined_margin,
                "one_result": one_result,
                "seven_result": seven_result,
            }

    if best is None:
        raise RuntimeError("No candidate pair was selected.")

    clean_samples = [
        test_one[best["one_local"]],
        test_seven[best["seven_local"]],
    ]
    directions = [
        best["one_result"][0],
        best["seven_result"][0],
    ]
    noisy_rows = []
    denoised_rows = []
    classifier_assignments = []
    source_classes = [1, 7]
    for clean, direction, source_class in zip(clean_samples, directions, source_classes):
        noisy_levels = np.stack(
            [
                clean + (sigma / np.sqrt(dimension)) * direction
                for sigma in raw_sigmas
            ],
            axis=0,
        ).astype(np.float32)
        denoised_levels = reconstruct(model, noisy_levels, device=device)
        latent_levels = encode(model, denoised_levels, device=device)
        probabilities = classifier.predict_proba(latent_levels)
        classifier_assignments.append(
            [
                {
                    "raw_sigma": sigma,
                    "source_class": source_class,
                    "probability_1": float(probs[class_to_column[1]]),
                    "probability_7": float(probs[class_to_column[7]]),
                    "predicted_class": int(classifier.classes_[np.argmax(probs)]),
                }
                for sigma, probs in zip(raw_sigmas, probabilities)
            ]
        )
        noisy_rows.append(noisy_levels)
        denoised_rows.append(denoised_levels)

    noisy_rows = np.asarray(noisy_rows).reshape(2, len(raw_sigmas), 28, 28)
    denoised_rows = np.asarray(denoised_rows).reshape(2, len(raw_sigmas), 28, 28)
    all_gray = np.concatenate([noisy_rows.ravel(), denoised_rows.ravel()])
    gray_min = float(np.percentile(all_gray, 0.5))
    gray_max = float(np.percentile(all_gray, 99.5))

    relative_sigmas = [
        sigma / np.sqrt(dimension) / train_std
        for sigma in raw_sigmas
    ]
    row_data = [
        noisy_rows[0],
        denoised_rows[0],
        noisy_rows[1],
        denoised_rows[1],
    ]
    row_labels = [
        r"$1$: noisy",
        r"$1$: denoised",
        r"$7$: noisy",
        r"$7$: denoised",
    ]

    fig, axes = plt.subplots(
        4,
        len(raw_sigmas),
        figsize=(2.2 * len(raw_sigmas), 8.4),
        squeeze=False,
    )
    for row_idx, row in enumerate(row_data):
        for col_idx in range(len(raw_sigmas)):
            ax = axes[row_idx, col_idx]
            ax.imshow(
                row[col_idx],
                cmap="gray",
                vmin=gray_min,
                vmax=gray_max,
                interpolation="nearest",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if col_idx == 0:
                ax.set_ylabel(row_labels[row_idx], fontsize=16)
            if row_idx == 0:
                if col_idx == 0:
                    title = "Clean"
                else:
                    title = rf"$\sigma_{{\rm rel}}={relative_sigmas[col_idx]:.2f}$"
                ax.set_title(title, fontsize=15)
            if args.show_classifier_scores and row_idx in (1, 3):
                source_idx = 0 if row_idx == 1 else 1
                target_class = 7 if row_idx == 1 else 1
                target_probability = classifier_assignments[source_idx][col_idx][
                    f"probability_{target_class}"
                ]
                ax.text(
                    0.96,
                    0.04,
                    rf"$P({target_class})={target_probability:.2f}$",
                    transform=ax.transAxes,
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

    fig.tight_layout(pad=0.2, w_pad=0.7, h_pad=0.7)
    output_png = Path(args.out_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=200, bbox_inches="tight", pad_inches=0.03)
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
        "train_pixel_std": train_std,
        "raw_sigmas": raw_sigmas,
        "relative_sigmas": relative_sigmas,
        "selection": {
            "description": (
                "Low-confidence test samples were identified using a diagnostic linear "
                "classifier on the encoder representation, then candidate cross-class "
                "pairs were ranked by latent distance. Gaussian directions were searched "
                "to maximize the denoised probability of the opposite class."
            ),
            "pair_rank": best["pair_rank"],
            "pair_latent_distance": best["pair_distance"],
            "test_index_digit_1": int(test_one_indices[best["one_local"]]),
            "test_index_digit_7": int(test_seven_indices[best["seven_local"]]),
            "direction_search_count": args.direction_count,
        },
        "diagnostic_classifier": {
            "description": (
                "A standardized logistic regression classifier was fitted to clean "
                "DAE encoder representations of training-set digits 1 and 7. It was "
                "used only to select and diagnose this illustrative example."
            ),
            "digit_1_source": classifier_assignments[0],
            "digit_7_source": classifier_assignments[1],
        },
    }
    output_json = Path(args.out_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_json.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    print(f"saved: {output_png}")
    print(f"saved: {output_json}")
    print(
        f"selected test indices: digit1={metadata['selection']['test_index_digit_1']} "
        f"digit7={metadata['selection']['test_index_digit_7']} "
        f"pair_rank={best['pair_rank']} latent_distance={best['pair_distance']:.6f}"
    )


if __name__ == "__main__":
    main()
