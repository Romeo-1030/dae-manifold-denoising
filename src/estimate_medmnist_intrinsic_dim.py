#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import inspect
import json
from pathlib import Path

import numpy as np


def parse_str_list(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def parse_int_list(s: str) -> list[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _get_dimension_value(obj):
    for key in ("dimension_", "dim_", "dimension"):
        if hasattr(obj, key):
            val = getattr(obj, key)
            arr = np.asarray(val)
            if arr.size == 1:
                return float(arr.reshape(-1)[0])
            return float(np.mean(arr))
    return None


def _build_estimator(id_module, method: str, k: int):
    method_map = {
        "twonn": "TwoNN",
        "mle": "MLE",
        "knn": "KNN",
        "tle": "TLE",
        "ess": "ESS",
        "fishers": "FisherS",
        "danco": "DANCo",
        "mind_ml": "MiND_ML",
        "lpca": "lPCA",
    }
    method_key = method.lower()
    if method_key not in method_map:
        raise ValueError(
            f"Unknown method '{method}'. Supported: {','.join(method_map.keys())}"
        )

    cls_name = method_map[method_key]
    if not hasattr(id_module, cls_name):
        raise ValueError(f"skdim.id has no estimator '{cls_name}' in current version.")
    cls = getattr(id_module, cls_name)

    sig = inspect.signature(cls.__init__)
    kwargs = {}
    for cand in ("n_neighbors", "k", "K", "k1", "k2"):
        if cand in sig.parameters:
            kwargs[cand] = int(k)
    return cls(**kwargs)


def _knn_distances(x_sub: np.ndarray, k: int) -> np.ndarray:
    try:
        from sklearn.neighbors import NearestNeighbors  # type: ignore

        nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
        nn.fit(x_sub)
        dist, _ = nn.kneighbors(x_sub, return_distance=True)
        return dist[:, 1 : k + 1]
    except Exception:
        g = x_sub @ x_sub.T
        sq = np.sum(x_sub * x_sub, axis=1, keepdims=True) + np.sum(x_sub * x_sub, axis=1) - 2.0 * g
        np.fill_diagonal(sq, np.inf)
        sq = np.maximum(sq, 1e-12)
        nn_idx = np.argpartition(sq, kth=k, axis=1)[:, :k]
        nn_d = np.take_along_axis(np.sqrt(sq), nn_idx, axis=1)
        nn_d.sort(axis=1)
        return nn_d


def _estimate_lb_mle(x_sub: np.ndarray, k: int) -> float:
    n = int(x_sub.shape[0])
    if k < 3:
        raise ValueError("LB-MLE needs k >= 3.")
    if k >= n:
        raise ValueError(f"LB-MLE needs k < n_samples, got k={k}, n={n}.")
    nn_d = _knn_distances(x_sub, k=k)
    rk = nn_d[:, k - 1]
    logs = np.log(np.maximum(rk[:, None] / nn_d[:, : k - 1], 1.0 + 1e-12))
    inv = np.mean(logs, axis=1)
    d_i = 1.0 / np.maximum(inv, 1e-12)
    return float(np.mean(d_i))


def estimate_one_subset_skdim(x_sub: np.ndarray, methods: list[str], k: int) -> dict:
    try:
        from skdim import id as sk_id
    except ImportError as e:
        raise ImportError(
            "Missing package 'scikit-dimension'. Install with: python -m pip install scikit-dimension"
        ) from e

    out = {}
    for method in methods:
        if method.lower() == "mle":
            out[method] = _estimate_lb_mle(x_sub, k=k)
            continue
        est = _build_estimator(sk_id, method=method, k=k)
        fit_ret = est.fit(x_sub)
        dim_val = _get_dimension_value(est)
        if dim_val is None:
            dim_val = _get_dimension_value(fit_ret)
        if dim_val is None:
            if hasattr(est, "fit_transform"):
                dim_ft = est.fit_transform(x_sub)
                arr = np.asarray(dim_ft)
                dim_val = float(arr.reshape(-1)[0]) if arr.size == 1 else float(np.mean(arr))
            else:
                raise RuntimeError(f"Cannot read dimension output from method '{method}'.")
        out[method] = float(dim_val)
    return out


def load_medmnist_pool(
    dataset_name: str,
    split: str,
    size: int,
    download: bool,
    data_root: str,
    allowed_labels: list[int] | None = None,
) -> np.ndarray:
    try:
        import medmnist
    except ImportError as e:
        raise ImportError(
            "medmnist is required. Install with: python -m pip install medmnist"
        ) from e

    info = medmnist.INFO
    key = dataset_name.lower()
    if key not in info:
        raise ValueError(f"Unknown MedMNIST dataset: {dataset_name}")
    py_class = getattr(medmnist, info[key]["python_class"])
    ds = py_class(split=split, download=download, size=size, root=data_root)
    x = np.asarray(ds.imgs).astype(np.float64) / 255.0
    y = np.asarray(ds.labels).reshape(-1).astype(np.int64)
    if allowed_labels is not None:
        allowed = np.asarray(sorted(set(int(v) for v in allowed_labels)), dtype=np.int64)
        mask = np.isin(y, allowed)
        x = x[mask]
    if x.ndim == 3:
        x = x[..., None]
    x = x.reshape(x.shape[0], -1)
    return x.astype(np.float64, copy=False)


def maybe_pca(x: np.ndarray, pca_dim: int) -> np.ndarray:
    if pca_dim <= 0:
        return x
    from sklearn.decomposition import PCA  # type: ignore

    if pca_dim >= x.shape[1]:
        return x
    return PCA(n_components=pca_dim, svd_solver="full", random_state=0).fit_transform(x)


def main():
    p = argparse.ArgumentParser(
        description="Estimate MedMNIST intrinsic dimension using scikit-dimension estimators."
    )
    p.add_argument("--dataset", type=str, default="octmnist")
    p.add_argument("--data_root", type=str, default="data")
    p.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    p.add_argument("--labels", type=str, default="", help="Optional comma-separated label filter, e.g. '3'.")
    p.add_argument("--size", type=int, default=28)
    p.add_argument("--download", action="store_true")
    p.add_argument("--subset_sizes", type=str, default="4000,8000,12000")
    p.add_argument(
        "--methods",
        type=str,
        default="MLE,TwoNN,KNN",
        help="Comma-separated skdim estimators, e.g. TwoNN,MLE,KNN,TLE,ESS,FisherS,DANCo,MiND_ML,lPCA",
    )
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num_repeats", type=int, default=3)
    p.add_argument("--pca_dim", type=int, default=0, help="0 disables PCA preprocessing.")
    p.add_argument("--out_json", type=str, default="")
    args = p.parse_args()

    if args.k < 3:
        raise ValueError("--k must be >= 3.")
    if args.num_repeats <= 0:
        raise ValueError("--num_repeats must be positive.")

    x = load_medmnist_pool(
        dataset_name=args.dataset,
        split=args.split,
        size=args.size,
        download=args.download,
        data_root=args.data_root,
        allowed_labels=parse_int_list(args.labels) if str(args.labels).strip() else None,
    )
    x = maybe_pca(x, pca_dim=int(args.pca_dim))
    n_total, D = x.shape

    subset_sizes = [int(s.strip()) for s in args.subset_sizes.split(",") if s.strip()]
    methods = parse_str_list(args.methods)
    if not subset_sizes:
        raise ValueError("--subset_sizes cannot be empty.")
    if not methods:
        raise ValueError("--methods cannot be empty.")
    if max(subset_sizes) > n_total:
        raise ValueError(
            f"Requested subset size {max(subset_sizes)} exceeds available samples ({n_total})."
        )

    print(
        f"dataset={args.dataset} split={args.split} size={args.size} "
        f"count={n_total} D={D} methods={methods} k={args.k} pca_dim={args.pca_dim}"
    )

    rng = np.random.default_rng(args.seed)
    results = []
    for n in subset_sizes:
        est_per_rep = []
        for rep in range(args.num_repeats):
            idx = rng.choice(n_total, size=n, replace=False)
            est = estimate_one_subset_skdim(x[idx], methods=methods, k=args.k)
            est_per_rep.append(est)
            print(f"\nsubset n={n} repeat={rep}")
            for m in methods:
                print(f"{m}: {est[m]:.6f}")

        summary = {"subset_size": int(n), "repeats": int(args.num_repeats), "methods": {}}
        for m in methods:
            vals = np.array([rep[m] for rep in est_per_rep], dtype=np.float64)
            summary["methods"][m] = {
                "estimates": [float(v) for v in vals],
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "median": float(np.median(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }
        results.append(summary)

    out = {
        "dataset": args.dataset,
        "split": args.split,
        "size": int(args.size),
        "data_root": args.data_root,
        "n_total": int(n_total),
        "D_after_preprocess": int(D),
        "k": int(args.k),
        "pca_dim": int(args.pca_dim),
        "num_repeats": int(args.num_repeats),
        "results": results,
    }

    print("\nsummary")
    print(json.dumps(out, indent=2))

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
