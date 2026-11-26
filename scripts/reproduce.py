"""Regenerate selected paper figures using packaged inputs, with no training."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("figures/generated")
INDEX = json.loads((ROOT / "configs/index.json").read_text())
IMAGE_EXPERIMENTS = {"2": "mnist-20", "4": "mnist-20", "10": "yaleb-3",
                     "11": "octmnist-3", "13": "oct-anomaly"}


def run(script, *args):
    subprocess.run([sys.executable, script, *map(str, args)], cwd=ROOT, check=True)


def reconstruction(experiment, script, n, name):
    run(f"src/{script}", "--exp_dir", INDEX[experiment]["source"], "--n_train", n,
        "--num_show", 10, "--rows", "clean,noisy,denoised", "--out_png", OUT / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=("tables", "scaling", "xshape", "2", "4", "5", "7", "10", "11", "13"))
    args = parser.parse_args()
    experiment = IMAGE_EXPERIMENTS.get(args.target)
    if experiment is not None:
        checkpoint = INDEX[experiment]["checkpoints"][0]["path"]
        if not (ROOT / checkpoint).is_file():
            parser.error(f"Figure {args.target} requires a separately supplied checkpoint: {checkpoint}")
        if args.target == "13" and not (ROOT / "results/oct_anomaly_examples.png").is_file():
            parser.error("Figure 13 requires the example panel. See docs/reproduction_guide.md.")
    (ROOT / OUT).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    os.environ.setdefault("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "1")
    target = args.target
    if target == "tables":
        run("scripts/verify_tables.py")
    elif target == "scaling":
        run("scripts/regenerate_scaling.py")
    elif target == "xshape":
        run("scripts/regenerate_xshape.py")
    elif target == "2":
        checkpoint = INDEX["mnist-20"]["checkpoints"][0]["path"]
        run("src/visualize_mnist_all_digits_intro.py", "--run_dir", Path(checkpoint).parent,
            "--seed_vis", 123, "--seed_noise", 300000, "--out_png", OUT / "mnist_demo.png")
    elif target == "4":
        run("src/replay_mnist_ambiguity.py", "--out", OUT / "mnist_17_ambiguity.png")
    elif target == "5":
        for projection, suffix in (("3d", ""), ("2d", "_2D")):
            run("src/visualize_synthetic_recon_overview.py", "--projection", projection,
                "--out_png", OUT / f"Comparison_three_simulated_manifolds{suffix}.png")
    elif target == "7":
        run("src/combine_intersection_reconstructions.py", "--out", OUT / "intersecting_reconstructions_three_geometries.png")
    elif target == "10":
        reconstruction("yaleb-3", "run_yaleb_reconstruct.py", 12000, "YaleB_demo.png")
    elif target == "11":
        reconstruction("octmnist-3", "run_medmnist_reconstruct.py", 40000, "OCTMNIST_demo.png")
    elif target == "13":
        run("src/make_octmnist_anomaly_combined.py", "--exp_dir", INDEX["oct-anomaly"]["source"],
            "--left_png", "results/oct_anomaly_examples.png",
            "--out_png", OUT / "octmnist_anomaly_figure13.png",
            "--out_json", OUT / "octmnist_anomaly_metrics.json")


if __name__ == "__main__":
    main()
