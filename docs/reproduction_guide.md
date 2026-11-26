# Reproduction guide

Run commands from the repository root. The README gives the base environment. For model inference and X-shape plot imports, add:

```sh
python -m pip install -r requirements-models.txt
```

The tested direct dependencies were Python 3.10, NumPy 2.2.6, Matplotlib 3.10.9, Pillow 12.2.0, PyTorch 2.5.1, TorchVision 0.20.1, scikit-learn 1.7.2, and MedMNIST 3.0.2 on macOS arm64. CPU wheels are sufficient for the reproduction workflow. For CUDA training, install the PyTorch/TorchVision wheel pair appropriate to your machine. Font and rasterizer differences can change image pixels across platforms.

## Obtain datasets for inference or optional training

- **MNIST**. In an environment with TorchVision, run `PYTHONPATH=src python -c 'from run_mnist_nsweep import ensure_mnist_raw_files; ensure_mnist_raw_files("data")'`. It downloads and validates the raw IDX files into `data/MNIST/raw/`. Experiments convert the unsigned bytes to float32, divide by 255 and flatten 28×28 images. [TorchVision MNIST](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.MNIST).
- **Extended Yale B**. Obtain the cropped grayscale PGM distribution from the data provider. Extract it so `cropped/yaleB11/*.pgm` through the configured subject folders are accessible. The loaders exclude Ambient images, convert to grayscale, bilinearly resize to 48×42 and divide by 255. Images are split per subject at a 20% evaluation fraction with seed 12345. Both splits contain the same subjects. The model subtracts the per-pixel training mean from inputs and targets after adding noise. [UC San Diego dataset index](https://vision.ucsd.edu/datasets).
- **OCTMNIST**. Run `mkdir -p data` and `python -c 'from medmnist import OCTMNIST; OCTMNIST(split="train", size=28, root="data", download=True)'`. The expected file is `data/octmnist.npz`. The loaders divide grayscale bytes by 255 and flatten. The scaling experiments take class 3 from official train and pooled official val/test. Figure 13 evaluates all four classes on pooled val/test. [MedMNIST](https://medmnist.com/).
- **Synthetic**. The samplers generate points from the configurations. They need no dataset download.

All audited training runs use Gaussian coordinate standard deviation `sigma / sqrt(c * D)` with `c = 1`. Image models receive the unclipped noisy input. Image displays use grayscale saturation or clipping only at render time.

## Regenerate figures and tables

Figures 2, 4, 10, 11 and 13 require the original checkpoint at its relative path in [configs/index.json](../configs/index.json). Entries marked `bundled: false` list the expected SHA-256 for comparison if you already have access to the weight. Their reference PNGs are also held outside this distribution. For Figure 13, place the authorized example panel at `results/oct_anomaly_examples.png` for exact composite replay. The source entry point for generating a new four-row panel is `src/visualize_medmnist_anomaly_recon.py` with `--compact_rows`. Its historical display flags were not fully recovered.

| Target | Command | Additional inputs |
|---|---|---|
| Figures 1, 3 | See the [paper](https://arxiv.org/abs/2611.19653) | Schematics; editing sources unresolved |
| Figure 2 | `python scripts/reproduce.py 2` | MNIST |
| Figure 4 | `python scripts/reproduce.py 4` | MNIST. Replays the two selected pairs, with a rebuilt layout |
| Figure 5 | `python scripts/reproduce.py 5` | Synthetic checkpoint inference. Candidate render for both panels |
| Figures 6, 12 and Table 3 | `python scripts/reproduce.py scaling` | Saved arrays and archived relative-noise values |
| Figure 7 | `python scripts/reproduce.py 7` | Three bundled panel renders |
| Figures 8, 9 | `python scripts/reproduce.py xshape` | Saved arrays. PyTorch import comes from the original analysis module |
| Figure 10 | `python scripts/reproduce.py 10` | Cropped Extended Yale B |
| Figure 11 | `python scripts/reproduce.py 11` | OCTMNIST |
| Figure 13 | `python scripts/reproduce.py 13` | OCTMNIST, normal-only checkpoint and saved left panel |
| Tables 1–3 | `python scripts/reproduce.py tables` | Recomputes slopes and dimensions, compares the displayed cells with the exact LaTeX excerpt and emits the verified tabular blocks |

`python scripts/check_artifacts.py` checks the bundled hashes and compares generated PNGs with their included reference counterparts. Figures 4, 5, 8 and 9 have documented render differences. Figure 13 additionally writes an AUROC JSON to `figures/generated/`. The manuscript reports CNV 0.837, DME 0.849, drusen 0.588 and pooled 0.797. Its saved metrics are included in `results/oct_anomaly_metrics.json`.

## Optional training commands

`python scripts/run_experiment.py NAME` prints a training command from a saved JSON. This is a dry run. Once data are available, add `--execute` to launch into a fresh `training-output/NAME/`; the launcher refuses to reuse an existing output directory. Add `--download` for image trainers that support it. Historical resumptions are converted to fresh runs. Training and machine-specific numerical repeatability were outside this audit.

| Family | Configuration names |
|---|---|
| Single synthetic manifolds | `circle`, `sphere2`, `sphere3`, `genus2`, `swissroll` |
| Intersecting manifolds | `xshape`, `two-circles`, `two-spheres` |
| MNIST | `mnist-20`, `mnist-3`, `mnist-4`, `mnist-5` |
| Yale B | `yaleb-3`, `yaleb-4`, `yaleb-5` |
| OCTMNIST | `octmnist-1`, `octmnist-2`, `octmnist-3`, `oct-anomaly` |

For example, `python scripts/run_experiment.py mnist-3` prints the all-digit fully connected sweep with five runs per sample size and an 800-image evaluation subset per run. `python scripts/run_experiment.py oct-anomaly` prints the single 4,000-image-pool normal-only run.

For optional recomputation of the reported OCTMNIST intrinsic-dimension diagnostic, use `python src/estimate_medmnist_intrinsic_dim.py --labels 3 --subset_sizes 12000 --methods MLE --k 10 --seed 0`. The saved records cover (k=8,10,12,15). Seed 0 is the script default and the saved JSON does not record the seed. Exact historical replay of this auxiliary calculation was not tested.
