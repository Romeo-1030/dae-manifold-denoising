# A Geometric Understanding of Denoising Autoencoder with Applications to Image Denoising

Haoran Yan, Rongjie Lai, and Wenjing Liao. [arXiv:2611.19653](https://arxiv.org/abs/2611.19653)

This repository provides experiment code, configurations and saved numerical results for the paper. It includes selected synthetic checkpoints and reference plots. Obtain image datasets from their providers. The checkpoints and qualitative panels derived from MNIST, Extended Yale B and OCTMNIST are held outside this distribution.

## Quick start

Use Python 3.10. The saved-result workflow needs NumPy, Matplotlib and Pillow.

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/reproduce.py tables
python scripts/reproduce.py scaling
python scripts/reproduce.py 7
python scripts/check_artifacts.py
```

This verifies all 17 manuscript table rows and writes Tables 1–3, Figures 6 and 12, and the Figure 7 composite to `figures/generated/`. The Circle fit should be about −0.672555. Figure 12 and Table 3 use the same nine full-precision fits. The reported relative-noise values are archived inputs.

For X-shaped diagnostics, saved-checkpoint inference, or optional training setup, install `requirements-models.txt`. The guide gives commands and the required dataset layout. A CPU suffices for the saved-result workflow and qualitative inference. Training sweeps contain multiple models and can take substantial time. The historical device selectors and seed formulas are preserved in `src/`.

## Layout

```text
dae-paper-repro/
  README.md
  requirements.txt, requirements-models.txt
  configs/               Saved settings and checkpoint/source index
  src/                   Training, data loaders, plots and inference
  scripts/               Reproduction, verification and optional training launcher
  results/               Selected numerical arrays, fit records and hashes
  runs/                  Synthetic checkpoints, run summaries and Figure 7 panel inputs
  figures/reference/     Included paper plots for comparison
  docs/                  Provenance, commands and exact table excerpts
```

- [Figure and table provenance](docs/figure_provenance.md)
- [Reproduction guide](docs/reproduction_guide.md)

Original experiment paths in provenance records are historical identifiers. The quick start requires only the files in this repository. The guide distinguishes the additional inputs required for image-level inference.
