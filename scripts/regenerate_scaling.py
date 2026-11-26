#!/usr/bin/env python3
"""Export revised paper figures and Table 3 from existing experiment results.

Run with the dae_mps Python environment. No training or model evaluation occurs.
"""
from pathlib import Path
import csv
import json
import os

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / 'figures' / 'generated'
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache' / 'matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

SPECS = [
    'MNIST', 'Yale B', 'OCTMNIST (normal only)',
]


def read_json(path):
    return json.loads(path.read_text())


def save(fig, name):
    for ext in ('png', 'pdf'):
        fig.savefig(HERE / f'{name}.{ext}', dpi=240)
    plt.close(fig)


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    results = ROOT / 'results'
    metadata = read_json(results / 'image_fits.json')
    rows = []
    fig12, axes12 = plt.subplots(1, 3, figsize=(13.2, 4.1))
    panel_letters = ('a', 'b', 'c')
    for panel_index, dataset in enumerate(SPECS):
        ax = axes12[panel_index]
        entries = [entry for entry in metadata if entry['dataset'] == dataset]
        for entry, color in zip(entries, ('tab:blue', 'tab:orange', 'tab:green'), strict=True):
            path = results / (entry['experiment'] + '.npz')
            with np.load(path) as z:
                n, mse, std = [np.asarray(z[k], dtype=float) for k in ('n_list', 'err_mean', 'err_std')]
            start = entry['fit_idx_start']
            assert len(n)-1 == entry['fit_idx_end_inclusive']
            x, y = np.log10(n), np.log10(mse)
            slope, intercept = np.polyfit(x[start:], y[start:], 1)
            np.testing.assert_allclose(slope, entry['alpha'], atol=1e-12, rtol=0)
            sigma = entry['sigma']
            eta = entry['eta_rel']
            ax.errorbar(
                x, y, yerr=std / mse / np.log(10), marker='o', linewidth=1.5,
                markersize=4.5, capsize=2, color=color,
                label=rf'$\sigma={sigma:g}$: $\eta_{{\rm rel}}={eta:.3f}$, $\hat{{\alpha}}={slope:.3f}$')
            fit_x = x[start:]
            ax.plot(fit_x, slope*fit_x+intercept, '--', linewidth=1.5,
                    color=color, alpha=.85)
            row = dict(dataset=dataset, sigma=sigma, D=entry['D'], eta_rel=eta,
                       alpha=float(slope), d_eff=float(-2/slope-2))
            rows.append(row)
        ax.set_title(f'({panel_letters[panel_index]}) {dataset}')
        ax.grid(alpha=.22)
        ax.legend(fontsize=7.5, frameon=False, handlelength=1.8)
    fig12.supxlabel(r'$\log_{10}(n)$', y=0.04)
    fig12.supylabel(r'$\log_{10}(\mathrm{Test\ MSE})$', x=0.01)
    fig12.subplots_adjust(left=0.07, right=0.995, bottom=0.18, top=0.90, wspace=0.25)
    save(fig12, 'Image_scaling_figure12')
    with (HERE / 'table3.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [r'\begin{tabular}{lccccc}', r'\toprule',
        r'Dataset & $\sigma$ & $D$ & Mean relative noise level & $\hat{\alpha}_{\mathrm{empirical}}$ & $d_{\mathrm{eff}}$ \\', r'\midrule']
    for r in rows:
        lines.append(f"{r['dataset']} & {r['sigma']:g} & {r['D']} & {r['eta_rel']:.3f} & {r['alpha']:.3f} & {r['d_eff']:.1f} " + r'\\')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (HERE / 'table3.tex').write_text('\n'.join(lines)+'\n')

    circle = read_json(results / 'circle_fit.json')
    path = results / 'circle.npz'
    with np.load(path) as z:
        n, mse, std = [np.asarray(z[k], dtype=float) for k in ('n_list', 'err_mean', 'err_std')]
    x = np.log10(n)
    # Preserve the old base-10 correction: replacing log10(n) by ln(n)
    # inside the correction only shifts the vertical intercept, not the slope.
    y = np.log10(mse)-4*np.log10(x)
    sl = slice(circle['fit_idx_start'], circle['fit_idx_end_inclusive']+1)
    slope, intercept = np.polyfit(x[sl], y[sl], 1)
    assert f'{slope:.4f}' == '-0.6726'

    # Figure 6 is a single two-panel figure, matching Figure 8's canvas,
    # typography, line weights, grid, and frameless legends.  The nested
    # grid on the left preserves the baseline without shrinking either panel.
    fig = plt.figure(figsize=(11.2, 4.2))
    outer = fig.add_gridspec(1, 2, wspace=0.22)
    left = outer[0].subgridspec(2, 1, height_ratios=(1, 4), hspace=0.06)
    ax_top = fig.add_subplot(left[0])
    ax_left = fig.add_subplot(left[1], sharex=ax_top)
    ax_right = fig.add_subplot(outer[1])

    baseline_level = circle['noisy_baseline']
    baseline_line = ax_top.axhline(
        baseline_level, color='#777777', linestyle='--',
        linewidth=1.5, label='Noisy-input baseline')
    dae = ax_left.errorbar(
        n, mse, yerr=std, marker='o', color='#00798c', capsize=2,
        linewidth=1.5, markersize=4.5, label='DAE test MSE')
    ax_top.set_ylim(baseline_level * 0.985, baseline_level * 1.015)
    ax_left.set_ylim(0.00365, 0.00568)
    ax_top.set_title('(a) Test error')
    ax_left.set_xlabel('Training sample size $n$')
    ax_left.set_ylabel('Mean squared error')
    ax_top.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
    ax_top.spines['bottom'].set_visible(False)
    ax_left.spines['top'].set_visible(False)
    for axis in (ax_top, ax_left):
        axis.grid(alpha=0.22)
    ax_left.legend([baseline_line, dae], ['Noisy-input baseline', 'DAE test MSE'],
                   frameon=False, loc='upper right')
    # Small diagonal marks make the discontinuous y scale explicit.
    marker_size = 0.012
    break_style = dict(color='black', clip_on=False, linewidth=1.0)
    ax_top.plot((-marker_size, marker_size), (-marker_size, marker_size),
                transform=ax_top.transAxes, **break_style)
    ax_top.plot((1-marker_size, 1+marker_size), (-marker_size, marker_size),
                transform=ax_top.transAxes, **break_style)
    ax_left.plot((-marker_size, marker_size), (1-marker_size, 1+marker_size),
                 transform=ax_left.transAxes, **break_style)
    ax_left.plot((1-marker_size, 1+marker_size), (1-marker_size, 1+marker_size),
                 transform=ax_left.transAxes, **break_style)

    corrected_points = ax_right.errorbar(
        x, y, yerr=std/mse/np.log(10), marker='o', linestyle='none',
        color='#00798c', capsize=2, markersize=4.5,
        label='Corrected test MSE')
    xx = np.linspace(x[sl].min(), x[sl].max(), 200)
    fit_line, = ax_right.plot(
        xx, slope*xx+intercept, color='#d1495b', linewidth=1.5,
        label=rf'Fit: $\hat{{\alpha}}={slope:.4f}$')
    reference_line, = ax_right.plot(
        xx, y[2]-(2/3)*(xx-x[2]), color='black', linestyle=':',
        linewidth=1.5, label=r'Reference slope $=-2/3$')
    ax_right.set_xlabel(r'$\log_{10}(n)$')
    ax_right.set_ylabel(r'$\log_{10}(\mathrm{MSE}/\log^4 n)$')
    ax_right.set_title('(b) Corrected scaling')
    ax_right.grid(alpha=0.22)
    ax_right.legend(
        [corrected_points, fit_line, reference_line],
        ['Corrected test MSE', rf'Fit: $\hat{{\alpha}}={slope:.4f}$',
         r'Reference slope $=-2/3$'],
        frameon=False)

    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.16, top=0.91)
    save(fig, 'Circle_scaling_figure6')
    print('Exported Figures 6 and 12 as PNG and PDF, plus Table 3.')
    for r in rows:
        print(f"{r['dataset']} sigma={r['sigma']:g}: alpha={r['alpha']:.6f}, d_eff={r['d_eff']:.6f}")


if __name__ == '__main__':
    main()
