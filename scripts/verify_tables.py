"""Recompute the manuscript table entries from the packaged results."""

import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads((ROOT / path).read_text())


def fit(n, error, lo=0, hi=None, log_power=4):
    section = slice(lo, None if hi is None else hi + 1)
    return np.polyfit(np.log10(n[section]),
                      np.log10(error[section] / np.log(n[section]) ** log_power), 1)[0]


def check(value, expected):
    np.testing.assert_allclose(value, expected, atol=1e-12, rtol=0)


def table1():
    rows = []
    for entry in read("results/table1_fits.json"):
        key = entry["experiment"]
        config = read(f"configs/{key}.json")
        d = config.get("d", 2)
        with np.load(ROOT / f"results/{key}.npz") as data:
            slope = fit(data["n_list"], data["err_mean"], entry["lo"], entry["hi"])
        check(slope, entry["slope"])
        rows.append([str(config["D"]), str(d), f'{config["sigma"]:.3f}', entry["q_tau"],
                     f"{-2/(d+2):.2f}", f"{slope:.2f}"])
    return rows


def table2():
    with np.load(ROOT / "results/xshape_regional.npz") as data:
        xshape = [fit(data["n_values"], data[key].mean(axis=1))
                  for key in ("overall", "near", "away")]
    expected = read("results/xshape_analysis.json")["corrected_slopes"]
    check(xshape, list(expected.values()))
    rows = [xshape]
    for experiment in ("two-circles", "two-spheres"):
        slopes = []
        with np.load(ROOT / f"results/{experiment}.npz") as data:
            for entry in read(f"results/{experiment}_fits.json"):
                error = data[entry["metric_key"]]
                check(data["n_list"], entry["n_list"])
                check(error, entry["metric_values"])
                slope = fit(data["n_list"], error, entry["fit_idx_start"], entry["fit_idx_end"])
                check(slope, entry["slope_corrected"])
                slopes.append(slope)
        rows.append(slopes)
    return [[dims, intersection, "0.12", theory, *(f"{s:.3f}" for s in slopes)]
            for (dims, intersection, theory), slopes in zip(
                [("(2,1)", "0", "-0.667"), ("(2,1)", "0", "-0.667"), ("(3,2)", "1", "-0.500")],
                rows, strict=True)]


def table3():
    rows = []
    for entry in read("results/image_fits.json"):
        with np.load(ROOT / "results" / f'{entry["experiment"]}.npz') as data:
            slope = fit(data["n_list"], data["err_mean"], entry["fit_idx_start"],
                        entry["fit_idx_end_inclusive"], log_power=0)
        check(slope, entry["alpha"])
        dimension = -2 / slope - 2
        check(dimension, entry["d_eff"])
        rows.append([f'{entry["sigma"]:g}', str(entry["D"]), f'{entry["eta_rel"]:.3f}',
                     f"{slope:.3f}", f"{dimension:.1f}"])
    return rows


def main():
    manuscript = (ROOT / "docs/manuscript_tables.tex").read_text()
    out = ROOT / "figures/generated"
    out.mkdir(parents=True, exist_ok=True)
    for number, function in enumerate((table1, table2, table3), 1):
        block = re.findall(r"\\begin\{table\}.*?\\end\{table\}", manuscript, re.S)[number-1]
        body = block.split(r"\midrule")[1].split(r"\bottomrule")[0]
        rows = [row.split("&") for row in body.split(r"\\") if row.strip()]
        expected = [[cell.strip().replace("$", "") for cell in row[1:]] for row in rows]
        actual = function()
        if actual != expected:
            raise ValueError(f"Table {number}\ncomputed={actual}\nmanuscript={expected}")
        tabular = re.search(r"\\begin\{tabular\}.*?\\end\{tabular\}", block, re.S)[0]
        (out / f"table{number}.tex").write_text(tabular + "\n")
        print(f"Table {number}: {len(actual)} rows match the manuscript")


if __name__ == "__main__":
    main()
