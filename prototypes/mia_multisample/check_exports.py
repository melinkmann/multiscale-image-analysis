"""Checks MIA's CSV exports against NumPy (plan section 5, phase 3).

Reads a saved project (project.miaproj and the technique stores) and exports made with
"Group By > Sample" while every sample is visible, then recomputes each sample's numbers from
the store with NumPy:

- spectra (spectrum viewer > Spectra > Export): average, minimum and maximum per channel;
- histogram (histogram viewer > Export) of a single-channel feature: the counts per bin, or the
  percentages if the plot showed percentages;
- boxplot (boxplot viewer > Export) of a single-channel feature: count, minimum, maximum, average.

MIA writes numbers with 6 significant digits, so they are compared with a relative tolerance.

    cd prototypes
    py -m mia_multisample.check_exports <project folder> --technique LA-ICP-MS --spectra spectra.csv
    py -m mia_multisample.check_exports <project folder> --technique LA-ICP-MS --channel 56Fe --histogram histogram.csv --boxplot boxplot.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

RELATIVE_TOLERANCE = 2e-5
DOUBLE_MAX = 1.7e308        # MIA's "no value" extremes are the limits of double


def load_project(folder: Path) -> dict:
    return json.loads((folder / "project.miaproj").read_text(encoding="utf-8"))


def technique_store(folder: Path, project: dict, technique: str) -> tuple[np.ndarray, dict]:
    for entry in project["techniques"]:
        if entry["name"] == technique:
            return np.load(folder / entry["store"], mmap_mode="r"), entry
    names = ", ".join(entry["name"] for entry in project["techniques"])
    raise SystemExit(f"No technique '{technique}' in the project (it has: {names})")


def channel_index(technique: dict, channel: str) -> int:
    names = [entry.get("name", "") for entry in technique["channels"]]
    if channel in names:
        return names.index(channel)
    raise SystemExit(f"No channel '{channel}' in {technique['name']} (it has: {', '.join(names)})")


def sample_pixels(project: dict, sample: dict) -> np.ndarray:
    """Canvas element indices of a sample, in increasing order."""
    width = project["canvas"]["width"]
    xs = np.arange(sample["x"], sample["x"] + sample["width"])
    ys = np.arange(sample["y"], sample["y"] + sample["height"])
    return (ys[:, None] * width + xs[None, :]).ravel()


def read_rows(path: Path) -> tuple[list[str], list[list[str]]]:
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        header = next(reader)
        return header, [row for row in reader if row]


def number(text: str) -> float:
    value = float(text)     # "nan", "inf" included
    return math.nan if abs(value) >= DOUBLE_MAX else value


def close(expected: np.ndarray, actual: np.ndarray) -> tuple[bool, float]:
    expected = np.asarray(expected, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    same = np.isclose(actual, expected, rtol=RELATIVE_TOLERANCE, atol=1e-12, equal_nan=True)
    both = ~np.isnan(expected) & ~np.isnan(actual)
    worst = float(np.max(np.abs(actual[both] - expected[both]) / np.maximum(np.abs(expected[both]), 1e-12), initial=0.0))
    return bool(np.all(same)), worst


def report(what: str, ok: bool, worst: float) -> bool:
    print(f"  {'ok  ' if ok else 'FAIL'} {what} (largest relative difference {worst:.2e})")
    return ok


def check_spectra(project: dict, store: np.ndarray, path: Path) -> bool:
    print(f"Spectra: {path}")
    _, rows = read_rows(path)
    by_identifier = {(row[0], row[3]): np.array([number(value) for value in row[4:]]) for row in rows}

    all_ok = True
    for sample in project["samples"]:
        values = np.asarray(store[sample_pixels(project, sample)], dtype=np.float64)
        present = ~np.isnan(values)
        with np.errstate(invalid="ignore", divide="ignore"):
            expected = {
                "average": np.where(present.any(axis=0), np.nansum(values, axis=0) / present.sum(axis=0), np.nan),
                "minimum": np.where(present.any(axis=0), np.nanmin(np.where(present, values, np.inf), axis=0), np.nan),
                "maximum": np.where(present.any(axis=0), np.nanmax(np.where(present, values, -np.inf), axis=0), np.nan),
            }
        for statistic, values_expected in expected.items():
            key = (sample["name"], statistic)
            if key not in by_identifier:
                print(f"  FAIL no '{statistic}' row for sample '{sample['name']}' (exported with Group By > Sample?)")
                all_ok = False
                continue
            all_ok &= report(f"{sample['name']} {statistic}", *close(values_expected, by_identifier[key]))
    return all_ok


def feature_values(store: np.ndarray, channel: int) -> np.ndarray:
    return np.asarray(store[:, channel], dtype=np.float64)


def check_histogram(project: dict, store: np.ndarray, channel: int, path: Path) -> bool:
    print(f"Histogram: {path}")
    header, rows = read_rows(path)
    bincount = len(header) - 4

    # MIA's bins: the feature's extremes over the whole canvas, equal width, values clamped into
    # the first and last bin
    values = feature_values(store, channel)
    minimum, maximum = float(np.nanmin(values)), float(np.nanmax(values))
    if minimum == maximum:
        maximum += 1.0
    binsize = (maximum - minimum) / bincount

    all_ok = True
    by_identifier = {row[0]: row for row in rows}
    for sample in project["samples"]:
        row = by_identifier.get(sample["name"])
        if row is None:
            print(f"  FAIL no row for sample '{sample['name']}' (exported with Group By > Sample?)")
            all_ok = False
            continue
        sample_values = values[sample_pixels(project, sample)]
        sample_values = sample_values[~np.isnan(sample_values)]
        bins = np.clip(np.floor(np.maximum(0.0, (sample_values - minimum) / binsize)), 0, bincount - 1).astype(int)
        counts = np.bincount(bins, minlength=bincount).astype(np.float64)
        total = counts.sum()
        expected = 100.0 * counts / total if row[3] == "percent" and total > 0 else counts

        all_ok &= report(f"{sample['name']} total", int(row[2]) == int(total), abs(int(row[2]) - total) / max(total, 1.0))
        all_ok &= report(f"{sample['name']} bins ({row[3]})", *close(expected, np.array([number(value) for value in row[4:]])))
    return all_ok


def check_boxplot(project: dict, store: np.ndarray, channel: int, path: Path) -> bool:
    print(f"Boxplot: {path}")
    header, rows = read_rows(path)
    column = {name: index for index, name in enumerate(header)}
    values = feature_values(store, channel)

    all_ok = True
    by_identifier = {row[0]: row for row in rows}
    for sample in project["samples"]:
        row = by_identifier.get(sample["name"])
        if row is None:
            print(f"  FAIL no row for sample '{sample['name']}' (exported with Group By > Sample?)")
            all_ok = False
            continue
        sample_values = values[sample_pixels(project, sample)]
        sample_values = sample_values[~np.isnan(sample_values)]
        expected = np.array([len(sample_values), sample_values.min(), sample_values.max(), sample_values.mean()])
        actual = np.array([number(row[column[name]]) for name in ("count", "minimum", "maximum", "average")])
        all_ok &= report(f"{sample['name']} count, minimum, maximum, average", *close(expected, actual))
    return all_ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("project", type=Path, help="project folder (with project.miaproj)")
    parser.add_argument("--technique", required=True)
    parser.add_argument("--channel", help="channel of the histogram and boxplot feature")
    parser.add_argument("--spectra", type=Path)
    parser.add_argument("--histogram", type=Path)
    parser.add_argument("--boxplot", type=Path)
    arguments = parser.parse_args()

    project = load_project(arguments.project)
    store, technique = technique_store(arguments.project, project, arguments.technique)

    ok = True
    if arguments.spectra:
        ok &= check_spectra(project, store, arguments.spectra)
    if arguments.histogram or arguments.boxplot:
        if not arguments.channel:
            raise SystemExit("--channel is needed for --histogram and --boxplot")
        channel = channel_index(technique, arguments.channel)
        if arguments.histogram:
            ok &= check_histogram(project, store, channel, arguments.histogram)
        if arguments.boxplot:
            ok &= check_boxplot(project, store, channel, arguments.boxplot)

    print("All exports match." if ok else "Some exports differ.")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
