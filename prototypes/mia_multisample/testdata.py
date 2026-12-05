"""Synthetic test data: three samples, each measured with LA-ICP-MS and micro-XRF.

What is built in, so tests (and later manual checks in MIA) know the right answer:

- Known segments per pixel: Background, Matrix, Inclusion, Vessel, and Foreign (only in
  sample A, to test the out-of-distribution score).
- Different image sizes per sample.
- Different channel notations per sample: ``56Fe`` (A), ``Fe56`` with an m/z offset of +0.004 (B),
  ``[56Fe]+`` plus some channels named only by their m/z value (C); ``Fe Ka`` (A), ``Fe-Ka`` (B),
  ``FeKa`` / ``Fe K-beta`` (C).
- Missing and extra channels: C lacks 75As, 78Se and Br Ka; B has an extra 103Rh channel.
- A known intensity shift: sample C's LA-ICP-MS signal is 1.5 times higher.
- XRF at half the resolution, rotated and shifted by a known transform, and covering only
  about 85 % of each sample's height (the rest is "not measured").

Run ``python -m mia_multisample.testdata OUTPUT_DIR`` to write CSV files that MIA's generic
table importer reads (columns ``x``, ``y`` and ``name@position``), plus the ground truth.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .channel_matching import Channel
from .spatial import apply_affine, similarity_transform

CLASSES = ["Background", "Matrix", "Inclusion", "Vessel", "Foreign"]
BACKGROUND, MATRIX, INCLUSION, VESSEL, FOREIGN = range(5)

# (element, mass number, isotope mass)
ISOTOPES = [
    ("Na", 23, 22.98977), ("Mg", 24, 23.98504), ("Al", 27, 26.98154), ("P", 31, 30.97376), ("K", 39, 38.96371),
    ("Ca", 44, 43.95548), ("Ti", 47, 46.95176), ("V", 51, 50.94396), ("Cr", 52, 51.94051), ("Mn", 55, 54.93805),
    ("Fe", 56, 55.93494), ("Fe", 57, 56.93540), ("Co", 59, 58.93320), ("Ni", 60, 59.93079), ("Cu", 63, 62.92960),
    ("Cu", 65, 64.92779), ("Zn", 66, 65.92603), ("Zn", 68, 67.92484), ("As", 75, 74.92160), ("Se", 78, 77.91731),
    ("Rb", 85, 84.91179), ("Sr", 88, 87.90561), ("Y", 89, 88.90585), ("Zr", 90, 89.90470), ("Mo", 95, 94.90584),
    ("Ag", 107, 106.90510), ("Cd", 111, 110.90418), ("Sn", 118, 117.90161), ("Sb", 121, 120.90382), ("Cs", 133, 132.90545),
    ("Ba", 137, 136.90583), ("La", 139, 138.90635), ("Ce", 140, 139.90544), ("Gd", 157, 156.92397), ("Yb", 172, 171.93638),
    ("Pt", 195, 194.96479), ("Au", 197, 196.96657), ("Hg", 202, 201.97064), ("Pb", 208, 207.97665), ("U", 238, 238.05079),
]
INTERNAL_STANDARD = ("Rh", 103, 102.90550)

# (element, line, energy in keV). As Ka and Pb La are 0.007 keV apart on purpose.
XRF_LINES = [
    ("K", "Ka", 3.314), ("Ca", "Ka", 3.692), ("Ti", "Ka", 4.511), ("Cr", "Ka", 5.415), ("Mn", "Ka", 5.899),
    ("Fe", "Ka", 6.404), ("Fe", "Kb", 7.058), ("Ni", "Ka", 7.478), ("Cu", "Ka", 8.048), ("Zn", "Ka", 8.639),
    ("As", "Ka", 10.544), ("Pb", "La", 10.551), ("Se", "Ka", 11.222), ("Br", "Ka", 11.924), ("Pb", "Lb", 12.614),
    ("Rb", "Ka", 13.395), ("Sr", "Ka", 14.165), ("Zr", "Ka", 15.775), ("Mo", "Ka", 17.479), ("Ag", "Ka", 22.163),
]

ELEMENTS = sorted({e for e, _, _ in ISOTOPES} | {e for e, _, _ in XRF_LINES})

SAMPLE_SETTINGS = [
    dict(name="Sample A", shape=(90, 120), seed=11, foreign=True, la_factor=1.0, la_style="mass_first",
         la_offset=0.0, la_drop=(), la_extra=False, xrf_style="space", xrf_rotation=3.0, xrf_shift=(2.5, -1.5), xrf_drop=()),
    dict(name="Sample B", shape=(100, 140), seed=22, foreign=False, la_factor=1.0, la_style="element_first",
         la_offset=0.004, la_drop=(), la_extra=True, xrf_style="dash", xrf_rotation=-5.0, xrf_shift=(-3.0, 2.0), xrf_drop=()),
    dict(name="Sample C", shape=(80, 110), seed=33, foreign=False, la_factor=1.5, la_style="bracket",
         la_offset=-0.003, la_drop=("75As", "78Se"), la_extra=False, xrf_style="compact", xrf_rotation=7.0,
         xrf_shift=(1.0, 3.0), xrf_drop=("Br Ka",)),
]


@dataclass
class SyntheticTechnique:
    name: str
    channels: list[Channel]      # as named in this sample's file
    canonical: list[str]         # true identity of each channel, for checking the channel matching
    values: np.ndarray           # (height, width, channels) on the technique's own grid
    transform: np.ndarray        # technique pixel -> reference pixel; identity for the reference technique
    center_labels: np.ndarray    # true segment at each technique pixel's centre


@dataclass
class SyntheticSample:
    name: str
    shape: tuple[int, int]
    labels: np.ndarray           # (height, width) segment per reference pixel
    techniques: dict[str, SyntheticTechnique] = field(default_factory=dict)
    intensity_factor: dict[str, float] = field(default_factory=dict)


def _profiles(seed: int, spread: float, markers: float) -> np.ndarray:
    """log10 concentration per class and element.

    ``spread`` is the random difference between classes per element (log10 units); ``markers``
    scales the extra enrichment of each class's marker elements.
    """
    rng = np.random.default_rng(seed)
    index = {e: i for i, e in enumerate(ELEMENTS)}
    base = rng.uniform(-1.0, 1.0, len(ELEMENTS))
    profiles = np.empty((len(CLASSES), len(ELEMENTS)))
    profiles[BACKGROUND] = base - 1.5 + rng.normal(0, 0.1, len(ELEMENTS))
    profiles[MATRIX] = base
    boosts = {
        INCLUSION: {"Fe": 0.9, "Cu": 0.9, "Zn": 0.9, "Ni": 0.9},
        VESSEL: {"Ca": 0.8, "P": 0.8, "Sr": 0.8, "K": 0.8},
        FOREIGN: {"Pb": 1.3, "Au": 1.3, "Ag": 1.3, "Hg": 1.3, "Sn": 1.3, "Sb": 1.3, "Fe": -0.6},
    }
    for cls, enrichment in boosts.items():
        profiles[cls] = base + rng.normal(0, spread, len(ELEMENTS))
        for element, boost in enrichment.items():
            profiles[cls, index[element]] += boost * markers
    return profiles


def _labels(shape: tuple[int, int], rng: np.random.Generator, foreign: bool) -> np.ndarray:
    height, width = shape
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    labels = np.zeros(shape, dtype=np.int64)

    cy, cx = height / 2 + rng.uniform(-3, 3), width / 2 + rng.uniform(-3, 3)
    angle = np.arctan2(yy - cy, xx - cx)
    radius = np.hypot((yy - cy) / (0.40 * height), (xx - cx) / (0.42 * width))
    wobble = 1 + 0.08 * np.sin(3 * angle + rng.uniform(0, 6.3)) + 0.05 * np.sin(5 * angle + rng.uniform(0, 6.3))
    tissue = radius < wobble
    labels[tissue] = MATRIX

    for _ in range(3):
        x0, amplitude, period, phase = rng.uniform(0.25, 0.75) * width, rng.uniform(3, 8), rng.uniform(8, 16), rng.uniform(0, 6.3)
        labels[tissue & (np.abs(xx - (x0 + amplitude * np.sin(yy / period + phase))) < 2.0)] = VESSEL

    def disks(count, radii, label):
        for _ in range(count):
            for _attempt in range(50):
                y, x = rng.uniform(0, height), rng.uniform(0, width)
                r = rng.uniform(*radii)
                if tissue[int(y), int(x)]:
                    labels[tissue & (np.hypot(yy - y, xx - x) < r)] = label
                    break

    disks(int(rng.integers(6, 11)), (3, 6), INCLUSION)
    if foreign:
        disks(3, (4, 6), FOREIGN)
    return labels


def _la_name(element: str, mass_number: int, position: float, style: str) -> str:
    if style == "mass_first":
        return f"{mass_number}{element}"
    if style == "element_first":
        return f"{element}{mass_number}"
    if style == "bracket":
        return f"[{mass_number}{element}]+"
    if style == "numeric":
        return f"{position:.3f}"
    raise ValueError(style)


def _xrf_name(element: str, line: str, style: str) -> str:
    if style == "space":
        return f"{element} {line}"
    if style == "dash":
        return f"{element}-{line}"
    if style == "compact":
        return f"{element} {line[0]}-beta" if line.endswith("b") else f"{element}{line}"
    raise ValueError(style)


def generate_samples(scale: float = 1.0, seed: int = 0, signal: float = 0.05, spread: float = 0.12,
                     markers: float = 0.4) -> list[SyntheticSample]:
    """Builds the three test samples in memory.

    ``scale`` multiplies the image sizes. ``signal`` scales the count rates (lower means more
    Poisson noise); ``spread`` and ``markers`` set how different the segments are.
    """
    profiles = _profiles(1234 + seed, spread, markers)
    element_index = {e: i for i, e in enumerate(ELEMENTS)}
    sensitivity_rng = np.random.default_rng(99 + seed)
    la_sensitivity = sensitivity_rng.uniform(0.3, 1.0, len(ISOTOPES)) * 400 * signal
    xrf_sensitivity = sensitivity_rng.uniform(0.3, 1.0, len(XRF_LINES)) * 150 * signal

    # Mean signal per class for every channel
    la_means = np.stack([10 ** profiles[:, element_index[e]] * s for (e, _, _), s in zip(ISOTOPES, la_sensitivity)], axis=1)
    xrf_means = np.stack([10 ** profiles[:, element_index[e]] * s for (e, _, _), s in zip(XRF_LINES, xrf_sensitivity)], axis=1) + 5.0 * signal

    samples = []
    for settings in SAMPLE_SETTINGS:
        rng = np.random.default_rng(settings["seed"] + seed)
        shape = (max(8, int(round(settings["shape"][0] * scale))), max(8, int(round(settings["shape"][1] * scale))))
        labels = _labels(shape, rng, settings["foreign"])
        sample = SyntheticSample(settings["name"], shape, labels)
        height, width = shape

        # LA-ICP-MS: reference technique, defines the sample's pixel grid
        keep = [i for i, (e, a, _) in enumerate(ISOTOPES) if f"{a}{e}" not in settings["la_drop"]]
        means = la_means[:, keep]
        channels, canonical = [], []
        for n, i in enumerate(keep):
            element, mass_number, mass = ISOTOPES[i]
            style = "numeric" if settings["la_style"] == "bracket" and n % 5 == 2 else settings["la_style"]
            position = round(mass + settings["la_offset"] + rng.normal(0, 0.0005), 3 if style == "numeric" else 4)
            channels.append(Channel(_la_name(element, mass_number, position, style), position))
            canonical.append(f"{mass_number}{element}")
        if settings["la_extra"]:
            element, mass_number, mass = INTERNAL_STANDARD
            means = np.column_stack([means, np.full(len(CLASSES), 300.0 * signal)])
            channels.append(Channel(_la_name(element, mass_number, mass, settings["la_style"]), round(mass + settings["la_offset"], 4)))
            canonical.append(f"{mass_number}{element}")
        order = np.argsort([c.position for c in channels], kind="stable")
        channels, canonical, means = [channels[i] for i in order], [canonical[i] for i in order], means[:, order]

        yield_factor = rng.lognormal(0, 0.1, size=shape)[:, :, None]
        expected = means[labels] * yield_factor * settings["la_factor"]
        la_values = rng.poisson(expected).astype(np.float32)
        sample.techniques["LA-ICP-MS"] = SyntheticTechnique("LA-ICP-MS", channels, canonical, la_values, np.eye(3), labels.copy())
        sample.intensity_factor["LA-ICP-MS"] = settings["la_factor"]

        # Micro-XRF: half resolution, rotated and shifted, covering ~85 % of the height
        xrf_height, xrf_width = max(4, int(round(height / 2 * 0.85))), int(round(width / 2)) + 4
        center_xrf = np.array([(xrf_width - 1) / 2, (xrf_height - 1) / 2])
        center_reference = np.array([(width - 1) / 2, (height - 1) / 2]) + np.array(settings["xrf_shift"])
        transform = similarity_transform(2.0, settings["xrf_rotation"])
        transform[:2, 2] = center_reference - transform[:2, :2] @ center_xrf

        keep = [i for i, (e, l, _) in enumerate(XRF_LINES) if f"{e} {l}" not in settings["xrf_drop"]]
        channels = [Channel(_xrf_name(XRF_LINES[i][0], XRF_LINES[i][1], settings["xrf_style"]),
                            round(XRF_LINES[i][2] + rng.normal(0, 0.002), 4)) for i in keep]
        canonical = [f"{XRF_LINES[i][0]} {XRF_LINES[i][1]}" for i in keep]

        vv, uu = np.mgrid[0:xrf_height, 0:xrf_width].astype(np.float64)
        expected = np.zeros((xrf_height, xrf_width, len(keep)))
        for du in (-0.25, 0.25):
            for dv in (-0.25, 0.25):
                points = apply_affine(transform, np.column_stack([(uu + du).ravel(), (vv + dv).ravel()]))
                expected += xrf_means[_label_at(labels, points)][:, keep].reshape(xrf_height, xrf_width, -1) / 4
        center_labels = _label_at(labels, apply_affine(transform, np.column_stack([uu.ravel(), vv.ravel()]))).reshape(xrf_height, xrf_width)
        xrf_values = rng.poisson(expected).astype(np.float32)
        sample.techniques["XRF"] = SyntheticTechnique("XRF", channels, canonical, xrf_values, transform, center_labels)
        sample.intensity_factor["XRF"] = 1.0
        samples.append(sample)
    return samples


def _label_at(labels: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Segment at reference coordinates (nearest pixel); Background outside the image."""
    height, width = labels.shape
    ix = np.floor(points[:, 0] + 0.5).astype(np.int64)
    iy = np.floor(points[:, 1] + 0.5).astype(np.int64)
    inside = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
    result = np.full(len(points), BACKGROUND, dtype=np.int64)
    result[inside] = labels[iy[inside], ix[inside]]
    return result


def write_csv(technique: SyntheticTechnique, path) -> None:
    """Writes one technique in MIA's generic table format: x, y and one column per channel."""
    height, width, count = technique.values.shape
    yy, xx = np.mgrid[0:height, 0:width]
    header = ["x", "y"] + [c.name if c.name == f"{c.position:.3f}" else f"{c.name}@{c.position:.10g}" for c in technique.channels]
    data = np.column_stack([xx.ravel(), yy.ravel(), technique.values.reshape(-1, count)])
    np.savetxt(path, data, delimiter=",", header=",".join(header), comments="", fmt="%.10g")


def write_dataset(directory, scale: float = 1.0, seed: int = 0) -> list[SyntheticSample]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    samples = generate_samples(scale, seed)
    truth = {"classes": CLASSES, "samples": []}
    for sample in samples:
        stem = sample.name.replace(" ", "_")
        np.save(directory / f"{stem}_labels.npy", sample.labels)
        entry = {
            "name": sample.name,
            "shape": list(sample.shape),
            "labels_file": f"{stem}_labels.npy",
            "class_fractions": {CLASSES[c]: float(np.mean(sample.labels == c)) for c in range(len(CLASSES))},
            "techniques": {},
        }
        for name, technique in sample.techniques.items():
            filename = f"{stem}_{name}.csv"
            write_csv(technique, directory / filename)
            entry["techniques"][name] = {
                "file": filename,
                "grid": list(technique.values.shape[:2]),
                "intensity_factor": sample.intensity_factor[name],
                "transform_to_reference": technique.transform.tolist(),
                "channels": [{"name": c.name, "position": c.position, "identity": k} for c, k in zip(technique.channels, technique.canonical)],
            }
        truth["samples"].append(entry)
    (directory / "ground_truth.json").write_text(json.dumps(truth, indent=2))
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    arguments = parser.parse_args()
    for sample in write_dataset(arguments.directory, arguments.scale, arguments.seed):
        sizes = ", ".join(f"{k} {v.values.shape[1]}x{v.values.shape[0]}x{v.values.shape[2]}" for k, v in sample.techniques.items())
        print(f"{sample.name}: {sizes}")


if __name__ == "__main__":
    main()
