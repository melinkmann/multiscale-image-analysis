"""Storage layout benchmark (plan Phase 0, step 5).

Creates one full-size synthetic sample (default 2,000 x 1,000 pixels x 500 channels, float32,
4 GB) in both layouts as memory-mapped ``.npy`` files, then times the access patterns MIA needs:

- channel image: one channel for every pixel (image viewer, features)
- channel range: sum of 10 neighbouring channels for every pixel (a typical feature)
- spectra: 1,000 single-pixel spectra at random positions (hovering)
- region mean: mean spectrum of a 250 x 200 pixel region (segment statistics after a lasso stroke)
- full pass: mean of every channel over all pixels, in row batches (statistics, PCA)
- random rows: 100,000 random pixels with all channels (UMAP subsample)

Each is measured "cold" (file purged from the Windows file cache first, as when data does not
fit in RAM) and "warm" (repeated, data in RAM).

Usage: python benchmarks/storage_benchmark.py [--directory DIR] [--width 2000] [--height 1000]
       [--channels 500] [--keep]
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mia_multisample.storage import create_matrix, open_matrix  # noqa: E402


def purge_file_cache(path: Path) -> bool:
    """Drops a file's pages from the Windows file cache.

    Opening a file without buffering makes NTFS flush and purge its cached data, provided no
    memory mapping of it is open. Returns False where this is not available.
    """
    if os.name != "nt":
        return False
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.restype = ctypes.c_void_p
    handle = kernel32.CreateFileW(str(path), 0x80000000, 0x1 | 0x2, None, 3, 0x20000000, None)
    if handle in (None, ctypes.c_void_p(-1).value):
        return False
    kernel32.CloseHandle(ctypes.c_void_p(handle))
    return True


def generate(directory: Path, width: int, height: int, channels: int) -> dict:
    pixels = width * height
    rng = np.random.default_rng(0)
    classes = 6
    means = (10 ** rng.uniform(0, 3, (classes, channels))).astype(np.float32)
    times = {}

    start = time.perf_counter()
    matrix = create_matrix(directory / "pixel.npy", pixels, channels, "pixel", fill=None)
    chunk = max(1, 50_000_000 // channels)
    for row in range(0, pixels, chunk):
        end = min(row + chunk, pixels)
        index = np.arange(row, end)
        x, y = index % width, index // width
        labels = ((x // 97 + y // 61) % classes)
        block = means[labels]
        block *= 1 + 0.1 * rng.standard_normal(block.shape, dtype=np.float32)
        matrix[row:end] = block
    matrix.flush()
    del matrix
    times["write pixel layout"] = time.perf_counter() - start

    start = time.perf_counter()
    source = open_matrix(directory / "pixel.npy")
    target = create_matrix(directory / "channel.npy", pixels, channels, "channel", fill=None)
    chunk = 250_000
    for row in range(0, pixels, chunk):
        target[row:row + chunk] = source[row:row + chunk]
    target.flush()
    del source, target
    times["convert to channel layout"] = time.perf_counter() - start
    return times


def measure(function, repeats: int = 1) -> float:
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        best = min(best, time.perf_counter() - start)
    return best


def operations(matrix: np.ndarray, width: int, height: int):
    pixels, channels = matrix.shape
    rng = np.random.default_rng(1)
    spectrum_rows = rng.integers(0, pixels, 1000)
    random_rows = np.sort(rng.choice(pixels, min(100_000, pixels), replace=False))
    top, left = height // 3, width // 3
    region = (np.arange(top, top + min(200, height // 2))[:, None] * width
              + np.arange(left, left + min(250, width // 2))[None, :]).ravel()
    channel = channels // 2

    def channel_image():
        return np.array(matrix[:, channel])

    def channel_range():
        return np.asarray(matrix[:, channel:channel + 10]).sum(axis=1)

    def spectra():
        return [np.array(matrix[r]) for r in spectrum_rows]

    def region_mean():
        return np.asarray(matrix[region]).mean(axis=0)

    def full_pass():
        total = np.zeros(channels)
        for row in range(0, pixels, 65_536):
            total += np.asarray(matrix[row:row + 65_536]).sum(axis=0, dtype=np.float64)
        return total / pixels

    def random_subsample():
        return np.asarray(matrix[random_rows])

    return {
        "channel image": channel_image,
        "channel range (10)": channel_range,
        "1000 spectra": spectra,
        "region mean (50k px)": region_mean,
        "full pass": full_pass,
        "100k random rows": random_subsample,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Storage layout benchmark")
    parser.add_argument("--directory", type=Path, default=Path(__file__).resolve().parents[2] / "datasets" / "benchmark")
    parser.add_argument("--width", type=int, default=2000)
    parser.add_argument("--height", type=int, default=1000)
    parser.add_argument("--channels", type=int, default=500)
    parser.add_argument("--keep", action="store_true", help="keep the data files afterwards")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "storage_benchmark_results.json")
    arguments = parser.parse_args()
    directory = arguments.directory
    directory.mkdir(parents=True, exist_ok=True)
    gigabytes = arguments.width * arguments.height * arguments.channels * 4 / 1e9
    print(f"Writing 2 x {gigabytes:.1f} GB to {directory} ...", flush=True)

    results = {"setup": {"pixels": arguments.width * arguments.height, "channels": arguments.channels,
                         "file_gb": round(gigabytes, 2), "python": platform.python_version(), "numpy": np.__version__},
               "generation_s": {}, "timings_s": {}}
    results["generation_s"] = {k: round(v, 2) for k, v in generate(directory, arguments.width, arguments.height, arguments.channels).items()}
    print(results["generation_s"], flush=True)

    for layout in ("pixel", "channel"):
        path = directory / f"{layout}.npy"
        names = list(operations(open_matrix(path), arguments.width, arguments.height))
        gc.collect()
        for name in names:
            # Cold: purge the cache with no mapping open, then map and run once
            gc.collect()
            purged = purge_file_cache(path)
            matrix = open_matrix(path)
            cold = measure(operations(matrix, arguments.width, arguments.height)[name])
            warm = measure(operations(matrix, arguments.width, arguments.height)[name], repeats=3)
            del matrix
            results["timings_s"].setdefault(name, {})[layout] = {"cold": round(cold, 4), "warm": round(warm, 4), "purged": purged}
            print(f"{layout:7s} {name:22s} cold {cold:8.3f} s   warm {warm:8.3f} s", flush=True)

    gc.collect()
    purge_file_cache(directory / "pixel.npy")
    matrix = open_matrix(directory / "pixel.npy")
    start = time.perf_counter()
    for row in range(0, matrix.shape[0], 262_144):
        np.asarray(matrix[row:row + 262_144]).sum()
    results["sequential_read_gb_per_s"] = {"cold": round(gigabytes / (time.perf_counter() - start), 2)}
    start = time.perf_counter()
    for row in range(0, matrix.shape[0], 262_144):
        np.asarray(matrix[row:row + 262_144]).sum()
    results["sequential_read_gb_per_s"]["warm"] = round(gigabytes / (time.perf_counter() - start), 2)
    del matrix
    print("sequential read GB/s:", results["sequential_read_gb_per_s"])

    arguments.output.write_text(json.dumps(results, indent=2))
    print(f"Results written to {arguments.output}")
    if not arguments.keep:
        gc.collect()
        for layout in ("pixel", "channel"):
            (directory / f"{layout}.npy").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
