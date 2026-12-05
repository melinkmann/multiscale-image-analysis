"""Memory-mapped sample data and the combined table per technique (plan section 4.1).

Storage format (prototype for the C++ data store):

- One ``.npy`` file per sample and technique, float32, logical shape (pixels, project channels),
  NaN for missing channels and unmeasured pixels. ``.npy`` is self-describing, opens with
  ``numpy.load(path, mmap_mode="r")`` and has a simple header that C++ can read and write.
- Layout ``"pixel"``: all channels of pixel 0, then pixel 1, ... (C order; fast spectra).
  Layout ``"channel"``: all pixels of channel 0, then channel 1, ... (``fortran_order`` in the
  ``.npy`` header; fast single-channel images). The logical shape is the same for both.
- One file per sample (rather than one per technique) means adding or removing a sample never
  rewrites other samples' data, in either layout.

``CombinedTable`` stacks the samples of one technique into one virtual table: sample 0's pixels,
then sample 1's, and so on. A sample without that technique reads as NaN.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

LAYOUTS = ("pixel", "channel")


def create_matrix(path, pixel_count: int, channel_count: int, layout: str = "pixel", fill: float | None = np.nan) -> np.memmap:
    """Creates a float32 ``.npy`` file of logical shape (pixels, channels) and maps it writable."""
    if layout not in LAYOUTS:
        raise ValueError(f"unknown layout '{layout}'")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    matrix = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float32, shape=(pixel_count, channel_count), fortran_order=(layout == "channel")
    )
    if fill is not None and fill != 0:  # new files are zero-filled already
        matrix[...] = fill
    return matrix


def open_matrix(path, writable: bool = False) -> np.memmap:
    return np.load(path, mmap_mode="r+" if writable else "r")


def layout_of(matrix: np.ndarray) -> str:
    if matrix.ndim != 2:
        raise ValueError("expected a 2-D matrix")
    return "pixel" if matrix.strides[1] <= matrix.strides[0] else "channel"


class CombinedTable:
    """All samples of one technique as one table with rows = pixels of all samples.

    ``matrices[s]`` is sample s's (pixels, channels) array (in-memory or memory-mapped), or
    ``None`` if the technique was not measured for that sample. ``present[s]`` optionally marks
    which project channels sample s actually has (from the channel alignment); by default every
    channel of a measured sample counts as present.
    """

    def __init__(self, name: str, channel_names: list[str], matrices: list, pixel_counts: list[int],
                 present: list | None = None, channel_positions=None):
        if len(matrices) != len(pixel_counts):
            raise ValueError("one matrix (or None) per sample is required")
        self.name = name
        self.channel_names = list(channel_names)
        self.channel_positions = None if channel_positions is None else np.asarray(channel_positions, dtype=np.float64)
        self.matrices = list(matrices)
        self.pixel_counts = [int(n) for n in pixel_counts]
        self.offsets = np.concatenate([[0], np.cumsum(self.pixel_counts)]).astype(np.int64)
        for s, matrix in enumerate(self.matrices):
            if matrix is not None and matrix.shape != (self.pixel_counts[s], self.channel_count):
                raise ValueError(f"sample {s}: matrix shape {matrix.shape} != {(self.pixel_counts[s], self.channel_count)}")
        if present is None:
            present = [np.full(self.channel_count, matrix is not None) for matrix in self.matrices]
        self.present = [np.asarray(p, dtype=bool) for p in present]

    @property
    def channel_count(self) -> int:
        return len(self.channel_names)

    @property
    def sample_count(self) -> int:
        return len(self.matrices)

    @property
    def row_count(self) -> int:
        return int(self.offsets[-1])

    def sample_rows(self, sample: int) -> np.ndarray:
        return np.arange(self.offsets[sample], self.offsets[sample + 1], dtype=np.int64)

    def sample_of_rows(self, rows) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.int64)
        if rows.size and (rows.min() < 0 or rows.max() >= self.row_count):
            raise IndexError("row out of range")
        return np.searchsorted(self.offsets, rows, side="right") - 1

    def rows(self, rows, channels=None) -> np.ndarray:
        """Dense float32 block of the given rows (and channels), NaN where not measured."""
        rows = np.asarray(rows, dtype=np.int64)
        channels = np.arange(self.channel_count) if channels is None else np.asarray(channels, dtype=np.int64)
        result = np.full((rows.size, channels.size), np.nan, dtype=np.float32)
        if rows.size == 0:
            return result
        samples = self.sample_of_rows(rows)
        for sample in np.unique(samples):
            matrix = self.matrices[sample]
            if matrix is None:
                continue
            mask = samples == sample
            local = rows[mask] - self.offsets[sample]
            result[mask] = _read_block(matrix, local, channels)
        return result

    def iter_batches(self, rows=None, batch_size: int = 65536, channels=None):
        """Yields ``(row_indices, block)`` pairs covering ``rows`` (default: all rows) in order."""
        rows = np.arange(self.row_count, dtype=np.int64) if rows is None else np.asarray(rows, dtype=np.int64)
        for start in range(0, rows.size, batch_size):
            batch = rows[start:start + batch_size]
            yield batch, self.rows(batch, channels)

    def spectrum(self, row: int) -> np.ndarray:
        return self.rows([row])[0]

    def channel(self, channel: int, sample: int) -> np.ndarray:
        """All values of one channel for one sample (an image, flattened)."""
        matrix = self.matrices[sample]
        if matrix is None:
            return np.full(self.pixel_counts[sample], np.nan, dtype=np.float32)
        return np.asarray(matrix[:, channel], dtype=np.float32)


def _read_block(matrix: np.ndarray, local_rows: np.ndarray, channels: np.ndarray) -> np.ndarray:
    """Reads rows x channels from one sample's matrix, using slices where the rows are contiguous."""
    contiguous_rows = local_rows.size > 0 and local_rows[-1] - local_rows[0] + 1 == local_rows.size and np.all(np.diff(local_rows) == 1)
    all_channels = channels.size == matrix.shape[1] and np.array_equal(channels, np.arange(matrix.shape[1]))
    if contiguous_rows:
        block = matrix[local_rows[0]:local_rows[-1] + 1]
        return np.asarray(block if all_channels else block[:, channels], dtype=np.float32)
    if all_channels:
        return np.asarray(matrix[local_rows], dtype=np.float32)
    return np.asarray(matrix[np.ix_(local_rows, channels)], dtype=np.float32)
