"""Import flow, in Python: samples and techniques into combined tables (plan Phase 1, steps 3-5).

For every technique: align the channels across samples, resample each sample's measurement
onto that sample's reference grid, and write it in project channel order (NaN for missing
channels and unmeasured pixels) into one matrix per sample. The result is one
``CombinedTable`` per technique, all with the same rows.

This is the reference the C++ import is checked against.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .channel_matching import ChannelAlignment, MatchOptions, align_channels
from .spatial import resample_to_grid
from .storage import CombinedTable, create_matrix


def assemble(samples, techniques=None, directory=None, layout: str = "pixel", method: str = "nearest",
             options: MatchOptions | None = None):
    """Builds combined tables from samples.

    ``samples`` are objects with ``name``, ``shape`` (reference grid) and ``techniques``
    (dict name -> object with ``channels``, ``values`` of shape (h, w, c) and ``transform``),
    such as ``testdata.SyntheticSample``. With ``directory``, each matrix is a memory-mapped
    ``.npy`` file there; otherwise in memory. Returns ``(tables, alignments)``.
    """
    if techniques is None:
        techniques = list(dict.fromkeys(name for sample in samples for name in sample.techniques))
    pixel_counts = [sample.shape[0] * sample.shape[1] for sample in samples]
    tables: dict[str, CombinedTable] = {}
    alignments: dict[str, ChannelAlignment] = {}

    for technique in techniques:
        measured = [s for s, sample in enumerate(samples) if technique in sample.techniques]
        alignment = align_channels([samples[s].techniques[technique].channels for s in measured], options)
        if not alignment.is_resolved:
            raise ValueError(f"{technique}: unresolved channel conflicts: " + "; ".join(i.message for i in alignment.conflicts))
        alignments[technique] = alignment
        channel_names = [pc.name for pc in alignment.project_channels]
        positions = [pc.position for pc in alignment.project_channels]

        matrices, present = [], []
        for s, sample in enumerate(samples):
            if s not in measured:
                matrices.append(None)
                present.append(np.zeros(len(channel_names), dtype=bool))
                continue
            index_map = np.array(alignment.index_map(measured.index(s)))
            source = sample.techniques[technique]
            if np.allclose(source.transform, np.eye(3)) and source.values.shape[:2] == tuple(sample.shape):
                aligned = source.values.astype(np.float32, copy=False)
            else:
                aligned = resample_to_grid(source.values, source.transform, sample.shape, method)
            aligned = aligned.reshape(pixel_counts[s], -1)

            if directory is not None:
                path = Path(directory) / f"sample{s}_{technique}.npy"
                matrix = create_matrix(path, pixel_counts[s], len(channel_names), layout)
            else:
                order = "F" if layout == "channel" else "C"
                matrix = np.full((pixel_counts[s], len(channel_names)), np.nan, dtype=np.float32, order=order)
            have = index_map >= 0
            matrix[:, np.flatnonzero(have)] = aligned[:, index_map[have]]
            if directory is not None:
                matrix.flush()
            matrices.append(matrix)
            present.append(have)

        tables[technique] = CombinedTable(technique, channel_names, matrices, pixel_counts, present, positions)
    return tables, alignments
