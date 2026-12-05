"""Embedding pipeline with separate fit and transform (plan Phase 4).

Mirrors the steps of MIA's embedding creator (``source/embedding_creator.cpp``):

1. Combine the selected channels of one or more techniques into one row per pixel.
2. Log transform (``log1p``, negative values clamped to zero).
3. Group normalization (Z-score or Min-Max) with one group per technique (or per channel),
   each group scaled by ``weight / sqrt(channel count)``, weights normalised to sum to one.
4. PCA, or UMAP with optional PCA preprocessing.
5. Centre and scale the embedding to [-1, 1].

Differences from the current MIA code, which are the point of this prototype:

- Everything needed to place new pixels is stored: channel names per technique, the
  normalization statistics, PCA, the UMAP model and the final centring and scaling.
- Data is read in batches (for example from memory-mapped files), so it never has to be
  copied into one large array. PCA is computed exactly from a streamed covariance matrix.
  UMAP is fitted on a random subsample and applied to all rows in batches.
- ``scope`` chooses between normalising with the training statistics (``"training"``) and
  normalising every sample by its own statistics (``"per_sample"``).
- Pixels with a missing value (NaN) in any used channel are skipped in fitting and get NaN
  coordinates; channels a sample lacks entirely raise ``MissingDataError`` listing them.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass

import numpy as np

ALGORITHMS = ("PCA", "UMAP")
NORMALIZATIONS = ("None", "Z-score", "Min-Max")
SCOPES = ("training", "per_sample")


@dataclass(frozen=True)
class Block:
    """The channels of one technique that enter the embedding, and that technique's weight."""
    technique: str
    channels: tuple[str, ...]
    weight: float = 100.0


class MissingDataError(ValueError):
    """Raised when samples lack channels the pipeline needs. ``missing[sample][technique]`` lists them."""

    def __init__(self, missing: dict[int, dict[str, list[str]]]):
        self.missing = missing
        parts = []
        for sample, techniques in sorted(missing.items()):
            for technique, channels in techniques.items():
                shown = ", ".join(channels[:10]) + (f" and {len(channels) - 10} more" if len(channels) > 10 else "")
                parts.append(f"sample {sample}, {technique}: {shown}")
        super().__init__("missing channels: " + "; ".join(parts))


class _Moments:
    """Per-column count, mean, sum of squared deviations, minimum and maximum, merged batch by batch."""

    def __init__(self, columns: int):
        self.count = 0
        self.mean = np.zeros(columns)
        self.m2 = np.zeros(columns)
        self.minimum = np.full(columns, np.inf)
        self.maximum = np.full(columns, -np.inf)

    def update(self, values: np.ndarray) -> None:
        if len(values) == 0:
            return
        values = values.astype(np.float64)
        count = len(values)
        mean = values.mean(axis=0)
        m2 = ((values - mean) ** 2).sum(axis=0)
        total = self.count + count
        delta = mean - self.mean
        self.mean += delta * (count / total)
        self.m2 += m2 + delta ** 2 * (self.count * count / total)
        self.count = total
        np.minimum(self.minimum, values.min(axis=0), out=self.minimum)
        np.maximum(self.maximum, values.max(axis=0), out=self.maximum)

    def group_statistics(self, groups: list[np.ndarray], normalization: str) -> tuple[np.ndarray, np.ndarray]:
        """Offset and scale per group, over all values of the group (as MIA's ``np.mean(group)``)."""
        if self.count == 0:
            raise ValueError("no complete pixels to compute normalization statistics from")
        offsets, scales = np.zeros(len(groups)), np.ones(len(groups))
        for g, columns in enumerate(groups):
            if normalization == "Z-score":
                mean = self.mean[columns].mean()
                m2 = self.m2[columns].sum() + self.count * ((self.mean[columns] - mean) ** 2).sum()
                offsets[g] = mean
                scales[g] = np.sqrt(m2 / (self.count * len(columns)))
            elif normalization == "Min-Max":
                offsets[g] = self.minimum[columns].min()
                scales[g] = self.maximum[columns].max() - offsets[g]
        scales[~(scales > 0)] = 1.0  # constant groups are only shifted, as in MIA's Z-score branch
        return offsets, scales


class EmbeddingPipeline:
    def __init__(self, blocks, algorithm: str = "PCA", log_transform: bool = True, normalization: str = "Z-score",
                 per_channel: bool = False, scope: str = "training", umap_preprocessing: int = 0,
                 umap_parameters: dict | None = None, umap_fit_size: int = 200_000, analysis_components: int = 20,
                 batch_size: int = 65_536, random_state: int = 0):
        if algorithm not in ALGORITHMS:
            raise ValueError(f"algorithm must be one of {ALGORITHMS}")
        if normalization not in NORMALIZATIONS:
            raise ValueError(f"normalization must be one of {NORMALIZATIONS}")
        if scope not in SCOPES:
            raise ValueError(f"scope must be one of {SCOPES}")
        self.blocks = [b if isinstance(b, Block) else Block(*b) for b in blocks]
        if not self.blocks or any(not b.channels for b in self.blocks):
            raise ValueError("every block needs at least one channel")
        self.algorithm = algorithm
        self.log_transform = log_transform
        self.normalization = normalization
        self.per_channel = per_channel
        self.scope = scope
        self.umap_preprocessing = umap_preprocessing
        self.umap_parameters = {"n_neighbors": 15, "min_dist": 0.1, "metric": "euclidean", "init": "spectral",
                                "random_state": 42, **(umap_parameters or {})}
        self.umap_fit_size = umap_fit_size
        self.analysis_components = analysis_components
        self.batch_size = batch_size
        self.random_state = random_state
        self._setup_columns()
        self.fitted = False

    # --- column layout -----------------------------------------------------------------------
    def _setup_columns(self) -> None:
        sizes = [len(b.channels) for b in self.blocks]
        self.dimension = int(sum(sizes))
        total_weight = float(sum(b.weight for b in self.blocks))
        if total_weight <= 0:
            raise ValueError("weights must sum to a positive value")
        groups, weights = [], []
        start = 0
        for block, size in zip(self.blocks, sizes):
            weight = block.weight / total_weight / np.sqrt(size)
            if self.per_channel:
                groups += [np.array([start + i]) for i in range(size)]
                weights += [weight] * size
            else:
                groups.append(np.arange(start, start + size))
                weights.append(weight)
            start += size
        self.groups = groups
        self.group_weights = np.array(weights)
        self.column_group = np.empty(self.dimension, dtype=np.int64)
        for g, columns in enumerate(groups):
            self.column_group[columns] = g

    # --- data access -------------------------------------------------------------------------
    def _resolve(self, tables, samples) -> list[np.ndarray]:
        """Column indices per block in the given tables; raises MissingDataError for absent channels."""
        lengths = {table.row_count for table in tables.values()}
        if len(lengths) != 1:
            raise ValueError("all techniques must have the same rows")
        missing: dict[int, dict[str, list[str]]] = {}
        indices = []
        for block in self.blocks:
            table = tables.get(block.technique)
            if table is None:
                for sample in samples:
                    missing.setdefault(int(sample), {})[block.technique] = list(block.channels)
                indices.append(None)
                continue
            lookup = {name: i for i, name in enumerate(table.channel_names)}
            columns = np.array([lookup.get(name, -1) for name in block.channels], dtype=np.int64)
            for sample in samples:
                absent = [name for name, c in zip(block.channels, columns) if c < 0 or not table.present[sample][c]]
                if absent:
                    missing.setdefault(int(sample), {})[block.technique] = absent
            indices.append(columns)
        if missing:
            raise MissingDataError(missing)
        return indices

    def _batches(self, tables, rows, columns):
        """Yields (positions, sample ids, data) with the log transform applied; data rows may contain NaN."""
        first = next(iter(tables.values()))
        rows = np.asarray(rows, dtype=np.int64)
        batch_size = max(1024, min(self.batch_size, 8_000_000 // max(self.dimension, 1)))
        for start in range(0, rows.size, batch_size):
            batch = rows[start:start + batch_size]
            parts = [tables[block.technique].rows(batch, cols) for block, cols in zip(self.blocks, columns)]
            data = np.hstack(parts) if len(parts) > 1 else parts[0]
            if self.log_transform:
                np.maximum(data, 0.0, out=data)  # NaN stays NaN
                np.log1p(data, out=data)
            yield np.arange(start, start + batch.size), first.sample_of_rows(batch), data

    def _normalize(self, data: np.ndarray, sample_ids: np.ndarray, statistics) -> np.ndarray:
        if self.normalization == "None":
            return data
        if self.scope == "training":
            offsets, scales = statistics
            offsets, scales = offsets[self.column_group], scales[self.column_group]
        else:
            table = np.array([statistics[s][0] if s in statistics else np.full(len(self.groups), np.nan) for s in range(int(sample_ids.max()) + 1)])
            scale_table = np.array([statistics[s][1] if s in statistics else np.ones(len(self.groups)) for s in range(int(sample_ids.max()) + 1)])
            offsets = table[sample_ids][:, self.column_group]
            scales = scale_table[sample_ids][:, self.column_group]
        weights = self.group_weights[self.column_group]
        return ((data - offsets) / scales * weights).astype(np.float32)

    def _statistics(self, tables, rows, columns):
        """Normalization statistics: one pair for the training scope, one per sample otherwise."""
        if self.normalization == "None":
            return None
        moments: dict[int, _Moments] = {}
        for _, sample_ids, data in self._batches(tables, rows, columns):
            complete = ~np.isnan(data).any(axis=1)
            keys = np.zeros_like(sample_ids) if self.scope == "training" else sample_ids
            for key in np.unique(keys[complete]):
                moments.setdefault(int(key), _Moments(self.dimension)).update(data[complete & (keys == key)])
        if not moments:
            raise ValueError("no complete pixels in the selected rows")
        statistics = {key: m.group_statistics(self.groups, self.normalization) for key, m in moments.items()}
        return statistics[0] if self.scope == "training" else statistics

    # --- fit / transform ---------------------------------------------------------------------
    def fit(self, tables: dict, rows) -> np.ndarray:
        """Fits on ``rows`` of the tables (dict technique -> CombinedTable). Returns their embedding."""
        rows = np.asarray(rows, dtype=np.int64)
        first = next(iter(tables.values()))
        samples = np.unique(first.sample_of_rows(rows))
        columns = self._resolve(tables, samples)
        self.training_samples = [int(s) for s in samples]
        self.statistics_ = self._statistics(tables, rows, columns)

        # Exact PCA from the streamed covariance matrix
        count, total = 0, np.zeros(self.dimension)
        cross = np.zeros((self.dimension, self.dimension))
        for _, sample_ids, data in self._batches(tables, rows, columns):
            data = self._normalize(data, sample_ids, self.statistics_)
            data = data[~np.isnan(data).any(axis=1)].astype(np.float64)
            count += len(data)
            total += data.sum(axis=0)
            cross += data.T @ data
        if count < 2:
            raise ValueError("fewer than two complete pixels in the training rows")
        self.training_count_ = count
        self.excluded_count_ = int(rows.size - count)
        self.mean_ = total / count
        covariance = (cross - count * np.outer(self.mean_, self.mean_)) / (count - 1)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        order = np.argsort(eigenvalues)[::-1]
        keep = min(self.dimension, max(2, self.analysis_components, self.umap_preprocessing))
        eigenvalues = np.clip(eigenvalues[order], 0, None)
        components = eigenvectors[:, order[:keep]].T
        signs = np.sign(components[np.arange(keep), np.argmax(np.abs(components), axis=1)])
        signs[signs == 0] = 1
        self.components_ = components * signs[:, None]
        self.explained_variance_ = eigenvalues[:keep]
        self.explained_variance_ratio_ = eigenvalues[:keep] / eigenvalues.sum() if eigenvalues.sum() > 0 else eigenvalues[:keep]

        self.umap_model_ = None
        if self.algorithm == "UMAP":
            self._fit_umap(tables, rows, columns)

        self.center_ = np.zeros(2)
        self.scale_ = 1.0
        self.fitted = True
        if self.algorithm == "UMAP":
            # Pixels UMAP was fitted on keep their fitted coordinates; the rest are transformed
            fit_rows, fit_embedding = self._umap_rows, self.umap_model_.embedding_
            in_fit = np.isin(rows, fit_rows)
            raw = np.full((rows.size, 2), np.nan, dtype=np.float32)
            raw[~in_fit] = self._embed(tables, rows[~in_fit], columns, self.statistics_, finalize=False)
            raw[in_fit] = fit_embedding[np.searchsorted(fit_rows, rows[in_fit])]
            del self._umap_rows
        else:
            raw = self._embed(tables, rows, columns, self.statistics_, finalize=False)
        valid = ~np.isnan(raw).any(axis=1)
        self.center_ = raw[valid].mean(axis=0).astype(np.float64)
        self.scale_ = float(np.max(np.abs(raw[valid] - self.center_)))
        if not self.scale_ > 0:
            self.scale_ = 1.0
        return ((raw - self.center_) / self.scale_).astype(np.float32)

    def _umap_input(self, data: np.ndarray) -> np.ndarray:
        if 0 < self.umap_preprocessing < self.dimension:
            return ((data - self.mean_) @ self.components_[:self.umap_preprocessing].T).astype(np.float32)
        return data

    def _fit_umap(self, tables, rows, columns) -> None:
        try:
            import umap
        except ImportError as error:
            raise ImportError("UMAP needs the 'umap-learn' package") from error
        rng = np.random.default_rng(self.random_state)
        size = min(self.umap_fit_size, rows.size)
        subsample = np.sort(rng.choice(rows, size=size, replace=False) if size < rows.size else rows)
        parts, used = [], []
        for positions, sample_ids, data in self._batches(tables, subsample, columns):
            data = self._normalize(data, sample_ids, self.statistics_)
            complete = ~np.isnan(data).any(axis=1)
            parts.append(self._umap_input(data[complete]))
            used.append(subsample[positions[complete]])
        training = np.vstack(parts)
        self.umap_model_ = umap.UMAP(n_components=2, **self.umap_parameters)
        self.umap_model_.fit(training)
        self.umap_fit_count_ = len(training)
        self._umap_rows = np.concatenate(used)  # sorted, because the subsample is sorted

    def _embed(self, tables, rows, columns, statistics, finalize: bool = True) -> np.ndarray:
        result = np.full((rows.size, 2), np.nan, dtype=np.float32)
        for positions, sample_ids, data in self._batches(tables, rows, columns):
            data = self._normalize(data, sample_ids, statistics)
            complete = ~np.isnan(data).any(axis=1)
            if not complete.any():
                continue
            data = data[complete]
            if self.algorithm == "PCA":
                coordinates = (data - self.mean_) @ self.components_[:2].T
            else:
                coordinates = self.umap_model_.transform(self._umap_input(data))
            if finalize:
                coordinates = (coordinates - self.center_) / self.scale_
            result[positions[complete]] = coordinates
        return result

    def _statistics_for(self, tables, rows, columns):
        return self.statistics_ if self.scope == "training" else self._statistics(tables, rows, columns)

    def transform(self, tables: dict, rows) -> np.ndarray:
        """Places ``rows`` (any samples) into the fitted embedding. Incomplete pixels get NaN."""
        self._require_fitted()
        rows = np.asarray(rows, dtype=np.int64)
        samples = np.unique(next(iter(tables.values())).sample_of_rows(rows))
        columns = self._resolve(tables, samples)
        return self._embed(tables, rows, columns, self._statistics_for(tables, rows, columns))

    def features(self, tables: dict, rows, components: int | None = None, residual: bool = True) -> np.ndarray:
        """Normalised pixels in the training data's principal component space, for nearest-neighbour analysis.

        Returns the leading ``components`` coordinates and, with ``residual``, one more column:
        the distance from the component space. Variation the training data does not have (for
        example an element enriched only in the projected sample) is invisible in the components
        but shows up in the residual, so it is needed for the out-of-distribution score.
        """
        self._require_fitted()
        rows = np.asarray(rows, dtype=np.int64)
        components = min(components or self.analysis_components, len(self.components_))
        basis = self.components_[:components]
        samples = np.unique(next(iter(tables.values())).sample_of_rows(rows))
        columns = self._resolve(tables, samples)
        statistics = self._statistics_for(tables, rows, columns)
        result = np.full((rows.size, components + int(residual)), np.nan, dtype=np.float32)
        for positions, sample_ids, data in self._batches(tables, rows, columns):
            data = self._normalize(data, sample_ids, statistics)
            complete = ~np.isnan(data).any(axis=1)
            centered = data[complete].astype(np.float64) - self.mean_
            projected = centered @ basis.T
            result[positions[complete], :components] = projected
            if residual:
                remainder = np.sum(centered ** 2, axis=1) - np.sum(projected ** 2, axis=1)
                result[positions[complete], components] = np.sqrt(np.clip(remainder, 0, None))
        return result

    # --- persistence ---------------------------------------------------------------------------
    def describe(self) -> dict:
        """Settings and provenance as plain JSON-compatible values."""
        return {
            "format": "mia-embedding-pipeline",
            "version": 1,
            "blocks": [{"technique": b.technique, "channels": list(b.channels), "weight": b.weight} for b in self.blocks],
            "algorithm": self.algorithm,
            "log_transform": self.log_transform,
            "normalization": self.normalization,
            "per_channel": self.per_channel,
            "scope": self.scope,
            "umap_preprocessing": self.umap_preprocessing,
            "umap_parameters": self.umap_parameters,
            "umap_fit_size": self.umap_fit_size,
            "training_samples": getattr(self, "training_samples", None),
            "training_count": getattr(self, "training_count_", None),
            "excluded_count": getattr(self, "excluded_count_", None),
        }

    def save(self, path) -> None:
        with open(path, "wb") as stream:
            pickle.dump(self, stream, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path) -> "EmbeddingPipeline":
        with open(path, "rb") as stream:
            pipeline = pickle.load(stream)
        if not isinstance(pipeline, EmbeddingPipeline):
            raise TypeError("file does not contain an EmbeddingPipeline")
        return pipeline

    def _require_fitted(self) -> None:
        if not self.fitted:
            raise RuntimeError("pipeline is not fitted")
