"""MIA's embedding pipeline: fit on training pixels, then place any other pixels (plan Phase 4).

MIA loads this file from its resources (``:/python/mia_embedding.py``) into a module named
``mia_embedding``; the C++ side only collects the inputs and calls the functions below. The steps
are those of MIA's original embedding creator:

1. Combine the selected channels (and features) of one or more techniques, one row per pixel.
2. Log transform (``log1p``, negative values clamped to zero).
3. Normalization (Z-score or Min-Max) per group: one group per technique's channels (or per
   channel), one per feature, each scaled by ``weight / sqrt(column count)`` with the weights
   summing to one. Statistics come from the training pixels ("training" scope) or from each
   sample's own pixels ("per_sample" scope).
4. PCA, UMAP (optionally on PCA components) or t-SNE.
5. Centre and scale the embedding so the training pixels fill [-1, 1].

Unlike the original, everything needed to place new pixels is kept in the returned model (a
plain dict, so it pickles without this module): channel names per technique, normalization
statistics, PCA, the UMAP model and the final centring and scaling. Data is read in batches, so
memory-mapped stores never have to fit in RAM, and pixels with a missing value (NaN or
infinite) in any used column are left out. A sample that lacks a column entirely stops the
computation with a list of what is missing.

``transfer_labels`` and ``ood_scores`` measure where projected pixels fall, in the normalised
space of the training pixels' leading principal components plus the distance from that space
(see ``prototypes/mia_multisample/projection.py``).
"""
from __future__ import annotations

import datetime
import json

import numpy as np

FORMAT = "mia-embedding-pipeline"
VERSION = 1
ALGORITHMS = ("PCA", "UMAP", "t-SNE")
NORMALIZATIONS = ("None", "Z-score", "Min-Max")
SCOPES = ("training", "per_sample")
ANALYSIS_COMPONENTS = 20            # principal components kept for label transfer and OOD scores
BATCH_VALUES = 8_000_000            # values read per batch (rows x columns): about 32 MB of float32
BATCH_MINIMUM_ROWS = 1024
UMAP_SEED = 42                      # subsample of the pixels UMAP is fitted on

# Replaced in tests; None means umap.UMAP and sklearn.manifold.TSNE
umap_factory = None
tsne_factory = None


class MissingDataError(ValueError):
    """Samples lack columns the embedding needs."""


def log(message: str) -> None:
    print(f"[Embedding] {message}", flush=True)


# ----- inputs ------------------------------------------------------------------------------------

class _Table:
    """The input blocks, read as one table with a row per pixel.

    ``inputs`` is a list of dicts: ``name`` (technique), ``kind`` ("channels" or "features"),
    ``weight``, ``column_names``, ``data`` and, for channels, ``columns``. Channel data is a 2-D
    array (pixels x channels) of which ``columns`` are used; feature data is a list of 1-D arrays.
    """

    def __init__(self, inputs):
        self.blocks = []
        self.element_count = None
        for block in inputs:
            kind = str(block["kind"])
            names = [str(name) for name in block["column_names"]]
            if kind == "channels":
                data = np.asarray(block["data"])
                columns = np.asarray(block["columns"], dtype=np.int64)
                if data.ndim != 2 or columns.size != len(names):
                    raise ValueError(f"bad channel input for {block['name']}")
                if columns.size and (columns.min() < 0 or columns.max() >= data.shape[1]):
                    raise ValueError(f"channel index out of range for {block['name']}")
                count = data.shape[0]
                source = (data, columns)
            elif kind == "features":
                arrays = [np.asarray(array).reshape(-1) for array in block["data"]]
                if len(arrays) != len(names):
                    raise ValueError(f"bad feature input for {block['name']}")
                count = arrays[0].shape[0] if arrays else 0
                if any(array.shape[0] != count for array in arrays):
                    raise ValueError(f"features of {block['name']} differ in length")
                columns = np.arange(len(arrays))
                source = arrays
            else:
                raise ValueError(f"unknown input kind: {kind}")
            if not names:
                continue
            if self.element_count is None:
                self.element_count = count
            elif count != self.element_count:
                raise ValueError("all inputs must have the same pixels")
            self.blocks.append({"name": str(block["name"]), "kind": kind, "weight": float(block["weight"]),
                                "columns": [int(c) for c in columns], "column_names": names, "source": source})
        if not self.blocks:
            raise ValueError("select at least one channel or feature")
        self.dimension = sum(len(block["column_names"]) for block in self.blocks)
        self.column_labels = [f"{block['name']}: {name}" for block in self.blocks for name in block["column_names"]]

    def describe(self) -> list[dict]:
        return [{key: block[key] for key in ("name", "kind", "weight", "columns", "column_names")} for block in self.blocks]

    def read(self, rows: np.ndarray) -> np.ndarray:
        """float32 (rows, dimension); missing values stay NaN."""
        parts = []
        for block in self.blocks:
            if block["kind"] == "channels":
                data, columns = block["source"]
                parts.append(np.asarray(data[np.ix_(rows, columns)], dtype=np.float32))
            else:
                parts.append(np.column_stack([np.asarray(array[rows], dtype=np.float32) for array in block["source"]]))
        return parts[0] if len(parts) == 1 else np.hstack(parts)


class _Samples:
    """Sample of each pixel: ``element_samples`` holds sample index + 1 per pixel (0 for the gaps
    between samples), as MIA's SampleLayout; without it every pixel belongs to sample 0."""

    def __init__(self, element_samples=None, sample_ids=None, sample_names=None, element_count=None):
        self.element_samples = None
        if element_samples is not None:
            element_samples = np.asarray(element_samples).reshape(-1)
            if element_count is None or element_samples.shape[0] == element_count:
                self.element_samples = element_samples
        self.ids = np.asarray(list(sample_ids) if sample_ids is not None and len(sample_ids) else [0], dtype=np.int64)
        names = list(sample_names) if sample_names is not None else []
        self.names = {int(identifier): (str(names[i]) if i < len(names) else f"sample {int(identifier)}")
                      for i, identifier in enumerate(self.ids)}

    def keys(self, rows: np.ndarray) -> np.ndarray:
        """Sample id per row, -1 in the gaps."""
        if self.element_samples is None:
            return np.full(rows.size, int(self.ids[0]) if self.ids.size else 0, dtype=np.int64)
        index = self.element_samples[rows].astype(np.int64) - 1
        valid = (index >= 0) & (index < self.ids.size)
        return np.where(valid, self.ids[np.clip(index, 0, max(self.ids.size - 1, 0))], -1)

    def name(self, key: int) -> str:
        return self.names.get(int(key), f"sample {int(key)}")


def _rows(rows) -> np.ndarray:
    if rows is None:
        return np.zeros(0, dtype=np.int64)
    rows = np.asarray(rows).reshape(-1).astype(np.int64)
    return np.unique(rows)          # sorted, so memory-mapped data is read front to back


def _batches(rows: np.ndarray, dimension: int):
    size = max(BATCH_MINIMUM_ROWS, BATCH_VALUES // max(dimension, 1))
    for start in range(0, rows.size, size):
        yield start, rows[start:start + size]


def _read(table: _Table, rows: np.ndarray, log_transform: bool) -> np.ndarray:
    data = table.read(rows)
    if log_transform:
        np.maximum(data, 0.0, out=data)     # negative values clamped to zero; NaN stays NaN
        np.log1p(data, out=data)
    return data


def select_rows(element_count, segmentation=None, segment_number=-1, element_samples=None, samples=None) -> np.ndarray:
    """Pixel indices (sorted, uint32) in the given samples (sample indices; None for all pixels)
    and in the given segment (-1 for all segments, unassigned pixels included)."""
    mask = np.ones(int(element_count), dtype=bool)
    if segmentation is not None and segment_number is not None and int(segment_number) >= 0:
        mask &= np.asarray(segmentation).reshape(-1) == int(segment_number)
    if samples is not None and element_samples is not None:
        element_samples = np.asarray(element_samples).reshape(-1)
        allowed = np.zeros(int(element_samples.max(initial=0)) + 2, dtype=bool)
        indices = np.asarray(list(samples), dtype=np.int64) + 1
        allowed[indices[indices < allowed.size]] = True
        mask &= allowed[element_samples]
    return np.flatnonzero(mask).astype(np.uint32)


# ----- normalization -----------------------------------------------------------------------------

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


def _groups(blocks: list[dict], per_channel: bool):
    """Normalization groups (column lists) and their weights, as MIA's original creator."""
    total = float(sum(block["weight"] for block in blocks))
    if not total > 0:
        raise ValueError("the weights must add up to more than zero")
    groups, weights, start = [], [], 0
    for block in blocks:
        size = len(block["column_names"])
        weight = block["weight"] / total / np.sqrt(size)
        if block["kind"] == "channels" and not per_channel:
            groups.append(list(range(start, start + size)))
            weights.append(weight)
        else:
            groups += [[start + i] for i in range(size)]
            weights += [weight] * size
        start += size
    column_group = np.empty(start, dtype=np.int64)
    for group, columns in enumerate(groups):
        column_group[columns] = group
    return groups, np.asarray(weights, dtype=np.float64), column_group


def _group_statistics(moments: _Moments, groups, normalization: str) -> dict:
    """Offset and scale per group, over all values of the group (as the original ``np.mean(group)``)."""
    offsets, scales = np.zeros(len(groups)), np.ones(len(groups))
    for group, columns in enumerate(groups):
        columns = np.asarray(columns)
        if normalization == "Z-score":
            mean = moments.mean[columns].mean()
            m2 = moments.m2[columns].sum() + moments.count * ((moments.mean[columns] - mean) ** 2).sum()
            offsets[group] = mean
            scales[group] = np.sqrt(m2 / (moments.count * len(columns)))
        elif normalization == "Min-Max":
            offsets[group] = moments.minimum[columns].min()
            scales[group] = moments.maximum[columns].max() - offsets[group]
    scales[~(scales > 0)] = 1.0     # constant groups are only shifted
    return {"offsets": offsets, "scales": scales}


def _normalize(model: dict, data: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """float64 copy of complete rows, normalised and weighted."""
    result = data.astype(np.float64)
    if model["normalization"] == "None":
        return result
    column_group = model["column_group"]
    if model["scope"] == "training":
        statistics = model["statistics"]
        result -= statistics["offsets"][column_group]
        result /= statistics["scales"][column_group]
    else:
        for key in np.unique(keys):
            statistics = model["sample_statistics"].get(int(key))
            if statistics is None:
                raise ValueError(f"no normalization statistics for sample {int(key)}")
            rows = keys == key
            result[rows] = (result[rows] - statistics["offsets"][column_group]) / statistics["scales"][column_group]
    result *= model["group_weights"][column_group]
    return result


def _scan(table: _Table, rows, keys, moment_keys, log_transform: bool):
    """One pass over ``rows``: which rows are complete, how many values each sample has per
    column, and the moments of the complete rows per ``moment_keys`` (-1: not counted)."""
    complete = np.zeros(rows.size, dtype=bool)
    present: dict[int, np.ndarray] = {}
    moments: dict[int, _Moments] = {}
    for start, batch in _batches(rows, table.dimension):
        data = _read(table, batch, log_transform)
        finite = np.isfinite(data)
        batch_complete = finite.all(axis=1)
        complete[start:start + batch.size] = batch_complete
        batch_keys = keys[start:start + batch.size]
        for key in np.unique(batch_keys):
            if key < 0:
                continue
            counts = finite[batch_keys == key].sum(axis=0)
            present[int(key)] = present.get(int(key), 0) + counts
        batch_moment_keys = moment_keys[start:start + batch.size]
        for key in np.unique(batch_moment_keys[batch_complete]):
            if key < 0:
                continue
            moments.setdefault(int(key), _Moments(table.dimension)).update(data[batch_complete & (batch_moment_keys == key)])
    return complete, present, moments


def _check_present(present: dict, samples: _Samples, table: _Table) -> None:
    problems = []
    for key in sorted(present):
        absent = np.flatnonzero(np.asarray(present[key]) == 0)
        if absent.size == 0:
            continue
        labels = [table.column_labels[column] for column in absent]
        shown = ", ".join(labels[:8]) + (f" and {len(labels) - 8} more" if len(labels) > 8 else "")
        problems.append(f"Sample '{samples.name(key)}' has no values for {shown}.")
    if problems:
        raise MissingDataError("\n".join(problems) + "\nChoose other channels or leave these samples out.")


def _moment_keys(model: dict, keys: np.ndarray, contributes: np.ndarray) -> np.ndarray:
    """Which statistics each row adds to: 0 for the training statistics, its sample id for
    per-sample statistics, -1 for none."""
    if model["normalization"] == "None":
        return np.full(keys.size, -1, dtype=np.int64)
    if model["scope"] == "training":
        return np.where(contributes, 0, -1)
    return np.where(contributes, keys, -1)


# ----- model -------------------------------------------------------------------------------------

def _validate_settings(settings: dict) -> dict:
    settings = dict(settings)
    defaults = {"algorithm": "PCA", "log_transform": False, "normalization": "Z-score", "per_channel": False,
                "scope": "training", "pca_random_state": 42, "umap_preprocessing": 0, "umap_neighbors": 15,
                "umap_minimum_distance": 0.1, "umap_metric": "euclidean", "umap_initialization": "spectral",
                "umap_random_state": 42, "umap_subsampling": 1.0, "umap_fit_maximum": 0,
                "tsne_perplexity": 30.0, "tsne_random_state": 42}
    for key, value in defaults.items():
        settings.setdefault(key, value)
    if settings["algorithm"] not in ALGORITHMS:
        raise ValueError(f"unknown algorithm: {settings['algorithm']}")
    if settings["normalization"] not in NORMALIZATIONS:
        raise ValueError(f"unknown normalization: {settings['normalization']}")
    if settings["scope"] not in SCOPES:
        raise ValueError(f"unknown normalization scope: {settings['scope']}")
    return settings


def _new_model(table: _Table, settings: dict) -> dict:
    groups, group_weights, column_group = _groups(table.blocks, bool(settings["per_channel"]))
    return {
        "format": FORMAT,
        "version": VERSION,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "blocks": table.describe(),
        "algorithm": settings["algorithm"],
        "log_transform": bool(settings["log_transform"]),
        "normalization": settings["normalization"],
        "per_channel": bool(settings["per_channel"]),
        "scope": settings["scope"],
        "groups": groups,
        "group_weights": group_weights,
        "column_group": column_group,
        "statistics": None,
        "sample_statistics": {},
        "mean": None,
        "components": None,
        "explained_variance": None,
        "explained_variance_ratio": None,
        "umap_model": None,
        "umap_fit_elements": None,
        "center": np.zeros(2),
        "scale": 1.0,
        "settings": settings,
        "training": {},
        "projections": [],
    }


def is_pipeline(model) -> bool:
    return isinstance(model, dict) and model.get("format") == FORMAT


def can_project(model) -> bool:
    return is_pipeline(model) and model.get("algorithm") in ("PCA", "UMAP") and model.get("components") is not None


def _check_model(model) -> None:
    if not is_pipeline(model):
        raise ValueError("This embedding was made by an older MIA and cannot place new pixels. Create it again.")
    if model.get("version", 0) > VERSION:
        raise ValueError("This embedding was made by a newer MIA.")
    if not can_project(model):
        raise ValueError(f"A {model.get('algorithm')} embedding cannot place new pixels.")


def _check_blocks(model: dict, table: _Table) -> None:
    expected = [(block["kind"], list(block["column_names"])) for block in model["blocks"]]
    given = [(block["kind"], list(block["column_names"])) for block in table.blocks]
    if expected != given:
        raise ValueError("The inputs do not match the channels and features the embedding was made from.")


def _fit_pca(model: dict, table: _Table, rows, keys) -> None:
    """Exact PCA from the covariance matrix, accumulated batch by batch (shifted for accuracy)."""
    dimension = table.dimension
    shift, count = None, 0
    total = np.zeros(dimension)
    cross = np.zeros((dimension, dimension))
    for start, batch in _batches(rows, dimension):
        data = _normalize(model, _read(table, batch, model["log_transform"]), keys[start:start + batch.size])
        if shift is None:
            shift = data.mean(axis=0)
        data -= shift
        count += len(data)
        total += data.sum(axis=0)
        cross += data.T @ data
    mean_shifted = total / count
    covariance = (cross - count * np.outer(mean_shifted, mean_shifted)) / max(count - 1, 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.clip(eigenvalues[order], 0.0, None)
    keep = min(dimension, max(2, ANALYSIS_COMPONENTS, int(model["settings"]["umap_preprocessing"])))
    components = eigenvectors[:, order[:keep]].T
    # Sign: the largest loading of each component is positive (as scikit-learn's PCA)
    signs = np.sign(components[np.arange(keep), np.argmax(np.abs(components), axis=1)])
    signs[signs == 0] = 1.0
    model["mean"] = shift + mean_shifted
    model["components"] = components * signs[:, None]
    model["explained_variance"] = eigenvalues[:keep]
    variance_total = eigenvalues.sum()
    model["explained_variance_ratio"] = eigenvalues[:keep] / variance_total if variance_total > 0 else np.zeros(keep)


def _umap_input(model: dict, data: np.ndarray) -> np.ndarray:
    components = int(model["settings"]["umap_preprocessing"])
    if 0 < components < data.shape[1]:
        return ((data - model["mean"]) @ model["components"][:components].T).astype(np.float32)
    return data.astype(np.float32)


def _make_umap(settings: dict):
    factory = umap_factory
    if factory is None:
        import umap
        factory = umap.UMAP
    random_state = settings["umap_random_state"]
    return factory(n_components=2, n_neighbors=int(settings["umap_neighbors"]),
                   min_dist=float(settings["umap_minimum_distance"]), metric=str(settings["umap_metric"]),
                   init=str(settings["umap_initialization"]), random_state=random_state,
                   n_jobs=1 if random_state is not None else -1, verbose=True)


def _fit_umap(model: dict, table: _Table, rows, keys) -> None:
    settings = model["settings"]
    count = rows.size
    size = count
    if float(settings["umap_subsampling"]) < 1.0:
        size = int(round(float(settings["umap_subsampling"]) * count))
    if int(settings["umap_fit_maximum"]) > 0:
        size = min(size, int(settings["umap_fit_maximum"]))
    size = max(min(size, count), min(count, int(settings["umap_neighbors"]) + 1))
    if size <= int(settings["umap_neighbors"]):
        raise ValueError(f"UMAP needs more than {settings['umap_neighbors']} pixels (neighbours) to fit on")
    if size < count:
        chosen = np.sort(np.random.default_rng(UMAP_SEED).choice(count, size=size, replace=False))
    else:
        chosen = np.arange(count)
    parts = []
    for start, batch in _batches(rows[chosen], table.dimension):
        batch_keys = keys[chosen[start:start + batch.size]]
        parts.append(_umap_input(model, _normalize(model, _read(table, batch, model["log_transform"]), batch_keys)))
    training = np.vstack(parts)
    log(f"Fitting UMAP on {size:,} of {count:,} training pixels, {training.shape[1]} dimensions")
    umap_model = _make_umap(settings)
    umap_model.fit(training)
    model["umap_model"] = umap_model
    model["umap_fit_elements"] = rows[chosen].astype(np.uint32)


def _embed(model: dict, table: _Table, rows, keys) -> np.ndarray:
    """Raw 2-D coordinates (before centring and scaling) of complete rows."""
    result = np.empty((rows.size, 2), dtype=np.float64)
    for start, batch in _batches(rows, table.dimension):
        data = _normalize(model, _read(table, batch, model["log_transform"]), keys[start:start + batch.size])
        if model["algorithm"] == "PCA":
            coordinates = (data - model["mean"]) @ model["components"][:2].T
        else:
            coordinates = model["umap_model"].transform(_umap_input(model, data))
        result[start:start + batch.size] = coordinates
    return result


def _embed_training(model: dict, table: _Table, rows, keys) -> np.ndarray:
    if model["algorithm"] != "UMAP":
        return _embed(model, table, rows, keys)
    # Pixels UMAP was fitted on keep their fitted coordinates; the others are transformed
    fitted = model["umap_fit_elements"].astype(np.int64)
    in_fit = np.isin(rows, fitted)
    result = np.empty((rows.size, 2), dtype=np.float64)
    result[in_fit] = np.asarray(model["umap_model"].embedding_)[np.searchsorted(fitted, rows[in_fit])]
    if not in_fit.all():
        log(f"Placing the other {int((~in_fit).sum()):,} training pixels")
        result[~in_fit] = _embed(model, table, rows[~in_fit], keys[~in_fit])
    return result


def _tsne(model: dict, table: _Table, rows, keys) -> np.ndarray:
    settings = model["settings"]
    parts = [_normalize(model, _read(table, batch, model["log_transform"]), keys[start:start + batch.size]).astype(np.float32)
             for start, batch in _batches(rows, table.dimension)]
    factory = tsne_factory
    if factory is None:
        from sklearn.manifold import TSNE
        factory = TSNE
    tsne = factory(n_components=2, perplexity=float(settings["tsne_perplexity"]),
                   random_state=settings["tsne_random_state"], verbose=2)
    return np.asarray(tsne.fit_transform(np.vstack(parts)), dtype=np.float64)


def _count_by_sample(keys: np.ndarray, samples: _Samples) -> dict[str, int]:
    values, counts = np.unique(keys[keys >= 0], return_counts=True)
    return {samples.name(value): int(count) for value, count in zip(values, counts)}


def _projection_record(samples: _Samples, keys, complete) -> dict:
    return {"pixels": _count_by_sample(keys[complete], samples),
            "left_out": _count_by_sample(keys[~complete], samples)}


def _summary_line(verb: str, record: dict) -> str:
    parts = []
    for name, count in record["pixels"].items():
        left_out = record["left_out"].get(name, 0)
        parts.append(f"{count:,} pixels of {name}" + (f" ({left_out:,} left out: missing values)" if left_out else ""))
    for name, left_out in record["left_out"].items():
        if name not in record["pixels"]:
            parts.append(f"no pixels of {name} ({left_out:,} left out: missing values)")
    return f"{verb} " + ("; ".join(parts) if parts else "no pixels")


def create(inputs, settings, training_rows, projection_rows=None, element_samples=None, sample_ids=None,
           sample_names=None) -> dict:
    """Fits the embedding on ``training_rows`` and places ``projection_rows`` into it.

    Returns a dict: ``indices`` (sorted pixel indices, uint32), ``coordinates`` (float32, n x 2),
    ``layers`` (uint8: 0 training, 1 projected), ``model`` (for ``project`` and friends),
    ``description`` (JSON text) and ``summary`` (one line per layer).
    """
    settings = _validate_settings(settings)
    table = _Table(inputs)
    samples = _Samples(element_samples, sample_ids, sample_names, table.element_count)
    training_rows = _rows(training_rows)
    projection_rows = np.setdiff1d(_rows(projection_rows), training_rows, assume_unique=True)
    if training_rows.size == 0:
        raise ValueError("No training pixels: check the samples and the filter")
    if settings["algorithm"] == "t-SNE" and projection_rows.size:
        raise ValueError("t-SNE cannot place new pixels. Use PCA or UMAP to project samples.")

    model = _new_model(table, settings)
    training_keys, projection_keys = samples.keys(training_rows), samples.keys(projection_rows)
    log(f"{table.dimension} columns, {training_rows.size:,} training pixels, {projection_rows.size:,} pixels to project")

    # Pass 1: completeness, values present per sample, normalization statistics
    trained_samples = np.unique(training_keys)
    projection_contributes = ~np.isin(projection_keys, trained_samples) if settings["scope"] == "per_sample" else np.zeros(projection_rows.size, bool)
    rows = np.concatenate([training_rows, projection_rows])
    keys = np.concatenate([training_keys, projection_keys])
    moment_keys = _moment_keys(model, keys, np.concatenate([np.ones(training_rows.size, bool), projection_contributes]))
    complete, present, moments = _scan(table, rows, keys, moment_keys, model["log_transform"])
    _check_present(present, samples, table)
    training_complete, projection_complete = complete[:training_rows.size], complete[training_rows.size:]
    fit_rows, fit_keys = training_rows[training_complete], training_keys[training_complete]
    if fit_rows.size < 2:
        raise ValueError("Fewer than two training pixels without missing values")
    if model["normalization"] != "None":
        if model["scope"] == "training":
            model["statistics"] = _group_statistics(moments[0], model["groups"], model["normalization"])
        else:
            model["sample_statistics"] = {key: {"name": samples.name(key), **_group_statistics(value, model["groups"], model["normalization"])}
                                          for key, value in moments.items()}
    model["training"] = {**_projection_record(samples, training_keys, training_complete),
                         "fit_pixels": int(fit_rows.size)}

    # Pass 2 (and 3 for UMAP): fit
    if settings["algorithm"] == "t-SNE":
        log(f"Running t-SNE on {fit_rows.size:,} pixels")
        raw_training = _tsne(model, table, fit_rows, fit_keys)
    else:
        if table.dimension < 2 and settings["algorithm"] == "PCA":
            raise ValueError("PCA needs at least two channels or features")
        log("Computing principal components")
        _fit_pca(model, table, fit_rows, fit_keys)
        log("Explained variance: " + ", ".join(f"{value:.3f}" for value in model["explained_variance_ratio"][:5]))
        if settings["algorithm"] == "UMAP":
            _fit_umap(model, table, fit_rows, fit_keys)
        raw_training = _embed_training(model, table, fit_rows, fit_keys)

    # Centre and scale so the training pixels fill [-1, 1]
    model["center"] = raw_training.mean(axis=0)
    scale = float(np.max(np.abs(raw_training - model["center"])))
    model["scale"] = scale if scale > 0 else 1.0

    # Pass 4: projected pixels
    projected_rows, projected_keys = projection_rows[projection_complete], projection_keys[projection_complete]
    raw_projected = np.empty((0, 2))
    if projected_rows.size:
        log(f"Placing {projected_rows.size:,} projected pixels")
        raw_projected = _embed(model, table, projected_rows, projected_keys)
    if projection_rows.size:
        model["projections"].append(_projection_record(samples, projection_keys, projection_complete))

    indices = np.concatenate([fit_rows, projected_rows])
    coordinates = (np.vstack([raw_training, raw_projected]) - model["center"]) / model["scale"]
    layers = np.concatenate([np.zeros(fit_rows.size, np.uint8), np.ones(projected_rows.size, np.uint8)])
    order = np.argsort(indices, kind="stable")
    summary = [_summary_line("Trained on", model["training"])]
    if model["projections"]:
        summary.append(_summary_line("Projected", model["projections"][-1]))
    for line in summary:
        log(line)
    return {"indices": indices[order].astype(np.uint32),
            "coordinates": np.ascontiguousarray(coordinates[order], dtype=np.float32),
            "layers": layers[order],
            "model": model,
            "description": describe(model),
            "summary": "\n".join(summary)}


def project(model, inputs, rows, element_samples=None, sample_ids=None, sample_names=None) -> dict:
    """Places ``rows`` into a fitted embedding. Rows with missing values are left out.

    Returns ``indices``, ``coordinates`` and ``summary``. With per-sample normalization, the
    statistics of samples new to the model are computed from ``rows`` and added to the model.
    """
    _check_model(model)
    table = _Table(inputs)
    _check_blocks(model, table)
    samples = _Samples(element_samples, sample_ids, sample_names, table.element_count)
    rows = _rows(rows)
    keys = samples.keys(rows)
    known = np.asarray(list(model["sample_statistics"].keys()), dtype=np.int64)
    contributes = (~np.isin(keys, known)) if model["scope"] == "per_sample" else np.zeros(rows.size, bool)
    complete, present, moments = _scan(table, rows, keys, _moment_keys(model, keys, contributes), model["log_transform"])
    _check_present(present, samples, table)
    if model["scope"] == "per_sample" and model["normalization"] != "None":
        for key, value in moments.items():
            model["sample_statistics"][key] = {"name": samples.name(key), **_group_statistics(value, model["groups"], model["normalization"])}
    placed_rows, placed_keys = rows[complete], keys[complete]
    log(f"Placing {placed_rows.size:,} pixels")
    raw = _embed(model, table, placed_rows, placed_keys) if placed_rows.size else np.empty((0, 2))
    record = _projection_record(samples, keys, complete)
    if placed_rows.size:    # nothing to record if the embedding stays as it is
        model["projections"].append(record)
    summary = _summary_line("Projected", record)
    log(summary)
    return {"indices": placed_rows.astype(np.uint32),
            "coordinates": np.ascontiguousarray((raw - model["center"]) / model["scale"], dtype=np.float32),
            "summary": summary}


# ----- where projected pixels fall ---------------------------------------------------------------

def _features(model: dict, table: _Table, rows, keys, components: int) -> np.ndarray:
    """Normalised pixels in the training pixels' principal component space plus the distance
    from that space (NaN rows for incomplete pixels). Variation the training pixels lack shows
    up only in the distance, which is why it is kept."""
    basis = model["components"][:components]
    result = np.full((rows.size, basis.shape[0] + 1), np.nan, dtype=np.float32)
    for start, batch in _batches(rows, table.dimension):
        data = _read(table, batch, model["log_transform"])
        complete = np.isfinite(data).all(axis=1)
        centered = _normalize(model, data[complete], keys[start:start + batch.size][complete]) - model["mean"]
        projected = centered @ basis.T
        remainder = np.sum(centered ** 2, axis=1) - np.sum(projected ** 2, axis=1)
        positions = start + np.flatnonzero(complete)
        result[positions, :basis.shape[0]] = projected
        result[positions, basis.shape[0]] = np.sqrt(np.clip(remainder, 0.0, None))
    return result


def _subsample(rows: np.ndarray, size: int, rng) -> np.ndarray:
    if size <= 0 or rows.size <= size:
        return rows
    return np.sort(rng.choice(rows, size=size, replace=False))


def _prepare(model, inputs, element_samples, sample_ids, sample_names):
    _check_model(model)
    table = _Table(inputs)
    _check_blocks(model, table)
    return table, _Samples(element_samples, sample_ids, sample_names, table.element_count)


def transfer_labels(model, inputs, training_rows, training_labels, query_rows, element_samples=None, sample_ids=None,
                    sample_names=None, k=15, max_training=300_000, components=ANALYSIS_COMPONENTS, random_state=0,
                    batch_size=100_000) -> dict:
    """Majority label of the k nearest training pixels, for each query pixel.

    ``training_labels`` holds a label per training row (segment numbers; 0, unassigned, is a
    label too). Returns ``labels`` (int64, -1 for query pixels with missing values),
    ``agreement`` (fraction of the k neighbours that voted for the label) and ``fractions``:
    per sample, the fraction of its labelled query pixels per label.
    """
    from scipy.spatial import cKDTree
    table, samples = _prepare(model, inputs, element_samples, sample_ids, sample_names)
    rng = np.random.default_rng(random_state)
    training_rows = np.asarray(training_rows).reshape(-1).astype(np.int64)
    training_labels = np.asarray(training_labels).reshape(-1).astype(np.int64)
    order = np.argsort(training_rows, kind="stable")
    training_rows, training_labels = training_rows[order], training_labels[order]
    chosen = _subsample(np.arange(training_rows.size), max_training, rng)
    rows, labels = training_rows[chosen], training_labels[chosen]
    log(f"Label transfer: {rows.size:,} training pixels, k = {k}")
    features = _features(model, table, rows, samples.keys(rows), components)
    valid = np.isfinite(features).all(axis=1)
    features, labels = features[valid], labels[valid]
    if features.shape[0] == 0:
        raise ValueError("No training pixels to transfer labels from")
    k = int(max(1, min(k, features.shape[0])))
    tree = cKDTree(features)
    label_values, label_codes = np.unique(labels, return_inverse=True)

    query_rows = np.asarray(query_rows).reshape(-1).astype(np.int64)
    query_keys = samples.keys(query_rows)
    result = np.full(query_rows.size, -1, dtype=np.int64)
    agreement = np.full(query_rows.size, np.nan, dtype=np.float32)
    for start in range(0, query_rows.size, batch_size):
        batch = query_rows[start:start + batch_size]
        query = _features(model, table, batch, query_keys[start:start + batch.size], components)
        complete = np.flatnonzero(np.isfinite(query).all(axis=1))
        if complete.size == 0:
            continue
        _, neighbours = tree.query(query[complete], k=k, workers=-1)
        neighbours = np.asarray(neighbours).reshape(complete.size, k)
        votes = np.zeros((complete.size, label_values.size), dtype=np.int32)
        np.add.at(votes, (np.repeat(np.arange(complete.size), k), label_codes[neighbours].ravel()), 1)
        winner = votes.argmax(axis=1)
        result[start + complete] = label_values[winner]
        agreement[start + complete] = votes[np.arange(complete.size), winner] / k

    fractions = {}
    for key in np.unique(query_keys[result >= 0]):
        sample_labels = result[(query_keys == key) & (result >= 0)]
        values, counts = np.unique(sample_labels, return_counts=True)
        fractions[samples.name(key)] = {int(value): float(count) / sample_labels.size for value, count in zip(values, counts)}
    return {"labels": result, "agreement": agreement, "fractions": fractions}


def ood_scores(model, inputs, rows, training_rows, element_samples=None, sample_ids=None, sample_names=None, k=10,
               max_training=300_000, reference_size=20_000, components=ANALYSIS_COMPONENTS, random_state=0,
               batch_size=100_000) -> dict:
    """Out-of-distribution score of ``rows``: mean distance to the k nearest training pixels,
    divided by the typical (median) such distance among training pixels. About 1 means "like
    the training pixels"; much more means "unlike any of them". Training pixels in the search
    tree are scored against the others (leave one out).

    Returns ``scores`` (float32 per row, NaN for missing values), ``threshold`` (99th percentile
    of the training pixels' scores) and ``typical`` (the distance a score of 1 stands for).
    """
    from scipy.spatial import cKDTree
    table, samples = _prepare(model, inputs, element_samples, sample_ids, sample_names)
    rng = np.random.default_rng(random_state)
    tree_rows = _subsample(_rows(training_rows), max_training, rng)
    features = _features(model, table, tree_rows, samples.keys(tree_rows), components)
    valid = np.isfinite(features).all(axis=1)
    tree_rows, features = tree_rows[valid], features[valid]
    if tree_rows.size < 2:
        raise ValueError("Too few training pixels for out-of-distribution scores")
    k = int(max(1, min(k, tree_rows.size - 1)))
    tree = cKDTree(features)
    log(f"Out-of-distribution scores: {tree_rows.size:,} training pixels, k = {k}")

    def mean_distances(query, query_rows):
        distances, neighbours = tree.query(query, k=k + 1, workers=-1)
        distances = np.asarray(distances).reshape(len(query), k + 1)
        neighbours = np.asarray(neighbours).reshape(len(query), k + 1)
        position = np.searchsorted(tree_rows, query_rows)
        inside = (position < tree_rows.size) & (tree_rows[np.minimum(position, tree_rows.size - 1)] == query_rows)
        own = np.where(inside, position, -1)
        is_self = neighbours == own[:, None]
        drop = np.where(is_self.any(axis=1), is_self.argmax(axis=1), k)     # itself, else the farthest
        keep = np.ones_like(distances, dtype=bool)
        keep[np.arange(len(query)), drop] = False
        return distances[keep].reshape(len(query), k).mean(axis=1)

    reference_positions = _subsample(np.arange(tree_rows.size), reference_size, rng)
    reference = mean_distances(features[reference_positions], tree_rows[reference_positions])
    typical = float(np.median(reference))
    if not typical > 0:
        typical = 1.0
    threshold = float(np.percentile(reference / typical, 99))

    rows = np.asarray(rows).reshape(-1).astype(np.int64)
    keys = samples.keys(rows)
    scores = np.full(rows.size, np.nan, dtype=np.float32)
    for start in range(0, rows.size, batch_size):
        batch = rows[start:start + batch_size]
        query = _features(model, table, batch, keys[start:start + batch.size], components)
        complete = np.flatnonzero(np.isfinite(query).all(axis=1))
        if complete.size:
            scores[start + complete] = mean_distances(query[complete], batch[complete]) / typical
    return {"scores": scores, "threshold": threshold, "typical": typical}


# ----- description -------------------------------------------------------------------------------

def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_plain(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def describe(model) -> str:
    """Settings and provenance of a model as JSON text (no arrays, no fitted models)."""
    if not is_pipeline(model):
        return json.dumps({"format": "embedding made by an older MIA (no settings recorded)"})
    summary = {key: model[key] for key in ("format", "version", "created", "algorithm", "log_transform", "normalization",
                                           "per_channel", "scope", "settings", "training", "projections")}
    summary["blocks"] = [{key: block[key] for key in ("name", "kind", "weight", "column_names")} for block in model["blocks"]]
    if model.get("explained_variance_ratio") is not None:
        summary["explained_variance_ratio"] = [round(float(value), 6) for value in model["explained_variance_ratio"][:10]]
    summary["normalization_samples"] = sorted(statistics["name"] for statistics in model["sample_statistics"].values())
    return json.dumps(_plain(summary), indent=1)


def umap_graph(model):
    """(UMAP model, pixel indices it was fitted on) for Leiden clustering, or None."""
    if is_pipeline(model) and model.get("umap_model") is not None:
        return model["umap_model"], np.asarray(model["umap_fit_elements"])
    return None
