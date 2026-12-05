"""Where does sample A sit in sample B's embedding? (plan Phase 4, step 5)

Both measures work in the pipeline's normalised feature space (``EmbeddingPipeline.features``),
not in the 2-D embedding: UMAP places every new point somewhere, even when it resembles nothing
in the training data, so distances in the embedding cannot tell "similar" from "unknown".

- ``label_transfer``: each query pixel gets the majority segment of its k nearest training pixels.
- ``ood_score``: distance to the k nearest training pixels, relative to the typical distance
  between training pixels. About 1 means "like the training data"; much larger means "unlike
  anything in the training data".
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def _valid(features: np.ndarray) -> np.ndarray:
    return ~np.isnan(features).any(axis=1)


def _subsample(count: int, size: int | None, rng: np.random.Generator) -> np.ndarray:
    if size is None or count <= size:
        return np.arange(count)
    return np.sort(rng.choice(count, size=size, replace=False))


def label_transfer(training_features: np.ndarray, training_labels: np.ndarray, query_features: np.ndarray,
                   k: int = 15, max_training: int | None = 300_000, random_state: int = 0, batch_size: int = 100_000):
    """Majority vote of the k nearest training pixels.

    Returns ``(labels, agreement)``: the transferred label per query pixel (-1 where the query has
    missing values) and the fraction of the k neighbours that voted for it.
    """
    rng = np.random.default_rng(random_state)
    training_labels = np.asarray(training_labels)
    valid = _valid(training_features) & (training_labels >= 0)
    features, labels = training_features[valid], training_labels[valid]
    keep = _subsample(len(features), max_training, rng)
    features, labels = features[keep], labels[keep]
    k = min(k, len(features))
    tree = cKDTree(features)
    label_values, label_codes = np.unique(labels, return_inverse=True)

    result = np.full(len(query_features), -1, dtype=np.int64)
    agreement = np.full(len(query_features), np.nan, dtype=np.float32)
    query_valid = np.flatnonzero(_valid(query_features))
    for start in range(0, query_valid.size, batch_size):
        positions = query_valid[start:start + batch_size]
        _, neighbours = tree.query(query_features[positions], k=k, workers=-1)
        neighbours = neighbours.reshape(len(positions), k)
        votes = np.zeros((len(positions), len(label_values)), dtype=np.int32)
        np.add.at(votes, (np.repeat(np.arange(len(positions)), k), label_codes[neighbours].ravel()), 1)
        winner = votes.argmax(axis=1)
        result[positions] = label_values[winner]
        agreement[positions] = votes[np.arange(len(positions)), winner] / k
    return result, agreement


def fraction_table(labels: np.ndarray, label_names: dict[int, str] | None = None) -> dict[str, float]:
    """Fraction of (valid) query pixels per transferred label."""
    labels = np.asarray(labels)
    labels = labels[labels >= 0]
    if labels.size == 0:
        return {}
    values, counts = np.unique(labels, return_counts=True)
    names = label_names or {}
    return {names.get(int(v), str(int(v))): float(c) / labels.size for v, c in zip(values, counts)}


def ood_score(training_features: np.ndarray, query_features: np.ndarray, k: int = 10,
              max_training: int | None = 300_000, reference_size: int = 20_000, random_state: int = 0,
              batch_size: int = 100_000):
    """Out-of-distribution score per query pixel, and the threshold above which a pixel is unusual.

    The score is the mean distance to the k nearest training pixels, divided by the median of the
    same quantity for training pixels (leaving each one out). The threshold is the 99th
    percentile of the training pixels' own scores. Query pixels with missing values get NaN.
    """
    rng = np.random.default_rng(random_state)
    features = training_features[_valid(training_features)]
    features = features[_subsample(len(features), max_training, rng)]
    k = min(k, len(features) - 1)
    tree = cKDTree(features)

    reference = features[_subsample(len(features), reference_size, rng)]
    distances, _ = tree.query(reference, k=k + 1, workers=-1)
    reference_distance = distances[:, 1:].mean(axis=1)  # first neighbour is the pixel itself
    typical = float(np.median(reference_distance))
    if not typical > 0:
        typical = 1.0
    threshold = float(np.percentile(reference_distance / typical, 99))

    scores = np.full(len(query_features), np.nan, dtype=np.float32)
    query_valid = np.flatnonzero(_valid(query_features))
    for start in range(0, query_valid.size, batch_size):
        positions = query_valid[start:start + batch_size]
        distances, _ = tree.query(query_features[positions], k=k, workers=-1)
        scores[positions] = distances.reshape(len(positions), k).mean(axis=1) / typical
    return scores, threshold
