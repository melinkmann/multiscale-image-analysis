"""Spatial alignment of a technique onto a sample's reference grid (plan section 4.3).

Conventions used throughout (and planned for the project file):

- Coordinates are ``(x, y) = (column, row)`` in pixels, with pixel centres at integers.
- A transform is a 3x3 affine matrix that maps *technique* pixel coordinates to *reference*
  pixel coordinates. Resampling uses its inverse: for each reference pixel, find where it lies
  in the technique's image and sample there.
- Reference pixels that fall outside the technique's image become NaN ("not measured"),
  instead of 0 or the nearest edge value as in MIA's current alignment dialog.
"""
from __future__ import annotations

import numpy as np


def affine_from_point_pairs(source, target) -> np.ndarray:
    """Affine matrix mapping ``source`` points onto ``target`` points.

    Three pairs define the transform exactly (as in MIA's alignment dialog); more pairs are
    fitted by least squares.
    """
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 2 or source.shape[0] < 3:
        raise ValueError("need at least three (x, y) point pairs")
    design = np.column_stack([source, np.ones(len(source))])
    if np.linalg.matrix_rank(design) < 3:
        raise ValueError("source points are collinear")
    solution, *_ = np.linalg.lstsq(design, target, rcond=None)
    matrix = np.eye(3)
    matrix[:2, :] = solution.T
    return matrix


def apply_affine(matrix: np.ndarray, points) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    return points @ matrix[:2, :2].T + matrix[:2, 2]


def similarity_transform(scale: float = 1.0, rotation_degrees: float = 0.0, translation=(0.0, 0.0)) -> np.ndarray:
    """Scale, then rotate (counter-clockwise in x/y), then translate."""
    angle = np.deg2rad(rotation_degrees)
    matrix = np.eye(3)
    matrix[:2, :2] = scale * np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    matrix[:2, 2] = translation
    return matrix


def resample_to_grid(image: np.ndarray, transform: np.ndarray, reference_shape: tuple[int, int],
                     method: str = "nearest", chunk_rows: int = 256) -> np.ndarray:
    """Resamples a technique's image onto the reference grid.

    ``image`` has shape (height, width) or (height, width, channels). ``transform`` maps
    technique pixels to reference pixels. Returns float32 data of shape
    (reference_height, reference_width[, channels]) with NaN outside the technique's image.
    Works in chunks of reference rows to bound memory on large images.
    """
    if method not in ("nearest", "bilinear"):
        raise ValueError(f"unknown resampling method '{method}'")
    squeeze = image.ndim == 2
    if squeeze:
        image = image[:, :, None]
    height, width, channels = image.shape
    reference_height, reference_width = reference_shape
    inverse = np.linalg.inv(transform)

    result = np.full((reference_height, reference_width, channels), np.nan, dtype=np.float32)
    xs = np.arange(reference_width, dtype=np.float64)
    for row_start in range(0, reference_height, chunk_rows):
        rows = np.arange(row_start, min(row_start + chunk_rows, reference_height), dtype=np.float64)
        grid_x, grid_y = np.meshgrid(xs, rows)
        source = apply_affine(inverse, np.column_stack([grid_x.ravel(), grid_y.ravel()]))
        sx, sy = source[:, 0], source[:, 1]
        out = result[row_start:row_start + len(rows)].reshape(-1, channels)

        if method == "nearest":
            ix = np.floor(sx + 0.5).astype(np.int64)
            iy = np.floor(sy + 0.5).astype(np.int64)
            inside = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
            out[inside] = image[iy[inside], ix[inside]]
        else:
            inside = (sx >= 0) & (sx <= width - 1) & (sy >= 0) & (sy <= height - 1)
            sx, sy = sx[inside], sy[inside]
            x0 = np.minimum(np.floor(sx).astype(np.int64), width - 1)
            y0 = np.minimum(np.floor(sy).astype(np.int64), height - 1)
            x1 = np.minimum(x0 + 1, width - 1)
            y1 = np.minimum(y0 + 1, height - 1)
            fx = (sx - x0)[:, None]
            fy = (sy - y0)[:, None]
            top = image[y0, x0] * (1 - fx) + image[y0, x1] * fx
            bottom = image[y1, x0] * (1 - fx) + image[y1, x1] * fx
            out[inside] = top * (1 - fy) + bottom * fy

    return result[:, :, 0] if squeeze else result
