"""Color-space utilities for H&E optical-density processing.

The matrix orientation follows the MATLAB code: stain matrices are 3 x 2
or 3 x 3 arrays whose columns are H, E, and optional residual OD vectors.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

EPS = 1e-8
WHITE_LEVEL = 255.0


def as_rgb_float(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected an RGB image with shape H x W x 3, got {arr.shape}.")
    return np.clip(arr, 0.0, WHITE_LEVEL)


def rgb_to_od(image: np.ndarray, white_level: float = WHITE_LEVEL) -> np.ndarray:
    """Convert RGB intensities to optical density."""

    rgb = as_rgb_float(image)
    rgb = np.where(rgb <= 0, 1.0, rgb)
    return -np.log(rgb / float(white_level))


def od_to_rgb(od: np.ndarray, white_level: float = WHITE_LEVEL) -> np.ndarray:
    """Convert optical density values back to uint8 RGB intensities."""

    rgb = white_level * np.exp(-np.asarray(od, dtype=np.float64))
    return np.clip(rgb, 0, 255).astype(np.uint8)


def standardize_brightness(image: np.ndarray, percentile: float = 90.0) -> np.ndarray:
    """Match the brightness normalization used by common Macenko/Vahadane code."""

    rgb = as_rgb_float(image)
    p = np.percentile(rgb, percentile)
    if p <= EPS:
        return rgb.astype(np.uint8)
    return np.clip(rgb * WHITE_LEVEL / p, 0, 255).astype(np.uint8)


def normalize_columns(matrix: np.ndarray) -> np.ndarray:
    mat = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(mat, axis=0, keepdims=True)
    norms = np.where(norms <= EPS, 1.0, norms)
    return mat / norms


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    mat = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms <= EPS, 1.0, norms)
    return mat / norms


def append_residual_vector(stain_matrix: np.ndarray) -> np.ndarray:
    """Append the residual vector H x E to a 3 x 2 stain matrix."""

    mat = np.asarray(stain_matrix, dtype=np.float64)
    if mat.shape == (2, 3):
        mat = mat.T
    if mat.shape == (3, 3):
        return normalize_columns(mat)
    if mat.shape != (3, 2):
        raise ValueError(f"Expected a 3 x 2 or 3 x 3 stain matrix, got {mat.shape}.")
    h = mat[:, 0]
    e = mat[:, 1]
    residual = np.cross(h, e)
    norm = np.linalg.norm(residual)
    if norm <= EPS:
        raise ValueError("H and E stain vectors are nearly collinear.")
    return normalize_columns(np.column_stack([h, e, residual / norm]))


def subtract_background_od(od: np.ndarray, bg_od: np.ndarray | None) -> np.ndarray:
    """Subtract a 1 x 3 background OD vector and clamp invalid negative OD."""

    arr = np.asarray(od, dtype=np.float64)
    if bg_od is not None:
        bg = np.asarray(bg_od, dtype=np.float64).reshape(1, 1, 3)
        arr = arr - bg
    return np.where(arr < 0, EPS, arr)


def flatten_od(image: np.ndarray, bg_od: np.ndarray | None = None) -> np.ndarray:
    """Return OD as a 3 x N matrix, matching MATLAB reshape(...).' usage."""

    od = subtract_background_od(rgb_to_od(image), bg_od)
    return od.reshape((-1, 3)).T


def compute_background_od(images: Iterable[np.ndarray]) -> np.ndarray:
    """Estimate background OD as the mean of per-image median OD values."""

    medians = []
    for image in images:
        od = rgb_to_od(image)
        medians.append(np.median(od.reshape((-1, 3)), axis=0))
    if not medians:
        return np.zeros(3, dtype=np.float64)
    return np.mean(np.vstack(medians), axis=0)


def tissue_mask(
    image: np.ndarray,
    bg_od: np.ndarray | None = None,
    min_mean_od: float = 0.05,
    bg_multiplier: float = 2.0,
) -> np.ndarray:
    """Return a simple non-background tissue mask in OD space."""

    od = rgb_to_od(image)
    if bg_od is None:
        return od.mean(axis=2) > min_mean_od
    bg = np.asarray(bg_od, dtype=np.float64).reshape(1, 1, 3)
    return np.any(od > bg_multiplier * bg, axis=2)


def solve_concentrations(od_3xn: np.ndarray, stain_matrix: np.ndarray) -> np.ndarray:
    """Solve M C = OD and return concentration matrix C."""

    matrix = np.asarray(stain_matrix, dtype=np.float64)
    od = np.asarray(od_3xn, dtype=np.float64)
    if matrix.shape[0] != 3:
        raise ValueError(f"Expected stain matrix with 3 rows, got {matrix.shape}.")
    if matrix.shape[1] == 3:
        try:
            return np.linalg.solve(matrix, od)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(matrix, od, rcond=None)[0]
    return np.linalg.lstsq(matrix, od, rcond=None)[0]


def percentile_max(values: np.ndarray, percentile: float = 99.0) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return np.ones(2, dtype=np.float64)
    return np.maximum(np.percentile(arr, percentile, axis=1), EPS)


def matrix_to_csv_text(matrix: np.ndarray) -> str:
    return "\n".join(",".join(f"{v:.12g}" for v in row) for row in np.asarray(matrix))


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out
