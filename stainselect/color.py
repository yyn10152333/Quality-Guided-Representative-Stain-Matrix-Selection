"""Optical-density utilities and stain-matrix conventions.

Stain matrices are 3 x 3 arrays whose columns are the H, E and residual unit OD
vectors (residual = H x E / ||H x E||).
"""

from __future__ import annotations

import numpy as np

EPS = 1e-8
WHITE_LEVEL = 255.0


def as_rgb_float(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected an RGB image with shape H x W x 3, got {arr.shape}.")
    return np.clip(arr, 0.0, WHITE_LEVEL)


def rgb_to_od(image: np.ndarray, white_level: float = WHITE_LEVEL) -> np.ndarray:
    """Convert RGB intensities to (natural-log) optical density."""
    rgb = as_rgb_float(image)
    rgb = np.where(rgb <= 0, 1.0, rgb)
    return -np.log(rgb / float(white_level))


def standardize_brightness(image: np.ndarray, percentile: float = 90.0) -> np.ndarray:
    """Brightness standardization used by common Macenko/Vahadane code."""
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


def append_residual_vector(stain_matrix: np.ndarray) -> np.ndarray:
    """Append the residual vector H x E to a 3 x 2 stain matrix (3 x 3 input: column-normalized)."""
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


def valid_matrix(matrix: np.ndarray) -> np.ndarray:
    """Canonical 3 x 3 stain matrix (H, E, residual); raises for degenerate matrices."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape == (2, 3):
        matrix = matrix.T
    if matrix.shape not in ((3, 2), (3, 3)) or not np.isfinite(matrix).all():
        raise ValueError("A stain matrix must be finite 3x2 or 3x3.")
    if np.any(np.linalg.norm(matrix[:, :2], axis=0) <= EPS):
        raise ValueError("Zero H/E direction.")
    cross = np.cross(matrix[:, 0], matrix[:, 1])
    norm = np.linalg.norm(cross)
    if norm <= EPS:
        raise ValueError("Collinear H/E directions.")
    canonical = (matrix.shape == (3, 3) and
                 np.all(np.abs(np.linalg.norm(matrix, axis=0) - 1.) <= 1e-14) and
                 np.max(np.abs(matrix[:, 2] - cross / norm)) <= 1e-14)
    # Do not introduce another rounding step for an already canonical matrix.
    matrix = matrix.copy() if canonical else append_residual_vector(matrix[:, :2])
    condition = float(np.linalg.cond(matrix))
    if not np.isfinite(condition) or condition > 1e8:
        raise ValueError(f"Invalid or ill-conditioned stain matrix: cond={condition:g}")
    return matrix


def subtract_background_od(od: np.ndarray, bg_od: np.ndarray | None) -> np.ndarray:
    """Subtract a 1 x 3 background OD vector and clamp negative OD."""
    arr = np.asarray(od, dtype=np.float64)
    if bg_od is not None:
        arr = arr - np.asarray(bg_od, dtype=np.float64).reshape(1, 1, 3)
    return np.where(arr < 0, EPS, arr)


def flatten_od(image: np.ndarray, bg_od: np.ndarray | None = None) -> np.ndarray:
    """Return background-corrected OD as a 3 x N matrix."""
    od = subtract_background_od(rgb_to_od(image), bg_od)
    return od.reshape((-1, 3)).T


def tissue_mask(image: np.ndarray, bg_od: np.ndarray | None = None, min_mean_od: float = 0.05,
                bg_multiplier: float = 2.0) -> np.ndarray:
    """Non-background tissue mask in OD space."""
    od = rgb_to_od(image)
    if bg_od is None:
        return od.mean(axis=2) > min_mean_od
    bg = np.asarray(bg_od, dtype=np.float64).reshape(1, 1, 3)
    return np.any(od > bg_multiplier * bg, axis=2)


def solve_concentrations(od_3xn: np.ndarray, stain_matrix: np.ndarray) -> np.ndarray:
    """Solve M C = OD and return the concentration matrix C."""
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
