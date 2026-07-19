"""Concentration correction and color normalization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .color_space import (
    EPS,
    append_residual_vector,
    flatten_od,
    od_to_rgb,
    percentile_max,
    solve_concentrations,
)


@dataclass
class SeparationResult:
    concentrations_norm: np.ndarray
    y_const: np.ndarray
    h_positive: np.ndarray
    e_positive: np.ndarray
    h_filter: np.ndarray
    e_filter: np.ndarray


def residual_background_threshold(bg_od: np.ndarray | None, matrix: np.ndarray) -> float:
    if bg_od is None:
        return float("inf")
    mat = append_residual_vector(matrix)
    residual = mat[:, 2]
    value = float(np.dot(np.asarray(bg_od).reshape(3), residual) / max(np.dot(residual, residual), EPS))
    return 2.0 * abs(value)


def constant_separation(
    od_3xn: np.ndarray,
    matrix: np.ndarray,
    concentrations: np.ndarray | None = None,
    bg_c: float = float("inf"),
    neg_to_eps: bool = False,
) -> SeparationResult:
    """Python version of Constant_seperation_modi.m."""

    mat = append_residual_vector(matrix)
    ct = concentrations.copy() if concentrations is not None else solve_concentrations(od_3xn, mat)
    if neg_to_eps:
        ct = np.where(ct < EPS, EPS, ct)

    h_vec = mat[:, 0:1]
    e_vec = mat[:, 1:2]
    r_vec = mat[:, 2:3]
    mask = ct[2, :] < bg_c

    c_h_eneg = ct * ((ct[1, :] < 0) & (ct[0, :] > 0))
    c_e_hneg = ct * ((ct[0, :] < 0) & (ct[1, :] > 0))
    od_h_eneg = mat @ c_h_eneg
    od_e_hneg = mat @ c_e_hneg

    h_norm2 = max(float((h_vec.T @ h_vec).item()), EPS)
    e_norm2 = max(float((e_vec.T @ e_vec).item()), EPS)
    proj_h = h_vec @ ((h_vec.T @ od_h_eneg) / h_norm2)
    proj_e = e_vec @ ((e_vec.T @ od_e_hneg) / e_norm2)
    c_h = (h_vec.T @ proj_h) / h_norm2
    c_e = (e_vec.T @ proj_e) / e_norm2

    positive = ct * ((ct[0, :] > 0) & (ct[1, :] > 0))
    v_h = od_h_eneg - proj_h
    v_e = od_e_hneg - proj_e
    y_const = r_vec @ ct[2:3, :] + v_h + v_e
    c_norm = np.vstack([c_h, c_e, ct[2:3, :]]) + positive

    h_positive = c_h.reshape(-1) + positive[0, :]
    e_positive = c_e.reshape(-1) + positive[1, :]
    h_positive = h_positive[mask]
    e_positive = e_positive[mask]
    return SeparationResult(
        concentrations_norm=c_norm,
        y_const=y_const,
        h_positive=h_positive,
        e_positive=e_positive,
        h_filter=h_positive[h_positive > 0.05],
        e_filter=e_positive[e_positive > 0.05],
    )


def normalize_from_separation(
    target_matrix: np.ndarray,
    separation: SeparationResult,
    norm_factors: np.ndarray,
    shape: tuple[int, int],
    neg_to_eps: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Python version of Normaliza_modi.m."""

    mat = append_residual_vector(target_matrix)
    c = separation.concentrations_norm[:2, :].copy()
    if neg_to_eps:
        c = np.where(c < EPS, EPS, c)
    factors = np.asarray(norm_factors, dtype=np.float64).reshape(2, 1)
    c_norm = c * factors
    y_rec = mat[:, :2] @ c_norm
    h, w = shape
    od = (y_rec + separation.y_const).T.reshape((h, w, 3))
    return od_to_rgb(od), y_rec


def normalize_image(
    image: np.ndarray,
    source_matrix: np.ndarray,
    target_matrix: np.ndarray,
    norm_factors: np.ndarray,
    bg_od: np.ndarray | None = None,
    bg_c: float | None = None,
) -> np.ndarray:
    od = flatten_od(image, bg_od=bg_od)
    source = append_residual_vector(source_matrix)
    concentrations = solve_concentrations(od, source)
    threshold = residual_background_threshold(bg_od, source) if bg_c is None else bg_c
    separation = constant_separation(od, source, concentrations, bg_c=threshold)
    return normalize_from_separation(target_matrix, separation, norm_factors, image.shape[:2])[0]


def concentration_percentiles(
    images: list[np.ndarray],
    matrix: np.ndarray,
    bg_od: np.ndarray | None = None,
) -> np.ndarray:
    mat = append_residual_vector(matrix)
    bg_c = residual_background_threshold(bg_od, mat)
    h_values = []
    e_values = []
    for image in images:
        od = flatten_od(image, bg_od=bg_od)
        ct = solve_concentrations(od, mat)
        sep = constant_separation(od, mat, ct, bg_c=bg_c)
        h_values.append(sep.h_filter)
        e_values.append(sep.e_filter)
    h_nonempty = [v for v in h_values if v.size]
    e_nonempty = [v for v in e_values if v.size]
    h = np.concatenate(h_nonempty) if h_nonempty else np.array([])
    e = np.concatenate(e_nonempty) if e_nonempty else np.array([])
    h_max = np.percentile(h, 99) if h.size else 1.0
    e_max = np.percentile(e, 99) if e.size else 1.0
    return np.maximum(np.array([h_max, e_max], dtype=np.float64), EPS)


def norm_factors_from_reference(
    reference_cmax: np.ndarray,
    target_images: list[np.ndarray],
    source_matrix: np.ndarray,
    bg_od: np.ndarray | None = None,
) -> np.ndarray:
    source_cmax = concentration_percentiles(target_images, source_matrix, bg_od=bg_od)
    return np.asarray(reference_cmax, dtype=np.float64).reshape(2) / np.maximum(source_cmax.reshape(2), EPS)


def reconstruct_stains(
    image: np.ndarray,
    matrix: np.ndarray,
    bg_od: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return colorful H/E reconstructions and full concentration matrix."""

    h_rgb, e_rgb, _residual_rgb, concentrations = reconstruct_stain_channels(image, matrix, bg_od=bg_od)
    return h_rgb, e_rgb, concentrations


def reconstruct_stain_channels(
    image: np.ndarray,
    matrix: np.ndarray,
    bg_od: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return colorful H/E/residual reconstructions and full concentration matrix."""

    mat = append_residual_vector(matrix)
    od = flatten_od(image, bg_od=bg_od)
    c = solve_concentrations(od, mat)
    h, w = image.shape[:2]
    h_rgb = od_to_rgb((mat[:, 0:1] @ c[0:1, :]).T.reshape((h, w, 3)))
    e_rgb = od_to_rgb((mat[:, 1:2] @ c[1:2, :]).T.reshape((h, w, 3)))
    residual_rgb = od_to_rgb((mat[:, 2:3] @ c[2:3, :]).T.reshape((h, w, 3)))
    return h_rgb, e_rgb, residual_rgb, c
