"""Colour normalization with a WSI-level source stain matrix (evaluation protocol of the paper).

For each WSI the normalization is fixed once:

* H/E abundances are the signed least-squares solution of OD = [H, E, residual] c, with OD measured
  against the physical background of the slide.
* The H and E scale factors are reference P99 / source P99. The source P99 is the 99th percentile of the
  H (and E) abundances on the retained selection patches, after the historical piecewise separation
  and an independent > 0.05 filter on each channel. The reference P99 is frozen with the reference.
* A pixel is reconstructed in a single pass: the scaled H and E abundances are mapped through the
  reference H and E vectors, and the source residual is added back unchanged.
* The inverse OD offset is identified once per WSI, by an RGB round trip on the first evaluation patch.

As in the paper, nothing is excluded: if a P99 cannot be computed (no pixel above the filter) the scale
becomes NaN, NaN pixels are written as 0, and the event is reported (p99_invalid).
"""

from __future__ import annotations

import math

import numpy as np

from stainselect.color import EPS, append_residual_vector, flatten_od, solve_concentrations

P99_FILTER = 0.05
P99_EPS = 1e-12


def od_and_signed(rgb: np.ndarray, source_matrix, bg_od_ln) -> tuple[np.ndarray, np.ndarray]:
    """OD (3 x N, background-subtracted) and signed abundances (3 x N) for the source matrix."""
    source = append_residual_vector(np.asarray(source_matrix, np.float64)[:, :2])
    od = np.asarray(flatten_od(np.asarray(rgb, dtype=np.uint8), bg_od=np.asarray(bg_od_ln, float)), np.float64)
    coeff = np.asarray(solve_concentrations(od, source), np.float64)
    if not (np.isfinite(od).all() and np.isfinite(coeff).all()):
        raise ValueError("Non-finite OD or signed abundance")
    return od, coeff


def _filtered_abundances(od: np.ndarray, matrix, coeff: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Historical piecewise separation (no background cut) followed by the > 0.05 filter on H and E.

    Pixels with H > 0 and E < 0 (or the reverse) are projected onto the positive stain; pixels with both
    abundances positive keep them. Returns the filtered H and E values.
    """
    mat = append_residual_vector(matrix)
    ct = coeff.copy()
    h_vec, e_vec = mat[:, 0:1], mat[:, 1:2]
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
    h_positive = c_h.reshape(-1) + positive[0, :]
    e_positive = c_e.reshape(-1) + positive[1, :]
    return h_positive[h_positive > P99_FILTER], e_positive[e_positive > P99_FILTER]


def source_p99(images, source_matrix, bg_od_ln, chunk_pixels: int = 131072) -> tuple[np.ndarray, list[int]]:
    """P99 of the filtered H and E abundances over all pixels of `images`. A channel without pixels is NaN."""
    h_parts, e_parts = [], []
    for image in images:
        od, coeff = od_and_signed(image, source_matrix, bg_od_ln)
        for begin in range(0, od.shape[1], chunk_pixels):
            end = min(begin + chunk_pixels, od.shape[1])
            h, e = _filtered_abundances(od[:, begin:end], source_matrix, coeff[:, begin:end])
            h_parts.append(h)
            e_parts.append(e)
    values = [np.concatenate(h_parts) if h_parts else np.empty(0), np.concatenate(e_parts) if e_parts else np.empty(0)]
    p99 = np.array([np.percentile(v, 99.) if len(v) else math.nan for v in values])
    return p99, [int(len(v)) for v in values]


def p99_valid(p99) -> bool:
    p99 = np.asarray(p99, float)
    return bool(np.isfinite(p99).all() and np.all(p99 > P99_EPS))


def inverse_od_offset(rgb: np.ndarray, od: np.ndarray, bg_od_ln) -> tuple[str, np.ndarray]:
    """Offset that inverts the background-subtracted OD back to RGB (chosen by RGB round trip)."""
    ref = np.asarray(rgb, np.uint8).reshape(-1, 3).astype(np.float64)
    ln_bg = np.asarray(bg_od_ln, np.float64).reshape(3, 1)
    candidates = {"none": np.zeros((3, 1)), "plus_bg": ln_bg, "minus_bg": -ln_bg}
    errors = {name: float(np.mean(np.abs((255.0 * np.exp(np.clip(-(od + off), -50., 50.))).T - ref)))
              for name, off in candidates.items()}
    chosen = min(errors, key=errors.get)
    if errors[chosen] > 2.0:
        raise ValueError(f"Cannot invert the OD convention; RGB round-trip errors={errors}")
    return chosen, candidates[chosen]


def normalize_patch(rgb: np.ndarray, source_matrix, reference_matrix, scale_he, bg_od_ln, offset) -> np.ndarray:
    """Signed single-pass reconstruction with the reference H/E vectors; the source residual is kept."""
    _od, coeff = od_and_signed(rgb, source_matrix, bg_od_ln)
    m_ref = append_residual_vector(np.asarray(reference_matrix, float)[:, :2])
    m_src = append_residual_vector(np.asarray(source_matrix, float)[:, :2])
    scale = np.asarray(scale_he, float)
    with np.errstate(invalid="ignore", over="ignore"):
        new_od = (m_ref[:, 0:1] * (scale[0] * coeff[0:1]) + m_ref[:, 1:2] * (scale[1] * coeff[1:2])
                  + m_src[:, 2:3] * coeff[2:3])
        restored = 255.0 * np.exp(np.clip(-(new_od + np.asarray(offset, float).reshape(3, 1)), -50., 50.))
    restored = np.nan_to_num(restored, nan=0.0)
    return np.uint8(np.rint(np.clip(restored.T.reshape(rgb.shape), 0, 255)))
