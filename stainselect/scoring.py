"""Candidate scoring: N (out-of-wedge), R (residual plane) and HE (local H/E leakage) terms.

Lower is better for every term. The composite score is
    F = w_N * N / (max N + EPS) + w_R * R / (max R + EPS) + w_HE * HE / (max HE + EPS),
with the maxima taken over the candidate pool being ranked.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .color import EPS, append_residual_vector, solve_concentrations


@dataclass
class PatchData:
    """Scoring support of one retained patch (pre-computed once, shared by all candidates)."""
    name: str
    score_od: np.ndarray          # 3 x N tissue OD (log10), up to SCORE_PIXELS pixels
    he_od: np.ndarray             # 3 x M OD of the local 256 x 256 window
    he_nuclei_mask: np.ndarray    # M, H region inside the window
    he_cytoplasm_mask: np.ndarray  # M, E region inside the window


@dataclass
class MatrixCandidate:
    name: str
    matrix: np.ndarray


@dataclass
class MatrixScore:
    name: str
    matrix: np.ndarray
    n_score: float
    residual_score: float
    he_score: float
    f_score: float = 0.0


# --------------------------------------------------------------------------- global candidates

def geometric_median(vectors: np.ndarray, max_iter: int = 200, tol: float = 1e-6) -> np.ndarray:
    points = np.asarray(vectors, dtype=np.float64)
    y = np.mean(points, axis=0)
    for _ in range(max_iter):
        distances = np.linalg.norm(points - y, axis=1)
        nonzero = distances > EPS
        if not np.any(nonzero):
            return y
        weights = 1.0 / distances[nonzero]
        next_y = np.sum(points[nonzero] * weights[:, None], axis=0) / np.sum(weights)
        if np.linalg.norm(next_y - y) < tol:
            return next_y
        y = next_y
    return y


def average_matrix(candidates: list[MatrixCandidate]) -> MatrixCandidate:
    mean_he = np.mean([append_residual_vector(c.matrix)[:, :2] for c in candidates], axis=0)
    return MatrixCandidate("average", append_residual_vector(mean_he))


def median_matrix(candidates: list[MatrixCandidate]) -> MatrixCandidate:
    mats = [append_residual_vector(c.matrix) for c in candidates]
    h = geometric_median(np.vstack([m[:, 0] for m in mats]))
    e = geometric_median(np.vstack([m[:, 1] for m in mats]))
    return MatrixCandidate("median", append_residual_vector(np.column_stack([h, e])))


# --------------------------------------------------------------------------- score terms

def _safe_acos(x):
    return np.arccos(np.clip(x, -1.0, 1.0))


def n_score(od_3xn: np.ndarray, matrix: np.ndarray) -> float:
    """Sum over pixels outside the H-E wedge of min(sin to H, sin to E), after removing the residual."""
    mat = append_residual_vector(matrix)
    h, e, r = mat[:, 0], mat[:, 1], mat[:, 2]
    projected = od_3xn - r[:, None] * (r @ od_3xn)
    norms = np.linalg.norm(projected, axis=0)
    valid = norms > EPS
    if not np.any(valid):
        return 0.0
    p = projected[:, valid]
    norms = norms[valid]
    cos_h = (h @ p) / np.maximum(norms * np.linalg.norm(h), EPS)
    cos_e = (e @ p) / np.maximum(norms * np.linalg.norm(e), EPS)
    sin_h = np.linalg.norm(np.cross(p.T, h), axis=1) / np.maximum(norms * np.linalg.norm(h), EPS)
    sin_e = np.linalg.norm(np.cross(p.T, e), axis=1) / np.maximum(norms * np.linalg.norm(e), EPS)
    cos_he = float(np.dot(h, e) / max(np.linalg.norm(h) * np.linalg.norm(e), EPS))
    outside = _safe_acos(cos_h) + _safe_acos(cos_e) > _safe_acos(cos_he)
    return float(np.sum(np.minimum(sin_h[outside], sin_e[outside])))


def residual_plane_score(od_3xn: np.ndarray, matrix: np.ndarray) -> float:
    """Sum of absolute OD projections on the residual direction."""
    mat = append_residual_vector(matrix)
    return float(np.sum(np.abs(mat[:, 2] @ od_3xn)))


def median_nuclei_window(shape: tuple[int, int], centroids: np.ndarray, side: int = 256) -> tuple[slice, slice]:
    """The 256 x 256 window whose nucleus count is closest to the median positive count (first such window)."""
    height, width = shape
    counts = np.zeros(((height + side - 1) // side, (width + side - 1) // side), dtype=np.int64)
    for y, x in centroids:
        counts[min(int(y) // side, counts.shape[0] - 1), min(int(x) // side, counts.shape[1] - 1)] += 1
    eligible = np.flatnonzero(counts)
    if eligible.size == 0:
        raise ValueError("HE local-window scoring requires at least one detected nucleus.")
    median = np.median(counts.ravel()[eligible])
    flat_index = eligible[np.argmin(np.abs(counts.ravel()[eligible] - median))]
    row, col = np.unravel_index(flat_index, counts.shape)
    return slice(row * side, min((row + 1) * side, height)), slice(col * side, min((col + 1) * side, width))


def he_leakage_score(patch: PatchData, matrix: np.ndarray) -> float:
    """Cross-stain leakage (H in E region + E in H region) relative to in-region signal, L1 OD weighting."""
    mat = append_residual_vector(matrix)
    od = patch.he_od
    c = solve_concentrations(od, mat)
    nuclei, cyto = patch.he_nuclei_mask, patch.he_cytoplasm_mask
    u_h = np.linalg.norm(mat[:, 0], ord=1) * np.abs(c[0])
    u_e = np.linalg.norm(mat[:, 1], ord=1) * np.abs(c[1])
    u = np.linalg.norm(od, ord=1, axis=0)
    s_h = float(np.sum(u[nuclei]))
    s_e = float(np.sum(u[cyto]))
    l_hh = float(np.sum(u_h[nuclei])) / (s_h + EPS)
    l_he = float(np.sum(u_h[cyto])) / (s_h + EPS)
    l_eh = float(np.sum(u_e[nuclei])) / (s_e + EPS)
    l_ee = float(np.sum(u_e[cyto])) / (s_e + EPS)
    return (l_he + l_eh) / (l_hh + l_ee + EPS)


def score_candidate(candidate: MatrixCandidate, patches: list[PatchData]) -> tuple[float, float, float]:
    """Raw (N, R, HE) of one candidate summed over the retained patches."""
    n_total = residual_total = he_total = 0.0
    for patch in patches:
        n_total += n_score(patch.score_od, candidate.matrix)
        residual_total += residual_plane_score(patch.score_od, candidate.matrix)
        he_total += he_leakage_score(patch, candidate.matrix)
    return n_total, residual_total, he_total


# --------------------------------------------------------------------------- ranking

def rank_scores(scores: list[MatrixScore], weights: tuple[float, float, float]) -> list[MatrixScore]:
    """Max-normalised weighted score F, ascending (stable sort: ties keep pool order)."""
    out = [MatrixScore(s.name, s.matrix, s.n_score, s.residual_score, s.he_score) for s in scores]
    max_n = max(s.n_score for s in out)
    max_r = max(s.residual_score for s in out)
    max_he = max(s.he_score for s in out)
    w_n, w_r, w_he = weights
    for s in out:
        s.f_score = (w_n * s.n_score / (max_n + EPS) + w_r * s.residual_score / (max_r + EPS)
                     + w_he * s.he_score / (max_he + EPS))
    out.sort(key=lambda s: s.f_score)
    return out
