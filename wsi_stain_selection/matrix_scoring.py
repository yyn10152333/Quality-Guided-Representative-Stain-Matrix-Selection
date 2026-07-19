"""Structure-aware candidate stain matrix scoring."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .color_space import EPS, append_residual_vector, flatten_od, normalize_columns, solve_concentrations


@dataclass
class PatchData:
    name: str
    image: np.ndarray
    nuclei_mask: np.ndarray
    cytoplasm_mask: np.ndarray
    bg_od: np.ndarray | None = None
    sum_h: float | None = None
    sum_e: float | None = None
    score_indices: np.ndarray | None = None
    score_od: np.ndarray | None = None
    score_nuclei_mask: np.ndarray | None = None
    score_cytoplasm_mask: np.ndarray | None = None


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


def geometric_median(vectors: np.ndarray, max_iter: int = 200, tol: float = 1e-6) -> np.ndarray:
    points = np.asarray(vectors, dtype=np.float64)
    if points.ndim != 2:
        raise ValueError("Expected a 2-D array for geometric median.")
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


def average_matrix(candidates: list[MatrixCandidate]) -> MatrixCandidate | None:
    if not candidates:
        return None
    mean_he = np.mean([append_residual_vector(c.matrix)[:, :2] for c in candidates], axis=0)
    return MatrixCandidate("average", append_residual_vector(mean_he))


def median_matrix(candidates: list[MatrixCandidate]) -> MatrixCandidate | None:
    if not candidates:
        return None
    mats = [append_residual_vector(c.matrix) for c in candidates]
    h = geometric_median(np.vstack([m[:, 0] for m in mats]))
    e = geometric_median(np.vstack([m[:, 1] for m in mats]))
    return MatrixCandidate("median", append_residual_vector(np.column_stack([h, e])))


def initial_matrix_from_masks(patches: list[PatchData]) -> MatrixCandidate | None:
    h_rgb = []
    e_rgb = []
    for patch in patches:
        image = np.asarray(patch.image)
        if np.any(patch.nuclei_mask):
            h_rgb.append(np.median(image[patch.nuclei_mask], axis=0))
        if np.any(patch.cytoplasm_mask):
            e_rgb.append(np.median(image[patch.cytoplasm_mask], axis=0))
    if not h_rgb or not e_rgb:
        return None
    from .color_space import rgb_to_od

    h = rgb_to_od(np.asarray(np.median(np.vstack(h_rgb), axis=0).reshape(1, 1, 3))).reshape(3)
    e = rgb_to_od(np.asarray(np.median(np.vstack(e_rgb), axis=0).reshape(1, 1, 3))).reshape(3)
    return MatrixCandidate("initial_mask_median", append_residual_vector(np.column_stack([h, e])))


def structure_matrix_from_masks(patches: list[PatchData]) -> MatrixCandidate | None:
    h_od = []
    e_od = []
    for patch in patches:
        od = flatten_od(patch.image, bg_od=patch.bg_od).T.reshape((*patch.image.shape[:2], 3))
        if np.any(patch.nuclei_mask):
            h_od.append(np.median(od[patch.nuclei_mask], axis=0))
        if np.any(patch.cytoplasm_mask):
            e_od.append(np.median(od[patch.cytoplasm_mask], axis=0))
    if not h_od or not e_od:
        return None
    h = np.median(np.vstack(h_od), axis=0)
    e = np.median(np.vstack(e_od), axis=0)
    return MatrixCandidate("structure_mask_median", append_residual_vector(np.column_stack([h, e])))


def _safe_acos(x: np.ndarray | float) -> np.ndarray | float:
    return np.arccos(np.clip(x, -1.0, 1.0))


def n_score(od_3xn: np.ndarray, matrix: np.ndarray) -> float:
    mat = append_residual_vector(matrix)
    h = mat[:, 0]
    e = mat[:, 1]
    r = mat[:, 2]
    projected = od_3xn - r[:, None] * (r @ (od_3xn - h[:, None]))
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
    return float(np.sum(sin_h[outside] + sin_e[outside]))


def residual_plane_score(od_3xn: np.ndarray, matrix: np.ndarray) -> float:
    mat = append_residual_vector(matrix)
    e1 = mat[:, 1] - mat[:, 0]
    e1 /= max(np.linalg.norm(e1), EPS)
    e2 = mat[:, 2] / max(np.linalg.norm(mat[:, 2]), EPS)
    e3 = np.cross(e1, e2)
    e3 /= max(np.linalg.norm(e3), EPS)
    transform = np.vstack([e1, e2, e3])
    return float(np.sum(np.abs((transform @ od_3xn)[1, :])))


def he_leakage_score(patch: PatchData, matrix: np.ndarray, mode: str = "legacy") -> float:
    mat = append_residual_vector(matrix)
    od = patch.score_od if patch.score_od is not None else flatten_od(patch.image, bg_od=patch.bg_od)
    if patch.score_indices is not None and patch.score_od is None:
        od = od[:, patch.score_indices]
    c = solve_concentrations(od, mat)
    if patch.score_nuclei_mask is not None and patch.score_cytoplasm_mask is not None:
        nuclei = patch.score_nuclei_mask
        cyto = patch.score_cytoplasm_mask
    else:
        nuclei = np.asarray(patch.nuclei_mask, dtype=bool).reshape(-1)
        cyto = np.asarray(patch.cytoplasm_mask, dtype=bool).reshape(-1)
    if patch.score_indices is not None and patch.score_nuclei_mask is None:
        nuclei = nuclei[patch.score_indices]
        cyto = cyto[patch.score_indices]
    h = c[0, :]
    e = c[1, :]
    sum_h = patch.sum_h or max(float(np.sum(np.maximum(h[nuclei], 0))), EPS)
    sum_e = patch.sum_e or max(float(np.sum(np.maximum(e[cyto], 0))), EPS)
    h_in_nuclei = float(np.sum(np.maximum(h[nuclei], 0))) / max(sum_h, EPS)
    e_in_nuclei = float(np.sum(np.maximum(e[nuclei], 0))) / max(sum_e, EPS)
    if mode == "legacy":
        return e_in_nuclei / max(h_in_nuclei, EPS)
    h_in_cyto = float(np.sum(np.maximum(h[cyto], 0))) / max(sum_h, EPS)
    e_in_cyto = float(np.sum(np.maximum(e[cyto], 0))) / max(sum_e, EPS)
    wrong = h_in_cyto + e_in_nuclei
    right = h_in_nuclei + e_in_cyto
    return wrong / max(right, EPS)


def score_candidate(candidate: MatrixCandidate, patches: list[PatchData], he_mode: str = "legacy") -> MatrixScore:
    n_total = 0.0
    residual_total = 0.0
    he_total = 0.0
    for patch in patches:
        od = patch.score_od if patch.score_od is not None else flatten_od(patch.image, bg_od=patch.bg_od)
        if patch.score_indices is not None and patch.score_od is None:
            od = od[:, patch.score_indices]
        n_total += n_score(od, candidate.matrix)
        residual_total += residual_plane_score(od, candidate.matrix)
        he_total += he_leakage_score(patch, candidate.matrix, mode=he_mode)
    return MatrixScore(candidate.name, append_residual_vector(candidate.matrix), n_total, residual_total, he_total)


def normalize_scores(scores: list[MatrixScore]) -> list[MatrixScore]:
    if not scores:
        return []
    max_n = max(max(s.n_score, EPS) for s in scores)
    max_r = max(max(s.residual_score, EPS) for s in scores)
    max_he = max(max(s.he_score, EPS) for s in scores)
    for score in scores:
        score.f_score = score.n_score / max_n + score.residual_score / max_r + score.he_score / max_he
    return scores


def select_representative_matrix(
    patch_candidates: list[MatrixCandidate],
    patches: list[PatchData],
    top_k: int = 5,
    include_global: bool = True,
    he_mode: str = "legacy",
) -> tuple[MatrixCandidate, list[MatrixScore]]:
    candidates = list(patch_candidates)
    if include_global:
        for extra in (
            average_matrix(patch_candidates),
            median_matrix(patch_candidates),
            initial_matrix_from_masks(patches),
            structure_matrix_from_masks(patches),
        ):
            if extra is not None:
                candidates.append(extra)

    scores = normalize_scores([score_candidate(c, patches, he_mode=he_mode) for c in candidates])
    scores.sort(key=lambda s: s.f_score)
    if not scores:
        raise ValueError("No candidate stain matrices were available.")

    top = scores[: min(top_k, len(scores))]
    combinations: list[MatrixCandidate] = []
    for h_score in top:
        for e_score in top:
            h = h_score.matrix[:, 0]
            e = e_score.matrix[:, 1]
            combinations.append(
                MatrixCandidate(f"combo_H={h_score.name}__E={e_score.name}", append_residual_vector(np.column_stack([h, e])))
            )
    combo_scores = normalize_scores([score_candidate(c, patches, he_mode=he_mode) for c in combinations])
    combo_scores.sort(key=lambda s: s.f_score)
    all_scores = scores + combo_scores
    best = combo_scores[0] if combo_scores else scores[0]
    return MatrixCandidate(best.name, normalize_columns(best.matrix)), all_scores
