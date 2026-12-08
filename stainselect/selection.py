"""Proposed WSI-level representative stain-matrix selection.

Steps for one WSI and one estimator backbone:
 1. Sample K patches (``sampling.sample_wsi``) and measure the physical background OD.
 2. Estimate one stain matrix per patch with the backbone (``estimators``).
 3. Segment nuclei, build WSI-level H/E regions, and keep patches whose H-region fraction of
    tissue lies within the 10th-90th percentile over the WSI (all patches if fewer than 10 remain).
 4. Candidate pool = retained patch matrices + 3 global candidates (average, geometric median,
    structure-mask median of H/E-region OD).
 5. Score every candidate on the retained patches (N, R, HE), rank by the max-normalised weighted
    score with W = (0.45, 0.45, 0.10).
 6. Take the top-5, build all 5 x 5 ordered (H from one, E from another) combinations, re-score
    and re-rank them (normalisation recomputed over the 25 combinations); the best is selected.
"""

from __future__ import annotations

import time
from dataclasses import asdict

import numpy as np
from skimage.measure import regionprops

from .color import append_residual_vector, flatten_od, valid_matrix
from .estimators import ESTIMATORS, BcdnetEstimator, estimate_patch_matrix
from .nuclei import NUCLEI_CONFIG, augment_nuclei_by_color, derive_nuclear_color_bounds, segment_nuclei
from .sampling import DATASET_PRESETS, SamplingConfig, open_slide, read_patch_rgb, sample_wsi
from .scoring import (MatrixCandidate, MatrixScore, PatchData, average_matrix, median_matrix,
                      median_nuclei_window, rank_scores, score_candidate)

# Frozen method parameters (paper).
SCORE_WEIGHTS = (0.45, 0.45, 0.10)   # (w_N, w_R, w_HE)
TOP_K = 5
FILTER_QUANTILES = (10.0, 90.0)      # H-region fraction percentiles for patch retention
MIN_RETAINED = 10                    # fewer retained patches -> keep all valid patches
SAMPLING_K = 100
SAMPLING_SEED = 20261109
SCORE_PIXELS = 60000                 # tissue pixels per patch used for N and R


def choose_retained(fractions, quantiles=FILTER_QUANTILES):
    values = np.asarray(fractions, dtype=np.float64)
    if not len(values):
        raise ValueError("No valid tissue/H-region candidate patches")
    q_low, q_high = np.percentile(values, list(quantiles), method="linear")
    kept = np.flatnonzero((values >= q_low) & (values <= q_high))
    fallback = len(kept) < MIN_RETAINED
    return (np.arange(len(values)) if fallback else kept), dict(
        fallback=bool(fallback), before_fallback=int(len(kept)), q_low=float(q_low), q_high=float(q_high))


def prepare_scoring_support(names: list[str], images: list[np.ndarray], bg_ln: np.ndarray,
                            nuclei_config=NUCLEI_CONFIG):
    """Nuclei/H/E regions, H-fraction filtering and per-patch scoring support (estimator independent)."""
    masks = [segment_nuclei(image, bg_od=bg_ln, config=nuclei_config) for image in images]
    lower, upper = derive_nuclear_color_bounds(images, [m.nuclei for m in masks],
                                               nuclei_config.color_lower_percentile,
                                               nuclei_config.color_upper_percentile)
    records, valid = [], []
    for position, (image, mask) in enumerate(zip(images, masks)):
        h_region, e_region = augment_nuclei_by_color(image, mask.nuclei, mask.tissue, lower, upper)
        centroids = np.asarray([p.centroid for p in regionprops(mask.labels)], dtype=np.float64).reshape(-1, 2)
        tissue_count = int(mask.tissue.sum())
        fraction = float(h_region.sum() / tissue_count) if tissue_count else 0.
        records.append(dict(image=image, mask=mask, h=h_region, e=e_region, centroids=centroids, fraction=fraction))
        if tissue_count and h_region.any() and len(centroids):
            valid.append(position)
    positions, diagnostics = choose_retained([records[i]["fraction"] for i in valid])
    retained = [valid[i] for i in positions]

    scale = 1 / np.log(10.)  # natural-log OD -> log10 OD
    patches, h_medians, e_medians = [], [], []
    for position in retained:
        rec = records[position]
        image = rec["image"]
        od = flatten_od(image, bg_od=bg_ln) * scale
        tissue_indices = np.flatnonzero(rec["mask"].tissue.ravel())
        if len(tissue_indices) > SCORE_PIXELS:
            tissue_indices = tissue_indices[np.linspace(0, len(tissue_indices) - 1, SCORE_PIXELS, dtype=np.int64)]
        rows, cols = median_nuclei_window(image.shape[:2], rec["centroids"])
        od_image = od.T.reshape(image.shape)
        h_medians.append(np.median(od_image[rec["h"]], axis=0))
        e_medians.append(np.median(od_image[rec["e"]], axis=0))
        patches.append(PatchData(names[position], score_od=od[:, tissue_indices],
                                 he_od=od_image[rows, cols].reshape(-1, 3).T,
                                 he_nuclei_mask=rec["h"][rows, cols].ravel(),
                                 he_cytoplasm_mask=rec["e"][rows, cols].ravel()))
    structure = MatrixCandidate("structure_mask_median", valid_matrix(np.column_stack([
        np.median(np.vstack(h_medians), axis=0), np.median(np.vstack(e_medians), axis=0)])))
    diagnostics.update(K_actual=len(images), valid=len(valid), retained=len(retained),
                       nuclear_rgb_lower=lower.tolist(), nuclear_rgb_upper=upper.tolist())
    return patches, [names[i] for i in retained], structure, diagnostics


def select_from_matrices(patch_matrices: dict[str, np.ndarray], patches: list[PatchData], retained: list[str],
                         structure: MatrixCandidate, weights=SCORE_WEIGHTS, top_k=TOP_K):
    """Steps 4-6 given patch matrices (name -> 3x3) and the scoring support."""
    keep = [i for i, n in enumerate(retained) if n in patch_matrices]  # patches without a matrix leave the pool
    if not keep:
        raise ValueError("No retained patch has a valid stain matrix")
    patches = [patches[i] for i in keep]
    candidates = [MatrixCandidate(retained[i], patch_matrices[retained[i]]) for i in keep]
    candidates += [average_matrix(candidates), median_matrix(candidates), structure]

    initial = {c.name: MatrixScore(c.name, valid_matrix(c.matrix), *score_candidate(c, patches))
               for c in candidates}
    ranked = rank_scores(list(initial.values()), weights)
    top = [s.name for s in ranked[:min(top_k, len(ranked))]]

    combos = []
    for h in top:
        for e in top:
            combined = append_residual_vector(np.column_stack((initial[h].matrix[:, 0], initial[e].matrix[:, 1])))
            combos.append(MatrixCandidate(f"combo_H={h}__E={e}", valid_matrix(combined)))
    cross = rank_scores([MatrixScore(c.name, valid_matrix(c.matrix), *score_candidate(c, patches))
                         for c in combos], weights)
    best = cross[0]
    table = lambda rows, stage: [dict(stage=stage, rank=i, name=s.name, N=s.n_score, R=s.residual_score,
                                      HE=s.he_score, F=s.f_score, matrix=s.matrix.tolist())
                                 for i, s in enumerate(rows, 1)]
    return valid_matrix(best.matrix), dict(selected_name=best.name, top_k=top, n_pool_patches=len(keep),
                                           scores=table(ranked, "initial") + table(cross, "cross"))


def select_wsi_matrix(wsi_path, estimator: str = "mac", dataset: str = "custom", wsi_id: str | None = None,
                      sampling_config: SamplingConfig | None = None, protocol: str = "paper",
                      K: int = SAMPLING_K, seed: int = SAMPLING_SEED, bcdnet_weights=None, device: str = "auto",
                      log=print) -> tuple[np.ndarray, dict]:
    """Run the proposed selection on one WSI. Returns (3x3 matrix [H, E, residual], details dict)."""
    from pathlib import Path

    if estimator not in ESTIMATORS:
        raise ValueError(f"estimator must be one of {ESTIMATORS}")
    wsi_path = Path(wsi_path)
    wsi_id = wsi_id or wsi_path.stem
    cfg = sampling_config or DATASET_PRESETS.get(dataset)
    if cfg is None:
        raise ValueError(f"No sampling preset for dataset {dataset!r}; pass a SamplingConfig")
    t0 = time.perf_counter()
    sampled = sample_wsi(wsi_path, dataset, wsi_id, cfg, K=K, seed=seed, protocol=protocol, log=log)
    bg_ln = np.asarray(sampled.background_od_log10, dtype=np.float64) * np.log(10.)
    log(f"[sampling] {len(sampled.rows)} patches, background OD(log10)="
        f"{np.round(sampled.background_od_log10, 4).tolist()} ({time.perf_counter() - t0:.0f}s)")

    with open_slide(wsi_path) as reader:
        images = [read_patch_rgb(reader, r) for r in sampled.rows]
    names = [f"patch_grid_{r['grid_index']}" for r in sampled.rows]

    network = BcdnetEstimator(**({"weights_path": bcdnet_weights} if bcdnet_weights else {}), device=device) \
        if estimator == "bcdnet" else None
    matrices, failures = {}, {}
    for i, (name, image) in enumerate(zip(names, images), 1):
        try:
            matrices[name] = estimate_patch_matrix(image, estimator, bg_ln, network)
        except Exception as exc:  # degenerate (e.g. collinear H/E) matrix: patch leaves the candidate pool
            failures[name] = f"{type(exc).__name__}: {exc}"
        if i % 25 == 0:
            log(f"[estimate:{estimator}] {i}/{len(images)}")

    patches, retained, structure, diag = prepare_scoring_support(names, images, bg_ln)
    log(f"[filter] valid={diag['valid']} retained={diag['retained']} fallback={diag['fallback']}")
    matrix, details = select_from_matrices(matrices, patches, retained, structure)
    log(f"[select] {details['selected_name']} ({time.perf_counter() - t0:.0f}s)")
    details.update(estimator=estimator, wsi=str(wsi_path), sampling=sampled.info,
                   background_od_log10=sampled.background_od_log10, filtering=diag,
                   estimation_failures=failures, retained_patches=retained,
                   sampled_patches=sampled.rows, evaluation_patches=sampled.evaluation_rows,
                   nuclei_config=asdict(NUCLEI_CONFIG),
                   parameters=dict(weights=SCORE_WEIGHTS, top_k=TOP_K, filter_quantiles=FILTER_QUANTILES,
                                   K=K, seed=seed, score_pixels=SCORE_PIXELS),
                   seconds=round(time.perf_counter() - t0, 1))
    return matrix, details
