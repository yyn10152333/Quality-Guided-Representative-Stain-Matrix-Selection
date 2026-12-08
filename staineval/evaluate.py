"""Normalize the held-out evaluation patches of one WSI with its selected matrix and compute the metrics."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from stainselect.sampling import open_slide, read_patch_rgb

from .metrics import evaluate_patches
from .normalize import inverse_od_offset, normalize_patch, od_and_signed, p99_valid, source_p99
from .reference import Reference, load_reference


def normalize_wsi_patches(source_matrix, eval_images, p99_images, bg_od_ln, reference: Reference) -> tuple[list, dict]:
    """Normalize `eval_images` (sorted by grid index). The source P99 is measured on `p99_images`."""
    m_src = np.asarray(source_matrix, float)
    sp99, counts = source_p99(p99_images, m_src, bg_od_ln)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = reference.p99 / sp99
    od, _ = od_and_signed(eval_images[0], m_src, bg_od_ln)
    mode, offset = inverse_od_offset(eval_images[0], od, bg_od_ln)
    normalized = [normalize_patch(im, m_src, reference.matrix, scale, bg_od_ln, offset) for im in eval_images]
    info = dict(source_p99_H=float(sp99[0]), source_p99_E=float(sp99[1]), p99_pixels_H=counts[0],
                p99_pixels_E=counts[1], reference_p99_H=float(reference.p99[0]), reference_p99_E=float(reference.p99[1]),
                scale_H=float(scale[0]), scale_E=float(scale[1]), p99_invalid=not p99_valid(sp99),
                n_p99_patches=len(p99_images), inverse_od_mode=mode)
    return normalized, info


def evaluate_selection(selection: dict | str | Path, wsi_path=None, dataset: str | None = None,
                       reference_dir=None, matrix=None, log=print) -> dict:
    """Evaluate the output of `python -m stainselect` (selection_result.json or its dict).

    The source P99 uses the retained selection patches; the metrics use the 60 held-out evaluation
    patches of the paper protocol. `matrix` overrides the selected matrix (e.g. to evaluate another one).
    """
    if not isinstance(selection, dict):
        selection = json.loads(Path(selection).read_text(encoding="utf-8"))
    sampling = selection["sampling"]
    if sampling.get("protocol") != "paper" or not selection.get("evaluation_patches"):
        raise ValueError("Evaluation needs the held-out evaluation patches of --protocol paper")
    dataset = dataset or sampling["dataset"]
    wsi_id = sampling["wsi_id"]
    estimator = selection["estimator"]
    reference = load_reference(dataset, estimator, reference_dir)
    m_src = np.asarray(matrix if matrix is not None else selection["selected_matrix"], float)
    bg_ln = np.asarray(selection["background_od_log10"], float) * np.log(10.)
    retained = {int(name.rsplit("_", 1)[-1]) for name in selection["retained_patches"]}
    p99_rows = [r for r in selection["sampled_patches"] if int(r["grid_index"]) in retained]
    eval_rows = sorted(selection["evaluation_patches"], key=lambda r: int(r["grid_index"]))

    t0 = time.perf_counter()
    with open_slide(Path(wsi_path or selection["wsi"])) as reader:
        eval_images = [read_patch_rgb(reader, r) for r in eval_rows]
        p99_images = [read_patch_rgb(reader, r) for r in p99_rows]
    log(f"[evaluate] {dataset}/{wsi_id} {estimator}: {len(eval_rows)} evaluation patches, "
        f"P99 on {len(p99_rows)} retained patches")
    normalized, info = normalize_wsi_patches(m_src, eval_images, p99_images, bg_ln, reference)
    grids = [int(r["grid_index"]) for r in eval_rows]
    patch_rows, wsi_row = evaluate_patches(dataset, wsi_id, grids, eval_images, normalized, reference)
    wsi_row = dict(dataset=dataset, wsi_id=wsi_id, estimator=estimator, **wsi_row, **info,
                   seconds=round(time.perf_counter() - t0, 1))
    return dict(wsi=wsi_row, patches=patch_rows, normalized=normalized, grid_indices=grids)
