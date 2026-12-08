"""Frozen colour references of the paper (one per dataset).

`references/<DATASET>.json` holds, for each backbone, the reference stain matrix M_ref and the reference
H/E P99 used for normalization, plus the pooled mean CIELAB colour of the reference tissue.
`references/<DATASET>_pixels.npz` holds the two fixed RGB pixel samples drawn from the 10 reference
images: the target sample of the sliced Wasserstein distance (8192 pixels) and the sample of the H/E
abundance reference distribution (10 % of the tissue pixels with mean OD > 0.1).
These are exactly the quantities the paper's metrics use; the reference images themselves are listed
by name and SHA-256 in the JSON file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from stainselect.color import append_residual_vector, rgb_to_od, solve_concentrations

from .metrics import lab_of_pixels

REFERENCE_DIR = Path(__file__).resolve().parents[1] / "references"


@dataclass
class Reference:
    dataset: str
    estimator: str
    matrix: np.ndarray          # 3 x 3 reference stain matrix (H, E, residual)
    p99: np.ndarray             # reference P99 of H and E
    mean_lab: np.ndarray        # pooled mean CIELAB of the reference tissue
    swd_target_lab: np.ndarray  # N x 3 CIELAB target sample of the sliced Wasserstein distance
    he_reference: dict          # H/E abundance reference distribution (clipped, sorted) + its statistics


def he_reference_distribution(rgb_pixels: np.ndarray, matrix) -> dict:
    """H/E abundances of the reference pixels under M_ref, clipped to their 5-95 percentiles."""
    od = rgb_to_od(np.asarray(rgb_pixels, np.uint8).reshape(-1, 1, 3)).reshape(-1, 3).T
    he = solve_concentrations(od, append_residual_vector(np.asarray(matrix, float))).T[:, :2]
    h, e = he[:, 0], he[:, 1]
    h_q05, h_q95 = np.percentile(h, [5, 95])
    e_q05, e_q95 = np.percentile(e, [5, 95])
    h, e = np.clip(h, h_q05, h_q95), np.clip(e, e_q05, e_q95)
    return dict(h_sorted=np.sort(h), e_sorted=np.sort(e), h_target_mean=float(np.mean(h)),
                e_target_mean=float(np.mean(e)), h_target_q05=float(h_q05), h_target_q95=float(h_q95),
                e_target_q05=float(e_q05), e_target_q95=float(e_q95), n_pixels=int(len(h)))


def load_reference(dataset: str, estimator: str, reference_dir: Path | None = None) -> Reference:
    folder = Path(reference_dir) if reference_dir else REFERENCE_DIR
    path = folder / f"{dataset}.json"
    if not path.is_file():
        raise FileNotFoundError(f"No frozen reference for dataset {dataset!r} ({path})")
    profile = json.loads(path.read_text(encoding="utf-8"))
    if estimator not in profile["estimators"]:
        raise KeyError(f"Reference {dataset} has no profile for estimator {estimator!r}")
    entry = profile["estimators"][estimator]
    pixels = np.load(folder / profile["pixel_samples"]["file"])
    matrix = np.asarray(entry["matrix"], float)
    swd_rgb = pixels["swd_target_rgb"]
    return Reference(dataset=dataset, estimator=estimator, matrix=matrix,
                     p99=np.asarray(entry["reference_p99"], float),
                     mean_lab=np.asarray(profile["mean_lab"], float),
                     swd_target_lab=lab_of_pixels(swd_rgb.reshape(-1, 1, 3), np.arange(len(swd_rgb))),
                     he_reference=he_reference_distribution(pixels["he_reference_rgb"], matrix))
