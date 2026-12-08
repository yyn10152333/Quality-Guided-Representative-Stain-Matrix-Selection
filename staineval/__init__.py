"""Evaluation protocol of the paper: colour normalization with a selected WSI matrix and the 7 metrics."""

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from .evaluate import evaluate_selection, normalize_wsi_patches  # noqa: E402
from .metrics import evaluate_patches  # noqa: E402
from .reference import load_reference  # noqa: E402

__all__ = ["evaluate_selection", "normalize_wsi_patches", "evaluate_patches", "load_reference"]
