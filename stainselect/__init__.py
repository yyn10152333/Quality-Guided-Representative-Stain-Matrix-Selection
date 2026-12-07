"""Representative WSI stain-matrix selection (proposed method)."""

import os

# Single-threaded BLAS/torch, as in the paper runs (keeps floating-point results reproducible).
# Set before numpy/torch are imported; existing values are respected.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from .selection import select_from_matrices, select_wsi_matrix  # noqa: E402

__all__ = ["select_wsi_matrix", "select_from_matrices"]
