"""Structure-aware WSI stain matrix selection and normalization."""

from .color_space import append_residual_vector, od_to_rgb, rgb_to_od
from .stain_estimators import estimate_stain_matrix
from .pipeline import PipelineConfig, run_pipeline

__all__ = [
    "PipelineConfig",
    "append_residual_vector",
    "estimate_stain_matrix",
    "od_to_rgb",
    "rgb_to_od",
    "run_pipeline",
]
