"""Watershed nuclei segmentation and H/E structural regions used for candidate scoring."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from .color import tissue_mask


@dataclass(frozen=True)
class NucleiSegmentationConfig:
    min_area: int = 30
    max_area: int | None = 1200
    smooth_sigma: float = 0.8
    min_distance: int = 5
    tissue_min_mean_od: float = 0.05
    stain_channel: str = "hed"
    threshold_method: str = "multiotsu"
    clahe_clip_limit: float = 0.01
    opening_radius: int = 1
    closing_radius: int = 1
    min_solidity: float = 0.55
    max_eccentricity: float = 0.98
    color_lower_percentile: float = 1.0
    color_upper_percentile: float = 99.0


NUCLEI_CONFIG = NucleiSegmentationConfig()  # frozen paper setting (identical for all estimators)


@dataclass
class NucleiMask:
    nuclei: np.ndarray
    cytoplasm: np.ndarray
    tissue: np.ndarray
    labels: np.ndarray
    sizes: np.ndarray


def _hematoxylin_proxy(image: np.ndarray) -> np.ndarray:
    from skimage import color
    return np.maximum(color.rgb2hed(image)[:, :, 0], 0.0).astype(np.float64)


def _normalize_channel(channel: np.ndarray, mask: np.ndarray) -> np.ndarray:
    values = channel[mask]
    if values.size == 0:
        return np.zeros_like(channel, dtype=np.float64)
    low, high = np.percentile(values, [1, 99])
    if high <= low:
        return np.zeros_like(channel, dtype=np.float64)
    return np.clip((channel - low) / (high - low), 0.0, 1.0)


def _threshold_values(values: np.ndarray, method: str) -> float:
    from skimage import filters
    if values.size == 0:
        return float("inf")
    if method == "otsu":
        return float(filters.threshold_otsu(values))
    if method == "multiotsu":
        try:
            return float(filters.threshold_multiotsu(values, classes=3)[-1])
        except ValueError:
            return float(filters.threshold_otsu(values))
    raise ValueError(f"Unknown nuclei threshold method: {method}")


def segment_nuclei(image: np.ndarray, bg_od: np.ndarray | None = None,
                   config: NucleiSegmentationConfig = NUCLEI_CONFIG) -> NucleiMask:
    """Nuclei by HED-hematoxylin thresholding, distance transform and watershed."""
    from scipy import ndimage as ndi
    from skimage import exposure, feature, measure, morphology, segmentation

    cfg = config
    tissue = tissue_mask(image, bg_od=bg_od, min_mean_od=cfg.tissue_min_mean_od)
    if cfg.stain_channel != "hed":
        raise ValueError("Only the 'hed' hematoxylin channel is supported")
    h_channel = _normalize_channel(_hematoxylin_proxy(image), tissue)
    if cfg.clahe_clip_limit > 0:
        h_channel = exposure.equalize_adapthist(h_channel, clip_limit=cfg.clahe_clip_limit)
    if cfg.smooth_sigma > 0:
        h_channel = ndi.gaussian_filter(h_channel, cfg.smooth_sigma)
    values = h_channel[tissue]
    if values.size == 0:
        empty = np.zeros(image.shape[:2], dtype=bool)
        return NucleiMask(empty, empty, empty, np.zeros_like(empty, dtype=np.int32), np.array([]))

    threshold = _threshold_values(values, cfg.threshold_method)
    nuclei_seed = (h_channel >= threshold) & tissue
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        nuclei_seed = morphology.remove_small_objects(nuclei_seed, cfg.min_area)
        nuclei_seed = morphology.remove_small_holes(nuclei_seed, cfg.min_area)
    if cfg.opening_radius > 0:
        nuclei_seed = morphology.opening(nuclei_seed, morphology.disk(cfg.opening_radius))
    if cfg.closing_radius > 0:
        nuclei_seed = morphology.closing(nuclei_seed, morphology.disk(cfg.closing_radius))

    distance = ndi.distance_transform_edt(nuclei_seed)
    peak_coords = feature.peak_local_max(distance, labels=nuclei_seed, min_distance=cfg.min_distance,
                                         exclude_border=False)
    markers = np.zeros_like(distance, dtype=np.int32)
    if peak_coords.size:
        markers[tuple(peak_coords.T)] = np.arange(1, peak_coords.shape[0] + 1, dtype=np.int32)
    if markers.max() == 0:
        labels = measure.label(nuclei_seed)
    else:
        labels = segmentation.watershed(-distance, markers, mask=nuclei_seed)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        labels = morphology.remove_small_objects(labels, cfg.min_area)
    labels, _, _ = segmentation.relabel_sequential(labels)
    keep = set()
    for prop in measure.regionprops(labels):
        if prop.area < cfg.min_area:
            continue
        if cfg.max_area is not None and prop.area > cfg.max_area:
            continue
        if prop.solidity < cfg.min_solidity:
            continue
        if prop.eccentricity > cfg.max_eccentricity:
            continue
        keep.add(prop.label)
    labels = np.where(np.isin(labels, list(keep)), labels, 0) if keep else np.zeros_like(labels)
    labels, _, _ = segmentation.relabel_sequential(labels)
    sizes = np.array([prop.area for prop in measure.regionprops(labels)], dtype=np.float64)
    nuclei = labels > 0
    return NucleiMask(nuclei=nuclei, cytoplasm=tissue & ~nuclei, tissue=tissue, labels=labels, sizes=sizes)


def derive_nuclear_color_bounds(images: list[np.ndarray], masks: list[np.ndarray], lower_percentile: float = 1.0,
                                upper_percentile: float = 99.0) -> tuple[np.ndarray, np.ndarray]:
    """WSI-level nuclear RGB range: min of per-patch lower percentiles, median of upper percentiles."""
    lows, highs = [], []
    for image, mask in zip(images, masks):
        pixels = np.asarray(image)[np.asarray(mask, dtype=bool)]
        if pixels.size == 0:
            continue
        lows.append(np.percentile(pixels, lower_percentile, axis=0))
        highs.append(np.percentile(pixels, upper_percentile, axis=0))
    if not lows:
        return np.zeros(3, dtype=np.float64), np.full(3, 255.0, dtype=np.float64)
    return np.min(np.vstack(lows), axis=0), np.median(np.vstack(highs), axis=0)


def augment_nuclei_by_color(image, base_nuclei, tissue, lower_rgb, upper_rgb) -> tuple[np.ndarray, np.ndarray]:
    """H region = segmented nuclei + tissue pixels inside the WSI nuclear colour range; E region = rest of tissue."""
    rgb = np.asarray(image)
    lower = np.asarray(lower_rgb).reshape(1, 1, 3)
    upper = np.asarray(upper_rgb).reshape(1, 1, 3)
    in_range = np.all((rgb >= lower) & (rgb <= upper), axis=2)
    nuclei = np.asarray(base_nuclei, dtype=bool) | (np.asarray(tissue, dtype=bool) & ~base_nuclei & in_range)
    cytoplasm = np.asarray(tissue, dtype=bool) & ~nuclei
    return nuclei, cytoplasm
