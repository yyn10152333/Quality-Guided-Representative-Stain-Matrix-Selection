"""Traditional watershed-based nuclei extraction.

This replaces the old HoVer-Net dependency for matrix selection. The masks are
used for coarse ROI filtering and H/E score calculation, so the target is stable
structure cues rather than perfect nuclear boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np

from .color_space import EPS, rgb_to_od, tissue_mask

DEFAULT_HEMATOXYLIN = np.array([0.650, 0.704, 0.286], dtype=np.float64)


@dataclass
class NucleiSegmentationConfig:
    min_area: int = 30
    max_area: int | None = 2500
    smooth_sigma: float = 0.8
    min_distance: int = 5
    tissue_min_mean_od: float = 0.05
    stain_channel: str = "hed"
    threshold_method: str = "otsu"
    clahe_clip_limit: float = 0.01
    opening_radius: int = 1
    closing_radius: int = 1
    min_solidity: float = 0.55
    max_eccentricity: float = 0.98
    color_lower_percentile: float = 1.0
    color_upper_percentile: float = 99.0


@dataclass
class NucleiMask:
    nuclei: np.ndarray
    cytoplasm: np.ndarray
    tissue: np.ndarray
    labels: np.ndarray
    sizes: np.ndarray


def hematoxylin_proxy(image: np.ndarray, method: str = "hed") -> np.ndarray:
    if method == "hed":
        try:
            from skimage import color
        except Exception as exc:  # pragma: no cover - dependency dependent
            raise RuntimeError("HED hematoxylin extraction requires scikit-image.") from exc
        h = color.rgb2hed(image)[:, :, 0]
        return np.maximum(h, 0.0).astype(np.float64)
    od = rgb_to_od(image)
    h = od @ (DEFAULT_HEMATOXYLIN / np.linalg.norm(DEFAULT_HEMATOXYLIN))
    return h.astype(np.float64)


def _normalize_channel(channel: np.ndarray, mask: np.ndarray) -> np.ndarray:
    values = channel[mask]
    if values.size == 0:
        return np.zeros_like(channel, dtype=np.float64)
    low, high = np.percentile(values, [1, 99])
    if high <= low:
        return np.zeros_like(channel, dtype=np.float64)
    return np.clip((channel - low) / (high - low), 0.0, 1.0)


def _threshold_values(values: np.ndarray, method: str) -> float:
    try:
        from skimage import filters
    except Exception as exc:  # pragma: no cover - dependency dependent
        raise RuntimeError("Nuclei thresholding requires scikit-image.") from exc
    if values.size == 0:
        return float("inf")
    if method == "otsu":
        return float(filters.threshold_otsu(values))
    if method == "yen":
        return float(filters.threshold_yen(values))
    if method == "li":
        return float(filters.threshold_li(values))
    if method == "multiotsu":
        try:
            return float(filters.threshold_multiotsu(values, classes=3)[-1])
        except ValueError:
            return float(filters.threshold_otsu(values))
    raise ValueError(f"Unknown nuclei threshold method: {method}")


def segment_nuclei_watershed(
    image: np.ndarray,
    bg_od: np.ndarray | None = None,
    config: NucleiSegmentationConfig | None = None,
) -> NucleiMask:
    """Segment nuclei by OD thresholding, distance transform, and watershed."""

    cfg = config or NucleiSegmentationConfig()
    try:
        from scipy import ndimage as ndi
        from skimage import exposure, feature, measure, morphology, segmentation
    except Exception as exc:  # pragma: no cover - dependency dependent
        raise RuntimeError(
            "Watershed segmentation requires scipy and scikit-image. "
            "Install python_refactor/requirements.txt."
        ) from exc

    tissue = tissue_mask(image, bg_od=bg_od, min_mean_od=cfg.tissue_min_mean_od)
    h_channel = hematoxylin_proxy(image, method=cfg.stain_channel)
    h_channel = _normalize_channel(h_channel, tissue)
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
    peak_coords = feature.peak_local_max(
        distance,
        labels=nuclei_seed,
        min_distance=cfg.min_distance,
        exclude_border=False,
    )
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
    labels = measure.label(labels > 0)
    props = measure.regionprops(labels)
    keep = set()
    for prop in props:
        if prop.area < cfg.min_area:
            continue
        if cfg.max_area is not None and prop.area > cfg.max_area:
            continue
        if prop.solidity < cfg.min_solidity:
            continue
        if prop.eccentricity > cfg.max_eccentricity:
            continue
        keep.add(prop.label)
    if keep:
        labels = np.where(np.isin(labels, list(keep)), labels, 0)
    else:
        labels = np.zeros_like(labels)
    labels = measure.label(labels > 0)
    props = measure.regionprops(labels)
    sizes = np.array([prop.area for prop in props], dtype=np.float64)
    nuclei = labels > 0
    cytoplasm = tissue & ~nuclei
    return NucleiMask(nuclei=nuclei, cytoplasm=cytoplasm, tissue=tissue, labels=labels, sizes=sizes)


def segment_nuclei(
    image: np.ndarray,
    bg_od: np.ndarray | None = None,
    config: NucleiSegmentationConfig | None = None,
    backend: str = "watershed",
) -> NucleiMask:
    """Dispatch nuclei segmentation to the requested backend."""

    if backend == "watershed":
        return segment_nuclei_watershed(image, bg_od=bg_od, config=config)
    if backend in {"cellpose", "stardist"}:
        raise NotImplementedError(f"{backend} backend is not implemented yet.")
    raise ValueError(f"Unknown nuclei backend: {backend}")


def fwhm_range(values: np.ndarray, bin_width: float = 50.0, lower_from_zero: bool = True) -> tuple[float, float]:
    """Estimate the full-width-at-half-maximum range of a size distribution."""

    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if arr.size == 0:
        return 0.0, float("inf")
    if arr.min() == arr.max():
        return 0.0 if lower_from_zero else float(arr.min()), float(arr.max())
    bins = np.arange(arr.min(), arr.max() + bin_width, bin_width)
    if bins.size < 3:
        bins = np.linspace(arr.min(), arr.max(), 11)
    counts, edges = np.histogram(arr, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2.0
    peak = int(np.argmax(counts))
    half = counts[peak] * 0.5
    left = int(np.argmin(np.abs(counts[: peak + 1] - half)))
    right_rel = int(np.argmin(np.abs(counts[peak:] - half)))
    right = peak + right_rel
    left_x = centers[left]
    right_x = centers[right]
    return (0.0 if lower_from_zero else float(left_x), float(right_x))


def filter_by_nucleus_size(
    sizes: np.ndarray,
    size_range: tuple[float, float],
    min_ratio: float = 0.7,
    min_nuclei: int = 1,
) -> bool:
    arr = np.asarray(sizes, dtype=np.float64)
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if arr.size < min_nuclei:
        return False
    low, high = size_range
    ratio = np.mean((arr >= low) & (arr <= high))
    return bool(ratio >= min_ratio)


def derive_nuclear_color_bounds(
    images: list[np.ndarray],
    masks: list[np.ndarray],
    lower_percentile: float = 1.0,
    upper_percentile: float = 99.0,
) -> tuple[np.ndarray, np.ndarray]:
    lows = []
    highs = []
    for image, mask in zip(images, masks):
        pixels = np.asarray(image)[np.asarray(mask, dtype=bool)]
        if pixels.size == 0:
            continue
        lows.append(np.percentile(pixels, lower_percentile, axis=0))
        highs.append(np.percentile(pixels, upper_percentile, axis=0))
    if not lows:
        return np.zeros(3, dtype=np.float64), np.full(3, 255.0, dtype=np.float64)
    return np.min(np.vstack(lows), axis=0), np.median(np.vstack(highs), axis=0)


def augment_nuclei_by_color(
    image: np.ndarray,
    base_nuclei: np.ndarray,
    tissue: np.ndarray,
    lower_rgb: np.ndarray,
    upper_rgb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Add pixels whose RGB lies in the WSI-level nuclear color range."""

    rgb = np.asarray(image)
    lower = np.asarray(lower_rgb).reshape(1, 1, 3)
    upper = np.asarray(upper_rgb).reshape(1, 1, 3)
    in_range = np.all((rgb >= lower) & (rgb <= upper), axis=2)
    nuclei = np.asarray(base_nuclei, dtype=bool) | (np.asarray(tissue, dtype=bool) & ~base_nuclei & in_range)
    cytoplasm = np.asarray(tissue, dtype=bool) & ~nuclei
    return nuclei, cytoplasm
