"""The seven evaluation metrics of the paper.

Per evaluation patch (then averaged over the patches of the WSI):
  d_lab      ||mean Lab of the normalized tissue - mean Lab of the reference tissue||  (lower is better)
  d_he       H/E abundance Wasserstein distance to the reference distribution          (lower is better)
  ssim_gray  SSIM between source and normalized grayscale images                       (higher is better)
  psnr_gray  PSNR between source and normalized grayscale images                       (higher is better)
Per WSI:
  swd_lab    sliced Wasserstein distance (CIELAB) between the pooled normalized pixels and the reference
             target sample                                                             (lower is better)
  icdp_rho   Spearman correlation of the pairwise DeltaE00 distances between patch mean colours before and
             after normalization (intra-WSI colour-difference preservation)            (higher is better)
  icdp_stress  normalized stress of the same distances                                 (lower is better)

Tissue: mean OD > 0.05 (CIELAB metrics; D_HE uses mean OD > 0.1). CIELAB: skimage, D65.
All sampling uses fixed seeds derived from (dataset, wsi_id, grid index), so results are deterministic.
"""

from __future__ import annotations

import hashlib
import math

import cv2
import numpy as np
from scipy.stats import spearmanr
from skimage.color import deltaE_ciede2000, rgb2lab

from stainselect.color import append_residual_vector, rgb_to_od, solve_concentrations, tissue_mask

# Frozen settings (paper).
DESCRIPTOR_PIXELS = 50000      # evenly spaced tissue pixels for a patch mean Lab
SWD_DIRECTIONS = 64
SWD_SEED = 20261112
SWD_PIXELS_PER_PATCH = 1024
WSI_SWD_MAX_PIXELS = 8192
GRAY_MAX_SIZE = 512            # SSIM / PSNR on grayscale images resized to <= 512 px
HE_OD_THRESHOLD = 0.1
EPS = 1e-12
HE_EPS = 1e-8

PATCH_METRICS = ("d_lab", "d_he", "ssim_gray", "psnr_gray")
WSI_METRICS = ("d_lab", "swd_lab", "d_he", "icdp_rho", "icdp_stress", "ssim_gray", "psnr_gray")


# ------------------------------------------------------------------------------------------- helpers

def stable_seed(*parts: object) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode("utf8")).digest()
    return int.from_bytes(digest[:8], "little")


def project_directions(count: int = SWD_DIRECTIONS, seed: int = SWD_SEED) -> np.ndarray:
    directions = np.random.default_rng(seed).normal(size=(count, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return directions


def pixel_indices(mask: np.ndarray, n_samples: int, seed: int) -> np.ndarray:
    ids = np.flatnonzero(np.asarray(mask, bool).ravel())
    if len(ids) == 0:
        raise ValueError("No tissue pixels")
    if n_samples > 0 and len(ids) > n_samples:
        ids = np.sort(np.random.default_rng(seed).choice(ids, n_samples, replace=False))
    return ids


def lab_of_pixels(rgb: np.ndarray, flat_indices: np.ndarray) -> np.ndarray:
    """skimage CIELAB of selected RGB pixels -> N x 3."""
    pix = np.asarray(rgb, dtype=np.uint8).reshape(-1, 3)[flat_indices]
    if len(pix) == 0:
        return np.empty((0, 3), np.float64)
    return rgb2lab(pix[np.newaxis, :, :] / 255.0)[0].astype(np.float64)


def cap_sample(arr: np.ndarray, n: int, seed: int) -> np.ndarray:
    if len(arr) <= n:
        return arr
    ix = np.random.default_rng(seed).choice(len(arr), size=n, replace=False)
    return arr[np.sort(ix)]


def finite_mean(values) -> float:
    x = np.asarray(list(values), dtype=float)
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else math.nan


# --------------------------------------------------------------------------------- CIELAB metrics

def mean_lab(rgb: np.ndarray, mask: np.ndarray, max_pixels: int = DESCRIPTOR_PIXELS) -> np.ndarray:
    """Mean CIELAB over the tissue mask (evenly spaced subsample of at most max_pixels pixels)."""
    ids = np.flatnonzero(np.asarray(mask, bool).ravel())
    if max_pixels and len(ids) > max_pixels:
        ids = ids[np.linspace(0, len(ids) - 1, max_pixels, dtype=np.int64)]
    if len(ids) == 0:
        return np.full(3, np.nan)
    return lab_of_pixels(rgb, ids).mean(axis=0)


def swd_lab(a: np.ndarray, b: np.ndarray, directions: np.ndarray) -> float:
    """Sliced 1-Wasserstein distance between two CIELAB samples."""
    pa = np.sort(np.asarray(a, np.float64) @ directions.T, axis=0)
    pb = np.sort(np.asarray(b, np.float64) @ directions.T, axis=0)
    if len(a) == len(b):
        return float(np.mean(np.abs(pa - pb)))
    n = max(len(a), len(b))
    q = (np.arange(n) + 0.5) / n
    qa = (np.arange(len(a)) + 0.5) / len(a)
    qb = (np.arange(len(b)) + 0.5) / len(b)
    d = sum(float(np.mean(np.abs(np.interp(q, qa, pa[:, k]) - np.interp(q, qb, pb[:, k]))))
            for k in range(len(directions)))
    return d / len(directions)


def icdp(src_desc: np.ndarray, norm_desc: np.ndarray) -> dict:
    """Intra-WSI colour-difference preservation from per-patch mean Lab descriptors (rows aligned)."""
    src_desc, norm_desc = np.asarray(src_desc, np.float64), np.asarray(norm_desc, np.float64)
    keep = np.isfinite(src_desc).all(axis=1) & np.isfinite(norm_desc).all(axis=1)
    if keep.sum() < 3:
        return dict(icdp_rho=math.nan, icdp_stress=math.nan, icdp_alpha=math.nan, icdp_patches=int(keep.sum()))
    i, j = np.triu_indices(int(keep.sum()), k=1)
    d_src = np.asarray(deltaE_ciede2000(src_desc[keep][i], src_desc[keep][j]), np.float64)
    d_norm = np.asarray(deltaE_ciede2000(norm_desc[keep][i], norm_desc[keep][j]), np.float64)
    if d_src.size < 2 or np.std(d_src) <= EPS or np.std(d_norm) <= EPS:
        rho = math.nan
    else:
        value = spearmanr(d_src, d_norm).correlation
        rho = float(value) if value is not None else math.nan
    alpha = float(d_norm @ d_src) / (float(d_norm @ d_norm) + EPS)
    stress = float(np.linalg.norm(alpha * d_norm - d_src) / (np.linalg.norm(d_src) + EPS))
    return dict(icdp_rho=rho, icdp_stress=stress, icdp_alpha=alpha, icdp_patches=int(keep.sum()))


# ------------------------------------------------------------------------------- SSIM / PSNR

def gray_image(rgb: np.ndarray, max_size: int = GRAY_MAX_SIZE) -> np.ndarray:
    """Grayscale as OpenCV reads an RGB PNG (cv2.IMREAD_GRAYSCALE), area-resized to <= max_size."""
    ok, buf = cv2.imencode(".png", cv2.cvtColor(np.asarray(rgb, np.uint8), cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("PNG encoding failed")
    gray = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if max_size and max(gray.shape[:2]) > max_size:
        scale = float(max_size) / float(max(gray.shape[:2]))
        size = (max(1, int(round(gray.shape[1] * scale))), max(1, int(round(gray.shape[0] * scale))))
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    return gray.astype(np.float32)


def psnr_value(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return math.inf if mse == 0 else float(20.0 * math.log10(255.0 / math.sqrt(mse)))


def ssim_value(a: np.ndarray, b: np.ndarray) -> float:
    x, y = a.astype(np.float64), b.astype(np.float64)
    mu_x, mu_y = cv2.GaussianBlur(x, (11, 11), 1.5), cv2.GaussianBlur(y, (11, 11), 1.5)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sigma_x2 = cv2.GaussianBlur(x * x, (11, 11), 1.5) - mu_x2
    sigma_y2 = cv2.GaussianBlur(y * y, (11, 11), 1.5) - mu_y2
    sigma_xy = cv2.GaussianBlur(x * y, (11, 11), 1.5) - mu_xy
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    score = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / ((mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2))
    return float(np.mean(score))


# ----------------------------------------------------------------------------------------- D_HE

def wasserstein1_presorted(u: np.ndarray, v_sorted: np.ndarray) -> float:
    """Exact 1-D Wasserstein-1 distance between empirical samples (v already sorted)."""
    u_sorted = np.sort(np.asarray(u, np.float64))
    all_values = np.sort(np.concatenate([u_sorted, v_sorted]), kind="stable")
    deltas = np.diff(all_values)
    q = all_values[:-1]
    u_cdf = np.searchsorted(u_sorted, q, side="right") / len(u_sorted)
    v_cdf = np.searchsorted(v_sorted, q, side="right") / len(v_sorted)
    return float(np.sum(np.abs(u_cdf - v_cdf) * deltas))


def d_he(rgb: np.ndarray, reference_matrix, he_reference: dict) -> float:
    """Mean of the normalized H and E abundance W1 distances to the reference (tissue: mean OD > 0.1)."""
    od_image = rgb_to_od(rgb)
    mask = od_image.mean(axis=2) > HE_OD_THRESHOLD
    if float(mask.mean()) < 0.001:
        mask = np.ones(mask.shape, dtype=bool)
    od = od_image.reshape((-1, 3))[np.flatnonzero(mask.reshape(-1))].T
    he = solve_concentrations(od, append_residual_vector(np.asarray(reference_matrix, float))).T[:, :2]
    ref = he_reference
    h = np.clip(he[:, 0], ref["h_target_q05"], ref["h_target_q95"])
    e = np.clip(he[:, 1], ref["e_target_q05"], ref["e_target_q95"])
    h_norm = wasserstein1_presorted(h, ref["h_sorted"]) / (abs(ref["h_target_mean"]) + HE_EPS)
    e_norm = wasserstein1_presorted(e, ref["e_sorted"]) / (abs(ref["e_target_mean"]) + HE_EPS)
    return 0.5 * (h_norm + e_norm)


# ------------------------------------------------------------------------------------- per WSI

def evaluate_patches(dataset: str, wsi_id: str, grid_indices, sources, normalized, reference) -> tuple[list, dict]:
    """Metrics for one WSI. `sources` / `normalized` are aligned lists of RGB uint8 patches.

    Returns (per-patch rows, WSI row). `dataset`, `wsi_id` and the grid indices seed the pixel samples.
    """
    directions = project_directions()
    rows, mu_src, mu_norm, lab_norm = [], [], [], []
    for grid, src, norm in zip(grid_indices, sources, normalized):
        src_mask, norm_mask = tissue_mask(src), tissue_mask(norm)
        mu_s, mu_n = mean_lab(src, src_mask), mean_lab(norm, norm_mask)
        mu_src.append(mu_s)
        mu_norm.append(mu_n)
        ix = pixel_indices(src_mask, SWD_PIXELS_PER_PATCH, stable_seed(dataset, wsi_id, grid, "original-mask", SWD_SEED))
        lab_norm.append(lab_of_pixels(norm, ix))
        g_src, g_norm = gray_image(src), gray_image(norm)
        rows.append(dict(grid_index=int(grid),
                         d_lab=float(np.linalg.norm(mu_n - reference.mean_lab)) if np.isfinite(mu_n).all() else math.nan,
                         d_he=d_he(norm, reference.matrix, reference.he_reference),
                         ssim_gray=ssim_value(g_norm, g_src), psnr_gray=psnr_value(g_norm, g_src)))
    wsi = dict(n_eval=len(rows), **{k: finite_mean(r[k] for r in rows) for k in PATCH_METRICS})
    # Pooled SWD: equal pixel share per patch, then a fixed cap.
    share = int(math.ceil(WSI_SWD_MAX_PIXELS / max(1, len(rows))))
    pooled = np.vstack([cap_sample(lab, share, stable_seed("wsi", r["grid_index"])) for lab, r in zip(lab_norm, rows)])
    pooled = cap_sample(pooled, WSI_SWD_MAX_PIXELS, stable_seed(dataset, wsi_id, "wsi-paired"))
    wsi["swd_lab"] = swd_lab(pooled, reference.swd_target_lab, directions)
    wsi.update(icdp(np.vstack(mu_src), np.vstack(mu_norm)))
    return rows, wsi
