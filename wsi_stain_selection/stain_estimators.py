"""Stain matrix estimators used by the WSI-level selection workflow."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .color_space import (
    EPS,
    append_residual_vector,
    normalize_columns,
    normalize_rows,
    rgb_to_od,
    standardize_brightness,
    subtract_background_od,
)


@dataclass
class EstimatorConfig:
    method: str = "macenko"
    beta: float = 0.15
    alpha: float = 1.0
    vahadane_threshold: float = 0.8
    vahadane_lambda: float = 0.1
    nmf_iterations: int = 250
    acd_iterations: int = 300
    intensity_floor: int = 30
    max_estimator_pixels: int = 200000
    standardize: bool = True
    bcdnet_weights_path: Path | None = None
    bcdnet_repo_dir: Path | None = None
    bcdnet_device: str = "auto"


_BCDNET_MODEL_CACHE = {}


def _prepare_od_pixels(
    image: np.ndarray,
    bg_od: np.ndarray | None,
    beta: float,
    intensity_floor: int,
    max_pixels: int,
    standardize: bool,
) -> np.ndarray:
    rgb = standardize_brightness(image) if standardize else np.asarray(image, dtype=np.uint8)
    od = subtract_background_od(rgb_to_od(rgb), bg_od).reshape((-1, 3))
    rgb_flat = rgb.reshape((-1, 3))
    keep = (od > beta).any(axis=1) & (rgb_flat > intensity_floor).all(axis=1)
    pixels = od[keep]
    if pixels.shape[0] < 10:
        keep = (od > beta).any(axis=1)
        pixels = od[keep]
    if pixels.shape[0] < 3:
        raise ValueError("Not enough stained pixels for stain matrix estimation.")
    if pixels.shape[0] > max_pixels:
        sample_pos = np.linspace(0, pixels.shape[0] - 1, max_pixels, dtype=np.int64)
        pixels = pixels[sample_pos]
    return pixels


def macenko_stain_matrix(
    image: np.ndarray,
    bg_od: np.ndarray | None = None,
    beta: float = 0.15,
    alpha: float = 1.0,
    intensity_floor: int = 30,
    max_estimator_pixels: int = 200000,
    standardize: bool = True,
) -> np.ndarray:
    """Return a 3 x 2 H/E matrix using the Macenko percentile-angle method."""

    od = _prepare_od_pixels(image, bg_od, beta, intensity_floor, max_estimator_pixels, standardize)
    _, vectors = np.linalg.eigh(np.cov(od, rowvar=False))
    vectors = vectors[:, [2, 1]]
    if vectors[0, 0] < 0:
        vectors[:, 0] *= -1
    if vectors[0, 1] < 0:
        vectors[:, 1] *= -1
    theta = od @ vectors
    phi = np.arctan2(theta[:, 1], theta[:, 0])
    min_phi = np.percentile(phi, alpha)
    max_phi = np.percentile(phi, 100.0 - alpha)
    v1 = vectors @ np.array([np.cos(min_phi), np.sin(min_phi)])
    v2 = vectors @ np.array([np.cos(max_phi), np.sin(max_phi)])
    he = np.column_stack([v1, v2]) if v1[0] > v2[0] else np.column_stack([v2, v1])
    return normalize_columns(np.maximum(he, EPS))


def _vahadane_spams(od_pixels: np.ndarray, lamda: float) -> np.ndarray:
    import spams  # type: ignore

    dictionary = spams.trainDL(
        od_pixels.T,
        K=2,
        lambda1=lamda,
        mode=2,
        modeD=0,
        posAlpha=True,
        posD=True,
        verbose=False,
    ).T
    if dictionary[0, 0] < dictionary[1, 0]:
        dictionary = dictionary[[1, 0], :]
    return normalize_rows(dictionary).T


def _vahadane_numpy_nmf(
    od_pixels: np.ndarray,
    init_matrix: np.ndarray,
    iterations: int,
) -> np.ndarray:
    """Small nonnegative matrix-factorization fallback for Vahadane-style OD bases."""

    v = np.maximum(od_pixels.T, EPS)  # 3 x N
    w = np.maximum(normalize_columns(init_matrix), EPS)  # 3 x 2
    h = np.maximum(np.linalg.lstsq(w, v, rcond=None)[0], EPS)  # 2 x N
    for _ in range(iterations):
        h *= (w.T @ v) / np.maximum((w.T @ w) @ h, EPS)
        w *= (v @ h.T) / np.maximum(w @ (h @ h.T), EPS)
        w = np.maximum(normalize_columns(w), EPS)
    he = normalize_columns(w)
    if he[0, 0] < he[0, 1]:
        he = he[:, [1, 0]]
    return he


def vahadane_stain_matrix(
    image: np.ndarray,
    bg_od: np.ndarray | None = None,
    threshold: float = 0.8,
    lamda: float = 0.1,
    nmf_iterations: int = 250,
    beta: float = 0.15,
    alpha: float = 1.0,
    intensity_floor: int = 30,
    max_estimator_pixels: int = 200000,
    standardize: bool = True,
) -> np.ndarray:
    """Return a 3 x 2 H/E matrix using Vahadane sparse bases or an NMF fallback."""

    del threshold  # The OD beta filter is used instead of LAB whiteness for consistency.
    od = _prepare_od_pixels(image, bg_od, beta, intensity_floor, max_estimator_pixels, standardize)
    try:
        return _vahadane_spams(od, lamda)
    except Exception:
        init = macenko_stain_matrix(
            image,
            bg_od=bg_od,
            beta=beta,
            alpha=alpha,
            intensity_floor=intensity_floor,
            max_estimator_pixels=max_estimator_pixels,
            standardize=standardize,
        )
        return _vahadane_numpy_nmf(od, init, nmf_iterations)


def acd_stain_matrix(
    image: np.ndarray,
    bg_od: np.ndarray | None = None,
    beta: float = 0.15,
    intensity_floor: int = 30,
    max_estimator_pixels: int = 200000,
    max_iterations: int = 300,
    standardize: bool = True,
) -> np.ndarray:
    """Return a 3 x 2 H/E matrix using the Adaptive Color Deconvolution objective."""

    from scipy.optimize import minimize

    rgb = standardize_brightness(image) if standardize else np.asarray(image, dtype=np.uint8)
    od = subtract_background_od(rgb_to_od(rgb), bg_od).reshape((-1, 3))
    mean_od = od.mean(axis=1)
    upper_od = -np.log(max(float(intensity_floor), 1.0) / 256.0)
    pixels = od[(mean_od > 0.3) & (mean_od < upper_od)]
    if pixels.shape[0] < 3:
        pixels = _prepare_od_pixels(image, bg_od, beta, intensity_floor, max_estimator_pixels, standardize)
    elif pixels.shape[0] > max_estimator_pixels:
        sample_pos = np.linspace(0, pixels.shape[0] - 1, max_estimator_pixels, dtype=np.int64)
        pixels = pixels[sample_pos]

    init_alpha = np.asarray([0.294, 0.110, 0.894], dtype=np.float64)
    init_beta = np.asarray([0.750, 0.088, 0.425], dtype=np.float64)
    x0 = np.concatenate([init_alpha, init_beta, [1.0, 1.0]])

    def deconvolution_matrix(x: np.ndarray) -> np.ndarray:
        alpha = x[:3]
        beta_vec = x[3:6]
        stain_rows = np.stack(
            (
                np.cos(alpha) * np.sin(beta_vec),
                np.cos(alpha) * np.cos(beta_vec),
                np.sin(alpha),
            ),
            axis=1,
        )
        return np.linalg.inv(stain_rows)

    def objective(x: np.ndarray) -> float:
        try:
            cd_mat = deconvolution_matrix(x)
        except np.linalg.LinAlgError:
            return 1e12
        weights = np.asarray([x[6], x[7], 1.0], dtype=np.float64)
        separated = (pixels @ cd_mat) * weights
        if not np.isfinite(separated).all():
            return 1e12
        h, e, residual = separated.T
        overlap = 2.0 * h * e / np.maximum(h * h + e * e, EPS)
        l_p1 = np.mean(residual * residual)
        l_p2 = np.mean(overlap)
        l_b = ((1.0 - 0.6) * np.mean(h) - 0.6 * np.mean(e)) ** 2
        l_e = (0.5 - np.mean(separated)) ** 2
        value = l_p1 + 0.002 * l_p2 + 10.0 * l_b + l_e
        return float(value) if np.isfinite(value) else 1e12

    result = minimize(
        objective,
        x0,
        method="L-BFGS-B",
        options={"maxiter": max_iterations, "ftol": 1e-7},
    )
    cd_mat = deconvolution_matrix(result.x)
    stain_matrix = np.linalg.inv(cd_mat).T[:, :2]
    return normalize_columns(np.maximum(stain_matrix, EPS))


def bcdnet_stain_matrix(
    image: np.ndarray,
    weights_path: Path | None = None,
    repo_dir: Path | None = None,
    device: str = "auto",
) -> np.ndarray:
    """Return a 3 x 2 H/E matrix using the bundled BCD-Net matrix network."""

    root = Path(__file__).resolve().parents[1]
    repo = repo_dir or root / "third_party" / "BCD-Net"
    weights = weights_path or repo / "weights" / "best.pt"
    if not weights.exists():
        raise FileNotFoundError(
            f"BCD-Net weights not found: {weights}. "
            "Place the pretrained state dictionary at this path or pass --bcdnet-weights-path."
        )

    cache_key = (str(weights.resolve()), str(repo.resolve()), device)
    if cache_key not in _BCDNET_MODEL_CACHE:
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        code_dir = repo / "code"
        if str(code_dir) not in sys.path:
            sys.path.insert(0, str(code_dir))
        try:
            import torch
            from models import BCDnet
            from utils import rgb2od
        except Exception as exc:
            raise RuntimeError("BCD-Net requires torch and torchvision.") from exc

        torch_device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else "cpu" if device == "auto" else device)
        model = BCDnet(cnet_name="unet_64_6", mnet_name="mobilenetv3s_50").to(torch_device)
        state = torch.load(weights, map_location=torch_device)
        model.load_state_dict(state)
        model.eval()
        _BCDNET_MODEL_CACHE[cache_key] = (torch, rgb2od, model, torch_device)

    torch, rgb2od, model, torch_device = _BCDNET_MODEL_CACHE[cache_key]
    rgb = np.asarray(image, dtype=np.float32).transpose(2, 0, 1)
    tensor = torch.from_numpy(rgb).unsqueeze(0).to(torch_device)
    with torch.no_grad():
        od = rgb2od(tensor)
        matrix, _var = model.mnet(od)
    he = matrix.squeeze(0).detach().cpu().numpy().astype(np.float64)
    return normalize_columns(np.maximum(he, EPS))


def estimate_stain_matrix(
    image: np.ndarray,
    method: str = "macenko",
    bg_od: np.ndarray | None = None,
    config: EstimatorConfig | None = None,
    with_residual: bool = False,
) -> np.ndarray:
    """Estimate a 3 x 2 or 3 x 3 stain matrix from one patch."""

    cfg = config or EstimatorConfig(method=method)
    method_name = method.lower()
    if method_name in {"mac", "macenko"}:
        he = macenko_stain_matrix(
            image,
            bg_od=bg_od,
            beta=cfg.beta,
            alpha=cfg.alpha,
            intensity_floor=cfg.intensity_floor,
            max_estimator_pixels=cfg.max_estimator_pixels,
            standardize=cfg.standardize,
        )
    elif method_name in {"vah", "vahadane"}:
        he = vahadane_stain_matrix(
            image,
            bg_od=bg_od,
            threshold=cfg.vahadane_threshold,
            lamda=cfg.vahadane_lambda,
            nmf_iterations=cfg.nmf_iterations,
            beta=cfg.beta,
            alpha=cfg.alpha,
            intensity_floor=cfg.intensity_floor,
            max_estimator_pixels=cfg.max_estimator_pixels,
            standardize=cfg.standardize,
        )
    elif method_name == "acd":
        he = acd_stain_matrix(
            image,
            bg_od=bg_od,
            beta=cfg.beta,
            intensity_floor=cfg.intensity_floor,
            max_estimator_pixels=cfg.max_estimator_pixels,
            max_iterations=cfg.acd_iterations,
            standardize=cfg.standardize,
        )
    elif method_name == "bcdnet":
        he = bcdnet_stain_matrix(
            image,
            weights_path=cfg.bcdnet_weights_path,
            repo_dir=cfg.bcdnet_repo_dir,
            device=cfg.bcdnet_device,
        )
    else:
        raise ValueError(f"Unknown stain estimator: {method}")
    return append_residual_vector(he) if with_residual else he
