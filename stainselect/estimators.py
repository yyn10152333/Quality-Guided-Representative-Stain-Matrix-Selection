"""Patch-level stain-matrix estimators (the backbones whose patch matrices are selected from).

mac    : Macenko PCA / percentile-angle estimator.
vah    : Vahadane-style NMF (numpy multiplicative updates, initialised by Macenko).
acd    : Adaptive Color Deconvolution objective, original Adagrad schedule (needs torch).
bcdnet : BCD-Net M-net prediction (needs torch, torchvision and the BCD-Net weights).

Estimator parameters are frozen to the values used in the paper (``ESTIMATOR_CONFIGS``).
When a patch has fewer than 3 stained pixels, the estimator is run on all patch pixels
("forced estimation") instead of failing.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .color import (EPS, append_residual_vector, normalize_columns, rgb_to_od, standardize_brightness,
                    subtract_background_od, valid_matrix)

ESTIMATORS = ("mac", "vah", "acd", "bcdnet")
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BCDNET_REPO = REPO_ROOT / "third_party" / "BCD-Net"
DEFAULT_BCDNET_WEIGHTS = DEFAULT_BCDNET_REPO / "weights" / "best.pt"


@dataclass(frozen=True)
class EstimatorConfig:
    beta: float = 0.15
    alpha: float = 1.0
    nmf_iterations: int = 250
    acd_iterations: int = 300
    intensity_floor: int = 30
    max_estimator_pixels: int = 50000
    standardize: bool = True
    # ACD: schedule of the published implementation (Zheng et al., CMPB 2019): Adagrad lr 0.05,
    # mini-batches of 1500 OD pixels, int(acd_iterations / int(100000/1500)) epochs of 66 steps.
    acd_learning_rate: float = 0.05
    acd_batch_size: int = 1500
    acd_reference_pixels: int = 100000
    acd_seed: int = 0


ESTIMATOR_CONFIGS = {
    "mac": EstimatorConfig(),
    "vah": EstimatorConfig(),
    "acd": EstimatorConfig(),
    "bcdnet": EstimatorConfig(max_estimator_pixels=200000),  # not used by the network itself
}


# --------------------------------------------------------------------------- OD pixel preparation

def prepare_od_pixels(image: np.ndarray, bg_od: np.ndarray | None, beta: float, intensity_floor: int,
                      max_pixels: int, standardize: bool, forced: bool = True) -> np.ndarray:
    """Stained OD pixels (N x 3). With ``forced``, fall back to all pixels when < 3 are stained."""
    rgb = standardize_brightness(image) if standardize else np.asarray(image, dtype=np.uint8)
    od = subtract_background_od(rgb_to_od(rgb), bg_od).reshape((-1, 3))
    rgb_flat = rgb.reshape((-1, 3))
    keep = (od > beta).any(axis=1) & (rgb_flat > intensity_floor).all(axis=1)
    pixels = od[keep]
    if pixels.shape[0] < 10:
        keep = (od > beta).any(axis=1)
        pixels = od[keep]
    if pixels.shape[0] < 3:
        if not forced:
            raise ValueError("Not enough stained pixels for stain matrix estimation.")
        pixels = od  # forced estimation: use every pixel of the patch
    if pixels.shape[0] > max_pixels:
        pixels = pixels[np.linspace(0, pixels.shape[0] - 1, max_pixels, dtype=np.int64)]
    return pixels


# --------------------------------------------------------------------------- Macenko

def macenko_stain_matrix(image, bg_od=None, beta=0.15, alpha=1.0, intensity_floor=30,
                         max_estimator_pixels=200000, standardize=True, forced=True) -> np.ndarray:
    """3 x 2 H/E matrix by the Macenko percentile-angle method."""
    od = prepare_od_pixels(image, bg_od, beta, intensity_floor, max_estimator_pixels, standardize, forced)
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


# --------------------------------------------------------------------------- Vahadane (NMF)

def vahadane_numpy_nmf(od_pixels: np.ndarray, init_matrix: np.ndarray, iterations: int) -> np.ndarray:
    """Nonnegative matrix factorisation of OD pixels into two stain bases."""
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


def vahadane_stain_matrix(image, bg_od, cfg: EstimatorConfig, forced=True) -> np.ndarray:
    pixels = prepare_od_pixels(image, bg_od, cfg.beta, cfg.intensity_floor, cfg.max_estimator_pixels,
                               cfg.standardize, forced)
    init = macenko_stain_matrix(image, bg_od=bg_od, beta=cfg.beta, alpha=cfg.alpha,
                                intensity_floor=cfg.intensity_floor,
                                max_estimator_pixels=cfg.max_estimator_pixels,
                                standardize=cfg.standardize, forced=forced)
    return vahadane_numpy_nmf(pixels, init, cfg.nmf_iterations)


# --------------------------------------------------------------------------- ACD

ACD_INIT = np.asarray([0.294, 0.110, 0.894, 0.750, 0.088, 0.425, 1.0, 1.0], dtype=np.float64)


def _acd_adagrad(pixels, iterations, learning_rate, batch_size, reference_pixels, seed) -> np.ndarray:
    """Original ACD optimiser schedule (TF1 AdagradOptimizer re-implemented in PyTorch, float32)."""
    import torch

    steps_per_epoch = max(1, int(reference_pixels / batch_size))
    total_steps = max(1, int(iterations / steps_per_epoch)) * steps_per_epoch
    order = np.random.default_rng(seed).permutation(pixels.shape[0])
    data = torch.from_numpy(np.ascontiguousarray(pixels[order], dtype=np.float32))
    n_batches = max(1, int(np.ceil(data.shape[0] / batch_size)))
    alpha = torch.tensor(ACD_INIT[:3], dtype=torch.float32, requires_grad=True)
    beta = torch.tensor(ACD_INIT[3:6], dtype=torch.float32, requires_grad=True)
    weights = torch.tensor(ACD_INIT[6:8], dtype=torch.float32, requires_grad=True)
    one = torch.ones(1, dtype=torch.float32)
    optimizer = torch.optim.Adagrad([alpha, beta, weights], lr=learning_rate,
                                    initial_accumulator_value=0.1, eps=1e-10)
    for step in range(total_steps):
        b = step % n_batches
        batch = data[b * batch_size:(b + 1) * batch_size]
        sca = torch.stack((torch.cos(alpha) * torch.sin(beta), torch.cos(alpha) * torch.cos(beta),
                           torch.sin(alpha)), dim=1)
        s = (batch @ torch.linalg.inv(sca)) * torch.cat([weights, one])
        h, e, residual = s[:, 0], s[:, 1], s[:, 2]
        loss = ((residual * residual).mean()
                + 0.002 * (2.0 * h * e / (h * h + e * e)).mean()
                + 10.0 * ((1.0 - 0.6) * h.mean() - 0.6 * e.mean()) ** 2
                + (0.5 - s.mean()) ** 2)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    x = np.concatenate([alpha.detach().numpy(), beta.detach().numpy(), weights.detach().numpy()])
    if not np.isfinite(x).all():
        raise FloatingPointError("ACD Adagrad optimization produced non-finite parameters")
    return x.astype(np.float64)


def acd_stain_matrix(image, bg_od, cfg: EstimatorConfig, forced=True) -> np.ndarray:
    """3 x 2 H/E matrix from the Adaptive Color Deconvolution objective."""
    rgb = standardize_brightness(image) if cfg.standardize else np.asarray(image, dtype=np.uint8)
    od = subtract_background_od(rgb_to_od(rgb), bg_od).reshape((-1, 3))
    mean_od = od.mean(axis=1)
    upper_od = -np.log(max(float(cfg.intensity_floor), 1.0) / 256.0)
    pixels = od[(mean_od > 0.3) & (mean_od < upper_od)]
    if pixels.shape[0] < 3:
        pixels = prepare_od_pixels(image, bg_od, cfg.beta, cfg.intensity_floor, cfg.max_estimator_pixels,
                                   cfg.standardize, forced)
    elif pixels.shape[0] > cfg.max_estimator_pixels:
        pixels = pixels[np.linspace(0, pixels.shape[0] - 1, cfg.max_estimator_pixels, dtype=np.int64)]
    x = _acd_adagrad(pixels, cfg.acd_iterations, cfg.acd_learning_rate, cfg.acd_batch_size,
                     cfg.acd_reference_pixels, cfg.acd_seed)
    a, b = x[:3], x[3:6]
    rows = np.stack((np.cos(a) * np.sin(b), np.cos(a) * np.cos(b), np.sin(a)), axis=1)
    stain_matrix = np.linalg.inv(np.linalg.inv(rows)).T[:, :2]
    return normalize_columns(np.maximum(stain_matrix, EPS))


# --------------------------------------------------------------------------- BCD-Net

class BcdnetEstimator:
    """BCD-Net M-net (Yang et al., 2024); weights: https://huggingface.co/Franblueee/BCD-Net."""

    def __init__(self, weights_path: Path = DEFAULT_BCDNET_WEIGHTS, repo_dir: Path = DEFAULT_BCDNET_REPO,
                 device: str = "auto") -> None:
        weights_path = Path(weights_path)
        if not weights_path.exists():
            raise FileNotFoundError(f"BCD-Net weights not found: {weights_path}. Download best.pt from "
                                    "https://huggingface.co/Franblueee/BCD-Net or pass --bcdnet-weights.")
        code_dir = Path(repo_dir) / "code"
        if str(code_dir) not in sys.path:
            sys.path.insert(0, str(code_dir))
        import torch
        from models import BCDnet
        from utils import rgb2od

        self.torch, self.rgb2od = torch, rgb2od
        self.device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
        self.model = BCDnet(cnet_name="unet_64_6", mnet_name="mobilenetv3s_50").to(self.device)
        self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
        self.model.eval()

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        image = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1)
        tensor = self.torch.from_numpy(image).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            matrix, _var = self.model.mnet(self.rgb2od(tensor))
        return append_residual_vector(matrix.squeeze(0).detach().cpu().numpy().astype(np.float64))


# --------------------------------------------------------------------------- dispatcher

def estimate_patch_matrix(rgb: np.ndarray, estimator: str, bg_od: np.ndarray, network=None,
                          config: EstimatorConfig | None = None, forced: bool = True) -> np.ndarray:
    """Canonical 3 x 3 (H, E, residual) matrix of one RGB patch. ``bg_od``: natural-log background OD."""
    cfg = config or ESTIMATOR_CONFIGS[estimator]
    if estimator == "mac":
        he = macenko_stain_matrix(rgb, bg_od=bg_od, beta=cfg.beta, alpha=cfg.alpha,
                                  intensity_floor=cfg.intensity_floor,
                                  max_estimator_pixels=cfg.max_estimator_pixels,
                                  standardize=cfg.standardize, forced=forced)
        matrix = append_residual_vector(he)
    elif estimator == "vah":
        matrix = vahadane_stain_matrix(rgb, bg_od, cfg, forced)
    elif estimator == "acd":
        matrix = append_residual_vector(acd_stain_matrix(rgb, bg_od, cfg, forced))
    elif estimator == "bcdnet":
        if network is None:
            raise ValueError("estimator 'bcdnet' needs a BcdnetEstimator instance")
        matrix = network(rgb)
    else:
        raise ValueError(f"Unknown estimator {estimator!r}; choose from {ESTIMATORS}")
    return valid_matrix(matrix)


__all__ = ["ESTIMATORS", "ESTIMATOR_CONFIGS", "EstimatorConfig", "BcdnetEstimator", "estimate_patch_matrix"]
