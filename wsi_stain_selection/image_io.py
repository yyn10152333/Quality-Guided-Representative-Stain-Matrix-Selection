"""Image and small-table I/O helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def list_images(path: str | Path) -> list[Path]:
    folder = Path(path)
    if not folder.exists():
        raise FileNotFoundError(folder)
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def read_rgb(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def write_rgb(path: str | Path, image: np.ndarray) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB").save(out)


def write_mask(path: str | Path, mask: np.ndarray) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.asarray(mask) > 0).astype(np.uint8) * 255, mode="L").save(out)


def write_masked_rgb(path: str | Path, image: np.ndarray, mask: np.ndarray) -> None:
    """Write the color visualization image .* logical_mask."""

    rgb = np.asarray(image, dtype=np.uint8)
    logical = (np.asarray(mask) > 0).astype(np.uint8)
    masked = rgb * logical[:, :, None]
    write_rgb(path, masked)


def read_images(paths: Iterable[str | Path]) -> list[np.ndarray]:
    return [read_rgb(path) for path in paths]


def write_csv(path: str | Path, array: np.ndarray) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(out, np.asarray(array, dtype=np.float64), delimiter=",", fmt="%.12g")


def read_csv(path: str | Path) -> np.ndarray:
    return np.loadtxt(Path(path), delimiter=",")


def write_matrix_mat(path: str | Path, **arrays: np.ndarray) -> None:
    """Write MATLAB-compatible .mat output when scipy is available."""

    try:
        from scipy.io import savemat
    except Exception as exc:  # pragma: no cover - dependency dependent
        raise RuntimeError("Writing Matrix.mat requires scipy. Install requirements.txt.") from exc
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    savemat(out, arrays)
