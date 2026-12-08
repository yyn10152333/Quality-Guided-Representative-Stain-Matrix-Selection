"""WSI patch sampling and physical background OD.

Patches lie on a non-overlapping grid at a target magnification. A grid cell is eligible when its
thumbnail footprint has >= 70 % tissue and <= 1 % invalid (black/transparent) pixels; a sampled
patch is accepted when the full-resolution patch passes the same test. Sampling order is a
deterministic permutation seeded by (seed, dataset, wsi_id, role).

Two protocols:
  paper  : exactly the protocol of the paper. 60 evaluation patches (seed 20261108) are held out
           first; five selection seeds draw up to 200 accepted patches each; the method uses the
           first K=100 patches of seed 20261109. The background OD is measured on the union of
           (seed0, K<=200), (all seeds, K<=100) and the evaluation patches.
  simple : no held-out patches, one seed; the method uses the first K accepted patches and the
           background OD is measured on those patches only. Faster; results differ slightly
           from the paper protocol because a different patch set is drawn.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

OD_LOOKUP = -np.log(np.maximum(np.arange(256), 1) / 255.0) / 3.0  # mean-ln-OD contribution per channel
OD10 = -np.log10(np.maximum(np.arange(256), 1) / 255.)
ODLN = OD10 * np.log(10.)

PAPER_SELECTION_SEEDS = (20261109, 20261110, 20261111, 20261112, 20261113)
PAPER_EVALUATION_SEED = 20261108
PAPER_EVALUATION_COUNT = 60


@dataclass(frozen=True)
class SamplingConfig:
    patch_size: int = 512
    magnification: float = 20.0
    native_magnification_if_missing: float = 20.0
    min_tissue_fraction: float = 0.7
    max_invalid_fraction: float = 0.01
    tissue_min_mean_od: float = 0.05
    black_rgb_max: int = 8


DATASET_PRESETS = {
    "CAMELYON17": SamplingConfig(patch_size=1024, magnification=40, native_magnification_if_missing=40),
    "CPTAC-LSCC": SamplingConfig(patch_size=512, magnification=20, native_magnification_if_missing=20),
    "PANDA": SamplingConfig(patch_size=512, magnification=20, native_magnification_if_missing=20),
}


@dataclass
class SampledWSI:
    rows: list[dict]                 # method patches (selection order), each with x0, y0, level, read_size, ...
    background_od_log10: list[float]  # physical background OD (log10)
    info: dict = field(default_factory=dict)
    evaluation_rows: list[dict] = field(default_factory=list)  # held-out evaluation patches (paper protocol)


# --------------------------------------------------------------------------- slide access

def open_slide(path):
    """OpenSlide handle. On Windows set OPENSLIDE_DLL_DIR to the OpenSlide 'bin' folder if needed."""
    dll = os.environ.get("OPENSLIDE_DLL_DIR")
    if os.name == "nt" and dll and Path(dll).exists() and not getattr(open_slide, "_dll", None):
        open_slide._dll = os.add_dll_directory(dll)
    import openslide
    return openslide.OpenSlide(str(path))


def read_source_patch(reader, x0, y0, level, read_size, size):
    region = reader.read_region((x0, y0), level, (read_size, read_size)).convert("RGBA")
    alpha = region.getchannel("A")
    # Composite before resizing so transparent black cannot bleed into valid tissue.
    image = Image.alpha_composite(Image.new("RGBA", region.size, (255, 255, 255, 255)), region).convert("RGB")
    if read_size != size:
        image = image.resize((size, size), Image.Resampling.LANCZOS)
        alpha = alpha.resize((size, size), Image.Resampling.NEAREST)
    return image, np.asarray(alpha)


def read_patch_rgb(reader, row) -> np.ndarray:
    patch, _ = read_source_patch(reader, int(row["x0"]), int(row["y0"]), int(row["level"]),
                                 int(row["read_size"]), int(row["patch_size"]))
    return np.asarray(patch, dtype=np.uint8)


def extraction_scale(reader, cfg: SamplingConfig):
    target = float(cfg.magnification)
    value = reader.properties.get("openslide.objective-power")
    if value:
        native, source = float(value), "openslide_objective_power"
    elif reader.properties.get("openslide.mpp-x"):
        native, source = 10. / float(reader.properties["openslide.mpp-x"]), "approximate_from_mpp"
    else:
        native, source = float(cfg.native_magnification_if_missing), "assumed_native_magnification"
    if native < .95 * target:
        raise ValueError(f"Source native magnification {native:g} cannot supply requested {target:g}x")
    scale = max(1., native / target)
    return reader.get_best_level_for_downsample(scale), scale, source


# --------------------------------------------------------------------------- tissue grid

def _masks(rgb, alpha, cfg: SamplingConfig):
    black = np.all(rgb <= cfg.black_rgb_max, axis=2)
    invalid = black | (np.asarray(alpha) < 255)
    tissue = ((OD_LOOKUP[rgb[:, :, 0]] + OD_LOOKUP[rgb[:, :, 1]] + OD_LOOKUP[rgb[:, :, 2]])
              > cfg.tissue_min_mean_od) & ~invalid
    return tissue, invalid


def patch_quality(rgb, alpha, cfg: SamplingConfig) -> dict:
    rgb = np.asarray(rgb, dtype=np.uint8)
    tissue, invalid = _masks(rgb, alpha, cfg)
    coverage, invalid_fraction = float(tissue.mean()), float(invalid.mean())
    # physical background of this patch: opaque, non-black, non-tissue pixels (log10 OD sums)
    opaque_nonblack = (np.asarray(alpha) == 255) & ~np.all(rgb <= 8, axis=2)
    bg = opaque_nonblack & ~((ODLN[rgb[:, :, 0]] + ODLN[rgb[:, :, 1]] + ODLN[rgb[:, :, 2]]) / 3. > .05)
    bg_sum = [OD10[rgb[:, :, c][bg]].sum(dtype=np.float64) for c in range(3)]
    return dict(tissue_fraction=coverage, invalid_fraction=invalid_fraction,
                accepted=bool(coverage >= cfg.min_tissue_fraction and invalid_fraction <= cfg.max_invalid_fraction),
                bg_sum=bg_sum, bg_count=int(bg.sum()))


def _integral(mask):
    return np.pad(mask.astype(np.uint32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)


def _rect_fraction(summed, x0, x1, y0, y1):
    area = (y1 - y0)[:, None] * (x1 - x0)[None, :]
    count = (summed[y1[:, None], x1[None, :]] - summed[y0[:, None], x1[None, :]] -
             summed[y1[:, None], x0[None, :]] + summed[y0[:, None], x0[None, :]])
    return count / area


def eligible_grid(reader, cfg: SamplingConfig, scale: float, max_dimension: int = 4096) -> list[dict]:
    width, height = reader.dimensions
    ratio = min(1.0, max_dimension / max(width, height))
    thumb = reader.get_thumbnail((max(1, round(width * ratio)), max(1, round(height * ratio))))
    rgba = thumb.convert("RGBA")
    alpha = np.asarray(rgba.getchannel("A"))
    rgb = np.asarray(Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB"))
    mask, invalid = _masks(rgb, alpha, cfg)
    tw, th = rgba.size

    size = int(cfg.patch_size)
    columns, rows = int(width / scale) // size, int(height / scale) // size
    if not columns or not rows:
        raise ValueError("WSI smaller than one patch at target magnification")
    xs = np.rint(np.arange(columns) * size * scale).astype(np.int64)
    ys = np.rint(np.arange(rows) * size * scale).astype(np.int64)
    footprint = size * scale
    x0 = np.floor(xs * tw / width).astype(np.int64)
    y0 = np.floor(ys * th / height).astype(np.int64)
    x1 = np.maximum(x0 + 1, np.ceil((xs + footprint) * tw / width).astype(np.int64)).clip(max=tw)
    y1 = np.maximum(y0 + 1, np.ceil((ys + footprint) * th / height).astype(np.int64)).clip(max=th)
    coverage = _rect_fraction(_integral(mask), x0, x1, y0, y1)
    invalid_fraction = _rect_fraction(_integral(invalid), x0, x1, y0, y1)
    r, c = np.nonzero((coverage >= cfg.min_tissue_fraction) & (invalid_fraction <= cfg.max_invalid_fraction))
    return [dict(grid_index=int(i * columns + j), x0=int(xs[j]), y0=int(ys[i])) for i, j in zip(r, c)]


def seed_rng(seed, dataset, wsi_id, role):
    digest = hashlib.sha256(f"{seed}|{dataset}|{wsi_id}|{role}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


# --------------------------------------------------------------------------- sampling

def sample_wsi(wsi_path, dataset: str, wsi_id: str, cfg: SamplingConfig, K: int = 100,
               seed: int = PAPER_SELECTION_SEEDS[0], protocol: str = "paper", log=print) -> SampledWSI:
    if protocol not in ("paper", "simple"):
        raise ValueError("protocol must be 'paper' or 'simple'")
    with open_slide(wsi_path) as reader:
        level, scale, source = extraction_scale(reader, cfg)
        read_size = max(1, round(cfg.patch_size * scale / reader.level_downsamples[level]))
        eligible = eligible_grid(reader, cfg, scale)
        if not eligible:
            raise ValueError("No tissue-eligible grid cells in this WSI")
        for row in eligible:
            row.update(level=level, read_size=read_size, patch_size=cfg.patch_size)
        log(f"[sampling] level={level} scale={scale:g} ({source}) read_size={read_size} "
            f"eligible grid cells={len(eligible)}")
        checked: dict[int, dict] = {}

        def check(index: int) -> dict:
            if index not in checked:
                rgb, alpha = read_source_patch(reader, eligible[index]["x0"], eligible[index]["y0"],
                                               level, read_size, cfg.patch_size)
                checked[index] = patch_quality(rgb, alpha, cfg)
            return checked[index]

        def draw(order, n):
            accepted = []
            for index in order:
                if check(int(index))["accepted"]:
                    accepted.append(int(index))
                    if len(accepted) == n:
                        break
            return accepted

        indices = np.arange(len(eligible))
        if protocol == "paper":
            if seed != PAPER_SELECTION_SEEDS[0]:
                raise ValueError(f"protocol 'paper' uses seed {PAPER_SELECTION_SEEDS[0]}")
            found = draw(seed_rng(PAPER_EVALUATION_SEED, dataset, wsi_id, "evaluation").permutation(indices),
                         PAPER_EVALUATION_COUNT + 1)
            evaluation = (found[:PAPER_EVALUATION_COUNT] if len(found) > PAPER_EVALUATION_COUNT
                          else found[:-1])
            if not evaluation:
                raise ValueError("No disjoint evaluation/selection allocation")
            available = np.setdiff1d(indices, evaluation, assume_unique=True)
            selections = {s: draw(seed_rng(s, dataset, wsi_id, "selection").permutation(available), 200)
                          for s in PAPER_SELECTION_SEEDS}
            method = selections[seed][:K]
            support = set(selections[seed][:200]) | set(evaluation)
            for s in PAPER_SELECTION_SEEDS:
                support |= set(selections[s][:100])
        else:
            method = draw(seed_rng(seed, dataset, wsi_id, "selection").permutation(indices), K)
            evaluation, support = [], set(method)
        if not method:
            raise ValueError("No accepted patches")

    by_grid = {eligible[i]["grid_index"]: i for i in support}
    totals, count = np.zeros(3, dtype=np.float64), 0
    for grid in sorted(by_grid):  # accumulate in grid order (bit-identical to the paper implementation)
        q = checked[by_grid[grid]]
        if q["bg_count"]:
            for c in range(3):
                totals[c] += q["bg_sum"][c]
            count += q["bg_count"]
    if not count:
        raise ValueError("No non-black, opaque, non-tissue background pixels in the sampled patches")
    rows = [dict(eligible[i], tissue_fraction=checked[i]["tissue_fraction"]) for i in method]
    info = dict(protocol=protocol, dataset=dataset, wsi_id=wsi_id, seed=seed, K=K, K_actual=len(rows),
                level=level, scale=scale, scale_source=source, read_size=read_size, patch_size=cfg.patch_size,
                magnification=cfg.magnification, eligible_grid_cells=len(eligible), checked_patches=len(checked),
                held_out_evaluation_patches=len(evaluation), background_support_patches=len(by_grid),
                background_pixels=count)
    evaluation_rows = sorted((dict(eligible[i], tissue_fraction=checked[i]["tissue_fraction"]) for i in evaluation),
                             key=lambda r: r["grid_index"])
    return SampledWSI(rows, (totals / count).tolist(), info, evaluation_rows)
