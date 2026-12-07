"""Command line: select the representative stain matrix of one WSI.

    python -m stainselect --wsi slide.tif --dataset CAMELYON17 --estimator mac --out results/slide
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .estimators import ESTIMATORS
from .sampling import DATASET_PRESETS, SamplingConfig
from .selection import SAMPLING_K, SAMPLING_SEED, select_wsi_matrix


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m stainselect", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wsi", type=Path, required=True, help="WSI file readable by OpenSlide")
    p.add_argument("--estimator", choices=ESTIMATORS, default="mac", help="patch-level estimator backbone")
    p.add_argument("--out", type=Path, required=True, help="output folder")
    p.add_argument("--dataset", default="custom",
                   help=f"sampling preset {sorted(DATASET_PRESETS)}; any other name needs --patch-size and "
                        "--magnification (the name also seeds the patch sampling)")
    p.add_argument("--wsi-id", default=None, help="slide identifier used to seed sampling (default: file stem)")
    p.add_argument("--patch-size", type=int, help="patch side in pixels at the target magnification")
    p.add_argument("--magnification", type=float, help="target magnification, e.g. 20 or 40")
    p.add_argument("--protocol", choices=("paper", "simple"), default="paper",
                   help="paper: exact sampling protocol of the paper (default); simple: draw only the K patches")
    p.add_argument("--K", type=int, default=SAMPLING_K, help="number of sampled patches (default 100)")
    p.add_argument("--seed", type=int, default=SAMPLING_SEED, help="sampling seed (default 20261109)")
    p.add_argument("--bcdnet-weights", type=Path, default=None, help="BCD-Net best.pt (default third_party/...)")
    p.add_argument("--device", default="auto", help="torch device for BCD-Net (auto/cpu/cuda)")
    a = p.parse_args(argv)

    cfg = DATASET_PRESETS.get(a.dataset)
    if a.patch_size or a.magnification:
        base = cfg or SamplingConfig()
        mag = a.magnification or base.magnification
        cfg = SamplingConfig(patch_size=a.patch_size or base.patch_size, magnification=mag,
                             native_magnification_if_missing=mag)
    if cfg is None:
        p.error(f"--dataset {a.dataset!r} has no preset: give --patch-size and --magnification")

    matrix, details = select_wsi_matrix(a.wsi, a.estimator, dataset=a.dataset, wsi_id=a.wsi_id,
                                        sampling_config=cfg, protocol=a.protocol, K=a.K, seed=a.seed,
                                        bcdnet_weights=a.bcdnet_weights, device=a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    np.savetxt(a.out / "selected_matrix.csv", matrix, delimiter=",", fmt="%.17g",
               header="columns: H,E,residual; rows: R,G,B optical density (unit vectors)")
    with (a.out / "candidate_scores.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=["stage", "rank", "name", "N", "R", "HE", "F", "matrix"])
        w.writeheader()
        for row in details.pop("scores"):
            w.writerow(dict(row, matrix=json.dumps(row["matrix"])))
    details["selected_matrix"] = matrix.tolist()
    (a.out / "selection_result.json").write_text(json.dumps(details, indent=2, default=str), encoding="utf-8")
    print(f"selected: {details['selected_name']}")
    print("matrix (columns H, E, residual):")
    print(np.array2string(matrix, precision=6))
    print(f"written to {a.out}")


if __name__ == "__main__":
    main()
