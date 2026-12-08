"""Command line: colour-normalize the held-out evaluation patches of one WSI and compute the 7 metrics.

    python -m stainselect --wsi slide.tif --dataset PANDA --estimator mac --out results/slide_mac
    python -m staineval --selection results/slide_mac/selection_result.json --out results/slide_mac/evaluation
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from PIL import Image

from .evaluate import evaluate_selection
from .metrics import WSI_METRICS


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m staineval", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selection", type=Path, required=True, help="selection_result.json written by stainselect")
    p.add_argument("--out", type=Path, required=True, help="output folder")
    p.add_argument("--wsi", type=Path, default=None, help="WSI path (default: the path stored in the selection)")
    p.add_argument("--dataset", default=None,
                   help="reference to use: CAMELYON17, CPTAC-LSCC or PANDA (default: the selection's dataset)")
    p.add_argument("--reference-dir", type=Path, default=None, help="folder with <DATASET>.json + _pixels.npz")
    p.add_argument("--save-normalized", action="store_true", help="also write the normalized patches (PNG)")
    a = p.parse_args(argv)

    res = evaluate_selection(a.selection, wsi_path=a.wsi, dataset=a.dataset, reference_dir=a.reference_dir)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "metrics_wsi.json").write_text(json.dumps(res["wsi"], indent=2), encoding="utf-8")
    with (a.out / "metrics_per_patch.csv").open("w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=list(res["patches"][0]))
        w.writeheader()
        w.writerows(res["patches"])
    if a.save_normalized:
        folder = a.out / "normalized"
        folder.mkdir(exist_ok=True)
        for grid, image in zip(res["grid_indices"], res["normalized"]):
            Image.fromarray(image).save(folder / f"grid_{grid}.png")
    print({k: round(res["wsi"][k], 6) for k in WSI_METRICS})
    print(f"written to {a.out}")


if __name__ == "__main__":
    main()
