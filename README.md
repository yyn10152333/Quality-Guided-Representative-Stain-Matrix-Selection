# Representative Stain-Matrix Selection for Whole-Slide Images

This repository contains the reference implementation of the proposed method. For one H&E
whole-slide image (WSI), it selects a single representative stain matrix (H, E and residual
optical-density directions). It also contains the evaluation protocol of the paper (`staineval`):
colour normalization of held-out patches with the selected matrix, and the seven metrics.

The method is a selection layer on top of an existing patch-level stain-matrix estimator
(the *backbone*). The backbone gives one matrix per sampled patch. The method then:

1. samples K = 100 tissue patches from the WSI and measures the slide's physical background
   optical density (OD);
2. estimates one stain matrix per patch with the chosen backbone;
3. segments nuclei (watershed), builds WSI-level H and E structural regions, and keeps only
   the patches whose H-region fraction of tissue lies between the 10th and 90th percentile.
   If fewer than 10 patches would remain, all valid patches are kept;
4. forms the candidate pool: the retained patch matrices plus three global candidates (the mean
   matrix, the geometric-median matrix, and a structure-mask median matrix);
5. scores each candidate on the retained patches with three terms, all lower-is-better:
   - **N**: OD that falls outside the H–E wedge;
   - **R**: OD energy along the residual direction;
   - **HE**: H/E cross-leakage inside a local nucleus-rich window.

   It then ranks the candidates by
   `F = 0.45·N/max N + 0.45·R/max R + 0.10·HE/max HE`;
6. takes the top-5 candidates and builds all 5 × 5 ordered combinations (H vector from one
   candidate, E vector from another). It re-scores them and re-normalises over these 25
   combinations. The combination with the lowest F is the selected matrix.

All parameters are fixed to the values used in the paper.

## Supported backbones

| `--estimator` | Backbone | Notes |
| --- | --- | --- |
| `mac` | Macenko (PCA + percentile angles) | numpy only |
| `vah` | Vahadane-style NMF (initialised by Macenko) | numpy only |
| `acd` | Adaptive Color Deconvolution (original Adagrad schedule) | needs PyTorch |
| `bcdnet` | BCD-Net M-net | needs PyTorch + torchvision; weights included under `third_party/BCD-Net/weights/best.pt` |

Upstream references: Macenko et al. (ISBI 2009), Vahadane et al. (IEEE TMI 2016),
Zheng et al. (CMPB 2019, https://github.com/Zhengyushan/adaptive_color_deconvolution),
and Yang et al. (Digital Signal Processing 2024, https://github.com/Franblueee/BCD-Net).

## Installation

```bash
python -m pip install -r requirements.txt
```

OpenSlide (https://openslide.org) must be installed on the system. On Windows, if
`import openslide` cannot find the OpenSlide DLLs, set `OPENSLIDE_DLL_DIR` to the `bin` folder of
the OpenSlide Windows binaries, or install the `openslide-bin` pip package.

PyTorch is only needed for `acd` and `bcdnet`. Tested with Python 3.12, numpy 1.26 / 2.x,
scikit-image 0.24, scipy 1.13 and torch 2.x (CPU).

## Usage

Command line, one WSI:

```bash
python -m stainselect --wsi /data/patient_001_node_3.tif --dataset CAMELYON17 --estimator mac --out results/patient_001_node_3_mac
```

`--dataset` selects the sampling preset:

| preset | patch size | target magnification |
| --- | --- | --- |
| `CAMELYON17` | 1024 | 40× |
| `CPTAC-LSCC` | 512 | 20× |
| `PANDA` | 512 | 20× |

For any other slide, give the geometry explicitly:

```bash
python -m stainselect --wsi slide.svs --dataset my_cohort --patch-size 512 --magnification 20 --estimator vah --out results/slide_vah
```

Other options:

- `--protocol paper` (default): the exact sampling protocol of the paper. 60 evaluation patches
  are held out first; the method then uses the first 100 accepted patches of seed 20261109, and
  the background OD is measured on the union of all patches drawn by the protocol. Use it to
  reproduce the matrices reported in the paper. These also need the same `--dataset` name and
  `--wsi-id`, because both seed the sampling; `--wsi-id` defaults to the file name without
  extension.
- `--protocol simple`: draws only the K patches and measures the background on them. It is
  faster, but the patch set (and so the matrix) differs from the paper protocol.
- `--K`, `--seed`: sampling size and seed (default 100 and 20261109).
- `--bcdnet-weights`, `--device`: BCD-Net weight file and torch device.

Python API:

```python
from stainselect import select_wsi_matrix

matrix, details = select_wsi_matrix("slide.tif", estimator="mac", dataset="CAMELYON17")
# matrix: 3 x 3 numpy array, columns = H, E, residual (unit OD vectors, rows R, G, B)
print(details["selected_name"], details["top_k"])
```

If you already have patch matrices from your own pipeline, `stainselect.select_from_matrices`
runs steps 4–6 on precomputed scoring support (see `stainselect/selection.py`).

## Evaluation (normalization and metrics)

`staineval` reproduces the evaluation of the paper for one WSI. It needs a selection made with
`--protocol paper`, because it uses the 60 held-out evaluation patches of that protocol:

```bash
python -m stainselect --wsi slide.tif --dataset PANDA --estimator mac --out results/slide_mac
python -m staineval --selection results/slide_mac/selection_result.json --out results/slide_mac/evaluation
```

Normalization (fixed once per WSI):

- H/E abundances are the signed least-squares solution of OD = [H, E, residual]·c, with OD
  measured against the slide's physical background.
- H and E are scaled by reference P99 / source P99. The source P99 is taken on the retained
  selection patches, over abundances above 0.05 after the piecewise H/E separation.
- Each pixel is rebuilt with the reference H and E vectors. The source residual is kept unchanged.

As in the paper, no result is excluded. If a source P99 cannot be computed, the run is flagged
with `p99_invalid` instead of being skipped.

Metrics (`metrics_wsi.json`; per-patch values in `metrics_per_patch.csv`):

| key | metric | better |
| --- | --- | --- |
| `d_lab` | distance between the mean CIELAB colour of the normalized tissue and that of the reference (patch mean) | lower |
| `swd_lab` | sliced Wasserstein distance in CIELAB, pooled WSI pixels vs. reference sample | lower |
| `d_he` | H/E abundance Wasserstein distance to the reference distribution (patch mean) | lower |
| `icdp_rho` | Spearman correlation of pairwise ΔE00 between patch colours before vs. after normalization | higher |
| `icdp_stress` | normalized stress of the same distances | lower |
| `ssim_gray` | SSIM, source vs. normalized grayscale (patch mean) | higher |
| `psnr_gray` | PSNR, source vs. normalized grayscale (patch mean) | higher |

`--save-normalized` also writes the normalized patches. Python API:
`staineval.evaluate_selection("results/slide_mac/selection_result.json")`.

### Frozen references

`references/` holds the frozen colour reference of each dataset (CAMELYON17, CPTAC-LSCC, PANDA):

- `<DATASET>.json`: for each backbone, the reference stain matrix and reference H/E P99; also
  the pooled mean CIELAB colour of the reference tissue, and the names and SHA-256 of the 10
  reference patches;
- `<DATASET>_pixels.npz`: the two fixed RGB pixel samples that the metrics compare against. These
  are the target sample of the sliced Wasserstein distance and the H/E abundance reference sample.

With these files the metrics are reproduced without the reference images. The reference patches
come from one slide per dataset: CAMELYON16 `normal_103`, CPTAC-LSCC `C3L-00965-26` and a PANDA
slide. For CAMELYON16 and CPTAC the file names are `Fig_{1000000+x}_{1000000+y}_{col}_{row}_{size}.png`,
where (x, y) is the top-left corner in level-0 pixels; the SHA-256 values verify an extraction.
The PANDA reference patches are available from the authors on request.

The frozen references, normalization and metrics reproduce the paper's values exactly (difference 0)
when they are given the same selected matrix.

## Output

`--out` receives:

- `selected_matrix.csv`: the selected 3 × 3 matrix. Columns are H, E and residual; rows are the
  R, G and B OD components.
- `candidate_scores.csv`: raw N, R, HE and F scores of every initial candidate and every cross
  combination.
- `selection_result.json`: the selected candidate name, the top-5 list, the sampling summary
  and background OD, the patch-filtering diagnostics, the coordinates of the retained, sampled
  and held-out evaluation patches, any patches without a valid matrix, and all method parameters.

A selected name such as `combo_H=patch_grid_2984__E=median` means: the H vector comes from the
matrix of grid patch 2984, and the E vector comes from the geometric-median candidate.

## Edge cases (as in the paper)

- If a patch has fewer than 3 stained pixels, the backbone is run on all pixels of that patch
  ("forced estimation") rather than skipping it.
- If a patch matrix is still degenerate (collinear or ill-conditioned H/E), that patch leaves the
  candidate pool. Its pixels still count for the WSI-level nuclear colour range and the
  structure-mask candidate.
- The computation is single-threaded by default (`OMP_NUM_THREADS=1` and related variables) to
  keep floating-point results reproducible. Patch matrices can still differ at the 1e-16 level
  across numpy/BLAS builds or hardware (for example GPU vs. CPU for BCD-Net). The iterative
  Vahadane NMF is the most sensitive. When two candidates have almost equal scores, such tiny
  differences can change which one is selected; the selected matrices are then close but not
  identical.

## Repository layout

```text
stainselect/
  __main__.py      command-line entry point (selection)
  selection.py     the proposed selection (steps 3-6) and the end-to-end WSI function
  sampling.py      tissue-grid patch sampling and physical background OD
  estimators.py    Macenko / Vahadane-NMF / ACD / BCD-Net patch estimators
  nuclei.py        watershed nuclei segmentation and H/E regions
  scoring.py       N, R, HE scores, global candidates and ranking
  color.py         optical-density utilities and stain-matrix conventions
staineval/
  __main__.py      command-line entry point (evaluation)
  evaluate.py      normalize the evaluation patches of one WSI and score them
  normalize.py     P99 scaling and signed linear reconstruction
  metrics.py       the seven metrics
  reference.py     frozen reference loading
references/        frozen colour references (matrices, P99, pixel samples)
third_party/BCD-Net/   BCD-Net model code and weights (Apache-2.0, see NOTICE.md)
```

## Citation

If you use this code, please cite our paper and the backbone estimators you use (see above).

## License

The code in `stainselect/` and `staineval/` is released under the MIT License (see `LICENSE`).
Third-party code under `third_party/` keeps its own license (BCD-Net: Apache-2.0, see `NOTICE.md`).
