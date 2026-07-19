# Representative WSI Stain Matrix Selection

This repository provides a Python implementation of a whole-slide-image (WSI) representative stain-matrix selection workflow for H&E stain normalization. The code estimates candidate H/E stain matrices from image patches, scores candidate matrices using tissue and H/E-region evidence, selects one representative matrix for each WSI, and normalizes slide patches using the selected matrix and a reference stain profile.

The method is a matrix-selection layer built on top of existing stain-matrix estimator backbones. It does not redefine Macenko, Vahadane, ACD, or BCD-Net. Instead, each estimator supplies patch-level stain matrices, and this project chooses a WSI-level representative matrix. The included `median` output is a geometric-median representative-matrix baseline within the same estimator backbone.

## Supported Estimators

| CLI value | Estimator role | Upstream reference |
| --- | --- | --- |
| `macenko` or `mac` | Macenko-style PCA stain matrix estimator | StainTools implementation: https://github.com/Peter554/StainTools |
| `vahadane` or `vah` | Vahadane-style sparse/NMF stain matrix estimator | StainTools implementation: https://github.com/Peter554/StainTools |
| `acd` | Adaptive Color Deconvolution-style optimization estimator | https://github.com/Zhengyushan/adaptive_color_deconvolution |
| `bcdnet` | BCD-Net neural stain matrix estimator | https://github.com/Franblueee/BCD-Net |

BCD-Net weights are expected at `third_party/BCD-Net/weights/best.pt` by default. The bundled third-party code is included to make the workflow reproducible; see `NOTICE.md` before public release.

## Repository Layout

```text
wsi_stain_selection/                    # Main matrix-selection and normalization package
third_party/BCD-Net/                    # BCD-Net source, license, and default weights path
third_party/adaptive_color_deconvolution/ # ACD source copy for reference
examples/minimal_run.md                 # Minimal command examples
requirements.txt                        # Base dependencies
requirements-bcdnet.txt                 # Extra PyTorch dependencies for BCD-Net
```

## Install

Create a Python environment, then install the base dependencies:

```bash
python -m pip install -r requirements.txt
```

The default nuclei backend is `watershed` and is covered by the base dependencies. `cellpose` and `stardist` are optional backends and require their own installations if selected.

For BCD-Net:

```bash
python -m pip install -r requirements-bcdnet.txt
```

## Input Layout

The pipeline expects one reference patch folder and one slide folder or a root containing multiple slide folders.

```text
reference_patches/
  ref_001.png
  ref_002.png

slide_A/
  slides_sele_nc_ref07/
    candidate_001.png
    candidate_002.png
  test_001.png
  test_002.png
```

If `slides_sele_nc_ref07/` is not present, the slide folder itself is used as the candidate folder. The default test-image folder is the slide folder itself.

## Usage

Run one slide with Macenko:

```bash
python -m wsi_stain_selection.run_pipeline \
  --reference-dir /path/to/reference_patches \
  --slide-dir /path/to/slide_A \
  --output-dir /path/to/output/slide_A_macenko \
  --estimator macenko
```

Run with Vahadane:

```bash
python -m wsi_stain_selection.run_pipeline \
  --reference-dir /path/to/reference_patches \
  --slide-dir /path/to/slide_A \
  --output-dir /path/to/output/slide_A_vahadane \
  --estimator vahadane
```

Run with ACD:

```bash
python -m wsi_stain_selection.run_pipeline \
  --reference-dir /path/to/reference_patches \
  --slide-dir /path/to/slide_A \
  --output-dir /path/to/output/slide_A_acd \
  --estimator acd
```

Run with BCD-Net:

```bash
python -m wsi_stain_selection.run_pipeline \
  --reference-dir /path/to/reference_patches \
  --slide-dir /path/to/slide_A \
  --output-dir /path/to/output/slide_A_bcdnet \
  --estimator bcdnet \
  --bcdnet-weights-path third_party/BCD-Net/weights/best.pt
```

For a smaller output tree, add `--minimal-output`.

## Outputs

Each run writes:

- `Matrix/REF.csv`: reference stain matrix.
- `Matrix/FN.csv`: selected representative matrix.
- `Matrix/MEDIAN.csv`: geometric-median representative matrix baseline.
- `NF/NF.csv`: normalization factors for the selected matrix.
- `NF/NF_MEDIAN.csv`: normalization factors for the median baseline.
- `normalized/`: images normalized with the selected matrix.
- `normalized_median/`: images normalized with the median baseline.
- `selection_scores.csv`: candidate matrix scores.

When `--minimal-output` is not used, the pipeline also writes masks, H/E region previews, stain reconstructions, and a deconvolution output contract (`ori.png`, `H.png`, `E.png`, `Matrix.mat`).

## Citation

If you use this repository, cite this project and the estimator backbones that you use:

- Macenko et al., "A method for normalizing histology slides for quantitative analysis", ISBI, 2009.
- Vahadane et al., "Structure-preserving color normalization and sparse stain separation for histological images", IEEE TMI, 2016.
- Zheng et al., "Adaptive color deconvolution for histological WSI normalization", Computer Methods and Programs in Biomedicine, 2019.
- Yang et al., "BCD-net: Stain separation of histological images using deep variational Bayesian blind color deconvolution", Digital Signal Processing, 2024.
