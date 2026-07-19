# Minimal Run

Expected input layout:

```text
reference_patches/
  ref_001.png
  ref_002.png

slides/
  slide_A/
    slides_sele_nc_ref07/
      candidate_001.png
      candidate_002.png
    test_001.png
    test_002.png
```

Run Macenko:

```bash
python -m wsi_stain_selection.run_pipeline \
  --reference-dir reference_patches \
  --slide-dir slides/slide_A \
  --output-dir outputs/slide_A_macenko \
  --estimator macenko \
  --minimal-output
```

Run all direct child slide folders under `slides/`:

```bash
python -m wsi_stain_selection.run_pipeline \
  --reference-dir reference_patches \
  --slide-dir slides \
  --output-dir outputs/batch_macenko \
  --estimator macenko \
  --minimal-output
```
