# Third-party code

- `third_party/BCD-Net/` — model code (`code/models/`, `code/utils.py`) and pretrained weights
  (`weights/best.pt`) of BCD-Net, https://github.com/Franblueee/BCD-Net
  (weights: https://huggingface.co/Franblueee/BCD-Net). Licensed under the Apache License 2.0;
  see `third_party/BCD-Net/LICENSE`. Files are unmodified copies.
- `stainselect/estimators.py` re-implements the Adaptive Color Deconvolution objective and
  optimiser schedule of https://github.com/Zhengyushan/adaptive_color_deconvolution
  (Zheng et al., CMPB 2019) in PyTorch, and Macenko / Vahadane-style estimators following
  their publications.
