"""Command-line entry point for the refactored stain-selection workflow."""

from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import PipelineConfig, discover_slide_dirs, run_pipeline_batch
from .nuclei_segmentation import NucleiSegmentationConfig
from .stain_estimators import EstimatorConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="WSI-level H&E stain matrix selection and normalization.")
    parser.add_argument("--reference-dir", required=True, type=Path, help="Reference patches with representative H&E stain.")
    parser.add_argument(
        "--slide-dir",
        required=True,
        type=Path,
        help="One slide/patient folder, or a root folder containing multiple slide/patient folders.",
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="Output folder.")
    parser.add_argument("--estimator", choices=["macenko", "mac", "vahadane", "vah", "acd", "bcdnet"], default="macenko")
    parser.add_argument("--candidate-subdir", default="slides_sele_nc_ref07")
    parser.add_argument("--test-subdir", default=".")
    parser.add_argument("--background-subdir", default="bg1")
    parser.add_argument("--top-k", default=5, type=int)
    parser.add_argument("--no-contract", action="store_true", help="Do not write ori.png/H.png/E.png/Matrix.mat outputs.")
    parser.add_argument("--nmf-iterations", default=250, type=int, help="Fallback NMF iterations for Vahadane.")
    parser.add_argument("--max-estimator-pixels", default=200000, type=int)
    parser.add_argument("--bcdnet-weights-path", default=None, type=Path)
    parser.add_argument("--bcdnet-device", default="auto", help="Use auto, cpu, or cuda for BCD-Net.")
    parser.add_argument("--score-sample-pixels", default=60000, type=int)
    parser.add_argument(
        "--minimal-output",
        action="store_true",
        help="Write only matrices, normalization factors, selected tiles, normalized, and normalized_median outputs.",
    )
    parser.add_argument(
        "--he-mode",
        choices=["legacy", "balanced"],
        default="legacy",
        help="HE separation score mode. 'balanced' uses wrong-region/right-region leakage.",
    )
    parser.add_argument("--nuclei-backend", choices=["watershed", "cellpose", "stardist"], default="watershed")
    parser.add_argument(
        "--candidate-filter-mode",
        choices=["h-region-quantile", "none", "legacy-nucleus-size"],
        default="h-region-quantile",
    )
    parser.add_argument("--h-region-filter-low-quantile", default=10.0, type=float)
    parser.add_argument("--h-region-filter-high-quantile", default=90.0, type=float)
    parser.add_argument("--min-filtered-candidates", default=10, type=int)
    parser.add_argument("--min-normal-nucleus-ratio", default=0.0, type=float)
    parser.add_argument(
        "--strict-nucleus-size-filter",
        action="store_true",
        help="Fail instead of falling back when no candidate passes the nucleus-size filter.",
    )
    parser.add_argument("--nuclei-min-area", default=30, type=int)
    parser.add_argument("--nuclei-max-area", default=1200, type=int)
    parser.add_argument("--nuclei-smooth-sigma", default=0.8, type=float)
    parser.add_argument("--nuclei-min-distance", default=5, type=int)
    parser.add_argument("--nuclei-stain-channel", choices=["hed", "od"], default="hed")
    parser.add_argument("--nuclei-threshold-method", choices=["multiotsu", "otsu", "yen", "li"], default="multiotsu")
    parser.add_argument("--nuclei-clahe-clip-limit", default=0.01, type=float)
    parser.add_argument("--nuclei-opening-radius", default=1, type=int)
    parser.add_argument("--nuclei-closing-radius", default=1, type=int)
    parser.add_argument("--nuclei-min-solidity", default=0.55, type=float)
    parser.add_argument("--nuclei-max-eccentricity", default=0.98, type=float)
    parser.add_argument("--dry-run", action="store_true", help="List slide folders that would be processed and exit.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    estimator_config = EstimatorConfig(
        method=args.estimator,
        nmf_iterations=args.nmf_iterations,
        max_estimator_pixels=args.max_estimator_pixels,
        bcdnet_weights_path=args.bcdnet_weights_path,
        bcdnet_device=args.bcdnet_device,
    )
    nuclei_config = NucleiSegmentationConfig(
        min_area=args.nuclei_min_area,
        max_area=args.nuclei_max_area if args.nuclei_max_area > 0 else None,
        smooth_sigma=args.nuclei_smooth_sigma,
        min_distance=args.nuclei_min_distance,
        stain_channel=args.nuclei_stain_channel,
        threshold_method=args.nuclei_threshold_method,
        clahe_clip_limit=args.nuclei_clahe_clip_limit,
        opening_radius=args.nuclei_opening_radius,
        closing_radius=args.nuclei_closing_radius,
        min_solidity=args.nuclei_min_solidity,
        max_eccentricity=args.nuclei_max_eccentricity,
    )
    config = PipelineConfig(
        reference_dir=args.reference_dir,
        slide_dir=args.slide_dir,
        output_dir=args.output_dir,
        candidate_subdir=args.candidate_subdir,
        test_subdir=args.test_subdir,
        background_subdir=args.background_subdir,
        estimator=args.estimator,
        top_k_combinations=args.top_k,
        nuclei_backend=args.nuclei_backend,
        candidate_filter_mode=args.candidate_filter_mode,
        h_region_filter_low_quantile=args.h_region_filter_low_quantile,
        h_region_filter_high_quantile=args.h_region_filter_high_quantile,
        min_filtered_candidates=args.min_filtered_candidates,
        min_normal_nucleus_ratio=args.min_normal_nucleus_ratio,
        allow_size_filter_fallback=not args.strict_nucleus_size_filter,
        score_sample_pixels=args.score_sample_pixels,
        he_mode=args.he_mode,
        minimal_output=args.minimal_output,
        write_deconvolution_contract=not args.no_contract,
        estimator_config=estimator_config,
        nuclei_config=nuclei_config,
    )
    if args.dry_run:
        slide_dirs = discover_slide_dirs(config.slide_dir, config.candidate_subdir)
        print(f"slides_found={len(slide_dirs)}")
        for slide_dir in slide_dirs:
            print(slide_dir)
        return

    result = run_pipeline_batch(config)
    if len(result.results) == 1 and result.summary_csv is None:
        first = result.results[0]
        print(f"selected={first.selected_name}")
        print(f"normalized_dir={first.normalized_dir}")
    else:
        print(f"batch_succeeded={len(result.results)}")
        print(f"batch_failed={len(result.failures)}")
        print(f"batch_summary={result.summary_csv}")
        for item in result.results:
            print(f"selected={item.selected_name}")
            print(f"normalized_dir={item.normalized_dir}")
        if result.failures:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
