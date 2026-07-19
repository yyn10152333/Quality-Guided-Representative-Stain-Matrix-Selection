"""End-to-end WSI-level stain matrix selection pipeline."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .color_space import append_residual_vector, compute_background_od, ensure_dir, flatten_od, solve_concentrations
from .image_io import list_images, read_images, read_rgb, write_csv, write_mask, write_masked_rgb, write_matrix_mat, write_rgb
from .matrix_scoring import MatrixCandidate, PatchData, median_matrix, select_representative_matrix
from .normalization import (
    concentration_percentiles,
    norm_factors_from_reference,
    normalize_image,
    reconstruct_stain_channels,
    reconstruct_stains,
)
from .nuclei_segmentation import (
    NucleiSegmentationConfig,
    augment_nuclei_by_color,
    derive_nuclear_color_bounds,
    filter_by_nucleus_size,
    fwhm_range,
    segment_nuclei,
)
from .stain_estimators import EstimatorConfig, estimate_stain_matrix


@dataclass
class PipelineConfig:
    reference_dir: Path
    slide_dir: Path
    output_dir: Path
    candidate_subdir: str = "slides_sele_nc_ref07"
    test_subdir: str = "."
    background_subdir: str = "bg1"
    estimator: str = "macenko"
    top_k_combinations: int = 5
    nuclei_backend: str = "watershed"
    candidate_filter_mode: str = "h-region-quantile"
    h_region_filter_low_quantile: float = 10.0
    h_region_filter_high_quantile: float = 90.0
    min_filtered_candidates: int = 10
    min_normal_nucleus_ratio: float = 0.0
    allow_size_filter_fallback: bool = True
    score_sample_pixels: int = 60000
    he_mode: str = "legacy"
    minimal_output: bool = False
    write_deconvolution_contract: bool = True
    estimator_config: EstimatorConfig = field(default_factory=EstimatorConfig)
    nuclei_config: NucleiSegmentationConfig = field(default_factory=NucleiSegmentationConfig)


@dataclass
class ReferenceProfile:
    matrix: np.ndarray
    cmax: np.ndarray
    bg_od: np.ndarray
    nucleus_size_range: tuple[float, float]


@dataclass
class PipelineResult:
    selected_matrix: np.ndarray
    norm_factors: np.ndarray
    selected_name: str
    normalized_dir: Path


@dataclass
class BatchPipelineResult:
    results: list[PipelineResult]
    failures: list[tuple[Path, str]]
    summary_csv: Path | None


@dataclass
class PreparedPatchData:
    patches: list[PatchData]
    nuclear_color_lower_rgb: np.ndarray
    nuclear_color_upper_rgb: np.ndarray
    all_candidate_names: list[str]
    all_candidate_images: list[np.ndarray]


@dataclass
class CandidatePatchRecord:
    name: str
    image: np.ndarray
    base_nuclei: np.ndarray
    tissue: np.ndarray
    sizes: np.ndarray
    legacy_normal_size_ratio: float
    legacy_pass_nucleus_size_filter: bool
    h_region: np.ndarray | None = None
    e_region: np.ndarray | None = None
    h_region_fraction: float = 0.0
    e_region_fraction: float = 0.0
    valid: bool = False
    passed_filter: bool = False
    filter_reason: str = ""


def _background_from_dir(folder: Path) -> np.ndarray:
    if not folder.exists():
        return np.zeros(3, dtype=np.float64)
    paths = list_images(folder)
    if not paths:
        return np.zeros(3, dtype=np.float64)
    return compute_background_od(read_images(paths))


def build_reference_profile(config: PipelineConfig) -> ReferenceProfile:
    ref_paths = list_images(config.reference_dir)
    ref_images = read_images(ref_paths)
    ref_bg = _background_from_dir(config.reference_dir.parent / config.background_subdir)

    matrices = []
    ref_sizes = []
    for image in ref_images:
        matrices.append(
            estimate_stain_matrix(
                image,
                method=config.estimator,
                bg_od=ref_bg,
                config=config.estimator_config,
                with_residual=True,
            )
        )
        mask = segment_nuclei(image, bg_od=ref_bg, config=config.nuclei_config, backend=config.nuclei_backend)
        ref_sizes.extend(mask.sizes.tolist())
    ref_matrix = append_residual_vector(np.mean([m[:, :2] for m in matrices], axis=0))
    ref_cmax = concentration_percentiles(ref_images, ref_matrix, bg_od=ref_bg)
    size_range = fwhm_range(np.asarray(ref_sizes), lower_from_zero=True)
    return ReferenceProfile(ref_matrix, ref_cmax, ref_bg, size_range)


def _candidate_dir(slide_dir: Path, subdir: str) -> Path:
    candidate = slide_dir / subdir
    return candidate if candidate.exists() else slide_dir


def _test_dir(slide_dir: Path, subdir: str) -> Path:
    if subdir in {"", "."}:
        return slide_dir
    candidate = slide_dir / subdir
    return candidate if candidate.exists() else slide_dir


def _has_images(folder: Path) -> bool:
    return folder.exists() and bool(list_images(folder))


def _normal_size_ratio(sizes: np.ndarray, size_range: tuple[float, float]) -> float:
    arr = np.asarray(sizes, dtype=np.float64)
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if arr.size == 0:
        return 0.0
    low, high = size_range
    return float(np.mean((arr >= low) & (arr <= high)))


def discover_slide_dirs(slide_dir: Path, candidate_subdir: str) -> list[Path]:
    """Return one direct slide folder or all child folders with candidate images."""

    root = Path(slide_dir)
    if not root.exists():
        raise FileNotFoundError(root)

    direct_candidate_dir = _candidate_dir(root, candidate_subdir)
    if _has_images(direct_candidate_dir):
        return [root]

    child_dirs = []
    for child in sorted(path for path in root.iterdir() if path.is_dir()):
        if _has_images(_candidate_dir(child, candidate_subdir)):
            child_dirs.append(child)

    if not child_dirs:
        raise ValueError(
            f"No images found under {root} or its child directories with candidate_subdir={candidate_subdir!r}."
        )
    return child_dirs


def _prepare_patch_data(
    paths: list[Path],
    bg_od: np.ndarray,
    reference_size_range: tuple[float, float],
    config: PipelineConfig,
    selected_output_dir: Path | None,
) -> PreparedPatchData:
    if config.candidate_filter_mode not in {"h-region-quantile", "none", "legacy-nucleus-size"}:
        raise ValueError(f"Unknown candidate_filter_mode: {config.candidate_filter_mode}")

    records: list[CandidatePatchRecord] = []
    for path in paths:
        image = read_rgb(path)
        mask = segment_nuclei(image, bg_od=bg_od, config=config.nuclei_config, backend=config.nuclei_backend)
        ratio = _normal_size_ratio(mask.sizes, reference_size_range)
        legacy_passed = filter_by_nucleus_size(
            mask.sizes,
            reference_size_range,
            min_ratio=config.min_normal_nucleus_ratio,
        )
        records.append(
            CandidatePatchRecord(
                name=path.name,
                image=image,
                base_nuclei=mask.nuclei,
                tissue=mask.tissue,
                sizes=mask.sizes,
                legacy_normal_size_ratio=ratio,
                legacy_pass_nucleus_size_filter=legacy_passed,
            )
        )

    stats_dir = selected_output_dir / "selection_stats" if selected_output_dir is not None else None
    if not records:
        raise ValueError("No candidate images were found.")

    lower_rgb, upper_rgb = derive_nuclear_color_bounds(
        [record.image for record in records],
        [record.base_nuclei for record in records],
        lower_percentile=config.nuclei_config.color_lower_percentile,
        upper_percentile=config.nuclei_config.color_upper_percentile,
    )

    valid_indices = []
    for index, record in enumerate(records):
        h_region, e_region = augment_nuclei_by_color(record.image, record.base_nuclei, record.tissue, lower_rgb, upper_rgb)
        tissue_pixels = int(np.sum(record.tissue))
        h_pixels = int(np.sum(h_region))
        e_pixels = int(np.sum(e_region))
        record.h_region = h_region
        record.e_region = e_region
        if tissue_pixels > 0:
            record.h_region_fraction = h_pixels / tissue_pixels
            record.e_region_fraction = e_pixels / tissue_pixels
        record.valid = tissue_pixels > 0 and h_pixels > 0
        record.filter_reason = "valid_candidate" if record.valid else "no_valid_tissue_or_h_region"
        if record.valid:
            valid_indices.append(index)

    if not valid_indices:
        _write_candidate_filter_stats(
            stats_dir / "candidate_filter_stats.csv",
            records,
            config.candidate_filter_mode,
            q_low=float("nan"),
            q_high=float("nan"),
        ) if stats_dir is not None else None
        raise ValueError("No valid candidate patches with tissue and structured H region.")

    q_low = float("nan")
    q_high = float("nan")
    accepted_indices: list[int] = []
    if config.candidate_filter_mode == "none":
        accepted_indices = valid_indices
        for index in accepted_indices:
            records[index].passed_filter = True
            records[index].filter_reason = "no_filter"
    elif config.candidate_filter_mode == "legacy-nucleus-size":
        accepted_indices = [index for index in valid_indices if records[index].legacy_pass_nucleus_size_filter]
        if not accepted_indices:
            if not config.allow_size_filter_fallback:
                _write_candidate_filter_stats(
                    stats_dir / "candidate_filter_stats.csv",
                    records,
                    config.candidate_filter_mode,
                    q_low=q_low,
                    q_high=q_high,
                ) if stats_dir is not None else None
                raise ValueError("No candidate patches passed the legacy nucleus-size filter.")
            accepted_indices = valid_indices
            warning = (
                "No candidate patches passed the legacy nucleus-size filter. "
                "Fallback used all valid candidate patches."
            )
            print(f"warning: {warning}")
            if stats_dir is not None:
                (stats_dir / "filter_warning.txt").parent.mkdir(parents=True, exist_ok=True)
                (stats_dir / "filter_warning.txt").write_text(warning + "\n", encoding="utf-8")
            for index in accepted_indices:
                records[index].passed_filter = True
                records[index].filter_reason = "legacy_fallback_all_valid"
        else:
            for index in valid_indices:
                records[index].passed_filter = index in accepted_indices
                records[index].filter_reason = (
                    "legacy_nucleus_size_passed" if records[index].passed_filter else "legacy_nucleus_size_failed"
                )
    else:
        fractions = np.asarray([records[index].h_region_fraction for index in valid_indices], dtype=np.float64)
        q_low = float(np.percentile(fractions, config.h_region_filter_low_quantile))
        q_high = float(np.percentile(fractions, config.h_region_filter_high_quantile))
        accepted_indices = [
            index for index in valid_indices if q_low <= records[index].h_region_fraction <= q_high
        ]
        if len(accepted_indices) < config.min_filtered_candidates:
            accepted_indices = valid_indices
            warning = (
                "H-region quantile filter kept fewer than "
                f"{config.min_filtered_candidates} candidates. Fallback used all valid candidate patches."
            )
            print(f"warning: {warning}")
            if stats_dir is not None:
                (stats_dir / "filter_warning.txt").parent.mkdir(parents=True, exist_ok=True)
                (stats_dir / "filter_warning.txt").write_text(warning + "\n", encoding="utf-8")
            for index in accepted_indices:
                records[index].passed_filter = True
                records[index].filter_reason = "h_region_quantile_fallback_all_valid"
            for index in set(valid_indices) - set(accepted_indices):
                records[index].filter_reason = "invalid_candidate"
        else:
            accepted_set = set(accepted_indices)
            for index in valid_indices:
                records[index].passed_filter = index in accepted_set
                records[index].filter_reason = (
                    "h_region_fraction_within_quantile"
                    if records[index].passed_filter
                    else "h_region_fraction_outside_quantile"
                )

    _write_candidate_filter_stats(
        stats_dir / "candidate_filter_stats.csv",
        records,
        config.candidate_filter_mode,
        q_low=q_low,
        q_high=q_high,
    ) if stats_dir is not None else None
    accepted_records = [records[index] for index in accepted_indices]
    patches = []
    sum_h_values = []
    sum_e_values = []
    for record in accepted_records:
        if record.h_region is None or record.e_region is None:
            raise ValueError(f"Candidate {record.name} was selected before H/E regions were prepared.")
        name = record.name
        image = record.image
        nuclei_aug = record.h_region
        cyto = record.e_region
        tissue = record.tissue
        if selected_output_dir is not None:
            write_rgb(selected_output_dir / "roi_candidates" / name, image)
            write_masked_rgb(selected_output_dir / "H_region_rgb" / name, image, nuclei_aug)
            write_masked_rgb(selected_output_dir / "E_region_rgb" / name, image, cyto)
        od_flat = flatten_od(image, bg_od=bg_od)
        od = od_flat.T.reshape((*image.shape[:2], 3))
        sum_h = float(np.sum(od[nuclei_aug])) if np.any(nuclei_aug) else 1.0
        sum_e = float(np.sum(od[cyto])) if np.any(cyto) else 1.0
        sum_h_values.append(sum_h)
        sum_e_values.append(sum_e)
        tissue_indices = np.flatnonzero(tissue.reshape(-1))
        if tissue_indices.size > config.score_sample_pixels:
            sample_pos = np.linspace(0, tissue_indices.size - 1, config.score_sample_pixels, dtype=np.int64)
            score_indices = tissue_indices[sample_pos]
        else:
            score_indices = tissue_indices if tissue_indices.size else None
        if score_indices is not None:
            score_od = od_flat[:, score_indices]
            score_nuclei = np.asarray(nuclei_aug, dtype=bool).reshape(-1)[score_indices]
            score_cyto = np.asarray(cyto, dtype=bool).reshape(-1)[score_indices]
        else:
            score_od = None
            score_nuclei = None
            score_cyto = None
        patches.append(
            PatchData(
                name,
                image,
                nuclei_aug,
                cyto,
                bg_od=bg_od,
                sum_h=sum_h,
                sum_e=sum_e,
                score_indices=score_indices,
                score_od=score_od,
                score_nuclei_mask=score_nuclei,
                score_cytoplasm_mask=score_cyto,
            )
        )
    if stats_dir is not None:
        write_csv(stats_dir / "nuclear_color_lower_rgb.csv", lower_rgb)
        write_csv(stats_dir / "nuclear_color_upper_rgb.csv", upper_rgb)
        write_csv(stats_dir / "sumH.csv", np.asarray([np.sum(sum_h_values)]))
        write_csv(stats_dir / "sumE.csv", np.asarray([np.sum(sum_e_values)]))
    if selected_output_dir is not None:
        (selected_output_dir / "selected_tile_names.txt").parent.mkdir(parents=True, exist_ok=True)
        (selected_output_dir / "selected_tile_names.txt").write_text("\n".join(record.name for record in accepted_records) + "\n", encoding="utf-8")
    return PreparedPatchData(
        patches,
        lower_rgb,
        upper_rgb,
        [record.name for record in records],
        [record.image for record in records],
    )


def _format_float(value: float) -> str:
    if not np.isfinite(value):
        return ""
    return f"{value:.12g}"


def _write_candidate_filter_stats(
    path: Path,
    records: list[CandidatePatchRecord],
    filter_mode: str,
    q_low: float,
    q_high: float,
) -> None:
    rows = []
    for record in records:
        tissue_pixels = int(np.sum(record.tissue))
        h_pixels = int(np.sum(record.h_region)) if record.h_region is not None else 0
        e_pixels = int(np.sum(record.e_region)) if record.e_region is not None else 0
        mean_area = float(np.mean(record.sizes)) if record.sizes.size else float("nan")
        median_area = float(np.median(record.sizes)) if record.sizes.size else float("nan")
        rows.append(
            {
                "tile_name": record.name,
                "tissue_pixels": str(tissue_pixels),
                "h_pixels": str(h_pixels),
                "e_pixels": str(e_pixels),
                "nuclei_count": str(record.sizes.size),
                "h_region_fraction": _format_float(record.h_region_fraction),
                "e_region_fraction": _format_float(record.e_region_fraction),
                "h_region_q_low": _format_float(q_low),
                "h_region_q_high": _format_float(q_high),
                "pass_h_region_filter": "1" if filter_mode == "h-region-quantile" and record.passed_filter else "0",
                "filter_mode": filter_mode,
                "filter_reason": record.filter_reason,
                "mean_nucleus_area": _format_float(mean_area),
                "median_nucleus_area": _format_float(median_area),
                "legacy_normal_size_ratio": _format_float(record.legacy_normal_size_ratio),
                "legacy_pass_nucleus_size_filter": "1" if record.legacy_pass_nucleus_size_filter else "0",
            }
        )
    _write_dict_rows(path, rows)


def _write_dict_rows(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _estimate_patch_candidates(config: PipelineConfig, patches: list[PatchData], bg_od: np.ndarray) -> list[MatrixCandidate]:
    candidates = []
    for patch in patches:
        matrix = estimate_stain_matrix(
            patch.image,
            method=config.estimator,
            bg_od=bg_od,
            config=config.estimator_config,
            with_residual=True,
        )
        candidates.append(MatrixCandidate(Path(patch.name).stem, matrix))
    return candidates


def _estimate_unfiltered_median_candidate(
    config: PipelineConfig,
    names: list[str],
    images: list[np.ndarray],
    bg_od: np.ndarray,
) -> MatrixCandidate:
    candidates = []
    for name, image in zip(names, images):
        matrix = estimate_stain_matrix(
            image,
            method=config.estimator,
            bg_od=bg_od,
            config=config.estimator_config,
            with_residual=True,
        )
        candidates.append(MatrixCandidate(Path(name).stem, matrix))
    candidate = median_matrix(candidates)
    if candidate is None:
        raise ValueError("No candidate stain matrices were available for the unfiltered median baseline.")
    return MatrixCandidate("unfiltered_median", candidate.matrix)


def _write_scores(path: Path, scores) -> None:
    rows = []
    for score in scores:
        rows.append([score.name, score.n_score, score.residual_score, score.he_score, score.f_score])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("name,n_score,residual_score,he_score,f_score\n")
        for row in rows:
            handle.write(f"{row[0]},{row[1]:.12g},{row[2]:.12g},{row[3]:.12g},{row[4]:.12g}\n")


def run_pipeline(config: PipelineConfig, reference: ReferenceProfile | None = None) -> PipelineResult:
    out = ensure_dir(config.output_dir)
    matrix_dir = ensure_dir(out / "Matrix")
    nf_dir = ensure_dir(out / "NF")
    masks_all_dir = ensure_dir(out / "masks_all") if not config.minimal_output else None
    normalized_dir = ensure_dir(out / "normalized")
    normalized_median_dir = ensure_dir(out / "normalized_median")
    unmixing_dir = ensure_dir(out / "unmixing") if not config.minimal_output else None
    unmixing_median_dir = ensure_dir(out / "unmixing_median") if not config.minimal_output else None
    selected_tiles_dir = ensure_dir(out / "selected_tiles") if not config.minimal_output else None

    if reference is None:
        reference = build_reference_profile(config)
    slide_bg = _background_from_dir(config.slide_dir / config.background_subdir)

    candidate_paths = list_images(_candidate_dir(config.slide_dir, config.candidate_subdir))
    prepared = _prepare_patch_data(candidate_paths, slide_bg, reference.nucleus_size_range, config, selected_tiles_dir)
    patches = prepared.patches
    patch_candidates = _estimate_patch_candidates(config, patches, slide_bg)
    median_candidate = _estimate_unfiltered_median_candidate(
        config,
        prepared.all_candidate_names,
        prepared.all_candidate_images,
        slide_bg,
    )
    selected, scores = select_representative_matrix(
        patch_candidates,
        patches,
        top_k=config.top_k_combinations,
        include_global=True,
        he_mode=config.he_mode,
    )

    candidate_images = [p.image for p in patches]
    norm_factors = norm_factors_from_reference(reference.cmax, candidate_images, selected.matrix, bg_od=slide_bg)
    median_norm_factors = norm_factors_from_reference(
        reference.cmax,
        prepared.all_candidate_images,
        median_candidate.matrix,
        bg_od=slide_bg,
    )

    write_csv(matrix_dir / "REF.csv", reference.matrix)
    write_csv(matrix_dir / "FN.csv", selected.matrix)
    write_csv(matrix_dir / "MEDIAN.csv", median_candidate.matrix)
    write_csv(nf_dir / "NF.csv", norm_factors)
    write_csv(nf_dir / "NF_MEDIAN.csv", median_norm_factors)
    (out / "selected_matrix_name.txt").write_text(selected.name + "\n", encoding="utf-8")
    (out / "median_matrix_name.txt").write_text(median_candidate.name + "\n", encoding="utf-8")
    _write_scores(out / "selection_scores.csv", scores)

    test_paths = list_images(_test_dir(config.slide_dir, config.test_subdir))
    for path in test_paths:
        image = read_rgb(path)
        if not config.minimal_output:
            mask = segment_nuclei(image, bg_od=slide_bg, config=config.nuclei_config, backend=config.nuclei_backend)
            h_region, e_region = augment_nuclei_by_color(
                image,
                mask.nuclei,
                mask.tissue,
                prepared.nuclear_color_lower_rgb,
                prepared.nuclear_color_upper_rgb,
            )
            write_mask(masks_all_dir / "watershed_nuclei" / path.name, mask.nuclei)
            write_masked_rgb(masks_all_dir / "watershed_nuclei_rgb" / path.name, image, mask.nuclei)
            write_mask(masks_all_dir / "H_region" / path.name, h_region)
            write_mask(masks_all_dir / "E_region" / path.name, e_region)
            write_masked_rgb(masks_all_dir / "H_region_rgb" / path.name, image, h_region)
            write_masked_rgb(masks_all_dir / "E_region_rgb" / path.name, image, e_region)
        normalized = normalize_image(image, selected.matrix, reference.matrix, norm_factors, bg_od=slide_bg)
        normalized_median = normalize_image(
            image,
            median_candidate.matrix,
            reference.matrix,
            median_norm_factors,
            bg_od=slide_bg,
        )
        write_rgb(normalized_dir / path.name, normalized)
        write_rgb(normalized_median_dir / path.name, normalized_median)

        if not config.minimal_output:
            h_rgb, e_rgb, residual_rgb, _concentrations = reconstruct_stain_channels(image, selected.matrix, bg_od=slide_bg)
            write_rgb(unmixing_dir / f"{path.stem}_H.png", h_rgb)
            write_rgb(unmixing_dir / f"{path.stem}_E.png", e_rgb)
            write_rgb(unmixing_dir / f"{path.stem}_residual.png", residual_rgb)

            median_h_rgb, median_e_rgb, median_residual_rgb, _median_concentrations = reconstruct_stain_channels(
                image,
                median_candidate.matrix,
                bg_od=slide_bg,
            )
            write_rgb(unmixing_median_dir / f"{path.stem}_H.png", median_h_rgb)
            write_rgb(unmixing_median_dir / f"{path.stem}_E.png", median_e_rgb)
            write_rgb(unmixing_median_dir / f"{path.stem}_residual.png", median_residual_rgb)

        if config.write_deconvolution_contract:
            contract_dir = ensure_dir(out / "deconvolution_contract" / path.stem)
            h_contract_rgb, e_contract_rgb, concentrations = reconstruct_stains(image, selected.matrix, bg_od=slide_bg)
            write_rgb(contract_dir / "ori.png", image)
            write_rgb(contract_dir / "H.png", h_contract_rgb)
            write_rgb(contract_dir / "E.png", e_contract_rgb)
            write_matrix_mat(
                contract_dir / "Matrix.mat",
                M=selected.matrix,
                H_concentration=concentrations[0, :].reshape(image.shape[:2]),
                E_concentration=concentrations[1, :].reshape(image.shape[:2]),
                R_concentration=concentrations[2, :].reshape(image.shape[:2]),
            )
    return PipelineResult(selected.matrix, norm_factors, selected.name, normalized_dir)


def _write_batch_summary(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["slide_dir", "status", "selected_matrix_name", "normalized_dir", "output_dir", "error"],
        )
        writer.writeheader()
        writer.writerows(rows)


def run_pipeline_batch(config: PipelineConfig) -> BatchPipelineResult:
    """Run one slide folder directly, or each image-bearing child slide folder."""

    slide_dirs = discover_slide_dirs(config.slide_dir, config.candidate_subdir)
    direct_mode = len(slide_dirs) == 1 and slide_dirs[0].resolve() == config.slide_dir.resolve()
    if direct_mode:
        return BatchPipelineResult([run_pipeline(config)], [], None)

    batch_root = ensure_dir(config.output_dir)
    reference = build_reference_profile(config)
    summary_csv = batch_root / "batch_summary.csv"
    results: list[PipelineResult] = []
    failures: list[tuple[Path, str]] = []
    summary_rows: list[dict[str, str]] = []

    for index, slide in enumerate(slide_dirs, start=1):
        child_output_dir = batch_root / f"{slide.name}_{config.estimator.lower()}"
        child_config = replace(config, slide_dir=slide, output_dir=child_output_dir)
        print(f"[{index}/{len(slide_dirs)}] processing {slide}")
        try:
            result = run_pipeline(child_config, reference=reference)
            results.append(result)
            summary_rows.append(
                {
                    "slide_dir": str(slide),
                    "status": "ok",
                    "selected_matrix_name": result.selected_name,
                    "normalized_dir": str(result.normalized_dir),
                    "output_dir": str(child_output_dir),
                    "error": "",
                }
            )
        except Exception as exc:  # pragma: no cover - batch robustness path
            message = f"{type(exc).__name__}: {exc}"
            failures.append((slide, message))
            summary_rows.append(
                {
                    "slide_dir": str(slide),
                    "status": "failed",
                    "selected_matrix_name": "",
                    "normalized_dir": "",
                    "output_dir": str(child_output_dir),
                    "error": message,
                }
            )
            print(f"[{index}/{len(slide_dirs)}] failed {slide}: {message}")

    _write_batch_summary(summary_csv, summary_rows)
    return BatchPipelineResult(results, failures, summary_csv)
