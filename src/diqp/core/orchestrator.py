"""High-level read-only orchestration for inspect, scan, analyze, and report."""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from diqp.adapters import MappingRequiredError, detect_format, get_adapter
from diqp.analysis.active_learning import run_active_learning_selection
from diqp.analysis.clustering import generate_candidate_crop_thumbnails, run_clustering_analysis
from diqp.analysis.coverage import run_coverage_analysis
from diqp.analysis.cross_class import run_cross_class_analysis
from diqp.analysis.domain import run_domain_analysis
from diqp.analysis.duplicates import run_duplicate_detection
from diqp.analysis.embeddings import (
    EmbeddingBundle,
    EncoderUnavailableError,
    extract_dataset_embeddings,
    load_embedding_index,
    save_embedding_index,
)
from diqp.analysis.geometry import run_geometry_analysis
from diqp.analysis.hard_examples import build_hard_example_queues
from diqp.analysis.impact import analyze_evaluation_evidence
from diqp.analysis.model_audit import run_model_audit
from diqp.analysis.policy_consistency import run_policy_consistency_analysis
from diqp.analysis.quality_dimensions import build_quality_dimensions, build_recommendations
from diqp.analysis.segmentation import generate_segmentation_overlays, run_segmentation_analysis
from diqp.analysis.splits import build_split_report, simulate_split_proposal
from diqp.analysis.statistics import compute_dataset_statistics
from diqp.analysis.structural import run_structural_validation
from diqp.analysis.training_advisor import build_training_readiness
from diqp.analysis.versioning import compare_runs, resolve_run_dir, save_comparison_artifacts
from diqp.config.models import DiqpConfig, save_config, validate_workspace_outside_dataset
from diqp.core.discovery import DiscoveryResult, discover_files
from diqp.core.logging_utils import configure_logging
from diqp.core.manifest import build_run_manifest
from diqp.core.schemas import (
    CanonicalDataset,
    DatasetManifest,
    DetectionResult,
    FindingRecord,
    ModuleExecutionStatus,
    SplitStatus,
)
from diqp.reporting.debug_visualizer import (
    build_crop_thumbnail_details,
    generate_debug_visualizations,
)
from diqp.reporting.renderer import render_html_report
from diqp.storage.artifacts import (
    create_run_dir,
    find_latest_run_dir,
    save_run_artifacts,
    save_split_proposal,
)
from diqp.storage.database import ProjectDatabase, export_review_package


class FormatSelectionError(RuntimeError):
    """Raised when dataset format detection is ambiguous, unknown, or requires mapping."""

    def __init__(self, message: str, detection: DetectionResult) -> None:
        super().__init__(message)
        self.detection = detection


@dataclass(slots=True)
class InspectResult:
    """Read-only dataset inspection outcome."""

    discovery: DiscoveryResult
    detection: DetectionResult
    manifest: DatasetManifest | None = None
    ready_analyses: list[str] = field(default_factory=list)


@dataclass(slots=True)
class RunResult:
    """Completed scan or analyze run outcome."""

    run_id: str
    run_dir: Path
    dataset: CanonicalDataset
    findings: list[FindingRecord]
    summary: dict[str, Any]
    report_path: Path | None = None
    duplicate_groups_payload: dict[str, Any] | None = None


@dataclass(slots=True)
class CombinedPipelineResult:
    """Outcome of a single/combined quick-check, standard-check, or full-check run."""

    run_result: RunResult
    config_initialized: bool = False
    split_proposal: dict[str, Any] | None = None
    split_json_path: Path | None = None
    split_csv_path: Path | None = None
    active_learning_result: dict[str, Any] | None = None


def normalize_analysis_mode(mode: str) -> Literal["quick", "standard", "full"]:
    """Normalize user-facing mode aliases to canonical quick | standard | full."""
    mapping: dict[str, Literal["quick", "standard", "full"]] = {
        "quick": "quick",
        "fast": "quick",
        "standard": "standard",
        "medium": "standard",
        "full": "full",
        "detailed": "full",
    }
    norm = mapping.get(mode.strip().lower())
    if norm is None:
        raise ValueError(
            f"Invalid --mode '{mode}'. Expected quick|fast, standard|medium, or full|detailed."
        )
    return norm


def _select_adapter_or_raise(
    dataset_root: Path,
    discovery: DiscoveryResult,
    config: DiqpConfig,
) -> tuple[DetectionResult, str]:
    detection = detect_format(dataset_root, discovery, config)
    if detection.status == "requires_mapping":
        raise FormatSelectionError(detection.message, detection)
    if detection.status in {"ambiguous", "unknown"} or detection.selected_format is None:
        raise FormatSelectionError(detection.message, detection)
    return detection, detection.selected_format


def run_inspect(
    dataset_root: Path,
    config: DiqpConfig,
    *,
    xml_max_files: int = 20,
) -> InspectResult:
    """Inspect a dataset folder strictly read-only without mutating source files."""
    resolved_root = dataset_root.resolve()
    discovery = discover_files(
        resolved_root,
        config.input.image_extensions,
        recursive=config.input.recursive,
        follow_symlinks=config.input.follow_symlinks,
    )
    detection = detect_format(resolved_root, discovery, config)
    manifest: DatasetManifest | None = None
    if detection.selected_format is not None and detection.status in {"detected", "requires_mapping"}:
        adapter = get_adapter(detection.selected_format)
        manifest = adapter.inspect(resolved_root, discovery, config)

    # Refresh XML schema summary with user-specified max files when XML exists
    if discovery.xml_files and xml_max_files != 20:
        from diqp.core.xml_inspector import inspect_xml_schema

        schema = inspect_xml_schema(resolved_root, discovery.xml_files, max_samples=xml_max_files)
        detection.xml_schema_summary = schema.to_dict()
        if manifest is not None:
            manifest.xml_schema_summary = schema.to_dict()

    ready: list[str] = ["file_discovery", "pairing_diagnostics"]
    if detection.status == "detected":
        ready.extend(["structural_validation (diqp scan)", "dataset_statistics (diqp analyze)"])

    return InspectResult(
        discovery=discovery,
        detection=detection,
        manifest=manifest,
        ready_analyses=ready,
    )


def _filter_dataset(
    dataset: CanonicalDataset,
    *,
    classes: list[str] | None = None,
    split: str | None = None,
) -> None:
    if split:
        if dataset.manifest.split_status != SplitStatus.present:
            raise ValueError(
                f"--split='{split}' requested, but dataset split_status is "
                f"'{dataset.manifest.split_status.value}'. Enable splits.mode='use_existing' with valid split metadata."
            )
        dataset.images = [img for img in dataset.images if img.split == split]

    if classes:
        wanted = set(classes)
        for img in dataset.images:
            img.annotations = [obj for obj in img.annotations if obj.class_name in wanted]


def _execute_pipeline(
    *,
    command: str,
    dataset_root: Path,
    workspace: Path,
    config: DiqpConfig,
    run_statistics: bool,
    run_m2_modules: bool,
    analysis_mode: Literal["quick", "standard", "full"] = "full",
    generate_report: bool,
    include_split_report: bool = False,
    max_images: int | None = None,
    classes: list[str] | None = None,
    split: str | None = None,
    predictions_path: Path | None = None,
    eval_summary_path: Path | None = None,
    compare_eval_path: Path | None = None,
    model_name: str | None = None,
    model_version: str | None = None,
    report_lang: str | None = None,
) -> RunResult:
    quick_mode = analysis_mode == "quick"
    full_mode = analysis_mode == "full"
    t0 = time.perf_counter()
    resolved_root, resolved_ws = validate_workspace_outside_dataset(dataset_root, workspace)
    run_id, run_dir = create_run_dir(resolved_ws)
    logger = configure_logging(run_dir / "diqp.log")
    logger.info("Starting %s on %s -> %s", command, resolved_root, run_dir)

    discovery = discover_files(
        resolved_root,
        config.input.image_extensions,
        recursive=config.input.recursive,
        follow_symlinks=config.input.follow_symlinks,
    )
    _, format_name = _select_adapter_or_raise(resolved_root, discovery, config)
    adapter = get_adapter(format_name)

    try:
        dataset = adapter.parse(resolved_root, discovery, config, max_images=max_images)
    except MappingRequiredError as exc:
        raise FormatSelectionError(str(exc), detect_format(resolved_root, discovery, config)) from exc

    _filter_dataset(dataset, classes=classes, split=split)

    if config.input.fail_on_parse_error:
        critical_diags = [d for d in dataset.diagnostics if d.severity.value == "critical"]
        if critical_diags:
            raise RuntimeError(
                f"Aborting because fail_on_parse_error=True and {len(critical_diags)} critical parse error(s) occurred "
                f"(first: {critical_diags[0].source_file}: {critical_diags[0].message})."
            )

    modules: list[ModuleExecutionStatus] = []

    # Module A: Structural validation
    t_mod = time.perf_counter()
    if config.analysis.structural_validation:
        findings = run_structural_validation(dataset, config)
        modules.append(
            ModuleExecutionStatus(
                module_id="module_a_structural",
                name="Module A — Structural Validation",
                status="completed",
                reason=f"Emitted {len(findings)} finding(s).",
                duration_seconds=round(time.perf_counter() - t_mod, 4),
            )
        )
    else:
        findings = []
        modules.append(
            ModuleExecutionStatus(
                module_id="module_a_structural",
                name="Module A — Structural Validation",
                status="skipped",
                reason="Disabled in configuration.",
            )
        )

    # Module B: Dataset statistics
    t_mod = time.perf_counter()
    if run_statistics and config.analysis.statistics:
        statistics, stat_findings = compute_dataset_statistics(dataset, config)
        findings.extend(stat_findings)
        modules.append(
            ModuleExecutionStatus(
                module_id="module_b_statistics",
                name="Module B — Dataset Statistics",
                status="completed",
                reason=f"Computed summaries for {len(dataset.images)} image(s).",
                duration_seconds=round(time.perf_counter() - t_mod, 4),
            )
        )
    else:
        statistics, _ = compute_dataset_statistics(dataset, config)
        modules.append(
            ModuleExecutionStatus(
                module_id="module_b_statistics",
                name="Module B — Dataset Statistics",
                status="skipped",
                reason="Skipped in scan-only mode." if not run_statistics else "Disabled in configuration.",
            )
        )

    # Module D: Visual embeddings (run in 'full' mode before Module C so image embeddings feed near-dup detection)
    t_mod = time.perf_counter()
    emb_bundle: EmbeddingBundle | None = None
    emb_summary: dict[str, Any] | None = None
    resolved_device = "cpu"
    encoder_info: dict[str, Any] | None = None
    if run_m2_modules and full_mode and config.analysis.embeddings:
        try:
            emb_bundle = extract_dataset_embeddings(dataset, config, resolved_ws)
        except EncoderUnavailableError as exc:
            raise RuntimeError(str(exc)) from exc
        save_embedding_index(run_dir, emb_bundle)
        emb_summary = emb_bundle.summary
        resolved_device = emb_bundle.encoder_meta.device
        encoder_info = emb_bundle.encoder_meta.to_dict()
        modules.append(
            ModuleExecutionStatus(
                module_id="module_d_embeddings",
                name="Module D — Visual Embeddings & Cache",
                status="completed",
                reason=(
                    f"Encoder '{emb_bundle.encoder_meta.name}' on {resolved_device}: "
                    f"{len(emb_bundle.image_ids)} images, {len(emb_bundle.object_ids)} objects "
                    f"(cache hits={emb_bundle.cache_hits}, misses={emb_bundle.cache_misses})."
                ),
                duration_seconds=round(time.perf_counter() - t_mod, 4),
            )
        )
    else:
        skip_reason = (
            "Skipped in scan-only mode."
            if not run_m2_modules
            else (f"Skipped in '{analysis_mode}' mode." if not full_mode else "Disabled in configuration.")
        )
        modules.append(
            ModuleExecutionStatus(
                module_id="module_d_embeddings",
                name="Module D — Visual Embeddings & Cache",
                status="skipped",
                reason=skip_reason,
            )
        )

    # Module C: Duplicates, near-duplicates, burst & leakage
    t_mod = time.perf_counter()
    dup_summary: dict[str, Any] | None = None
    dup_payload: dict[str, Any] | None = None
    if run_m2_modules and config.analysis.duplicate_detection:
        eff_cfg = config
        if analysis_mode == "quick":
            eff_cfg = config.model_copy(deep=True)
            eff_cfg.analysis.duplicates.perceptual_hash = False
            eff_cfg.analysis.duplicates.burst_grouping = False
            eff_cfg.analysis.duplicates.embedding_similarity = False
        elif analysis_mode == "standard":
            eff_cfg = config.model_copy(deep=True)
            eff_cfg.analysis.duplicates.embedding_similarity = False
        img_embs = emb_bundle.image_embedding_map() if emb_bundle is not None else None
        dup_summary, dup_payload, dup_findings = run_duplicate_detection(
            dataset, eff_cfg, image_embeddings=img_embs
        )
        findings.extend(dup_findings)
        modules.append(
            ModuleExecutionStatus(
                module_id="module_c_duplicates",
                name="Module C — Duplicates & Leakage",
                status="completed",
                reason=(
                    f"Found {dup_summary['exact_duplicate_groups']} exact, "
                    f"{dup_summary['phash_near_duplicate_groups']} pHash, "
                    f"{dup_summary['burst_sequence_groups']} burst group(s)."
                ),
                duration_seconds=round(time.perf_counter() - t_mod, 4),
            )
        )
    else:
        modules.append(
            ModuleExecutionStatus(
                module_id="module_c_duplicates",
                name="Module C — Duplicates & Leakage",
                status="skipped",
                reason="Skipped in scan-only mode." if not run_m2_modules else "Disabled in configuration.",
            )
        )

    # Module E & F: Intra-class clustering/outliers & Cross-class similarity
    t_mod = time.perf_counter()
    cluster_summary: dict[str, Any] | None = None
    clusters_payload: dict[str, Any] | None = None
    cross_summary: dict[str, Any] | None = None
    cross_payload: dict[str, Any] | None = None
    crop_thumbnails: dict[str, str] = {}
    if emb_bundle is not None and config.analysis.clustering:
        cluster_summary, clusters_payload, clus_findings, clus_crops = run_clustering_analysis(
            dataset, emb_bundle, config
        )
        findings.extend(clus_findings)
        modules.append(
            ModuleExecutionStatus(
                module_id="module_e_clustering",
                name="Module E — Intra-Class Clustering & Outliers",
                status="completed" if cluster_summary.get("applicable") else "skipped",
                reason=(
                    f"Analyzed {cluster_summary.get('objects_analyzed', 0)} objects across "
                    f"{cluster_summary.get('classes_analyzed', 0)} classes."
                ),
                duration_seconds=round(time.perf_counter() - t_mod, 4),
            )
        )

        t_f = time.perf_counter()
        cross_summary, cross_payload, cross_findings, cross_crops = run_cross_class_analysis(
            dataset, emb_bundle, config
        )
        findings.extend(cross_findings)
        modules.append(
            ModuleExecutionStatus(
                module_id="module_f_cross_class",
                name="Module F — Cross-Class Similarity",
                status="completed" if cross_summary.get("applicable") else "skipped",
                reason=(
                    f"Analyzed {cross_summary.get('classes_count', 0)} classes; "
                    f"surfaced {cross_summary.get('possible_class_inconsistency_candidates', 0)} candidate(s)."
                    if cross_summary.get("applicable")
                    else str(cross_summary.get("note", "Skipped."))
                ),
                duration_seconds=round(time.perf_counter() - t_f, 4),
            )
        )

        all_crop_ids = list(dict.fromkeys([*cross_crops, *clus_crops]))
        crop_thumbnails = generate_candidate_crop_thumbnails(run_dir, dataset, all_crop_ids, config)
    else:
        modules.append(
            ModuleExecutionStatus(
                module_id="module_e_clustering",
                name="Module E — Intra-Class Clustering & Outliers",
                status="skipped",
                reason="Requires Module D embeddings.",
            )
        )
        modules.append(
            ModuleExecutionStatus(
                module_id="module_f_cross_class",
                name="Module F — Cross-Class Similarity",
                status="skipped",
                reason="Requires Module D embeddings.",
            )
        )

    # Module G: Bounding-box geometry quality
    t_mod = time.perf_counter()
    geom_summary: dict[str, Any] | None = None
    obj_geom_metrics: dict[str, dict[str, Any]] | None = None
    if run_m2_modules and not quick_mode and config.analysis.geometry:
        geom_summary, obj_geom_metrics, geom_findings = run_geometry_analysis(dataset, config)
        findings.extend(geom_findings)
        modules.append(
            ModuleExecutionStatus(
                module_id="module_g_geometry",
                name="Module G — BBox Geometry Quality",
                status="completed",
                reason=f"Analyzed {geom_summary['valid_boxes_analyzed']} bounding boxes.",
                duration_seconds=round(time.perf_counter() - t_mod, 4),
            )
        )
    else:
        modules.append(
            ModuleExecutionStatus(
                module_id="module_g_geometry",
                name="Module G — BBox Geometry Quality",
                status="skipped",
                reason="Skipped in scan/quick mode." if (not run_m2_modules or quick_mode) else "Disabled in configuration.",
            )
        )

    # Module H: Instance segmentation quality & overlays
    t_mod = time.perf_counter()
    seg_summary: dict[str, Any] | None = None
    overlay_map: dict[str, str] = {}
    if run_m2_modules and not quick_mode and config.analysis.segmentation:
        seg_summary, seg_findings, seg_flagged_imgs = run_segmentation_analysis(dataset, config)
        findings.extend(seg_findings)
        if seg_summary.get("applicable"):
            overlay_map = generate_segmentation_overlays(run_dir, dataset, seg_flagged_imgs, config)
        modules.append(
            ModuleExecutionStatus(
                module_id="module_h_segmentation",
                name="Module H — Segmentation Quality",
                status="completed" if seg_summary.get("applicable") else "skipped",
                reason=(
                    f"Analyzed {seg_summary['total_instances']} mask/polygon instances; generated {len(overlay_map)} overlay(s)."
                    if seg_summary.get("applicable")
                    else "Not applicable (no polygon or mask annotations present)."
                ),
                duration_seconds=round(time.perf_counter() - t_mod, 4),
            )
        )
    else:
        modules.append(
            ModuleExecutionStatus(
                module_id="module_h_segmentation",
                name="Module H — Segmentation Quality",
                status="skipped",
                reason="Skipped in scan/quick mode." if (not run_m2_modules or quick_mode) else "Disabled in configuration.",
            )
        )

    # Module I: Coverage & diversity
    t_mod = time.perf_counter()
    cov_summary: dict[str, Any] | None = None
    per_img_qual: dict[str, dict[str, Any]] | None = None
    if run_m2_modules and not quick_mode and config.analysis.coverage:
        cov_summary, per_img_qual, cov_findings = run_coverage_analysis(dataset, config)
        findings.extend(cov_findings)
        modules.append(
            ModuleExecutionStatus(
                module_id="module_i_coverage",
                name="Module I — Coverage & Diversity",
                status="completed",
                reason=f"Evaluated {cov_summary['total_images']} images across metadata & visual proxies.",
                duration_seconds=round(time.perf_counter() - t_mod, 4),
            )
        )
    else:
        modules.append(
            ModuleExecutionStatus(
                module_id="module_i_coverage",
                name="Module I — Coverage & Diversity",
                status="skipped",
                reason="Skipped in scan/quick mode." if (not run_m2_modules or quick_mode) else "Disabled in configuration.",
            )
        )

    # Module J: Domain & source bias
    t_mod = time.perf_counter()
    dom_summary: dict[str, Any] | None = None
    if run_m2_modules and not quick_mode and config.analysis.domain_analysis:
        img_embs_j = emb_bundle.image_embedding_map() if emb_bundle is not None else None
        dom_summary, dom_findings = run_domain_analysis(
            dataset,
            config,
            per_image_quality=per_img_qual,
            image_embeddings=img_embs_j,
            clusters_payload=clusters_payload,
        )
        findings.extend(dom_findings)
        modules.append(
            ModuleExecutionStatus(
                module_id="module_j_domain",
                name="Module J — Domain & Source Bias",
                status="completed",
                reason=f"Analyzed {dom_summary['num_source_groups']} source group(s).",
                duration_seconds=round(time.perf_counter() - t_mod, 4),
            )
        )
    else:
        modules.append(
            ModuleExecutionStatus(
                module_id="module_j_domain",
                name="Module J — Domain & Source Bias",
                status="skipped",
                reason="Skipped in scan/quick mode." if (not run_m2_modules or quick_mode) else "Disabled in configuration.",
            )
        )

    # Module K: Annotation policy consistency
    t_mod = time.perf_counter()
    pol_summary: dict[str, Any] | None = None
    if run_m2_modules and not quick_mode and config.analysis.policy_consistency:
        pol_summary, pol_findings = run_policy_consistency_analysis(dataset, config)
        findings.extend(pol_findings)
        modules.append(
            ModuleExecutionStatus(
                module_id="module_k_policy",
                name="Module K — Policy Consistency",
                status="completed",
                reason=f"Surfaced {pol_summary['candidate_findings_count']} policy candidate(s).",
                duration_seconds=round(time.perf_counter() - t_mod, 4),
            )
        )
    else:
        modules.append(
            ModuleExecutionStatus(
                module_id="module_k_policy",
                name="Module K — Policy Consistency",
                status="skipped",
                reason="Skipped in scan/quick mode." if (not run_m2_modules or quick_mode) else "Disabled in configuration.",
            )
        )

    # Module L: Optional model-assisted label audit
    t_mod = time.perf_counter()
    model_audit_summary: dict[str, Any] | None = None
    if predictions_path is not None:
        model_audit_summary, ma_findings = run_model_audit(
            dataset,
            predictions_path,
            config.analysis.model_audit_config,
            config.analysis.size_buckets,
            model_name=model_name,
            model_version=model_version,
        )
        findings.extend(ma_findings)
        modules.append(
            ModuleExecutionStatus(
                module_id="module_l_model_audit",
                name="Module L — Model-Assisted Audit",
                status="completed",
                reason=(
                    f"Evaluated predictions from '{model_audit_summary['model'].get('model_name')}': "
                    f"{len(ma_findings)} finding(s)."
                ),
                duration_seconds=round(time.perf_counter() - t_mod, 4),
            )
        )
    else:
        modules.append(
            ModuleExecutionStatus(
                module_id="module_l_model_audit",
                name="Module L — Model-Assisted Audit",
                status="skipped",
                reason="No predictions supplied (use --predictions or 'diqp audit-predictions').",
            )
        )

    # Module P: Existing evaluation evidence & compatible comparison
    t_mod = time.perf_counter()
    evaluation_evidence: dict[str, Any] | None = None
    if eval_summary_path is not None:
        evaluation_evidence, ev_findings = analyze_evaluation_evidence(
            eval_summary_path,
            dataset=dataset,
            compare_summary_path=compare_eval_path,
        )
        findings.extend(ev_findings)
        modules.append(
            ModuleExecutionStatus(
                module_id="module_p_evaluation_evidence",
                name="Module P — Evaluation Evidence",
                status="completed",
                reason="Validated existing evaluation summary and slice denominators.",
                duration_seconds=round(time.perf_counter() - t_mod, 4),
            )
        )
    else:
        modules.append(
            ModuleExecutionStatus(
                module_id="module_p_evaluation_evidence",
                name="Module P — Evaluation Evidence",
                status="skipped",
                reason="No evaluation summary supplied (--eval-summary).",
            )
        )

    # Module M: Hard-example mining (4 separate ranked queues)
    t_mod = time.perf_counter()
    hard_examples_summary: dict[str, Any] | None = None
    if run_m2_modules and not quick_mode and config.analysis.hard_examples:
        hard_examples_summary = build_hard_example_queues(
            dataset,
            findings,
            size_buckets=config.analysis.size_buckets,
            coverage_summary=cov_summary,
            per_image_quality=per_img_qual,
            model_audit_summary=model_audit_summary,
        )
        modules.append(
            ModuleExecutionStatus(
                module_id="module_m_hard_examples",
                name="Module M — Hard-Example Mining",
                status="completed",
                reason=(
                    f"Built 4 ranked queues: "
                    f"review={hard_examples_summary['queue_counts']['annotation_review_candidates']}, "
                    f"model_fail={hard_examples_summary['queue_counts']['model_failure_candidates']}, "
                    f"rare={hard_examples_summary['queue_counts']['rare_coverage_candidates']}, "
                    f"difficult_valid={hard_examples_summary['queue_counts']['difficult_but_valid_examples']}."
                ),
                duration_seconds=round(time.perf_counter() - t_mod, 4),
            )
        )
    else:
        modules.append(
            ModuleExecutionStatus(
                module_id="module_m_hard_examples",
                name="Module M — Hard-Example Mining",
                status="skipped",
                reason="Skipped in scan/quick mode." if (not run_m2_modules or quick_mode) else "Disabled in configuration.",
            )
        )

    quality_dims = build_quality_dimensions(
        dataset,
        findings,
        statistics,
        duplicates_summary=dup_summary,
        geometry_summary=geom_summary,
        segmentation_summary=seg_summary,
        embeddings_summary=emb_summary,
        clustering_summary=cluster_summary,
        cross_class_summary=cross_summary,
        coverage_summary=cov_summary,
        domain_summary=dom_summary,
        policy_summary=pol_summary,
        model_audit_summary=model_audit_summary,
    )
    recommendations = build_recommendations(
        dataset,
        findings,
        statistics,
        duplicates_summary=dup_summary,
        geometry_summary=geom_summary,
        segmentation_summary=seg_summary,
        embeddings_summary=emb_summary,
        clustering_summary=cluster_summary,
        cross_class_summary=cross_summary,
        coverage_summary=cov_summary,
        domain_summary=dom_summary,
        policy_summary=pol_summary,
        model_audit_summary=model_audit_summary,
    )

    ann_type_counts = dict(
        Counter(obj.annotation_type.value for im in dataset.images for obj in im.annotations)
    )
    training_readiness = build_training_readiness(
        statistics=statistics,
        findings=findings,
        dataset_manifest=dataset.manifest.model_dump(mode="json"),
        analysis_mode=analysis_mode if run_statistics else "scan",
        duplicates_summary=dup_summary,
        geometry_summary=geom_summary,
        segmentation_summary=seg_summary,
        clustering_summary=cluster_summary,
        cross_class_summary=cross_summary,
        coverage_summary=cov_summary,
        domain_summary=dom_summary,
        policy_summary=pol_summary,
        model_audit_summary=model_audit_summary,
        annotation_type_counts=ann_type_counts,
    )
    split_report_payload: dict[str, Any] | None = None
    if include_split_report:
        split_report_payload = build_split_report(dataset, dup_payload)

    debug_visuals = generate_debug_visualizations(run_dir, dataset, findings, config)
    crop_thumbnail_details = build_crop_thumbnail_details(
        dataset, findings, crop_thumbnails, debug_visuals
    )

    has_critical = any(f.severity.value == "critical" for f in findings)
    manifest = build_run_manifest(
        run_id=run_id,
        command=command,
        dataset_root=resolved_root,
        workspace_dir=resolved_ws,
        dataset=dataset,
        modules=modules,
        duration_seconds=time.perf_counter() - t0,
        status="completed_with_errors" if has_critical else "completed",
        compute_device=resolved_device,
        encoder_info=encoder_info,
    )

    summary = save_run_artifacts(
        run_dir=run_dir,
        config=config,
        manifest=manifest,
        dataset=dataset,
        findings=findings,
        statistics=statistics,
        quality_dimensions=quality_dims,
        recommendations=recommendations,
        duplicate_groups_payload=dup_payload,
        geometry_summary=geom_summary,
        object_geometry_metrics=obj_geom_metrics,
        segmentation_summary=seg_summary,
        overlay_map=overlay_map,
        embeddings_summary=emb_summary,
        clustering_summary=cluster_summary,
        clusters_payload=clusters_payload,
        cross_class_summary=cross_summary,
        cross_class_payload=cross_payload,
        crop_thumbnails=crop_thumbnails,
        coverage_summary=cov_summary,
        per_image_quality=per_img_qual,
        domain_summary=dom_summary,
        policy_summary=pol_summary,
        model_audit_summary=model_audit_summary,
        evaluation_evidence=evaluation_evidence,
        hard_examples_summary=hard_examples_summary,
        analysis_mode=analysis_mode if run_statistics else "scan",
        training_readiness=training_readiness,
        split_report=split_report_payload,
        debug_visuals=debug_visuals,
        crop_thumbnail_details=crop_thumbnail_details,
    )

    with ProjectDatabase(resolved_ws / "diqp.sqlite") as db:
        db.record_run(manifest, len(findings), run_dir)

    report_path: Path | None = None
    if generate_report:
        lang = report_lang or config.reporting.language
        report_path = render_html_report(run_dir, lang=lang)

    logger.info("Finished %s in %.2fs", command, time.perf_counter() - t0)
    return RunResult(
        run_id=run_id,
        run_dir=run_dir,
        dataset=dataset,
        findings=findings,
        summary=summary,
        report_path=report_path,
        duplicate_groups_payload=dup_payload,
    )


def run_scan(
    dataset_root: Path,
    workspace: Path,
    config: DiqpConfig,
    *,
    max_images: int | None = None,
    classes: list[str] | None = None,
    split: str | None = None,
    generate_report: bool = False,
) -> RunResult:
    """Parse dataset and run Module A structural validation only."""
    return _execute_pipeline(
        command="scan",
        dataset_root=dataset_root,
        workspace=workspace,
        config=config,
        run_statistics=False,
        run_m2_modules=False,
        analysis_mode="quick",
        generate_report=generate_report,
        max_images=max_images,
        classes=classes,
        split=split,
    )


def run_analyze(
    dataset_root: Path,
    workspace: Path,
    config: DiqpConfig,
    *,
    mode: str = "full",
    max_images: int | None = None,
    classes: list[str] | None = None,
    split: str | None = None,
    generate_report: bool = True,
    include_split_report: bool = False,
    predictions_path: Path | None = None,
    eval_summary_path: Path | None = None,
    compare_eval_path: Path | None = None,
    model_name: str | None = None,
    model_version: str | None = None,
    report_lang: str | None = None,
) -> RunResult:
    """Parse dataset and run structural validation + dataset statistics + HTML report."""
    norm_mode = normalize_analysis_mode(mode)
    return _execute_pipeline(
        command=f"analyze ({norm_mode})",
        dataset_root=dataset_root,
        workspace=workspace,
        config=config,
        run_statistics=True,
        run_m2_modules=True,
        analysis_mode=norm_mode,
        generate_report=generate_report,
        include_split_report=include_split_report,
        max_images=max_images,
        classes=classes,
        split=split,
        predictions_path=predictions_path,
        eval_summary_path=eval_summary_path,
        compare_eval_path=compare_eval_path,
        model_name=model_name,
        model_version=model_version,
        report_lang=report_lang,
    )


def run_combined_check(
    dataset_root: Path,
    workspace: Path,
    config: DiqpConfig,
    *,
    mode: str = "full",
    command_name: str = "full-check",
    auto_init: bool = True,
    include_split_report: bool = True,
    plan_splits: bool = False,
    split_strategy: str = "group_stratified",
    split_seed: int = 42,
    unlabeled_dir: Path | None = None,
    unlabeled_budget: int = 100,
    unlabeled_strategy: str = "hybrid",
    max_images: int | None = None,
    classes: list[str] | None = None,
    split: str | None = None,
    generate_report: bool = True,
    predictions_path: Path | None = None,
    eval_summary_path: Path | None = None,
    compare_eval_path: Path | None = None,
    model_name: str | None = None,
    model_version: str | None = None,
    report_lang: str | None = None,
) -> CombinedPipelineResult:
    """Ergonomic single-entry command combining init, analysis, split report/simulation, and active learning."""
    resolved_ds, resolved_ws = validate_workspace_outside_dataset(dataset_root, workspace)
    config_initialized = False
    cfg_file = resolved_ws / "diqp.yaml"
    if auto_init and not cfg_file.is_file():
        save_config(config, cfg_file)
        config_initialized = True

    norm_mode = normalize_analysis_mode(mode)
    run_res = _execute_pipeline(
        command=command_name,
        dataset_root=resolved_ds,
        workspace=resolved_ws,
        config=config,
        run_statistics=True,
        run_m2_modules=True,
        analysis_mode=norm_mode,
        generate_report=generate_report,
        include_split_report=include_split_report,
        max_images=max_images,
        classes=classes,
        split=split,
        predictions_path=predictions_path,
        eval_summary_path=eval_summary_path,
        compare_eval_path=compare_eval_path,
        model_name=model_name,
        model_version=model_version,
        report_lang=report_lang,
    )

    split_prop: dict[str, Any] | None = None
    split_json_p: Path | None = None
    split_csv_p: Path | None = None
    if plan_splits:
        dup_payload = run_res.duplicate_groups_payload
        if dup_payload is None:
            _, dup_payload, _ = run_duplicate_detection(run_res.dataset, config)
        split_prop = simulate_split_proposal(
            run_res.dataset,
            strategy=split_strategy,
            ratios=config.splits.ratios,
            seed=split_seed,
            group_by=config.splits.group_by,
            include_exact_duplicates=True,
            include_near_duplicates=True,
            include_burst_groups=True,
            duplicate_groups_payload=dup_payload,
        )
        split_json_p, split_csv_p = save_split_proposal(resolved_ws, split_prop)

    al_res: dict[str, Any] | None = None
    if unlabeled_dir is not None:
        al_res = run_select_unlabeled(
            unlabeled_dir,
            resolved_ws,
            config,
            budget=unlabeled_budget,
            strategy=unlabeled_strategy,
            run_id=run_res.run_id,
        )

    return CombinedPipelineResult(
        run_result=run_res,
        config_initialized=config_initialized,
        split_proposal=split_prop,
        split_json_path=split_json_p,
        split_csv_path=split_csv_p,
        active_learning_result=al_res,
    )


def run_audit_predictions(
    dataset_root: Path,
    predictions_path: Path,
    workspace: Path,
    config: DiqpConfig,
    *,
    eval_summary_path: Path | None = None,
    compare_eval_path: Path | None = None,
    model_name: str | None = None,
    model_version: str | None = None,
    generate_report: bool = True,
    report_lang: str | None = None,
) -> RunResult:
    """Run dataset analysis focused on model prediction audit + evaluation evidence + hard examples."""
    return _execute_pipeline(
        command="audit-predictions",
        dataset_root=dataset_root,
        workspace=workspace,
        config=config,
        run_statistics=True,
        run_m2_modules=True,
        analysis_mode="full",
        generate_report=generate_report,
        predictions_path=predictions_path,
        eval_summary_path=eval_summary_path,
        compare_eval_path=compare_eval_path,
        model_name=model_name,
        model_version=model_version,
        report_lang=report_lang,
    )


def run_select_unlabeled(
    unlabeled_dir: Path,
    workspace: Path,
    config: DiqpConfig,
    *,
    budget: int | None = None,
    strategy: str = "hybrid",
    run_id: str | None = None,
    uncertainty_path: Path | None = None,
    source_priorities: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run Module N active-learning shortlist selection against an unlabeled image folder."""
    resolved_unlabeled, resolved_ws = validate_workspace_outside_dataset(unlabeled_dir, workspace)
    labeled_embs = None
    labeled_encoder_meta: dict[str, Any] | None = None
    try:
        run_dir = (resolved_ws / "runs" / run_id) if run_id else find_latest_run_dir(resolved_ws)
        idx = load_embedding_index(run_dir)
        if idx is not None:
            labeled_embs = idx.get("image_embeddings")
            labeled_encoder_meta = (idx.get("meta") or {}).get("encoder")
    except FileNotFoundError:
        labeled_embs = None
        labeled_encoder_meta = None

    return run_active_learning_selection(
        resolved_unlabeled,
        budget=budget if budget is not None else config.analysis.active_learning_config.default_budget,
        config=config,
        workspace=resolved_ws,
        strategy=strategy,
        labeled_image_embeddings=labeled_embs,
        labeled_encoder_meta=labeled_encoder_meta,
        uncertainty_path=uncertainty_path,
        source_priorities=source_priorities,
    )


def _parse_for_split_tools(
    dataset_root: Path,
    workspace: Path | None,
    config: DiqpConfig,
) -> tuple[Path, CanonicalDataset, dict[str, Any]]:
    resolved_root = dataset_root.resolve()
    if workspace is not None:
        resolved_root, _ = validate_workspace_outside_dataset(resolved_root, workspace)
    discovery = discover_files(
        resolved_root,
        config.input.image_extensions,
        recursive=config.input.recursive,
        follow_symlinks=config.input.follow_symlinks,
    )
    _, format_name = _select_adapter_or_raise(resolved_root, discovery, config)
    dataset = get_adapter(format_name).parse(resolved_root, discovery, config)
    _, dup_payload, _ = run_duplicate_detection(dataset, config)
    return resolved_root, dataset, dup_payload


def run_split_report(
    dataset_root: Path,
    workspace: Path | None,
    config: DiqpConfig,
) -> dict[str, Any]:
    """Produce an informational summary of existing split metadata and cross-split leakage."""
    _, dataset, dup_payload = _parse_for_split_tools(dataset_root, workspace, config)
    return build_split_report(dataset, dup_payload)


def run_plan_splits(
    dataset_root: Path,
    workspace: Path,
    config: DiqpConfig,
    *,
    strategy: str = "group_stratified",
    group_by: str | None = None,
    group_csv: Path | None = None,
    ratios: dict[str, float] | None = None,
    seed: int = 42,
    include_near_duplicates: bool = True,
    include_burst_groups: bool = True,
) -> tuple[dict[str, Any], Path, Path]:
    """Simulate a group-aware split proposal and save manifest inside workspace only."""
    _, resolved_ws = validate_workspace_outside_dataset(dataset_root, workspace)
    _, dataset, dup_payload = _parse_for_split_tools(dataset_root, resolved_ws, config)
    proposal = simulate_split_proposal(
        dataset,
        strategy=strategy,
        ratios=ratios or config.splits.ratios,
        seed=seed,
        group_by=group_by if group_by is not None else config.splits.group_by,
        include_exact_duplicates=True,
        include_near_duplicates=include_near_duplicates,
        include_burst_groups=include_burst_groups,
        group_csv=group_csv,
        duplicate_groups_payload=dup_payload,
    )
    json_path, csv_path = save_split_proposal(resolved_ws, proposal)
    return proposal, json_path, csv_path


def run_compare(
    run_a: str,
    run_b: str,
    workspace: Path | None,
) -> tuple[dict[str, Any], Path | None, Path | None]:
    """Compare two immutable run directories and optionally save comparison reports."""
    resolved_ws = workspace.resolve() if workspace is not None else None
    dir_a = resolve_run_dir(resolved_ws, run_a)
    dir_b = resolve_run_dir(resolved_ws, run_b)
    diff = compare_runs(dir_a, dir_b)
    if resolved_ws is not None:
        json_p, html_p = save_comparison_artifacts(resolved_ws, diff)
        return diff, json_p, html_p
    return diff, None, None


def run_export_review(
    workspace: Path,
    *,
    run_id: str | None = None,
    decisions_filter: list[str] | None = None,
    severities_filter: list[str] | None = None,
    output_dir: Path | None = None,
) -> dict[str, Path]:
    """Export findings + SQLite review notes without altering source dataset."""
    resolved_ws = workspace.resolve()
    run_dir = (resolved_ws / "runs" / run_id) if run_id else find_latest_run_dir(resolved_ws)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: '{run_dir}'.")
    return export_review_package(
        resolved_ws,
        run_dir,
        decisions_filter=decisions_filter,
        severities_filter=severities_filter,
        output_dir=output_dir,
    )


def run_report(workspace: Path, run_id: str | None = None, *, lang: str = "vi") -> Path:
    """Regenerate HTML report from an existing run directory in workspace."""
    resolved_ws = workspace.resolve()
    run_dir = (resolved_ws / "runs" / run_id) if run_id else find_latest_run_dir(resolved_ws)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: '{run_dir}'.")
    return render_html_report(run_dir, lang=lang)
