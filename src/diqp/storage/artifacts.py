"""Immutable run artifact storage and loader (never writes inside source dataset_root)."""

from __future__ import annotations

import csv
import json
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageFile

from diqp.config.models import DiqpConfig, save_config
from diqp.core.schemas import (
    CanonicalDataset,
    FindingRecord,
    QualityDimension,
    RecommendationItem,
    RunManifest,
)


@dataclass(slots=True)
class LoadedRunArtifacts:
    """Artifacts loaded from a persisted workspace run directory."""

    run_dir: Path
    manifest: dict[str, Any]
    summary: dict[str, Any]
    findings: list[dict[str, Any]]
    config_raw: str


def create_run_dir(workspace: Path) -> tuple[str, Path]:
    """Create a fresh immutable run directory under `workspace/runs/<run_id>`."""
    runs_root = workspace / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y-%m-%d_%H%M%S")
    for _ in range(10):
        run_id = f"{ts}_{secrets.token_hex(3)}"
        candidate = runs_root / run_id
        if not candidate.exists():
            candidate.mkdir(parents=True, exist_ok=False)
            (candidate / "statistics").mkdir(exist_ok=True)
            (candidate / "report").mkdir(exist_ok=True)
            return run_id, candidate
    raise RuntimeError("Could not allocate a unique run directory ID.")


def find_latest_run_dir(workspace: Path) -> Path:
    """Locate the most recent run directory inside `workspace/runs`."""
    runs_root = workspace / "runs"
    if not runs_root.is_dir():
        raise FileNotFoundError(f"No runs directory found at '{runs_root}'.")
    candidates = sorted(
        [p for p in runs_root.iterdir() if p.is_dir() and (p / "summary.json").is_file()],
        key=lambda p: ((p / "summary.json").stat().st_mtime_ns, p.name),
    )
    if not candidates:
        raise FileNotFoundError(f"No completed run artifacts found under '{runs_root}'.")
    return candidates[-1]


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _generate_thumbnails(
    run_dir: Path,
    dataset: CanonicalDataset,
    findings: list[FindingRecord],
    config: DiqpConfig,
) -> dict[str, str]:
    """Create JPEG thumbnails in workspace/runs/<run_id>/thumbnails/ strictly read-only on source."""
    if not config.privacy.store_thumbnails or config.privacy.max_thumbnails <= 0:
        return {}

    thumb_dir = run_dir / "thumbnails"
    thumb_dir.mkdir(parents=True, exist_ok=True)

    finding_img_ids = [f.image_id for f in findings if f.image_id is not None]
    prioritized_ids: list[str] = []
    seen: set[str] = set()
    for iid in finding_img_ids:
        if iid not in seen:
            seen.add(iid)
            prioritized_ids.append(iid)
    for img in dataset.images:
        if img.image_id not in seen:
            seen.add(img.image_id)
            prioritized_ids.append(img.image_id)

    img_by_id = {img.image_id: img for img in dataset.images}
    max_dim = config.privacy.thumbnail_max_size
    limit = config.privacy.max_thumbnails
    created: dict[str, str] = {}

    prev_trunc = ImageFile.LOAD_TRUNCATED_IMAGES
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    try:
        for iid in prioritized_ids:
            if len(created) >= limit:
                break
            rec = img_by_id.get(iid)
            if rec is None or not rec.readable:
                continue
            src_path = Path(rec.absolute_path)
            if not src_path.is_file():
                continue
            try:
                with open(src_path, "rb") as fh:
                    with Image.open(fh) as im:
                        rgb = im.convert("RGB")
                        rgb.thumbnail((max_dim, max_dim))
                        out_name = f"{iid}.jpg"
                        out_path = thumb_dir / out_name
                        rgb.save(out_path, format="JPEG", quality=82)
                        created[iid] = f"../thumbnails/{out_name}"
            except Exception:
                continue
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = prev_trunc

    return created


def _write_optional_parquet(
    run_dir: Path,
    image_rows: list[dict[str, Any]],
    object_rows: list[dict[str, Any]],
) -> tuple[bool, str]:
    try:
        import pandas as pd
        import pyarrow  # noqa: F401
    except ImportError:
        return False, "Optional extra 'diqp[parquet]' (pandas/pyarrow) not installed; CSV exports written."

    pd.DataFrame(image_rows).to_parquet(run_dir / "images.parquet", index=False)
    pd.DataFrame(object_rows).to_parquet(run_dir / "objects.parquet", index=False)
    return True, "Wrote images.parquet and objects.parquet."


def save_split_proposal(workspace: Path, proposal: dict[str, Any]) -> tuple[Path, Path]:
    """Save an informational split simulation manifest (JSON + CSV) inside workspace/splits/."""
    splits_dir = workspace / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y-%m-%d_%H%M%S")
    strategy = str(proposal.get("strategy", "proposal"))
    stem = f"{ts}_{strategy}_proposal"
    json_path = splits_dir / f"{stem}.json"
    csv_path = splits_dir / f"{stem}.csv"

    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(proposal, fh, indent=2)

    assignments = proposal.get("assignments", [])
    _write_csv(
        csv_path,
        ["image_id", "relative_path", "split", "group_id", "source_group"],
        assignments,
    )
    return json_path, csv_path


def save_run_artifacts(
    *,
    run_dir: Path,
    config: DiqpConfig,
    manifest: RunManifest,
    dataset: CanonicalDataset,
    findings: list[FindingRecord],
    statistics: dict[str, Any],
    quality_dimensions: list[QualityDimension],
    recommendations: list[RecommendationItem],
    duplicate_groups_payload: dict[str, Any] | None = None,
    geometry_summary: dict[str, Any] | None = None,
    object_geometry_metrics: dict[str, dict[str, Any]] | None = None,
    segmentation_summary: dict[str, Any] | None = None,
    overlay_map: dict[str, str] | None = None,
    embeddings_summary: dict[str, Any] | None = None,
    clustering_summary: dict[str, Any] | None = None,
    clusters_payload: dict[str, Any] | None = None,
    cross_class_summary: dict[str, Any] | None = None,
    cross_class_payload: dict[str, Any] | None = None,
    crop_thumbnails: dict[str, str] | None = None,
    coverage_summary: dict[str, Any] | None = None,
    per_image_quality: dict[str, dict[str, Any]] | None = None,
    domain_summary: dict[str, Any] | None = None,
    policy_summary: dict[str, Any] | None = None,
    model_audit_summary: dict[str, Any] | None = None,
    evaluation_evidence: dict[str, Any] | None = None,
    hard_examples_summary: dict[str, Any] | None = None,
    analysis_mode: str = "full",
    training_readiness: dict[str, Any] | None = None,
    split_report: dict[str, Any] | None = None,
    debug_visuals: dict[str, Any] | None = None,
    crop_thumbnail_details: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Persist all run artifacts cleanly inside `run_dir`."""
    save_config(config, run_dir / "config.resolved.yaml")

    # 1. Findings JSONL
    with open(run_dir / "findings.jsonl", "w", encoding="utf-8") as fh:
        for finding in findings:
            fh.write(finding.model_dump_json() + "\n")

    # 2. Thumbnails (optional)
    thumbnail_map = _generate_thumbnails(run_dir, dataset, findings, config)

    # 3. Tabular CSV exports
    class_rows = [
        {
            "class_id": c["class_id"],
            "class_name": c["class_name"],
            "object_count": c["object_count"],
            "object_pct": c["object_pct"],
            "image_count": c["image_count"],
            "image_pct": c["image_pct"],
            "mean_objects_per_present_image": c["mean_objects_per_present_image"],
            "small_count": c["size_buckets"]["small"],
            "medium_count": c["size_buckets"]["medium"],
            "large_count": c["size_buckets"]["large"],
            "median_bbox_area": c["bbox_area"]["median"],
            "median_aspect_ratio": c["bbox_aspect_ratio"]["median"],
        }
        for c in statistics.get("classes", [])
    ]
    _write_csv(
        run_dir / "statistics" / "class_statistics.csv",
        [
            "class_id",
            "class_name",
            "object_count",
            "object_pct",
            "image_count",
            "image_pct",
            "mean_objects_per_present_image",
            "small_count",
            "medium_count",
            "large_count",
            "median_bbox_area",
            "median_aspect_ratio",
        ],
        class_rows,
    )

    qual_lookup = per_image_quality or {}
    image_rows = []
    for img in dataset.images:
        iq = qual_lookup.get(img.image_id, {})
        image_rows.append(
            {
                "image_id": img.image_id,
                "relative_path": img.relative_path,
                "width": img.width,
                "height": img.height,
                "channels": img.channels,
                "image_format": img.image_format,
                "readable": img.readable,
                "file_size": img.file_size,
                "sha256": img.sha256,
                "split": img.split,
                "split_source": img.split_source,
                "source_group": img.source_group,
                "annotation_file": img.annotation_file,
                "pair_status": img.pair_status.value,
                "object_count": len(img.annotations),
                "brightness_mean": iq.get("brightness_mean"),
                "contrast_std": iq.get("contrast_std"),
                "blur_laplacian_var": iq.get("blur_laplacian_var"),
                "brightness_bucket": iq.get("brightness_bucket"),
                "blur_bucket": iq.get("blur_bucket"),
                "crowding_bucket": iq.get("crowding_bucket"),
            }
        )
    _write_csv(
        run_dir / "statistics" / "images.csv",
        [
            "image_id",
            "relative_path",
            "width",
            "height",
            "channels",
            "image_format",
            "readable",
            "file_size",
            "sha256",
            "split",
            "split_source",
            "source_group",
            "annotation_file",
            "pair_status",
            "object_count",
            "brightness_mean",
            "contrast_std",
            "blur_laplacian_var",
            "brightness_bucket",
            "blur_bucket",
            "crowding_bucket",
        ],
        image_rows,
    )

    geom_metrics_lookup = object_geometry_metrics or {}
    object_rows = []
    for img in dataset.images:
        for obj in img.annotations:
            gm = geom_metrics_lookup.get(obj.object_id, {})
            object_rows.append(
                {
                    "object_id": obj.object_id,
                    "image_id": obj.image_id,
                    "image_path": img.relative_path,
                    "class_id": obj.class_id,
                    "class_name": obj.class_name,
                    "original_class_id": obj.original_class_id,
                    "annotation_type": obj.annotation_type.value,
                    "xmin": obj.bbox_xyxy[0] if obj.bbox_xyxy and len(obj.bbox_xyxy) == 4 else None,
                    "ymin": obj.bbox_xyxy[1] if obj.bbox_xyxy and len(obj.bbox_xyxy) == 4 else None,
                    "xmax": obj.bbox_xyxy[2] if obj.bbox_xyxy and len(obj.bbox_xyxy) == 4 else None,
                    "ymax": obj.bbox_xyxy[3] if obj.bbox_xyxy and len(obj.bbox_xyxy) == 4 else None,
                    "bbox_width": gm.get("bbox_width"),
                    "bbox_height": gm.get("bbox_height"),
                    "bbox_area": gm.get("bbox_area"),
                    "bbox_rel_area": gm.get("bbox_rel_area"),
                    "aspect_ratio": gm.get("aspect_ratio"),
                    "border_distance_px": gm.get("border_distance_px"),
                    "is_border_clipped": gm.get("is_border_clipped"),
                    "polygon_points": len(obj.polygon) if obj.polygon else 0,
                    "source_file": obj.source_file,
                    "source_line": obj.source_line,
                }
            )
    _write_csv(
        run_dir / "statistics" / "objects.csv",
        [
            "object_id",
            "image_id",
            "image_path",
            "class_id",
            "class_name",
            "original_class_id",
            "annotation_type",
            "xmin",
            "ymin",
            "xmax",
            "ymax",
            "bbox_width",
            "bbox_height",
            "bbox_area",
            "bbox_rel_area",
            "aspect_ratio",
            "border_distance_px",
            "is_border_clipped",
            "polygon_points",
            "source_file",
            "source_line",
        ],
        object_rows,
    )

    coocc = statistics.get("cooccurrence", {})
    coocc_classes = coocc.get("classes", [])
    coocc_matrix = coocc.get("matrix", [])
    with open(run_dir / "statistics" / "cooccurrence.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["class_name", *coocc_classes])
        for cname, row in zip(coocc_classes, coocc_matrix, strict=True):
            writer.writerow([cname, *row])

    sg_rows = [
        {
            "source_group": sg["source_group"],
            "image_count": sg["image_count"],
            "image_pct": sg["image_pct"],
            "object_count": sg["object_count"],
            "object_pct": sg["object_pct"],
        }
        for sg in statistics.get("source_groups", [])
    ]
    _write_csv(
        run_dir / "statistics" / "source_groups.csv",
        ["source_group", "image_count", "image_pct", "object_count", "object_pct"],
        sg_rows,
    )

    review_rows = [
        {
            "finding_id": f.finding_id,
            "severity": f.severity.value,
            "category": f.category.value,
            "info_category": f.info_category.value,
            "type": f.type,
            "confidence": f.confidence,
            "image_path": f.image_path or "",
            "object_id": f.object_id or "",
            "class_name": f.class_name or "",
            "source_file": f.source_file or "",
            "source_line": f.source_line if f.source_line is not None else "",
            "explanation": f.explanation,
            "recommended_action": f.recommended_action,
            "status": f.status,
        }
        for f in findings
    ]
    _write_csv(
        run_dir / "statistics" / "review_queue.csv",
        [
            "finding_id",
            "severity",
            "category",
            "info_category",
            "type",
            "confidence",
            "image_path",
            "object_id",
            "class_name",
            "source_file",
            "source_line",
            "explanation",
            "recommended_action",
            "status",
        ],
        review_rows,
    )

    parquet_written, parquet_note = _write_optional_parquet(run_dir, image_rows, object_rows)

    if duplicate_groups_payload is not None:
        with open(run_dir / "duplicate_groups.json", "w", encoding="utf-8") as fh:
            json.dump(duplicate_groups_payload, fh, indent=2)
    if geometry_summary is not None:
        with open(run_dir / "geometry_summary.json", "w", encoding="utf-8") as fh:
            json.dump(geometry_summary, fh, indent=2)
    if segmentation_summary is not None:
        with open(run_dir / "segmentation_summary.json", "w", encoding="utf-8") as fh:
            json.dump(segmentation_summary, fh, indent=2)
    if clusters_payload is not None:
        with open(run_dir / "clusters.json", "w", encoding="utf-8") as fh:
            json.dump(clusters_payload, fh, indent=2)
    if cross_class_payload is not None:
        with open(run_dir / "cross_class_similarity.json", "w", encoding="utf-8") as fh:
            json.dump(cross_class_payload, fh, indent=2)
    if coverage_summary is not None:
        with open(run_dir / "coverage_summary.json", "w", encoding="utf-8") as fh:
            json.dump(coverage_summary, fh, indent=2)
    if domain_summary is not None:
        with open(run_dir / "domain_summary.json", "w", encoding="utf-8") as fh:
            json.dump(domain_summary, fh, indent=2)
    if policy_summary is not None:
        with open(run_dir / "policy_consistency.json", "w", encoding="utf-8") as fh:
            json.dump(policy_summary, fh, indent=2)
    if model_audit_summary is not None:
        with open(run_dir / "model_audit.json", "w", encoding="utf-8") as fh:
            json.dump(model_audit_summary, fh, indent=2)
    if evaluation_evidence is not None:
        with open(run_dir / "evaluation_evidence.json", "w", encoding="utf-8") as fh:
            json.dump(evaluation_evidence, fh, indent=2)
    if hard_examples_summary is not None:
        with open(run_dir / "hard_examples.json", "w", encoding="utf-8") as fh:
            json.dump(hard_examples_summary, fh, indent=2)
    if training_readiness is not None:
        with open(run_dir / "training_readiness.json", "w", encoding="utf-8") as fh:
            json.dump(training_readiness, fh, indent=2)
    if split_report is not None:
        with open(run_dir / "split_report.json", "w", encoding="utf-8") as fh:
            json.dump(split_report, fh, indent=2)

    # 4. Findings counts and summary.json
    sev_counts: dict[str, int] = {"critical": 0, "high": 0, "medium": 0, "low": 0, "info": 0}
    cat_counts: dict[str, int] = {}
    info_cat_counts: dict[str, int] = {}
    type_counts: dict[str, int] = {}
    for f in findings:
        sev_counts[f.severity.value] = sev_counts.get(f.severity.value, 0) + 1
        cat_counts[f.category.value] = cat_counts.get(f.category.value, 0) + 1
        info_cat_counts[f.info_category.value] = info_cat_counts.get(f.info_category.value, 0) + 1
        type_counts[f.type] = type_counts.get(f.type, 0) + 1

    debug_summary = None
    if debug_visuals is not None:
        debug_summary = {
            k: v for k, v in debug_visuals.items() if k != "entries"
        }

    image_paths_map = {
        img.image_id: {
            "relative_path": img.relative_path,
            "absolute_path": img.absolute_path,
        }
        for img in dataset.images
    }

    total_imgs = len(dataset.images)
    parsed_clean = sum(1 for img in dataset.images if img.readable)
    summary_payload: dict[str, Any] = {
        "run_id": manifest.run_id,
        "created_at_utc": manifest.created_at_utc,
        "tool_version": manifest.tool_version,
        "command": manifest.command,
        "analysis_mode": analysis_mode,
        "dataset_root": manifest.dataset_root,
        "workspace_dir": manifest.workspace_dir,
        "dataset_fingerprint": manifest.dataset_fingerprint,
        "sampled": manifest.sampled,
        "compute_device": manifest.compute_device,
        "duration_seconds": manifest.duration_seconds,
        "dataset_manifest": dataset.manifest.model_dump(mode="json"),
        "parser_coverage": {
            "total_images_discovered": dataset.total_discovered_images,
            "images_processed": total_imgs,
            "readable_images": parsed_clean,
            "parse_diagnostics_count": len(dataset.diagnostics),
        },
        "findings_summary": {
            "total": len(findings),
            "by_severity": sev_counts,
            "by_category": cat_counts,
            "by_info_category": info_cat_counts,
            "by_type": dict(sorted(type_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        },
        "statistics": statistics,
        "duplicates": (duplicate_groups_payload or {}).get("summary"),
        "geometry": geometry_summary,
        "segmentation": segmentation_summary,
        "embeddings": embeddings_summary,
        "clustering": clustering_summary,
        "cross_class": cross_class_summary,
        "coverage": coverage_summary,
        "domain": domain_summary,
        "policy_consistency": policy_summary,
        "model_audit": model_audit_summary,
        "evaluation_evidence": evaluation_evidence,
        "hard_examples": hard_examples_summary,
        "training_readiness": training_readiness,
        "split_report": split_report,
        "quality_dimensions": [q.model_dump(mode="json") for q in quality_dimensions],
        "recommendations": [r.model_dump(mode="json") for r in recommendations],
        "modules": [m.model_dump(mode="json") for m in manifest.modules],
        "thumbnails": thumbnail_map,
        "crop_thumbnails": crop_thumbnails or {},
        "crop_thumbnail_details": crop_thumbnail_details or [],
        "debug_visuals": debug_summary,
        "image_paths": image_paths_map,
        "overlays": overlay_map or {},
        "exports": {
            "parquet_written": parquet_written,
            "parquet_note": parquet_note,
            "thumbnails_generated": len(thumbnail_map),
            "crop_thumbnails_generated": len(crop_thumbnails or {}),
            "overlays_generated": len(overlay_map or {}),
            "debug_visuals_generated": int((debug_visuals or {}).get("total_images_rendered", 0)),
        },
        "known_limitations": [
            "DIQP v0.7 includes structural validation (A), statistics (B), duplicates/leakage (C), BBox & image embeddings (D), clustering (E), cross-class similarity (F), geometry (G), segmentation (H), coverage (I), domain bias (J), policy consistency (K), optional model-assisted audit (L), multi-queue hard-example mining (M), active learning shortlist (N), run comparison (O), evaluation evidence validation (P), Training Readiness, and annotated debug_visuals.",
            "Visual brightness/blur attributes are measured pixel estimates unless supplied via --metadata-csv.",
            "Model disagreements and embedding-similarity outliers are heuristic/model review signals rather than ground truth.",
            "This tool is strictly read-only with respect to source datasets and does not perform repairs, relabeling, splitting, or model training.",
        ],
    }

    with open(run_dir / "manifest.json", "w", encoding="utf-8") as fh:
        fh.write(manifest.model_dump_json(indent=2))

    with open(run_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary_payload, fh, indent=2)

    return summary_payload


def load_run_artifacts(run_dir: Path) -> LoadedRunArtifacts:
    """Load persisted run artifacts for offline report regeneration."""
    manifest_path = run_dir / "manifest.json"
    summary_path = run_dir / "summary.json"
    findings_path = run_dir / "findings.jsonl"
    config_path = run_dir / "config.resolved.yaml"

    if not summary_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"Run directory '{run_dir}' is missing manifest.json or summary.json.")

    with open(manifest_path, encoding="utf-8") as fh:
        manifest = json.load(fh)
    with open(summary_path, encoding="utf-8") as fh:
        summary = json.load(fh)

    findings: list[dict[str, Any]] = []
    if findings_path.is_file():
        with open(findings_path, encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    findings.append(json.loads(stripped))

    config_raw = ""
    if config_path.is_file():
        with open(config_path, encoding="utf-8") as fh:
            config_raw = fh.read()

    return LoadedRunArtifacts(
        run_dir=run_dir,
        manifest=manifest,
        summary=summary,
        findings=findings,
        config_raw=config_raw,
    )
