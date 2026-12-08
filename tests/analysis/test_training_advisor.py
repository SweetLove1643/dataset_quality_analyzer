"""Unit tests for Training Readiness scoring, verdicts, and model/hyperparameter advisor."""

from __future__ import annotations

import json
import math
from pathlib import Path

from diqp.analysis.training_advisor import build_training_readiness
from diqp.reporting.renderer import render_html_report


def _base_stats(
    *,
    total_images: int = 800,
    readable_images: int = 800,
    annotated_images: int = 780,
    total_objects: int = 6000,
    person_count: int = 5950,
    shadow_count: int = 50,
    small_pct: float = 95.0,
    mean_obj: float = 7.7,
) -> dict:
    imbalance = round(person_count / max(shadow_count, 1), 2) if shadow_count > 0 else None
    classes = [
        {
            "class_name": "person",
            "object_count": person_count,
            "object_pct": round(person_count / max(total_objects, 1) * 100.0, 2),
            "image_count": annotated_images,
            "image_pct": round(annotated_images / max(total_images, 1) * 100.0, 2),
            "mean_objects_per_present_image": round(person_count / max(annotated_images, 1), 2),
            "size_buckets": {"small": person_count, "medium": 0, "large": 0},
            "bbox_area": {"median": 800.0},
            "bbox_aspect_ratio": {"median": 0.45},
        },
    ]
    if shadow_count > 0:
        classes.append(
            {
                "class_name": "shadow",
                "object_count": shadow_count,
                "object_pct": round(shadow_count / max(total_objects, 1) * 100.0, 2),
                "image_count": 30,
                "image_pct": round(30 / max(total_images, 1) * 100.0, 2),
                "mean_objects_per_present_image": round(shadow_count / 30.0, 2),
                "size_buckets": {"small": shadow_count, "medium": 0, "large": 0},
                "bbox_area": {"median": 600.0},
                "bbox_aspect_ratio": {"median": 0.55},
            }
        )
    return {
        "totals": {
            "total_images": total_images,
            "readable_images": readable_images,
            "readable_images_pct": round(readable_images / max(total_images, 1) * 100.0, 2),
            "unreadable_images": max(total_images - readable_images, 0),
            "annotated_images": annotated_images,
            "empty_or_negative_images": max(total_images - annotated_images, 0),
            "total_objects": total_objects,
            "num_classes": len(classes),
            "num_source_groups": 4,
            "class_imbalance_ratio": imbalance,
        },
        "classes": classes,
        "image_distributions": {
            "width": {"min": 1280, "median": 1920, "mean": 1880, "max": 1920},
            "height": {"min": 720, "median": 1080, "mean": 1060, "max": 1080},
            "top_resolutions": [{"resolution": "1920x1080", "count": total_images, "pct": 100.0}],
        },
        "objects_per_image": {
            "summary": {"mean": mean_obj, "p95": 16.0, "max": 29},
        },
        "object_distributions": {
            "size_buckets_relative": {
                "small": {"count": int(total_objects * small_pct / 100.0), "pct": small_pct},
                "medium": {"count": int(total_objects * (100.0 - small_pct) / 100.0), "pct": round(100.0 - small_pct, 2)},
                "large": {"count": 0, "pct": 0.0},
                "unknown": {"count": 0, "pct": 0.0},
            }
        },
    }


def _base_manifest(split_status: str = "not_provided") -> dict:
    return {
        "split_status": split_status,
        "pairing": {
            "matched_pairs": 800,
            "images_without_annotation": 0,
            "annotations_without_image": 0,
            "ambiguous_pairs": 0,
        },
    }


def test_readiness_weights_and_verdicts() -> None:
    # 1. Blocked when dataset has zero objects
    tr_blocked = build_training_readiness(
        statistics=_base_stats(total_images=20, readable_images=20, annotated_images=0, total_objects=0, person_count=0, shadow_count=0),
        findings=[],
        dataset_manifest=_base_manifest(),
        analysis_mode="full",
    )
    assert tr_blocked["verdict"] == "blocked"
    assert tr_blocked["can_train"] is False

    # 2. Needs cleanup when cross-split leakage exists
    tr_leak = build_training_readiness(
        statistics=_base_stats(shadow_count=3000, person_count=3000),
        findings=[],
        dataset_manifest=_base_manifest("present"),
        analysis_mode="full",
        duplicates_summary={"split_leakage_groups": 2, "exact_duplicate_images": 4, "phash_near_duplicate_images": 10, "burst_sequence_images": 0},
    )
    assert tr_leak["verdict"] == "needs_cleanup"
    assert tr_leak["can_train"] is False

    # 3. Ready cleanly when splits exist, balanced, crisp & no errors
    tr_ready = build_training_readiness(
        statistics=_base_stats(person_count=3000, shadow_count=3000, small_pct=15.0, mean_obj=3.0),
        findings=[],
        dataset_manifest=_base_manifest("present"),
        analysis_mode="full",
        duplicates_summary={"split_leakage_groups": 0, "exact_duplicate_images": 0, "phash_near_duplicate_images": 0, "burst_sequence_images": 0},
        geometry_summary={"border_clipped_pct": 0.2, "candidate_counts": {}},
        coverage_summary={"visual_quality_distributions": {"brightness_buckets": {"normal": 800}, "blur_buckets": {"sharp": 800}}, "missing_combinations": [], "underrepresented_combinations": []},
        domain_summary={"class_source_confounding": []},
        cross_class_summary={"possible_class_inconsistency_candidates": 0},
        policy_summary={"candidate_findings_count": 0},
    )
    assert tr_ready["verdict"] == "ready"
    assert tr_ready["can_train"] is True
    assert tr_ready["quality_score_pct"] >= 85.0

    # 4. Tiny-object + burst + unsplit => ready_with_caveats + SAHI/YOLO/RF-DETR multiple-of-56
    tr_tiny = build_training_readiness(
        statistics=_base_stats(),
        findings=[],
        dataset_manifest=_base_manifest("not_provided"),
        analysis_mode="full",
        duplicates_summary={"split_leakage_groups": 0, "exact_duplicate_images": 0, "phash_near_duplicate_images": 800, "burst_sequence_images": 790},
        geometry_summary={"border_clipped_pct": 1.7, "candidate_counts": {"tiny_object_candidate": 1200}},
        coverage_summary={"visual_quality_distributions": {"brightness_buckets": {"normal": 800}, "blur_buckets": {"sharp": 800}}, "missing_combinations": [1, 2], "underrepresented_combinations": []},
        domain_summary={"class_source_confounding": [{"class_name": "shadow"}]},
        cross_class_summary={"possible_class_inconsistency_candidates": 4},
        policy_summary={"candidate_findings_count": 0},
        annotation_type_counts={"bbox": 6000},
    )
    assert tr_tiny["verdict"] == "ready_with_caveats"
    assert tr_tiny["can_train"] is True
    eff_sum = sum(c["weight_effective"] for c in tr_tiny["components"])
    assert math.isclose(eff_sum, 1.0, rel_tol=1e-3)
    rec_ids = {m["model_id"]: m for m in tr_tiny["model_recommendations"]}
    assert rec_ids["yolo_sahi"]["fit_tier"] == "primary"
    assert rec_ids["ultralytics_yolo"]["hyperparams"]["imgsz"] == 1280
    assert "resolution=1008" in rec_ids["rf_detr"]["starter_cmd"]

    # 5. Quick mode renormalizes out visual_and_domain_consistency (assessed=False)
    tr_quick = build_training_readiness(
        statistics=_base_stats(person_count=3000, shadow_count=3000, small_pct=15.0, mean_obj=3.0),
        findings=[],
        dataset_manifest=_base_manifest("present"),
        analysis_mode="quick",
    )
    vis_comp = [c for c in tr_quick["components"] if c["component_id"] == "visual_and_domain_consistency"][0]
    assert vis_comp["assessed"] is False
    assert vis_comp["weight_effective"] == 0.0
    assert math.isclose(sum(c["weight_effective"] for c in tr_quick["components"]), 1.0, rel_tol=1e-3)


def test_segmentation_model_recommendations_and_legacy_fallback(tmp_path: Path) -> None:
    tr_seg = build_training_readiness(
        statistics=_base_stats(small_pct=20.0, mean_obj=2.5),
        findings=[],
        dataset_manifest=_base_manifest("present"),
        annotation_type_counts={"polygon": 6000},
    )
    assert tr_seg["task_type"] == "instance_segmentation"
    assert any(m["model_id"] == "yolo_seg" for m in tr_seg["model_recommendations"])

    # Verify renderer computes training_readiness cleanly on legacy run directories without training_readiness.json
    run_dir = tmp_path / "legacy_run"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": "legacy_01",
                "tool_version": "0.4.0",
                "schema_version": "1.0.0",
                "dataset_fingerprint": "abc",
                "python_version": "3.11.9",
                "platform": "Windows",
                "compute_device": "cpu",
                "duration_seconds": 1.0,
                "sampled": False,
                "total_images_processed": 100,
                "total_images_discovered": 100,
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "config.resolved.yaml").write_text("project:\n  name: legacy\n", encoding="utf-8")
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "run_id": "legacy_01",
                "created_at_utc": "2026-12-08T00:00:00Z",
                "dataset_root": "C:/ds",
                "dataset_manifest": {
                    **_base_manifest("not_provided"),
                    "detected_format": "voc_xml",
                    "support_level": "full",
                    "confidence": 0.99,
                    "layout_type": "flat",
                    "nested_directories": [],
                    "source_groups": ["root"],
                    "split_warnings": [],
                    "unsupported_annotation_types": [],
                    "assumptions": [],
                    "diagnostics": [],
                },
                "statistics": _base_stats(total_images=100, readable_images=100, annotated_images=100, total_objects=500, person_count=450, shadow_count=50),
                "findings_summary": {"total": 0, "by_severity": {"critical": 0, "high": 0, "medium": 0, "low": 0, "info": 0}, "by_info_category": {}},
                "modules": [],
                "quality_dimensions": [],
                "recommendations": [],
                "exports": {"parquet_written": False, "parquet_note": "optional"},
                "known_limitations": [],
                "thumbnails": {},
            }
        ),
        encoding="utf-8",
    )
    html_path = render_html_report(run_dir, lang="vi")
    html = html_path.read_text(encoding="utf-8")
    assert '<html lang="vi">' in html
    assert "Đánh giá &amp; Gợi ý Training" in html
    assert "RF-DETR" in html
