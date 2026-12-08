"""Tests for Modules L (Model Audit + Cleanlab fallback), P (Eval Evidence), and M (Hard Examples)."""

from __future__ import annotations

import json
from pathlib import Path

from diqp.analysis.hard_examples import build_hard_example_queues
from diqp.analysis.impact import analyze_evaluation_evidence
from diqp.analysis.model_audit import run_model_audit
from diqp.config.models import ModelAuditConfig, SizeBucketsConfig
from diqp.core.schemas import (
    AnnotationType,
    CanonicalDataset,
    ClassDefinition,
    DatasetManifest,
    FindingCategory,
    FindingRecord,
    ImageRecord,
    InfoCategory,
    ObjectAnnotationRecord,
    PairingSummary,
    Severity,
    SupportLevel,
)


def _sample_dataset() -> CanonicalDataset:
    manifest = DatasetManifest(
        dataset_root="/tmp/ds",
        detected_format="voc_xml",
        confidence=0.99,
        support_level=SupportLevel.full,
        layout_type="nested",
        source_groups=["cam_a", "cam_b"],
        pairing=PairingSummary(pairing_mode="sibling_stem", total_images=3, matched_pairs=3),
    )
    img1 = ImageRecord(
        image_id="img1",
        relative_path="cam_a/img1.jpg",
        absolute_path="/tmp/ds/cam_a/img1.jpg",
        width=200,
        height=200,
        source_group="cam_a",
        annotations=[
            ObjectAnnotationRecord(
                object_id="gt_tp",
                image_id="img1",
                class_id=0,
                class_name="person",
                bbox_xyxy=[10.0, 10.0, 60.0, 100.0],
                polygon=[[10.0, 10.0], [60.0, 10.0], [60.0, 100.0], [10.0, 100.0]],
                annotation_type=AnnotationType.polygon,
                source_file="cam_a/img1.xml",
            ),
            ObjectAnnotationRecord(
                object_id="gt_extra",
                image_id="img1",
                class_id=1,
                class_name="car",
                bbox_xyxy=[120.0, 120.0, 180.0, 180.0],
                annotation_type=AnnotationType.bbox,
                source_file="cam_a/img1.xml",
            ),
        ],
    )
    img2 = ImageRecord(
        image_id="img2",
        relative_path="cam_b/img2.jpg",
        absolute_path="/tmp/ds/cam_b/img2.jpg",
        width=200,
        height=200,
        source_group="cam_b",
        annotations=[
            ObjectAnnotationRecord(
                object_id="gt_wrong_cls",
                image_id="img2",
                class_id=0,
                class_name="person",
                bbox_xyxy=[20.0, 20.0, 80.0, 80.0],
                annotation_type=AnnotationType.bbox,
                source_file="cam_b/img2.xml",
            ),
            ObjectAnnotationRecord(
                object_id="gt_poor_loc",
                image_id="img2",
                class_id=1,
                class_name="car",
                bbox_xyxy=[100.0, 100.0, 160.0, 160.0],
                annotation_type=AnnotationType.bbox,
                source_file="cam_b/img2.xml",
            ),
        ],
    )
    # Rare & difficult valid image (small boxes + crowded + occluded)
    small_objs = [
        ObjectAnnotationRecord(
            object_id=f"gt_small_{i}",
            image_id="img3",
            class_id=2 if i == 0 else 0,
            class_name="bicycle" if i == 0 else "person",
            bbox_xyxy=[float(i * 15), 10.0, float(i * 15 + 10), 20.0],
            annotation_type=AnnotationType.bbox,
            source_file="cam_b/img3.xml",
            attributes={"occluded": i == 0},
        )
        for i in range(6)
    ]
    img3 = ImageRecord(
        image_id="img3",
        relative_path="cam_b/img3.jpg",
        absolute_path="/tmp/ds/cam_b/img3.jpg",
        width=200,
        height=200,
        source_group="cam_b",
        annotations=small_objs,
    )
    return CanonicalDataset(
        manifest=manifest,
        classes=[
            ClassDefinition(class_id=0, class_name="person", original_ids=["0"]),
            ClassDefinition(class_id=1, class_name="car", original_ids=["1"]),
            ClassDefinition(class_id=2, class_name="bicycle", original_ids=["2"]),
        ],
        images=[img1, img2, img3],
        dataset_fingerprint="fp_test_123",
    )


def test_module_l_model_audit_and_cleanlab_fallback(tmp_path: Path) -> None:
    ds = _sample_dataset()
    preds_payload = {
        "model": {"name": "yolov8_test", "version": "1.2.0"},
        "predictions": [
            # img1: TP + duplicate pred + missing object (unmatched pred)
            {
                "id": "p1",
                "image_path": "cam_a/img1.jpg",
                "class_name": "person",
                "score": 0.92,
                "bbox_xyxy": [10.0, 10.0, 60.0, 100.0],
                "polygon": [[10.0, 10.0], [60.0, 10.0], [60.0, 100.0], [10.0, 100.0]],
            },
            {
                "id": "p2_dup",
                "image_path": "cam_a/img1.jpg",
                "class_name": "person",
                "score": 0.71,
                "bbox_xyxy": [11.0, 11.0, 59.0, 99.0],
            },
            {
                "id": "p3_fn",
                "image_path": "cam_a/img1.jpg",
                "class_name": "person",
                "score": 0.88,
                "bbox_xyxy": [70.0, 10.0, 105.0, 90.0],
            },
            # img2: wrong class (IoU >= 0.5) + poor localization (0.3 <= IoU < 0.5)
            {
                "id": "p4_wc",
                "image_path": "cam_b/img2.jpg",
                "class_name": "car",
                "score": 0.85,
                "bbox_xyxy": [20.0, 20.0, 80.0, 80.0],
            },
            {
                "id": "p5_loc",
                "image_path": "cam_b/img2.jpg",
                "class_name": "car",
                "score": 0.77,
                "bbox_xyxy": [125.0, 100.0, 195.0, 160.0],
            },
        ],
    }
    pred_file = tmp_path / "preds.json"
    pred_file.write_text(json.dumps(preds_payload), encoding="utf-8")

    summary, findings = run_model_audit(
        ds,
        pred_file,
        ModelAuditConfig(),
        SizeBucketsConfig(),
    )
    cnts = summary["counts"]
    assert cnts["matched_tp"] == 1
    assert cnts["model_duplicate_prediction_candidate"] == 1
    assert cnts["model_missing_object_candidate"] == 1
    assert cnts["model_extra_annotation_candidate"] >= 1
    assert cnts["model_wrong_class_candidate"] == 1
    assert cnts["model_poor_localization_candidate"] == 1
    assert summary["segmentation_comparison"]["evaluated_pairs"] == 1
    assert summary["segmentation_comparison"]["mean_mask_iou"] >= 0.95
    assert summary["cleanlab"]["status"] in {"not_installed", "completed"}
    assert "small" in summary["per_size"] or "medium" in summary["per_size"] or "large" in summary["per_size"]
    for f in findings:
        assert f.info_category == InfoCategory.model_disagreement
        assert f.evidence["model_name"] == "yolov8_test"


def test_module_p_evaluation_evidence_compatibility(tmp_path: Path) -> None:
    ds = _sample_dataset()
    base = {
        "dataset_fingerprint": "fp_test_123",
        "metric_definitions": {"mAP50": "COCO_IoU_0.5"},
        "evaluation_protocol": {"conf_thresh": 0.25, "imgsz": 640},
        "overall_metrics": {"mAP50": 0.72, "recall": 0.68},
        "per_class": {"person": {"mAP50": 0.80, "support": 50}},
        "per_size": {"small": {"mAP50": 0.45}},  # intentionally missing denominator
    }
    cand_ok = {
        **base,
        "overall_metrics": {"mAP50": 0.79, "recall": 0.74},
    }
    cand_bad = {
        **base,
        "evaluation_protocol": {"conf_thresh": 0.01, "imgsz": 640},
        "overall_metrics": {"mAP50": 0.82},
    }
    p_base = tmp_path / "eval_base.json"
    p_ok = tmp_path / "eval_ok.json"
    p_bad = tmp_path / "eval_bad.json"
    p_base.write_text(json.dumps(base), encoding="utf-8")
    p_ok.write_text(json.dumps(cand_ok), encoding="utf-8")
    p_bad.write_text(json.dumps(cand_bad), encoding="utf-8")

    ev_ok, findings_ok = analyze_evaluation_evidence(p_base, dataset=ds, compare_summary_path=p_ok)
    assert ev_ok["matches_current_dataset"] is True
    assert ev_ok["slices"]["per_class"]["status"] == "available"
    assert ev_ok["slices"]["per_size"]["status"] == "incomplete_denominators"
    assert ev_ok["comparison"]["compatible"] is True
    assert abs(ev_ok["comparison"]["metric_deltas"]["mAP50"]["delta"] - 0.07) < 1e-6
    assert findings_ok == []

    ev_bad, findings_bad = analyze_evaluation_evidence(p_base, dataset=ds, compare_summary_path=p_bad)
    assert ev_bad["comparison"]["compatible"] is False
    assert any(f.type == "incompatible_evaluation_comparison" for f in findings_bad)


def test_module_m_hard_example_four_queues() -> None:
    ds = _sample_dataset()
    findings = [
        FindingRecord(
            finding_id="f_ann_1",
            category=FindingCategory.annotation,
            info_category=InfoCategory.verified_structural_issue,
            type="bbox_out_of_bounds",
            severity=Severity.high,
            confidence=1.0,
            image_id="img1",
            image_path="cam_a/img1.jpg",
            explanation="Out of bounds",
            recommended_action="Check bounds",
        )
    ]
    per_img_qual = {
        "img3": {"brightness_bucket": "dark", "contrast_bucket": "low", "blur_bucket": "blurry"}
    }
    ma_summary = {
        "status": "completed",
        "image_disagreements": [
            {
                "image_id": "img2",
                "relative_path": "cam_b/img2.jpg",
                "source_group": "cam_b",
                "total_disagreements": 2,
                "wrong_class": 1,
                "poor_loc": 1,
            }
        ],
    }

    res = build_hard_example_queues(
        ds,
        findings,
        size_buckets=SizeBucketsConfig(),
        per_image_quality=per_img_qual,
        model_audit_summary=ma_summary,
    )
    q = res["queues"]
    assert q["annotation_review_candidates"][0]["image_id"] == "img1"
    assert q["model_failure_candidates"][0]["image_id"] == "img2"
    assert any(row["image_id"] == "img3" for row in q["rare_coverage_candidates"])
    assert any(row["image_id"] == "img3" for row in q["difficult_but_valid_examples"])
