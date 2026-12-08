"""Module M: Multi-queue hard-example mining across structural, visual, coverage, and model signals."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from diqp.config.models import SizeBucketsConfig
from diqp.core.schemas import CanonicalDataset, FindingCategory, FindingRecord


def build_hard_example_queues(
    dataset: CanonicalDataset,
    findings: list[FindingRecord],
    *,
    size_buckets: SizeBucketsConfig,
    coverage_summary: dict[str, Any] | None = None,
    per_image_quality: dict[str, dict[str, Any]] | None = None,
    model_audit_summary: dict[str, Any] | None = None,
    limit_per_queue: int = 100,
) -> dict[str, Any]:
    """Build 4 separated, explained hard-example queues rather than one opaque ranking."""
    img_by_id = {img.image_id: img for img in dataset.images}

    # Aggregate findings per image
    ann_review_signals: dict[str, list[str]] = defaultdict(list)
    ann_review_scores: dict[str, float] = defaultdict(float)

    for f in findings:
        if not f.image_id or f.image_id not in img_by_id:
            continue
        if f.category in (FindingCategory.annotation, FindingCategory.structural) or f.type in (
            "class_visual_outlier_candidate",
            "possible_class_inconsistency",
            "model_wrong_class_candidate",
            "model_missing_object_candidate",
            "model_extra_annotation_candidate",
        ):
            weight = 3.0 if f.severity.value in ("critical", "high") else (2.0 if f.severity.value == "medium" else 1.0)
            ann_review_scores[f.image_id] += weight * float(f.confidence)
            ann_review_signals[f.image_id].append(f.type)

    queue_annotation_review: list[dict[str, Any]] = []
    for image_id, score in sorted(ann_review_scores.items(), key=lambda kv: kv[1], reverse=True)[:limit_per_queue]:
        img = img_by_id[image_id]
        sig_counts = Counter(ann_review_signals[image_id])
        top_sigs = [f"{k}({v})" for k, v in sig_counts.most_common(4)]
        queue_annotation_review.append(
            {
                "image_id": image_id,
                "relative_path": img.relative_path,
                "source_group": img.source_group,
                "split": img.split,
                "queue": "annotation_review_candidates",
                "score": round(score, 3),
                "signals": top_sigs,
                "reason": "Annotation, visual-cluster, or model-disagreement signals warrant human review.",
            }
        )

    # Queue 2: Model-failure candidates
    queue_model_failure: list[dict[str, Any]] = []
    if model_audit_summary and model_audit_summary.get("status") == "completed":
        for row in model_audit_summary.get("image_disagreements", [])[:limit_per_queue]:
            sigs = []
            for k in ("fn_missing_obj", "fp_extra_gt", "wrong_class", "poor_loc", "dup_pred"):
                if int(row.get(k, 0)) > 0:
                    sigs.append(f"{k}={row[k]}")
            queue_model_failure.append(
                {
                    "image_id": row["image_id"],
                    "relative_path": row["relative_path"],
                    "source_group": row.get("source_group", "root"),
                    "split": img_by_id[row["image_id"]].split if row["image_id"] in img_by_id else None,
                    "queue": "model_failure_candidates",
                    "score": float(row["total_disagreements"]),
                    "signals": sigs,
                    "reason": "High model disagreement count (FN/FP/wrong-class/localization); inspect whether model failed or label is incomplete.",
                }
            )

    # Queue 3: Rare-coverage candidates
    class_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    for img in dataset.images:
        source_counts[img.source_group] += 1
        for ann in img.annotations:
            class_counts[ann.class_name] += 1
    median_cls = (
        sorted(class_counts.values())[len(class_counts) // 2] if class_counts else 0
    )
    rare_classes = {c for c, n in class_counts.items() if n <= max(5, int(median_cls * 0.25))}
    rare_sources = {
        s for s, n in source_counts.items() if n <= max(3, int(len(dataset.images) * 0.05))
    }

    lighting_lookup: dict[str, dict[str, Any]] = per_image_quality or {}

    rare_scored: list[tuple[float, dict[str, Any]]] = []
    for img in dataset.images:
        reasons: list[str] = []
        score = 0.0
        img_rare_cls = sorted({a.class_name for a in img.annotations if a.class_name in rare_classes})
        if img_rare_cls:
            score += 3.0 * len(img_rare_cls)
            reasons.append(f"rare_class:{','.join(img_rare_cls[:3])}")
        if img.source_group in rare_sources and len(source_counts) > 1:
            score += 2.0
            reasons.append(f"rare_source:{img.source_group}")
        prof = lighting_lookup.get(img.image_id)
        if prof:
            if prof.get("brightness_bucket") in ("dark", "bright"):
                score += 1.5
                reasons.append(f"lighting:{prof['brightness_bucket']}")
            if prof.get("blur_bucket") == "blurry":
                score += 1.5
                reasons.append("blurry_condition")
        if score > 0.0:
            rare_scored.append(
                (
                    score,
                    {
                        "image_id": img.image_id,
                        "relative_path": img.relative_path,
                        "source_group": img.source_group,
                        "split": img.split,
                        "queue": "rare_coverage_candidates",
                        "score": round(score, 3),
                        "signals": reasons,
                        "reason": "Represents rare class, minority source group, or extreme visual capture condition.",
                    },
                )
            )
    rare_scored.sort(key=lambda item: item[0], reverse=True)
    queue_rare_coverage = [row for _, row in rare_scored[:limit_per_queue]]

    # Queue 4: Difficult-but-valid examples (high crowding / small objects / occlusion without label errors)
    structural_error_imgs = {
        f.image_id for f in findings if f.image_id and f.category == FindingCategory.structural
    }
    difficult_scored: list[tuple[float, dict[str, Any]]] = []
    for img in dataset.images:
        if img.image_id in structural_error_imgs or not img.annotations:
            continue
        small_cnt = 0
        occluded_cnt = 0
        img_area = (
            float(img.width * img.height)
            if (img.width is not None and img.height is not None and img.width > 0 and img.height > 0)
            else None
        )
        for ann in img.annotations:
            if ann.bbox_xyxy is not None and img_area is not None:
                area = max(0.0, ann.bbox_xyxy[2] - ann.bbox_xyxy[0]) * max(0.0, ann.bbox_xyxy[3] - ann.bbox_xyxy[1])
                if (area / img_area) < float(size_buckets.small_max_rel_area):
                    small_cnt += 1
            if bool(ann.attributes.get("occluded")):
                occluded_cnt += 1
        obj_cnt = len(img.annotations)
        if obj_cnt < 5 and small_cnt < 2 and occluded_cnt == 0:
            continue
        score = min(obj_cnt / 5.0, 4.0) + min(small_cnt * 0.8, 3.5) + min(occluded_cnt * 1.0, 2.5)
        prof = lighting_lookup.get(img.image_id)
        if prof and prof.get("contrast_bucket") == "low":
            score += 1.0
        sigs = [f"objects={obj_cnt}"]
        if small_cnt:
            sigs.append(f"small={small_cnt}")
        if occluded_cnt:
            sigs.append(f"occluded={occluded_cnt}")
        difficult_scored.append(
            (
                score,
                {
                    "image_id": img.image_id,
                    "relative_path": img.relative_path,
                    "source_group": img.source_group,
                    "split": img.split,
                    "queue": "difficult_but_valid_examples",
                    "score": round(score, 3),
                    "signals": sigs,
                    "reason": "Structurally valid sample with high object density, small instances, or partial occlusion.",
                },
            )
        )
    difficult_scored.sort(key=lambda item: item[0], reverse=True)
    queue_difficult_valid = [row for _, row in difficult_scored[:limit_per_queue]]

    for q in (
        queue_annotation_review,
        queue_model_failure,
        queue_rare_coverage,
        queue_difficult_valid,
    ):
        for rank, row in enumerate(q, start=1):
            row["rank"] = rank

    return {
        "status": "completed",
        "queues": {
            "annotation_review_candidates": queue_annotation_review,
            "model_failure_candidates": queue_model_failure,
            "rare_coverage_candidates": queue_rare_coverage,
            "difficult_but_valid_examples": queue_difficult_valid,
        },
        "queue_counts": {
            "annotation_review_candidates": len(queue_annotation_review),
            "model_failure_candidates": len(queue_model_failure),
            "rare_coverage_candidates": len(queue_rare_coverage),
            "difficult_but_valid_examples": len(queue_difficult_valid),
        },
        "model_failure_note": (
            None
            if model_audit_summary and model_audit_summary.get("status") == "completed"
            else "No model predictions provided; run 'diqp audit-predictions' to populate model_failure_candidates."
        ),
    }
