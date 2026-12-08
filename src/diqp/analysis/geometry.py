"""Module G: Bounding-box geometry quality analysis with robust MAD/quantile statistics."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

import numpy as np

from diqp.analysis.geometry_utils import bbox_metrics, is_finite_list, robust_summary
from diqp.config.models import DiqpConfig
from diqp.core.ids import make_finding_id
from diqp.core.schemas import (
    CanonicalDataset,
    FindingCategory,
    FindingRecord,
    InfoCategory,
    ObjectAnnotationRecord,
    Severity,
)


def _pairwise_iou_and_containment(boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute pairwise IoU and containment `inter / min(area_i, area_j)` for `(N, 4)` xyxy boxes."""
    x1 = np.maximum(boxes[:, 0:1], boxes[:, 0:1].T)
    y1 = np.maximum(boxes[:, 1:2], boxes[:, 1:2].T)
    x2 = np.minimum(boxes[:, 2:3], boxes[:, 2:3].T)
    y2 = np.minimum(boxes[:, 3:4], boxes[:, 3:4].T)

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter = inter_w * inter_h

    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    union = areas[:, None] + areas[None, :] - inter
    iou = np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)
    min_area = np.minimum(areas[:, None], areas[None, :])
    containment = np.where(min_area > 0.0, inter / np.maximum(min_area, 1e-12), 0.0)
    return iou, containment


def run_geometry_analysis(
    dataset: CanonicalDataset,
    config: DiqpConfig,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[FindingRecord]]:
    """Run Module G bounding-box geometry checks using robust per-class distributions."""
    gcfg = config.analysis.geometry_config
    per_object_metrics: dict[str, dict[str, Any]] = {}

    # Collect per-class and per-source-group values
    class_log_ar: dict[str, list[float]] = defaultdict(list)
    class_rel_areas: dict[str, list[float]] = defaultdict(list)
    class_clipped: Counter[str] = Counter()
    class_total: Counter[str] = Counter()
    sg_clipped: Counter[str] = Counter()
    sg_total: Counter[str] = Counter()

    valid_records: list[tuple[Any, ObjectAnnotationRecord, float, float, float, float, float | None, float | None, bool | None]] = []

    for img in dataset.images:
        img_area = (
            float(img.width * img.height)
            if (img.width is not None and img.height is not None and img.width > 0 and img.height > 0)
            else None
        )
        for obj in img.annotations:
            if obj.bbox_xyxy is None or len(obj.bbox_xyxy) != 4 or not is_finite_list(obj.bbox_xyxy):
                continue
            w, h, area, aspect = bbox_metrics(obj.bbox_xyxy)
            if w <= 0.0 or h <= 0.0 or aspect is None:
                continue

            rel_area = (area / img_area) if img_area else None
            border_dist: float | None = None
            is_clipped: bool | None = None
            if img.width is not None and img.height is not None:
                x1, y1, x2, y2 = obj.bbox_xyxy
                border_dist = min(x1, y1, float(img.width) - x2, float(img.height) - y2)
                is_clipped = border_dist <= gcfg.border_clip_margin_px

            class_total[obj.class_name] += 1
            sg_total[img.source_group] += 1
            if is_clipped:
                class_clipped[obj.class_name] += 1
                sg_clipped[img.source_group] += 1

            log_ar = math.log(max(aspect, 1e-6))
            class_log_ar[obj.class_name].append(log_ar)
            if rel_area is not None:
                class_rel_areas[obj.class_name].append(rel_area)

            per_object_metrics[obj.object_id] = {
                "bbox_width": round(w, 3),
                "bbox_height": round(h, 3),
                "bbox_area": round(area, 3),
                "bbox_rel_area": round(rel_area, 6) if rel_area is not None else None,
                "aspect_ratio": round(aspect, 4),
                "border_distance_px": round(border_dist, 3) if border_dist is not None else None,
                "is_border_clipped": is_clipped,
            }
            valid_records.append((img, obj, w, h, area, aspect, rel_area, border_dist, is_clipped))

    # Precompute robust per-class log(aspect_ratio) median & MAD
    class_ar_stats: dict[str, tuple[float, float, int]] = {}
    for cname, vals in class_log_ar.items():
        arr = np.asarray(vals, dtype=np.float64)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))
        class_ar_stats[cname] = (med, mad, len(vals))

    # Candidate accumulators with extremity scores so capping always keeps strongest signals
    candidates_by_type: dict[str, list[tuple[float, FindingRecord]]] = defaultdict(list)

    def _push(ftype: str, score: float, rec: FindingRecord) -> None:
        candidates_by_type[ftype].append((score, rec))

    # 1. Single-box checks (tiny, huge, extreme aspect ratio)
    for img, obj, w, h, _area, aspect, rel_area, _border_dist, _is_clipped in valid_records:
        min_side = min(w, h)
        if min_side < gcfg.min_box_side_px or (rel_area is not None and rel_area < gcfg.tiny_rel_area_max):
            score = max(gcfg.min_box_side_px - min_side, 0.0) + (
                (gcfg.tiny_rel_area_max / max(rel_area, 1e-9)) if rel_area is not None else 0.0
            )
            _push(
                "tiny_object_candidate",
                score,
                FindingRecord(
                    finding_id=make_finding_id("tiny_object_candidate", img.image_id, obj.object_id, obj.source_file, obj.source_line),
                    category=FindingCategory.annotation,
                    info_category=InfoCategory.heuristic_review_candidate,
                    type="tiny_object_candidate",
                    severity=Severity.low,
                    confidence=0.75,
                    image_id=img.image_id,
                    image_path=img.relative_path,
                    object_id=obj.object_id,
                    class_name=obj.class_name,
                    source_file=obj.source_file,
                    source_line=obj.source_line,
                    evidence={
                        "method": "robust_box_size_check",
                        "width_px": round(w, 2),
                        "height_px": round(h, 2),
                        "relative_area": round(rel_area, 6) if rel_area is not None else None,
                        "thresholds": {
                            "min_box_side_px": gcfg.min_box_side_px,
                            "tiny_rel_area_max": gcfg.tiny_rel_area_max,
                        },
                    },
                    explanation=(
                        f"Very small '{obj.class_name}' box ({w:.1f}x{h:.1f} px"
                        + (f", {rel_area * 100:.3f}% of image" if rel_area is not None else "")
                        + "). May be a distant valid object or noisy label."
                    ),
                    limitations="Small distant objects in CCTV/wide-angle scenes are often legitimate.",
                    recommended_action="Spot-check whether tiny boxes match minimum annotation size policy.",
                ),
            )

        if rel_area is not None and rel_area > gcfg.huge_rel_area_min:
            _push(
                "huge_object_candidate",
                rel_area,
                FindingRecord(
                    finding_id=make_finding_id("huge_object_candidate", img.image_id, obj.object_id, obj.source_file, obj.source_line),
                    category=FindingCategory.annotation,
                    info_category=InfoCategory.heuristic_review_candidate,
                    type="huge_object_candidate",
                    severity=Severity.low,
                    confidence=0.70,
                    image_id=img.image_id,
                    image_path=img.relative_path,
                    object_id=obj.object_id,
                    class_name=obj.class_name,
                    source_file=obj.source_file,
                    source_line=obj.source_line,
                    evidence={
                        "method": "relative_area_threshold",
                        "measured_value": round(rel_area, 4),
                        "threshold_or_reference": gcfg.huge_rel_area_min,
                    },
                    explanation=f"Box covers {rel_area * 100:.1f}% of the image frame.",
                    limitations="Close-up objects can legitimately occupy most of the frame.",
                    recommended_action="Confirm box was not accidentally drawn over the whole image.",
                ),
            )

        med_log_ar, mad_log_ar, cls_n = class_ar_stats[obj.class_name]
        log_ar = math.log(max(aspect, 1e-6))
        is_extreme_ar = False
        z_mod: float | None = None
        if cls_n >= 10:
            scale = max(mad_log_ar, 0.08)
            z_mod = 0.6745 * (log_ar - med_log_ar) / scale
            if abs(z_mod) > gcfg.aspect_ratio_mad_z_threshold:
                is_extreme_ar = True
        else:
            if aspect > gcfg.aspect_ratio_fallback_max or aspect < (1.0 / gcfg.aspect_ratio_fallback_max):
                is_extreme_ar = True

        if is_extreme_ar:
            score = abs(z_mod) if z_mod is not None else max(aspect, 1.0 / max(aspect, 1e-6))
            _push(
                "extreme_aspect_ratio",
                score,
                FindingRecord(
                    finding_id=make_finding_id("extreme_aspect_ratio", img.image_id, obj.object_id, obj.source_file, obj.source_line),
                    category=FindingCategory.annotation,
                    info_category=InfoCategory.heuristic_review_candidate,
                    type="extreme_aspect_ratio",
                    severity=Severity.low,
                    confidence=0.70,
                    image_id=img.image_id,
                    image_path=img.relative_path,
                    object_id=obj.object_id,
                    class_name=obj.class_name,
                    source_file=obj.source_file,
                    source_line=obj.source_line,
                    evidence={
                        "method": "robust_mad_log_aspect_ratio" if cls_n >= 10 else "fallback_aspect_ratio",
                        "aspect_ratio": round(aspect, 4),
                        "class_median_aspect_ratio": round(math.exp(med_log_ar), 4),
                        "modified_z_score": round(z_mod, 3) if z_mod is not None else None,
                        "class_sample_count": cls_n,
                    },
                    explanation=(
                        f"Box aspect ratio ({aspect:.2f}) deviates strongly from typical '{obj.class_name}' "
                        f"boxes (median {math.exp(med_log_ar):.2f})."
                    ),
                    limitations="Occluded edges, poles, bicycles, or unusual viewpoints naturally yield extreme aspect ratios.",
                    recommended_action="Inspect crop to confirm whether box is truncated, merged, or naturally shaped.",
                ),
            )

    # 2. Per-image pairwise IoU & containment checks
    for img in dataset.images:
        box_objs = [
            obj
            for obj in img.annotations
            if obj.bbox_xyxy is not None
            and len(obj.bbox_xyxy) == 4
            and is_finite_list(obj.bbox_xyxy)
            and (obj.bbox_xyxy[2] - obj.bbox_xyxy[0]) > 0.0
            and (obj.bbox_xyxy[3] - obj.bbox_xyxy[1]) > 0.0
        ]
        if len(box_objs) < 2:
            continue

        arr = np.asarray([o.bbox_xyxy for o in box_objs], dtype=np.float64)
        iou_mat, cont_mat = _pairwise_iou_and_containment(arr)
        n_b = len(box_objs)
        for i in range(n_b):
            for j in range(i + 1, n_b):
                oa = box_objs[i]
                ob = box_objs[j]
                iou = float(iou_mat[i, j])
                cont = float(cont_mat[i, j])
                if iou < 0.05 and cont < gcfg.nesting_containment_threshold:
                    continue
                same_cls = oa.class_name == ob.class_name
                # Skip exact identical duplicates already reported in Module A
                assert oa.bbox_xyxy is not None and ob.bbox_xyxy is not None
                exact_same_coords = all(abs(a - b) <= 1e-3 for a, b in zip(oa.bbox_xyxy, ob.bbox_xyxy, strict=True))
                if same_cls and exact_same_coords:
                    continue

                if same_cls and iou >= gcfg.same_class_iou_threshold:
                    _push(
                        "unexpected_box_overlap",
                        iou,
                        FindingRecord(
                            finding_id=make_finding_id(
                                "unexpected_box_overlap",
                                img.image_id,
                                oa.object_id,
                                oa.source_file,
                                oa.source_line,
                                detail_key=ob.object_id,
                            ),
                            category=FindingCategory.annotation,
                            info_category=InfoCategory.heuristic_review_candidate,
                            type="unexpected_box_overlap",
                            severity=Severity.medium,
                            confidence=0.80,
                            image_id=img.image_id,
                            image_path=img.relative_path,
                            object_id=oa.object_id,
                            class_name=oa.class_name,
                            source_file=oa.source_file,
                            source_line=oa.source_line,
                            evidence={
                                "method": "pairwise_bbox_iou",
                                "iou": round(iou, 4),
                                "threshold": gcfg.same_class_iou_threshold,
                                "other_object_id": ob.object_id,
                            },
                            explanation=(
                                f"Two '{oa.class_name}' boxes on '{img.relative_path}' overlap with IoU={iou:.3f} "
                                f"(>= {gcfg.same_class_iou_threshold})."
                            ),
                            limitations="Crowded scenes with occluding objects can produce high same-class IoU.",
                            recommended_action="Check whether the same object was boxed twice or if two distinct objects overlap.",
                        ),
                    )
                elif same_cls and cont >= gcfg.nesting_containment_threshold:
                    _push(
                        "duplicate_or_nested_box_candidate",
                        cont,
                        FindingRecord(
                            finding_id=make_finding_id(
                                "duplicate_or_nested_box_candidate",
                                img.image_id,
                                oa.object_id,
                                oa.source_file,
                                oa.source_line,
                                detail_key=ob.object_id,
                            ),
                            category=FindingCategory.annotation,
                            info_category=InfoCategory.heuristic_review_candidate,
                            type="duplicate_or_nested_box_candidate",
                            severity=Severity.low,
                            confidence=0.75,
                            image_id=img.image_id,
                            image_path=img.relative_path,
                            object_id=oa.object_id,
                            class_name=oa.class_name,
                            source_file=oa.source_file,
                            source_line=oa.source_line,
                            evidence={
                                "method": "pairwise_bbox_containment",
                                "containment": round(cont, 4),
                                "iou": round(iou, 4),
                                "other_object_id": ob.object_id,
                            },
                            explanation=(
                                f"One '{oa.class_name}' box contains {cont * 100:.1f}% of another same-class box."
                            ),
                            limitations="A person standing in front of another person can cause legitimate nesting.",
                            recommended_action="Review whether the inner box is a partial duplicate or a separate occluded instance.",
                        ),
                    )
                elif (not same_cls) and iou >= gcfg.cross_class_iou_threshold:
                    _push(
                        "cross_class_box_overlap",
                        iou,
                        FindingRecord(
                            finding_id=make_finding_id(
                                "cross_class_box_overlap",
                                img.image_id,
                                oa.object_id,
                                oa.source_file,
                                oa.source_line,
                                detail_key=ob.object_id,
                            ),
                            category=FindingCategory.annotation,
                            info_category=InfoCategory.heuristic_review_candidate,
                            type="cross_class_box_overlap",
                            severity=Severity.low,
                            confidence=0.75,
                            image_id=img.image_id,
                            image_path=img.relative_path,
                            object_id=oa.object_id,
                            class_name=f"{oa.class_name} / {ob.class_name}",
                            source_file=oa.source_file,
                            source_line=oa.source_line,
                            evidence={
                                "method": "pairwise_cross_class_iou",
                                "iou": round(iou, 4),
                                "class_a": oa.class_name,
                                "class_b": ob.class_name,
                                "other_object_id": ob.object_id,
                            },
                            explanation=(
                                f"Box '{oa.class_name}' and '{ob.class_name}' share IoU={iou:.3f}."
                            ),
                            limitations="Co-located classes (e.g. rider and motorcycle, or person and shadow) may legitimately overlap.",
                            recommended_action="Confirm whether double-labeling of one object occurred.",
                        ),
                    )

    # Cap per-type findings to keep JSONL/HTML responsive while retaining exact candidate counts
    emitted_findings: list[FindingRecord] = []
    candidate_counts: dict[str, int] = {}
    emitted_counts: dict[str, int] = {}
    cap = gcfg.max_findings_per_type
    for ftype, scored in sorted(candidates_by_type.items()):
        candidate_counts[ftype] = len(scored)
        scored.sort(key=lambda item: (-item[0], item[1].finding_id))
        kept = [rec for _, rec in scored[:cap]]
        emitted_counts[ftype] = len(kept)
        emitted_findings.extend(kept)

    per_class_summary: list[dict[str, Any]] = []
    for cname in sorted(class_total.keys()):
        tot = class_total[cname]
        clip = class_clipped[cname]
        med_log_ar, mad_log_ar, _ = class_ar_stats[cname]
        per_class_summary.append(
            {
                "class_name": cname,
                "valid_box_count": tot,
                "border_clipped_count": clip,
                "border_clipped_pct": round(100.0 * clip / tot, 3) if tot else 0.0,
                "median_aspect_ratio": round(math.exp(med_log_ar), 4),
                "log_ar_mad": round(mad_log_ar, 4),
                "relative_area_summary": robust_summary(class_rel_areas.get(cname, [])),
            }
        )

    per_source_summary: list[dict[str, Any]] = [
        {
            "source_group": sg,
            "valid_box_count": sg_total[sg],
            "border_clipped_count": sg_clipped[sg],
            "border_clipped_pct": round(100.0 * sg_clipped[sg] / sg_total[sg], 3) if sg_total[sg] else 0.0,
        }
        for sg in sorted(sg_total.keys())
    ]

    summary = {
        "valid_boxes_analyzed": len(valid_records),
        "total_border_clipped": sum(class_clipped.values()),
        "border_clipped_pct": round(100.0 * sum(class_clipped.values()) / max(len(valid_records), 1), 3)
        if valid_records
        else 0.0,
        "candidate_counts": candidate_counts,
        "emitted_finding_counts": emitted_counts,
        "max_findings_per_type": cap,
        "per_class": per_class_summary,
        "per_source_group": per_source_summary,
    }
    return summary, per_object_metrics, emitted_findings
