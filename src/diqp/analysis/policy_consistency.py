"""Module K: Annotation policy consistency candidate detection."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from diqp.analysis.geometry_utils import bbox_metrics, is_finite_list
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


def _pairwise_max_same_class_iou(objs: list[ObjectAnnotationRecord]) -> dict[str, float]:
    max_iou: dict[str, float] = {o.object_id: 0.0 for o in objs}
    by_cls: dict[str, list[ObjectAnnotationRecord]] = defaultdict(list)
    for o in objs:
        if o.bbox_xyxy and len(o.bbox_xyxy) == 4 and is_finite_list(o.bbox_xyxy):
            by_cls[o.class_name].append(o)
    for cls_objs in by_cls.values():
        if len(cls_objs) < 2:
            continue
        arr = np.asarray([o.bbox_xyxy for o in cls_objs], dtype=np.float64)
        x1 = np.maximum(arr[:, 0:1], arr[:, 0:1].T)
        y1 = np.maximum(arr[:, 1:2], arr[:, 1:2].T)
        x2 = np.minimum(arr[:, 2:3], arr[:, 2:3].T)
        y2 = np.minimum(arr[:, 3:4], arr[:, 3:4].T)
        inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
        areas = np.maximum(0.0, arr[:, 2] - arr[:, 0]) * np.maximum(0.0, arr[:, 3] - arr[:, 1])
        union = areas[:, None] + areas[None, :] - inter
        iou = np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)
        np.fill_diagonal(iou, 0.0)
        row_max = np.max(iou, axis=1)
        for idx, o in enumerate(cls_objs):
            max_iou[o.object_id] = float(row_max[idx])
    return max_iou


def _analyze_grouping_dimension(
    dataset: CanonicalDataset,
    config: DiqpConfig,
    *,
    dimension_name: str,
    group_getter: Any,
    object_iou_map: dict[str, float],
) -> tuple[list[dict[str, Any]], list[FindingRecord]]:
    pcfg = config.analysis.policy_config
    margin = config.analysis.geometry_config.border_clip_margin_px
    findings: list[FindingRecord] = []
    comparisons: list[dict[str, Any]] = []

    # Accumulate per (class, group) and per group image densities
    cls_grp_stats: dict[str, dict[str, dict[str, Any]]] = defaultdict(
        lambda: defaultdict(lambda: {"rel_areas": [], "clipped": 0, "overlaps": 0, "count": 0, "small_examples": [], "clipped_examples": []})
    )
    grp_img_obj_counts: dict[str, list[int]] = defaultdict(list)
    grp_img_examples: dict[str, list[str]] = defaultdict(list)

    for img in dataset.images:
        img_area = (
            float(img.width * img.height)
            if (img.width is not None and img.height is not None and img.width > 0 and img.height > 0)
            else None
        )
        img_grps: set[str] = set()
        for obj in img.annotations:
            gname = group_getter(img, obj)
            if not gname:
                continue
            img_grps.add(gname)
            bucket = cls_grp_stats[obj.class_name][gname]
            bucket["count"] += 1
            if object_iou_map.get(obj.object_id, 0.0) >= 0.30:
                bucket["overlaps"] += 1
            if obj.bbox_xyxy and len(obj.bbox_xyxy) == 4 and is_finite_list(obj.bbox_xyxy) and img_area:
                w, h, area, _ = bbox_metrics(obj.bbox_xyxy)
                if w > 0 and h > 0:
                    rel = area / img_area
                    bucket["rel_areas"].append((rel, img.relative_path))
                if img.width and img.height:
                    x1, y1, x2, y2 = obj.bbox_xyxy
                    if min(x1, y1, float(img.width) - x2, float(img.height) - y2) <= margin:
                        bucket["clipped"] += 1
                        if len(bucket["clipped_examples"]) < 3:
                            bucket["clipped_examples"].append(img.relative_path)

        for g in img_grps:
            grp_img_obj_counts[g].append(len(img.annotations))
            if len(grp_img_examples[g]) < 3:
                grp_img_examples[g].append(img.relative_path)

    for cname, grp_map in sorted(cls_grp_stats.items()):
        eligible = {g: st for g, st in grp_map.items() if st["count"] >= pcfg.min_objects_per_group}
        if len(eligible) < 2:
            continue

        p05_by_g: dict[str, float] = {}
        p05_ex_by_g: dict[str, str] = {}
        clip_rate_by_g: dict[str, float] = {}
        ov_rate_by_g: dict[str, float] = {}

        for g, st in sorted(eligible.items()):
            rels = sorted(st["rel_areas"], key=lambda item: item[0])
            if rels:
                p05_idx = min(len(rels) - 1, max(0, int(0.05 * (len(rels) - 1))))
                p05_by_g[g] = rels[p05_idx][0]
                p05_ex_by_g[g] = rels[p05_idx][1]
            clip_rate_by_g[g] = st["clipped"] / st["count"]
            ov_rate_by_g[g] = st["overlaps"] / st["count"]

        comp_entry: dict[str, Any] = {
            "dimension": dimension_name,
            "class_name": cname,
            "groups_compared": sorted(eligible.keys()),
            "p05_relative_area": {g: round(v, 6) for g, v in p05_by_g.items()},
            "border_clip_rate": {g: round(v, 4) for g, v in clip_rate_by_g.items()},
            "same_class_overlap_rate": {g: round(v, 4) for g, v in ov_rate_by_g.items()},
        }
        comparisons.append(comp_entry)

        # 1. Small-object threshold variance
        if len(p05_by_g) >= 2:
            low_g = min(p05_by_g, key=lambda g: p05_by_g[g])
            high_g = max(p05_by_g, key=lambda g: p05_by_g[g])
            ratio = p05_by_g[high_g] / max(p05_by_g[low_g], 1e-9)
            if ratio >= pcfg.small_area_p05_ratio_min:
                findings.append(
                    FindingRecord(
                        finding_id=make_finding_id(
                            "policy_small_object_threshold_variance",
                            None,
                            None,
                            None,
                            None,
                            detail_key=f"{dimension_name}_{cname}",
                        ),
                        category=FindingCategory.annotation,
                        info_category=InfoCategory.statistical_observation,
                        type="policy_small_object_threshold_variance",
                        severity=Severity.low,
                        confidence=0.75,
                        class_name=cname,
                        evidence={
                            "method": f"p05_small_object_floor_by_{dimension_name}",
                            "dimension": dimension_name,
                            "low_floor_group": low_g,
                            "low_p05_rel_area": round(p05_by_g[low_g], 6),
                            "high_floor_group": high_g,
                            "high_p05_rel_area": round(p05_by_g[high_g], 6),
                            "ratio": round(ratio, 2),
                            "paired_examples": {
                                low_g: [p05_ex_by_g[low_g]],
                                high_g: [p05_ex_by_g[high_g]],
                            },
                        },
                        explanation=(
                            f"Minimum annotated '{cname}' box size (5th percentile) differs by {ratio:.1f}x "
                            f"between '{low_g}' and '{high_g}' ({dimension_name})."
                        ),
                        limitations="Difference may reflect camera distance/zoom rather than inconsistent annotator rules.",
                        recommended_action="Compare paired examples from both groups against the written minimum-object-size rule.",
                    )
                )

        # 2. Border truncation rate variance
        low_cg = min(clip_rate_by_g, key=lambda g: clip_rate_by_g[g])
        high_cg = max(clip_rate_by_g, key=lambda g: clip_rate_by_g[g])
        diff_c = clip_rate_by_g[high_cg] - clip_rate_by_g[low_cg]
        if diff_c >= pcfg.truncation_rate_diff_min:
            findings.append(
                FindingRecord(
                    finding_id=make_finding_id(
                        "policy_truncation_variance",
                        None,
                        None,
                        None,
                        None,
                        detail_key=f"{dimension_name}_{cname}",
                    ),
                    category=FindingCategory.annotation,
                    info_category=InfoCategory.statistical_observation,
                    type="policy_truncation_variance",
                    severity=Severity.low,
                    confidence=0.70,
                    class_name=cname,
                    evidence={
                        "method": f"border_clipping_rate_by_{dimension_name}",
                        "dimension": dimension_name,
                        "low_group": low_cg,
                        "low_rate": round(clip_rate_by_g[low_cg], 3),
                        "high_group": high_cg,
                        "high_rate": round(clip_rate_by_g[high_cg], 3),
                        "rate_difference": round(diff_c, 3),
                        "paired_examples": {
                            low_cg: grp_img_examples.get(low_cg, [])[:2],
                            high_cg: eligible[high_cg]["clipped_examples"][:2],
                        },
                    },
                    explanation=(
                        f"Border-clipped '{cname}' boxes occur in {clip_rate_by_g[high_cg] * 100:.1f}% of '{high_cg}' "
                        f"vs {clip_rate_by_g[low_cg] * 100:.1f}% of '{low_cg}' ({dimension_name})."
                    ),
                    limitations="Camera framing near exits/edges naturally produces more truncated objects.",
                    recommended_action="Check whether partially visible edge objects are labeled consistently across groups.",
                )
            )

        # 3. Overlapping / merged instance convention variance
        low_og = min(ov_rate_by_g, key=lambda g: ov_rate_by_g[g])
        high_og = max(ov_rate_by_g, key=lambda g: ov_rate_by_g[g])
        diff_o = ov_rate_by_g[high_og] - ov_rate_by_g[low_og]
        if diff_o >= pcfg.overlap_rate_diff_min:
            findings.append(
                FindingRecord(
                    finding_id=make_finding_id(
                        "policy_overlap_separation_variance",
                        None,
                        None,
                        None,
                        None,
                        detail_key=f"{dimension_name}_{cname}",
                    ),
                    category=FindingCategory.annotation,
                    info_category=InfoCategory.statistical_observation,
                    type="policy_overlap_separation_variance",
                    severity=Severity.low,
                    confidence=0.70,
                    class_name=cname,
                    evidence={
                        "method": f"same_class_overlap_rate_by_{dimension_name}",
                        "dimension": dimension_name,
                        "low_group": low_og,
                        "low_rate": round(ov_rate_by_g[low_og], 3),
                        "high_group": high_og,
                        "high_rate": round(ov_rate_by_g[high_og], 3),
                        "paired_examples": {
                            low_og: grp_img_examples.get(low_og, [])[:2],
                            high_og: grp_img_examples.get(high_og, [])[:2],
                        },
                    },
                    explanation=(
                        f"Overlapping same-class '{cname}' boxes vary by {diff_o * 100:.1f} percentage points "
                        f"between '{low_og}' and '{high_og}' ({dimension_name})."
                    ),
                    limitations="Crowded scenes have naturally higher overlap rates than sparse scenes.",
                    recommended_action="Verify whether crowded instances are separated vs merged consistently.",
                )
            )

    # 4. Overall objects-per-image density variance across groups
    eligible_img_grps = {g: cnts for g, cnts in grp_img_obj_counts.items() if len(cnts) >= 5}
    if len(eligible_img_grps) >= 2:
        meds = {g: float(np.median(cnts)) for g, cnts in eligible_img_grps.items()}
        low_dg = min(meds, key=lambda g: meds[g])
        high_dg = max(meds, key=lambda g: meds[g])
        d_ratio = meds[high_dg] / max(meds[low_dg], 0.5)
        if d_ratio >= pcfg.density_median_ratio_min:
            findings.append(
                FindingRecord(
                    finding_id=make_finding_id(
                        "policy_density_variance",
                        None,
                        None,
                        None,
                        None,
                        detail_key=dimension_name,
                    ),
                    category=FindingCategory.annotation,
                    info_category=InfoCategory.statistical_observation,
                    type="policy_density_variance",
                    severity=Severity.info,
                    confidence=0.75,
                    evidence={
                        "method": f"median_objects_per_image_by_{dimension_name}",
                        "dimension": dimension_name,
                        "medians_by_group": {g: round(v, 2) for g, v in sorted(meds.items())},
                        "paired_examples": {
                            low_dg: grp_img_examples.get(low_dg, [])[:2],
                            high_dg: grp_img_examples.get(high_dg, [])[:2],
                        },
                    },
                    explanation=(
                        f"Median annotations per image varies from {meds[low_dg]:.1f} ('{low_dg}') "
                        f"to {meds[high_dg]:.1f} ('{high_dg}') across {dimension_name}."
                    ),
                    limitations="Scene crowding differences do not automatically indicate annotator omission.",
                    recommended_action="Spot-check low-density examples to ensure background targets were not omitted.",
                )
            )

    return comparisons, findings


def run_policy_consistency_analysis(
    dataset: CanonicalDataset,
    config: DiqpConfig,
) -> tuple[dict[str, Any], list[FindingRecord]]:
    """Run Module K statistical annotation policy consistency checks."""
    object_iou_map: dict[str, float] = {}
    for img in dataset.images:
        object_iou_map.update(_pairwise_max_same_class_iou(img.annotations))

    # 1. Compare by source_group
    sg_comps, sg_findings = _analyze_grouping_dimension(
        dataset,
        config,
        dimension_name="source_group",
        group_getter=lambda img, _obj: img.source_group,
        object_iou_map=object_iou_map,
    )

    # 2. Compare by annotator/username if >= 2 distinct annotators exist
    annotators = {
        str(obj.attributes.get("username") or img.metadata.get("external_metadata", {}).get("annotator") or "").strip()
        for img in dataset.images
        for obj in img.annotations
    }
    annotators.discard("")
    ann_comps: list[dict[str, Any]] = []
    ann_findings: list[FindingRecord] = []
    if len(annotators) >= 2:
        ann_comps, ann_findings = _analyze_grouping_dimension(
            dataset,
            config,
            dimension_name="annotator",
            group_getter=lambda img, obj: str(
                obj.attributes.get("username") or img.metadata.get("external_metadata", {}).get("annotator") or ""
            ).strip(),
            object_iou_map=object_iou_map,
        )

    all_findings = sg_findings + ann_findings
    summary = {
        "has_annotator_metadata": len(annotators) >= 2,
        "annotators_detected": sorted(annotators),
        "source_group_comparisons": sg_comps,
        "annotator_comparisons": ann_comps,
        "candidate_findings_count": len(all_findings),
        "caveat": (
            "Without controlled double-annotation on identical images, policy findings are statistical "
            "candidates and must not be treated as proof of individual annotator error."
        ),
    }
    return summary, all_findings
