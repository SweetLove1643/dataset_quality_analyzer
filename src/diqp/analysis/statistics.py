"""Module B: Dataset statistics and class balance analysis."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from diqp.analysis.geometry_utils import (
    bbox_metrics,
    is_finite_list,
    make_histogram,
    robust_summary,
)
from diqp.config.models import DiqpConfig
from diqp.core.ids import make_finding_id
from diqp.core.schemas import (
    CanonicalDataset,
    FindingCategory,
    FindingRecord,
    InfoCategory,
    Severity,
    SplitStatus,
)


def _size_bucket_relative(rel_area: float | None, small_max: float, med_max: float) -> str:
    if rel_area is None:
        return "unknown"
    if rel_area < small_max:
        return "small"
    if rel_area < med_max:
        return "medium"
    return "large"


def _size_bucket_pixel_area(area: float | None) -> str:
    if area is None:
        return "unknown"
    if area < 1024.0:
        return "small_px"
    if area < 9216.0:
        return "medium_px"
    return "large_px"


def compute_dataset_statistics(
    dataset: CanonicalDataset,
    config: DiqpConfig,
) -> tuple[dict[str, Any], list[FindingRecord]]:
    """Compute image-level and object-level statistics with raw counts and percentages."""
    images = dataset.images
    total_images = len(images)
    readable_images = sum(1 for img in images if img.readable)
    unreadable_images = total_images - readable_images
    annotated_images = sum(1 for img in images if len(img.annotations) > 0)
    empty_images = total_images - annotated_images

    all_objects = [obj for img in images for obj in img.annotations]
    total_objects = len(all_objects)

    small_max = config.analysis.size_buckets.small_max_rel_area
    med_max = config.analysis.size_buckets.medium_max_rel_area

    # Image-level metrics
    img_widths: list[float] = []
    img_heights: list[float] = []
    img_aspects: list[float] = []
    img_sizes: list[float] = []
    res_counter: Counter[str] = Counter()
    fmt_counter: Counter[str] = Counter()
    obj_per_img: list[float] = []
    image_label_counter: Counter[str] = Counter()

    # Object-level metrics
    bbox_widths: list[float] = []
    bbox_heights: list[float] = []
    bbox_areas: list[float] = []
    bbox_aspects: list[float] = []
    bbox_rel_areas: list[float] = []
    ann_type_counter: Counter[str] = Counter()
    rel_size_buckets: Counter[str] = Counter()
    px_size_buckets: Counter[str] = Counter()

    # Per-class accumulators
    class_obj_counts: Counter[str] = Counter()
    class_images: dict[str, set[str]] = defaultdict(set)
    class_widths: dict[str, list[float]] = defaultdict(list)
    class_heights: dict[str, list[float]] = defaultdict(list)
    class_areas: dict[str, list[float]] = defaultdict(list)
    class_rel_areas: dict[str, list[float]] = defaultdict(list)
    class_aspects: dict[str, list[float]] = defaultdict(list)
    class_buckets: dict[str, Counter[str]] = defaultdict(Counter)

    # Source group & split accumulators
    sg_images: Counter[str] = Counter()
    sg_objects: Counter[str] = Counter()
    sg_classes: dict[str, Counter[str]] = defaultdict(Counter)
    split_images: Counter[str] = Counter()
    split_objects: Counter[str] = Counter()
    split_classes: dict[str, Counter[str]] = defaultdict(Counter)

    # Co-occurrence tracking
    image_classes_list: list[set[str]] = []
    dense_images: list[dict[str, Any]] = []

    for img in images:
        obj_count = len(img.annotations)
        obj_per_img.append(float(obj_count))
        dense_images.append(
            {
                "image_id": img.image_id,
                "relative_path": img.relative_path,
                "object_count": obj_count,
                "source_group": img.source_group,
                "split": img.split,
            }
        )
        sg_images[img.source_group] += 1
        sg_objects[img.source_group] += obj_count

        if dataset.manifest.split_status == SplitStatus.present and img.split is not None:
            split_images[img.split] += 1
            split_objects[img.split] += obj_count

        if img.width is not None and img.height is not None and img.width > 0 and img.height > 0:
            img_widths.append(float(img.width))
            img_heights.append(float(img.height))
            img_aspects.append(float(img.width) / float(img.height))
            res_counter[f"{img.width}x{img.height}"] += 1
        if img.file_size is not None:
            img_sizes.append(float(img.file_size))
        if img.image_format:
            fmt_counter[img.image_format] += 1
        for lbl in img.image_labels:
            image_label_counter[lbl] += 1

        img_area = (
            float(img.width * img.height)
            if (img.width is not None and img.height is not None and img.width > 0 and img.height > 0)
            else None
        )

        present_classes: set[str] = set()
        for obj in img.annotations:
            cname = obj.class_name
            present_classes.add(cname)
            ann_type_counter[obj.annotation_type.value] += 1
            class_obj_counts[cname] += 1
            class_images[cname].add(img.image_id)
            sg_classes[img.source_group][cname] += 1
            if dataset.manifest.split_status == SplitStatus.present and img.split is not None:
                split_classes[img.split][cname] += 1

            if obj.bbox_xyxy is not None and len(obj.bbox_xyxy) == 4 and is_finite_list(obj.bbox_xyxy):
                w, h, area, aspect = bbox_metrics(obj.bbox_xyxy)
                if w > 0.0 and h > 0.0:
                    bbox_widths.append(w)
                    bbox_heights.append(h)
                    bbox_areas.append(area)
                    class_widths[cname].append(w)
                    class_heights[cname].append(h)
                    class_areas[cname].append(area)
                    if aspect is not None:
                        bbox_aspects.append(aspect)
                        class_aspects[cname].append(aspect)
                    rel_area = (area / img_area) if img_area else None
                    if rel_area is not None:
                        bbox_rel_areas.append(rel_area)
                        class_rel_areas[cname].append(rel_area)
                    bucket = _size_bucket_relative(rel_area, small_max, med_max)
                    rel_size_buckets[bucket] += 1
                    class_buckets[cname][bucket] += 1
                    px_size_buckets[_size_bucket_pixel_area(area)] += 1
                else:
                    rel_size_buckets["unknown"] += 1
                    px_size_buckets["unknown"] += 1
                    class_buckets[cname]["unknown"] += 1
            else:
                rel_size_buckets["unknown"] += 1
                px_size_buckets["unknown"] += 1
                class_buckets[cname]["unknown"] += 1

        image_classes_list.append(present_classes)

    # Order classes deterministically using canonical ClassDefinition order
    class_id_lookup = {c.class_name: c.class_id for c in dataset.classes}
    ordered_class_names = [c.class_name for c in dataset.classes]
    for cname in sorted(class_obj_counts.keys()):
        if cname not in class_id_lookup:
            class_id_lookup[cname] = len(ordered_class_names)
            ordered_class_names.append(cname)

    class_stats: list[dict[str, Any]] = []
    for cname in ordered_class_names:
        obj_cnt = class_obj_counts.get(cname, 0)
        img_cnt = len(class_images.get(cname, set()))
        obj_pct = round((100.0 * obj_cnt / total_objects), 3) if total_objects > 0 else 0.0
        img_pct = round((100.0 * img_cnt / total_images), 3) if total_images > 0 else 0.0
        mean_per_present = round((obj_cnt / img_cnt), 3) if img_cnt > 0 else 0.0
        b_counts = class_buckets.get(cname, Counter())
        class_stats.append(
            {
                "class_id": class_id_lookup[cname],
                "class_name": cname,
                "object_count": obj_cnt,
                "object_pct": obj_pct,
                "image_count": img_cnt,
                "image_pct": img_pct,
                "mean_objects_per_present_image": mean_per_present,
                "size_buckets": {
                    "small": b_counts.get("small", 0),
                    "medium": b_counts.get("medium", 0),
                    "large": b_counts.get("large", 0),
                    "unknown": b_counts.get("unknown", 0),
                },
                "bbox_width": robust_summary(class_widths.get(cname, [])),
                "bbox_height": robust_summary(class_heights.get(cname, [])),
                "bbox_area": robust_summary(class_areas.get(cname, [])),
                "bbox_relative_area": robust_summary(class_rel_areas.get(cname, [])),
                "bbox_aspect_ratio": robust_summary(class_aspects.get(cname, [])),
            }
        )

    # Class co-occurrence matrix (image level)
    n_cls = len(ordered_class_names)
    cls_idx = {name: i for i, name in enumerate(ordered_class_names)}
    coocc = [[0 for _ in range(n_cls)] for _ in range(n_cls)]
    for cls_set in image_classes_list:
        idxs = sorted(cls_idx[c] for c in cls_set if c in cls_idx)
        for i in idxs:
            for j in idxs:
                coocc[i][j] += 1

    # Source group table
    source_groups_list: list[dict[str, Any]] = []
    for sg in sorted(sg_images.keys()):
        ic = sg_images[sg]
        oc = sg_objects[sg]
        source_groups_list.append(
            {
                "source_group": sg,
                "image_count": ic,
                "image_pct": round((100.0 * ic / total_images), 3) if total_images > 0 else 0.0,
                "object_count": oc,
                "object_pct": round((100.0 * oc / total_objects), 3) if total_objects > 0 else 0.0,
                "class_counts": dict(sorted(sg_classes[sg].items())),
            }
        )

    # Split breakdown only when SplitStatus == present
    split_breakdown: list[dict[str, Any]] | None = None
    if dataset.manifest.split_status == SplitStatus.present:
        split_breakdown = []
        for sp in sorted(split_images.keys()):
            ic = split_images[sp]
            oc = split_objects[sp]
            split_breakdown.append(
                {
                    "split": sp,
                    "image_count": ic,
                    "image_pct": round((100.0 * ic / total_images), 3) if total_images > 0 else 0.0,
                    "object_count": oc,
                    "object_pct": round((100.0 * oc / total_objects), 3) if total_objects > 0 else 0.0,
                    "class_counts": dict(sorted(split_classes[sp].items())),
                }
            )

    dense_images.sort(key=lambda item: (-item["object_count"], item["relative_path"]))

    # Object size bucket summary with counts & percentages
    size_bucket_summary: dict[str, dict[str, Any]] = {}
    for bucket_name in ("small", "medium", "large", "unknown"):
        cnt = rel_size_buckets.get(bucket_name, 0)
        size_bucket_summary[bucket_name] = {
            "count": cnt,
            "pct": round((100.0 * cnt / total_objects), 3) if total_objects > 0 else 0.0,
        }

    pixel_bucket_summary: dict[str, dict[str, Any]] = {}
    for bucket_name in ("small_px", "medium_px", "large_px", "unknown"):
        cnt = px_size_buckets.get(bucket_name, 0)
        pixel_bucket_summary[bucket_name] = {
            "count": cnt,
            "pct": round((100.0 * cnt / total_objects), 3) if total_objects > 0 else 0.0,
        }

    annotation_types_summary = {
        k: {
            "count": v,
            "pct": round((100.0 * v / total_objects), 3) if total_objects > 0 else 0.0,
        }
        for k, v in sorted(ann_type_counter.items())
    }

    # Statistical imbalance observation (never called an error)
    stat_findings: list[FindingRecord] = []
    non_zero_classes = [c for c in class_stats if c["object_count"] > 0]
    imbalance_ratio: float | None = None
    if len(non_zero_classes) >= 2:
        max_cls = max(non_zero_classes, key=lambda c: c["object_count"])
        min_cls = min(non_zero_classes, key=lambda c: c["object_count"])
        imbalance_ratio = round(max_cls["object_count"] / max(min_cls["object_count"], 1), 2)
        if imbalance_ratio >= 10.0:
            fid = make_finding_id(
                "class_imbalance_observation",
                None,
                None,
                None,
                None,
                detail_key=f"{max_cls['class_name']}_{min_cls['class_name']}",
            )
            stat_findings.append(
                FindingRecord(
                    finding_id=fid,
                    category=FindingCategory.distribution,
                    info_category=InfoCategory.statistical_observation,
                    type="class_imbalance_observation",
                    severity=Severity.info,
                    confidence=1.0,
                    class_name=min_cls["class_name"],
                    evidence={
                        "method": "class_object_frequency_comparison",
                        "majority_class": max_cls["class_name"],
                        "majority_object_count": max_cls["object_count"],
                        "majority_object_pct": max_cls["object_pct"],
                        "minority_class": min_cls["class_name"],
                        "minority_object_count": min_cls["object_count"],
                        "minority_object_pct": min_cls["object_pct"],
                        "imbalance_ratio": imbalance_ratio,
                        "total_objects": total_objects,
                    },
                    explanation=(
                        f"Class '{max_cls['class_name']}' has {max_cls['object_count']} objects "
                        f"({max_cls['object_pct']}% of {total_objects}), whereas '{min_cls['class_name']}' "
                        f"has {min_cls['object_count']} objects ({min_cls['object_pct']}%) — "
                        f"a {imbalance_ratio}x object-count ratio."
                    ),
                    limitations="Observed frequency difference may reflect natural scene prevalence rather than a collection error.",
                    recommended_action="Review per-class image and object counts against target training requirements.",
                )
            )

    stats_payload: dict[str, Any] = {
        "totals": {
            "total_images": total_images,
            "readable_images": readable_images,
            "readable_images_pct": round((100.0 * readable_images / total_images), 3) if total_images > 0 else 0.0,
            "unreadable_images": unreadable_images,
            "annotated_images": annotated_images,
            "annotated_images_pct": round((100.0 * annotated_images / total_images), 3) if total_images > 0 else 0.0,
            "empty_or_negative_images": empty_images,
            "empty_or_negative_images_pct": round((100.0 * empty_images / total_images), 3) if total_images > 0 else 0.0,
            "total_objects": total_objects,
            "num_classes": len(ordered_class_names),
            "num_source_groups": len(source_groups_list),
            "class_imbalance_ratio": imbalance_ratio,
        },
        "classes": class_stats,
        "cooccurrence": {
            "classes": ordered_class_names,
            "matrix": coocc,
        },
        "objects_per_image": {
            "summary": robust_summary(obj_per_img),
            "histogram": make_histogram(obj_per_img, num_bins=10),
            "top_dense_images": dense_images[:15],
        },
        "image_distributions": {
            "width": robust_summary(img_widths),
            "height": robust_summary(img_heights),
            "aspect_ratio": robust_summary(img_aspects),
            "file_size_bytes": robust_summary(img_sizes),
            "top_resolutions": [
                {
                    "resolution": res,
                    "count": cnt,
                    "pct": round((100.0 * cnt / total_images), 3) if total_images > 0 else 0.0,
                }
                for res, cnt in res_counter.most_common(15)
            ],
            "image_formats": [
                {
                    "format": fmt,
                    "count": cnt,
                    "pct": round((100.0 * cnt / total_images), 3) if total_images > 0 else 0.0,
                }
                for fmt, cnt in fmt_counter.most_common()
            ],
        },
        "object_distributions": {
            "bbox_width": robust_summary(bbox_widths),
            "bbox_height": robust_summary(bbox_heights),
            "bbox_area": robust_summary(bbox_areas),
            "bbox_aspect_ratio": robust_summary(bbox_aspects),
            "bbox_relative_area": robust_summary(bbox_rel_areas),
            "bbox_relative_area_histogram": make_histogram(bbox_rel_areas, num_bins=10),
            "bbox_aspect_ratio_histogram": make_histogram(bbox_aspects, num_bins=10),
            "size_bucket_thresholds": {
                "small_max_rel_area": small_max,
                "medium_max_rel_area": med_max,
            },
            "size_buckets_relative": size_bucket_summary,
            "size_buckets_pixel_area": pixel_bucket_summary,
            "annotation_types": annotation_types_summary,
        },
        "image_classification_labels": [
            {"label": lbl, "count": cnt} for lbl, cnt in image_label_counter.most_common()
        ],
        "source_groups": source_groups_list,
        "split_status": dataset.manifest.split_status.value,
        "splits": split_breakdown,
        "split_note": (
            "Split breakdown computed from verified split assignments."
            if split_breakdown is not None
            else "No split metadata supplied — analyzing the full dataset as one pool."
        ),
    }

    return stats_payload, stat_findings
