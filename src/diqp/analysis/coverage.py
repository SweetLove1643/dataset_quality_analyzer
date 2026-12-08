"""Module I: Layered dataset coverage and visual diversity analysis."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFile

from diqp.analysis.geometry_utils import bbox_metrics, is_finite_list, robust_summary
from diqp.config.models import DiqpConfig
from diqp.core.ids import make_finding_id
from diqp.core.schemas import (
    CanonicalDataset,
    FindingCategory,
    FindingRecord,
    ImageRecord,
    InfoCategory,
    Severity,
)


def _load_metadata_csv(csv_path: Path) -> tuple[dict[str, dict[str, str]], list[str]]:
    """Load optional external metadata CSV mapping image path/id to known attributes."""
    mapping: dict[str, dict[str, str]] = {}
    cols: list[str] = []
    with open(csv_path, encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return mapping, cols
        join_cols = {"relative_path", "image_path", "image_id"}
        cols = [c for c in reader.fieldnames if c and c not in join_cols]
        for row in reader:
            meta = {c: str(row[c]).strip() for c in cols if row.get(c) is not None and str(row[c]).strip() != ""}
            if not meta:
                continue
            for jcol in join_cols:
                key = (row.get(jcol) or "").strip().replace("\\", "/")
                if key:
                    mapping[key] = meta
    return mapping, cols


def _measure_image_visual_props(path: Path, sample_max_dim: int) -> tuple[float, float, float] | None:
    """Measure `(brightness_mean, contrast_std, blur_laplacian_var)` strictly read-only."""
    prev_trunc = ImageFile.LOAD_TRUNCATED_IMAGES
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    try:
        with open(path, "rb") as fh:
            with Image.open(fh) as im:
                im.draft("L", (sample_max_dim, sample_max_dim))
                gray_im = im.convert("L").resize((160, 120), Image.Resampling.BILINEAR)
        arr = np.asarray(gray_im, dtype=np.float32)
        brightness = float(arr.mean())
        contrast = float(arr.std())
        lap = (
            arr[:-2, 1:-1]
            + arr[2:, 1:-1]
            + arr[1:-1, :-2]
            + arr[1:-1, 2:]
            - 4.0 * arr[1:-1, 1:-1]
        )
        blur_var = float(lap.var())
        return brightness, contrast, blur_var
    except Exception:
        return None
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = prev_trunc


def _box_occlusion_proxy_fraction(img: ImageRecord) -> float:
    boxes = [
        o.bbox_xyxy
        for o in img.annotations
        if o.bbox_xyxy is not None
        and len(o.bbox_xyxy) == 4
        and is_finite_list(o.bbox_xyxy)
        and (o.bbox_xyxy[2] - o.bbox_xyxy[0]) > 0.0
        and (o.bbox_xyxy[3] - o.bbox_xyxy[1]) > 0.0
    ]
    n = len(boxes)
    if n < 2:
        return 0.0
    arr = np.asarray(boxes, dtype=np.float64)
    x1 = np.maximum(arr[:, 0:1], arr[:, 0:1].T)
    y1 = np.maximum(arr[:, 1:2], arr[:, 1:2].T)
    x2 = np.minimum(arr[:, 2:3], arr[:, 2:3].T)
    y2 = np.minimum(arr[:, 3:4], arr[:, 3:4].T)
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    areas = (arr[:, 2] - arr[:, 0]) * (arr[:, 3] - arr[:, 1])
    union = areas[:, None] + areas[None, :] - inter
    iou = np.where(union > 0.0, inter / np.maximum(union, 1e-12), 0.0)
    np.fill_diagonal(iou, 0.0)
    overlapping = int(np.sum(np.max(iou, axis=1) >= 0.25))
    return overlapping / n


def run_coverage_analysis(
    dataset: CanonicalDataset,
    config: DiqpConfig,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[FindingRecord]]:
    """Run Module I layered coverage analysis separating known metadata from measured proxies."""
    ccfg = config.analysis.coverage_config
    small_max = config.analysis.size_buckets.small_max_rel_area
    med_max = config.analysis.size_buckets.medium_max_rel_area

    csv_meta_map: dict[str, dict[str, str]] = {}
    csv_cols: list[str] = []
    if config.input.metadata_csv is not None and config.input.metadata_csv.is_file():
        csv_meta_map, csv_cols = _load_metadata_csv(config.input.metadata_csv)

    per_image_quality: dict[str, dict[str, Any]] = {}
    brightness_vals: list[float] = []
    contrast_vals: list[float] = []
    blur_vals: list[float] = []
    bpp_vals: list[float] = []

    brightness_buckets: Counter[str] = Counter()
    contrast_buckets: Counter[str] = Counter()
    blur_buckets: Counter[str] = Counter()
    crowding_buckets: Counter[str] = Counter()

    # Cross-tab accumulators
    class_x_source: dict[str, Counter[str]] = defaultdict(Counter)
    class_x_scale: dict[str, Counter[str]] = defaultdict(Counter)
    class_x_brightness: dict[str, Counter[str]] = defaultdict(Counter)
    known_col_images: dict[str, Counter[str]] = defaultdict(Counter)
    known_col_class_objs: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    occluded_attr_counts: Counter[str] = Counter()
    annotator_counts: Counter[str] = Counter()

    example_by_brightness: dict[str, list[str]] = defaultdict(list)
    blurry_examples: list[str] = []
    dark_examples: list[str] = []

    for img in dataset.images:
        ext_meta = csv_meta_map.get(img.relative_path) or csv_meta_map.get(img.image_id) or {}
        if ext_meta:
            img.metadata["external_metadata"] = ext_meta

        props = _measure_image_visual_props(Path(img.absolute_path), ccfg.sample_max_dim) if img.readable else None
        bright: float | None = None
        cont: float | None = None
        blur: float | None = None
        if props is not None:
            bright, cont, blur = props
            brightness_vals.append(bright)
            contrast_vals.append(cont)
            blur_vals.append(blur)
            b_bucket = (
                "dark"
                if bright < ccfg.dark_luma_max
                else ("bright" if bright > ccfg.bright_luma_min else "normal")
            )
            c_bucket = "low" if cont < ccfg.low_contrast_std_max else "normal"
            bl_bucket = (
                "blurry"
                if blur < ccfg.blur_laplacian_var_max
                else ("moderate" if blur < 120.0 else "sharp")
            )
        else:
            b_bucket = "unknown"
            c_bucket = "unknown"
            bl_bucket = "unknown"

        n_obj = len(img.annotations)
        crowd_bucket = (
            "empty" if n_obj == 0 else ("sparse" if n_obj <= 3 else ("moderate" if n_obj <= 10 else "crowded"))
        )
        occ_proxy = _box_occlusion_proxy_fraction(img)
        bpp = (
            round(float(img.file_size) / float(img.width * img.height), 4)
            if (img.file_size and img.width and img.height and img.width > 0 and img.height > 0)
            else None
        )
        if bpp is not None:
            bpp_vals.append(bpp)

        brightness_buckets[b_bucket] += 1
        contrast_buckets[c_bucket] += 1
        blur_buckets[bl_bucket] += 1
        crowding_buckets[crowd_bucket] += 1

        if len(example_by_brightness[b_bucket]) < 5:
            example_by_brightness[b_bucket].append(img.relative_path)
        if bl_bucket == "blurry" and len(blurry_examples) < 10:
            blurry_examples.append(img.relative_path)
        if b_bucket == "dark" and len(dark_examples) < 10:
            dark_examples.append(img.relative_path)

        per_image_quality[img.image_id] = {
            "brightness_mean": round(bright, 2) if bright is not None else None,
            "contrast_std": round(cont, 2) if cont is not None else None,
            "blur_laplacian_var": round(blur, 2) if blur is not None else None,
            "brightness_bucket": b_bucket,
            "contrast_bucket": c_bucket,
            "blur_bucket": bl_bucket,
            "crowding_bucket": crowd_bucket,
            "occlusion_proxy_fraction": round(occ_proxy, 3),
            "bytes_per_pixel": bpp,
        }

        for col, val in ext_meta.items():
            known_col_images[col][val] += 1

        img_area = (
            float(img.width * img.height)
            if (img.width is not None and img.height is not None and img.width > 0 and img.height > 0)
            else None
        )
        for obj in img.annotations:
            cname = obj.class_name
            class_x_source[cname][img.source_group] += 1
            class_x_brightness[cname][b_bucket] += 1

            occ_val = obj.attributes.get("occluded")
            if occ_val is not None:
                occluded_attr_counts[str(occ_val)] += 1
            user_val = obj.attributes.get("username") or ext_meta.get("annotator")
            if user_val:
                annotator_counts[str(user_val)] += 1

            for col, val in ext_meta.items():
                known_col_class_objs[col][cname][val] += 1

            scale_b = "unknown"
            if obj.bbox_xyxy and len(obj.bbox_xyxy) == 4 and is_finite_list(obj.bbox_xyxy) and img_area:
                w, h, area, _ = bbox_metrics(obj.bbox_xyxy)
                if w > 0 and h > 0:
                    rel = area / img_area
                    scale_b = "small" if rel < small_max else ("medium" if rel < med_max else "large")
            class_x_scale[cname][scale_b] += 1

    # Detect underrepresented & missing (class x source_group) and (class x scale) combinations
    all_sources = sorted({im.source_group for im in dataset.images})
    all_classes = sorted(class_x_source.keys())
    missing_combos: list[dict[str, Any]] = []
    underrep_combos: list[dict[str, Any]] = []
    overrep_combos: list[dict[str, Any]] = []
    findings: list[FindingRecord] = []

    if len(all_sources) >= 2 and all_classes:
        for cname in all_classes:
            cls_tot = sum(class_x_source[cname].values())
            for sg in all_sources:
                cnt = class_x_source[cname].get(sg, 0)
                if cnt == 0:
                    missing_combos.append({"dimension": "class_x_source_group", "class_name": cname, "source_group": sg, "count": 0})
                elif cnt < ccfg.min_bucket_count:
                    underrep_combos.append({"dimension": "class_x_source_group", "class_name": cname, "source_group": sg, "count": cnt})
                elif cls_tot >= 10 and (cnt / cls_tot) >= ccfg.overrepresented_fraction:
                    overrep_combos.append({
                        "dimension": "class_x_source_group",
                        "class_name": cname,
                        "source_group": sg,
                        "count": cnt,
                        "fraction": round(cnt / cls_tot, 3),
                    })

    for cname in all_classes:
        for scale_b in ("small", "medium", "large"):
            cnt = class_x_scale[cname].get(scale_b, 0)
            if cnt == 0:
                missing_combos.append({"dimension": "class_x_scale", "class_name": cname, "scale": scale_b, "count": 0})
            elif cnt < ccfg.min_bucket_count:
                underrep_combos.append({"dimension": "class_x_scale", "class_name": cname, "scale": scale_b, "count": cnt})

    if missing_combos or underrep_combos:
        findings.append(
            FindingRecord(
                finding_id=make_finding_id("coverage_gap_observation", None, None, None, None, detail_key="matrix"),
                category=FindingCategory.distribution,
                info_category=InfoCategory.statistical_observation,
                type="coverage_gap_observation",
                severity=Severity.info,
                confidence=1.0,
                evidence={
                    "method": "stratified_coverage_crosstab",
                    "missing_combinations": missing_combos[:20],
                    "underrepresented_combinations": underrep_combos[:20],
                    "overrepresented_combinations": overrep_combos[:10],
                    "min_bucket_count": ccfg.min_bucket_count,
                },
                explanation=(
                    f"Observed {len(missing_combos)} missing and {len(underrep_combos)} underrepresented "
                    "class/source/scale combinations. This is a coverage observation, not proof of a training defect."
                ),
                limitations="Coverage gaps depend on available source metadata and configured bucket thresholds.",
                recommended_action="Review whether underrepresented class/source/scale slices matter for your deployment target.",
            )
        )

    blurry_cnt = blur_buckets.get("blurry", 0)
    dark_cnt = brightness_buckets.get("dark", 0)
    if blurry_cnt > 0 or dark_cnt > 0:
        findings.append(
            FindingRecord(
                finding_id=make_finding_id("image_quality_observation", None, None, None, None, detail_key="visual_props"),
                category=FindingCategory.visual,
                info_category=InfoCategory.measured_fact,
                type="image_quality_observation",
                severity=Severity.info,
                confidence=0.95,
                evidence={
                    "method": "downsampled_luma_and_laplacian_var",
                    "source": "measured_visual_property",
                    "blurry_images": blurry_cnt,
                    "dark_images": dark_cnt,
                    "sample_blurry_paths": blurry_examples[:5],
                    "sample_dark_paths": dark_examples[:5],
                    "thresholds": {
                        "blur_laplacian_var_max": ccfg.blur_laplacian_var_max,
                        "dark_luma_max": ccfg.dark_luma_max,
                    },
                },
                explanation=(
                    f"Measured {blurry_cnt} low-sharpness (blurry) and {dark_cnt} low-luma (dark) image(s) "
                    "from pixel statistics."
                ),
                limitations="Low luma is a pixel brightness measurement, not a definitive night/weather classification; smooth backgrounds can lower Laplacian variance.",
                recommended_action="Spot-check sample blurry/dark images to decide if they represent valid target conditions.",
            )
        )

    summary = {
        "total_images": len(dataset.images),
        "attribute_provenance": {
            "source_group_and_tags": "known_metadata",
            "brightness_contrast_blur_crowding": "measured_visual_property (estimated_from_pixels)",
            "external_metadata_csv_columns": csv_cols,
        },
        "visual_quality_distributions": {
            "brightness_mean": robust_summary(brightness_vals),
            "contrast_std": robust_summary(contrast_vals),
            "blur_laplacian_var": robust_summary(blur_vals),
            "bytes_per_pixel": robust_summary(bpp_vals),
            "brightness_buckets": dict(sorted(brightness_buckets.items())),
            "contrast_buckets": dict(sorted(contrast_buckets.items())),
            "blur_buckets": dict(sorted(blur_buckets.items())),
            "crowding_buckets": dict(sorted(crowding_buckets.items())),
            "brightness_examples": dict(example_by_brightness),
        },
        "known_object_metadata": {
            "occluded": dict(sorted(occluded_attr_counts.items())),
            "annotators": dict(sorted(annotator_counts.items())),
        },
        "known_external_metadata_distributions": {
            col: dict(sorted(cnt.items())) for col, cnt in sorted(known_col_images.items())
        },
        "cross_tabs": {
            "class_x_source_group": {c: dict(sorted(class_x_source[c].items())) for c in all_classes},
            "class_x_scale": {c: dict(sorted(class_x_scale[c].items())) for c in all_classes},
            "class_x_brightness_estimated": {c: dict(sorted(class_x_brightness[c].items())) for c in all_classes},
            "external_metadata_by_class": {
                col: {c: dict(sorted(known_col_class_objs[col][c].items())) for c in all_classes}
                for col in csv_cols
            },
        },
        "missing_combinations": missing_combos,
        "underrepresented_combinations": underrep_combos,
        "overrepresented_combinations": overrep_combos,
    }
    return summary, per_image_quality, findings
