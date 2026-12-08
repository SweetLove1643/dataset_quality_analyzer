"""Module L: Optional model-assisted label audit (detection + segmentation + Cleanlab)."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

from diqp.config.models import ModelAuditConfig, SizeBucketsConfig
from diqp.core.ids import make_finding_id
from diqp.core.schemas import (
    CanonicalDataset,
    FindingCategory,
    FindingRecord,
    ImageRecord,
    InfoCategory,
    ObjectAnnotationRecord,
    Severity,
)
from diqp.integrations.cleanlab_adapter import run_cleanlab_object_detection_audit

_LIMITATION_NOTE = (
    "Model disagreement is a review signal, not ground truth. "
    "A model can be wrong, undertrained, biased, or out of domain."
)


def _compute_file_or_dir_hash(target: Path) -> str:
    h = hashlib.sha256()
    if target.is_file():
        with target.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 16), b""):
                h.update(chunk)
        return h.hexdigest()
    if target.is_dir():
        for p in sorted(target.rglob("*.txt")):
            h.update(str(p.relative_to(target)).encode("utf-8"))
            h.update(p.read_bytes())
        return h.hexdigest()
    return ""


def _bbox_iou(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def _rasterize_polygon(
    polygon: list[list[float]], width: int, height: int
) -> np.ndarray:
    canvas = Image.new("L", (max(width, 1), max(height, 1)), 0)
    draw = ImageDraw.Draw(canvas)
    pts = [(float(p[0]), float(p[1])) for p in polygon if len(p) >= 2]
    if len(pts) >= 3:
        draw.polygon(pts, fill=1, outline=1)
    return np.asarray(canvas, dtype=bool)


def _connected_components_count(mask: np.ndarray) -> int:
    try:
        from scipy.ndimage import label as cc_label

        _, count = cc_label(mask.astype(np.uint8))
        return int(count)
    except Exception:
        return 1 if bool(np.any(mask)) else 0


def _mask_metrics(
    gt_poly: list[list[float]],
    pred_poly: list[list[float]],
    width: int,
    height: int,
) -> dict[str, float | int]:
    scale = min(1.0, 256.0 / float(max(width, height, 1)))
    sw = max(8, int(round(width * scale)))
    sh = max(8, int(round(height * scale)))
    gt_scaled = [[p[0] * scale, p[1] * scale] for p in gt_poly]
    pred_scaled = [[p[0] * scale, p[1] * scale] for p in pred_poly]
    gt_mask = _rasterize_polygon(gt_scaled, sw, sh)
    pred_mask = _rasterize_polygon(pred_scaled, sw, sh)
    inter = int(np.logical_and(gt_mask, pred_mask).sum())
    union = int(np.logical_or(gt_mask, pred_mask).sum())
    total = int(gt_mask.sum()) + int(pred_mask.sum())
    mask_iou = (inter / union) if union > 0 else 0.0
    dice = (2.0 * inter / total) if total > 0 else 0.0

    # Mean symmetric boundary pixel distance in original pixels
    gt_pts = np.asarray(gt_poly, dtype=np.float64)
    pr_pts = np.asarray(pred_poly, dtype=np.float64)
    if gt_pts.size > 0 and pr_pts.size > 0:
        dists = np.linalg.norm(gt_pts[:, None, :] - pr_pts[None, :, :], axis=2)
        boundary_dist = float(
            0.5 * (np.mean(np.min(dists, axis=1)) + np.mean(np.min(dists, axis=0)))
        )
    else:
        boundary_dist = 0.0
    cc_diff = abs(
        _connected_components_count(gt_mask) - _connected_components_count(pred_mask)
    )
    return {
        "mask_iou": round(mask_iou, 4),
        "dice": round(dice, 4),
        "boundary_distance_px": round(boundary_dist, 3),
        "connected_component_diff": cc_diff,
    }


def _size_bucket(
    area: float,
    img_width: int | None,
    img_height: int | None,
    buckets: SizeBucketsConfig,
) -> str:
    if not img_width or not img_height or img_width <= 0 or img_height <= 0:
        return "unknown"
    rel_area = area / float(img_width * img_height)
    if rel_area < float(buckets.small_max_rel_area):
        return "small"
    if rel_area < float(buckets.medium_max_rel_area):
        return "medium"
    return "large"


def _extract_polygon_from_seg(seg: Any) -> list[list[float]] | None:
    if not isinstance(seg, list) or not seg:
        return None
    if (
        len(seg) >= 3
        and all(
            isinstance(p, list) and len(p) == 2 and isinstance(p[0], (int, float))
            for p in seg
        )
    ):
        return [[float(p[0]), float(p[1])] for p in seg]
    if isinstance(seg[0], list) and len(seg[0]) >= 6 and isinstance(seg[0][0], (int, float)):
        # COCO [[x1, y1, x2, y2, ...]]
        flat = seg[0]
        return [[float(flat[i]), float(flat[i + 1])] for i in range(0, len(flat) - 1, 2)]
    if isinstance(seg[0], list) and seg[0] and isinstance(seg[0][0], list):
        return [[float(p[0]), float(p[1])] for p in seg[0] if len(p) >= 2]
    if isinstance(seg[0], (int, float)) and len(seg) >= 6:
        return [[float(seg[i]), float(seg[i + 1])] for i in range(0, len(seg) - 1, 2)]
    return None


def _build_image_lookup(images: list[ImageRecord]) -> dict[str, ImageRecord]:
    lookup: dict[str, ImageRecord] = {}
    for img in images:
        lookup[img.image_id] = img
        lookup[img.relative_path] = img
        lookup[img.relative_path.replace("\\", "/")] = img
        p = Path(img.relative_path)
        lookup[p.name] = img
        lookup[p.stem] = img
    return lookup


def load_predictions(
    predictions_path: Path,
    dataset: CanonicalDataset,
    *,
    model_name: str | None = None,
    model_version: str | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Load COCO/DIQP JSON or YOLO txt folder predictions keyed by canonical image_id."""
    target = predictions_path.resolve()
    if not target.exists():
        raise FileNotFoundError(f"Predictions path does not exist: {target}")

    image_lookup = _build_image_lookup(dataset.images)
    class_id_to_name: dict[str, str] = {}
    for c in dataset.classes:
        class_id_to_name[str(c.class_id)] = c.class_name
        for oid in c.original_ids:
            class_id_to_name[str(oid)] = c.class_name

    by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    meta: dict[str, Any] = {
        "predictions_path": str(target),
        "model_name": model_name or target.stem,
        "model_version": model_version or "unspecified",
        "model_hash": _compute_file_or_dir_hash(target),
        "inference_config": {},
        "total_loaded_predictions": 0,
        "unmatched_prediction_records": 0,
    }

    if target.is_dir():
        for txt_path in sorted(target.rglob("*.txt")):
            img = image_lookup.get(txt_path.stem) or image_lookup.get(txt_path.name)
            if img is None:
                meta["unmatched_prediction_records"] += 1
                continue
            w = float(img.width or 1)
            h = float(img.height or 1)
            for idx, line in enumerate(txt_path.read_text(encoding="utf-8").splitlines(), start=1):
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_key = parts[0]
                cls_name = class_id_to_name.get(cls_key, cls_key)
                nums = [float(v) for v in parts[1:]]
                if len(nums) in (4, 5):
                    cx, cy, bw, bh = nums[0] * w, nums[1] * h, nums[2] * w, nums[3] * h
                    conf = nums[4] if len(nums) == 5 else 1.0
                    bbox_xyxy = [cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0]
                    poly = None
                elif len(nums) >= 7:
                    conf = nums[-1] if len(nums) % 2 == 1 else 1.0
                    coords = nums[:-1] if len(nums) % 2 == 1 else nums
                    poly = [[coords[i] * w, coords[i + 1] * h] for i in range(0, len(coords) - 1, 2)]
                    xs = [p[0] for p in poly]
                    ys = [p[1] for p in poly]
                    bbox_xyxy = [min(xs), min(ys), max(xs), max(ys)]
                else:
                    continue
                by_image[img.image_id].append(
                    {
                        "prediction_id": f"{txt_path.stem}:{idx}",
                        "class_name": cls_name,
                        "confidence": conf,
                        "bbox_xyxy": bbox_xyxy,
                        "polygon": poly,
                        "source_file": str(txt_path),
                    }
                )
                meta["total_loaded_predictions"] += 1
        return dict(by_image), meta

    raw = json.loads(target.read_text(encoding="utf-8"))
    records: list[dict[str, Any]]
    json_img_id_map: dict[str, ImageRecord] = {}
    if isinstance(raw, dict):
        raw_model = raw.get("model")
        model_info: dict[str, Any] = raw_model if isinstance(raw_model, dict) else {}
        if model_name is None and model_info.get("name"):
            meta["model_name"] = str(model_info["name"])
        if model_version is None and model_info.get("version"):
            meta["model_version"] = str(model_info["version"])
        if model_info.get("model_hash"):
            meta["model_hash"] = str(model_info["model_hash"])
        if isinstance(raw.get("inference_config"), dict):
            meta["inference_config"] = raw["inference_config"]
        for cat in raw.get("categories", []):
            if isinstance(cat, dict) and "id" in cat and "name" in cat:
                class_id_to_name[str(cat["id"])] = str(cat["name"])
        for img_entry in raw.get("images", []):
            if isinstance(img_entry, dict):
                key = str(img_entry.get("file_name") or img_entry.get("relative_path") or "")
                matched = image_lookup.get(key) or image_lookup.get(Path(key).name)
                if matched is not None and "id" in img_entry:
                    json_img_id_map[str(img_entry["id"])] = matched
        records = list(raw.get("predictions") or raw.get("annotations") or [])
    elif isinstance(raw, list):
        records = [r for r in raw if isinstance(r, dict)]
    else:
        raise ValueError("Unsupported prediction JSON structure; expected list or dict.")

    for idx, rec in enumerate(records, start=1):
        rec_img: ImageRecord | None = None
        for key_field in ("image_id", "image_path", "file_name", "relative_path"):
            val = rec.get(key_field)
            if val is not None:
                sval = str(val)
                rec_img = json_img_id_map.get(sval) or image_lookup.get(sval) or image_lookup.get(Path(sval).name)
                if rec_img is not None:
                    break
        if rec_img is None:
            meta["unmatched_prediction_records"] += 1
            continue

        rec_cls_name: Any = rec.get("class_name") or rec.get("category_name") or rec.get("label")
        if rec_cls_name is None and rec.get("category_id") is not None:
            rec_cls_name = class_id_to_name.get(str(rec["category_id"]), str(rec["category_id"]))
        if rec_cls_name is None:
            continue

        rec_bbox: list[float] | None = None
        if isinstance(rec.get("bbox_xyxy"), list) and len(rec["bbox_xyxy"]) == 4:
            rec_bbox = [float(v) for v in rec["bbox_xyxy"]]
        elif isinstance(rec.get("bbox"), list) and len(rec["bbox"]) == 4:
            x, y, bw, bh = [float(v) for v in rec["bbox"]]
            rec_bbox = [x, y, x + bw, y + bh]

        poly = _extract_polygon_from_seg(rec.get("polygon") or rec.get("segmentation"))
        if rec_bbox is None and poly:
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            rec_bbox = [min(xs), min(ys), max(xs), max(ys)]
        if rec_bbox is None:
            continue

        raw_score = rec.get("score") if rec.get("score") is not None else rec.get("confidence", 1.0)
        conf = float(raw_score) if raw_score is not None else 1.0
        by_image[rec_img.image_id].append(
            {
                "prediction_id": str(rec.get("id") or f"pred_{idx}"),
                "class_name": str(rec_cls_name),
                "confidence": conf,
                "bbox_xyxy": rec_bbox,
                "polygon": poly,
                "source_file": str(target),
            }
        )
        meta["total_loaded_predictions"] += 1

    return dict(by_image), meta


def _bipartite_match(
    gts: list[ObjectAnnotationRecord],
    preds: list[dict[str, Any]],
    *,
    poor_loc_iou_min: float,
    iou_threshold: float,
) -> tuple[list[tuple[int, int, float]], set[int], set[int]]:
    """Optimal many-to-many assignment via Hungarian algorithm over IoU matrix."""
    n_gt = len(gts)
    n_pr = len(preds)
    if n_gt == 0 or n_pr == 0:
        return [], set(), set()

    iou_mat = np.zeros((n_gt, n_pr), dtype=np.float64)
    score_mat = np.full((n_gt, n_pr), 1e6, dtype=np.float64)
    for gi, gt in enumerate(gts):
        if gt.bbox_xyxy is None:
            continue
        for pi, pr in enumerate(preds):
            iou = _bbox_iou(gt.bbox_xyxy, pr["bbox_xyxy"])
            iou_mat[gi, pi] = iou
            if iou >= poor_loc_iou_min:
                same_cls_bonus = 0.25 if gt.class_name == pr["class_name"] else 0.0
                score_mat[gi, pi] = -(iou + same_cls_bonus)

    row_ind, col_ind = linear_sum_assignment(score_mat)
    matches: list[tuple[int, int, float]] = []
    matched_gt: set[int] = set()
    matched_pr: set[int] = set()
    for gi, pi in zip(row_ind.tolist(), col_ind.tolist(), strict=False):
        iou = float(iou_mat[gi, pi])
        if iou >= poor_loc_iou_min:
            # Prefer matching cross-class only when strongly overlapping (>= iou_threshold)
            if gts[gi].class_name == preds[pi]["class_name"] or iou >= iou_threshold:
                matches.append((gi, pi, iou))
                matched_gt.add(gi)
                matched_pr.add(pi)
    return matches, matched_gt, matched_pr


def run_model_audit(
    dataset: CanonicalDataset,
    predictions_path: Path,
    config: ModelAuditConfig,
    size_buckets: SizeBucketsConfig,
    *,
    model_name: str | None = None,
    model_version: str | None = None,
) -> tuple[dict[str, Any], list[FindingRecord]]:
    """Execute Module L model-assisted audit across detection and optional segmentation."""
    predictions_by_image, meta = load_predictions(
        predictions_path, dataset, model_name=model_name, model_version=model_version
    )
    findings: list[FindingRecord] = []
    counts: Counter[str] = Counter()
    confusion_pairs: Counter[tuple[str, str]] = Counter()
    per_class: dict[str, dict[str, int]] = defaultdict(
        lambda: {"matched_tp": 0, "gt_unmatched": 0, "pred_unmatched": 0, "wrong_class": 0, "poor_loc": 0}
    )
    per_size: dict[str, dict[str, int]] = defaultdict(lambda: {"matched_tp": 0, "gt_unmatched": 0, "poor_loc": 0})
    per_source: dict[str, dict[str, int]] = defaultdict(
        lambda: {"matched_tp": 0, "gt_unmatched": 0, "pred_unmatched": 0, "wrong_class": 0}
    )
    seg_metrics_all: list[dict[str, float | int]] = []
    image_disagreement_scores: dict[str, dict[str, Any]] = {}

    common_meta = {
        "model_name": meta["model_name"],
        "model_version": meta["model_version"],
        "model_hash": meta["model_hash"],
        "conf_threshold": config.conf_threshold,
        "iou_threshold": config.iou_threshold,
        "signal_type": "model_disagreement",
    }

    for img in dataset.images:
        gts = [a for a in img.annotations if a.bbox_xyxy is not None]
        raw_preds = predictions_by_image.get(img.image_id, [])
        preds = [p for p in raw_preds if float(p["confidence"]) >= config.conf_threshold]
        preds.sort(key=lambda item: float(item["confidence"]), reverse=True)

        img_issues = {"fn_missing_obj": 0, "fp_extra_gt": 0, "wrong_class": 0, "poor_loc": 0, "dup_pred": 0}

        # Duplicate predictions check (same class, high overlap)
        suppressed_dup: set[int] = set()
        for i in range(len(preds)):
            if i in suppressed_dup:
                continue
            for j in range(i + 1, len(preds)):
                if preds[i]["class_name"] != preds[j]["class_name"]:
                    continue
                piou = _bbox_iou(preds[i]["bbox_xyxy"], preds[j]["bbox_xyxy"])
                if piou >= config.duplicate_pred_iou_min:
                    suppressed_dup.add(j)
                    counts["model_duplicate_prediction_candidate"] += 1
                    img_issues["dup_pred"] += 1
                    if counts["model_duplicate_prediction_candidate"] <= config.max_candidates_per_type:
                        findings.append(
                            FindingRecord(
                                finding_id=make_finding_id(
                                    "model_duplicate_prediction_candidate",
                                    img.image_id,
                                    None,
                                    preds[j]["source_file"],
                                    None,
                                    f"{preds[i]['prediction_id']}:{preds[j]['prediction_id']}",
                                ),
                                category=FindingCategory.model,
                                info_category=InfoCategory.model_disagreement,
                                type="model_duplicate_prediction_candidate",
                                severity=Severity.low,
                                confidence=round(float(preds[j]["confidence"]), 3),
                                image_id=img.image_id,
                                image_path=img.relative_path,
                                class_name=preds[j]["class_name"],
                                source_file=preds[j]["source_file"],
                                evidence={
                                    **common_meta,
                                    "iou": round(piou, 4),
                                    "primary_confidence": round(float(preds[i]["confidence"]), 4),
                                    "duplicate_confidence": round(float(preds[j]["confidence"]), 4),
                                    "bbox_xyxy": preds[j]["bbox_xyxy"],
                                },
                                explanation=(
                                    f"Model emitted overlapping duplicate predictions for class '{preds[j]['class_name']}' "
                                    f"(IoU={piou:.3f} >= {config.duplicate_pred_iou_min:.2f})."
                                ),
                                limitations=_LIMITATION_NOTE,
                                recommended_action="Inspect NMS threshold or clustered ground-truth instances.",
                            )
                        )

        active_preds = [p for idx, p in enumerate(preds) if idx not in suppressed_dup]
        matches, matched_gt, matched_pr = _bipartite_match(
            gts,
            active_preds,
            poor_loc_iou_min=config.poor_localization_iou_min,
            iou_threshold=config.iou_threshold,
        )

        for gi, pi, iou in matches:
            gt = gts[gi]
            pr = active_preds[pi]
            assert gt.bbox_xyxy is not None
            area = max(0.0, gt.bbox_xyxy[2] - gt.bbox_xyxy[0]) * max(0.0, gt.bbox_xyxy[3] - gt.bbox_xyxy[1])
            bucket = _size_bucket(area, img.width, img.height, size_buckets)
            if gt.class_name == pr["class_name"]:
                if iou >= config.iou_threshold:
                    counts["matched_tp"] += 1
                    per_class[gt.class_name]["matched_tp"] += 1
                    per_size[bucket]["matched_tp"] += 1
                    per_source[img.source_group]["matched_tp"] += 1
                    if gt.polygon and pr.get("polygon") and img.width and img.height:
                        sm = _mask_metrics(gt.polygon, pr["polygon"], img.width, img.height)
                        seg_metrics_all.append(sm)
                else:
                    counts["model_poor_localization_candidate"] += 1
                    per_class[gt.class_name]["poor_loc"] += 1
                    per_size[bucket]["poor_loc"] += 1
                    img_issues["poor_loc"] += 1
                    if counts["model_poor_localization_candidate"] <= config.max_candidates_per_type:
                        findings.append(
                            FindingRecord(
                                finding_id=make_finding_id(
                                    "model_poor_localization_candidate",
                                    img.image_id,
                                    gt.object_id,
                                    gt.source_file,
                                    gt.source_line,
                                    pr["prediction_id"],
                                ),
                                category=FindingCategory.model,
                                info_category=InfoCategory.model_disagreement,
                                type="model_poor_localization_candidate",
                                severity=Severity.low,
                                confidence=round(float(pr["confidence"]), 3),
                                image_id=img.image_id,
                                image_path=img.relative_path,
                                object_id=gt.object_id,
                                class_name=gt.class_name,
                                source_file=gt.source_file,
                                source_line=gt.source_line,
                                evidence={
                                    **common_meta,
                                    "iou": round(iou, 4),
                                    "pred_confidence": round(float(pr["confidence"]), 4),
                                    "gt_bbox": gt.bbox_xyxy,
                                    "pred_bbox": pr["bbox_xyxy"],
                                },
                                explanation=(
                                    f"Prediction matches GT '{gt.class_name}' only loosely (IoU={iou:.3f} < {config.iou_threshold:.2f})."
                                ),
                                limitations=_LIMITATION_NOTE,
                                recommended_action="Review box tightness against annotation policy.",
                            )
                        )
            else:
                counts["model_wrong_class_candidate"] += 1
                confusion_pairs[(gt.class_name, pr["class_name"])] += 1
                per_class[gt.class_name]["wrong_class"] += 1
                per_source[img.source_group]["wrong_class"] += 1
                img_issues["wrong_class"] += 1
                if counts["model_wrong_class_candidate"] <= config.max_candidates_per_type:
                    findings.append(
                        FindingRecord(
                            finding_id=make_finding_id(
                                "model_wrong_class_candidate",
                                img.image_id,
                                gt.object_id,
                                gt.source_file,
                                gt.source_line,
                                pr["class_name"],
                            ),
                            category=FindingCategory.model,
                            info_category=InfoCategory.model_disagreement,
                            type="model_wrong_class_candidate",
                            severity=Severity.medium,
                            confidence=round(float(pr["confidence"]), 3),
                            image_id=img.image_id,
                            image_path=img.relative_path,
                            object_id=gt.object_id,
                            class_name=gt.class_name,
                            source_file=gt.source_file,
                            source_line=gt.source_line,
                            evidence={
                                **common_meta,
                                "gt_class": gt.class_name,
                                "pred_class": pr["class_name"],
                                "pred_confidence": round(float(pr["confidence"]), 4),
                                "iou": round(iou, 4),
                                "gt_bbox": gt.bbox_xyxy,
                                "pred_bbox": pr["bbox_xyxy"],
                            },
                            explanation=(
                                f"GT annotated as '{gt.class_name}', while model predicted '{pr['class_name']}' "
                                f"(conf={pr['confidence']:.2f}, IoU={iou:.3f})."
                            ),
                            limitations=_LIMITATION_NOTE,
                            recommended_action="Verify class taxonomy boundary and inspect for possible mislabel.",
                        )
                    )

        for gi, gt in enumerate(gts):
            if gi in matched_gt:
                continue
            assert gt.bbox_xyxy is not None
            area = max(0.0, gt.bbox_xyxy[2] - gt.bbox_xyxy[0]) * max(0.0, gt.bbox_xyxy[3] - gt.bbox_xyxy[1])
            bucket = _size_bucket(area, img.width, img.height, size_buckets)
            counts["model_extra_annotation_candidate"] += 1
            per_class[gt.class_name]["gt_unmatched"] += 1
            per_size[bucket]["gt_unmatched"] += 1
            per_source[img.source_group]["gt_unmatched"] += 1
            img_issues["fp_extra_gt"] += 1
            if counts["model_extra_annotation_candidate"] <= config.max_candidates_per_type:
                findings.append(
                    FindingRecord(
                        finding_id=make_finding_id(
                            "model_extra_annotation_candidate",
                            img.image_id,
                            gt.object_id,
                            gt.source_file,
                            gt.source_line,
                        ),
                        category=FindingCategory.model,
                        info_category=InfoCategory.model_disagreement,
                        type="model_extra_annotation_candidate",
                        severity=Severity.low,
                        confidence=0.65,
                        image_id=img.image_id,
                        image_path=img.relative_path,
                        object_id=gt.object_id,
                        class_name=gt.class_name,
                        source_file=gt.source_file,
                        source_line=gt.source_line,
                        evidence={
                            **common_meta,
                            "gt_bbox": gt.bbox_xyxy,
                            "size_bucket": bucket,
                            "source_group": img.source_group,
                        },
                        explanation=(
                            f"Annotated '{gt.class_name}' had no matching prediction >= {config.conf_threshold:.2f}; "
                            "could be a spurious/unclear annotation or a model false negative."
                        ),
                        limitations=_LIMITATION_NOTE,
                        recommended_action="Check whether instance is valid-but-hard for the model or wrongly annotated.",
                    )
                )

        for pi, pr in enumerate(active_preds):
            if pi in matched_pr:
                continue
            counts["model_missing_object_candidate"] += 1
            per_class[pr["class_name"]]["pred_unmatched"] += 1
            per_source[img.source_group]["pred_unmatched"] += 1
            img_issues["fn_missing_obj"] += 1
            if counts["model_missing_object_candidate"] <= config.max_candidates_per_type:
                findings.append(
                    FindingRecord(
                        finding_id=make_finding_id(
                            "model_missing_object_candidate",
                            img.image_id,
                            None,
                            pr["source_file"],
                            None,
                            pr["prediction_id"],
                        ),
                        category=FindingCategory.model,
                        info_category=InfoCategory.model_disagreement,
                        type="model_missing_object_candidate",
                        severity=Severity.medium if float(pr["confidence"]) >= 0.6 else Severity.low,
                        confidence=round(float(pr["confidence"]), 3),
                        image_id=img.image_id,
                        image_path=img.relative_path,
                        class_name=pr["class_name"],
                        source_file=pr["source_file"],
                        evidence={
                            **common_meta,
                            "pred_confidence": round(float(pr["confidence"]), 4),
                            "pred_bbox": pr["bbox_xyxy"],
                            "source_group": img.source_group,
                        },
                        explanation=(
                            f"Model predicted '{pr['class_name']}' (conf={pr['confidence']:.2f}) with no matching GT box."
                        ),
                        limitations=_LIMITATION_NOTE,
                        recommended_action="Inspect image for potentially unannotated instance (missing label).",
                    )
                )

        total_disagreements = sum(img_issues.values())
        if total_disagreements > 0:
            image_disagreement_scores[img.image_id] = {
                "image_id": img.image_id,
                "relative_path": img.relative_path,
                "source_group": img.source_group,
                "total_disagreements": total_disagreements,
                **img_issues,
            }

    cleanlab_summary: dict[str, Any] = {"status": "disabled", "available": False, "flagged_images": []}
    if config.use_cleanlab_if_available:
        cleanlab_summary = run_cleanlab_object_detection_audit(
            dataset.images,
            predictions_by_image,
            [c.class_name for c in dataset.classes],
        )

    seg_summary: dict[str, Any] = {"evaluated_pairs": len(seg_metrics_all)}
    if seg_metrics_all:
        seg_summary.update(
            {
                "mean_mask_iou": round(float(np.mean([m["mask_iou"] for m in seg_metrics_all])), 4),
                "mean_dice": round(float(np.mean([m["dice"] for m in seg_metrics_all])), 4),
                "mean_boundary_distance_px": round(
                    float(np.mean([m["boundary_distance_px"] for m in seg_metrics_all])), 3
                ),
                "component_mismatch_pairs": sum(
                    1 for m in seg_metrics_all if int(m["connected_component_diff"]) > 0
                ),
            }
        )

    per_class_rows = []
    for cls_name, stats_row in sorted(per_class.items()):
        tp = stats_row["matched_tp"]
        prec_denom = tp + stats_row["pred_unmatched"] + stats_row["wrong_class"]
        rec_denom = tp + stats_row["gt_unmatched"] + stats_row["wrong_class"]
        per_class_rows.append(
            {
                "class_name": cls_name,
                **stats_row,
                "precision_proxy": round(tp / prec_denom, 4) if prec_denom > 0 else None,
                "recall_proxy": round(tp / rec_denom, 4) if rec_denom > 0 else None,
            }
        )

    summary: dict[str, Any] = {
        "status": "completed",
        "model": meta,
        "thresholds": {
            "conf_threshold": config.conf_threshold,
            "iou_threshold": config.iou_threshold,
            "poor_localization_iou_min": config.poor_localization_iou_min,
            "duplicate_pred_iou_min": config.duplicate_pred_iou_min,
        },
        "counts": dict(counts),
        "per_class": per_class_rows,
        "per_size": dict(per_size),
        "per_source": dict(per_source),
        "systematic_confusions": [
            {"gt_class": g, "pred_class": p, "count": cnt}
            for (g, p), cnt in confusion_pairs.most_common(25)
        ],
        "segmentation_comparison": seg_summary,
        "cleanlab": cleanlab_summary,
        "image_disagreements": sorted(
            image_disagreement_scores.values(),
            key=lambda r: int(r["total_disagreements"]),
            reverse=True,
        ),
        "limitations": _LIMITATION_NOTE,
    }
    return summary, findings
