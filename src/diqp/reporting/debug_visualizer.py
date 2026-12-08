"""Read-only annotated debug image generator (`debug_visuals/`) and crop detail builder."""

from __future__ import annotations

import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFile, ImageOps

from diqp.config.models import DiqpConfig
from diqp.core.schemas import CanonicalDataset, FindingRecord, ImageRecord, ObjectAnnotationRecord

_SEVERITY_RANK: dict[str, int] = {
    "critical": 0,
    "high": 1,
    "medium": 2,
    "low": 3,
    "info": 4,
}

_CATEGORY_PRIORITY: dict[str, int] = {
    "cross_class_inconsistency": 0,
    "duplicate_and_overlap_boxes": 1,
    "model_disagreements": 2,
    "visual_outliers": 3,
    "geometry_anomalies": 4,
    "empty_annotations": 5,
    "near_duplicates": 6,
    "other_findings": 7,
}

_FINDING_PRIORITY: list[str] = [
    "possible_class_inconsistency",
    "duplicate_annotation_record",
    "isolated_object_candidate",
    "embedding_neighborhood_disagreement",
    "small_visual_subgroup",
    "context_dominated_cluster",
]

_HIGH_CONTRAST_RED_TYPES = {
    "possible_class_inconsistency",
    "duplicate_annotation_record",
    "duplicate_or_nested_box_candidate",
    "unexpected_box_overlap",
    "high_overlap_same_class_bboxes",
    "high_overlap_cross_class_bboxes",
    "bbox_out_of_bounds",
    "invalid_bbox_order",
    "zero_area_bbox",
    "non_finite_coordinate",
    "invalid_polygon_topology",
    "self_intersecting_polygon",
    "too_few_polygon_vertices",
    "model_wrong_class_candidate",
}


def resolve_debug_category(finding_type: str) -> str:
    """Route a finding type into its debug visualization subfolder."""
    if finding_type == "possible_class_inconsistency":
        return "cross_class_inconsistency"
    if finding_type in {
        "isolated_object_candidate",
        "small_visual_subgroup",
        "embedding_neighborhood_disagreement",
        "context_dominated_cluster",
        "class_visual_outlier_candidate",
    }:
        return "visual_outliers"
    if finding_type in {
        "duplicate_annotation_record",
        "duplicate_or_nested_box_candidate",
        "unexpected_box_overlap",
        "high_overlap_same_class_bboxes",
        "high_overlap_cross_class_bboxes",
    }:
        return "duplicate_and_overlap_boxes"
    if finding_type in {
        "bbox_out_of_bounds",
        "border_clipped_bbox",
        "extreme_aspect_ratio",
        "tiny_object_candidate",
        "huge_object_candidate",
        "invalid_bbox_order",
        "zero_area_bbox",
        "non_finite_coordinate",
        "invalid_polygon_topology",
        "self_intersecting_polygon",
        "too_few_polygon_vertices",
        "low_compactness_polygon",
        "high_mask_overlap",
    }:
        return "geometry_anomalies"
    if finding_type.startswith("model_"):
        return "model_disagreements"
    if finding_type in {"annotation_without_objects", "image_without_annotation"}:
        return "empty_annotations"
    if finding_type in {
        "exact_duplicate_group",
        "exact_duplicate_image",
        "near_duplicate_group",
        "near_duplicate_phash",
        "near_duplicate_embedding",
        "burst_frame_sequence",
        "cross_split_leakage_exact",
        "cross_split_leakage_near",
    }:
        return "near_duplicates"
    return "other_findings"


def _ascii_safe(text: str) -> str:
    return text.encode("ascii", errors="replace").decode("ascii")


def _safe_filename_stem(rel_path: str) -> str:
    stem = Path(rel_path).with_suffix("").as_posix().replace("/", "__")
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", stem).strip("._-")
    return (cleaned or "image")[:80]


def _clamp_box(box: list[float], w: int, h: int) -> tuple[float, float, float, float] | None:
    if len(box) != 4 or not all(math.isfinite(float(v)) for v in box):
        return None
    x1 = max(0.0, min(float(w - 1), float(box[0])))
    y1 = max(0.0, min(float(h - 1), float(box[1])))
    x2 = max(0.0, min(float(w - 1), float(box[2])))
    y2 = max(0.0, min(float(h - 1), float(box[3])))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, max(x1 + 1.0, x2), max(y1 + 1.0, y2)


def _draw_tagged_box(
    draw: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    label: str,
    color: tuple[int, int, int],
    *,
    width: int,
    img_w: int,
    img_h: int,
    draw_halo_if_tiny: bool = False,
) -> None:
    x1, y1, x2, y2 = box
    if draw_halo_if_tiny and ((x2 - x1) < 36.0 or (y2 - y1) < 36.0):
        hx1 = max(0.0, x1 - 6.0)
        hy1 = max(0.0, y1 - 6.0)
        hx2 = min(float(img_w - 1), x2 + 6.0)
        hy2 = min(float(img_h - 1), y2 + 6.0)
        draw.rectangle([hx1, hy1, hx2, hy2], outline=(250, 204, 21), width=2)

    draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
    tag = _ascii_safe(label)[:28]
    if not tag:
        return
    tag_w = min(img_w - 2, max(28, len(tag) * 6 + 8))
    tag_h = 15
    tx1 = max(0.0, min(float(img_w - tag_w - 1), x1))
    ty1 = y1 - tag_h - 1 if (y1 - tag_h - 1) >= 0 else min(float(img_h - tag_h - 1), y2 + 1)
    draw.rectangle([tx1, ty1, tx1 + tag_w, ty1 + tag_h], fill=color)
    draw.text((tx1 + 4, ty1 + 2), tag, fill=(255, 255, 255))


def _render_single_debug_image(
    img: ImageRecord,
    category: str,
    cat_findings: list[FindingRecord],
    out_path: Path,
    *,
    max_dim: int,
) -> None:
    with open(img.absolute_path, "rb") as fh:
        with Image.open(fh) as src:
            rgb = ImageOps.exif_transpose(src).convert("RGB")

    orig_w, orig_h = rgb.size
    if orig_w <= 0 or orig_h <= 0:
        return

    scale = min(1.0, float(max_dim) / float(max(orig_w, orig_h)))
    sw = max(1, int(round(orig_w * scale)))
    sh = max(1, int(round(orig_h * scale)))
    canvas_img = rgb.resize((sw, sh), Image.Resampling.BILINEAR) if scale < 1.0 else rgb.copy()
    draw = ImageDraw.Draw(canvas_img)

    # Identify flagged object IDs and per-object primary finding
    flagged_by_obj: dict[str, FindingRecord] = {}
    pred_boxes: list[tuple[list[float], str, FindingRecord]] = []
    for f in cat_findings:
        if f.object_id:
            prev = flagged_by_obj.get(f.object_id)
            if prev is None or _SEVERITY_RANK.get(f.severity.value, 9) < _SEVERITY_RANK.get(prev.severity.value, 9):
                flagged_by_obj[f.object_id] = f
        pbox = (f.evidence or {}).get("pred_bbox")
        if isinstance(pbox, list) and len(pbox) == 4:
            pcls = str((f.evidence or {}).get("pred_class") or f.class_name or "pred")
            pred_boxes.append((pbox, pcls, f))

    obj_by_id = {obj.object_id: obj for obj in img.annotations}

    # 1. Draw unflagged context annotations in muted green
    for obj in img.annotations:
        if obj.object_id in flagged_by_obj:
            continue
        if obj.polygon and len(obj.polygon) >= 3:
            pts = [(float(p[0]) * scale, float(p[1]) * scale) for p in obj.polygon if len(p) >= 2]
            if len(pts) >= 3:
                draw.polygon(pts, outline=(34, 197, 94), width=1)
        if obj.bbox_xyxy and len(obj.bbox_xyxy) == 4:
            scaled_box = [float(v) * scale for v in obj.bbox_xyxy]
            clamped = _clamp_box(scaled_box, sw, sh)
            if clamped is not None:
                draw.rectangle(list(clamped), outline=(34, 197, 94), width=1)

    # 2. Draw flagged GT objects in high-contrast red/amber + collect zoomed inset candidates
    zoom_items: list[tuple[int, ObjectAnnotationRecord, tuple[int, int, int], FindingRecord]] = []
    for idx, (oid, f) in enumerate(flagged_by_obj.items(), start=1):
        flagged_obj = obj_by_id.get(oid)
        color = (239, 68, 68) if f.type in _HIGH_CONTRAST_RED_TYPES else (245, 158, 11)
        if flagged_obj is not None:
            if flagged_obj.polygon and len(flagged_obj.polygon) >= 3:
                pts = [(float(p[0]) * scale, float(p[1]) * scale) for p in flagged_obj.polygon if len(p) >= 2]
                if len(pts) >= 3:
                    draw.polygon(pts, outline=color, width=2)
            box_raw = flagged_obj.bbox_xyxy
            cls_lbl = flagged_obj.class_name
        else:
            box_raw = (f.evidence or {}).get("bbox_xyxy") or (f.evidence or {}).get("gt_bbox")
            cls_lbl = f.class_name or "obj"

        if isinstance(box_raw, list) and len(box_raw) == 4:
            clamped = _clamp_box([float(v) * scale for v in box_raw], sw, sh)
            if clamped is not None:
                _draw_tagged_box(
                    draw,
                    clamped,
                    f"#{idx} {cls_lbl}",
                    color,
                    width=3,
                    img_w=sw,
                    img_h=sh,
                    draw_halo_if_tiny=True,
                )
        if flagged_obj is not None and flagged_obj.bbox_xyxy and len(zoom_items) < 6:
            zoom_items.append((idx, flagged_obj, color, f))

    # 3. Draw model predicted boxes (Module L) in magenta
    for idx, (pbox, pcls, _f) in enumerate(pred_boxes, start=1):
        clamped = _clamp_box([float(v) * scale for v in pbox], sw, sh)
        if clamped is not None:
            _draw_tagged_box(
                draw,
                clamped,
                f"PRED#{idx} {pcls}",
                (232, 121, 249),
                width=3,
                img_w=sw,
                img_h=sh,
                draw_halo_if_tiny=True,
            )

    # 4. Compose final debug canvas: top header (28px) + annotated image + optional bottom zoom strip (114px)
    header_h = 28
    strip_h = 114 if zoom_items else 0
    total_w = max(sw, 640 if zoom_items else sw)
    final_img = Image.new("RGB", (total_w, header_h + sh + strip_h), (15, 23, 42))
    final_draw = ImageDraw.Draw(final_img)

    header_txt = _ascii_safe(
        f"{img.relative_path} | {category} | flagged={len(cat_findings)} | objs={len(img.annotations)}"
    )
    final_draw.text((10, 8), header_txt[:140], fill=(248, 250, 252))
    final_img.paste(canvas_img, (0, header_h))

    if zoom_items:
        strip_y = header_h + sh
        tile_sz = 84
        pad_x = 10
        for z_pos, (idx, obj, color, _f) in enumerate(zoom_items):
            assert obj.bbox_xyxy is not None
            bx1, by1, bx2, by2 = [float(v) for v in obj.bbox_xyxy[:4]]
            bw = max(1.0, bx2 - bx1)
            bh = max(1.0, by2 - by1)
            pad_px_x = bw * 0.20
            pad_px_y = bh * 0.20
            cx1 = max(0, int(math.floor(bx1 - pad_px_x)))
            cy1 = max(0, int(math.floor(by1 - pad_px_y)))
            cx2 = min(orig_w, int(math.ceil(bx2 + pad_px_x)))
            cy2 = min(orig_h, int(math.ceil(by2 + pad_px_y)))
            if cx2 <= cx1 or cy2 <= cy1:
                continue
            crop = rgb.crop((cx1, cy1, cx2, cy2))
            cw, ch = crop.size
            c_scale = min(float(tile_sz) / float(max(cw, 1)), float(tile_sz) / float(max(ch, 1)))
            nw = max(1, int(round(cw * c_scale)))
            nh = max(1, int(round(ch * c_scale)))
            resized_crop = crop.resize((nw, nh), Image.Resampling.BICUBIC)
            tile_x = pad_x + z_pos * (tile_sz + 14)
            if tile_x + tile_sz > total_w:
                break
            final_img.paste(resized_crop, (tile_x, strip_y + 6))
            # Draw tight GT bbox inside zoomed inset tile
            ibx1 = tile_x + (bx1 - cx1) * c_scale
            iby1 = strip_y + 6 + (by1 - cy1) * c_scale
            ibx2 = tile_x + (bx2 - cx1) * c_scale
            iby2 = strip_y + 6 + (by2 - cy1) * c_scale
            final_draw.rectangle([ibx1, iby1, ibx2, iby2], outline=color, width=2)
            caption = _ascii_safe(f"#{idx} {obj.class_name} {int(round(bw))}x{int(round(bh))}")[:16]
            final_draw.text((tile_x, strip_y + 6 + tile_sz + 4), caption, fill=(226, 232, 240))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    final_img.save(out_path, format="JPEG", quality=88)


def _write_readme_txt(debug_root: Path) -> None:
    text = (
        "DIQP Debug Visuals Legend (Read-Only Analysis Outputs)\n"
        "=====================================================\n"
        "Thu muc nay chua anh da ve san BBox/Polygon bat thuong de AI Engineer mo xem nhanh.\n"
        "Dataset goc KHONG bi thay doi.\n\n"
        "Quy uoc mau khung (Color Legend):\n"
        "- Khung XANH LA (Green, net manh): Ground Truth binh thuong / ngu canh trong anh.\n"
        "- Khung DO (Red, net dam): BBox/Polygon nghi nham class (cross-class), trung box, hoac loi hinh hoc.\n"
        "- Khung VANG CAM (Amber, net dam): Visual outlier / bat thuong ty le / box nho can xem lai.\n"
        "- Vien VANG SANG ngoai (Yellow halo): Danh dau cac box kich thuoc nho (<36px) de de nhin.\n"
        "- Khung TIM HONG (Magenta, PRED#...): Du doan cua mo hinh (Module L) khi bat dong voi GT.\n"
        "- Dai phong to duoi cung (Zoomed Inset Strip): Phong to toi da 6 BBox bat thuong (#1..#6) o do phan giai goc.\n"
    )
    (debug_root / "README.txt").write_text(text, encoding="utf-8")


def generate_debug_visualizations(
    run_dir: Path,
    dataset: CanonicalDataset,
    findings: list[FindingRecord],
    config: DiqpConfig,
) -> dict[str, Any]:
    """Render annotated debug images under `run_dir/debug_visuals/<category>/` strictly read-only."""
    pcfg = config.privacy
    if not pcfg.store_debug_visuals or pcfg.max_debug_visuals_per_category <= 0:
        return {
            "enabled": False,
            "root_dir": None,
            "total_images_rendered": 0,
            "by_category": {},
            "by_finding_id": {},
            "by_object_id": {},
            "by_image_id": {},
            "entries": [],
        }

    img_by_id = {img.image_id: img for img in dataset.images if img.readable}
    grouped: dict[tuple[str, str], list[FindingRecord]] = defaultdict(list)
    for f in findings:
        if not f.image_id or f.image_id not in img_by_id:
            continue
        cat = resolve_debug_category(f.type)
        grouped[(cat, f.image_id)].append(f)

    # Group per category and prioritize highest-severity / most-flagged images
    per_cat: dict[str, list[tuple[int, int, str, list[FindingRecord]]]] = defaultdict(list)
    for (cat, iid), flist in grouped.items():
        min_sev = min(_SEVERITY_RANK.get(f.severity.value, 9) for f in flist)
        per_cat[cat].append((min_sev, -len(flist), iid, flist))

    debug_root = run_dir / "debug_visuals"
    debug_root.mkdir(parents=True, exist_ok=True)
    _write_readme_txt(debug_root)

    by_category_counts: dict[str, int] = {}
    by_finding_id: dict[str, str] = {}
    by_object_id: dict[str, str] = {}
    by_object_prio: dict[str, int] = {}
    by_image_id: dict[str, str] = {}
    by_image_prio: dict[str, int] = {}
    entries: list[dict[str, Any]] = []

    prev_trunc = ImageFile.LOAD_TRUNCATED_IMAGES
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    try:
        for cat in sorted(per_cat.keys(), key=lambda c: (_CATEGORY_PRIORITY.get(c, 99), c)):
            items = sorted(per_cat[cat], key=lambda item: (item[0], item[1], item[2]))
            selected = items[: pcfg.max_debug_visuals_per_category]
            cat_prio = _CATEGORY_PRIORITY.get(cat, 99)
            cat_count = 0

            for _sev, _neg_cnt, iid, flist in selected:
                img = img_by_id[iid]
                safe_stem = _safe_filename_stem(img.relative_path)
                out_name = f"{safe_stem}__{iid[:12]}.jpg"
                out_abs = debug_root / cat / out_name
                rel_from_report = f"../debug_visuals/{cat}/{out_name}"
                try:
                    _render_single_debug_image(
                        img,
                        cat,
                        flist,
                        out_abs,
                        max_dim=pcfg.debug_visual_max_dim,
                    )
                except Exception:
                    continue

                cat_count += 1
                if iid not in by_image_id or cat_prio < by_image_prio.get(iid, 999):
                    by_image_id[iid] = rel_from_report
                    by_image_prio[iid] = cat_prio

                for f in flist:
                    by_finding_id[f.finding_id] = rel_from_report
                    if f.object_id and (
                        f.object_id not in by_object_id or cat_prio < by_object_prio.get(f.object_id, 999)
                    ):
                        by_object_id[f.object_id] = rel_from_report
                        by_object_prio[f.object_id] = cat_prio

                ftypes = sorted({f.type for f in flist})
                classes = sorted({f.class_name for f in flist if f.class_name})
                oids = sorted({f.object_id for f in flist if f.object_id})
                max_sev_item = min(flist, key=lambda item: _SEVERITY_RANK.get(item.severity.value, 9))
                entries.append(
                    {
                        "category": cat,
                        "debug_file_rel": f"{cat}/{out_name}",
                        "debug_file_report_rel": rel_from_report,
                        "debug_file_abs": str(out_abs.resolve()),
                        "image_id": iid,
                        "image_relative_path": img.relative_path,
                        "image_absolute_path": img.absolute_path,
                        "source_file": img.annotation_file or "",
                        "source_group": img.source_group,
                        "flagged_count": len(flist),
                        "max_severity": max_sev_item.severity.value,
                        "finding_types": ", ".join(ftypes),
                        "classes": ", ".join(classes),
                        "object_ids": ", ".join(oids[:20]),
                    }
                )
            if cat_count > 0:
                by_category_counts[cat] = cat_count
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = prev_trunc

    index_json_path = debug_root / "index.json"
    index_csv_path = debug_root / "index.csv"
    index_json_path.write_text(
        json.dumps(
            {
                "enabled": True,
                "root_dir": str(debug_root.resolve()),
                "total_images_rendered": len(entries),
                "by_category": by_category_counts,
                "entries": entries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    fieldnames = [
        "category",
        "debug_file_rel",
        "debug_file_abs",
        "image_relative_path",
        "image_absolute_path",
        "source_file",
        "source_group",
        "flagged_count",
        "max_severity",
        "finding_types",
        "classes",
        "object_ids",
    ]
    with index_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in entries:
            writer.writerow({k: row[k] for k in fieldnames})

    return {
        "enabled": True,
        "root_dir": str(debug_root.resolve()),
        "total_images_rendered": len(entries),
        "by_category": by_category_counts,
        "by_finding_id": by_finding_id,
        "by_object_id": by_object_id,
        "by_image_id": by_image_id,
        "index_json": str(index_json_path.resolve()),
        "index_csv": str(index_csv_path.resolve()),
        "entries": entries,
    }


def _finding_sort_key(f: FindingRecord) -> tuple[int, int, str]:
    try:
        prio_idx = _FINDING_PRIORITY.index(f.type)
    except ValueError:
        prio_idx = len(_FINDING_PRIORITY)
    return (prio_idx, _SEVERITY_RANK.get(f.severity.value, 9), f.finding_id)


def build_crop_thumbnail_details(
    dataset: CanonicalDataset,
    findings: list[FindingRecord],
    crop_thumbnails: dict[str, str],
    debug_visuals: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build enriched metadata rows for candidate BBox crops so reports expose exact image paths & debug visuals."""
    if not crop_thumbnails:
        return []

    obj_lookup: dict[str, tuple[ImageRecord, ObjectAnnotationRecord]] = {}
    for img in dataset.images:
        for obj in img.annotations:
            obj_lookup[obj.object_id] = (img, obj)

    findings_by_obj: dict[str, list[FindingRecord]] = defaultdict(list)
    for f in findings:
        if f.object_id:
            findings_by_obj[f.object_id].append(f)

    dbg_obj_map = (debug_visuals or {}).get("by_object_id", {})
    dbg_img_map = (debug_visuals or {}).get("by_image_id", {})
    dbg_abs_by_rel = {
        str(e.get("debug_file_report_rel")): str(e.get("debug_file_abs"))
        for e in (debug_visuals or {}).get("entries", [])
    }

    details: list[dict[str, Any]] = []
    for oid, crop_rel in crop_thumbnails.items():
        if oid not in obj_lookup:
            continue
        img, obj = obj_lookup[oid]
        obj_findings = sorted(findings_by_obj.get(oid, []), key=_finding_sort_key)
        primary = obj_findings[0] if obj_findings else None
        ftypes = list(dict.fromkeys(f.type for f in obj_findings))
        nearest_other = None
        for f in obj_findings:
            ev = f.evidence or {}
            n_other = ev.get("nearest_other_class_neighbors") or ev.get("cross_class_neighbors")
            if isinstance(n_other, list) and n_other and isinstance(n_other[0], dict):
                nearest_other = n_other[0].get("class_name")
                break
            if ev.get("pred_class"):
                nearest_other = str(ev["pred_class"])
                break

        bbox = [round(float(v), 1) for v in obj.bbox_xyxy] if obj.bbox_xyxy and len(obj.bbox_xyxy) == 4 else None
        bbox_wh = (
            f"{int(round(max(0.0, obj.bbox_xyxy[2] - obj.bbox_xyxy[0])))}x{int(round(max(0.0, obj.bbox_xyxy[3] - obj.bbox_xyxy[1])))}"
            if obj.bbox_xyxy and len(obj.bbox_xyxy) == 4
            else "-"
        )
        dbg_rel = dbg_obj_map.get(oid) or dbg_img_map.get(img.image_id)
        dbg_abs = dbg_abs_by_rel.get(dbg_rel) if dbg_rel else None

        details.append(
            {
                "object_id": oid,
                "crop_rel_path": crop_rel,
                "debug_image_rel_path": dbg_rel,
                "debug_image_abs_path": dbg_abs,
                "image_id": img.image_id,
                "image_relative_path": img.relative_path,
                "image_absolute_path": img.absolute_path,
                "source_file": obj.source_file,
                "source_group": img.source_group,
                "class_name": obj.class_name,
                "bbox_xyxy": bbox,
                "bbox_wh": bbox_wh,
                "finding_types": ftypes,
                "primary_finding_type": primary.type if primary else "candidate_crop",
                "severity": primary.severity.value if primary else "info",
                "confidence": primary.confidence if primary else None,
                "nearest_other_class": nearest_other,
                "explanation": primary.explanation if primary else "",
            }
        )

    def _detail_order(row: dict[str, Any]) -> tuple[int, int, str]:
        pt = str(row["primary_finding_type"])
        try:
            idx = _FINDING_PRIORITY.index(pt)
        except ValueError:
            idx = len(_FINDING_PRIORITY)
        return (idx, _SEVERITY_RANK.get(str(row["severity"]), 9), str(row["object_id"]))

    details.sort(key=_detail_order)
    return details
