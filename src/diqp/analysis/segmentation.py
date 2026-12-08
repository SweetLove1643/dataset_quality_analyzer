"""Module H: Instance segmentation geometry, inter-instance relationships, and boundary overlays."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFile

from diqp.analysis.geometry_utils import polygon_area, robust_summary
from diqp.config.models import DiqpConfig
from diqp.core.ids import make_finding_id
from diqp.core.schemas import (
    AnnotationType,
    CanonicalDataset,
    FindingCategory,
    FindingRecord,
    InfoCategory,
    ObjectAnnotationRecord,
    Severity,
)


def _poly_perimeter(points: list[list[float]]) -> float:
    n = len(points)
    if n < 2:
        return 0.0
    total = 0.0
    for i in range(n):
        x1, y1 = points[i][0], points[i][1]
        x2, y2 = points[(i + 1) % n][0], points[(i + 1) % n][1]
        total += math.hypot(x2 - x1, y2 - y1)
    return total


def _to_shapely_geom(obj: ObjectAnnotationRecord) -> Any | None:
    try:
        from shapely.geometry import MultiPolygon, Polygon
        from shapely.validation import make_valid
    except ImportError:
        return None

    rings = obj.polygons if obj.polygons else ([obj.polygon] if obj.polygon else [])
    polys: list[Polygon] = []
    for ring in rings:
        if len(ring) >= 3:
            p = Polygon([(pt[0], pt[1]) for pt in ring])
            if not p.is_valid:
                p = make_valid(p)
            if p.area > 0:
                if isinstance(p, Polygon):
                    polys.append(p)
                elif isinstance(p, MultiPolygon):
                    polys.extend(list(p.geoms))
    if not polys:
        return None
    if len(polys) == 1:
        return polys[0]
    return MultiPolygon(polys)


def _bbox_iou(a: list[float], b: list[float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = aa + ab - inter
    return inter / union if union > 0.0 else 0.0


def run_segmentation_analysis(
    dataset: CanonicalDataset,
    config: DiqpConfig,
) -> tuple[dict[str, Any], list[FindingRecord], set[str]]:
    """Run Module H instance segmentation quality checks when polygons/masks exist."""
    scfg = config.analysis.segmentation_config
    seg_instances: list[tuple[Any, ObjectAnnotationRecord]] = [
        (img, obj)
        for img in dataset.images
        for obj in img.annotations
        if obj.annotation_type in {AnnotationType.polygon, AnnotationType.mask}
    ]

    if not seg_instances:
        return {
            "applicable": False,
            "total_instances": 0,
            "polygon_instances": 0,
            "mask_instances": 0,
            "candidate_counts": {},
            "note": "No polygon or mask annotations present (detection-only dataset).",
        }, [], set()

    areas: list[float] = []
    rel_areas: list[float] = []
    perimeters: list[float] = []
    compactness_vals: list[float] = []
    vertex_counts: list[float] = []

    candidates: dict[str, list[tuple[float, FindingRecord]]] = defaultdict(list)
    flagged_image_ids: set[str] = set()

    def _push(ftype: str, score: float, rec: FindingRecord) -> None:
        candidates[ftype].append((score, rec))
        if rec.image_id:
            flagged_image_ids.add(rec.image_id)

    polygon_cnt = 0
    mask_cnt = 0

    for img, obj in seg_instances:
        if obj.annotation_type == AnnotationType.mask:
            mask_cnt += 1
            rle_area = obj.attributes.get("rle_area")
            if isinstance(rle_area, (int, float)) and rle_area > 0:
                areas.append(float(rle_area))
                if img.width and img.height:
                    rel_areas.append(float(rle_area) / float(img.width * img.height))
            continue

        polygon_cnt += 1
        if not obj.polygon or len(obj.polygon) < 3:
            continue

        img_area = float(img.width * img.height) if (img.width and img.height) else None
        geom = _to_shapely_geom(obj)
        if geom is not None:
            area = float(geom.area)
            perim = float(geom.length)
            components = len(obj.polygons) if (obj.polygons and len(obj.polygons) > 1) else (
                len(geom.geoms) if hasattr(geom, "geoms") else 1
            )
            simplified = geom.simplify(scfg.simplify_tolerance_px, preserve_topology=True)
            simp_diff = abs(area - float(simplified.area)) / max(area, 1e-9) if area > 0 else 0.0
            geom_bounds = list(geom.bounds)
        else:
            area = polygon_area(obj.polygon)
            perim = _poly_perimeter(obj.polygon)
            components = len(obj.polygons) if obj.polygons else 1
            simp_diff = 0.0
            xs = [p[0] for p in obj.polygon]
            ys = [p[1] for p in obj.polygon]
            geom_bounds = [min(xs), min(ys), max(xs), max(ys)]

        if area <= 0.0 or perim <= 0.0:
            continue

        compactness = min(1.0, (4.0 * math.pi * area) / (perim * perim))
        rel_area = (area / img_area) if img_area else None

        areas.append(area)
        perimeters.append(perim)
        compactness_vals.append(compactness)
        vertex_counts.append(float(len(obj.polygon)))
        if rel_area is not None:
            rel_areas.append(rel_area)

        if components > 1:
            _push(
                "fragmented_mask_candidate",
                float(components),
                FindingRecord(
                    finding_id=make_finding_id("fragmented_mask_candidate", img.image_id, obj.object_id, obj.source_file, obj.source_line),
                    category=FindingCategory.annotation,
                    info_category=InfoCategory.heuristic_review_candidate,
                    type="fragmented_mask_candidate",
                    severity=Severity.low,
                    confidence=0.80,
                    image_id=img.image_id,
                    image_path=img.relative_path,
                    object_id=obj.object_id,
                    class_name=obj.class_name,
                    source_file=obj.source_file,
                    source_line=obj.source_line,
                    evidence={"method": "polygon_connected_components", "component_count": components},
                    explanation=f"Instance '{obj.class_name}' consists of {components} disconnected polygon components.",
                    limitations="Occluded objects (e.g., behind a pole) can legitimately split into disconnected parts.",
                    recommended_action="Confirm whether split components belong to one occluded instance or separate objects.",
                ),
            )

        if compactness < scfg.thin_compactness_max:
            _push(
                "thin_mask_candidate",
                scfg.thin_compactness_max - compactness,
                FindingRecord(
                    finding_id=make_finding_id("thin_mask_candidate", img.image_id, obj.object_id, obj.source_file, obj.source_line),
                    category=FindingCategory.annotation,
                    info_category=InfoCategory.heuristic_review_candidate,
                    type="thin_mask_candidate",
                    severity=Severity.low,
                    confidence=0.70,
                    image_id=img.image_id,
                    image_path=img.relative_path,
                    object_id=obj.object_id,
                    class_name=obj.class_name,
                    source_file=obj.source_file,
                    source_line=obj.source_line,
                    evidence={
                        "method": "isoperimetric_compactness",
                        "compactness": round(compactness, 4),
                        "threshold": scfg.thin_compactness_max,
                    },
                    explanation=f"Polygon has very low compactness ({compactness:.3f} < {scfg.thin_compactness_max}), indicating a thin/elongated shape.",
                    limitations="Poles, wires, or narrow parts are naturally low-compactness.",
                    recommended_action="Inspect contour overlay to confirm boundary precision.",
                ),
            )

        if rel_area is not None and rel_area < 0.0005:
            _push(
                "tiny_mask_candidate",
                0.0005 / max(rel_area, 1e-9),
                FindingRecord(
                    finding_id=make_finding_id("tiny_mask_candidate", img.image_id, obj.object_id, obj.source_file, obj.source_line),
                    category=FindingCategory.annotation,
                    info_category=InfoCategory.heuristic_review_candidate,
                    type="tiny_mask_candidate",
                    severity=Severity.low,
                    confidence=0.75,
                    image_id=img.image_id,
                    image_path=img.relative_path,
                    object_id=obj.object_id,
                    class_name=obj.class_name,
                    source_file=obj.source_file,
                    source_line=obj.source_line,
                    evidence={"method": "polygon_relative_area", "relative_area": round(rel_area, 6), "area_px2": round(area, 2)},
                    explanation=f"Polygon covers only {rel_area * 100:.4f}% of the image ({area:.1f} px^2).",
                    limitations="Small valid objects exist in wide scenes.",
                    recommended_action="Check if tiny mask is an accidental click artifact or valid small instance.",
                ),
            )

        if simp_diff > scfg.simplify_area_diff_max:
            _push(
                "simplification_sensitive_polygon",
                simp_diff,
                FindingRecord(
                    finding_id=make_finding_id("simplification_sensitive_polygon", img.image_id, obj.object_id, obj.source_file, obj.source_line),
                    category=FindingCategory.annotation,
                    info_category=InfoCategory.heuristic_review_candidate,
                    type="simplification_sensitive_polygon",
                    severity=Severity.low,
                    confidence=0.70,
                    image_id=img.image_id,
                    image_path=img.relative_path,
                    object_id=obj.object_id,
                    class_name=obj.class_name,
                    source_file=obj.source_file,
                    source_line=obj.source_line,
                    evidence={
                        "method": "shapely_simplify_sensitivity",
                        "relative_area_change": round(simp_diff, 4),
                        "tolerance_px": scfg.simplify_tolerance_px,
                    },
                    explanation=f"Simplifying polygon by {scfg.simplify_tolerance_px}px shifts area by {simp_diff * 100:.1f}%.",
                    limitations="Very thin or spiky masks are sensitive to simplification tolerance.",
                    recommended_action="Inspect polygon boundary vertices for jaggedness or spikes.",
                ),
            )

        if obj.bbox_xyxy is not None and len(obj.bbox_xyxy) == 4:
            mb_iou = _bbox_iou(obj.bbox_xyxy, geom_bounds)
            if mb_iou < scfg.mask_box_iou_min:
                _push(
                    "mask_box_mismatch_candidate",
                    1.0 - mb_iou,
                    FindingRecord(
                        finding_id=make_finding_id("mask_box_mismatch_candidate", img.image_id, obj.object_id, obj.source_file, obj.source_line),
                        category=FindingCategory.annotation,
                        info_category=InfoCategory.verified_structural_issue,
                        type="mask_box_mismatch_candidate",
                        severity=Severity.medium,
                        confidence=0.95,
                        image_id=img.image_id,
                        image_path=img.relative_path,
                        object_id=obj.object_id,
                        class_name=obj.class_name,
                        source_file=obj.source_file,
                        source_line=obj.source_line,
                        evidence={
                            "method": "mask_bounds_vs_bbox_iou",
                            "iou": round(mb_iou, 4),
                            "threshold": scfg.mask_box_iou_min,
                        },
                        explanation=f"Declared bbox disagrees with polygon bounding envelope (IoU={mb_iou:.3f}).",
                        limitations="None.",
                        recommended_action="Check if bbox and polygon were edited independently.",
                    ),
                )

    # Inter-instance mask relationships per image
    for img in dataset.images:
        poly_objs = [
            o for o in img.annotations if o.annotation_type == AnnotationType.polygon and o.polygon and len(o.polygon) >= 3
        ]
        if len(poly_objs) < 2:
            continue
        raw_geoms = [(o, _to_shapely_geom(o)) for o in poly_objs]
        geoms: list[tuple[ObjectAnnotationRecord, Any]] = [
            (o, g) for o, g in raw_geoms if g is not None and g.area > 0
        ]
        for i in range(len(geoms)):
            oa, ga = geoms[i]
            for j in range(i + 1, len(geoms)):
                ob, gb = geoms[j]
                if not ga.intersects(gb):
                    continue
                inter_area = float(ga.intersection(gb).area)
                union_area = float(ga.union(gb).area)
                iou = inter_area / union_area if union_area > 0 else 0.0
                cont = inter_area / min(float(ga.area), float(gb.area))
                same_cls = oa.class_name == ob.class_name

                if iou >= scfg.duplicate_mask_iou_threshold:
                    _push(
                        "duplicate_mask_candidate",
                        iou,
                        FindingRecord(
                            finding_id=make_finding_id("duplicate_mask_candidate", img.image_id, oa.object_id, oa.source_file, oa.source_line, detail_key=ob.object_id),
                            category=FindingCategory.annotation,
                            info_category=InfoCategory.heuristic_review_candidate,
                            type="duplicate_mask_candidate",
                            severity=Severity.medium,
                            confidence=0.90,
                            image_id=img.image_id,
                            image_path=img.relative_path,
                            object_id=oa.object_id,
                            class_name=oa.class_name,
                            source_file=oa.source_file,
                            source_line=oa.source_line,
                            evidence={"method": "shapely_mask_iou", "iou": round(iou, 4), "other_object_id": ob.object_id},
                            explanation=f"Two masks share nearly identical area (IoU={iou:.3f}).",
                            limitations="None.",
                            recommended_action="Verify whether one mask is a duplicate annotation.",
                        ),
                    )
                elif same_cls and iou >= scfg.overlap_iou_threshold:
                    _push(
                        "same_class_mask_overlap",
                        iou,
                        FindingRecord(
                            finding_id=make_finding_id("same_class_mask_overlap", img.image_id, oa.object_id, oa.source_file, oa.source_line, detail_key=ob.object_id),
                            category=FindingCategory.annotation,
                            info_category=InfoCategory.heuristic_review_candidate,
                            type="same_class_mask_overlap",
                            severity=Severity.low,
                            confidence=0.80,
                            image_id=img.image_id,
                            image_path=img.relative_path,
                            object_id=oa.object_id,
                            class_name=oa.class_name,
                            source_file=oa.source_file,
                            source_line=oa.source_line,
                            evidence={"method": "shapely_mask_iou", "iou": round(iou, 4), "other_object_id": ob.object_id},
                            explanation=f"Same-class '{oa.class_name}' masks overlap with IoU={iou:.3f}.",
                            limitations="Instance masks should typically be mutually exclusive in 2D image space.",
                            recommended_action="Inspect overlay to see if instances were accidentally overlapped.",
                        ),
                    )
                elif (not same_cls) and iou >= scfg.overlap_iou_threshold:
                    _push(
                        "cross_class_mask_overlap",
                        iou,
                        FindingRecord(
                            finding_id=make_finding_id("cross_class_mask_overlap", img.image_id, oa.object_id, oa.source_file, oa.source_line, detail_key=ob.object_id),
                            category=FindingCategory.annotation,
                            info_category=InfoCategory.heuristic_review_candidate,
                            type="cross_class_mask_overlap",
                            severity=Severity.low,
                            confidence=0.75,
                            image_id=img.image_id,
                            image_path=img.relative_path,
                            object_id=oa.object_id,
                            class_name=f"{oa.class_name} / {ob.class_name}",
                            source_file=oa.source_file,
                            source_line=oa.source_line,
                            evidence={"method": "shapely_mask_iou", "iou": round(iou, 4), "other_object_id": ob.object_id},
                            explanation=f"Cross-class masks '{oa.class_name}' and '{ob.class_name}' overlap with IoU={iou:.3f}.",
                            limitations="May be intentional if policy allows overlapping layers.",
                            recommended_action="Check annotation layering policy.",
                        ),
                    )
                elif cont >= scfg.containment_threshold:
                    _push(
                        "implausible_mask_containment",
                        cont,
                        FindingRecord(
                            finding_id=make_finding_id("implausible_mask_containment", img.image_id, oa.object_id, oa.source_file, oa.source_line, detail_key=ob.object_id),
                            category=FindingCategory.annotation,
                            info_category=InfoCategory.heuristic_review_candidate,
                            type="implausible_mask_containment",
                            severity=Severity.low,
                            confidence=0.75,
                            image_id=img.image_id,
                            image_path=img.relative_path,
                            object_id=oa.object_id,
                            class_name=oa.class_name,
                            source_file=oa.source_file,
                            source_line=oa.source_line,
                            evidence={"method": "shapely_mask_containment", "containment": round(cont, 4), "other_object_id": ob.object_id},
                            explanation=f"One mask is {cont * 100:.1f}% contained inside another mask.",
                            limitations="Sub-parts or foreground objects may overlap background objects.",
                            recommended_action="Inspect overlay to verify instance separation.",
                        ),
                    )
                elif same_cls and ga.touches(gb):
                    _push(
                        "same_class_mask_touching",
                        1.0,
                        FindingRecord(
                            finding_id=make_finding_id("same_class_mask_touching", img.image_id, oa.object_id, oa.source_file, oa.source_line, detail_key=ob.object_id),
                            category=FindingCategory.annotation,
                            info_category=InfoCategory.statistical_observation,
                            type="same_class_mask_touching",
                            severity=Severity.info,
                            confidence=0.80,
                            image_id=img.image_id,
                            image_path=img.relative_path,
                            object_id=oa.object_id,
                            class_name=oa.class_name,
                            source_file=oa.source_file,
                            source_line=oa.source_line,
                            evidence={"method": "shapely_touches", "other_object_id": ob.object_id},
                            explanation=f"Adjacent same-class '{oa.class_name}' masks touch at boundary.",
                            limitations="Touching instances are common in crowds; verify separation consistency.",
                            recommended_action="Spot-check whether touching instances are properly separated.",
                        ),
                    )

    emitted: list[FindingRecord] = []
    candidate_counts: dict[str, int] = {}
    cap = scfg.max_findings_per_type
    for ftype, items in sorted(candidates.items()):
        candidate_counts[ftype] = len(items)
        items.sort(key=lambda pair: (-pair[0], pair[1].finding_id))
        emitted.extend(rec for _, rec in items[:cap])

    summary = {
        "applicable": True,
        "total_instances": len(seg_instances),
        "polygon_instances": polygon_cnt,
        "mask_instances": mask_cnt,
        "mask_area_summary": robust_summary(areas),
        "mask_relative_area_summary": robust_summary(rel_areas),
        "perimeter_summary": robust_summary(perimeters),
        "compactness_summary": robust_summary(compactness_vals),
        "vertex_count_summary": robust_summary(vertex_counts),
        "candidate_counts": candidate_counts,
    }
    return summary, emitted, flagged_image_ids


def generate_segmentation_overlays(
    run_dir: Path,
    dataset: CanonicalDataset,
    target_image_ids: set[str],
    config: DiqpConfig,
) -> dict[str, str]:
    """Render boundary review overlays into `run_dir/overlays/` for polygon-annotated images."""
    scfg = config.analysis.segmentation_config
    if not scfg.generate_overlays or scfg.max_overlays <= 0:
        return {}

    poly_images = [
        img
        for img in dataset.images
        if img.readable and any(o.annotation_type == AnnotationType.polygon and o.polygon for o in img.annotations)
    ]
    if not poly_images:
        return {}

    ordered = sorted(
        poly_images,
        key=lambda im: (0 if im.image_id in target_image_ids else 1, im.relative_path),
    )[: scfg.max_overlays]

    overlay_dir = run_dir / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    palette = [
        (37, 99, 235),
        (13, 148, 136),
        (234, 88, 12),
        (220, 38, 38),
        (124, 58, 237),
        (202, 138, 4),
    ]
    created: dict[str, str] = {}
    prev_trunc = ImageFile.LOAD_TRUNCATED_IMAGES
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    try:
        for img in ordered:
            try:
                with open(img.absolute_path, "rb") as fh:
                    with Image.open(fh) as src_im:
                        base = src_im.convert("RGBA")
                orig_w, orig_h = base.size
                scale = min(1.0, 800.0 / max(orig_w, orig_h, 1))
                if scale < 1.0:
                    base = base.resize(
                        (max(1, int(orig_w * scale)), max(1, int(orig_h * scale))),
                        Image.Resampling.LANCZOS,
                    )
                overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
                draw = ImageDraw.Draw(overlay, "RGBA")

                for obj in img.annotations:
                    cid = obj.class_id if obj.class_id is not None else 0
                    rgb = palette[cid % len(palette)]
                    if obj.polygon and len(obj.polygon) >= 3:
                        pts = [(p[0] * scale, p[1] * scale) for p in obj.polygon]
                        draw.polygon(pts, fill=(rgb[0], rgb[1], rgb[2], 70), outline=(rgb[0], rgb[1], rgb[2], 235))
                    if obj.bbox_xyxy and len(obj.bbox_xyxy) == 4:
                        bx1, by1, bx2, by2 = [v * scale for v in obj.bbox_xyxy]
                        draw.rectangle([bx1, by1, bx2, by2], outline=(255, 255, 255, 210), width=1)
                        draw.text((bx1 + 2, max(0.0, by1 - 12)), f"{obj.class_name}", fill=(255, 255, 255, 255))

                combined = Image.alpha_composite(base, overlay).convert("RGB")
                out_name = f"{img.image_id}.png"
                combined.save(overlay_dir / out_name, format="PNG")
                created[img.image_id] = f"../overlays/{out_name}"
            except Exception:
                continue
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = prev_trunc
    return created
