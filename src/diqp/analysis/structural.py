"""Module A: Deterministic ingestion and structural validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from diqp.adapters.base import normalize_ref_basename
from diqp.analysis.geometry_utils import (
    bbox_metrics,
    is_finite_list,
    polygon_area,
    polygon_is_self_intersecting,
)
from diqp.config.models import DiqpConfig
from diqp.core.ids import make_finding_id
from diqp.core.schemas import (
    AnnotationType,
    CanonicalDataset,
    FindingCategory,
    FindingRecord,
    ImageRecord,
    InfoCategory,
    ObjectAnnotationRecord,
    PairStatus,
    ParseDiagnostic,
    Severity,
)


def _diag_to_category_and_type(diag: ParseDiagnostic) -> tuple[FindingCategory, str, str]:
    code = diag.code
    if code in {"unknown_class", "class_id_out_of_range"}:
        return (
            FindingCategory.structural,
            code,
            "Review class mapping or source annotation label.",
        )
    if code in {"unsupported_shape_type", "non_area_shape_type"}:
        return (
            FindingCategory.annotation,
            code,
            "Verify whether this shape type should be included or filtered in downstream training.",
        )
    if code in {"deleted_object_in_xml"}:
        return (
            FindingCategory.annotation,
            code,
            "Confirm whether <deleted> objects should be excluded before training.",
        )
    if code in {"pycocotools_not_installed"}:
        return (
            FindingCategory.structural,
            code,
            "Install optional 'diqp[coco]' extra to decode compressed RLE masks.",
        )
    return (
        FindingCategory.structural,
        code,
        "Inspect the referenced source file and line/object location.",
    )


def _add_finding(
    findings: list[FindingRecord],
    seen_ids: set[str],
    *,
    category: FindingCategory,
    info_category: InfoCategory,
    finding_type: str,
    severity: Severity,
    confidence: float,
    image_id: str | None,
    image_path: str | None,
    object_id: str | None,
    class_name: str | None,
    source_file: str | None,
    source_line: int | None,
    evidence: dict[str, Any],
    explanation: str,
    limitations: str,
    recommended_action: str,
    detail_key: str = "",
) -> None:
    fid = make_finding_id(
        finding_type, image_id, object_id, source_file, source_line, detail_key=detail_key
    )
    if fid in seen_ids:
        fid = make_finding_id(
            finding_type,
            image_id,
            object_id,
            source_file,
            source_line,
            detail_key=f"{detail_key}_{len(seen_ids)}",
        )
    seen_ids.add(fid)
    findings.append(
        FindingRecord(
            finding_id=fid,
            category=category,
            info_category=info_category,
            type=finding_type,
            severity=severity,
            confidence=confidence,
            image_id=image_id,
            image_path=image_path,
            object_id=object_id,
            class_name=class_name,
            source_file=source_file,
            source_line=source_line,
            evidence=evidence,
            explanation=explanation,
            limitations=limitations,
            recommended_action=recommended_action,
        )
    )


def _check_image_record(
    img: ImageRecord,
    config: DiqpConfig,
    findings: list[FindingRecord],
    seen_ids: set[str],
) -> None:
    tol = config.analysis.boundary_tolerance_px

    if not img.readable:
        is_missing = img.read_error and "does not exist" in img.read_error.lower()
        ftype = "missing_image" if is_missing else "corrupt_image"
        _add_finding(
            findings,
            seen_ids,
            category=FindingCategory.structural,
            info_category=InfoCategory.verified_structural_issue,
            finding_type=ftype,
            severity=Severity.critical,
            confidence=1.0,
            image_id=img.image_id,
            image_path=img.relative_path,
            object_id=None,
            class_name=None,
            source_file=img.annotation_file,
            source_line=None,
            evidence={
                "method": "pillow_strict_decode",
                "read_error": img.read_error,
                "file_size": img.file_size,
            },
            explanation=f"Image '{img.relative_path}' could not be decoded: {img.read_error}",
            limitations="Strict decoding rejects truncated or corrupted byte streams.",
            recommended_action="Inspect the source image file on disk and verify export completeness.",
        )

    if img.pair_status == PairStatus.image_without_annotation:
        _add_finding(
            findings,
            seen_ids,
            category=FindingCategory.structural,
            info_category=InfoCategory.measured_fact,
            finding_type="image_without_annotation",
            severity=Severity.info,
            confidence=1.0,
            image_id=img.image_id,
            image_path=img.relative_path,
            object_id=None,
            class_name=None,
            source_file=None,
            source_line=None,
            evidence={"method": "directory_pairing", "pair_status": img.pair_status.value},
            explanation=(
                f"Image '{img.relative_path}' has no paired annotation file. "
                "This may be a valid intentional negative sample or an omitted annotation."
            ),
            limitations="Cannot distinguish intentional negative images from missing annotations automatically.",
            recommended_action="Confirm whether this image is an intentional negative sample.",
        )

    if img.metadata.get("zero_objects_in_annotation"):
        _add_finding(
            findings,
            seen_ids,
            category=FindingCategory.structural,
            info_category=InfoCategory.measured_fact,
            finding_type="annotation_without_objects",
            severity=Severity.info,
            confidence=1.0,
            image_id=img.image_id,
            image_path=img.relative_path,
            object_id=None,
            class_name=None,
            source_file=img.annotation_file,
            source_line=None,
            evidence={"method": "annotation_object_count", "object_count": 0},
            explanation=(
                f"Annotation '{img.annotation_file}' parsed cleanly with 0 objects "
                "(may be a valid negative sample)."
            ),
            limitations="Zero-object annotations can be intentional negative samples.",
            recommended_action="Verify whether empty annotation is expected for this image.",
        )

    # Check annotation image reference consistency
    ann_ref = img.metadata.get("annotation_image_ref")
    if isinstance(ann_ref, str) and ann_ref.strip():
        actual_name = Path(img.relative_path).name
        ref_name = normalize_ref_basename(ann_ref)
        if ref_name != actual_name:
            case_only = ref_name.casefold() == actual_name.casefold()
            _add_finding(
                findings,
                seen_ids,
                category=FindingCategory.structural,
                info_category=InfoCategory.verified_structural_issue,
                finding_type="annotation_image_reference_mismatch",
                severity=Severity.low if case_only else Severity.medium,
                confidence=1.0,
                image_id=img.image_id,
                image_path=img.relative_path,
                object_id=None,
                class_name=None,
                source_file=img.annotation_file,
                source_line=None,
                evidence={
                    "method": "xml_json_filename_check",
                    "annotation_reference": ann_ref,
                    "actual_filename": actual_name,
                    "case_only_mismatch": case_only,
                },
                explanation=(
                    f"Annotation '{img.annotation_file}' references '{ann_ref}', "
                    f"which disagrees with paired image '{actual_name}'."
                ),
                limitations="Same-directory stem pairing was preserved per Section 20.",
                recommended_action="Check if the image or annotation was renamed after labeling.",
            )

    # Check annotation declared dimensions vs actual image dimensions
    ann_size = img.metadata.get("annotation_size")
    if (
        isinstance(ann_size, dict)
        and img.width is not None
        and img.height is not None
        and ann_size.get("width") is not None
        and ann_size.get("height") is not None
    ):
        aw = int(ann_size["width"])
        ah = int(ann_size["height"])
        if aw != img.width or ah != img.height:
            _add_finding(
                findings,
                seen_ids,
                category=FindingCategory.structural,
                info_category=InfoCategory.verified_structural_issue,
                finding_type="image_dimension_mismatch",
                severity=Severity.high,
                confidence=1.0,
                image_id=img.image_id,
                image_path=img.relative_path,
                object_id=None,
                class_name=None,
                source_file=img.annotation_file,
                source_line=None,
                evidence={
                    "method": "image_header_vs_annotation_size",
                    "actual_size": [img.width, img.height],
                    "annotation_declared_size": [aw, ah],
                },
                explanation=(
                    f"Annotation declares image dimensions {aw}x{ah}, but actual image "
                    f"'{img.relative_path}' is {img.width}x{img.height}."
                ),
                limitations="Coordinates may be misaligned if the image was resized after annotation.",
                recommended_action="Verify whether the image was resized without updating annotation coordinates.",
            )

    # Object-level structural and deterministic geometry checks
    seen_signatures: dict[tuple[Any, ...], str] = {}
    for obj in img.annotations:
        _check_object_record(img, obj, tol, findings, seen_ids, seen_signatures)


def _check_object_record(
    img: ImageRecord,
    obj: ObjectAnnotationRecord,
    tol: float,
    findings: list[FindingRecord],
    seen_ids: set[str],
    seen_signatures: dict[tuple[Any, ...], str],
) -> None:
    if obj.bbox_xyxy is not None:
        if len(obj.bbox_xyxy) != 4 or not is_finite_list(obj.bbox_xyxy):
            _add_finding(
                findings,
                seen_ids,
                category=FindingCategory.structural,
                info_category=InfoCategory.verified_structural_issue,
                finding_type="non_finite_coordinate",
                severity=Severity.critical,
                confidence=1.0,
                image_id=img.image_id,
                image_path=img.relative_path,
                object_id=obj.object_id,
                class_name=obj.class_name,
                source_file=obj.source_file,
                source_line=obj.source_line,
                evidence={"method": "finite_float_check", "bbox_xyxy": obj.bbox_xyxy},
                explanation="Bounding box contains NaN, Inf, or invalid coordinate count.",
                limitations="None; deterministic numeric check.",
                recommended_action="Inspect and fix the invalid coordinate in source annotation.",
            )
            return

        x1, y1, x2, y2 = obj.bbox_xyxy
        w, h, _, _ = bbox_metrics(obj.bbox_xyxy)
        if w <= 0.0 or h <= 0.0:
            _add_finding(
                findings,
                seen_ids,
                category=FindingCategory.annotation,
                info_category=InfoCategory.verified_structural_issue,
                finding_type="non_positive_bbox",
                severity=Severity.high,
                confidence=1.0,
                image_id=img.image_id,
                image_path=img.relative_path,
                object_id=obj.object_id,
                class_name=obj.class_name,
                source_file=obj.source_file,
                source_line=obj.source_line,
                evidence={
                    "method": "bbox_geometry_validator",
                    "width": w,
                    "height": h,
                    "bbox_xyxy": obj.bbox_xyxy,
                },
                explanation=f"Bounding box has non-positive dimensions (width={w:.2f}, height={h:.2f}).",
                limitations="Zero-area or inverted boxes can crash trainers or drop objects.",
                recommended_action="Review source annotation coordinates.",
            )

        if img.width is not None and img.height is not None:
            if (
                x1 < -tol
                or y1 < -tol
                or x2 > float(img.width) + tol
                or y2 > float(img.height) + tol
            ):
                _add_finding(
                    findings,
                    seen_ids,
                    category=FindingCategory.annotation,
                    info_category=InfoCategory.verified_structural_issue,
                    finding_type="bbox_out_of_bounds",
                    severity=Severity.medium,
                    confidence=1.0,
                    image_id=img.image_id,
                    image_path=img.relative_path,
                    object_id=obj.object_id,
                    class_name=obj.class_name,
                    source_file=obj.source_file,
                    source_line=obj.source_line,
                    evidence={
                        "method": "bbox_geometry_validator",
                        "bbox_xyxy": obj.bbox_xyxy,
                        "image_size": [img.width, img.height],
                        "tolerance_px": tol,
                    },
                    explanation=(
                        f"Bounding box {[round(v, 2) for v in obj.bbox_xyxy]} extends beyond "
                        f"image boundary ({img.width}x{img.height})."
                    ),
                    limitations="Sub-pixel rounding may occasionally push edge boxes slightly past bounds.",
                    recommended_action="Review whether coordinates were exported in wrong scale or clipped.",
                )

    # Check normalized coordinates if image was unreadable and bbox_xyxy couldn't be computed
    norm_xywh = obj.attributes.get("normalized_xywh")
    if obj.bbox_xyxy is None and isinstance(norm_xywh, list) and len(norm_xywh) == 4:
        if not is_finite_list(norm_xywh):
            _add_finding(
                findings,
                seen_ids,
                category=FindingCategory.structural,
                info_category=InfoCategory.verified_structural_issue,
                finding_type="non_finite_coordinate",
                severity=Severity.critical,
                confidence=1.0,
                image_id=img.image_id,
                image_path=img.relative_path,
                object_id=obj.object_id,
                class_name=obj.class_name,
                source_file=obj.source_file,
                source_line=obj.source_line,
                evidence={"method": "finite_float_check", "normalized_xywh": norm_xywh},
                explanation="Normalized YOLO box contains NaN or Inf.",
                limitations="None.",
                recommended_action="Inspect source YOLO .txt row.",
            )
        else:
            xc, yc, bw, bh = norm_xywh
            if bw <= 0.0 or bh <= 0.0:
                _add_finding(
                    findings,
                    seen_ids,
                    category=FindingCategory.annotation,
                    info_category=InfoCategory.verified_structural_issue,
                    finding_type="non_positive_bbox",
                    severity=Severity.high,
                    confidence=1.0,
                    image_id=img.image_id,
                    image_path=img.relative_path,
                    object_id=obj.object_id,
                    class_name=obj.class_name,
                    source_file=obj.source_file,
                    source_line=obj.source_line,
                    evidence={"method": "normalized_bbox_check", "normalized_xywh": norm_xywh},
                    explanation="Normalized YOLO box has non-positive width or height.",
                    limitations="None.",
                    recommended_action="Inspect source YOLO .txt row.",
                )
            if (xc - bw / 2.0) < 0.0 or (yc - bh / 2.0) < 0.0 or (xc + bw / 2.0) > 1.0 or (yc + bh / 2.0) > 1.0:
                _add_finding(
                    findings,
                    seen_ids,
                    category=FindingCategory.annotation,
                    info_category=InfoCategory.verified_structural_issue,
                    finding_type="bbox_out_of_bounds",
                    severity=Severity.medium,
                    confidence=1.0,
                    image_id=img.image_id,
                    image_path=img.relative_path,
                    object_id=obj.object_id,
                    class_name=obj.class_name,
                    source_file=obj.source_file,
                    source_line=obj.source_line,
                    evidence={"method": "normalized_bbox_check", "normalized_xywh": norm_xywh},
                    explanation="Normalized YOLO box extends outside [0, 1] image bounds.",
                    limitations="None.",
                    recommended_action="Inspect source YOLO .txt row.",
                )

    # Polygon checks
    if obj.polygon is not None:
        flat_vals = [c for pt in obj.polygon for c in pt]
        if not is_finite_list(flat_vals):
            _add_finding(
                findings,
                seen_ids,
                category=FindingCategory.structural,
                info_category=InfoCategory.verified_structural_issue,
                finding_type="non_finite_coordinate",
                severity=Severity.critical,
                confidence=1.0,
                image_id=img.image_id,
                image_path=img.relative_path,
                object_id=obj.object_id,
                class_name=obj.class_name,
                source_file=obj.source_file,
                source_line=obj.source_line,
                evidence={"method": "finite_float_check", "vertex_count": len(obj.polygon)},
                explanation="Polygon contains NaN or Inf coordinates.",
                limitations="None.",
                recommended_action="Inspect source polygon vertices.",
            )
            return

        # Unique point check (excluding repeated closing point)
        unique_pts = {(round(p[0], 6), round(p[1], 6)) for p in obj.polygon if len(p) >= 2}
        if len(obj.polygon) < 3 or len(unique_pts) < 3:
            _add_finding(
                findings,
                seen_ids,
                category=FindingCategory.annotation,
                info_category=InfoCategory.verified_structural_issue,
                finding_type="polygon_too_few_points",
                severity=Severity.high,
                confidence=1.0,
                image_id=img.image_id,
                image_path=img.relative_path,
                object_id=obj.object_id,
                class_name=obj.class_name,
                source_file=obj.source_file,
                source_line=obj.source_line,
                evidence={
                    "method": "polygon_vertex_check",
                    "point_count": len(obj.polygon),
                    "unique_point_count": len(unique_pts),
                },
                explanation=f"Polygon has fewer than 3 distinct vertices ({len(unique_pts)} unique).",
                limitations="A closed area polygon requires at least 3 distinct points.",
                recommended_action="Review source polygon annotation.",
            )
        else:
            area = polygon_area(obj.polygon)
            if area <= 1e-6:
                _add_finding(
                    findings,
                    seen_ids,
                    category=FindingCategory.annotation,
                    info_category=InfoCategory.verified_structural_issue,
                    finding_type="polygon_zero_area",
                    severity=Severity.high,
                    confidence=1.0,
                    image_id=img.image_id,
                    image_path=img.relative_path,
                    object_id=obj.object_id,
                    class_name=obj.class_name,
                    source_file=obj.source_file,
                    source_line=obj.source_line,
                    evidence={"method": "shoelace_area", "measured_value": area},
                    explanation=f"Polygon has zero or degenerate area ({area:.6f} px^2).",
                    limitations="Collinear vertices yield zero area.",
                    recommended_action="Review source polygon vertices.",
                )

            self_x, method = polygon_is_self_intersecting(obj.polygon)
            if self_x:
                _add_finding(
                    findings,
                    seen_ids,
                    category=FindingCategory.annotation,
                    info_category=InfoCategory.verified_structural_issue,
                    finding_type="polygon_self_intersection",
                    severity=Severity.high,
                    confidence=1.0,
                    image_id=img.image_id,
                    image_path=img.relative_path,
                    object_id=obj.object_id,
                    class_name=obj.class_name,
                    source_file=obj.source_file,
                    source_line=obj.source_line,
                    evidence={"method": method, "vertex_count": len(obj.polygon)},
                    explanation="Polygon boundary is self-intersecting or invalid.",
                    limitations="Some rasterizers fill self-intersecting rings unpredictably.",
                    recommended_action="Inspect polygon vertices for crossed or reversed edges.",
                )

        if img.width is not None and img.height is not None:
            oob = any(
                p[0] < -tol or p[1] < -tol or p[0] > float(img.width) + tol or p[1] > float(img.height) + tol
                for p in obj.polygon
                if len(p) >= 2
            )
            if oob:
                _add_finding(
                    findings,
                    seen_ids,
                    category=FindingCategory.annotation,
                    info_category=InfoCategory.verified_structural_issue,
                    finding_type="polygon_out_of_bounds",
                    severity=Severity.medium,
                    confidence=1.0,
                    image_id=img.image_id,
                    image_path=img.relative_path,
                    object_id=obj.object_id,
                    class_name=obj.class_name,
                    source_file=obj.source_file,
                    source_line=obj.source_line,
                    evidence={"method": "polygon_bounds_check", "image_size": [img.width, img.height], "tolerance_px": tol},
                    explanation=f"Polygon has vertices outside image boundary ({img.width}x{img.height}).",
                    limitations="None.",
                    recommended_action="Check polygon coordinate scaling or boundary clipping.",
                )

    # Empty RLE mask check
    if obj.annotation_type == AnnotationType.mask:
        rle_area = obj.attributes.get("rle_area")
        if isinstance(rle_area, (int, float)) and rle_area <= 0:
            _add_finding(
                findings,
                seen_ids,
                category=FindingCategory.annotation,
                info_category=InfoCategory.verified_structural_issue,
                finding_type="empty_mask",
                severity=Severity.high,
                confidence=1.0,
                image_id=img.image_id,
                image_path=img.relative_path,
                object_id=obj.object_id,
                class_name=obj.class_name,
                source_file=obj.source_file,
                source_line=obj.source_line,
                evidence={"method": obj.attributes.get("rle_method", "rle"), "mask_area": rle_area},
                explanation="Segmentation RLE mask contains zero foreground pixels.",
                limitations="None.",
                recommended_action="Inspect mask encoding in source annotation.",
            )

    # Exact duplicate annotation record on the same image
    if obj.bbox_xyxy is not None and is_finite_list(obj.bbox_xyxy):
        sig = (
            obj.class_name,
            obj.annotation_type.value,
            tuple(round(v, 3) for v in obj.bbox_xyxy),
            tuple((round(p[0], 3), round(p[1], 3)) for p in (obj.polygon or [])),
        )
        if sig in seen_signatures:
            _add_finding(
                findings,
                seen_ids,
                category=FindingCategory.annotation,
                info_category=InfoCategory.heuristic_review_candidate,
                finding_type="duplicate_annotation_record",
                severity=Severity.medium,
                confidence=0.95,
                image_id=img.image_id,
                image_path=img.relative_path,
                object_id=obj.object_id,
                class_name=obj.class_name,
                source_file=obj.source_file,
                source_line=obj.source_line,
                evidence={
                    "method": "exact_geometry_signature_match",
                    "first_object_id": seen_signatures[sig],
                },
                explanation=(
                    f"Object '{obj.object_id}' has identical class and geometry to "
                    f"'{seen_signatures[sig]}' on the same image."
                ),
                limitations="Duplicate annotations can skew detection metrics and NMS behavior.",
                recommended_action="Verify whether two overlapping annotations were exported twice.",
            )
        else:
            seen_signatures[sig] = obj.object_id


def run_structural_validation(
    dataset: CanonicalDataset,
    config: DiqpConfig,
) -> list[FindingRecord]:
    """Run deterministic Module A structural checks on a canonical dataset."""
    findings: list[FindingRecord] = []
    seen_ids: set[str] = set()
    img_id_by_rel = {img.relative_path: img.image_id for img in dataset.images}

    # 1. Surface skipped external symlinks from discovery
    for sym_path in dataset.manifest.skipped_external_symlinks:
        _add_finding(
            findings,
            seen_ids,
            category=FindingCategory.structural,
            info_category=InfoCategory.measured_fact,
            finding_type="skipped_external_symlink",
            severity=Severity.medium,
            confidence=1.0,
            image_id=None,
            image_path=sym_path,
            object_id=None,
            class_name=None,
            source_file=sym_path,
            source_line=None,
            evidence={"method": "symlink_boundary_guard", "follow_symlinks": config.input.follow_symlinks},
            explanation=f"Skipped symlink '{sym_path}' because its target lies outside dataset_root.",
            limitations="External symlinks are blocked by default for read-only safety.",
            recommended_action="Confirm whether the external link is intentional or missing from the export.",
            detail_key=sym_path,
        )

    # 2. Convert parser diagnostics into traceable FindingRecords
    for diag in dataset.diagnostics:
        category, ftype, action = _diag_to_category_and_type(diag)
        img_id = img_id_by_rel.get(diag.image_path) if diag.image_path else None
        _add_finding(
            findings,
            seen_ids,
            category=category,
            info_category=diag.info_category,
            finding_type=ftype,
            severity=diag.severity,
            confidence=1.0,
            image_id=img_id,
            image_path=diag.image_path,
            object_id=diag.object_id,
            class_name=None,
            source_file=diag.source_file,
            source_line=diag.source_line,
            evidence={"method": "format_parser", **diag.details},
            explanation=diag.message,
            limitations="Parser diagnostics reflect exact file contents at scan time.",
            recommended_action=action,
            detail_key=diag.message[:64],
        )

    # 3. Validate each ImageRecord and its ObjectAnnotationRecords
    for img in dataset.images:
        _check_image_record(img, config, findings, seen_ids)

    # Deterministic sort: severity -> category -> type -> image_path -> source_line
    sev_order = {
        Severity.critical: 0,
        Severity.high: 1,
        Severity.medium: 2,
        Severity.low: 3,
        Severity.info: 4,
    }
    findings.sort(
        key=lambda f: (
            sev_order[f.severity],
            f.category.value,
            f.type,
            f.image_path or "",
            f.source_line or 0,
            f.finding_id,
        )
    )
    return findings
