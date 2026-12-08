"""LabelMe JSON adapter supporting rectangles, polygons, points/lines, and image flags."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from diqp.adapters.base import (
    BaseAdapter,
    ClassRegistry,
    apply_class_ids,
    bbox_from_polygon,
    build_image_record,
    probe_image_file,
    safe_parse_float,
    safe_parse_int,
)
from diqp.config.models import DiqpConfig
from diqp.core.discovery import (
    DiscoveryResult,
    compute_source_group,
    pair_images_and_annotations,
    resolve_splits_for_paths,
)
from diqp.core.ids import compute_dataset_fingerprint, make_object_id
from diqp.core.schemas import (
    AnnotationType,
    CanonicalDataset,
    DatasetManifest,
    DetectionCandidate,
    ImageRecord,
    InfoCategory,
    ObjectAnnotationRecord,
    PairStatus,
    ParseDiagnostic,
    Severity,
    SupportLevel,
)


def _is_labelme_json_dict(data: Any) -> bool:
    return isinstance(data, dict) and isinstance(data.get("shapes"), list) and "imagePath" in data


def _parse_labelme_json_file(
    abs_json: Path,
    rel_json: str,
    image_id: str,
    registry: ClassRegistry,
) -> tuple[dict[str, Any], list[str], list[ObjectAnnotationRecord], list[ParseDiagnostic]]:
    diagnostics: list[ParseDiagnostic] = []
    meta: dict[str, Any] = {}
    image_labels: list[str] = []
    objects: list[ObjectAnnotationRecord] = []

    try:
        with open(abs_json, encoding="utf-8") as fh:
            raw = fh.read()
    except OSError as exc:
        diagnostics.append(
            ParseDiagnostic(
                code="annotation_unreadable",
                severity=Severity.critical,
                message=f"Cannot read LabelMe JSON: {exc}",
                source_file=rel_json,
            )
        )
        return meta, image_labels, objects, diagnostics

    if not raw.strip():
        diagnostics.append(
            ParseDiagnostic(
                code="empty_annotation_file",
                severity=Severity.high,
                message="LabelMe JSON file is empty.",
                source_file=rel_json,
            )
        )
        return meta, image_labels, objects, diagnostics

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        diagnostics.append(
            ParseDiagnostic(
                code="invalid_json",
                severity=Severity.critical,
                message=f"JSON syntax error: {exc.msg}",
                source_file=rel_json,
                source_line=exc.lineno,
            )
        )
        return meta, image_labels, objects, diagnostics

    if not isinstance(data, dict):
        diagnostics.append(
            ParseDiagnostic(
                code="invalid_json",
                severity=Severity.critical,
                message="LabelMe JSON root must be a JSON object.",
                source_file=rel_json,
            )
        )
        return meta, image_labels, objects, diagnostics

    img_path = data.get("imagePath")
    if isinstance(img_path, str) and img_path.strip():
        meta["annotation_image_ref"] = img_path.strip()

    iw = safe_parse_int(data.get("imageWidth"))
    ih = safe_parse_int(data.get("imageHeight"))
    if iw is not None and ih is not None:
        meta["annotation_size"] = {"width": iw, "height": ih}

    flags = data.get("flags")
    if isinstance(flags, dict):
        image_labels = sorted(k for k, v in flags.items() if v is True)
        meta["image_flags"] = flags

    shapes = data.get("shapes")
    if not isinstance(shapes, list):
        diagnostics.append(
            ParseDiagnostic(
                code="invalid_json",
                severity=Severity.high,
                message="LabelMe JSON 'shapes' must be a list.",
                source_file=rel_json,
            )
        )
        return meta, image_labels, objects, diagnostics

    if not shapes:
        meta["zero_objects_in_annotation"] = True

    for idx, shape in enumerate(shapes):
        if not isinstance(shape, dict):
            diagnostics.append(
                ParseDiagnostic(
                    code="invalid_annotation_row",
                    severity=Severity.high,
                    message=f"Shape entry #{idx} is not a JSON object.",
                    source_file=rel_json,
                )
            )
            continue

        label = str(shape.get("label") or "").strip()
        if not label:
            diagnostics.append(
                ParseDiagnostic(
                    code="unknown_class",
                    severity=Severity.high,
                    message=f"LabelMe shape #{idx} is missing 'label'.",
                    source_file=rel_json,
                )
            )
            label = "<missing>"

        registry.register(label, None)
        shape_type = str(shape.get("shape_type") or "polygon").strip().lower()
        group_id = shape.get("group_id")
        obj_id = make_object_id(image_id, rel_json, f"lmjson_{idx}")
        raw_points = shape.get("points")
        pts: list[list[float]] = []
        invalid_pt = False
        if isinstance(raw_points, list):
            for pt in raw_points:
                if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                    invalid_pt = True
                    continue
                px = safe_parse_float(pt[0])
                py = safe_parse_float(pt[1])
                if px is None or py is None:
                    invalid_pt = True
                else:
                    pts.append([px, py])
        else:
            invalid_pt = True

        if invalid_pt:
            diagnostics.append(
                ParseDiagnostic(
                    code="invalid_annotation_row",
                    severity=Severity.high,
                    message=f"LabelMe shape #{idx} contains malformed points.",
                    source_file=rel_json,
                    object_id=obj_id,
                )
            )

        attrs: dict[str, Any] = {
            "shape_type_raw": shape_type,
            "description": shape.get("description"),
            "flags": shape.get("flags"),
        }
        attrs = {k: v for k, v in attrs.items() if v is not None}

        bbox_xyxy: list[float] | None = None
        polygon_pts: list[list[float]] | None = None
        ann_type = AnnotationType.unsupported

        if shape_type == "rectangle":
            ann_type = AnnotationType.bbox
            if len(pts) >= 2:
                x1, y1 = pts[0]
                x2, y2 = pts[1]
                if x2 < x1 or y2 < y1:
                    attrs["raw_points"] = [pts[0], pts[1]]
                    diagnostics.append(
                        ParseDiagnostic(
                            code="reversed_rectangle_corners",
                            severity=Severity.low,
                            info_category=InfoCategory.measured_fact,
                            message="LabelMe rectangle had reversed corner ordering; normalized to [min, max].",
                            source_file=rel_json,
                            object_id=obj_id,
                        )
                    )
                    bbox_xyxy = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
                else:
                    bbox_xyxy = [x1, y1, x2, y2]
        elif shape_type == "polygon":
            ann_type = AnnotationType.polygon
            polygon_pts = pts
            bbox_xyxy = bbox_from_polygon(pts)
        elif shape_type in {"point", "points"}:
            ann_type = AnnotationType.point
            attrs["points"] = pts
            diagnostics.append(
                ParseDiagnostic(
                    code="non_area_shape_type",
                    severity=Severity.info,
                    info_category=InfoCategory.measured_fact,
                    message=f"Shape type '{shape_type}' preserved as point annotation (no bbox area).",
                    source_file=rel_json,
                    object_id=obj_id,
                )
            )
        elif shape_type in {"line", "linestrip"}:
            ann_type = AnnotationType.line
            attrs["points"] = pts
            diagnostics.append(
                ParseDiagnostic(
                    code="non_area_shape_type",
                    severity=Severity.info,
                    info_category=InfoCategory.measured_fact,
                    message=f"Shape type '{shape_type}' preserved as line annotation.",
                    source_file=rel_json,
                    object_id=obj_id,
                )
            )
        else:
            ann_type = AnnotationType.unsupported
            attrs["points"] = pts
            diagnostics.append(
                ParseDiagnostic(
                    code="unsupported_shape_type",
                    severity=Severity.medium,
                    message=f"Unsupported LabelMe shape_type '{shape_type}'.",
                    source_file=rel_json,
                    object_id=obj_id,
                )
            )

        objects.append(
            ObjectAnnotationRecord(
                object_id=obj_id,
                image_id=image_id,
                class_name=label,
                bbox_xyxy=bbox_xyxy,
                polygon=polygon_pts,
                annotation_type=ann_type,
                group_id=group_id,
                source_file=rel_json,
                attributes=attrs,
            )
        )

    return meta, image_labels, objects, diagnostics


class LabelMeJsonAdapter(BaseAdapter):
    """Adapter for LabelMe JSON datasets."""

    format_name = "labelme_json"

    def detect(
        self,
        dataset_root: Path,
        discovery: DiscoveryResult,
        config: DiqpConfig | None = None,
    ) -> DetectionCandidate:
        if not discovery.json_files:
            return DetectionCandidate(
                format_name=self.format_name,
                confidence=0.0,
                reason="No JSON files discovered.",
            )
        matched = 0
        inspected = 0
        for rel_json in discovery.json_files[:20]:
            inspected += 1
            try:
                with open(dataset_root / rel_json, encoding="utf-8") as fh:
                    data = json.load(fh)
                if _is_labelme_json_dict(data):
                    matched += 1
            except Exception:
                continue
        if matched > 0:
            ratio = matched / max(inspected, 1)
            return DetectionCandidate(
                format_name=self.format_name,
                confidence=round(0.65 + 0.30 * ratio, 3),
                support_level=SupportLevel.full,
                reason=f"{matched}/{inspected} sampled JSON files match LabelMe JSON ('shapes' + 'imagePath').",
                files_inspected=inspected,
                assumptions=[
                    "Rectangles and polygons are converted to pixel xyxy / polygon coordinates.",
                ],
            )
        return DetectionCandidate(
            format_name=self.format_name,
            confidence=0.0,
            reason="Sampled JSON files do not contain LabelMe 'shapes' and 'imagePath' keys.",
            files_inspected=inspected,
        )

    def inspect(
        self,
        dataset_root: Path,
        discovery: DiscoveryResult,
        config: DiqpConfig,
    ) -> DatasetManifest:
        pairing = pair_images_and_annotations(
            discovery.images,
            discovery.json_files,
            pairing_mode=config.input.pairing_mode,
            case_insensitive_stem=config.input.case_insensitive_stem,
            preferred_image_extensions=config.input.preferred_image_extensions,
        )
        split_status, split_map, split_warnings = resolve_splits_for_paths(
            discovery.images, config.splits
        )
        classes_seen: set[str] = set()
        for rel_json in discovery.json_files[:200]:
            try:
                with open(dataset_root / rel_json, encoding="utf-8") as fh:
                    data = json.load(fh)
                if _is_labelme_json_dict(data):
                    for shp in data["shapes"]:
                        if isinstance(shp, dict) and shp.get("label"):
                            classes_seen.add(str(shp["label"]).strip())
            except Exception:
                continue

        return DatasetManifest(
            dataset_root=str(dataset_root),
            detected_format=self.format_name,
            confidence=0.95,
            support_level=SupportLevel.full,
            layout_type=discovery.layout_type,  # type: ignore[arg-type]
            nested_directories=discovery.directories,
            source_groups=sorted(
                {compute_source_group(img, split_value=split_map[img][0]) for img in discovery.images}
            ),
            split_status=split_status,
            split_warnings=split_warnings,
            pairing=pairing.to_summary(len(discovery.images), len(discovery.json_files)),
            classes_detected=sorted(classes_seen),
            assumptions=[f"Pairing mode used: {pairing.pairing_mode}."],
            skipped_external_symlinks=discovery.skipped_external_symlinks,
        )

    def parse(
        self,
        dataset_root: Path,
        discovery: DiscoveryResult,
        config: DiqpConfig,
        max_images: int | None = None,
    ) -> CanonicalDataset:
        pairing = pair_images_and_annotations(
            discovery.images,
            discovery.json_files,
            pairing_mode=config.input.pairing_mode,
            case_insensitive_stem=config.input.case_insensitive_stem,
            preferred_image_extensions=config.input.preferred_image_extensions,
        )
        split_status, split_map, split_warnings = resolve_splits_for_paths(
            discovery.images, config.splits
        )
        registry = ClassRegistry.from_config(config.input.class_names)
        diagnostics: list[ParseDiagnostic] = []
        images: list[ImageRecord] = []

        for amb in pairing.ambiguous_pairs:
            diagnostics.append(
                ParseDiagnostic(
                    code="ambiguous_pair",
                    severity=Severity.high,
                    message=amb.reason,
                    source_file=", ".join(amb.annotation_candidates),
                    image_path=", ".join(amb.image_candidates),
                )
            )

        pair_by_image = {p.image_rel: p.annotation_rel for p in pairing.matched_pairs}
        selected_images = (
            discovery.images[:max_images] if max_images is not None else discovery.images
        )

        for img_rel in selected_images:
            ann_rel = pair_by_image.get(img_rel)
            pair_status = PairStatus.matched if ann_rel else PairStatus.image_without_annotation
            split_val, split_src = split_map.get(img_rel, (None, "none"))
            probe = probe_image_file(
                dataset_root / img_rel,
                verify_pixel_decode=config.analysis.verify_pixel_decode,
                compute_sha256=config.analysis.compute_sha256,
            )
            record = build_image_record(
                dataset_root=dataset_root,
                image_rel=img_rel,
                annotation_rel=ann_rel,
                pair_status=pair_status,
                split=split_val,
                split_source=split_src,
                probe=probe,
            )
            if ann_rel is not None:
                meta, img_labels, objs, json_diags = _parse_labelme_json_file(
                    dataset_root / ann_rel,
                    ann_rel,
                    record.image_id,
                    registry,
                )
                record.metadata.update(meta)
                record.image_labels = img_labels
                record.annotations = objs
                for d in json_diags:
                    d.image_path = img_rel
                diagnostics.extend(json_diags)
            images.append(record)

        orphan_annotations: list[dict[str, Any]] = []
        for ann_rel in pairing.annotations_without_image:
            orphan_annotations.append({"annotation_file": ann_rel, "reason": "missing_image"})
            diagnostics.append(
                ParseDiagnostic(
                    code="annotation_without_image",
                    severity=Severity.high,
                    message=f"LabelMe JSON '{ann_rel}' has no matching image.",
                    source_file=ann_rel,
                )
            )

        class_defs, name_to_id = registry.finalize()
        apply_class_ids(images, name_to_id)
        manifest = DatasetManifest(
            dataset_root=str(dataset_root),
            detected_format=self.format_name,
            confidence=0.95,
            support_level=SupportLevel.full,
            layout_type=discovery.layout_type,  # type: ignore[arg-type]
            nested_directories=discovery.directories,
            source_groups=sorted({img.source_group for img in images}),
            split_status=split_status,
            split_warnings=split_warnings,
            pairing=pairing.to_summary(len(discovery.images), len(discovery.json_files)),
            classes_detected=[c.class_name for c in class_defs],
            assumptions=[f"Pairing mode used: {pairing.pairing_mode}."],
            skipped_external_symlinks=discovery.skipped_external_symlinks,
            diagnostics=diagnostics,
        )
        fp_entries = [(img.relative_path, img.sha256, img.file_size) for img in images]
        return CanonicalDataset(
            manifest=manifest,
            classes=class_defs,
            images=images,
            orphan_annotations=orphan_annotations,
            diagnostics=diagnostics,
            dataset_fingerprint=compute_dataset_fingerprint(fp_entries),
            sampled=max_images is not None and max_images < len(discovery.images),
            total_discovered_images=len(discovery.images),
        )

    def validate_source(self, source_file: Path) -> list[ParseDiagnostic]:
        _, _, _, diags = _parse_labelme_json_file(
            source_file, source_file.name, "validation_only", ClassRegistry()
        )
        return diags
