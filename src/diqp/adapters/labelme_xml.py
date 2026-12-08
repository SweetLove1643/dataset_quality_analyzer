"""LabelMe/MIT XML dialect adapter (<annotation><imagesize><nrows><ncols> and <polygon><pt>)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lxml import etree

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
from diqp.core.xml_inspector import inspect_xml_schema, make_secure_xml_parser


def _text(elem: etree._Element, tag: str) -> str | None:
    child = elem.find(tag)
    if child is None or child.text is None:
        return None
    stripped = child.text.strip()
    return stripped if stripped != "" else None


def _parse_kv_attributes(raw_attr: str | None) -> dict[str, Any]:
    if not raw_attr:
        return {}
    parsed: dict[str, Any] = {}
    for token in raw_attr.replace(";", ",").split(","):
        part = token.strip()
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        key = k.strip()
        val_str = v.strip()
        if not key:
            continue
        f_val = safe_parse_float(val_str)
        parsed[key] = f_val if f_val is not None else val_str
    return parsed


def _is_axis_aligned_rect(pts: list[list[float]]) -> bool:
    if len(pts) != 4:
        return False
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if any(not isinstance(v, (int, float)) for v in xs + ys):
        return False
    try:
        ux = {round(float(x), 2) for x in xs}
        uy = {round(float(y), 2) for y in ys}
    except Exception:
        return False
    return len(ux) <= 2 and len(uy) <= 2


def _parse_labelme_xml_file(
    abs_xml: Path,
    rel_xml: str,
    image_id: str,
    registry: ClassRegistry,
) -> tuple[dict[str, Any], list[ObjectAnnotationRecord], list[ParseDiagnostic]]:
    parser = make_secure_xml_parser()
    diagnostics: list[ParseDiagnostic] = []
    meta: dict[str, Any] = {}
    objects: list[ObjectAnnotationRecord] = []

    try:
        with open(abs_xml, "rb") as fh:
            raw = fh.read()
    except OSError as exc:
        diagnostics.append(
            ParseDiagnostic(
                code="annotation_unreadable",
                severity=Severity.critical,
                message=f"Cannot read LabelMe XML file: {exc}",
                source_file=rel_xml,
            )
        )
        return meta, objects, diagnostics

    if not raw.strip():
        diagnostics.append(
            ParseDiagnostic(
                code="empty_annotation_file",
                severity=Severity.high,
                message="XML annotation file is empty.",
                source_file=rel_xml,
            )
        )
        return meta, objects, diagnostics

    try:
        root = etree.fromstring(raw, parser=parser)
    except etree.XMLSyntaxError as exc:
        diagnostics.append(
            ParseDiagnostic(
                code="invalid_xml",
                severity=Severity.critical,
                message=f"XML syntax error: {exc}",
                source_file=rel_xml,
                source_line=getattr(exc, "lineno", None),
            )
        )
        return meta, objects, diagnostics

    filename_val = _text(root, "filename")
    if filename_val is not None:
        meta["annotation_image_ref"] = filename_val

    folder_val = _text(root, "folder")
    if folder_val is not None:
        meta["xml_folder"] = folder_val

    src_el = root.find("source")
    if src_el is not None:
        src_ann = _text(src_el, "sourceAnnotation")
        if src_ann is not None:
            meta["source_annotation"] = src_ann

    imgsize = root.find("imagesize")
    if imgsize is not None:
        nrows = safe_parse_int(_text(imgsize, "nrows"))
        ncols = safe_parse_int(_text(imgsize, "ncols"))
        if ncols is not None and nrows is not None:
            meta["annotation_size"] = {"width": ncols, "height": nrows}

    obj_elems = root.findall("object")
    if not obj_elems:
        meta["zero_objects_in_annotation"] = True

    seen_ids: set[str] = set()
    for idx, obj_el in enumerate(obj_elems):
        line_no = getattr(obj_el, "sourceline", None)
        class_name = _text(obj_el, "name") or ""
        if not class_name:
            diagnostics.append(
                ParseDiagnostic(
                    code="unknown_class",
                    severity=Severity.high,
                    message="LabelMe XML <object> is missing <name>.",
                    source_file=rel_xml,
                    source_line=line_no,
                )
            )
            class_name = "<missing>"

        deleted_raw = _text(obj_el, "deleted")
        is_deleted = deleted_raw in {"1", "true", "True", "yes"}
        src_id = _text(obj_el, "id")
        obj_id = make_object_id(image_id, rel_xml, f"lmxml_{idx}_{src_id or ''}")
        if src_id is not None:
            if src_id in seen_ids:
                diagnostics.append(
                    ParseDiagnostic(
                        code="duplicate_object_id",
                        severity=Severity.high,
                        message=f"Duplicate object id '{src_id}' inside '{rel_xml}'.",
                        source_file=rel_xml,
                        source_line=line_no,
                        object_id=obj_id,
                    )
                )
            seen_ids.add(src_id)

        registry.register(class_name, None)
        raw_attr_text = _text(obj_el, "attributes")
        parsed_kv = _parse_kv_attributes(raw_attr_text)
        poly_el_for_user = obj_el.find("polygon")
        username_val = _text(obj_el, "username")
        if username_val is None and poly_el_for_user is not None:
            username_val = _text(poly_el_for_user, "username")

        xml_type = _text(obj_el, "type")
        attrs: dict[str, Any] = {
            "deleted": is_deleted,
            "verified": _text(obj_el, "verified"),
            "occluded": _text(obj_el, "occluded"),
            "xml_type": xml_type,
            "date": _text(obj_el, "date"),
            "username": username_val,
            "attributes": raw_attr_text,
            "parsed_attributes": parsed_kv or None,
        }
        attrs = {k: v for k, v in attrs.items() if v is not None}

        if is_deleted:
            diagnostics.append(
                ParseDiagnostic(
                    code="deleted_object_in_xml",
                    severity=Severity.info,
                    info_category=InfoCategory.measured_fact,
                    message=f"Object '{class_name}' has <deleted>1</deleted> in XML and is preserved with deleted=True.",
                    source_file=rel_xml,
                    source_line=line_no,
                    object_id=obj_id,
                )
            )

        polygon_pts: list[list[float]] | None = None
        bbox_xyxy: list[float] | None = None
        ann_type = AnnotationType.unsupported
        obj_diags: list[str] = []

        poly_el = obj_el.find("polygon")
        if poly_el is not None:
            pts: list[list[float]] = []
            bad_pt = False
            for pt_el in poly_el.findall("pt"):
                px = safe_parse_float(_text(pt_el, "x"))
                py = safe_parse_float(_text(pt_el, "y"))
                if px is None or py is None:
                    bad_pt = True
                else:
                    pts.append([px, py])
            if bad_pt:
                diagnostics.append(
                    ParseDiagnostic(
                        code="invalid_annotation_row",
                        severity=Severity.high,
                        message="LabelMe XML <polygon><pt> contains missing or non-numeric coordinate.",
                        source_file=rel_xml,
                        source_line=getattr(poly_el, "sourceline", line_no),
                        object_id=obj_id,
                    )
                )
                obj_diags.append("invalid_polygon_point")
            polygon_pts = pts
            bbox_xyxy = bbox_from_polygon(pts)
            xml_type_low = (xml_type or "").strip().lower()
            rotation_val = parsed_kv.get("rotation")
            has_nonzero_rotation = isinstance(rotation_val, (int, float)) and abs(float(rotation_val)) >= 1e-3

            if xml_type_low == "bounding_box":
                if not has_nonzero_rotation and _is_axis_aligned_rect(pts):
                    ann_type = AnnotationType.bbox
                    attrs["raw_polygon_points"] = pts
                    polygon_pts = None
                else:
                    ann_type = AnnotationType.polygon
                    attrs["rotated_bbox"] = True
                    diagnostics.append(
                        ParseDiagnostic(
                            code="rotated_bounding_box",
                            severity=Severity.info,
                            info_category=InfoCategory.measured_fact,
                            message=(
                                "LabelMe XML <type>bounding_box</type> has non-axis-aligned or rotated "
                                "vertices; preserved as polygon + enclosing bbox_xyxy."
                            ),
                            source_file=rel_xml,
                            source_line=line_no,
                            object_id=obj_id,
                        )
                    )
            else:
                ann_type = AnnotationType.polygon

        bndbox = obj_el.find("bndbox")
        if bndbox is not None and bbox_xyxy is None:
            coords = [
                safe_parse_float(_text(bndbox, tag))
                for tag in ("xmin", "ymin", "xmax", "ymax")
            ]
            if all(c is not None for c in coords):
                bbox_xyxy = [float(c) for c in coords if c is not None]
                if ann_type == AnnotationType.unsupported:
                    ann_type = AnnotationType.bbox

        if poly_el is None and bndbox is None:
            diagnostics.append(
                ParseDiagnostic(
                    code="unsupported_shape_type",
                    severity=Severity.medium,
                    message="LabelMe XML <object> has neither <polygon> nor <bndbox>.",
                    source_file=rel_xml,
                    source_line=line_no,
                    object_id=obj_id,
                )
            )

        objects.append(
            ObjectAnnotationRecord(
                object_id=obj_id,
                image_id=image_id,
                class_name=class_name,
                bbox_xyxy=bbox_xyxy,
                polygon=polygon_pts,
                annotation_type=ann_type,
                source_annotation_id=src_id,
                source_file=rel_xml,
                source_line=line_no,
                attributes=attrs,
                diagnostics=obj_diags,
            )
        )

    return meta, objects, diagnostics


class LabelMeXmlAdapter(BaseAdapter):
    """Adapter for MIT/LabelMe XML exports (<imagesize><nrows><ncols>, <polygon><pt>)."""

    format_name = "labelme_xml"

    def detect(
        self,
        dataset_root: Path,
        discovery: DiscoveryResult,
        config: DiqpConfig | None = None,
    ) -> DetectionCandidate:
        if not discovery.xml_files:
            return DetectionCandidate(
                format_name=self.format_name,
                confidence=0.0,
                reason="No XML files discovered.",
            )
        schema = inspect_xml_schema(dataset_root, discovery.xml_files, max_samples=20)
        if schema.detected_dialect == "labelme_xml":
            return DetectionCandidate(
                format_name=self.format_name,
                confidence=0.95,
                support_level=SupportLevel.full,
                reason="XML files match LabelMe XML dialect (<imagesize>/<polygon><pt>).",
                files_inspected=schema.files_inspected,
                assumptions=[
                    "Polygon <pt><x><y> coordinates are pixel coordinates.",
                    "Objects with <deleted>1</deleted> are retained with attributes.deleted=True.",
                ],
                details={"xml_schema": schema.to_dict()},
            )
        return DetectionCandidate(
            format_name=self.format_name,
            confidence=0.05,
            support_level=SupportLevel.partial,
            reason=f"XML dialect appears to be '{schema.detected_dialect}', not LabelMe XML.",
            files_inspected=schema.files_inspected,
        )

    def inspect(
        self,
        dataset_root: Path,
        discovery: DiscoveryResult,
        config: DiqpConfig,
    ) -> DatasetManifest:
        pairing = pair_images_and_annotations(
            discovery.images,
            discovery.xml_files,
            pairing_mode=config.input.pairing_mode,
            case_insensitive_stem=config.input.case_insensitive_stem,
            preferred_image_extensions=config.input.preferred_image_extensions,
        )
        split_status, split_map, split_warnings = resolve_splits_for_paths(
            discovery.images, config.splits
        )
        schema = inspect_xml_schema(dataset_root, discovery.xml_files, max_samples=20)
        classes_seen: set[str] = set()
        xml_folders_seen: set[str] = set()
        parser = make_secure_xml_parser()
        for rel_xml in discovery.xml_files[:200]:
            try:
                with open(dataset_root / rel_xml, "rb") as fh:
                    raw = fh.read()
                if not raw.strip():
                    continue
                root = etree.fromstring(raw, parser=parser)
                fval = _text(root, "folder")
                if fval:
                    xml_folders_seen.add(fval)
                for obj in root.findall("object"):
                    name = _text(obj, "name")
                    if name:
                        classes_seen.add(name)
            except Exception:
                continue

        source_groups = sorted(
            {compute_source_group(img, split_value=split_map[img][0]) for img in discovery.images}
        )
        if config.input.use_xml_folder_as_source_group and discovery.layout_type == "flat" and xml_folders_seen:
            source_groups = sorted(xml_folders_seen | {"unassigned_folder"})
        return DatasetManifest(
            dataset_root=str(dataset_root),
            detected_format=self.format_name,
            confidence=0.95,
            support_level=SupportLevel.full,
            layout_type=discovery.layout_type,  # type: ignore[arg-type]
            nested_directories=discovery.directories,
            source_groups=source_groups,
            split_status=split_status,
            split_warnings=split_warnings,
            pairing=pairing.to_summary(len(discovery.images), len(discovery.xml_files)),
            classes_detected=sorted(classes_seen),
            assumptions=[
                "LabelMe XML polygons converted to canonical polygons + enclosing bbox_xyxy.",
                f"Pairing mode used: {pairing.pairing_mode}.",
            ],
            skipped_external_symlinks=discovery.skipped_external_symlinks,
            xml_schema_summary=schema.to_dict(),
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
            discovery.xml_files,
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
                    details={"directory": amb.directory, "stem": amb.stem},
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
                meta, objs, xml_diags = _parse_labelme_xml_file(
                    dataset_root / ann_rel,
                    ann_rel,
                    record.image_id,
                    registry,
                )
                record.metadata.update(meta)
                record.annotations = objs
                for d in xml_diags:
                    d.image_path = img_rel
                diagnostics.extend(xml_diags)
            images.append(record)

        orphan_annotations: list[dict[str, Any]] = []
        for ann_rel in pairing.annotations_without_image:
            orphan_annotations.append({"annotation_file": ann_rel, "reason": "missing_image"})
            diagnostics.append(
                ParseDiagnostic(
                    code="annotation_without_image",
                    severity=Severity.high,
                    message=f"XML file '{ann_rel}' has no matching image.",
                    source_file=ann_rel,
                )
            )

        class_defs, name_to_id = registry.finalize()
        apply_class_ids(images, name_to_id)

        extra_assumptions: list[str] = []
        if config.input.use_xml_folder_as_source_group:
            has_xml_folders = any(bool(img.metadata.get("xml_folder")) for img in images)
            if has_xml_folders:
                for img in images:
                    xml_folder = img.metadata.get("xml_folder")
                    if isinstance(xml_folder, str) and xml_folder.strip():
                        img.capture_group = xml_folder.strip()
                        if img.relative_dir == "":
                            img.source_group = xml_folder.strip()
                    elif img.relative_dir == "":
                        img.source_group = "unassigned_folder"
                extra_assumptions.append(
                    "Resolved flat-layout source_group from XML <folder> tag (images without <folder> grouped as 'unassigned_folder')."
                )

        schema = inspect_xml_schema(dataset_root, discovery.xml_files, max_samples=20)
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
            pairing=pairing.to_summary(len(discovery.images), len(discovery.xml_files)),
            classes_detected=[c.class_name for c in class_defs],
            assumptions=[
                "LabelMe XML <type>bounding_box</type> axis-aligned 4-point rectangles normalized to canonical bbox_xyxy; polygons preserved as polygons.",
                f"Pairing mode used: {pairing.pairing_mode}.",
                *extra_assumptions,
            ],
            skipped_external_symlinks=discovery.skipped_external_symlinks,
            xml_schema_summary=schema.to_dict(),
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
        _, _, diags = _parse_labelme_xml_file(
            source_file, source_file.name, "validation_only", ClassRegistry()
        )
        return diags
