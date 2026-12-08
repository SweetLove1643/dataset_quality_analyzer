"""Custom XML adapter driven by explicit XmlMappingConfig (never guesses unknown tags)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lxml import etree

from diqp.adapters.base import (
    BaseAdapter,
    ClassRegistry,
    ImageProbeResult,
    MappingRequiredError,
    apply_class_ids,
    bbox_from_polygon,
    build_image_record,
    probe_image_file,
    safe_parse_float,
    safe_parse_int,
)
from diqp.config.models import DiqpConfig, XmlMappingConfig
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
    ObjectAnnotationRecord,
    PairStatus,
    ParseDiagnostic,
    Severity,
    SupportLevel,
)
from diqp.core.xml_inspector import inspect_xml_schema, make_secure_xml_parser


def _xpath_scalar(node: etree._Element, xpath_expr: str | None) -> str | None:
    if not xpath_expr:
        return None
    matches = node.xpath(xpath_expr)
    if not matches:
        return None
    first = matches[0]
    if isinstance(first, etree._Element):
        return first.text.strip() if first.text is not None else None
    text = str(first).strip()
    return text if text != "" else None


def _parse_custom_xml_file(
    abs_xml: Path,
    rel_xml: str,
    image_id: str,
    mapping: XmlMappingConfig,
    probe: ImageProbeResult,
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
                message=f"Cannot read custom XML file: {exc}",
                source_file=rel_xml,
            )
        )
        return meta, objects, diagnostics

    if not raw.strip():
        diagnostics.append(
            ParseDiagnostic(
                code="empty_annotation_file",
                severity=Severity.high,
                message="Custom XML file is empty.",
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

    fn_val = _xpath_scalar(root, mapping.filename_xpath)
    if fn_val is not None:
        meta["annotation_image_ref"] = fn_val

    w_val = safe_parse_int(_xpath_scalar(root, mapping.width_xpath))
    h_val = safe_parse_int(_xpath_scalar(root, mapping.height_xpath))
    if w_val is not None and h_val is not None:
        meta["annotation_size"] = {"width": w_val, "height": h_val}

    img_w = float(probe.width) if probe.width else (float(w_val) if w_val else None)
    img_h = float(probe.height) if probe.height else (float(h_val) if h_val else None)

    obj_nodes = root.xpath(mapping.object_xpath)
    if not isinstance(obj_nodes, list):
        obj_nodes = []
    if not obj_nodes:
        meta["zero_objects_in_annotation"] = True

    seen_ids: set[str] = set()
    for idx, node in enumerate(obj_nodes):
        if not isinstance(node, etree._Element):
            continue
        line_no = getattr(node, "sourceline", None)
        class_name = _xpath_scalar(node, mapping.class_name_xpath) or ""
        if not class_name:
            diagnostics.append(
                ParseDiagnostic(
                    code="unknown_class",
                    severity=Severity.high,
                    message=f"Custom XML object missing class at '{mapping.class_name_xpath}'.",
                    source_file=rel_xml,
                    source_line=line_no,
                )
            )
            class_name = "<missing>"

        src_id = _xpath_scalar(node, mapping.object_id_xpath)
        group_id = _xpath_scalar(node, mapping.group_id_xpath)
        obj_id = make_object_id(image_id, rel_xml, f"cxml_{idx}_{src_id or ''}")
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
        attrs: dict[str, Any] = {}
        del_val = _xpath_scalar(node, mapping.deleted_xpath)
        if del_val is not None:
            attrs["deleted"] = del_val in {"1", "true", "True", "yes"}

        bbox_xyxy: list[float] | None = None
        polygon_pts: list[list[float]] | None = None
        ann_type = AnnotationType.unsupported

        if mapping.bbox is not None:
            bcfg = mapping.bbox
            if bcfg.format in ("xyxy", "normalized_xyxy"):
                vals = [
                    safe_parse_float(_xpath_scalar(node, xp))
                    for xp in (bcfg.xmin_xpath, bcfg.ymin_xpath, bcfg.xmax_xpath, bcfg.ymax_xpath)
                ]
                if any(v is None for v in vals):
                    diagnostics.append(
                        ParseDiagnostic(
                            code="invalid_annotation_row",
                            severity=Severity.high,
                            message="Custom XML bbox XPaths produced missing/non-numeric value.",
                            source_file=rel_xml,
                            source_line=line_no,
                            object_id=obj_id,
                        )
                    )
                else:
                    x1, y1, x2, y2 = [float(v) for v in vals if v is not None]
                    if bcfg.format == "normalized_xyxy" or mapping.coordinate_mode == "normalized":
                        if img_w is not None and img_h is not None:
                            bbox_xyxy = [x1 * img_w, y1 * img_h, x2 * img_w, y2 * img_h]
                        else:
                            attrs["normalized_bbox"] = [x1, y1, x2, y2]
                    else:
                        bbox_xyxy = [x1, y1, x2, y2]
                    ann_type = AnnotationType.bbox
            else:
                vals = [
                    safe_parse_float(_xpath_scalar(node, xp))
                    for xp in (bcfg.x_xpath, bcfg.y_xpath, bcfg.width_xpath, bcfg.height_xpath)
                ]
                if any(v is None for v in vals):
                    diagnostics.append(
                        ParseDiagnostic(
                            code="invalid_annotation_row",
                            severity=Severity.high,
                            message="Custom XML xywh bbox XPaths produced missing/non-numeric value.",
                            source_file=rel_xml,
                            source_line=line_no,
                            object_id=obj_id,
                        )
                    )
                else:
                    bx, by, bw, bh = [float(v) for v in vals if v is not None]
                    if bcfg.format == "normalized_xywh" or mapping.coordinate_mode == "normalized":
                        if img_w is not None and img_h is not None:
                            bbox_xyxy = [bx * img_w, by * img_h, (bx + bw) * img_w, (by + bh) * img_h]
                        else:
                            attrs["normalized_bbox"] = [bx, by, bw, bh]
                    else:
                        bbox_xyxy = [bx, by, bx + bw, by + bh]
                    ann_type = AnnotationType.bbox

        if mapping.polygon is not None:
            pcfg = mapping.polygon
            container: etree._Element = node
            if pcfg.container_xpath:
                found = node.xpath(pcfg.container_xpath)
                if found and isinstance(found[0], etree._Element):
                    container = found[0]
            pts: list[list[float]] = []
            if pcfg.points_string_xpath:
                raw_pts = _xpath_scalar(container, pcfg.points_string_xpath)
                if raw_pts:
                    for pair in raw_pts.split(pcfg.pair_delimiter):
                        pair = pair.strip()
                        if not pair:
                            continue
                        pieces = [p.strip() for p in pair.split(pcfg.coord_delimiter)]
                        if len(pieces) >= 2:
                            px = safe_parse_float(pieces[0])
                            py = safe_parse_float(pieces[1])
                            if px is not None and py is not None:
                                pts.append([px, py])
            elif pcfg.point_xpath and pcfg.x_xpath and pcfg.y_xpath:
                pt_nodes = container.xpath(pcfg.point_xpath)
                if isinstance(pt_nodes, list):
                    for pt_node in pt_nodes:
                        if not isinstance(pt_node, etree._Element):
                            continue
                        px = safe_parse_float(_xpath_scalar(pt_node, pcfg.x_xpath))
                        py = safe_parse_float(_xpath_scalar(pt_node, pcfg.y_xpath))
                        if px is not None and py is not None:
                            pts.append([px, py])
            if pts:
                if mapping.coordinate_mode == "normalized" and img_w is not None and img_h is not None:
                    pts = [[p[0] * img_w, p[1] * img_h] for p in pts]
                polygon_pts = pts
                ann_type = AnnotationType.polygon
                if bbox_xyxy is None:
                    bbox_xyxy = bbox_from_polygon(pts)

        objects.append(
            ObjectAnnotationRecord(
                object_id=obj_id,
                image_id=image_id,
                class_name=class_name,
                bbox_xyxy=bbox_xyxy,
                polygon=polygon_pts,
                annotation_type=ann_type,
                group_id=group_id,
                source_annotation_id=src_id,
                source_file=rel_xml,
                source_line=line_no,
                attributes=attrs,
            )
        )

    return meta, objects, diagnostics


class CustomXmlAdapter(BaseAdapter):
    """Adapter for custom XML exports configured via explicit `xml_mapping`."""

    format_name = "custom_xml"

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
        has_mapping = config is not None and config.input.xml_mapping is not None
        if schema.detected_dialect == "custom_xml":
            if has_mapping:
                return DetectionCandidate(
                    format_name=self.format_name,
                    confidence=0.95,
                    support_level=SupportLevel.full,
                    reason="Custom XML detected and explicit xml_mapping configuration is provided.",
                    files_inspected=schema.files_inspected,
                    details={"xml_schema": schema.to_dict()},
                )
            return DetectionCandidate(
                format_name=self.format_name,
                confidence=0.35,
                support_level=SupportLevel.requires_mapping,
                requires_mapping=True,
                reason="Unrecognized XML dialect; explicit input.xml_mapping configuration is required (tag meanings are never guessed).",
                files_inspected=schema.files_inspected,
                details={"xml_schema": schema.to_dict()},
            )

        if has_mapping:
            return DetectionCandidate(
                format_name=self.format_name,
                confidence=0.80,
                support_level=SupportLevel.full,
                reason="Explicit xml_mapping provided for XML dataset.",
                files_inspected=schema.files_inspected,
                details={"xml_schema": schema.to_dict()},
            )

        return DetectionCandidate(
            format_name=self.format_name,
            confidence=0.10,
            support_level=SupportLevel.requires_mapping,
            reason=f"XML files match '{schema.detected_dialect}'.",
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
        has_mapping = config.input.xml_mapping is not None
        source_groups = sorted(
            {compute_source_group(img, split_value=split_map[img][0]) for img in discovery.images}
        )
        return DatasetManifest(
            dataset_root=str(dataset_root),
            detected_format=self.format_name,
            confidence=0.95 if has_mapping else 0.35,
            support_level=SupportLevel.full if has_mapping else SupportLevel.requires_mapping,
            layout_type=discovery.layout_type,  # type: ignore[arg-type]
            nested_directories=discovery.directories,
            source_groups=source_groups,
            split_status=split_status,
            split_warnings=split_warnings,
            pairing=pairing.to_summary(len(discovery.images), len(discovery.xml_files)),
            assumptions=(
                ["Using explicit input.xml_mapping configuration."]
                if has_mapping
                else ["Custom XML schema detected; mapping required before parsing objects."]
            ),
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
        if config.input.xml_mapping is None:
            schema = inspect_xml_schema(dataset_root, discovery.xml_files, max_samples=20)
            raise MappingRequiredError(
                "Custom XML dialect requires explicit `input.xml_mapping` in diqp.yaml. "
                "Run `diqp inspect <dataset> --xml-sample` to inspect the sanitized XML structure.\n"
                f"Detected tree preview:\n{schema.compact_tree_preview}"
            )

        mapping = config.input.xml_mapping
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
                meta, objs, xml_diags = _parse_custom_xml_file(
                    dataset_root / ann_rel,
                    ann_rel,
                    record.image_id,
                    mapping,
                    probe,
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
                f"Parsed with explicit xml_mapping (coordinate_mode={mapping.coordinate_mode}).",
                f"Pairing mode used: {pairing.pairing_mode}.",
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
        parser = make_secure_xml_parser()
        try:
            with open(source_file, "rb") as fh:
                raw = fh.read()
            if not raw.strip():
                return [
                    ParseDiagnostic(
                        code="empty_annotation_file",
                        severity=Severity.high,
                        message="XML file is empty.",
                        source_file=source_file.name,
                    )
                ]
            etree.fromstring(raw, parser=parser)
            return []
        except Exception as exc:
            return [
                ParseDiagnostic(
                    code="invalid_xml",
                    severity=Severity.critical,
                    message=str(exc),
                    source_file=source_file.name,
                )
            ]
