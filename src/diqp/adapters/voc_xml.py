"""Pascal VOC XML adapter supporting sibling and mirrored directory layouts."""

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
    PairingResult,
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


def _parse_voc_imagesets(dataset_root: Path, discovery: DiscoveryResult) -> dict[str, str]:
    """Read optional ImageSets/Main/{train,val,test}.txt split stems."""
    splits: dict[str, str] = {}
    for rel_txt in discovery.txt_files:
        norm = rel_txt.lower()
        if not norm.startswith("imagesets/main/"):
            continue
        stem = Path(rel_txt).stem.lower()
        if stem not in {"train", "val", "test"}:
            continue
        try:
            with open(dataset_root / rel_txt, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    img_stem = parts[0]
                    if len(parts) > 1 and parts[1] == "-1":
                        continue
                    splits[img_stem] = stem
        except OSError:
            continue
    return splits


def _parse_voc_xml_file(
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
                message=f"Cannot read XML file: {exc}",
                source_file=rel_xml,
            )
        )
        return meta, objects, diagnostics

    if not raw.strip():
        diagnostics.append(
            ParseDiagnostic(
                code="empty_annotation_file",
                severity=Severity.high,
                message="XML annotation file is empty (0 bytes or whitespace).",
                source_file=rel_xml,
            )
        )
        return meta, objects, diagnostics

    try:
        root = etree.fromstring(raw, parser=parser)
    except etree.XMLSyntaxError as exc:
        line_no = exc.lineno if hasattr(exc, "lineno") else None
        diagnostics.append(
            ParseDiagnostic(
                code="invalid_xml",
                severity=Severity.critical,
                message=f"XML syntax error: {exc}",
                source_file=rel_xml,
                source_line=line_no,
            )
        )
        return meta, objects, diagnostics

    filename_val = _text(root, "filename")
    if filename_val is not None:
        meta["annotation_image_ref"] = filename_val

    size_elem = root.find("size")
    if size_elem is not None:
        w = safe_parse_int(_text(size_elem, "width"))
        h = safe_parse_int(_text(size_elem, "height"))
        d = safe_parse_int(_text(size_elem, "depth"))
        if w is not None and h is not None:
            meta["annotation_size"] = {"width": w, "height": h, "depth": d}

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
                    message="VOC <object> is missing <name>.",
                    source_file=rel_xml,
                    source_line=line_no,
                )
            )
            class_name = "<missing>"

        src_id = _text(obj_el, "id")
        obj_id = make_object_id(image_id, rel_xml, f"voc_{idx}_{src_id or ''}")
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
                        details={"duplicate_id": src_id},
                    )
                )
            seen_ids.add(src_id)

        registry.register(class_name, None)

        attrs: dict[str, Any] = {}
        for opt_tag in ("pose", "truncated", "difficult", "occluded"):
            val = _text(obj_el, opt_tag)
            if val is not None:
                attrs[opt_tag] = val

        bbox_xyxy: list[float] | None = None
        polygon_pts: list[list[float]] | None = None
        ann_type = AnnotationType.unsupported
        obj_diags: list[str] = []

        bndbox = obj_el.find("bndbox")
        if bndbox is not None:
            coords = [
                safe_parse_float(_text(bndbox, tag))
                for tag in ("xmin", "ymin", "xmax", "ymax")
            ]
            if any(c is None for c in coords):
                diagnostics.append(
                    ParseDiagnostic(
                        code="invalid_annotation_row",
                        severity=Severity.high,
                        message="VOC <bndbox> has missing or non-numeric coordinate.",
                        source_file=rel_xml,
                        source_line=getattr(bndbox, "sourceline", line_no),
                        object_id=obj_id,
                    )
                )
                obj_diags.append("invalid_bbox_coords")
            else:
                bbox_xyxy = [float(c) for c in coords if c is not None]
                ann_type = AnnotationType.bbox

        poly_el = obj_el.find("polygon")
        if poly_el is not None:
            pts: list[list[float]] = []
            pt_elems = poly_el.findall("pt")
            if pt_elems:
                for pt_el in pt_elems:
                    px = safe_parse_float(_text(pt_el, "x"))
                    py = safe_parse_float(_text(pt_el, "y"))
                    if px is not None and py is not None:
                        pts.append([px, py])
            if pts:
                polygon_pts = pts
                ann_type = AnnotationType.polygon
                if bbox_xyxy is None:
                    bbox_xyxy = bbox_from_polygon(pts)
            else:
                diagnostics.append(
                    ParseDiagnostic(
                        code="unsupported_shape_type",
                        severity=Severity.medium,
                        message="VOC <polygon> extension did not contain supported <pt><x><y> points.",
                        source_file=rel_xml,
                        source_line=getattr(poly_el, "sourceline", line_no),
                        object_id=obj_id,
                    )
                )
                obj_diags.append("unsupported_polygon_extension")

        if bndbox is None and poly_el is None:
            diagnostics.append(
                ParseDiagnostic(
                    code="unsupported_shape_type",
                    severity=Severity.medium,
                    message="VOC <object> contains neither <bndbox> nor supported <polygon>.",
                    source_file=rel_xml,
                    source_line=line_no,
                    object_id=obj_id,
                )
            )
            obj_diags.append("missing_geometry")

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


class VocXmlAdapter(BaseAdapter):
    """Adapter for Pascal VOC XML datasets."""

    format_name = "voc_xml"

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
        if schema.detected_dialect == "voc_xml":
            conf = 0.94 if schema.has_boxes else 0.78
            return DetectionCandidate(
                format_name=self.format_name,
                confidence=conf,
                support_level=SupportLevel.full,
                reason="XML files follow Pascal VOC <annotation> structure with <bndbox>/<size>.",
                files_inspected=schema.files_inspected,
                assumptions=[
                    "Bounding boxes are interpreted as pixel xyxy (<xmin>,<ymin>,<xmax>,<ymax>).",
                    "Same-directory same-basename pairing is preferred; mirrored JPEGImages/Annotations is fallback.",
                ],
                details={"xml_schema": schema.to_dict()},
            )

        return DetectionCandidate(
            format_name=self.format_name,
            confidence=0.05,
            support_level=SupportLevel.partial,
            reason=f"XML dialect appears to be '{schema.detected_dialect}', not standard Pascal VOC.",
            files_inspected=schema.files_inspected,
        )

    def _pair_and_splits(
        self,
        dataset_root: Path,
        discovery: DiscoveryResult,
        config: DiqpConfig,
    ) -> tuple[PairingResult, Any, dict[str, tuple[str | None, str]], list[str]]:
        pairing = pair_images_and_annotations(
            discovery.images,
            discovery.xml_files,
            pairing_mode=config.input.pairing_mode,
            case_insensitive_stem=config.input.case_insensitive_stem,
            preferred_image_extensions=config.input.preferred_image_extensions,
            image_containers=("images", "JPEGImages", "imgs"),
            annotation_containers=("annotations", "Annotations"),
        )
        metadata_splits = _parse_voc_imagesets(dataset_root, discovery)
        split_status, split_map, split_warnings = resolve_splits_for_paths(
            discovery.images, config.splits, metadata_splits=metadata_splits
        )
        return pairing, split_status, split_map, split_warnings

    def inspect(
        self,
        dataset_root: Path,
        discovery: DiscoveryResult,
        config: DiqpConfig,
    ) -> DatasetManifest:
        pairing, split_status, split_map, split_warnings = self._pair_and_splits(
            dataset_root, discovery, config
        )
        schema = inspect_xml_schema(dataset_root, discovery.xml_files, max_samples=20)
        classes_seen: set[str] = set()
        parser = make_secure_xml_parser()
        for rel_xml in discovery.xml_files[:200]:
            try:
                with open(dataset_root / rel_xml, "rb") as fh:
                    raw = fh.read()
                if not raw.strip():
                    continue
                root = etree.fromstring(raw, parser=parser)
                for obj in root.findall("object"):
                    name = _text(obj, "name")
                    if name:
                        classes_seen.add(name)
            except Exception:
                continue

        from diqp.core.discovery import compute_source_group

        source_groups = sorted(
            {
                compute_source_group(img, split_value=split_map[img][0])
                for img in discovery.images
            }
        )
        return DatasetManifest(
            dataset_root=str(dataset_root),
            detected_format=self.format_name,
            confidence=0.94,
            support_level=SupportLevel.full,
            layout_type=discovery.layout_type,  # type: ignore[arg-type]
            nested_directories=discovery.directories,
            source_groups=source_groups,
            split_status=split_status,
            split_warnings=split_warnings,
            pairing=pairing.to_summary(len(discovery.images), len(discovery.xml_files)),
            classes_detected=sorted(classes_seen),
            assumptions=[
                "Coordinates parsed as pixel xyxy.",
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
        pairing, split_status, split_map, split_warnings = self._pair_and_splits(
            dataset_root, discovery, config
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
                    details={
                        "directory": amb.directory,
                        "stem": amb.stem,
                        "image_candidates": amb.image_candidates,
                        "annotation_candidates": amb.annotation_candidates,
                    },
                )
            )
        for note in pairing.notes:
            diagnostics.append(
                ParseDiagnostic(
                    code="pairing_preference_applied",
                    severity=Severity.info,
                    info_category=InfoCategory.measured_fact,
                    message=note,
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
                meta, objs, xml_diags = _parse_voc_xml_file(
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
                    message=f"XML file '{ann_rel}' has no matching image in the same directory/pair.",
                    source_file=ann_rel,
                )
            )

        class_defs, name_to_id = registry.finalize()
        apply_class_ids(images, name_to_id)

        source_groups = sorted({img.source_group for img in images})
        schema = inspect_xml_schema(dataset_root, discovery.xml_files, max_samples=20)
        manifest = DatasetManifest(
            dataset_root=str(dataset_root),
            detected_format=self.format_name,
            confidence=0.94,
            support_level=SupportLevel.full,
            layout_type=discovery.layout_type,  # type: ignore[arg-type]
            nested_directories=discovery.directories,
            source_groups=source_groups,
            split_status=split_status,
            split_warnings=split_warnings,
            pairing=pairing.to_summary(len(discovery.images), len(discovery.xml_files)),
            classes_detected=[c.class_name for c in class_defs],
            assumptions=[
                "Coordinates parsed as pixel xyxy.",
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
        _, _, diags = _parse_voc_xml_file(
            source_file,
            source_file.name,
            "validation_only",
            ClassRegistry(),
        )
        return diags
