"""Read-only CVAT for Images 1.1 XML adapter (<annotations><image><box|polygon>)."""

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
    resolve_splits_for_paths,
)
from diqp.core.ids import compute_dataset_fingerprint, make_image_id, make_object_id
from diqp.core.schemas import (
    AnnotationType,
    CanonicalDataset,
    DatasetManifest,
    DetectionCandidate,
    ImageRecord,
    ObjectAnnotationRecord,
    PairingSummary,
    PairStatus,
    ParseDiagnostic,
    Severity,
    SupportLevel,
)
from diqp.core.xml_inspector import inspect_xml_schema, make_secure_xml_parser


def _find_cvat_xml_files(dataset_root: Path, discovery: DiscoveryResult) -> list[str]:
    parser = make_secure_xml_parser()
    matched: list[str] = []
    for rel_xml in discovery.xml_files:
        try:
            with open(dataset_root / rel_xml, "rb") as fh:
                raw = fh.read()
            if not raw.strip():
                continue
            root = etree.fromstring(raw, parser=parser)
            if root.tag == "annotations" and root.findall("image"):
                matched.append(rel_xml)
        except Exception:
            continue
    return matched


def _resolve_cvat_image(
    name_attr: str,
    rel_xml: str,
    discovered_images: list[str],
    exact_set: set[str],
    dataset_root: Path,
) -> str | None:
    norm = name_attr.strip().replace("\\", "/").lstrip("./")
    if not norm:
        return None
    if norm in exact_set:
        return norm
    xml_parent = Path(rel_xml).parent.as_posix()
    candidates = [f"images/{norm}"]
    if xml_parent and xml_parent != ".":
        candidates.extend([f"{xml_parent}/{norm}", f"{xml_parent}/images/{norm}"])
    for cand in candidates:
        c = Path(cand).as_posix()
        if c in exact_set or (dataset_root / c).is_file():
            return c
    suffix_matches = [p for p in discovered_images if p.endswith(f"/{norm}") or p == norm]
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    if (dataset_root / norm).is_file():
        return norm
    return None


def _parse_cvat_points(points_str: str) -> list[list[float]]:
    pts: list[list[float]] = []
    for pair in points_str.split(";"):
        pair = pair.strip()
        if not pair:
            continue
        coords = pair.split(",")
        if len(coords) >= 2:
            px = safe_parse_float(coords[0])
            py = safe_parse_float(coords[1])
            if px is not None and py is not None:
                pts.append([px, py])
    return pts


class CvatXmlAdapter(BaseAdapter):
    """Read-only adapter for CVAT XML 1.1 image exports."""

    format_name = "cvat_xml"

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
        if schema.detected_dialect == "cvat_xml":
            return DetectionCandidate(
                format_name=self.format_name,
                confidence=0.95,
                support_level=SupportLevel.full,
                reason="XML files match CVAT for Images (<annotations><image><box|polygon>).",
                files_inspected=schema.files_inspected,
                assumptions=[
                    "CVAT <box xtl/ytl/xbr/ybr> mapped to pixel xyxy.",
                    "Preserves task_id, job_id, subset, occluded, and <attribute> tags read-only.",
                ],
                details={"xml_schema": schema.to_dict()},
            )
        return DetectionCandidate(
            format_name=self.format_name,
            confidence=0.0,
            reason=f"XML dialect is '{schema.detected_dialect}', not CVAT XML.",
            files_inspected=schema.files_inspected,
        )

    def inspect(
        self,
        dataset_root: Path,
        discovery: DiscoveryResult,
        config: DiqpConfig,
    ) -> DatasetManifest:
        cvat_files = _find_cvat_xml_files(dataset_root, discovery) or discovery.xml_files[:1]
        parser = make_secure_xml_parser()
        exact_set = set(discovery.images)
        classes: set[str] = set()
        matched_imgs: set[str] = set()
        missing_refs: list[str] = []
        meta_splits: dict[str, str] = {}

        for rel_xml in cvat_files:
            try:
                with open(dataset_root / rel_xml, "rb") as fh:
                    root = etree.fromstring(fh.read(), parser=parser)
            except Exception:
                continue
            for lbl in root.findall(".//meta/task/labels/label/name"):
                if lbl.text and lbl.text.strip():
                    classes.add(lbl.text.strip())
            for img_el in root.findall("image"):
                name_attr = img_el.attrib.get("name", "")
                resolved = _resolve_cvat_image(name_attr, rel_xml, discovery.images, exact_set, dataset_root)
                if resolved:
                    matched_imgs.add(resolved)
                    subset = (img_el.attrib.get("subset") or "").strip().lower()
                    if subset:
                        meta_splits[resolved] = subset
                elif name_attr:
                    missing_refs.append(name_attr)
                for shape in list(img_el.findall("box")) + list(img_el.findall("polygon")):
                    lbl_txt = (shape.attrib.get("label") or "").strip()
                    if lbl_txt:
                        classes.add(lbl_txt)

        split_status, split_map, split_warnings = resolve_splits_for_paths(
            discovery.images, config.splits, metadata_splits=meta_splits or None
        )
        unmatched = [im for im in discovery.images if im not in matched_imgs]
        pairing = PairingSummary(
            pairing_mode="cvat_xml_manifest",
            total_images=len(discovery.images),
            total_annotation_files=len(cvat_files),
            matched_pairs=len(matched_imgs),
            images_without_annotation=len(unmatched),
            annotations_without_image=len(missing_refs),
            unmatched_images=unmatched,
            unmatched_annotations=missing_refs,
        )
        schema = inspect_xml_schema(dataset_root, cvat_files, max_samples=20)
        return DatasetManifest(
            dataset_root=str(dataset_root),
            detected_format=self.format_name,
            confidence=0.95,
            support_level=SupportLevel.full,
            layout_type=discovery.layout_type,  # type: ignore[arg-type]
            nested_directories=discovery.directories,
            source_groups=sorted({compute_source_group(im, split_value=split_map[im][0]) for im in discovery.images}),
            split_status=split_status,
            split_warnings=split_warnings,
            pairing=pairing,
            classes_detected=sorted(classes),
            missing_image_references=missing_refs,
            assumptions=["Parsed CVAT XML 1.1 read-only; pixel xyxy and polygon coordinates preserved."],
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
        cvat_files = _find_cvat_xml_files(dataset_root, discovery) or discovery.xml_files
        parser = make_secure_xml_parser()
        registry = ClassRegistry.from_config(config.input.class_names)
        diagnostics: list[ParseDiagnostic] = []
        exact_set = set(discovery.images)

        parsed_roots: list[tuple[str, etree._Element]] = []
        meta_splits: dict[str, str] = {}
        for rel_xml in cvat_files:
            try:
                with open(dataset_root / rel_xml, "rb") as fh:
                    raw = fh.read()
                if not raw.strip():
                    diagnostics.append(
                        ParseDiagnostic(
                            code="empty_annotation_file",
                            severity=Severity.high,
                            message="CVAT XML file is empty.",
                            source_file=rel_xml,
                        )
                    )
                    continue
                root = etree.fromstring(raw, parser=parser)
                parsed_roots.append((rel_xml, root))
                for img_el in root.findall("image"):
                    name_attr = img_el.attrib.get("name", "")
                    resolved = _resolve_cvat_image(name_attr, rel_xml, discovery.images, exact_set, dataset_root)
                    if resolved:
                        subset = (img_el.attrib.get("subset") or "").strip().lower()
                        if subset:
                            meta_splits[resolved] = subset
            except etree.XMLSyntaxError as exc:
                diagnostics.append(
                    ParseDiagnostic(
                        code="invalid_xml",
                        severity=Severity.critical,
                        message=f"CVAT XML syntax error: {exc}",
                        source_file=rel_xml,
                        source_line=getattr(exc, "lineno", None),
                    )
                )

        split_status, split_map, split_warnings = resolve_splits_for_paths(
            discovery.images, config.splits, metadata_splits=meta_splits or None
        )
        selected_discovered = discovery.images[:max_images] if max_images is not None else discovery.images
        selected_set = set(selected_discovered)

        images_by_rel: dict[str, ImageRecord] = {}
        missing_refs: list[str] = []
        matched_set: set[str] = set()

        for rel_xml, root in parsed_roots:
            task_id = root.findtext(".//meta/task/id") or root.findtext(".//meta/job/task_id")
            task_name = root.findtext(".//meta/task/name")
            job_id = root.findtext(".//meta/job/id")

            for img_el in root.findall("image"):
                name_attr = img_el.attrib.get("name", "")
                cvat_img_id = img_el.attrib.get("id")
                resolved = _resolve_cvat_image(name_attr, rel_xml, discovery.images, exact_set, dataset_root)
                if resolved is None:
                    missing_refs.append(name_attr)
                    diagnostics.append(
                        ParseDiagnostic(
                            code="missing_image",
                            severity=Severity.critical,
                            message=f"CVAT <image id='{cvat_img_id}' name='{name_attr}'> file not found.",
                            source_file=rel_xml,
                            source_line=getattr(img_el, "sourceline", None),
                            image_path=name_attr or None,
                        )
                    )
                    if max_images is None and name_attr:
                        images_by_rel[name_attr] = ImageRecord(
                            image_id=make_image_id(name_attr),
                            relative_path=name_attr,
                            absolute_path=str(dataset_root / name_attr),
                            readable=False,
                            read_error="Referenced image file does not exist.",
                            annotation_file=rel_xml,
                            pair_status=PairStatus.matched,
                        )
                    continue

                if max_images is not None and resolved not in selected_set:
                    continue

                matched_set.add(resolved)
                if resolved not in images_by_rel:
                    sp_val, sp_src = split_map.get(resolved, (None, "none"))
                    probe = probe_image_file(
                        dataset_root / resolved,
                        verify_pixel_decode=config.analysis.verify_pixel_decode,
                        compute_sha256=config.analysis.compute_sha256,
                    )
                    rec = build_image_record(
                        dataset_root=dataset_root,
                        image_rel=resolved,
                        annotation_rel=rel_xml,
                        pair_status=PairStatus.matched,
                        split=sp_val,
                        split_source=sp_src,
                        probe=probe,
                    )
                    rec.metadata.update(
                        {
                            "cvat_image_id": cvat_img_id,
                            "cvat_task_id": task_id,
                            "cvat_task_name": task_name,
                            "cvat_job_id": job_id,
                            "annotation_image_ref": name_attr,
                        }
                    )
                    iw = safe_parse_int(img_el.attrib.get("width"))
                    ih = safe_parse_int(img_el.attrib.get("height"))
                    if iw is not None and ih is not None:
                        rec.metadata["annotation_size"] = {"width": iw, "height": ih}
                    images_by_rel[resolved] = rec

                rec = images_by_rel[resolved]
                shape_elems = list(img_el.findall("box")) + list(img_el.findall("polygon"))
                if not shape_elems and not rec.annotations:
                    rec.metadata["zero_objects_in_annotation"] = True

                for idx, shp in enumerate(shape_elems):
                    line_no = getattr(shp, "sourceline", None)
                    cls_name = (shp.attrib.get("label") or "").strip() or "<missing>"
                    registry.register(cls_name, None)
                    oid = make_object_id(rec.image_id, rel_xml, f"cvat_{cvat_img_id}_{idx}")
                    attrs: dict[str, Any] = {
                        "occluded": "yes" if shp.attrib.get("occluded") == "1" else "no",
                        "z_order": shp.attrib.get("z_order"),
                        "cvat_task_id": task_id,
                        "cvat_job_id": job_id,
                    }
                    for attr_el in shp.findall("attribute"):
                        aname = attr_el.attrib.get("name")
                        if aname and attr_el.text is not None:
                            attrs[aname] = attr_el.text.strip()

                    bbox_xyxy: list[float] | None = None
                    polygon_pts: list[list[float]] | None = None
                    ann_type = AnnotationType.unsupported
                    if shp.tag == "box":
                        coords = [
                            safe_parse_float(shp.attrib.get(k))
                            for k in ("xtl", "ytl", "xbr", "ybr")
                        ]
                        if all(c is not None for c in coords):
                            bbox_xyxy = [float(c) for c in coords if c is not None]
                            ann_type = AnnotationType.bbox
                    elif shp.tag == "polygon":
                        pts = _parse_cvat_points(shp.attrib.get("points", ""))
                        polygon_pts = pts
                        bbox_xyxy = bbox_from_polygon(pts)
                        ann_type = AnnotationType.polygon

                    rec.annotations.append(
                        ObjectAnnotationRecord(
                            object_id=oid,
                            image_id=rec.image_id,
                            class_name=cls_name,
                            bbox_xyxy=bbox_xyxy,
                            polygon=polygon_pts,
                            annotation_type=ann_type,
                            group_id=shp.attrib.get("group_id"),
                            source_file=rel_xml,
                            source_line=line_no,
                            attributes={k: v for k, v in attrs.items() if v is not None},
                        )
                    )

        unmatched_imgs: list[str] = []
        for img_rel in selected_discovered:
            if img_rel not in images_by_rel:
                unmatched_imgs.append(img_rel)
                sp_val, sp_src = split_map.get(img_rel, (None, "none"))
                probe = probe_image_file(
                    dataset_root / img_rel,
                    verify_pixel_decode=config.analysis.verify_pixel_decode,
                    compute_sha256=config.analysis.compute_sha256,
                )
                images_by_rel[img_rel] = build_image_record(
                    dataset_root=dataset_root,
                    image_rel=img_rel,
                    annotation_rel=None,
                    pair_status=PairStatus.image_without_annotation,
                    split=sp_val,
                    split_source=sp_src,
                    probe=probe,
                )

        ordered = [images_by_rel[k] for k in sorted(images_by_rel.keys())]
        class_defs, name_to_id = registry.finalize()
        apply_class_ids(ordered, name_to_id)
        schema = inspect_xml_schema(dataset_root, cvat_files, max_samples=20)
        manifest = DatasetManifest(
            dataset_root=str(dataset_root),
            detected_format=self.format_name,
            confidence=0.95,
            support_level=SupportLevel.full,
            layout_type=discovery.layout_type,  # type: ignore[arg-type]
            nested_directories=discovery.directories,
            source_groups=sorted({im.source_group for im in ordered}),
            split_status=split_status,
            split_warnings=split_warnings,
            pairing=PairingSummary(
                pairing_mode="cvat_xml_manifest",
                total_images=len(discovery.images),
                total_annotation_files=len(cvat_files),
                matched_pairs=len(matched_set),
                images_without_annotation=len(unmatched_imgs),
                annotations_without_image=len(missing_refs),
                unmatched_images=unmatched_imgs,
                unmatched_annotations=missing_refs,
            ),
            classes_detected=[c.class_name for c in class_defs],
            missing_image_references=missing_refs,
            assumptions=["Parsed CVAT XML 1.1 read-only; pixel xyxy and polygon coordinates preserved."],
            skipped_external_symlinks=discovery.skipped_external_symlinks,
            xml_schema_summary=schema.to_dict(),
            diagnostics=diagnostics,
        )
        fp_entries = [(im.relative_path, im.sha256, im.file_size) for im in ordered]
        return CanonicalDataset(
            manifest=manifest,
            classes=class_defs,
            images=ordered,
            diagnostics=diagnostics,
            dataset_fingerprint=compute_dataset_fingerprint(fp_entries),
            sampled=max_images is not None and max_images < len(discovery.images),
            total_discovered_images=len(discovery.images),
        )

    def validate_source(self, source_file: Path) -> list[ParseDiagnostic]:
        parser = make_secure_xml_parser()
        try:
            with open(source_file, "rb") as fh:
                etree.fromstring(fh.read(), parser=parser)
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
