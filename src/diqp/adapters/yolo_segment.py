"""YOLO Instance Segmentation adapter (normalized class x1 y1 x2 y2 ...)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from diqp.adapters.base import (
    BaseAdapter,
    ClassRegistry,
    ImageProbeResult,
    apply_class_ids,
    bbox_from_polygon,
    build_image_record,
    probe_image_file,
    safe_parse_float,
    safe_parse_int,
)
from diqp.adapters.yolo_common import (
    classify_yolo_rows,
    collect_yolo_metadata,
    pair_yolo_files,
    resolve_yolo_class_name,
)
from diqp.config.models import DiqpConfig
from diqp.core.discovery import (
    DiscoveryResult,
    compute_source_group,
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


def _parse_yolo_segment_file(
    abs_txt: Path,
    rel_txt: str,
    image_id: str,
    probe: ImageProbeResult,
    class_map: dict[int, str],
    registry: ClassRegistry,
) -> tuple[dict[str, Any], list[ObjectAnnotationRecord], list[ParseDiagnostic]]:
    diagnostics: list[ParseDiagnostic] = []
    meta: dict[str, Any] = {}
    objects: list[ObjectAnnotationRecord] = []

    try:
        with open(abs_txt, encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
    except OSError as exc:
        diagnostics.append(
            ParseDiagnostic(
                code="annotation_unreadable",
                severity=Severity.critical,
                message=f"Cannot read YOLO segmentation file: {exc}",
                source_file=rel_txt,
            )
        )
        return meta, objects, diagnostics

    non_empty = [(idx + 1, ln.strip()) for idx, ln in enumerate(lines) if ln.strip()]
    if not non_empty:
        meta["zero_objects_in_annotation"] = True
        return meta, objects, diagnostics

    img_w = float(probe.width) if probe.width else None
    img_h = float(probe.height) if probe.height else None

    for line_no, text in non_empty:
        parts = text.split()
        obj_id = make_object_id(image_id, rel_txt, f"yoloseg_{line_no}")
        if len(parts) < 3 or (len(parts) - 1) % 2 != 0:
            diagnostics.append(
                ParseDiagnostic(
                    code="invalid_annotation_row",
                    severity=Severity.high,
                    message=f"YOLO segmentation row must have class_id + even coordinate count (got {len(parts)} tokens).",
                    source_file=rel_txt,
                    source_line=line_no,
                    object_id=obj_id,
                )
            )
            continue

        cls_idx = safe_parse_int(parts[0])
        vals = [safe_parse_float(tok) for tok in parts[1:]]
        if cls_idx is None or any(v is None for v in vals):
            diagnostics.append(
                ParseDiagnostic(
                    code="invalid_annotation_row",
                    severity=Severity.high,
                    message="YOLO segmentation row contains non-numeric class ID or coordinates.",
                    source_file=rel_txt,
                    source_line=line_no,
                    object_id=obj_id,
                )
            )
            continue

        if cls_idx < 0:
            diagnostics.append(
                ParseDiagnostic(
                    code="class_id_out_of_range",
                    severity=Severity.high,
                    message=f"YOLO class ID {cls_idx} cannot be negative.",
                    source_file=rel_txt,
                    source_line=line_no,
                    object_id=obj_id,
                )
            )

        class_name, known = resolve_yolo_class_name(cls_idx, class_map)
        if not known:
            diagnostics.append(
                ParseDiagnostic(
                    code="class_id_out_of_range",
                    severity=Severity.high,
                    message=f"YOLO class ID {cls_idx} is outside configured class names.",
                    source_file=rel_txt,
                    source_line=line_no,
                    object_id=obj_id,
                )
            )
        registry.register(class_name, cls_idx)

        float_vals = [float(v) for v in vals if v is not None]
        norm_pts: list[list[float]] = [
            [float_vals[i], float_vals[i + 1]] for i in range(0, len(float_vals), 2)
        ]
        attrs: dict[str, Any] = {"normalized_polygon": norm_pts}
        pixel_pts: list[list[float]] | None = None
        bbox_xyxy: list[float] | None = None
        if img_w is not None and img_h is not None:
            pixel_pts = [[pt[0] * img_w, pt[1] * img_h] for pt in norm_pts]
            bbox_xyxy = bbox_from_polygon(pixel_pts)

        objects.append(
            ObjectAnnotationRecord(
                object_id=obj_id,
                image_id=image_id,
                class_name=class_name,
                original_class_id=cls_idx,
                bbox_xyxy=bbox_xyxy,
                polygon=pixel_pts,
                annotation_type=AnnotationType.polygon,
                source_file=rel_txt,
                source_line=line_no,
                attributes=attrs,
            )
        )

    return meta, objects, diagnostics


class YoloSegmentAdapter(BaseAdapter):
    """Adapter for Ultralytics YOLO instance segmentation datasets."""

    format_name = "yolo_segment"

    def detect(
        self,
        dataset_root: Path,
        discovery: DiscoveryResult,
        config: DiqpConfig | None = None,
    ) -> DetectionCandidate:
        yolo_meta = collect_yolo_metadata(dataset_root, discovery, config)
        if not yolo_meta.label_txt_files:
            return DetectionCandidate(
                format_name=self.format_name,
                confidence=0.0,
                reason="No YOLO .txt label files discovered.",
            )
        det_rows, seg_rows, _ = classify_yolo_rows(dataset_root, yolo_meta.label_txt_files)
        if seg_rows > 0 and seg_rows >= det_rows:
            conf = 0.94 if yolo_meta.class_source != "none" else 0.86
            return DetectionCandidate(
                format_name=self.format_name,
                confidence=conf,
                support_level=SupportLevel.full if yolo_meta.class_names else SupportLevel.partial,
                reason=f"Detected {seg_rows} YOLO segmentation polygon rows across {len(yolo_meta.label_txt_files)} label files.",
                files_inspected=min(50, len(yolo_meta.label_txt_files)),
                assumptions=[
                    "Normalized polygon coordinates converted to pixel polygon + enclosing bbox_xyxy.",
                    *yolo_meta.convention_notes,
                ],
            )
        return DetectionCandidate(
            format_name=self.format_name,
            confidence=0.10 if det_rows > 0 else 0.0,
            reason=f"YOLO rows appear to be detection ({det_rows} bbox rows vs {seg_rows} polygon rows).",
            files_inspected=min(50, len(yolo_meta.label_txt_files)),
        )

    def inspect(
        self,
        dataset_root: Path,
        discovery: DiscoveryResult,
        config: DiqpConfig,
    ) -> DatasetManifest:
        yolo_meta = collect_yolo_metadata(dataset_root, discovery, config)
        pairing = pair_yolo_files(discovery, yolo_meta.label_txt_files, config)
        split_status, split_map, split_warnings = resolve_splits_for_paths(
            discovery.images, config.splits, metadata_splits=yolo_meta.metadata_splits or None
        )
        return DatasetManifest(
            dataset_root=str(dataset_root),
            detected_format=self.format_name,
            confidence=0.93,
            support_level=SupportLevel.full if yolo_meta.class_names else SupportLevel.partial,
            layout_type=discovery.layout_type,  # type: ignore[arg-type]
            nested_directories=discovery.directories,
            source_groups=sorted(
                {compute_source_group(img, split_value=split_map[img][0]) for img in discovery.images}
            ),
            split_status=split_status,
            split_warnings=split_warnings,
            pairing=pairing.to_summary(len(discovery.images), len(yolo_meta.label_txt_files)),
            classes_detected=[yolo_meta.class_names[k] for k in sorted(yolo_meta.class_names)],
            assumptions=[
                f"Pairing mode used: {pairing.pairing_mode}.",
                *yolo_meta.convention_notes,
            ],
            skipped_external_symlinks=discovery.skipped_external_symlinks,
        )

    def parse(
        self,
        dataset_root: Path,
        discovery: DiscoveryResult,
        config: DiqpConfig,
        max_images: int | None = None,
    ) -> CanonicalDataset:
        yolo_meta = collect_yolo_metadata(dataset_root, discovery, config)
        pairing = pair_yolo_files(discovery, yolo_meta.label_txt_files, config)
        split_status, split_map, split_warnings = resolve_splits_for_paths(
            discovery.images, config.splits, metadata_splits=yolo_meta.metadata_splits or None
        )
        registry = ClassRegistry.from_config(yolo_meta.class_names or config.input.class_names)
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
                meta, objs, txt_diags = _parse_yolo_segment_file(
                    dataset_root / ann_rel,
                    ann_rel,
                    record.image_id,
                    probe,
                    yolo_meta.class_names,
                    registry,
                )
                record.metadata.update(meta)
                record.annotations = objs
                for d in txt_diags:
                    d.image_path = img_rel
                diagnostics.extend(txt_diags)
            images.append(record)

        orphan_annotations: list[dict[str, Any]] = []
        for ann_rel in pairing.annotations_without_image:
            orphan_annotations.append({"annotation_file": ann_rel, "reason": "missing_image"})
            diagnostics.append(
                ParseDiagnostic(
                    code="annotation_without_image",
                    severity=Severity.high,
                    message=f"YOLO segmentation label '{ann_rel}' has no matching image.",
                    source_file=ann_rel,
                )
            )

        class_defs, name_to_id = registry.finalize()
        apply_class_ids(images, name_to_id)
        manifest = DatasetManifest(
            dataset_root=str(dataset_root),
            detected_format=self.format_name,
            confidence=0.93,
            support_level=SupportLevel.full if yolo_meta.class_names else SupportLevel.partial,
            layout_type=discovery.layout_type,  # type: ignore[arg-type]
            nested_directories=discovery.directories,
            source_groups=sorted({img.source_group for img in images}),
            split_status=split_status,
            split_warnings=split_warnings,
            pairing=pairing.to_summary(len(discovery.images), len(yolo_meta.label_txt_files)),
            classes_detected=[c.class_name for c in class_defs],
            assumptions=[
                f"Pairing mode used: {pairing.pairing_mode}.",
                *yolo_meta.convention_notes,
            ],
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
        _, _, diags = _parse_yolo_segment_file(
            source_file,
            source_file.name,
            "validation_only",
            ImageProbeResult(width=100, height=100),
            {},
            ClassRegistry(),
        )
        return diags
