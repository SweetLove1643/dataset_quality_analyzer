"""COCO JSON format adapter supporting bboxes, polygons, and RLE masks."""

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
    resolve_splits_for_paths,
)
from diqp.core.ids import compute_dataset_fingerprint, make_image_id, make_object_id
from diqp.core.schemas import (
    AnnotationType,
    CanonicalDataset,
    DatasetManifest,
    DetectionCandidate,
    ImageRecord,
    InfoCategory,
    ObjectAnnotationRecord,
    PairingSummary,
    PairStatus,
    ParseDiagnostic,
    Severity,
    SupportLevel,
)


def _is_coco_json_dict(data: Any) -> bool:
    return (
        isinstance(data, dict)
        and isinstance(data.get("images"), list)
        and isinstance(data.get("annotations"), list)
        and isinstance(data.get("categories"), list)
    )


def _find_coco_files(dataset_root: Path, discovery: DiscoveryResult) -> list[str]:
    coco_files: list[str] = []
    for rel_json in discovery.json_files:
        try:
            with open(dataset_root / rel_json, encoding="utf-8") as fh:
                data = json.load(fh)
            if _is_coco_json_dict(data):
                coco_files.append(rel_json)
        except Exception:
            continue
    return coco_files


def _resolve_coco_image_path(
    file_name: str,
    ann_rel: str,
    discovered_images: SequenceStrLookup,
    dataset_root: Path,
) -> str | None:
    norm = file_name.strip().replace("\\", "/").lstrip("./")
    if not norm:
        return None
    if norm in discovered_images.exact_set:
        return norm

    ann_parent = Path(ann_rel).parent.as_posix()
    candidates: list[str] = []
    if ann_parent and ann_parent != ".":
        candidates.append(f"{ann_parent}/{norm}")
        parent_up = Path(ann_parent).parent.as_posix()
        if parent_up and parent_up != ".":
            candidates.append(f"{parent_up}/{norm}")
            candidates.append(f"{parent_up}/images/{norm}")
        candidates.append(f"{ann_parent}/images/{norm}")
    candidates.append(f"images/{norm}")

    for cand in candidates:
        cand_clean = Path(cand).as_posix()
        if cand_clean in discovered_images.exact_set:
            return cand_clean
        if (dataset_root / cand_clean).is_file():
            return cand_clean

    # Fall back to suffix match ONLY if unique across discovered images
    suffix_matches = [
        img for img in discovered_images.ordered if img.endswith(f"/{norm}") or img == norm
    ]
    if len(suffix_matches) == 1:
        return suffix_matches[0]
    if (dataset_root / norm).is_file():
        return norm
    return None


class SequenceStrLookup:
    """Fast lookup container for discovered relative image paths."""

    def __init__(self, paths: list[str]) -> None:
        self.ordered = list(paths)
        self.exact_set = set(paths)


def _uncompressed_rle_area(counts: list[Any]) -> int | None:
    try:
        ints = [int(c) for c in counts]
    except (TypeError, ValueError):
        return None
    # Uncompressed COCO RLE alternates background, foreground starting at index 0.
    return sum(ints[1::2])


def _decode_rle_area(seg: dict[str, Any]) -> tuple[int | None, str]:
    counts = seg.get("counts")
    if isinstance(counts, list):
        return _uncompressed_rle_area(counts), "uncompressed_rle"
    if isinstance(counts, str):
        try:
            from pycocotools import mask as coco_mask

            area = int(coco_mask.area(seg))
            return area, "pycocotools"
        except ImportError:
            return None, "compressed_rle_no_pycocotools"
        except Exception:
            return None, "compressed_rle_error"
    return None, "invalid_rle"


class CocoAdapter(BaseAdapter):
    """Adapter for COCO JSON datasets."""

    format_name = "coco"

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
        coco_files = _find_coco_files(dataset_root, discovery)
        if not coco_files:
            return DetectionCandidate(
                format_name=self.format_name,
                confidence=0.0,
                reason="No JSON file contains top-level COCO keys ('images', 'annotations', 'categories').",
                files_inspected=len(discovery.json_files),
            )
        configured_multi = bool(config and config.input.coco_annotation_files)
        if len(coco_files) > 1 and not configured_multi:
            return DetectionCandidate(
                format_name=self.format_name,
                confidence=0.88,
                support_level=SupportLevel.partial,
                reason=(
                    f"Detected {len(coco_files)} COCO JSON files ({', '.join(coco_files[:4])}); "
                    "multiple COCO files require explicit input.coco_annotation_files."
                ),
                files_inspected=len(discovery.json_files),
                details={"coco_files": coco_files},
            )
        return DetectionCandidate(
            format_name=self.format_name,
            confidence=0.96,
            support_level=SupportLevel.full,
            reason=f"Detected COCO JSON annotation file(s): {', '.join(coco_files)}.",
            files_inspected=len(discovery.json_files),
            assumptions=["COCO bbox [x, y, width, height] converted to pixel xyxy."],
            details={"coco_files": coco_files},
        )

    def _select_coco_files(
        self,
        dataset_root: Path,
        discovery: DiscoveryResult,
        config: DiqpConfig,
    ) -> tuple[list[str], list[ParseDiagnostic]]:
        diags: list[ParseDiagnostic] = []
        if config.input.coco_annotation_files:
            selected = [p.replace("\\", "/") for p in config.input.coco_annotation_files]
            missing = [p for p in selected if not (dataset_root / p).is_file()]
            for m in missing:
                diags.append(
                    ParseDiagnostic(
                        code="annotation_file_missing",
                        severity=Severity.critical,
                        message=f"Configured COCO annotation file not found: '{m}'.",
                        source_file=m,
                    )
                )
            return [p for p in selected if (dataset_root / p).is_file()], diags

        detected = _find_coco_files(dataset_root, discovery)
        if len(detected) > 1:
            diags.append(
                ParseDiagnostic(
                    code="multiple_coco_files_without_config",
                    severity=Severity.high,
                    message=(
                        f"Found {len(detected)} COCO JSON files ({', '.join(detected)}). "
                        "Per specification, using only the first file unless "
                        "input.coco_annotation_files is explicitly configured."
                    ),
                    source_file=detected[0],
                    details={"all_coco_files": detected},
                )
            )
            return detected[:1], diags
        return detected, diags

    def inspect(
        self,
        dataset_root: Path,
        discovery: DiscoveryResult,
        config: DiqpConfig,
    ) -> DatasetManifest:
        selected_files, diags = self._select_coco_files(dataset_root, discovery, config)
        classes: set[str] = set()
        img_splits: dict[str, str] = {}
        matched_images: set[str] = set()
        missing_refs: list[str] = []
        lookup = SequenceStrLookup(discovery.images)

        for rel_json in selected_files:
            try:
                with open(dataset_root / rel_json, encoding="utf-8") as fh:
                    data = json.load(fh)
            except Exception as exc:
                diags.append(
                    ParseDiagnostic(
                        code="invalid_json",
                        severity=Severity.critical,
                        message=str(exc),
                        source_file=rel_json,
                    )
                )
                continue
            for cat in data.get("categories", []):
                if isinstance(cat, dict) and cat.get("name"):
                    classes.add(str(cat["name"]))
            split_hint = None
            stem_low = Path(rel_json).stem.lower()
            for sp in ("train", "val", "test"):
                if sp in stem_low:
                    split_hint = sp
                    break
            for img_entry in data.get("images", []):
                if not isinstance(img_entry, dict):
                    continue
                fname = str(img_entry.get("file_name") or "")
                resolved = _resolve_coco_image_path(fname, rel_json, lookup, dataset_root)
                if resolved:
                    matched_images.add(resolved)
                    if isinstance(img_entry.get("split"), str):
                        img_splits[resolved] = str(img_entry["split"]).lower()
                    elif split_hint and len(selected_files) > 1:
                        img_splits[resolved] = split_hint
                elif fname:
                    missing_refs.append(fname)

        split_status, split_map, split_warnings = resolve_splits_for_paths(
            discovery.images, config.splits, metadata_splits=img_splits or None
        )
        unmatched = [img for img in discovery.images if img not in matched_images]
        pairing = PairingSummary(
            pairing_mode="coco_manifest",
            total_images=len(discovery.images),
            total_annotation_files=len(selected_files),
            matched_pairs=len(matched_images),
            images_without_annotation=len(unmatched),
            annotations_without_image=len(missing_refs),
            unmatched_images=unmatched,
            unmatched_annotations=missing_refs,
        )
        return DatasetManifest(
            dataset_root=str(dataset_root),
            detected_format=self.format_name,
            confidence=0.96,
            support_level=SupportLevel.full,
            layout_type=discovery.layout_type,  # type: ignore[arg-type]
            nested_directories=discovery.directories,
            source_groups=sorted(
                {compute_source_group(img, split_value=split_map[img][0]) for img in discovery.images}
            ),
            split_status=split_status,
            split_warnings=split_warnings,
            pairing=pairing,
            classes_detected=sorted(classes),
            missing_image_references=missing_refs,
            assumptions=["COCO bbox [x, y, w, h] converted to pixel xyxy."],
            skipped_external_symlinks=discovery.skipped_external_symlinks,
            diagnostics=diags,
        )

    def parse(
        self,
        dataset_root: Path,
        discovery: DiscoveryResult,
        config: DiqpConfig,
        max_images: int | None = None,
    ) -> CanonicalDataset:
        selected_files, diagnostics = self._select_coco_files(dataset_root, discovery, config)
        registry = ClassRegistry.from_config(config.input.class_names)
        lookup = SequenceStrLookup(discovery.images)

        images_by_rel: dict[str, ImageRecord] = {}
        img_splits: dict[str, str] = {}
        missing_refs: list[str] = []
        orphan_annotations: list[dict[str, Any]] = []

        # Pre-collect image splits & metadata from COCO JSONs
        parsed_files: list[tuple[str, dict[str, Any]]] = []
        for rel_json in selected_files:
            try:
                with open(dataset_root / rel_json, encoding="utf-8") as fh:
                    raw = fh.read()
                if not raw.strip():
                    diagnostics.append(
                        ParseDiagnostic(
                            code="empty_annotation_file",
                            severity=Severity.high,
                            message="COCO JSON file is empty.",
                            source_file=rel_json,
                        )
                    )
                    continue
                data = json.loads(raw)
                if not _is_coco_json_dict(data):
                    diagnostics.append(
                        ParseDiagnostic(
                            code="invalid_json",
                            severity=Severity.critical,
                            message="File is missing required COCO keys (images, annotations, categories).",
                            source_file=rel_json,
                        )
                    )
                    continue
                parsed_files.append((rel_json, data))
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
            except OSError as exc:
                diagnostics.append(
                    ParseDiagnostic(
                        code="annotation_unreadable",
                        severity=Severity.critical,
                        message=str(exc),
                        source_file=rel_json,
                    )
                )

        # First pass to extract split hints
        for rel_json, data in parsed_files:
            stem_low = Path(rel_json).stem.lower()
            split_hint = next((sp for sp in ("train", "val", "test") if sp in stem_low), None)
            for img_entry in data.get("images", []):
                if not isinstance(img_entry, dict):
                    continue
                fname = str(img_entry.get("file_name") or "")
                resolved = _resolve_coco_image_path(fname, rel_json, lookup, dataset_root)
                if resolved:
                    if isinstance(img_entry.get("split"), str):
                        img_splits[resolved] = str(img_entry["split"]).lower()
                    elif split_hint and len(parsed_files) > 1:
                        img_splits[resolved] = split_hint

        split_status, split_map, split_warnings = resolve_splits_for_paths(
            discovery.images, config.splits, metadata_splits=img_splits or None
        )

        selected_discovered = (
            discovery.images[:max_images] if max_images is not None else discovery.images
        )
        selected_set = set(selected_discovered)

        def _ensure_image(rel_path: str, ann_rel: str | None, pair_status: PairStatus) -> ImageRecord:
            if rel_path in images_by_rel:
                return images_by_rel[rel_path]
            split_val, split_src = split_map.get(rel_path, (None, "none"))
            probe = probe_image_file(
                dataset_root / rel_path,
                verify_pixel_decode=config.analysis.verify_pixel_decode,
                compute_sha256=config.analysis.compute_sha256,
            )
            rec = build_image_record(
                dataset_root=dataset_root,
                image_rel=rel_path,
                annotation_rel=ann_rel,
                pair_status=pair_status,
                split=split_val,
                split_source=split_src,
                probe=probe,
            )
            images_by_rel[rel_path] = rec
            return rec

        matched_rel_set: set[str] = set()

        for rel_json, data in parsed_files:
            cat_by_id: dict[Any, str] = {}
            for cat in data.get("categories", []):
                if not isinstance(cat, dict):
                    continue
                cid = cat.get("id")
                cname = str(cat.get("name") or "").strip()
                if cid is not None and cname:
                    cat_by_id[cid] = cname
                    registry.register(cname, cid)

            img_id_to_rel: dict[Any, str] = {}
            seen_coco_img_ids: set[Any] = set()
            for img_entry in data.get("images", []):
                if not isinstance(img_entry, dict):
                    continue
                coco_img_id = img_entry.get("id")
                fname = str(img_entry.get("file_name") or "")
                if coco_img_id in seen_coco_img_ids:
                    diagnostics.append(
                        ParseDiagnostic(
                            code="duplicate_image_id",
                            severity=Severity.high,
                            message=f"Duplicate COCO image.id '{coco_img_id}' in '{rel_json}'.",
                            source_file=rel_json,
                        )
                    )
                seen_coco_img_ids.add(coco_img_id)

                resolved = _resolve_coco_image_path(fname, rel_json, lookup, dataset_root)
                if resolved is None:
                    missing_refs.append(fname)
                    diagnostics.append(
                        ParseDiagnostic(
                            code="missing_image",
                            severity=Severity.critical,
                            message=f"COCO image entry id={coco_img_id} references missing file '{fname}'.",
                            source_file=rel_json,
                            image_path=fname or None,
                        )
                    )
                    # Still create a missing ImageRecord when not sampling out
                    if max_images is None and fname:
                        miss_id = make_image_id(fname)
                        images_by_rel[fname] = ImageRecord(
                            image_id=miss_id,
                            relative_path=fname,
                            absolute_path=str(dataset_root / fname),
                            readable=False,
                            read_error="Referenced image file does not exist.",
                            annotation_file=rel_json,
                            pair_status=PairStatus.matched,
                        )
                        img_id_to_rel[coco_img_id] = fname
                    continue

                if max_images is not None and resolved not in selected_set:
                    continue

                matched_rel_set.add(resolved)
                img_id_to_rel[coco_img_id] = resolved
                rec = _ensure_image(resolved, rel_json, PairStatus.matched)
                rec.metadata["coco_image_id"] = coco_img_id
                iw = safe_parse_int(img_entry.get("width"))
                ih = safe_parse_int(img_entry.get("height"))
                if iw is not None and ih is not None:
                    rec.metadata["annotation_size"] = {"width": iw, "height": ih}
                if fname:
                    rec.metadata["annotation_image_ref"] = fname

            seen_ann_ids: set[Any] = set()
            images_with_anns: set[str] = set()
            for idx, ann in enumerate(data.get("annotations", [])):
                if not isinstance(ann, dict):
                    continue
                ann_id = ann.get("id")
                coco_img_id = ann.get("image_id")
                target_rel = img_id_to_rel.get(coco_img_id)
                if target_rel is None:
                    orphan_annotations.append(
                        {"annotation_file": rel_json, "annotation_id": ann_id, "image_id": coco_img_id}
                    )
                    diagnostics.append(
                        ParseDiagnostic(
                            code="annotation_without_image",
                            severity=Severity.high,
                            message=f"COCO annotation id={ann_id} references unknown/missing image_id={coco_img_id}.",
                            source_file=rel_json,
                        )
                    )
                    continue

                rec = images_by_rel[target_rel]
                images_with_anns.add(target_rel)
                obj_id = make_object_id(rec.image_id, rel_json, f"coco_{ann_id if ann_id is not None else idx}")

                if ann_id is not None:
                    if ann_id in seen_ann_ids:
                        diagnostics.append(
                            ParseDiagnostic(
                                code="duplicate_object_id",
                                severity=Severity.high,
                                message=f"Duplicate COCO annotation id '{ann_id}' in '{rel_json}'.",
                                source_file=rel_json,
                                image_path=target_rel,
                                object_id=obj_id,
                            )
                        )
                    seen_ann_ids.add(ann_id)

                cat_id = ann.get("category_id")
                if cat_id in cat_by_id:
                    class_name = cat_by_id[cat_id]
                else:
                    class_name = f"<unknown_category_{cat_id}>"
                    diagnostics.append(
                        ParseDiagnostic(
                            code="unknown_class",
                            severity=Severity.high,
                            message=f"COCO annotation id={ann_id} references unknown category_id={cat_id}.",
                            source_file=rel_json,
                            image_path=target_rel,
                            object_id=obj_id,
                        )
                    )
                registry.register(class_name, cat_id)

                bbox_xyxy: list[float] | None = None
                raw_bbox = ann.get("bbox")
                if isinstance(raw_bbox, list) and len(raw_bbox) == 4:
                    vals = [safe_parse_float(v) for v in raw_bbox]
                    if any(v is None for v in vals):
                        diagnostics.append(
                            ParseDiagnostic(
                                code="invalid_annotation_row",
                                severity=Severity.high,
                                message=f"COCO annotation id={ann_id} has non-numeric bbox.",
                                source_file=rel_json,
                                image_path=target_rel,
                                object_id=obj_id,
                            )
                        )
                    else:
                        bx, by, bw, bh = [float(v) for v in vals if v is not None]
                        bbox_xyxy = [bx, by, bx + bw, by + bh]

                polygon_pts: list[list[float]] | None = None
                all_polygons: list[list[list[float]]] | None = None
                mask_ref: str | None = None
                ann_type = AnnotationType.bbox if bbox_xyxy is not None else AnnotationType.unsupported
                attrs: dict[str, Any] = {}
                if "iscrowd" in ann:
                    attrs["iscrowd"] = ann["iscrowd"]
                if "area" in ann:
                    attrs["declared_area"] = ann["area"]

                seg = ann.get("segmentation")
                if isinstance(seg, list) and seg:
                    parsed_polys: list[list[list[float]]] = []
                    for poly_flat in seg:
                        if not isinstance(poly_flat, list):
                            continue
                        if len(poly_flat) % 2 != 0:
                            diagnostics.append(
                                ParseDiagnostic(
                                    code="invalid_annotation_row",
                                    severity=Severity.high,
                                    message=f"COCO polygon segmentation has odd coordinate count ({len(poly_flat)}).",
                                    source_file=rel_json,
                                    image_path=target_rel,
                                    object_id=obj_id,
                                )
                            )
                            continue
                        pts: list[list[float]] = []
                        for i in range(0, len(poly_flat), 2):
                            px = safe_parse_float(poly_flat[i])
                            py = safe_parse_float(poly_flat[i + 1])
                            if px is not None and py is not None:
                                pts.append([px, py])
                        parsed_polys.append(pts)
                    if parsed_polys:
                        polygon_pts = parsed_polys[0]
                        all_polygons = parsed_polys
                        ann_type = AnnotationType.polygon
                        if bbox_xyxy is None:
                            bbox_xyxy = bbox_from_polygon(polygon_pts)
                elif isinstance(seg, dict):
                    ann_type = AnnotationType.mask
                    mask_ref = f"{rel_json}#annotation:{ann_id if ann_id is not None else idx}"
                    rle_area, rle_method = _decode_rle_area(seg)
                    attrs["rle_area"] = rle_area
                    attrs["rle_method"] = rle_method
                    attrs["rle_size"] = seg.get("size")
                    if rle_method == "compressed_rle_no_pycocotools":
                        diagnostics.append(
                            ParseDiagnostic(
                                code="pycocotools_not_installed",
                                severity=Severity.info,
                                info_category=InfoCategory.unknown_not_assessed,
                                message="Compressed RLE mask present; install optional 'diqp[coco]' (pycocotools) to compute RLE mask area.",
                                source_file=rel_json,
                                image_path=target_rel,
                                object_id=obj_id,
                            )
                        )

                rec.annotations.append(
                    ObjectAnnotationRecord(
                        object_id=obj_id,
                        image_id=rec.image_id,
                        class_name=class_name,
                        original_class_id=cat_id,
                        bbox_xyxy=bbox_xyxy,
                        polygon=polygon_pts,
                        polygons=all_polygons,
                        mask_ref=mask_ref,
                        annotation_type=ann_type,
                        source_annotation_id=str(ann_id) if ann_id is not None else None,
                        source_file=rel_json,
                        attributes=attrs,
                    )
                )

            for rel_path in matched_rel_set:
                if rel_path in images_by_rel and rel_path not in images_with_anns:
                    images_by_rel[rel_path].metadata["zero_objects_in_annotation"] = True

        # Include any discovered images not referenced in COCO JSON
        unmatched_images: list[str] = []
        for img_rel in selected_discovered:
            if img_rel not in images_by_rel:
                unmatched_images.append(img_rel)
                _ensure_image(img_rel, None, PairStatus.image_without_annotation)

        ordered_images = [images_by_rel[k] for k in sorted(images_by_rel.keys())]
        class_defs, name_to_id = registry.finalize()
        apply_class_ids(ordered_images, name_to_id)

        pairing = PairingSummary(
            pairing_mode="coco_manifest",
            total_images=len(discovery.images),
            total_annotation_files=len(selected_files),
            matched_pairs=len(matched_rel_set),
            images_without_annotation=len(unmatched_images),
            annotations_without_image=len(missing_refs) + len(orphan_annotations),
            unmatched_images=unmatched_images,
            unmatched_annotations=missing_refs,
        )
        manifest = DatasetManifest(
            dataset_root=str(dataset_root),
            detected_format=self.format_name,
            confidence=0.96,
            support_level=SupportLevel.full,
            layout_type=discovery.layout_type,  # type: ignore[arg-type]
            nested_directories=discovery.directories,
            source_groups=sorted({img.source_group for img in ordered_images}),
            split_status=split_status,
            split_warnings=split_warnings,
            pairing=pairing,
            classes_detected=[c.class_name for c in class_defs],
            missing_image_references=missing_refs,
            assumptions=["COCO bbox [x, y, w, h] converted to pixel xyxy."],
            skipped_external_symlinks=discovery.skipped_external_symlinks,
            diagnostics=diagnostics,
        )
        fp_entries = [(img.relative_path, img.sha256, img.file_size) for img in ordered_images]
        return CanonicalDataset(
            manifest=manifest,
            classes=class_defs,
            images=ordered_images,
            orphan_annotations=orphan_annotations,
            diagnostics=diagnostics,
            dataset_fingerprint=compute_dataset_fingerprint(fp_entries),
            sampled=max_images is not None and max_images < len(discovery.images),
            total_discovered_images=len(discovery.images),
        )

    def validate_source(self, source_file: Path) -> list[ParseDiagnostic]:
        try:
            with open(source_file, encoding="utf-8") as fh:
                data = json.load(fh)
            if not _is_coco_json_dict(data):
                return [
                    ParseDiagnostic(
                        code="invalid_json",
                        severity=Severity.critical,
                        message="Missing COCO keys ('images', 'annotations', 'categories').",
                        source_file=source_file.name,
                    )
                ]
            return []
        except Exception as exc:
            return [
                ParseDiagnostic(
                    code="invalid_json",
                    severity=Severity.critical,
                    message=str(exc),
                    source_file=source_file.name,
                )
            ]
