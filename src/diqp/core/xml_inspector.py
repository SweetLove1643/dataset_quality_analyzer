"""Safe XML schema discovery and sanitized structure preview (Section 20.4)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lxml import etree


def make_secure_xml_parser() -> etree.XMLParser:
    """Create a hardened lxml XMLParser that blocks DTD/entity/network expansion."""
    return etree.XMLParser(
        resolve_entities=False,
        no_network=True,
        load_dtd=False,
        huge_tree=False,
        remove_comments=True,
    )


def _local_tag(tag: Any) -> str:
    if not isinstance(tag, str):
        return str(tag)
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _classify_scalar(text: str | None) -> str:
    if text is None:
        return "empty"
    stripped = text.strip()
    if not stripped:
        return "empty"
    try:
        int(stripped)
        return "int"
    except ValueError:
        pass
    try:
        float(stripped)
        return "float"
    except ValueError:
        pass
    if "," in stripped or ";" in stripped or " " in stripped:
        return "delimited_str"
    return "str"


@dataclass(slots=True)
class XmlSchemaSummary:
    """Sanitized summary of XML files discovered in a dataset."""

    files_inspected: int = 0
    parse_errors: list[dict[str, Any]] = field(default_factory=list)
    root_tags: dict[str, int] = field(default_factory=dict)
    element_counts: dict[str, int] = field(default_factory=dict)
    value_types: dict[str, set[str]] = field(default_factory=dict)
    attributes_seen: dict[str, set[str]] = field(default_factory=dict)
    detected_dialect: str = "empty_or_invalid"
    has_boxes: bool = False
    has_polygons: bool = False
    candidate_object_paths: list[str] = field(default_factory=list)
    candidate_class_fields: list[str] = field(default_factory=list)
    candidate_bbox_fields: list[str] = field(default_factory=list)
    candidate_polygon_fields: list[str] = field(default_factory=list)
    candidate_filename_fields: list[str] = field(default_factory=list)
    candidate_dimension_fields: list[str] = field(default_factory=list)
    compact_tree_preview: str = ""
    suggested_mapping_yaml: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize into JSON-safe dictionary without leaking raw file content."""
        return {
            "files_inspected": self.files_inspected,
            "parse_errors": self.parse_errors,
            "root_tags": self.root_tags,
            "detected_dialect": self.detected_dialect,
            "has_boxes": self.has_boxes,
            "has_polygons": self.has_polygons,
            "candidate_object_paths": self.candidate_object_paths,
            "candidate_class_fields": self.candidate_class_fields,
            "candidate_bbox_fields": self.candidate_bbox_fields,
            "candidate_polygon_fields": self.candidate_polygon_fields,
            "candidate_filename_fields": self.candidate_filename_fields,
            "candidate_dimension_fields": self.candidate_dimension_fields,
            "compact_tree_preview": self.compact_tree_preview,
            "suggested_mapping_yaml": self.suggested_mapping_yaml,
        }


def _walk_element(
    elem: etree._Element,
    prefix: str,
    depth: int,
    max_depth: int,
    element_counts: Counter[str],
    value_types: dict[str, set[str]],
    attributes_seen: dict[str, set[str]],
) -> None:
    if depth > max_depth:
        return
    tag = _local_tag(elem.tag)
    path = f"{prefix}/{tag}" if prefix else tag
    element_counts[path] += 1

    if elem.attrib:
        attrs = attributes_seen.setdefault(path, set())
        for attr_name in elem.attrib:
            attrs.add(str(attr_name))

    children = [child for child in elem if isinstance(child.tag, str)]
    if not children:
        vtype = _classify_scalar(elem.text)
        value_types.setdefault(path, set()).add(vtype)
    else:
        for child in children:
            _walk_element(
                child,
                path,
                depth + 1,
                max_depth,
                element_counts,
                value_types,
                attributes_seen,
            )


def _render_compact_tree(
    element_counts: Counter[str],
    value_types: dict[str, set[str]],
    attributes_seen: dict[str, set[str]],
    max_lines: int = 45,
) -> str:
    if not element_counts:
        return "<no valid XML elements>"
    lines: list[str] = []
    for path in sorted(element_counts.keys()):
        depth = path.count("/")
        indent = "  " * depth
        tag = path.rsplit("/", 1)[-1]
        count = element_counts[path]
        attrs = sorted(attributes_seen.get(path, ()))
        attr_str = f" [@{', @'.join(attrs)}]" if attrs else ""
        types = sorted(value_types.get(path, ()))
        type_str = f" : {'|'.join(types)}" if types else ""
        lines.append(f"{indent}<{tag}>{attr_str} (count={count}){type_str}")
        if len(lines) >= max_lines:
            lines.append("  ... (truncated)")
            break
    return "\n".join(lines)


def inspect_xml_schema(
    dataset_root: Path,
    xml_paths: Sequence[str],
    *,
    max_samples: int = 20,
    max_depth: int = 6,
) -> XmlSchemaSummary:
    """Inspect a sample of XML files and return a sanitized schema description."""
    parser = make_secure_xml_parser()
    root_counter: Counter[str] = Counter()
    element_counts: Counter[str] = Counter()
    value_types: dict[str, set[str]] = {}
    attributes_seen: dict[str, set[str]] = {}
    parse_errors: list[dict[str, Any]] = []

    has_voc_bndbox = False
    has_voc_size = False
    has_labelme_imagesize = False
    has_labelme_polygon = False
    has_any_polygon = False
    has_any_box = False

    sample_paths = list(xml_paths[:max_samples])
    for rel_xml in sample_paths:
        abs_xml = dataset_root / rel_xml
        try:
            with open(abs_xml, "rb") as fh:
                raw = fh.read()
            if not raw.strip():
                parse_errors.append({"file": rel_xml, "error": "Empty XML file"})
                continue
            tree_root = etree.fromstring(raw, parser=parser)
        except Exception as exc:
            parse_errors.append({"file": rel_xml, "error": str(exc)})
            continue

        root_tag = _local_tag(tree_root.tag)
        root_counter[root_tag] += 1
        for obj_el in tree_root.findall(".//object"):
            type_txt = (obj_el.findtext("type") or "").strip().lower()
            if type_txt == "bounding_box":
                has_any_box = True
        _walk_element(
            tree_root,
            "",
            0,
            max_depth,
            element_counts,
            value_types,
            attributes_seen,
        )

    all_paths = sorted(element_counts.keys())
    for path in all_paths:
        low = path.lower()
        leaf = low.rsplit("/", 1)[-1]
        if low.endswith("/bndbox") and all(
            f"{path}/{c}" in element_counts for c in ("xmin", "ymin", "xmax", "ymax")
        ):
            has_voc_bndbox = True
            has_any_box = True
        if low.endswith("/imagesize") and (
            f"{path}/nrows" in element_counts or f"{path}/ncols" in element_counts
        ):
            has_labelme_imagesize = True
        if low.endswith("/size") and (
            f"{path}/width" in element_counts or f"{path}/height" in element_counts
        ):
            has_voc_size = True
        if low.endswith("/polygon/pt") or (
            low.endswith("/polygon") and f"{path}/pt/x" in element_counts
        ):
            has_labelme_polygon = True
            has_any_polygon = True
        if leaf in {"bndbox", "bbox", "box", "rect", "rectangle"}:
            has_any_box = True
        if leaf in {"polygon", "poly", "points", "segmentation"}:
            has_any_polygon = True

    candidate_objects = [
        p
        for p in all_paths
        if p.rsplit("/", 1)[-1].lower() in {"object", "obj", "item", "shape", "annotation", "box"}
        and "/" in p
    ]
    candidate_class = [
        p
        for p in all_paths
        if p.rsplit("/", 1)[-1].lower() in {"name", "label", "class", "category", "classname"}
    ]
    candidate_bbox = [
        p
        for p in all_paths
        if any(
            seg in {"bndbox", "bbox", "box", "xmin", "ymin", "xmax", "ymax", "width", "height"}
            for seg in p.lower().split("/")[1:]
        )
        and p.rsplit("/", 1)[-1].lower() not in {"width", "height"}
    ]
    candidate_polygon = [
        p
        for p in all_paths
        if any(seg in {"polygon", "poly", "pt", "points", "segmentation"} for seg in p.lower().split("/")[1:])
    ]
    candidate_filename = [
        p
        for p in all_paths
        if p.rsplit("/", 1)[-1].lower() in {"filename", "imagepath", "file", "image", "path"}
    ]
    candidate_dims = [
        p
        for p in all_paths
        if p.rsplit("/", 1)[-1].lower() in {"width", "height", "nrows", "ncols", "depth"}
    ]

    if not root_counter:
        dialect = "empty_or_invalid"
    elif "annotations" in root_counter and "annotations/image" in element_counts:
        dialect = "cvat_xml"
        if "annotations/image/box" in element_counts:
            has_any_box = True
        if "annotations/image/polygon" in element_counts:
            has_any_polygon = True
    elif "annotation" in root_counter and has_labelme_imagesize or (
        "annotation" in root_counter and has_labelme_polygon and not has_voc_bndbox
    ):
        dialect = "labelme_xml"
    elif "annotation" in root_counter and (has_voc_bndbox or (has_voc_size and not has_labelme_imagesize)):
        dialect = "voc_xml"
    else:
        dialect = "custom_xml"

    suggested_yaml: str | None = None
    if dialect == "custom_xml" and root_counter:
        top_root = root_counter.most_common(1)[0][0]
        obj_xpath = f".//{candidate_objects[0].rsplit('/', 1)[-1]}" if candidate_objects else ".//object"
        cls_xpath = candidate_class[0].rsplit("/", 1)[-1] if candidate_class else "name"
        fn_xpath = candidate_filename[0].split("/", 1)[-1] if candidate_filename else "filename"
        suggested_yaml = (
            "input:\n"
            "  format: custom_xml\n"
            "  xml_mapping:\n"
            f"    root_tag: \"{top_root}\"\n"
            f"    filename_xpath: \"{fn_xpath}\"\n"
            f"    object_xpath: \"{obj_xpath}\"\n"
            f"    class_name_xpath: \"{cls_xpath}\"\n"
            "    bbox:\n"
            "      format: xyxy  # or xywh / normalized_xyxy / normalized_xywh\n"
            "      xmin_xpath: \"bndbox/xmin\"\n"
            "      ymin_xpath: \"bndbox/ymin\"\n"
            "      xmax_xpath: \"bndbox/xmax\"\n"
            "      ymax_xpath: \"bndbox/ymax\"\n"
        )

    return XmlSchemaSummary(
        files_inspected=len(sample_paths),
        parse_errors=parse_errors,
        root_tags=dict(root_counter),
        element_counts=dict(element_counts),
        value_types=value_types,
        attributes_seen=attributes_seen,
        detected_dialect=dialect,
        has_boxes=has_any_box,
        has_polygons=has_any_polygon,
        candidate_object_paths=candidate_objects[:10],
        candidate_class_fields=candidate_class[:10],
        candidate_bbox_fields=candidate_bbox[:12],
        candidate_polygon_fields=candidate_polygon[:12],
        candidate_filename_fields=candidate_filename[:10],
        candidate_dimension_fields=candidate_dims[:10],
        compact_tree_preview=_render_compact_tree(element_counts, value_types, attributes_seen),
        suggested_mapping_yaml=suggested_yaml,
    )
