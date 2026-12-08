"""Format adapter registry and content-based format auto-detection."""

from __future__ import annotations

from pathlib import Path

from diqp.adapters.base import BaseAdapter, MappingRequiredError
from diqp.adapters.coco import CocoAdapter
from diqp.adapters.custom_xml import CustomXmlAdapter
from diqp.adapters.cvat import CvatXmlAdapter
from diqp.adapters.labelme_json import LabelMeJsonAdapter
from diqp.adapters.labelme_xml import LabelMeXmlAdapter
from diqp.adapters.voc_xml import VocXmlAdapter
from diqp.adapters.yolo_detect import YoloDetectAdapter
from diqp.adapters.yolo_segment import YoloSegmentAdapter
from diqp.config.models import DiqpConfig
from diqp.core.discovery import DiscoveryResult
from diqp.core.schemas import DetectionCandidate, DetectionResult
from diqp.core.xml_inspector import inspect_xml_schema

_ADAPTERS: dict[str, BaseAdapter] = {
    "coco": CocoAdapter(),
    "voc_xml": VocXmlAdapter(),
    "labelme_xml": LabelMeXmlAdapter(),
    "cvat_xml": CvatXmlAdapter(),
    "custom_xml": CustomXmlAdapter(),
    "labelme_json": LabelMeJsonAdapter(),
    "yolo_detect": YoloDetectAdapter(),
    "yolo_segment": YoloSegmentAdapter(),
}

# Suggested detection order per build_guide Section 2.2
_DETECTION_ORDER = (
    "coco",
    "voc_xml",
    "labelme_xml",
    "cvat_xml",
    "custom_xml",
    "labelme_json",
    "yolo_detect",
    "yolo_segment",
)


def get_adapter(format_name: str) -> BaseAdapter:
    """Look up a registered adapter by canonical format name."""
    if format_name not in _ADAPTERS:
        raise ValueError(
            f"Unsupported format '{format_name}'. Available formats: {', '.join(sorted(_ADAPTERS))}"
        )
    return _ADAPTERS[format_name]


def list_supported_formats() -> list[str]:
    """Return supported adapter format names."""
    return list(_DETECTION_ORDER)


def detect_format(
    dataset_root: Path,
    discovery: DiscoveryResult,
    config: DiqpConfig | None = None,
) -> DetectionResult:
    """Detect dataset annotation format using file contents and directory structure.

    Never silently selects a parser when confidence is low or candidates are ambiguous.
    """
    xml_schema = (
        inspect_xml_schema(dataset_root, discovery.xml_files, max_samples=20).to_dict()
        if discovery.xml_files
        else None
    )

    if config is not None and config.input.format != "auto":
        adapter = get_adapter(config.input.format)
        cand = adapter.detect(dataset_root, discovery, config)
        if cand.requires_mapping:
            return DetectionResult(
                status="requires_mapping",
                selected_format=config.input.format,
                selected_confidence=cand.confidence,
                candidates=[cand],
                message=cand.reason,
                xml_schema_summary=xml_schema,
            )
        return DetectionResult(
            status="detected",
            selected_format=config.input.format,
            selected_confidence=max(cand.confidence, 0.8),
            candidates=[cand],
            message=f"Format explicitly configured as '{config.input.format}'.",
            xml_schema_summary=xml_schema,
        )

    candidates: list[DetectionCandidate] = []
    for fmt_name in _DETECTION_ORDER:
        cand = _ADAPTERS[fmt_name].detect(dataset_root, discovery, config)
        if cand.confidence > 0.0 or cand.requires_mapping:
            candidates.append(cand)

    if not candidates:
        return DetectionResult(
            status="unknown",
            selected_format=None,
            selected_confidence=0.0,
            candidates=[],
            message="No supported annotation files or signatures were detected.",
            xml_schema_summary=xml_schema,
        )

    candidates.sort(key=lambda c: c.confidence, reverse=True)
    top = candidates[0]

    # If the top candidate explicitly requires custom XML mapping, surface that directly
    if top.requires_mapping:
        return DetectionResult(
            status="requires_mapping",
            selected_format=top.format_name,
            selected_confidence=top.confidence,
            candidates=candidates,
            message=top.reason,
            xml_schema_summary=xml_schema,
        )

    # Check if an XML mapping-required candidate is the only XML match when confidence is low
    if top.confidence < 0.60:
        req_map = next((c for c in candidates if c.requires_mapping), None)
        if req_map is not None:
            return DetectionResult(
                status="requires_mapping",
                selected_format=req_map.format_name,
                selected_confidence=req_map.confidence,
                candidates=candidates,
                message=req_map.reason,
                xml_schema_summary=xml_schema,
            )
        return DetectionResult(
            status="unknown",
            selected_format=None,
            selected_confidence=top.confidence,
            candidates=candidates,
            message=(
                f"Top candidate '{top.format_name}' has low confidence ({top.confidence:.2f} < 0.60). "
                "Specify input.format explicitly."
            ),
            xml_schema_summary=xml_schema,
        )

    if len(candidates) >= 2:
        second = candidates[1]
        if second.confidence >= 0.50 and (top.confidence - second.confidence) < 0.15:
            return DetectionResult(
                status="ambiguous",
                selected_format=None,
                selected_confidence=top.confidence,
                candidates=candidates,
                message=(
                    f"Ambiguous format candidates: '{top.format_name}' ({top.confidence:.2f}) vs "
                    f"'{second.format_name}' ({second.confidence:.2f}). Specify --format explicitly."
                ),
                xml_schema_summary=xml_schema,
            )

    return DetectionResult(
        status="detected",
        selected_format=top.format_name,
        selected_confidence=top.confidence,
        candidates=candidates,
        message=top.reason,
        xml_schema_summary=xml_schema,
    )


__all__ = [
    "BaseAdapter",
    "MappingRequiredError",
    "detect_format",
    "get_adapter",
    "list_supported_formats",
]
