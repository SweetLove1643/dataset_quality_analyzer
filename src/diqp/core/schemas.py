"""Canonical internal schemas for DIQP datasets, diagnostics, findings, and manifests."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class InfoCategory(StrEnum):
    """Information classification per build_guide Section 21.4."""

    measured_fact = "measured_fact"
    verified_structural_issue = "verified_structural_issue"
    statistical_observation = "statistical_observation"
    heuristic_review_candidate = "heuristic_review_candidate"
    model_disagreement = "model_disagreement"
    recommendation = "recommendation"
    unknown_not_assessed = "unknown_not_assessed"


class FindingCategory(StrEnum):
    """Finding category per build_guide Section 4.3."""

    structural = "structural"
    annotation = "annotation"
    visual = "visual"
    distribution = "distribution"
    leakage = "leakage"
    model = "model"


class Severity(StrEnum):
    """Urgency of a finding (distinct from confidence)."""

    critical = "critical"
    high = "high"
    medium = "medium"
    low = "low"
    info = "info"


class SplitStatus(StrEnum):
    """Dataset logical split status per build_guide Section 17."""

    not_provided = "not_provided"
    present = "present"
    ambiguous = "ambiguous"


class PairStatus(StrEnum):
    """Image/annotation pairing outcome."""

    matched = "matched"
    image_without_annotation = "image_without_annotation"
    annotation_without_image = "annotation_without_image"
    ambiguous_pair = "ambiguous_pair"
    dataset_level_annotation = "dataset_level_annotation"


class AnnotationType(StrEnum):
    """Canonical object annotation geometry type."""

    bbox = "bbox"
    polygon = "polygon"
    mask = "mask"
    point = "point"
    line = "line"
    unsupported = "unsupported"


class SupportLevel(StrEnum):
    """Format support level."""

    full = "full"
    partial = "partial"
    requires_mapping = "requires_mapping"
    unsupported = "unsupported"


class ParseDiagnostic(BaseModel):
    """Traceable parser or pairing diagnostic emitted during ingestion."""

    code: str
    severity: Severity = Severity.high
    info_category: InfoCategory = InfoCategory.verified_structural_issue
    message: str
    source_file: str | None = None
    image_path: str | None = None
    source_line: int | None = None
    object_id: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class ObjectAnnotationRecord(BaseModel):
    """Canonical object-level annotation record (pixel coordinates)."""

    object_id: str
    image_id: str
    class_id: int | None = None
    class_name: str
    original_class_id: int | str | None = None
    bbox_xyxy: list[float] | None = None
    polygon: list[list[float]] | None = None
    polygons: list[list[list[float]]] | None = None
    mask_ref: str | None = None
    annotation_type: AnnotationType
    group_id: str | int | None = None
    source_annotation_id: str | None = None
    source_file: str
    source_line: int | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)
    diagnostics: list[str] = Field(default_factory=list)


class ImageRecord(BaseModel):
    """Canonical image-level record."""

    image_id: str
    relative_path: str
    absolute_path: str
    width: int | None = None
    height: int | None = None
    channels: int | None = None
    image_format: str | None = None
    readable: bool = True
    read_error: str | None = None
    file_size: int | None = None
    sha256: str | None = None
    split: str | None = None
    split_source: str = "none"
    source_group: str = "root"
    relative_dir: str = ""
    capture_group: str | None = None
    annotation_file: str | None = None
    pair_status: PairStatus = PairStatus.image_without_annotation
    image_labels: list[str] = Field(default_factory=list)
    annotations: list[ObjectAnnotationRecord] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ClassDefinition(BaseModel):
    """Canonical class registry entry."""

    class_id: int
    class_name: str
    original_ids: list[str] = Field(default_factory=list)


class PairingSummary(BaseModel):
    """Summary of image/annotation pairing across the dataset."""

    pairing_mode: str
    total_images: int = 0
    total_annotation_files: int = 0
    matched_pairs: int = 0
    images_without_annotation: int = 0
    annotations_without_image: int = 0
    ambiguous_pairs: int = 0
    unmatched_images: list[str] = Field(default_factory=list)
    unmatched_annotations: list[str] = Field(default_factory=list)
    ambiguous_details: list[dict[str, Any]] = Field(default_factory=list)


class DetectionCandidate(BaseModel):
    """Format detection candidate returned by an adapter."""

    format_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    support_level: SupportLevel = SupportLevel.full
    reason: str
    files_inspected: int = 0
    assumptions: list[str] = Field(default_factory=list)
    requires_mapping: bool = False
    details: dict[str, Any] = Field(default_factory=dict)


class DetectionResult(BaseModel):
    """Aggregate format detection outcome."""

    status: Literal["detected", "ambiguous", "requires_mapping", "unknown"]
    selected_format: str | None = None
    selected_confidence: float = 0.0
    candidates: list[DetectionCandidate] = Field(default_factory=list)
    message: str = ""
    xml_schema_summary: dict[str, Any] | None = None


class DatasetManifest(BaseModel):
    """Inspection manifest produced by an adapter without modifying source data."""

    dataset_root: str
    detected_format: str
    confidence: float = Field(ge=0.0, le=1.0)
    support_level: SupportLevel
    layout_type: Literal["flat", "nested", "mixed"]
    nested_directories: list[str] = Field(default_factory=list)
    source_groups: list[str] = Field(default_factory=list)
    split_status: SplitStatus = SplitStatus.not_provided
    split_warnings: list[str] = Field(default_factory=list)
    pairing: PairingSummary
    classes_detected: list[str] = Field(default_factory=list)
    unsupported_annotation_types: list[str] = Field(default_factory=list)
    missing_image_references: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    skipped_external_symlinks: list[str] = Field(default_factory=list)
    xml_schema_summary: dict[str, Any] | None = None
    diagnostics: list[ParseDiagnostic] = Field(default_factory=list)


class CanonicalDataset(BaseModel):
    """Complete normalized in-memory dataset representation."""

    manifest: DatasetManifest
    classes: list[ClassDefinition] = Field(default_factory=list)
    images: list[ImageRecord] = Field(default_factory=list)
    orphan_annotations: list[dict[str, Any]] = Field(default_factory=list)
    diagnostics: list[ParseDiagnostic] = Field(default_factory=list)
    dataset_fingerprint: str = ""
    sampled: bool = False
    total_discovered_images: int = 0


class FindingRecord(BaseModel):
    """Consistent finding schema per build_guide Sections 4.3 and 21.4."""

    finding_id: str
    category: FindingCategory
    info_category: InfoCategory
    type: str
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    image_id: str | None = None
    image_path: str | None = None
    object_id: str | None = None
    class_name: str | None = None
    source_file: str | None = None
    source_line: int | None = None
    evidence: dict[str, Any] = Field(default_factory=dict)
    explanation: str
    limitations: str = ""
    recommended_action: str
    status: str = "new"
    review_decision: str | None = None


class ModuleExecutionStatus(BaseModel):
    """Execution status of an individual analysis module."""

    module_id: str
    name: str
    status: Literal["completed", "skipped", "failed"]
    reason: str = ""
    duration_seconds: float = 0.0


class QualityDimension(BaseModel):
    """Independent quality dimension (never collapsed into an opaque global score)."""

    dimension_id: str
    title: str
    status: Literal["assessed", "not_applicable", "not_run", "not_supplied"]
    label: str
    summary: str
    indicators: list[dict[str, Any]] = Field(default_factory=list)
    numerator: int | float | None = None
    denominator: int | float | None = None
    ratio: float | None = None
    threshold_note: str = ""
    confidence: str = "deterministic"
    limitations: str = ""


class RecommendationItem(BaseModel):
    """Actionable non-destructive recommendation per build_guide Section 21.6."""

    title: str
    observation: str
    evidence: list[str]
    interpretation: str
    suggested_human_action: str
    tool_action: str = "None. Source data remains unchanged."


class RunManifest(BaseModel):
    """Immutable run provenance manifest written to workspace/runs/<run_id>/manifest.json."""

    run_id: str
    created_at_utc: str
    tool_version: str
    schema_version: str
    command: str
    dataset_root: str
    workspace_dir: str
    dataset_fingerprint: str
    adapter_name: str
    format_detected: str
    support_level: SupportLevel
    split_status: SplitStatus
    sampled: bool = False
    python_version: str
    platform: str
    package_versions: dict[str, str] = Field(default_factory=dict)
    compute_device: str = "cpu"
    encoder_info: dict[str, Any] | None = None
    total_images_discovered: int = 0
    total_images_processed: int = 0
    total_objects_processed: int = 0
    modules: list[ModuleExecutionStatus] = Field(default_factory=list)
    status: Literal["completed", "completed_with_errors", "failed"] = "completed"
    duration_seconds: float = 0.0
