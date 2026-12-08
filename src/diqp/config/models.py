"""Pydantic configuration models and read-only workspace safety guards for DIQP."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class WorkspaceSafetyError(ValueError):
    """Raised when a workspace path is unsafe relative to the source dataset root."""


class ProjectConfig(BaseModel):
    """Top-level project identity and paths."""

    name: str = Field(default="dataset_project", min_length=1)
    task: Literal["auto", "detection", "instance_segmentation"] = "auto"
    dataset_root: Path
    output_dir: Path | None = None

    @field_validator("name")
    @classmethod
    def _strip_name(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("project.name cannot be blank")
        return cleaned


class XmlBboxMappingConfig(BaseModel):
    """XPath mapping for bounding boxes inside custom XML files."""

    format: Literal["xyxy", "xywh", "normalized_xyxy", "normalized_xywh"] = "xyxy"
    xmin_xpath: str | None = None
    ymin_xpath: str | None = None
    xmax_xpath: str | None = None
    ymax_xpath: str | None = None
    x_xpath: str | None = None
    y_xpath: str | None = None
    width_xpath: str | None = None
    height_xpath: str | None = None

    @model_validator(mode="after")
    def _validate_xpaths(self) -> XmlBboxMappingConfig:
        if self.format in ("xyxy", "normalized_xyxy"):
            missing = [
                name
                for name, val in (
                    ("xmin_xpath", self.xmin_xpath),
                    ("ymin_xpath", self.ymin_xpath),
                    ("xmax_xpath", self.xmax_xpath),
                    ("ymax_xpath", self.ymax_xpath),
                )
                if not val
            ]
            if missing:
                raise ValueError(
                    f"bbox format '{self.format}' requires fields: {', '.join(missing)}"
                )
        else:
            missing = [
                name
                for name, val in (
                    ("x_xpath", self.x_xpath),
                    ("y_xpath", self.y_xpath),
                    ("width_xpath", self.width_xpath),
                    ("height_xpath", self.height_xpath),
                )
                if not val
            ]
            if missing:
                raise ValueError(
                    f"bbox format '{self.format}' requires fields: {', '.join(missing)}"
                )
        return self


class XmlPolygonMappingConfig(BaseModel):
    """XPath mapping for polygons inside custom XML files."""

    container_xpath: str | None = None
    point_xpath: str | None = None
    x_xpath: str | None = None
    y_xpath: str | None = None
    points_string_xpath: str | None = None
    pair_delimiter: str = ";"
    coord_delimiter: str = ","

    @model_validator(mode="after")
    def _validate_polygon_mode(self) -> XmlPolygonMappingConfig:
        has_points_elements = bool(self.point_xpath and self.x_xpath and self.y_xpath)
        has_points_string = bool(self.points_string_xpath)
        if not (has_points_elements or has_points_string):
            raise ValueError(
                "polygon mapping requires either (point_xpath, x_xpath, y_xpath) "
                "or points_string_xpath"
            )
        return self


class XmlMappingConfig(BaseModel):
    """Explicit schema mapping for custom XML annotation dialects."""

    root_tag: str | None = None
    filename_xpath: str | None = None
    width_xpath: str | None = None
    height_xpath: str | None = None
    object_xpath: str = Field(..., min_length=1)
    class_name_xpath: str = Field(..., min_length=1)
    object_id_xpath: str | None = None
    group_id_xpath: str | None = None
    deleted_xpath: str | None = None
    bbox: XmlBboxMappingConfig | None = None
    polygon: XmlPolygonMappingConfig | None = None
    coordinate_mode: Literal["pixel", "normalized"] = "pixel"

    @model_validator(mode="after")
    def _validate_geometry_present(self) -> XmlMappingConfig:
        if self.bbox is None and self.polygon is None:
            raise ValueError("xml_mapping must define at least one of 'bbox' or 'polygon'")
        return self


def _normalize_extensions(exts: list[str]) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for ext in exts:
        cleaned = ext.strip().lower()
        if not cleaned:
            continue
        if not cleaned.startswith("."):
            cleaned = f".{cleaned}"
        if cleaned not in seen:
            seen.add(cleaned)
            normalized.append(cleaned)
    return normalized


class InputConfig(BaseModel):
    """Dataset discovery, format, pairing, and parsing options."""

    format: Literal[
        "auto",
        "labelme_json",
        "voc_xml",
        "labelme_xml",
        "cvat_xml",
        "coco",
        "yolo_detect",
        "yolo_segment",
        "custom_xml",
    ] = "auto"
    image_extensions: list[str] = Field(
        default_factory=lambda: [".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"]
    )
    preferred_image_extensions: list[str] = Field(default_factory=list)
    pairing_mode: Literal["auto", "sibling", "mirrored"] = "auto"
    case_insensitive_stem: bool = False
    recursive: bool = True
    follow_symlinks: bool = False
    coco_annotation_files: list[str] | None = None
    xml_mapping: XmlMappingConfig | None = None
    use_xml_folder_as_source_group: bool = True
    metadata_csv: Path | None = None
    class_names: list[str] | dict[int, str] | None = None
    coordinate_mode: Literal["auto", "pixel", "normalized"] = "auto"
    fail_on_parse_error: bool = False

    @field_validator("image_extensions")
    @classmethod
    def _validate_image_extensions(cls, v: list[str]) -> list[str]:
        norm = _normalize_extensions(v)
        if not norm:
            raise ValueError("input.image_extensions cannot be empty")
        return norm

    @field_validator("preferred_image_extensions")
    @classmethod
    def _validate_preferred_extensions(cls, v: list[str]) -> list[str]:
        return _normalize_extensions(v)


class SplitsConfig(BaseModel):
    """Optional logical split detection settings (never mutates source files)."""

    mode: Literal["none", "use_existing", "simulate_proposal"] = "none"
    train: list[str] | str | None = None
    val: list[str] | str | None = None
    test: list[str] | str | None = None
    infer_from_directory_names: bool = True
    source_folders_not_splits: list[str] = Field(default_factory=list)
    group_by: str | None = None
    seed: int = 42
    ratios: dict[str, float] = Field(
        default_factory=lambda: {"train": 0.70, "val": 0.20, "test": 0.10}
    )

    @field_validator("ratios")
    @classmethod
    def _validate_ratios(cls, v: dict[str, float]) -> dict[str, float]:
        if not v:
            raise ValueError("splits.ratios cannot be empty")
        for key, val in v.items():
            if val < 0.0 or val > 1.0:
                raise ValueError(f"splits.ratios['{key}'] must be between 0 and 1, got {val}")
        total = sum(v.values())
        if abs(total - 1.0) > 1e-4:
            raise ValueError(f"splits.ratios must sum to 1.0, got {total:.4f}")
        return v


class SizeBucketsConfig(BaseModel):
    """Normalized relative-area thresholds for small/medium/large object buckets."""

    small_max_rel_area: float = 0.01
    medium_max_rel_area: float = 0.10

    @model_validator(mode="after")
    def _validate_thresholds(self) -> SizeBucketsConfig:
        if not (0.0 < self.small_max_rel_area < self.medium_max_rel_area < 1.0):
            raise ValueError(
                "size_buckets must satisfy 0 < small_max_rel_area < medium_max_rel_area < 1"
            )
        return self


class DuplicatesConfig(BaseModel):
    """Module C duplicate, near-duplicate, burst, and leakage settings."""

    exact_sha256: bool = True
    perceptual_hash: bool = True
    phash_max_distance: int = Field(default=6, ge=0, le=64)
    dhash_max_distance: int = Field(default=6, ge=0, le=64)
    burst_grouping: bool = True
    burst_max_frame_gap: int = Field(default=2, ge=1)
    embedding_similarity: bool = True
    embedding_min_cosine: float = Field(default=0.99, ge=0.0, le=1.0)


class GeometryConfig(BaseModel):
    """Module G bounding-box geometry quality settings."""

    border_clip_margin_px: float = Field(default=1.0, ge=0.0)
    same_class_iou_threshold: float = Field(default=0.70, gt=0.0, le=1.0)
    cross_class_iou_threshold: float = Field(default=0.80, gt=0.0, le=1.0)
    nesting_containment_threshold: float = Field(default=0.90, gt=0.0, le=1.0)
    min_box_side_px: float = Field(default=10.0, gt=0.0)
    tiny_rel_area_max: float = Field(default=0.0005, gt=0.0, lt=1.0)
    huge_rel_area_min: float = Field(default=0.85, gt=0.0, le=1.0)
    aspect_ratio_mad_z_threshold: float = Field(default=3.5, gt=0.0)
    aspect_ratio_fallback_max: float = Field(default=10.0, gt=1.0)
    max_findings_per_type: int = Field(default=200, ge=1)


class SegmentationConfig(BaseModel):
    """Module H instance segmentation quality and overlay settings."""

    thin_compactness_max: float = Field(default=0.12, gt=0.0, le=1.0)
    simplify_tolerance_px: float = Field(default=2.0, gt=0.0)
    simplify_area_diff_max: float = Field(default=0.15, gt=0.0, le=1.0)
    mask_box_iou_min: float = Field(default=0.85, gt=0.0, le=1.0)
    overlap_iou_threshold: float = Field(default=0.30, gt=0.0, le=1.0)
    duplicate_mask_iou_threshold: float = Field(default=0.90, gt=0.0, le=1.0)
    containment_threshold: float = Field(default=0.90, gt=0.0, le=1.0)
    generate_overlays: bool = True
    max_overlays: int = Field(default=40, ge=0)
    max_findings_per_type: int = Field(default=200, ge=1)


class EmbeddingsConfig(BaseModel):
    """Module D visual representation and crop extraction settings."""

    object_padding_ratio: float = Field(default=0.10, ge=0.0, le=1.0)
    context_padding_ratio: float = Field(default=0.60, ge=0.1, le=3.0)
    mask_object_background: bool = False
    min_crop_size_px: int = Field(default=4, ge=1)
    max_objects: int | None = Field(default=None, ge=1)
    save_crop_thumbnails: bool = True
    crop_thumbnail_size: int = Field(default=160, ge=48, le=512)
    max_crop_thumbnails: int = Field(default=300, ge=0)
    dinov2_revision: str = "main"
    local_weights_dir: Path | None = None


class ClusteringConfig(BaseModel):
    """Module E intra-class clustering/outlier & Module F cross-class similarity settings."""

    k_neighbors: int = Field(default=10, ge=2, le=100)
    outlier_mad_z_threshold: float = Field(default=3.0, gt=0.0)
    algorithm: Literal["auto", "dbscan", "hdbscan"] = "auto"
    dbscan_eps: float = Field(default=0.22, gt=0.0, le=2.0)
    min_cluster_size: int = Field(default=5, ge=2)
    small_subgroup_max_ratio: float = Field(default=0.08, gt=0.0, lt=0.5)
    enable_lof: bool = True
    lof_contamination: float = Field(default=0.05, gt=0.0, lt=0.5)
    cross_class_knn_k: int = Field(default=5, ge=1, le=50)
    cross_class_min_neighbor_fraction: float = Field(default=0.60, gt=0.0, le=1.0)
    max_findings_per_type: int = Field(default=120, ge=1)


class CoverageConfig(BaseModel):
    """Module I dataset coverage & visual diversity settings."""

    min_bucket_count: int = Field(default=5, ge=1)
    overrepresented_fraction: float = Field(default=0.65, gt=0.0, le=1.0)
    dark_luma_max: float = 60.0
    bright_luma_min: float = 190.0
    low_contrast_std_max: float = 28.0
    blur_laplacian_var_max: float = 35.0
    sample_max_dim: int = Field(default=192, ge=64, le=1024)


class DomainConfig(BaseModel):
    """Module J domain & source bias settings."""

    confounding_min_fraction: float = Field(default=0.85, gt=0.0, le=1.0)
    confounding_min_objects: int = Field(default=5, ge=1)
    enable_source_classifier: bool = True
    min_images_per_source_for_clf: int = Field(default=5, ge=3)


class PolicyConfig(BaseModel):
    """Module K annotation policy consistency settings."""

    min_objects_per_group: int = Field(default=10, ge=3)
    small_area_p05_ratio_min: float = Field(default=4.0, gt=1.0)
    truncation_rate_diff_min: float = Field(default=0.25, gt=0.0, le=1.0)
    overlap_rate_diff_min: float = Field(default=0.20, gt=0.0, le=1.0)
    density_median_ratio_min: float = Field(default=3.0, gt=1.0)


class ModelAuditConfig(BaseModel):
    """Module L model-assisted label audit settings."""

    conf_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    iou_threshold: float = Field(default=0.5, gt=0.0, le=1.0)
    poor_localization_iou_min: float = Field(default=0.3, gt=0.0, lt=1.0)
    duplicate_pred_iou_min: float = Field(default=0.7, gt=0.0, le=1.0)
    use_cleanlab_if_available: bool = True
    max_candidates_per_type: int = Field(default=200, ge=1)


class ActiveLearningConfig(BaseModel):
    """Module N active-learning unlabeled batch selection settings."""

    default_budget: int = Field(default=100, ge=1)
    diversity_weight: float = Field(default=0.55, ge=0.0, le=1.0)
    novelty_weight: float = Field(default=0.45, ge=0.0, le=1.0)
    uncertainty_weight: float = Field(default=0.20, ge=0.0, le=1.0)
    max_candidates_pool: int = Field(default=5000, ge=10)


class ReportingConfig(BaseModel):
    """HTML and summary reporting preferences."""

    language: Literal["vi", "en"] = "vi"
    top_findings_limit: int = Field(default=250, ge=10)


class AnalysisConfig(BaseModel):
    """Analysis module toggles and deterministic check parameters."""

    structural_validation: bool = True
    statistics: bool = True
    verify_pixel_decode: bool = True
    compute_sha256: bool = True
    boundary_tolerance_px: float = Field(default=0.0, ge=0.0)
    size_buckets: SizeBucketsConfig = Field(default_factory=SizeBucketsConfig)
    duplicate_detection: bool = True
    duplicates: DuplicatesConfig = Field(default_factory=DuplicatesConfig)
    geometry: bool = True
    geometry_config: GeometryConfig = Field(default_factory=GeometryConfig)
    segmentation: bool = True
    segmentation_config: SegmentationConfig = Field(default_factory=SegmentationConfig)
    embeddings: bool = True
    embeddings_config: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    clustering: bool = True
    clustering_config: ClusteringConfig = Field(default_factory=ClusteringConfig)
    coverage: bool = True
    coverage_config: CoverageConfig = Field(default_factory=CoverageConfig)
    domain_analysis: bool = True
    domain_config: DomainConfig = Field(default_factory=DomainConfig)
    policy_consistency: bool = True
    policy_config: PolicyConfig = Field(default_factory=PolicyConfig)
    prediction_audit: bool = True
    model_audit_config: ModelAuditConfig = Field(default_factory=ModelAuditConfig)
    hard_examples: bool = True
    active_learning_config: ActiveLearningConfig = Field(default_factory=ActiveLearningConfig)


class ComputeConfig(BaseModel):
    """Compute resource configuration (CPU-only supported)."""

    device: Literal["auto", "cpu", "cuda"] = "auto"
    batch_size: int = Field(default=32, ge=1)
    num_workers: int = Field(default=4, ge=0)
    embedding_model: str = "auto"
    cache_embeddings: bool = True


class PrivacyConfig(BaseModel):
    """Local-first and non-destructive output settings."""

    local_only: bool = True
    copy_source_files: bool = False
    store_thumbnails: bool = True
    thumbnail_max_size: int = Field(default=320, ge=32, le=2048)
    max_thumbnails: int = Field(default=500, ge=0)
    store_debug_visuals: bool = True
    max_debug_visuals_per_category: int = Field(default=80, ge=0)
    debug_visual_max_dim: int = Field(default=1280, ge=320, le=4096)


class DiqpConfig(BaseModel):
    """Complete validated DIQP configuration."""

    project: ProjectConfig
    input: InputConfig = Field(default_factory=InputConfig)
    splits: SplitsConfig = Field(default_factory=SplitsConfig)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)
    compute: ComputeConfig = Field(default_factory=ComputeConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    reporting: ReportingConfig = Field(default_factory=ReportingConfig)


def _canonical_path(path: Path) -> Path:
    return Path(os.path.realpath(str(path.expanduser())))


def validate_workspace_outside_dataset(
    dataset_root: Path, workspace: Path
) -> tuple[Path, Path]:
    """Ensure workspace is neither equal to nor inside dataset_root.

    Returns resolved `(dataset_root, workspace)` paths.
    """
    resolved_dataset = _canonical_path(dataset_root)
    resolved_workspace = _canonical_path(workspace)

    ds_norm = os.path.normcase(str(resolved_dataset))
    ws_norm = os.path.normcase(str(resolved_workspace))

    if ds_norm == ws_norm:
        raise WorkspaceSafetyError(
            f"Workspace path '{resolved_workspace}' cannot be the same as source dataset_root "
            f"'{resolved_dataset}'. Choose a separate directory outside the dataset."
        )

    try:
        common = os.path.commonpath([ds_norm, ws_norm])
    except ValueError:
        # Different Windows drives (e.g., C:\ vs D:\) cannot be nested.
        return resolved_dataset, resolved_workspace

    if common == ds_norm:
        raise WorkspaceSafetyError(
            f"Workspace path '{resolved_workspace}' cannot be inside source dataset_root "
            f"'{resolved_dataset}'. DIQP never writes configuration, cache, or reports into the "
            "source dataset."
        )

    return resolved_dataset, resolved_workspace


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", value.strip()).strip("-_").lower()
    return slug or "dataset"


def resolve_default_workspace(dataset_root: Path, project_name: str | None = None) -> Path:
    """Resolve a safe platform application-data workspace outside dataset_root."""
    resolved_dataset = _canonical_path(dataset_root)
    digest = hashlib.sha256(str(resolved_dataset).encode("utf-8")).hexdigest()[:8]
    slug = _slugify(project_name or resolved_dataset.name)

    if os.name == "nt":
        base_dir = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    else:
        base_dir = Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share"))

    candidate = base_dir / "diqp" / "workspaces" / f"{slug}_{digest}"
    _, validated = validate_workspace_outside_dataset(resolved_dataset, candidate)
    return validated


def resolve_workspace(
    dataset_root: Path,
    workspace: Path | None,
    project_name: str | None = None,
) -> Path:
    """Resolve and validate the workspace directory outside dataset_root."""
    if workspace is None:
        return resolve_default_workspace(dataset_root, project_name=project_name)
    _, validated = validate_workspace_outside_dataset(dataset_root, workspace)
    return validated


def load_config(config_path: Path) -> DiqpConfig:
    """Load and validate a DIQP YAML configuration file."""
    with open(config_path, encoding="utf-8") as fh:
        raw: Any = yaml.safe_load(fh)
    if raw is None:
        raise ValueError(f"Configuration file is empty: {config_path}")
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration root must be a mapping in {config_path}")
    return DiqpConfig.model_validate(raw)


def save_config(config: DiqpConfig, config_path: Path) -> None:
    """Serialize a validated DIQP configuration to YAML."""
    config_path.parent.mkdir(parents=True, exist_ok=True)
    payload = config.model_dump(mode="json")
    with open(config_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(payload, fh, sort_keys=False, allow_unicode=True)
