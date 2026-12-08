"""Shared YOLO detection and instance-segmentation helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from diqp.adapters.base import safe_parse_float, safe_parse_int
from diqp.config.models import DiqpConfig
from diqp.core.discovery import DiscoveryResult, PairingResult, pair_images_and_annotations

_NON_LABEL_TXT_NAMES = {
    "classes.txt",
    "obj.names",
    "readme.txt",
    "license.txt",
    "requirements.txt",
    "train.txt",
    "val.txt",
    "valid.txt",
    "test.txt",
}

_IMAGE_EXT_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass(slots=True)
class YoloMetadata:
    """Resolved YOLO class mapping, label files, and optional data.yaml splits."""

    class_names: dict[int, str] = field(default_factory=dict)
    class_source: str = "none"
    label_txt_files: list[str] = field(default_factory=list)
    metadata_splits: dict[str, str] = field(default_factory=dict)
    convention_notes: list[str] = field(default_factory=list)


def is_yolo_label_txt(dataset_root: Path, rel_txt: str) -> bool:
    """Distinguish YOLO label .txt files from classes.txt / split manifests / readme."""
    norm = rel_txt.lower()
    if norm.startswith("imagesets/"):
        return False
    name = Path(rel_txt).name.lower()
    if name in _NON_LABEL_TXT_NAMES:
        return False

    try:
        with open(dataset_root / rel_txt, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                first_tok = stripped.split()[0]
                if Path(first_tok).suffix.lower() in _IMAGE_EXT_SUFFIXES:
                    return False
                # First non-empty line looks numeric or malformed label row
                return True
    except OSError:
        return False
    # Empty 0-byte label .txt is a standard YOLO negative sample
    return True


def _load_data_yaml(
    dataset_root: Path, discovery: DiscoveryResult
) -> tuple[dict[int, str], dict[str, str], list[str]]:
    class_map: dict[int, str] = {}
    splits: dict[str, str] = {}
    notes: list[str] = []

    yaml_candidates = [
        y
        for y in discovery.yaml_files
        if Path(y).name.lower() in {"data.yaml", "data.yml", "dataset.yaml", "dataset.yml"}
    ]
    if not yaml_candidates:
        return class_map, splits, notes

    chosen = yaml_candidates[0]
    notes.append(f"Loaded Ultralytics YAML metadata from '{chosen}'.")
    try:
        with open(dataset_root / chosen, encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except Exception:
        return class_map, splits, notes

    if not isinstance(data, dict):
        return class_map, splits, notes

    names = data.get("names")
    if isinstance(names, list):
        class_map = {idx: str(name) for idx, name in enumerate(names)}
    elif isinstance(names, dict):
        for k, v in names.items():
            idx = safe_parse_int(k)
            if idx is not None:
                class_map[idx] = str(v)

    for key in ("train", "val", "test"):
        val = data.get(key)
        if isinstance(val, str):
            clean = val.strip().replace("\\", "/").lstrip("./")
            if clean:
                # Match images living under that relative path prefix
                for img in discovery.images:
                    if img == clean or img.startswith(f"{clean.rstrip('/')}/"):
                        splits[img] = key

    return class_map, splits, notes


def collect_yolo_metadata(
    dataset_root: Path,
    discovery: DiscoveryResult,
    config: DiqpConfig | None,
) -> YoloMetadata:
    """Resolve YOLO class names, label files, and conventions."""
    label_files = [
        rel_txt for rel_txt in discovery.txt_files if is_yolo_label_txt(dataset_root, rel_txt)
    ]

    meta = YoloMetadata(label_txt_files=label_files)

    yaml_classes, yaml_splits, yaml_notes = _load_data_yaml(dataset_root, discovery)
    meta.metadata_splits = yaml_splits
    meta.convention_notes.extend(yaml_notes)

    if config and config.input.class_names is not None:
        if isinstance(config.input.class_names, list):
            meta.class_names = {i: n for i, n in enumerate(config.input.class_names)}
        else:
            meta.class_names = {int(k): str(v) for k, v in config.input.class_names.items()}
        meta.class_source = "config.input.class_names"
        meta.convention_notes.append("Class names resolved from explicit config.input.class_names.")
        return meta

    if yaml_classes:
        meta.class_names = yaml_classes
        meta.class_source = "data.yaml"
        return meta

    for rel_txt in discovery.txt_files:
        if Path(rel_txt).name.lower() in {"classes.txt", "obj.names"}:
            try:
                with open(dataset_root / rel_txt, encoding="utf-8", errors="replace") as fh:
                    lines = [line.strip() for line in fh if line.strip()]
                if lines:
                    meta.class_names = {idx: name for idx, name in enumerate(lines)}
                    meta.class_source = rel_txt
                    meta.convention_notes.append(f"Class names loaded from '{rel_txt}'.")
                    break
            except OSError:
                continue

    if not meta.class_names:
        meta.convention_notes.append(
            "No data.yaml or classes.txt found; class IDs will be surfaced as class_<id>."
        )
    return meta


def classify_yolo_rows(
    dataset_root: Path,
    label_files: list[str],
    max_files: int = 50,
) -> tuple[int, int, int]:
    """Count (detect_5_token_rows, segment_gt5_odd_rows, invalid_rows) across sampled label files."""
    detect_rows = 0
    segment_rows = 0
    invalid_rows = 0

    for rel_txt in label_files[:max_files]:
        try:
            with open(dataset_root / rel_txt, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    parts = stripped.split()
                    if len(parts) == 5:
                        if safe_parse_int(parts[0]) is not None and all(
                            safe_parse_float(p) is not None for p in parts[1:]
                        ):
                            detect_rows += 1
                        else:
                            invalid_rows += 1
                    elif len(parts) >= 7 and len(parts) % 2 == 1:
                        if safe_parse_int(parts[0]) is not None and all(
                            safe_parse_float(p) is not None for p in parts[1:]
                        ):
                            segment_rows += 1
                        else:
                            invalid_rows += 1
                    else:
                        invalid_rows += 1
        except OSError:
            continue

    return detect_rows, segment_rows, invalid_rows


def pair_yolo_files(discovery: DiscoveryResult, label_files: list[str], config: DiqpConfig) -> PairingResult:
    """Pair images and YOLO .txt labels (supports mirrored images/labels and sibling files)."""
    return pair_images_and_annotations(
        discovery.images,
        label_files,
        pairing_mode=config.input.pairing_mode,
        case_insensitive_stem=config.input.case_insensitive_stem,
        preferred_image_extensions=config.input.preferred_image_extensions,
        image_containers=("images", "imgs"),
        annotation_containers=("labels", "annotations"),
    )


def resolve_yolo_class_name(
    class_idx: int,
    class_map: dict[int, str],
) -> tuple[str, bool]:
    """Return `(class_name, is_known)`. Missing index when map exists flags out-of-range."""
    if not class_map:
        return f"class_{class_idx}", True
    if class_idx in class_map:
        return class_map[class_idx], True
    return f"<out_of_range_{class_idx}>", False
