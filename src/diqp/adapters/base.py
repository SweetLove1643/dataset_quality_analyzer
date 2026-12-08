"""Base format adapter contract and shared image/class helpers."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageFile

from diqp.config.models import DiqpConfig
from diqp.core.discovery import DiscoveryResult, compute_source_group
from diqp.core.ids import compute_file_sha256, make_image_id
from diqp.core.schemas import (
    CanonicalDataset,
    ClassDefinition,
    DatasetManifest,
    DetectionCandidate,
    ImageRecord,
    PairStatus,
    ParseDiagnostic,
)


class MappingRequiredError(RuntimeError):
    """Raised when a custom XML dataset lacks a required xml_mapping configuration."""


@dataclass(slots=True)
class ImageProbeResult:
    """Metadata and readability result for an image file."""

    width: int | None = None
    height: int | None = None
    channels: int | None = None
    image_format: str | None = None
    file_size: int | None = None
    sha256: str | None = None
    readable: bool = True
    read_error: str | None = None


_MODE_CHANNELS: dict[str, int] = {
    "1": 1,
    "L": 1,
    "P": 1,
    "RGB": 3,
    "RGBA": 4,
    "CMYK": 4,
    "YCbCr": 3,
    "LAB": 3,
    "HSV": 3,
    "I": 1,
    "F": 1,
    "I;16": 1,
    "LA": 2,
    "RGBX": 4,
}


def probe_image_file(
    abs_path: Path,
    *,
    verify_pixel_decode: bool = True,
    compute_sha256: bool = True,
) -> ImageProbeResult:
    """Inspect image dimensions, format, optional pixel decode, and SHA-256 read-only."""
    if not abs_path.exists():
        return ImageProbeResult(
            readable=False,
            read_error=f"Image file does not exist: {abs_path}",
        )

    try:
        file_size = abs_path.stat().st_size
    except OSError as exc:
        return ImageProbeResult(readable=False, read_error=f"Cannot stat image: {exc}")

    sha256_hex: str | None = None
    if compute_sha256:
        try:
            sha256_hex = compute_file_sha256(abs_path)
        except OSError as exc:
            return ImageProbeResult(
                file_size=file_size,
                readable=False,
                read_error=f"Cannot read image bytes: {exc}",
            )

    prev_truncated = ImageFile.LOAD_TRUNCATED_IMAGES
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    try:
        with open(abs_path, "rb") as fh:
            with Image.open(fh) as img:
                width, height = img.size
                fmt = img.format
                mode = img.mode
                channels = _MODE_CHANNELS.get(mode)
                if verify_pixel_decode:
                    img.load()
        return ImageProbeResult(
            width=int(width),
            height=int(height),
            channels=channels,
            image_format=fmt,
            file_size=file_size,
            sha256=sha256_hex,
            readable=True,
        )
    except Exception as exc:
        return ImageProbeResult(
            file_size=file_size,
            sha256=sha256_hex,
            readable=False,
            read_error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = prev_truncated


def normalize_ref_basename(ref_path: str) -> str:
    """Extract the basename from a Windows or POSIX reference string."""
    cleaned = ref_path.strip().replace("\\", "/")
    return cleaned.rsplit("/", 1)[-1]


def safe_parse_float(value: Any) -> float | None:
    """Parse float preserving NaN/Inf detection via caller, or return None on non-numeric."""
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def safe_parse_int(value: Any) -> int | None:
    """Parse integer text safely."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def bbox_from_polygon(points: Sequence[Sequence[float]]) -> list[float] | None:
    """Compute enclosing [xmin, ymin, xmax, ymax] from finite polygon points."""
    xs: list[float] = []
    ys: list[float] = []
    for pt in points:
        if len(pt) < 2:
            continue
        x, y = pt[0], pt[1]
        if math.isfinite(x) and math.isfinite(y):
            xs.append(x)
            ys.append(y)
    if not xs or not ys:
        return None
    return [min(xs), min(ys), max(xs), max(ys)]


@dataclass(slots=True)
class ClassRegistry:
    """Builds contiguous internal class IDs while preserving original IDs."""

    configured_names: dict[int, str] = field(default_factory=dict)
    _seen_names: dict[str, set[str]] = field(default_factory=dict)

    @classmethod
    def from_config(
        cls, class_names: list[str] | dict[int, str] | None
    ) -> ClassRegistry:
        mapping: dict[int, str] = {}
        if isinstance(class_names, list):
            mapping = {idx: name for idx, name in enumerate(class_names)}
        elif isinstance(class_names, dict):
            mapping = {int(k): str(v) for k, v in class_names.items()}
        reg = cls(configured_names=mapping)
        for idx, name in mapping.items():
            reg._seen_names.setdefault(name, set()).add(str(idx))
        return reg

    def register(self, class_name: str, original_id: int | str | None = None) -> None:
        bucket = self._seen_names.setdefault(class_name, set())
        if original_id is not None:
            bucket.add(str(original_id))

    def finalize(self) -> tuple[list[ClassDefinition], dict[str, int]]:
        if self.configured_names:
            ordered = sorted(self.configured_names.items(), key=lambda kv: kv[0])
            ordered_names = [name for _, name in ordered]
            extra_names = sorted(n for n in self._seen_names if n not in ordered_names)
            all_names = ordered_names + extra_names
        else:
            all_names = sorted(self._seen_names.keys())

        defs: list[ClassDefinition] = []
        name_to_id: dict[str, int] = {}
        for idx, name in enumerate(all_names):
            name_to_id[name] = idx
            defs.append(
                ClassDefinition(
                    class_id=idx,
                    class_name=name,
                    original_ids=sorted(self._seen_names.get(name, set())),
                )
            )
        return defs, name_to_id


def apply_class_ids(images: list[ImageRecord], name_to_id: dict[str, int]) -> None:
    """Populate contiguous canonical class_id on all object annotations."""
    for img in images:
        for obj in img.annotations:
            if obj.class_name in name_to_id:
                obj.class_id = name_to_id[obj.class_name]


def build_image_record(
    *,
    dataset_root: Path,
    image_rel: str,
    annotation_rel: str | None,
    pair_status: PairStatus,
    split: str | None,
    split_source: str,
    probe: ImageProbeResult,
) -> ImageRecord:
    """Construct a canonical ImageRecord."""
    rel_dir = Path(image_rel).parent.as_posix()
    if rel_dir == ".":
        rel_dir = ""
    return ImageRecord(
        image_id=make_image_id(image_rel),
        relative_path=image_rel,
        absolute_path=str(dataset_root / image_rel),
        width=probe.width,
        height=probe.height,
        channels=probe.channels,
        image_format=probe.image_format,
        readable=probe.readable,
        read_error=probe.read_error,
        file_size=probe.file_size,
        sha256=probe.sha256,
        split=split,
        split_source=split_source,
        source_group=compute_source_group(image_rel, split_value=split),
        relative_dir=rel_dir,
        annotation_file=annotation_rel,
        pair_status=pair_status,
    )


class BaseAdapter(ABC):
    """Contract implemented by every dataset format adapter."""

    format_name: str = "base"

    @abstractmethod
    def detect(
        self,
        dataset_root: Path,
        discovery: DiscoveryResult,
        config: DiqpConfig | None = None,
    ) -> DetectionCandidate:
        """Inspect file contents/structure and return a format detection candidate."""

    @abstractmethod
    def inspect(
        self,
        dataset_root: Path,
        discovery: DiscoveryResult,
        config: DiqpConfig,
    ) -> DatasetManifest:
        """Inspect dataset structure, pairing, and splits without full object extraction."""

    @abstractmethod
    def parse(
        self,
        dataset_root: Path,
        discovery: DiscoveryResult,
        config: DiqpConfig,
        max_images: int | None = None,
    ) -> CanonicalDataset:
        """Parse dataset into canonical ImageRecord / ObjectAnnotationRecord records."""

    @abstractmethod
    def validate_source(self, source_file: Path) -> list[ParseDiagnostic]:
        """Validate a single annotation source file syntactically."""
