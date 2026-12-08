"""Run provenance manifest builder."""

from __future__ import annotations

import importlib.metadata
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path

from diqp import SCHEMA_VERSION, __version__
from diqp.core.schemas import CanonicalDataset, ModuleExecutionStatus, RunManifest

_TRACKED_PACKAGES = [
    "typer",
    "rich",
    "pydantic",
    "PyYAML",
    "Pillow",
    "lxml",
    "numpy",
    "jinja2",
    "pandas",
    "pyarrow",
    "shapely",
    "pycocotools",
]


def collect_package_versions() -> dict[str, str]:
    """Collect installed versions of tracked core and optional packages."""
    versions: dict[str, str] = {}
    for pkg in _TRACKED_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def build_run_manifest(
    *,
    run_id: str,
    command: str,
    dataset_root: Path,
    workspace_dir: Path,
    dataset: CanonicalDataset,
    modules: list[ModuleExecutionStatus],
    duration_seconds: float,
    status: str = "completed",
    compute_device: str = "cpu",
    encoder_info: dict[str, object] | None = None,
) -> RunManifest:
    """Create a RunManifest capturing environment, provenance, and dataset fingerprint."""
    total_objects = sum(len(img.annotations) for img in dataset.images)
    return RunManifest(
        run_id=run_id,
        created_at_utc=datetime.now(UTC).isoformat(),
        tool_version=__version__,
        schema_version=SCHEMA_VERSION,
        command=command,
        dataset_root=str(dataset_root),
        workspace_dir=str(workspace_dir),
        dataset_fingerprint=dataset.dataset_fingerprint,
        adapter_name=dataset.manifest.detected_format,
        format_detected=dataset.manifest.detected_format,
        support_level=dataset.manifest.support_level,
        split_status=dataset.manifest.split_status,
        sampled=dataset.sampled,
        python_version=sys.version.split()[0],
        platform=platform.platform(),
        package_versions=collect_package_versions(),
        compute_device=compute_device,
        encoder_info=encoder_info,
        total_images_discovered=dataset.total_discovered_images,
        total_images_processed=len(dataset.images),
        total_objects_processed=total_objects,
        modules=modules,
        status=status,  # type: ignore[arg-type]
        duration_seconds=round(duration_seconds, 4),
    )
