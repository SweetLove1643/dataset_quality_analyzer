"""Deterministic content- and path-derived ID and fingerprint helpers."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path


def _short_hash(parts: Iterable[str], length: int = 16) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(part.encode("utf-8", errors="replace"))
        h.update(b"\x00")
    return h.hexdigest()[:length]


def make_image_id(relative_path: str) -> str:
    """Return a stable ID derived from the dataset-relative POSIX image path."""
    return f"img_{_short_hash(['image', relative_path], length=16)}"


def make_object_id(image_id: str, source_file: str, key: str) -> str:
    """Return a stable ID for an annotated object."""
    return f"obj_{_short_hash(['object', image_id, source_file, key], length=16)}"


def make_finding_id(
    finding_type: str,
    image_id: str | None,
    object_id: str | None,
    source_file: str | None,
    source_line: int | None,
    detail_key: str = "",
) -> str:
    """Return a deterministic finding ID."""
    return f"fnd_{_short_hash([finding_type, image_id or '', object_id or '', source_file or '', str(source_line or ''), detail_key], length=16)}"


def compute_file_sha256(path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest of a file opened strictly read-only."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_dataset_fingerprint(entries: Iterable[tuple[str, str | None, int | None]]) -> str:
    """Compute a deterministic dataset fingerprint from sorted `(rel_path, sha256, size)` tuples."""
    h = hashlib.sha256()
    for rel_path, sha256_hex, size in sorted(entries, key=lambda item: item[0]):
        h.update(rel_path.encode("utf-8", errors="replace"))
        h.update(b"|")
        h.update((sha256_hex or "nohash").encode("ascii"))
        h.update(b"|")
        h.update(str(size if size is not None else -1).encode("ascii"))
        h.update(b"\n")
    return f"sha256:{h.hexdigest()}"
