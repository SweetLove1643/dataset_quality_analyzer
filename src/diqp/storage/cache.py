"""Atomic SQLite BLOB cache for visual embeddings inside the DIQ workspace."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np


class EmbeddingCache:
    """Workspace-local SQLite embedding cache keyed by image, geometry, and encoder provenance."""

    def __init__(self, cache_db_path: Path) -> None:
        cache_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = cache_db_path
        self._conn = sqlite3.connect(str(cache_db_path))
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS embeddings (
                cache_key TEXT PRIMARY KEY,
                dim INTEGER NOT NULL,
                vector BLOB NOT NULL,
                encoder_name TEXT NOT NULL,
                encoder_revision TEXT NOT NULL,
                preproc_version TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def __enter__(self) -> EmbeddingCache:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    @staticmethod
    def make_cache_key(
        *,
        image_sha256: str,
        geometry_sig: str,
        level: str,
        padding_ratio: float,
        masked: bool,
        encoder_name: str,
        encoder_revision: str,
        preproc_version: str,
    ) -> str:
        """Build a deterministic cache key sensitive to pixels, crop geometry, and encoder."""
        raw = (
            f"{image_sha256}|{geometry_sig}|{level}|{padding_ratio:.4f}|"
            f"{int(masked)}|{encoder_name}|{encoder_revision}|{preproc_version}"
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get_many(self, keys: Sequence[str]) -> dict[str, np.ndarray]:
        """Fetch cached 1D float32 embedding vectors for `keys` in safe SQLite chunks."""
        if not keys:
            return {}
        found: dict[str, np.ndarray] = {}
        unique_keys = list(dict.fromkeys(keys))
        chunk_size = 500
        for start in range(0, len(unique_keys), chunk_size):
            batch = unique_keys[start : start + chunk_size]
            placeholders = ",".join("?" for _ in batch)
            rows = self._conn.execute(
                f"SELECT cache_key, dim, vector FROM embeddings WHERE cache_key IN ({placeholders})",
                batch,
            ).fetchall()
            for key, dim, blob in rows:
                vec = np.frombuffer(blob, dtype=np.float32).copy()
                if vec.size == dim:
                    found[key] = vec
        return found

    def put_many(
        self,
        items: Sequence[tuple[str, np.ndarray]],
        *,
        encoder_name: str,
        encoder_revision: str,
        preproc_version: str,
    ) -> None:
        """Atomically insert or replace embedding vectors in SQLite."""
        if not items:
            return
        now = datetime.now(UTC).isoformat()
        rows = [
            (
                key,
                int(vec.size),
                np.asarray(vec, dtype=np.float32).tobytes(),
                encoder_name,
                encoder_revision,
                preproc_version,
                now,
            )
            for key, vec in items
        ]
        self._conn.executemany(
            """
            INSERT OR REPLACE INTO embeddings (
                cache_key, dim, vector, encoder_name, encoder_revision, preproc_version, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self._conn.commit()

    def count(self) -> int:
        """Return total cached vector count."""
        row = self._conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()
        return int(row[0]) if row else 0
