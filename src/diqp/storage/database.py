"""SQLite workspace project & human review database (never modifies source labels)."""

from __future__ import annotations

import csv
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from diqp.core.schemas import RunManifest
from diqp.storage.artifacts import load_run_artifacts

REVIEW_DECISIONS: tuple[str, ...] = (
    "confirmed_issue",
    "valid_unusual",
    "not_issue",
    "policy_question",
    "deferred",
)

DUPLICATE_STATUSES: tuple[str, ...] = (
    "unreviewed",
    "legitimate",
    "redundant_review",
)


class ProjectDatabase:
    """Workspace-local SQLite persistence for runs and informational DIQ review decisions."""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                created_at_utc TEXT NOT NULL,
                command TEXT NOT NULL,
                dataset_root TEXT NOT NULL,
                dataset_fingerprint TEXT NOT NULL,
                format_detected TEXT NOT NULL,
                total_images INTEGER NOT NULL,
                total_objects INTEGER NOT NULL,
                total_findings INTEGER NOT NULL,
                run_dir TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS review_decisions (
                finding_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                decision TEXT NOT NULL,
                note TEXT NOT NULL DEFAULT '',
                reviewer TEXT NOT NULL DEFAULT '',
                updated_at_utc TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS negative_image_marks (
                image_id TEXT PRIMARY KEY,
                relative_path TEXT NOT NULL,
                is_intentional_negative INTEGER NOT NULL,
                note TEXT NOT NULL DEFAULT '',
                updated_at_utc TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS duplicate_group_marks (
                group_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                note TEXT NOT NULL DEFAULT '',
                updated_at_utc TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS attribute_confirmations (
                image_id TEXT NOT NULL,
                attribute_name TEXT NOT NULL,
                confirmed_value TEXT NOT NULL,
                note TEXT NOT NULL DEFAULT '',
                updated_at_utc TEXT NOT NULL,
                PRIMARY KEY (image_id, attribute_name)
            );
            """
        )
        self._conn.commit()

    def __enter__(self) -> ProjectDatabase:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def close(self) -> None:
        self._conn.close()

    def record_run(self, manifest: RunManifest, total_findings: int, run_dir: Path) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO runs (
                run_id, created_at_utc, command, dataset_root, dataset_fingerprint,
                format_detected, total_images, total_objects, total_findings, run_dir
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                manifest.run_id,
                manifest.created_at_utc,
                manifest.command,
                manifest.dataset_root,
                manifest.dataset_fingerprint,
                manifest.format_detected,
                manifest.total_images_processed,
                manifest.total_objects_processed,
                total_findings,
                str(run_dir),
            ),
        )
        self._conn.commit()

    def list_runs(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM runs ORDER BY created_at_utc DESC").fetchall()
        return [dict(r) for r in rows]

    def set_review_decision(
        self,
        finding_id: str,
        run_id: str,
        decision: str,
        *,
        note: str = "",
        reviewer: str = "",
    ) -> dict[str, Any]:
        if decision not in REVIEW_DECISIONS:
            raise ValueError(
                f"Invalid review decision '{decision}'. Allowed: {', '.join(REVIEW_DECISIONS)}"
            )
        now = datetime.now(UTC).isoformat()
        self._conn.execute(
            """
            INSERT OR REPLACE INTO review_decisions (
                finding_id, run_id, decision, note, reviewer, updated_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (finding_id, run_id, decision, note, reviewer, now),
        )
        self._conn.commit()
        return {
            "finding_id": finding_id,
            "run_id": run_id,
            "decision": decision,
            "note": note,
            "reviewer": reviewer,
            "updated_at_utc": now,
        }

    def get_review_decisions(self, run_id: str | None = None) -> dict[str, dict[str, Any]]:
        if run_id:
            rows = self._conn.execute(
                "SELECT * FROM review_decisions WHERE run_id = ?", (run_id,)
            ).fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM review_decisions").fetchall()
        return {str(r["finding_id"]): dict(r) for r in rows}

    def mark_negative_image(
        self,
        image_id: str,
        relative_path: str,
        is_intentional_negative: bool,
        *,
        note: str = "",
    ) -> dict[str, Any]:
        now = datetime.now(UTC).isoformat()
        self._conn.execute(
            """
            INSERT OR REPLACE INTO negative_image_marks (
                image_id, relative_path, is_intentional_negative, note, updated_at_utc
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (image_id, relative_path, int(is_intentional_negative), note, now),
        )
        self._conn.commit()
        return {
            "image_id": image_id,
            "relative_path": relative_path,
            "is_intentional_negative": is_intentional_negative,
            "note": note,
            "updated_at_utc": now,
        }

    def get_negative_image_marks(self) -> dict[str, dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM negative_image_marks").fetchall()
        return {str(r["image_id"]): dict(r) for r in rows}

    def mark_duplicate_group(
        self,
        group_id: str,
        status: str,
        *,
        note: str = "",
    ) -> dict[str, Any]:
        if status not in DUPLICATE_STATUSES:
            raise ValueError(
                f"Invalid duplicate status '{status}'. Allowed: {', '.join(DUPLICATE_STATUSES)}"
            )
        now = datetime.now(UTC).isoformat()
        self._conn.execute(
            """
            INSERT OR REPLACE INTO duplicate_group_marks (group_id, status, note, updated_at_utc)
            VALUES (?, ?, ?, ?)
            """,
            (group_id, status, note, now),
        )
        self._conn.commit()
        return {"group_id": group_id, "status": status, "note": note, "updated_at_utc": now}

    def get_duplicate_group_marks(self) -> dict[str, dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM duplicate_group_marks").fetchall()
        return {str(r["group_id"]): dict(r) for r in rows}

    def confirm_attribute(
        self,
        image_id: str,
        attribute_name: str,
        confirmed_value: str,
        *,
        note: str = "",
    ) -> dict[str, Any]:
        now = datetime.now(UTC).isoformat()
        self._conn.execute(
            """
            INSERT OR REPLACE INTO attribute_confirmations (
                image_id, attribute_name, confirmed_value, note, updated_at_utc
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (image_id, attribute_name, confirmed_value, note, now),
        )
        self._conn.commit()
        return {
            "image_id": image_id,
            "attribute_name": attribute_name,
            "confirmed_value": confirmed_value,
            "note": note,
            "updated_at_utc": now,
        }

    def get_attribute_confirmations(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM attribute_confirmations").fetchall()
        return [dict(r) for r in rows]


def export_review_package(
    workspace: Path,
    run_dir: Path,
    *,
    decisions_filter: list[str] | None = None,
    severities_filter: list[str] | None = None,
    output_dir: Path | None = None,
) -> dict[str, Path]:
    """Export findings joined with DIQ-only SQLite review notes without touching source files."""
    loaded = load_run_artifacts(run_dir)
    run_id = str(loaded.manifest["run_id"])
    db_path = workspace / "diqp.sqlite"

    decisions: dict[str, dict[str, Any]] = {}
    neg_marks: dict[str, dict[str, Any]] = {}
    dup_marks: dict[str, dict[str, Any]] = {}
    if db_path.is_file():
        with ProjectDatabase(db_path) as db:
            decisions = db.get_review_decisions()
            neg_marks = db.get_negative_image_marks()
            dup_marks = db.get_duplicate_group_marks()

    dec_set = set(decisions_filter) if decisions_filter else None
    sev_set = set(severities_filter) if severities_filter else None

    exported_records: list[dict[str, Any]] = []
    for f in loaded.findings:
        fid = str(f["finding_id"])
        dec = decisions.get(fid)
        dec_val = dec["decision"] if dec else None
        if dec_set is not None and dec_val not in dec_set:
            continue
        if sev_set is not None and f.get("severity") not in sev_set:
            continue
        enriched = dict(f)
        enriched["review_decision"] = dec_val
        enriched["review_note"] = dec["note"] if dec else ""
        enriched["reviewer"] = dec["reviewer"] if dec else ""
        enriched["reviewed_at_utc"] = dec["updated_at_utc"] if dec else None
        enriched["status"] = "reviewed" if dec_val else f.get("status", "new")
        exported_records.append(enriched)

    ts = datetime.now(UTC).strftime("%Y-%m-%d_%H%M%S")
    out_root = output_dir if output_dir is not None else (workspace / "exports" / f"{ts}_review_export")
    out_root.mkdir(parents=True, exist_ok=True)

    jsonl_path = out_root / "review_package.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as fh:
        for rec in exported_records:
            fh.write(json.dumps(rec) + "\n")

    csv_path = out_root / "review_package.csv"
    fieldnames = [
        "finding_id",
        "severity",
        "category",
        "info_category",
        "type",
        "image_path",
        "object_id",
        "class_name",
        "source_file",
        "source_line",
        "review_decision",
        "review_note",
        "reviewer",
        "explanation",
        "recommended_action",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rec in exported_records:
            writer.writerow({k: rec.get(k, "") for k in fieldnames})

    summary_path = out_root / "review_summary.json"
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "run_id": run_id,
                "exported_at_utc": datetime.now(UTC).isoformat(),
                "total_exported_findings": len(exported_records),
                "decisions_filter": decisions_filter,
                "severities_filter": severities_filter,
                "source_dataset_mutated": False,
                "note": "Informational DIQ review notes only; source annotations remain unchanged.",
            },
            fh,
            indent=2,
        )

    outputs: dict[str, Path] = {
        "jsonl": jsonl_path,
        "csv": csv_path,
        "summary": summary_path,
    }
    if neg_marks:
        neg_path = out_root / "negative_images.csv"
        with open(neg_path, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(
                fh,
                fieldnames=["image_id", "relative_path", "is_intentional_negative", "note", "updated_at_utc"],
            )
            w.writeheader()
            for row in neg_marks.values():
                w.writerow(row)
        outputs["negative_images"] = neg_path

    if dup_marks:
        dup_path = out_root / "duplicate_group_marks.json"
        with open(dup_path, "w", encoding="utf-8") as fh:
            json.dump(list(dup_marks.values()), fh, indent=2)
        outputs["duplicate_marks"] = dup_path

    return outputs
