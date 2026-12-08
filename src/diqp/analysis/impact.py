"""Module P: Existing model evaluation evidence & compatible comparison analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from diqp.core.ids import make_finding_id
from diqp.core.schemas import (
    CanonicalDataset,
    FindingCategory,
    FindingRecord,
    InfoCategory,
    Severity,
)


def _normalize_protocol(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True)
    return str(value).strip()


def _has_valid_denominators(rows: Any) -> bool:
    if not rows:
        return False
    if isinstance(rows, dict):
        values = list(rows.values())
    elif isinstance(rows, list):
        values = rows
    else:
        return False
    for item in values:
        if not isinstance(item, dict):
            continue
        if any(
            k in item and item[k] is not None and int(item[k]) > 0
            for k in ("count", "support", "gt_objects", "images", "denominator")
        ):
            return True
    return False


def load_evaluation_summary(path: Path) -> dict[str, Any]:
    """Load an existing evaluation JSON artifact without executing or modifying models."""
    resolved = path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Evaluation summary not found: {resolved}")
    data = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Evaluation summary JSON must be an object.")
    data["_source_path"] = str(resolved)
    return data


def analyze_evaluation_evidence(
    summary_path: Path,
    dataset: CanonicalDataset | None = None,
    compare_summary_path: Path | None = None,
) -> tuple[dict[str, Any], list[FindingRecord]]:
    """Validate and summarize existing evaluation evidence, plus compatible comparison."""
    primary = load_evaluation_summary(summary_path)
    findings: list[FindingRecord] = []

    missing_fields: list[str] = []
    for req in ("dataset_fingerprint", "metric_definitions", "evaluation_protocol", "overall_metrics"):
        if not primary.get(req):
            missing_fields.append(req)

    dataset_match: bool | None = None
    if dataset is not None and primary.get("dataset_fingerprint"):
        dataset_match = str(primary["dataset_fingerprint"]) == dataset.dataset_fingerprint
        if not dataset_match:
            findings.append(
                FindingRecord(
                    finding_id=make_finding_id(
                        "eval_dataset_fingerprint_mismatch",
                        None,
                        None,
                        primary["_source_path"],
                        None,
                    ),
                    category=FindingCategory.model,
                    info_category=InfoCategory.statistical_observation,
                    type="eval_dataset_fingerprint_mismatch",
                    severity=Severity.medium,
                    confidence=0.95,
                    source_file=primary["_source_path"],
                    evidence={
                        "eval_fingerprint": primary.get("dataset_fingerprint"),
                        "current_dataset_fingerprint": dataset.dataset_fingerprint,
                    },
                    explanation=(
                        "Existing evaluation summary references a different dataset_fingerprint "
                        "than the currently inspected dataset."
                    ),
                    limitations="Slice comparisons reflect the evaluated dataset version, not necessarily current edits.",
                    recommended_action="Verify whether evaluation came from an earlier dataset snapshot.",
                )
            )

    slices_status: dict[str, Any] = {}
    missing_or_incomplete: list[str] = []
    for slice_name in ("per_class", "per_size", "per_source"):
        raw_slice = primary.get(slice_name)
        if raw_slice is None:
            slices_status[slice_name] = {"status": "not_provided", "rows": None}
            missing_or_incomplete.append(f"{slice_name}: not provided")
        elif _has_valid_denominators(raw_slice):
            slices_status[slice_name] = {"status": "available", "rows": raw_slice}
        else:
            slices_status[slice_name] = {
                "status": "incomplete_denominators",
                "rows": None,
                "reason": "Missing positive denominators (count/support/gt_objects/images).",
            }
            missing_or_incomplete.append(f"{slice_name}: missing denominators")

    comparison: dict[str, Any] | None = None
    if compare_summary_path is not None:
        other = load_evaluation_summary(compare_summary_path)
        reasons: list[str] = []
        fp_a = str(primary.get("dataset_fingerprint") or "")
        fp_b = str(other.get("dataset_fingerprint") or "")
        if not fp_a or not fp_b:
            reasons.append("Missing dataset_fingerprint in one or both evaluation summaries.")
        elif fp_a != fp_b:
            reasons.append(f"dataset_fingerprint differs ('{fp_a}' vs '{fp_b}').")

        md_a = _normalize_protocol(primary.get("metric_definitions"))
        md_b = _normalize_protocol(other.get("metric_definitions"))
        if not md_a or not md_b:
            reasons.append("Missing metric_definitions in one or both summaries.")
        elif md_a != md_b:
            reasons.append("metric_definitions differ between the two summaries.")

        ep_a = _normalize_protocol(primary.get("evaluation_protocol"))
        ep_b = _normalize_protocol(other.get("evaluation_protocol"))
        if not ep_a or not ep_b:
            reasons.append("Missing evaluation_protocol in one or both summaries.")
        elif ep_a != ep_b:
            reasons.append("evaluation_protocol differs between the two summaries.")

        if reasons:
            comparison = {
                "compatible": False,
                "baseline_path": primary["_source_path"],
                "candidate_path": other["_source_path"],
                "incompatibility_reasons": reasons,
                "metric_deltas": {},
            }
            findings.append(
                FindingRecord(
                    finding_id=make_finding_id(
                        "incompatible_evaluation_comparison",
                        None,
                        None,
                        other["_source_path"],
                        None,
                        primary["_source_path"],
                    ),
                    category=FindingCategory.model,
                    info_category=InfoCategory.statistical_observation,
                    type="incompatible_evaluation_comparison",
                    severity=Severity.high,
                    confidence=0.98,
                    source_file=other["_source_path"],
                    evidence={
                        "baseline_path": primary["_source_path"],
                        "candidate_path": other["_source_path"],
                        "reasons": reasons,
                    },
                    explanation=(
                        "Refused direct metric delta comparison because evaluation summaries are not strictly compatible: "
                        + "; ".join(reasons)
                    ),
                    limitations="No metric delta computed across incompatible protocols or datasets.",
                    recommended_action="Re-run evaluation under identical dataset_fingerprint, metric_definitions, and protocol externally.",
                )
            )
        else:
            metrics_a = primary.get("overall_metrics") or {}
            metrics_b = other.get("overall_metrics") or {}
            deltas: dict[str, dict[str, float]] = {}
            for key in sorted(set(metrics_a) & set(metrics_b)):
                va = metrics_a[key]
                vb = metrics_b[key]
                if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                    deltas[key] = {
                        "baseline": round(float(va), 6),
                        "candidate": round(float(vb), 6),
                        "delta": round(float(vb) - float(va), 6),
                    }
            comparison = {
                "compatible": True,
                "baseline_path": primary["_source_path"],
                "candidate_path": other["_source_path"],
                "incompatibility_reasons": [],
                "metric_deltas": deltas,
            }

    evidence_summary: dict[str, Any] = {
        "status": "completed",
        "source_path": primary["_source_path"],
        "dataset_fingerprint": primary.get("dataset_fingerprint"),
        "matches_current_dataset": dataset_match,
        "experiment_metadata": primary.get("experiment_metadata") or {},
        "metric_definitions": primary.get("metric_definitions") or {},
        "evaluation_protocol": primary.get("evaluation_protocol") or {},
        "overall_metrics": primary.get("overall_metrics") or {},
        "slices": slices_status,
        "missing_metadata_fields": missing_fields,
        "missing_or_incomplete_slices": missing_or_incomplete,
        "comparison": comparison,
        "note": "Read-only summary of user-supplied evaluation artifacts; DIQP never triggers or modifies model training.",
    }
    return evidence_summary, findings
