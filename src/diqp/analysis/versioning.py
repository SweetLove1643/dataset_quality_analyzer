"""Module O: Immutable dataset version comparison and regression alerts."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from typing import Any

import numpy as np

from diqp.analysis.embeddings import load_embedding_index
from diqp.storage.artifacts import load_run_artifacts


def resolve_run_dir(workspace: Path | None, run_ref: str) -> Path:
    """Resolve either an explicit run directory path or a run_id inside `workspace/runs/`."""
    cand = Path(run_ref)
    if cand.is_dir() and (cand / "summary.json").is_file():
        return cand.resolve()
    if workspace is not None:
        in_ws = workspace / "runs" / run_ref
        if in_ws.is_dir() and (in_ws / "summary.json").is_file():
            return in_ws.resolve()
    raise FileNotFoundError(f"Could not locate run directory for '{run_ref}'.")


def _load_images_csv(run_dir: Path) -> dict[str, dict[str, str]]:
    csv_path = run_dir / "statistics" / "images.csv"
    out: dict[str, dict[str, str]] = {}
    if not csv_path.is_file():
        return out
    with open(csv_path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rp = row.get("relative_path")
            if rp:
                out[rp] = row
    return out


def compare_runs(run_a_dir: Path, run_b_dir: Path) -> dict[str, Any]:
    """Compare two immutable DIQP run directories (A = baseline, B = newer)."""
    a = load_run_artifacts(run_a_dir)
    b = load_run_artifacts(run_b_dir)

    ma, mb = a.manifest, b.manifest
    sa, sb = a.summary, b.summary

    imgs_a = _load_images_csv(run_a_dir)
    imgs_b = _load_images_csv(run_b_dir)
    paths_a = set(imgs_a.keys())
    paths_b = set(imgs_b.keys())

    added_imgs = sorted(paths_b - paths_a)
    removed_imgs = sorted(paths_a - paths_b)
    common_imgs = sorted(paths_a & paths_b)
    changed_content: list[str] = []
    changed_obj_count: list[dict[str, Any]] = []
    for p in common_imgs:
        ra, rb = imgs_a[p], imgs_b[p]
        if (ra.get("sha256") and rb.get("sha256") and ra["sha256"] != rb["sha256"]) or (
            ra.get("width") != rb.get("width") or ra.get("height") != rb.get("height")
        ):
            changed_content.append(p)
        if ra.get("object_count") != rb.get("object_count"):
            changed_obj_count.append(
                {"relative_path": p, "objects_a": int(ra.get("object_count") or 0), "objects_b": int(rb.get("object_count") or 0)}
            )

    tot_a = sa.get("statistics", {}).get("totals", {})
    tot_b = sb.get("statistics", {}).get("totals", {})

    # Class deltas
    cls_a = {c["class_name"]: c for c in sa.get("statistics", {}).get("classes", [])}
    cls_b = {c["class_name"]: c for c in sb.get("statistics", {}).get("classes", [])}
    all_classes = sorted(set(cls_a.keys()) | set(cls_b.keys()))
    class_deltas: list[dict[str, Any]] = []
    for cname in all_classes:
        oa = int(cls_a.get(cname, {}).get("object_count", 0))
        ob = int(cls_b.get(cname, {}).get("object_count", 0))
        ia = int(cls_a.get(cname, {}).get("image_count", 0))
        ib = int(cls_b.get(cname, {}).get("image_count", 0))
        pct_chg = round(((ob - oa) / oa) * 100.0, 2) if oa > 0 else (100.0 if ob > 0 else 0.0)
        class_deltas.append(
            {
                "class_name": cname,
                "objects_a": oa,
                "objects_b": ob,
                "object_delta": ob - oa,
                "object_pct_change": pct_chg,
                "images_a": ia,
                "images_b": ib,
                "image_delta": ib - ia,
            }
        )

    # Source group deltas
    sg_a = {s["source_group"]: s for s in sa.get("statistics", {}).get("source_groups", [])}
    sg_b = {s["source_group"]: s for s in sb.get("statistics", {}).get("source_groups", [])}
    source_deltas = [
        {
            "source_group": sg,
            "images_a": int(sg_a.get(sg, {}).get("image_count", 0)),
            "images_b": int(sg_b.get(sg, {}).get("image_count", 0)),
            "delta": int(sg_b.get(sg, {}).get("image_count", 0)) - int(sg_a.get(sg, {}).get("image_count", 0)),
        }
        for sg in sorted(set(sg_a.keys()) | set(sg_b.keys()))
    ]

    # Findings deltas
    fa_ids = {f["finding_id"]: f for f in a.findings}
    fb_ids = {f["finding_id"]: f for f in b.findings}
    new_findings = [fb_ids[fid] for fid in sorted(set(fb_ids) - set(fa_ids))]
    resolved_findings = [fa_ids[fid] for fid in sorted(set(fa_ids) - set(fb_ids))]

    types_a = sa.get("findings_summary", {}).get("by_type", {})
    types_b = sb.get("findings_summary", {}).get("by_type", {})
    type_deltas = {
        t: int(types_b.get(t, 0)) - int(types_a.get(t, 0))
        for t in sorted(set(types_a) | set(types_b))
        if int(types_b.get(t, 0)) - int(types_a.get(t, 0)) != 0
    }

    # Duplicates & leakage deltas
    da = sa.get("duplicates") or {}
    db = sb.get("duplicates") or {}
    dup_deltas = {
        "exact_duplicate_groups_delta": int(db.get("exact_duplicate_groups", 0)) - int(da.get("exact_duplicate_groups", 0)),
        "near_duplicate_groups_delta": (
            int(db.get("phash_near_duplicate_groups", 0)) - int(da.get("phash_near_duplicate_groups", 0))
        ),
        "split_leakage_groups_a": int(da.get("split_leakage_groups", 0)),
        "split_leakage_groups_b": int(db.get("split_leakage_groups", 0)),
        "split_leakage_delta": int(db.get("split_leakage_groups", 0)) - int(da.get("split_leakage_groups", 0)),
    }

    # Geometry deltas
    ga = sa.get("geometry") or {}
    gb = sb.get("geometry") or {}
    geom_deltas = {
        "border_clipped_pct_a": ga.get("border_clipped_pct"),
        "border_clipped_pct_b": gb.get("border_clipped_pct"),
        "valid_boxes_a": ga.get("valid_boxes_analyzed"),
        "valid_boxes_b": gb.get("valid_boxes_analyzed"),
    }

    # Embedding drift ONLY when encoder name, revision, and preprocessing match
    idx_a = load_embedding_index(run_a_dir)
    idx_b = load_embedding_index(run_b_dir)
    embedding_drift: dict[str, Any] = {"compatible": False, "status": "not_available"}
    if idx_a is not None and idx_b is not None:
        enc_a = idx_a["meta"].get("encoder", {})
        enc_b = idx_b["meta"].get("encoder", {})
        sig_a = (enc_a.get("name"), enc_a.get("revision"), enc_a.get("preprocessing_version"))
        sig_b = (enc_b.get("name"), enc_b.get("revision"), enc_b.get("preprocessing_version"))
        if sig_a != sig_b:
            embedding_drift = {
                "compatible": False,
                "status": "incompatible_encoders_skipped",
                "encoder_a": enc_a,
                "encoder_b": enc_b,
                "warning": (
                    f"Cannot compare embedding drift across different encoders/revisions: "
                    f"{sig_a} vs {sig_b}."
                ),
            }
        else:
            mat_a = idx_a["image_embeddings"]
            mat_b = idx_b["image_embeddings"]
            if mat_a.shape[0] > 0 and mat_b.shape[0] > 0:
                mean_a = mat_a.mean(axis=0)
                mean_b = mat_b.mean(axis=0)
                na = mean_a / max(float(np.linalg.norm(mean_a)), 1e-12)
                nb = mean_b / max(float(np.linalg.norm(mean_b)), 1e-12)
                cos_dist = 1.0 - float(na @ nb)
                l2_dist = float(np.linalg.norm(mean_a - mean_b))
                embedding_drift = {
                    "compatible": True,
                    "status": "computed",
                    "encoder": enc_b,
                    "mean_image_cosine_distance": round(cos_dist, 6),
                    "centroid_l2_distance": round(l2_dist, 6),
                }

    # Regression alerts
    alerts: list[dict[str, str]] = []
    oob_delta = int(types_b.get("bbox_out_of_bounds", 0)) - int(types_a.get("bbox_out_of_bounds", 0))
    if oob_delta > 0:
        alerts.append(
            {
                "severity": "high",
                "code": "additional_out_of_bounds_boxes",
                "message_en": f"New version has {oob_delta} additional out-of-bounds box(es).",
                "message_vi": f"Phiên bản mới tăng thêm {oob_delta} bounding box vượt biên ảnh.",
            }
        )

    crit_delta = int(sb.get("findings_summary", {}).get("by_severity", {}).get("critical", 0)) - int(
        sa.get("findings_summary", {}).get("by_severity", {}).get("critical", 0)
    )
    if crit_delta > 0:
        alerts.append(
            {
                "severity": "critical",
                "code": "new_critical_structural_errors",
                "message_en": f"New version introduced {crit_delta} additional critical structural error(s).",
                "message_vi": f"Phiên bản mới phát sinh thêm {crit_delta} lỗi cấu trúc mức độ Nghiêm trọng (critical).",
            }
        )

    if dup_deltas["split_leakage_delta"] > 0:
        alerts.append(
            {
                "severity": "high",
                "code": "new_split_leakage",
                "message_en": f"Split leakage increased by {dup_deltas['split_leakage_delta']} group(s).",
                "message_vi": f"Rò rỉ giữa các tập split tăng thêm {dup_deltas['split_leakage_delta']} nhóm.",
            }
        )

    for cd in class_deltas:
        if cd["objects_a"] >= 5 and cd["object_pct_change"] <= -20.0:
            alerts.append(
                {
                    "severity": "medium",
                    "code": "class_object_drop",
                    "message_en": f"Class '{cd['class_name']}' decreased by {abs(cd['object_pct_change']):.1f}% ({cd['objects_a']} -> {cd['objects_b']}).",
                    "message_vi": f"Lớp '{cd['class_name']}' giảm {abs(cd['object_pct_change']):.1f}% số lượng đối tượng ({cd['objects_a']} -> {cd['objects_b']}).",
                }
            )

    for f in b.findings:
        if f.get("type") == "source_absent_from_split":
            alerts.append(
                {
                    "severity": "medium",
                    "code": "source_absent_from_split",
                    "message_en": str(f.get("explanation", "")),
                    "message_vi": f"Nhóm nguồn bị thiếu trong một tập split: {f.get('explanation', '')}",
                }
            )

    return {
        "compared_at_utc": datetime.now(UTC).isoformat(),
        "run_a": {"run_id": ma["run_id"], "dataset_fingerprint": ma["dataset_fingerprint"], "created_at_utc": ma["created_at_utc"]},
        "run_b": {"run_id": mb["run_id"], "dataset_fingerprint": mb["dataset_fingerprint"], "created_at_utc": mb["created_at_utc"]},
        "fingerprint_changed": ma["dataset_fingerprint"] != mb["dataset_fingerprint"],
        "images_diff": {
            "count_a": int(tot_a.get("total_images", len(imgs_a))),
            "count_b": int(tot_b.get("total_images", len(imgs_b))),
            "delta": int(tot_b.get("total_images", len(imgs_b))) - int(tot_a.get("total_images", len(imgs_a))),
            "added": added_imgs,
            "removed": removed_imgs,
            "changed_content": changed_content,
            "changed_object_count": changed_obj_count,
        },
        "objects_diff": {
            "count_a": int(tot_a.get("total_objects", 0)),
            "count_b": int(tot_b.get("total_objects", 0)),
            "delta": int(tot_b.get("total_objects", 0)) - int(tot_a.get("total_objects", 0)),
        },
        "class_deltas": class_deltas,
        "source_group_deltas": source_deltas,
        "duplicates_and_leakage_deltas": dup_deltas,
        "geometry_deltas": geom_deltas,
        "findings_diff": {
            "new_count": len(new_findings),
            "resolved_count": len(resolved_findings),
            "by_type_delta": type_deltas,
        },
        "embedding_drift": embedding_drift,
        "regression_alerts": alerts,
    }


def save_comparison_artifacts(workspace: Path, diff: dict[str, Any]) -> tuple[Path, Path]:
    """Persist JSON and Vietnamese HTML diff report inside `workspace/comparisons/`."""
    comp_dir = workspace / "comparisons"
    comp_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y-%m-%d_%H%M%S")
    stem = f"{ts}_{diff['run_a']['run_id']}_vs_{diff['run_b']['run_id']}"
    json_path = comp_dir / f"{stem}.json"
    html_path = comp_dir / f"{stem}.html"

    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(diff, fh, indent=2)

    alerts_html = "".join(
        f"<li><strong>[{escape(a['severity'])}]</strong> {escape(a['message_vi'])}</li>"
        for a in diff["regression_alerts"]
    ) or "<li>Không phát hiện cảnh báo hồi quy nào.</li>"

    cls_rows = "".join(
        f"<tr><td>{escape(c['class_name'])}</td><td>{c['objects_a']}</td><td>{c['objects_b']}</td>"
        f"<td>{c['object_delta']:+d} ({c['object_pct_change']:+.1f}%)</td></tr>"
        for c in diff["class_deltas"]
    )

    drift = diff["embedding_drift"]
    drift_text = (
        f"Tương thích ({escape(str(drift.get('encoder', {}).get('name')))}): "
        f"cosine_dist={drift.get('mean_image_cosine_distance')}, l2_dist={drift.get('centroid_l2_distance')}"
        if drift.get("compatible")
        else escape(str(drift.get("warning") or drift.get("status")))
    )

    html = f"""<!DOCTYPE html>
<html lang="vi">
<head><meta charset="utf-8" /><title>So sánh phiên bản dataset — DIQP</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px; background: #f8fafc; color: #0f172a; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; margin-bottom: 16px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
  th, td {{ padding: 8px; border-bottom: 1px solid #e2e8f0; text-align: left; }}
</style></head>
<body>
  <h1>So sánh phiên bản Dataset (Module O — Chỉ thông tin)</h1>
  <div class="card">
    <p><strong>Phiên bản A (gốc):</strong> {escape(diff['run_a']['run_id'])} | <strong>Phiên bản B (mới):</strong> {escape(diff['run_b']['run_id'])}</p>
    <p><strong>Ảnh:</strong> {diff['images_diff']['count_a']} → {diff['images_diff']['count_b']} ({diff['images_diff']['delta']:+d}) |
       Thêm: {len(diff['images_diff']['added'])}, Xóa: {len(diff['images_diff']['removed'])}, Đổi nội dung: {len(diff['images_diff']['changed_content'])}</p>
    <p><strong>Đối tượng:</strong> {diff['objects_diff']['count_a']} → {diff['objects_diff']['count_b']} ({diff['objects_diff']['delta']:+d})</p>
    <p><strong>Trôi dịch Embedding (Embedding Drift):</strong> {drift_text}</p>
  </div>
  <div class="card"><h2>Cảnh báo hồi quy</h2><ul>{alerts_html}</ul></div>
  <div class="card"><h2>Biến động theo lớp</h2>
    <table><thead><tr><th>Lớp</th><th>Phiên bản A</th><th>Phiên bản B</th><th>Thay đổi</th></tr></thead><tbody>{cls_rows}</tbody></table>
  </div>
</body></html>"""

    with open(html_path, "w", encoding="utf-8") as fh:
        fh.write(html)
    return json_path, html_path
