"""End-to-end CLI workflow and strict read-only source immutability tests."""

from __future__ import annotations

import json
import re
from pathlib import Path

from typer.testing import CliRunner

from diqp.cli import app
from tests.conftest import snapshot_tree, write_jpeg, write_text

runner = CliRunner()


def _create_sample_dataset(ds: Path) -> None:
    write_jpeg(ds / "camera_01" / "frame_01.jpg", 120, 90)
    write_text(
        ds / "camera_01" / "frame_01.xml",
        "<annotation><filename>frame_01.jpg</filename>"
        "<size><width>120</width><height>90</height><depth>3</depth></size>"
        "<object><name>person</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>50</xmax><ymax>80</ymax></bndbox></object>"
        "</annotation>",
    )
    write_jpeg(ds / "camera_02" / "frame_01.jpg", 120, 90)
    write_text(
        ds / "camera_02" / "frame_01.xml",
        "<annotation><filename>frame_01.jpg</filename>"
        "<size><width>120</width><height>90</height><depth>3</depth></size>"
        "<object><name>car</name><bndbox><xmin>15</xmin><ymin>20</ymin><xmax>140</xmax><ymax>85</ymax></bndbox></object>"
        "</annotation>",
    )


def test_full_cli_workflow_and_source_immutability(tmp_path: Path) -> None:
    ds = tmp_path / "source_ds"
    ws = tmp_path / "DIQ-workspace"
    _create_sample_dataset(ds)

    before_snap = snapshot_tree(ds)

    # 1. init
    r_init = runner.invoke(app, ["init", str(ds), "--workspace", str(ws)])
    assert r_init.exit_code == 0, r_init.output
    assert (ws / "diqp.yaml").is_file()
    assert snapshot_tree(ds) == before_snap

    # 2. inspect --xml-sample
    r_insp = runner.invoke(app, ["inspect", str(ds), "--workspace", str(ws), "--xml-sample"])
    assert r_insp.exit_code == 0, r_insp.output
    assert "Matched image/annotation pairs: 2" in r_insp.output
    assert snapshot_tree(ds) == before_snap

    # 3. scan
    r_scan = runner.invoke(app, ["scan", str(ds), "--workspace", str(ws)])
    assert r_scan.exit_code == 0, r_scan.output
    assert snapshot_tree(ds) == before_snap

    # 4. analyze
    r_ana = runner.invoke(app, ["analyze", str(ds), "--workspace", str(ws)])
    assert r_ana.exit_code == 0, r_ana.output
    assert snapshot_tree(ds) == before_snap

    runs_dir = ws / "runs"
    run_dirs = sorted(
        (p for p in runs_dir.iterdir() if p.is_dir()),
        key=lambda p: ((p / "summary.json").stat().st_mtime_ns, p.name),
    )
    assert len(run_dirs) == 2  # one from scan, one from analyze
    latest_run = run_dirs[-1]

    for expected_rel in (
        "manifest.json",
        "config.resolved.yaml",
        "summary.json",
        "findings.jsonl",
        "statistics/class_statistics.csv",
        "statistics/images.csv",
        "statistics/objects.csv",
        "statistics/cooccurrence.csv",
        "statistics/source_groups.csv",
        "statistics/review_queue.csv",
        "report/index.html",
    ):
        assert (latest_run / expected_rel).is_file(), expected_rel

    # 5. Delete report/index.html and regenerate via `diqp report` without touching ds
    html_path = latest_run / "report" / "index.html"
    html_path.unlink()
    r_rep = runner.invoke(app, ["report", "--workspace", str(ws), "--run", latest_run.name])
    assert r_rep.exit_code == 0, r_rep.output
    assert html_path.is_file()
    assert snapshot_tree(ds) == before_snap

    html = html_path.read_text(encoding="utf-8")
    assert '<html lang="vi">' in html
    assert "Chưa cung cấp thông tin chia tập (split)" in html
    assert "Đánh giá &amp; Gợi ý Training" in html
    assert "Chất lượng tổng thể" in html
    assert "Đặt lại bộ lọc" in html
    assert "RF-DETR" in html
    assert "<svg" in html
    for untranslated in (
        "Total Images",
        "Findings by Severity",
        "Analysis Modules Status",
        "Independent Quality Dimensions",
        "Evidence-Based Recommendations",
        "Known Limitations",
        "Finding Detail",
        "No split metadata supplied",
    ):
        assert untranslated not in html, f"Unexpected English text in Vietnamese report: {untranslated}"
    # Enforce Section 21.2 forbidden action buttons check (English & Vietnamese)
    for forbidden_btn in (
        "Fix",
        "Repair",
        "Apply",
        "Relabel",
        "Move",
        "Delete",
        "Train",
        "Sync to CVAT",
        "Sửa",
        "Khắc phục",
        "Áp dụng",
        "Đổi nhãn",
        "Di chuyển",
        "Xóa",
        "Huấn luyện",
        "Đồng bộ CVAT",
    ):
        assert not re.search(rf"<button[^>]*>\s*{re.escape(forbidden_btn)}\s*</button>", html, re.IGNORECASE)

    # Also verify optional English report regeneration
    r_rep_en = runner.invoke(app, ["report", "--workspace", str(ws), "--run", latest_run.name, "--lang", "en"])
    assert r_rep_en.exit_code == 0, r_rep_en.output
    html_en = html_path.read_text(encoding="utf-8")
    assert '<html lang="en">' in html_en
    assert "No split metadata supplied" in html_en

    # Verify summary.json structure
    summary = json.loads((latest_run / "summary.json").read_text(encoding="utf-8"))
    assert summary["statistics"]["totals"]["total_images"] == 2
    assert summary["statistics"]["totals"]["total_objects"] == 2
    assert summary["findings_summary"]["by_type"].get("bbox_out_of_bounds") == 1


def test_workspace_inside_dataset_rejected_by_cli(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    _create_sample_dataset(ds)
    before = snapshot_tree(ds)

    r_init = runner.invoke(app, ["init", str(ds), "--workspace", str(ds / ".diq")])
    assert r_init.exit_code != 0
    assert snapshot_tree(ds) == before

    r_ana = runner.invoke(app, ["analyze", str(ds), "--workspace", str(ds)])
    assert r_ana.exit_code != 0
    assert snapshot_tree(ds) == before


def test_unmapped_custom_xml_exits_nonzero_with_guidance(tmp_path: Path) -> None:
    ds = tmp_path / "cxml"
    ws = tmp_path / "ws"
    write_jpeg(ds / "a.jpg", 64, 64)
    write_text(ds / "a.xml", "<weird><item><cls>box</cls></item></weird>")
    before = snapshot_tree(ds)

    r_insp = runner.invoke(app, ["inspect", str(ds), "--xml-sample"])
    assert r_insp.exit_code == 0
    assert "requires_mapping" in r_insp.output
    assert "Starter xml_mapping YAML" in r_insp.output

    r_ana = runner.invoke(app, ["analyze", str(ds), "--workspace", str(ws)])
    assert r_ana.exit_code == 2
    assert snapshot_tree(ds) == before


def test_cli_audit_predictions_and_select_unlabeled(tmp_path: Path) -> None:
    ds = tmp_path / "ds_preds"
    ws = tmp_path / "ws_preds"
    unlabeled = tmp_path / "unlabeled_imgs"
    _create_sample_dataset(ds)
    write_jpeg(unlabeled / "u1.jpg", 64, 64, color=(10, 120, 200))
    write_jpeg(unlabeled / "u2.jpg", 64, 64, color=(200, 10, 20))

    preds_file = tmp_path / "preds.json"
    preds_file.write_text(
        json.dumps(
            [
                {
                    "image_path": "camera_01/frame_01.jpg",
                    "class_name": "person",
                    "score": 0.91,
                    "bbox_xyxy": [10.0, 10.0, 50.0, 80.0],
                },
                {
                    "image_path": "camera_02/frame_01.jpg",
                    "class_name": "person",
                    "score": 0.82,
                    "bbox_xyxy": [15.0, 20.0, 115.0, 85.0],
                },
            ]
        ),
        encoding="utf-8",
    )

    before_ds = snapshot_tree(ds)
    before_unlabeled = snapshot_tree(unlabeled)

    r_aud = runner.invoke(
        app,
        ["audit-predictions", str(ds), "--predictions", str(preds_file), "--workspace", str(ws)],
    )
    assert r_aud.exit_code == 0, r_aud.output
    assert "Model audit complete" in r_aud.output
    assert snapshot_tree(ds) == before_ds

    r_sel = runner.invoke(
        app,
        ["select-unlabeled", str(unlabeled), "--workspace", str(ws), "--budget", "2"],
    )
    assert r_sel.exit_code == 0, r_sel.output
    assert "selected=2/2" in r_sel.output
    assert snapshot_tree(unlabeled) == before_unlabeled


def test_cli_three_levels_and_full_check_workflow(tmp_path: Path) -> None:
    ds = tmp_path / "ds_levels"
    ws = tmp_path / "ws_levels"
    _create_sample_dataset(ds)
    before = snapshot_tree(ds)

    # Level 1: quick-check
    r_q = runner.invoke(app, ["quick-check", str(ds), "--workspace", str(ws)])
    assert r_q.exit_code == 0, r_q.output
    assert "mode=quick" in r_q.output
    assert "Training readiness:" in r_q.output
    assert snapshot_tree(ds) == before

    # Level 2: standard-check (runs G/H/I/J/K/M, skips D/E/F)
    r_s = runner.invoke(app, ["standard-check", str(ds), "--workspace", str(ws)])
    assert r_s.exit_code == 0, r_s.output
    assert "mode=standard" in r_s.output
    assert snapshot_tree(ds) == before

    runs_dir = ws / "runs"
    std_run = sorted(
        (p for p in runs_dir.iterdir() if p.is_dir()),
        key=lambda p: ((p / "summary.json").stat().st_mtime_ns, p.name),
    )[-1]
    std_sum = json.loads((std_run / "summary.json").read_text(encoding="utf-8"))
    std_mods = {m["module_id"]: m["status"] for m in std_sum["modules"]}
    assert std_mods["module_d_embeddings"] == "skipped"
    assert std_mods["module_g_geometry"] == "completed"
    assert (std_run / "training_readiness.json").is_file()
    assert (std_run / "split_report.json").is_file()

    # Alias --mode medium also resolves to standard cleanly
    r_med = runner.invoke(app, ["analyze", str(ds), "--workspace", str(ws), "--mode", "medium"])
    assert r_med.exit_code == 0, r_med.output
    assert "mode=standard" in r_med.output

    # Level 3: full-check with split simulation
    r_f = runner.invoke(app, ["full-check", str(ds), "--workspace", str(ws), "--plan-splits"])
    assert r_f.exit_code == 0, r_f.output
    assert "mode=full" in r_f.output
    assert "Split simulation" in r_f.output
    assert snapshot_tree(ds) == before
