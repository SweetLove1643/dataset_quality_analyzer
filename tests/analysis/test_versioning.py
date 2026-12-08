"""Tests for Module O dataset versioning, run comparison, embedding drift, and regression alerts."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from diqp.analysis.versioning import compare_runs
from diqp.cli import app
from tests.conftest import write_jpeg, write_text

runner = CliRunner()


def test_version_compare_regression_alerts_and_encoder_compat(tmp_path: Path) -> None:
    ds = tmp_path / "ver_ds"
    ws = tmp_path / "DIQ-workspace"

    # Version A: 2 images, 5 car objects, 1 person object
    write_jpeg(ds / "img1.jpg", 100, 100, color=(40, 80, 120))
    car_objs = "".join(
        f"<object><name>car</name><bndbox><xmin>{10 + i*15}</xmin><ymin>10</ymin><xmax>{20 + i*15}</xmax><ymax>30</ymax></bndbox></object>"
        for i in range(5)
    )
    write_text(
        ds / "img1.xml",
        "<annotation><filename>img1.jpg</filename><size><width>100</width><height>100</height><depth>3</depth></size>"
        f"{car_objs}</annotation>",
    )
    write_jpeg(ds / "img2.jpg", 100, 100, color=(150, 90, 40))
    write_text(
        ds / "img2.xml",
        "<annotation><filename>img2.jpg</filename><size><width>100</width><height>100</height><depth>3</depth></size>"
        "<object><name>person</name><bndbox><xmin>20</xmin><ymin>20</ymin><xmax>60</xmax><ymax>80</ymax></bndbox></object>"
        "</annotation>",
    )

    r1 = runner.invoke(app, ["analyze", str(ds), "--workspace", str(ws), "--no-thumbnails"])
    assert r1.exit_code == 0, r1.output
    run_a = sorted((ws / "runs").iterdir(), key=lambda p: p.stat().st_mtime_ns)[-1]

    # Version B: remove img2, add img3, modify img1 pixels & drop car count by 50% + add out-of-bounds box
    (ds / "img2.jpg").unlink()
    (ds / "img2.xml").unlink()
    write_jpeg(ds / "img1.jpg", 100, 100, color=(200, 10, 10))
    write_text(
        ds / "img1.xml",
        "<annotation><filename>img1.jpg</filename><size><width>100</width><height>100</height><depth>3</depth></size>"
        "<object><name>car</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>140</xmax><ymax>50</ymax></bndbox></object>"
        "</annotation>",
    )
    write_jpeg(ds / "img3.jpg", 100, 100, color=(10, 200, 80))
    write_text(
        ds / "img3.xml",
        "<annotation><filename>img3.jpg</filename><size><width>100</width><height>100</height><depth>3</depth></size>"
        "<object><name>person</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>50</xmax><ymax>70</ymax></bndbox></object>"
        "</annotation>",
    )

    r2 = runner.invoke(app, ["analyze", str(ds), "--workspace", str(ws), "--no-thumbnails"])
    assert r2.exit_code == 0, r2.output
    run_b = sorted((ws / "runs").iterdir(), key=lambda p: p.stat().st_mtime_ns)[-1]

    r_cmp = runner.invoke(app, ["compare", run_a.name, run_b.name, "--workspace", str(ws)])
    assert r_cmp.exit_code == 0, r_cmp.output
    comp_jsons = sorted((ws / "comparisons").glob("*.json"))
    comp_htmls = sorted((ws / "comparisons").glob("*.html"))
    assert comp_jsons and comp_htmls

    diff = json.loads(comp_jsons[-1].read_text(encoding="utf-8"))
    assert diff["fingerprint_changed"] is True
    assert diff["images_diff"]["added"] == ["img3.jpg"]
    assert diff["images_diff"]["removed"] == ["img2.jpg"]
    assert diff["images_diff"]["changed_content"] == ["img1.jpg"]
    assert diff["embedding_drift"]["compatible"] is True
    alert_codes = {a["code"] for a in diff["regression_alerts"]}
    assert "additional_out_of_bounds_boxes" in alert_codes
    assert "class_object_drop" in alert_codes

    # Mutate run_b embedding meta to a different encoder -> must refuse drift comparison
    meta_p = run_b / "embedding_index" / "meta.json"
    meta_data = json.loads(meta_p.read_text(encoding="utf-8"))
    meta_data["encoder"]["name"] = "dinov2_vits14"
    meta_p.write_text(json.dumps(meta_data), encoding="utf-8")
    diff_incompat = compare_runs(run_a, run_b)
    assert diff_incompat["embedding_drift"]["compatible"] is False
    assert diff_incompat["embedding_drift"]["status"] == "incompatible_encoders_skipped"
