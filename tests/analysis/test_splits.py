"""Tests for informational split-report, plan-splits simulation, and staleness checks."""

from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image, ImageDraw
from typer.testing import CliRunner

from diqp.adapters import get_adapter
from diqp.analysis.duplicates import run_duplicate_detection
from diqp.analysis.splits import (
    check_split_manifest_staleness,
    simulate_split_proposal,
)
from diqp.cli import app
from diqp.config import DiqpConfig, ProjectConfig
from diqp.core.discovery import discover_files
from tests.conftest import snapshot_tree, write_jpeg, write_text

runner = CliRunner()


def _pattern_jpg(path: Path, cam_idx: int, frame: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (96, 96), (25, 35, 55))
    draw = ImageDraw.Draw(im)
    if cam_idx == 1:
        draw.rectangle([8, 8, 44, 88], fill=(230, 80, 40))
    elif cam_idx == 2:
        draw.ellipse([30, 12, 86, 68], fill=(40, 210, 140))
    elif cam_idx == 3:
        draw.polygon([(10, 85), (48, 10), (86, 85)], fill=(210, 210, 40))
    else:
        for y in range(6, 90, 18):
            draw.rectangle([10, y, 86, y + 6], fill=(180, 90, 230))
    draw.rectangle([frame, frame, frame + 8, frame + 8], fill=(255, 255, 255))
    im.save(path, format="JPEG")
    im.close()


def _voc(fn: str, cls_name: str = "person") -> str:
    return (
        f"<annotation><filename>{fn}</filename>"
        "<size><width>100</width><height>100</height><depth>3</depth></size>"
        f"<object><name>{cls_name}</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>50</xmax><ymax>60</ymax></bndbox></object>"
        "</annotation>"
    )


def test_group_stratified_chronological_source_holdout_and_staleness(tmp_path: Path) -> None:
    ds = tmp_path / "split_sim_ds"
    # 4 distinct-scene source groups with burst sequences
    for cam_idx in range(1, 5):
        cam = f"cam_{cam_idx:02d}"
        for frame in (10, 11):
            fname = f"seq_{frame}.jpg"
            _pattern_jpg(ds / cam / fname, cam_idx, frame)
            cls = "shadow" if (cam_idx == 1 and frame == 10) else "person"
            write_text(ds / cam / f"seq_{frame}.xml", _voc(fname, cls_name=cls))

    cfg = DiqpConfig(project=ProjectConfig(name="sim", dataset_root=ds))
    disc = discover_files(ds, [".jpg"])
    dataset = get_adapter("voc_xml").parse(ds, disc, cfg)
    _, dup_payload, _ = run_duplicate_detection(dataset, cfg)

    # 1. Group-stratified must have 0 forbidden crossings and keep bursts together
    prop_gs = simulate_split_proposal(
        dataset,
        strategy="group_stratified",
        ratios={"train": 0.5, "val": 0.25, "test": 0.25},
        seed=42,
        group_by="source_group",
        duplicate_groups_payload=dup_payload,
    )
    assert prop_gs["status"] == "ok"
    assert prop_gs["applied"] is False
    assert prop_gs["forbidden_group_crossings"] == 0
    assert "Suggested split simulation" in prop_gs["title"]
    # Class 'shadow' only appears in 1 group -> rare-class warning must be emitted
    assert any("shadow" in w for w in prop_gs["warnings"])

    # Deterministic reproducibility check
    prop_gs_2 = simulate_split_proposal(
        dataset,
        strategy="group_stratified",
        ratios={"train": 0.5, "val": 0.25, "test": 0.25},
        seed=42,
        group_by="source_group",
        duplicate_groups_payload=dup_payload,
    )
    assert prop_gs["assignments"] == prop_gs_2["assignments"]

    # 2. Chronological & source_holdout
    prop_chr = simulate_split_proposal(
        dataset,
        strategy="chronological",
        ratios={"train": 0.6, "val": 0.2, "test": 0.2},
        duplicate_groups_payload=dup_payload,
    )
    assert prop_chr["status"] == "ok"
    assert prop_chr["forbidden_group_crossings"] == 0

    prop_sh = simulate_split_proposal(
        dataset,
        strategy="source_holdout",
        ratios={"train": 0.5, "val": 0.25, "test": 0.25},
        duplicate_groups_payload=dup_payload,
    )
    assert prop_sh["status"] == "ok"
    assert prop_sh["forbidden_group_crossings"] == 0

    # 3. Random emits leakage warning because burst groups exist
    prop_rnd = simulate_split_proposal(
        dataset,
        strategy="random",
        ratios={"train": 0.6, "val": 0.2, "test": 0.2},
        duplicate_groups_payload=dup_payload,
    )
    assert any("leak" in w.lower() for w in prop_rnd["warnings"])

    # 4. Staleness detection after adding an image
    write_jpeg(ds / "cam_04" / "seq_99.jpg", 100, 100)
    write_text(ds / "cam_04" / "seq_99.xml", _voc("seq_99.jpg"))
    disc2 = discover_files(ds, [".jpg"])
    dataset2 = get_adapter("voc_xml").parse(ds, disc2, cfg)
    stale = check_split_manifest_staleness(prop_gs, dataset2)
    assert stale["is_stale"] is True
    assert "cam_04/seq_99.jpg" in stale["added_images"]


def test_impossible_constraints_when_single_duplicate_group_cannot_split(tmp_path: Path) -> None:
    ds = tmp_path / "impossible_ds"
    write_jpeg(ds / "a.jpg", 100, 100)
    write_text(ds / "a.xml", _voc("a.jpg"))
    shutil.copy2(ds / "a.jpg", ds / "b.jpg")
    write_text(ds / "b.xml", _voc("b.jpg"))
    shutil.copy2(ds / "a.jpg", ds / "c.jpg")
    write_text(ds / "c.xml", _voc("c.jpg"))

    cfg = DiqpConfig(project=ProjectConfig(name="imp", dataset_root=ds))
    disc = discover_files(ds, [".jpg"])
    dataset = get_adapter("voc_xml").parse(ds, disc, cfg)
    _, dup_payload, _ = run_duplicate_detection(dataset, cfg)

    prop = simulate_split_proposal(
        dataset,
        strategy="group_stratified",
        ratios={"train": 0.7, "val": 0.2, "test": 0.1},
        duplicate_groups_payload=dup_payload,
    )
    assert prop["status"] == "impossible_constraints"
    assert prop["assignments"] == []


def test_cli_split_report_and_plan_splits_immutable_source(tmp_path: Path) -> None:
    ds = tmp_path / "cli_splits_ds"
    ws = tmp_path / "DIQ-workspace"
    for idx in range(1, 5):
        write_jpeg(ds / f"cam_{idx}" / "f1.jpg", 100, 100, color=(idx * 50, 40, 60))
        write_text(ds / f"cam_{idx}" / "f1.xml", _voc("f1.jpg"))

    before = snapshot_tree(ds)

    r_rep = runner.invoke(app, ["split-report", str(ds), "--workspace", str(ws)])
    assert r_rep.exit_code == 0, r_rep.output
    assert "not_provided" in r_rep.output
    assert snapshot_tree(ds) == before

    r_plan = runner.invoke(
        app,
        ["plan-splits", str(ds), "--workspace", str(ws), "--strategy", "group_stratified", "--group-by", "source_group"],
    )
    assert r_plan.exit_code == 0, r_plan.output
    assert "NOT APPLIED" in r_plan.output
    assert (ws / "splits").is_dir()
    assert snapshot_tree(ds) == before
