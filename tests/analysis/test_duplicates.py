"""Tests for Module C: exact duplicates, perceptual near-duplicates, bursts, and split leakage."""

from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image, ImageDraw

from diqp.adapters import get_adapter
from diqp.analysis.duplicates import run_duplicate_detection
from diqp.config import DiqpConfig, ProjectConfig, SplitsConfig
from diqp.core.discovery import discover_files
from tests.conftest import write_text


def _textured_image(path: Path, shift: int = 0, quality: int = 92) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (128, 128), (30, 60, 110))
    draw = ImageDraw.Draw(im)
    draw.rectangle([16 + shift, 20, 88 + shift, 90], fill=(220, 180, 40))
    draw.ellipse([50, 40, 110, 100], fill=(40, 200, 150))
    im.save(path, format="JPEG", quality=quality)
    im.close()


def _voc(fn: str) -> str:
    return (
        f"<annotation><filename>{fn}</filename>"
        "<size><width>128</width><height>128</height><depth>3</depth></size>"
        "<object><name>obj</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>60</xmax><ymax>60</ymax></bndbox></object>"
        "</annotation>"
    )


def test_exact_near_burst_and_split_leakage(tmp_path: Path) -> None:
    ds = tmp_path / "dup_ds"
    # Train split: textured image + burst frames cam1/23_nov_100, 101
    _textured_image(ds / "train" / "23_nov_100.jpg", shift=0, quality=95)
    write_text(ds / "train" / "23_nov_100.xml", _voc("23_nov_100.jpg"))

    _textured_image(ds / "train" / "23_nov_101.jpg", shift=8, quality=95)
    write_text(ds / "train" / "23_nov_101.xml", _voc("23_nov_101.jpg"))

    # Val split: exact byte copy of train/23_nov_100.jpg + recompressed near-dup of train/23_nov_101.jpg
    (ds / "val").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ds / "train" / "23_nov_100.jpg", ds / "val" / "copied_100.jpg")
    write_text(ds / "val" / "copied_100.xml", _voc("copied_100.jpg"))

    _textured_image(ds / "val" / "recomp_101.jpg", shift=8, quality=45)
    write_text(ds / "val" / "recomp_101.xml", _voc("recomp_101.jpg"))

    cfg = DiqpConfig(
        project=ProjectConfig(name="dup", dataset_root=ds),
        splits=SplitsConfig(mode="use_existing"),
    )
    disc = discover_files(ds, [".jpg"])
    dataset = get_adapter("voc_xml").parse(ds, disc, cfg)
    dup_summary, dup_payload, findings = run_duplicate_detection(dataset, cfg)

    assert dup_summary["exact_duplicate_groups"] == 1
    assert dup_summary["burst_sequence_groups"] == 1
    assert dup_summary["split_leakage_groups"] >= 1

    ftypes = {f.type for f in findings}
    assert "exact_duplicate_group" in ftypes
    assert "exact_duplicate_split_leakage" in ftypes
    assert "burst_frame_sequence" in ftypes
    # Near-duplicate detection between train/23_nov_101 and val/recomp_101
    assert dup_summary["phash_near_duplicate_groups"] + dup_summary["dhash_near_duplicate_groups"] >= 1
    assert "near_duplicate_split_leakage" in ftypes

    # Confirm burst group did not pull in val/copied_100
    burst_grp = [g for g in dup_payload["groups"] if g["method"] == "burst_sequence"][0]
    assert burst_grp["member_count"] == 2
