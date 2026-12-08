"""Tests covering Section 20.6 pairing rules and XML schema discovery."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from diqp.adapters.voc_xml import VocXmlAdapter
from diqp.config import DiqpConfig, ProjectConfig
from diqp.core.discovery import discover_files, pair_sibling_files
from diqp.core.xml_inspector import inspect_xml_schema
from tests.conftest import write_jpeg, write_png, write_text


def _voc_xml(filename: str, w: int = 100, h: int = 80, cls_name: str = "person") -> str:
    return (
        "<annotation>"
        f"<filename>{filename}</filename>"
        f"<size><width>{w}</width><height>{h}</height><depth>3</depth></size>"
        f"<object><name>{cls_name}</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>50</xmax><ymax>60</ymax></bndbox></object>"
        "</annotation>"
    )


def test_sibling_pairing_and_edge_cases(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    # 1. Sibling pair
    write_jpeg(ds / "img_001.jpg")
    write_text(ds / "img_001.xml", _voc_xml("img_001.jpg"))
    # 2. Image without XML
    write_jpeg(ds / "neg_002.jpg")
    # 3. XML without image
    write_text(ds / "orphan_003.xml", _voc_xml("orphan_003.jpg"))
    # 4. Same basename in different subdirectories must NOT collide
    write_jpeg(ds / "camera_01" / "frame_01.jpg")
    write_text(ds / "camera_01" / "frame_01.xml", _voc_xml("frame_01.jpg", cls_name="car"))
    write_jpeg(ds / "camera_02" / "frame_01.jpg")
    write_text(ds / "camera_02" / "frame_01.xml", _voc_xml("frame_01.jpg", cls_name="bus"))
    # 5. Same stem .jpg and .png in same directory -> ambiguous
    write_jpeg(ds / "dup_stem.jpg")
    write_png(ds / "dup_stem.png")
    write_text(ds / "dup_stem.xml", _voc_xml("dup_stem.jpg"))
    # 6. Uppercase/lowercase extensions
    write_jpeg(ds / "upper_case.JPG")
    write_text(ds / "upper_case.XML", _voc_xml("upper_case.JPG"))

    disc = discover_files(ds, [".jpg", ".jpeg", ".png"])
    pairing = pair_sibling_files(disc.images, disc.xml_files)

    matched = {(p.image_rel, p.annotation_rel) for p in pairing.matched_pairs}
    assert ("img_001.jpg", "img_001.xml") in matched
    assert ("camera_01/frame_01.jpg", "camera_01/frame_01.xml") in matched
    assert ("camera_02/frame_01.jpg", "camera_02/frame_01.xml") in matched
    assert ("upper_case.JPG", "upper_case.XML") in matched
    assert "neg_002.jpg" in pairing.images_without_annotation
    assert "orphan_003.xml" in pairing.annotations_without_image
    assert len(pairing.ambiguous_pairs) == 1
    assert pairing.ambiguous_pairs[0].stem == "dup_stem"

    # With preferred_image_extensions, tie is resolved cleanly
    pairing_pref = pair_sibling_files(
        disc.images,
        disc.xml_files,
        preferred_image_extensions=[".jpg", ".png"],
    )
    assert len(pairing_pref.ambiguous_pairs) == 0
    matched_pref = {(p.image_rel, p.annotation_rel) for p in pairing_pref.matched_pairs}
    assert ("dup_stem.jpg", "dup_stem.xml") in matched_pref
    assert "dup_stem.png" in pairing_pref.images_without_annotation


def test_case_insensitive_stem_option(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    write_jpeg(ds / "FrameA.jpg")
    write_text(ds / "framea.xml", _voc_xml("FrameA.jpg"))
    disc = discover_files(ds, [".jpg"])
    strict_p = pair_sibling_files(disc.images, disc.xml_files, case_insensitive_stem=False)
    assert len(strict_p.matched_pairs) == 0
    ci_p = pair_sibling_files(disc.images, disc.xml_files, case_insensitive_stem=True)
    assert len(ci_p.matched_pairs) == 1


def test_xml_reference_mismatch_and_nested_source_group(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    write_jpeg(ds / "camera_01" / "image_001.jpg", width=120, height=90)
    write_text(
        ds / "camera_01" / "image_001.xml",
        _voc_xml("wrong_name.jpg", w=120, h=90),
    )
    disc = discover_files(ds, [".jpg"])
    cfg = DiqpConfig(project=ProjectConfig(name="t", dataset_root=ds))
    parsed = VocXmlAdapter().parse(ds, disc, cfg)
    assert len(parsed.images) == 1
    img = parsed.images[0]
    assert img.source_group == "camera_01"
    assert img.split is None
    assert img.metadata["annotation_image_ref"] == "wrong_name.jpg"


def test_custom_xml_inspector_sanitized(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    write_jpeg(ds / "sample.jpg")
    write_text(
        ds / "sample.xml",
        "<record><file>secret_img_name.jpg</file><item id='7'><cat>helmet</cat><box><x>10</x><y>20</y><w>30</w><h>40</h></box></item></record>",
    )
    disc = discover_files(ds, [".jpg"])
    schema = inspect_xml_schema(ds, disc.xml_files)
    assert schema.detected_dialect == "custom_xml"
    assert "secret_img_name.jpg" not in schema.compact_tree_preview
    assert "helmet" not in schema.compact_tree_preview
    assert schema.suggested_mapping_yaml is not None


def test_external_symlink_blocked_by_default(tmp_path: Path) -> None:
    outside = tmp_path / "outside.jpg"
    write_jpeg(outside)
    ds = tmp_path / "ds"
    ds.mkdir()
    link_path = ds / "ext.jpg"
    try:
        os.symlink(outside, link_path)
    except OSError:
        pytest.skip("OS environment does not allow unprivileged symlink creation.")
    disc = discover_files(ds, [".jpg"], follow_symlinks=False)
    assert "ext.jpg" not in disc.images
    assert "ext.jpg" in disc.skipped_external_symlinks
