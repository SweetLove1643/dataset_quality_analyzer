"""Tests covering Section 17.9 unsplit dataset behavior."""

from __future__ import annotations

from pathlib import Path

from diqp.adapters.voc_xml import VocXmlAdapter
from diqp.config import DiqpConfig, ProjectConfig, SplitsConfig
from diqp.core.discovery import discover_files
from diqp.core.schemas import SplitStatus
from tests.conftest import write_jpeg, write_text


def _voc(name: str) -> str:
    return (
        "<annotation>"
        f"<filename>{name}</filename>"
        "<size><width>100</width><height>80</height><depth>3</depth></size>"
        "<object><name>person</name><bndbox><xmin>5</xmin><ymin>5</ymin><xmax>40</xmax><ymax>60</ymax></bndbox></object>"
        "</annotation>"
    )


def test_flat_and_nested_unsplit_datasets(tmp_path: Path) -> None:
    ds = tmp_path / "unsplit_ds"
    write_jpeg(ds / "camera_a" / "a1.jpg")
    write_text(ds / "camera_a" / "a1.xml", _voc("a1.jpg"))
    write_jpeg(ds / "camera_b" / "b1.jpg")
    write_text(ds / "camera_b" / "b1.xml", _voc("b1.jpg"))

    disc = discover_files(ds, [".jpg"])
    cfg = DiqpConfig(project=ProjectConfig(name="u", dataset_root=ds))
    parsed = VocXmlAdapter().parse(ds, disc, cfg)
    assert parsed.manifest.split_status == SplitStatus.not_provided
    assert all(img.split is None and img.split_source == "none" for img in parsed.images)
    assert {img.source_group for img in parsed.images} == {"camera_a", "camera_b"}


def test_folder_named_train_marked_as_source_folder_not_split(tmp_path: Path) -> None:
    ds = tmp_path / "ds_train_cam"
    write_jpeg(ds / "train" / "img1.jpg")
    write_text(ds / "train" / "img1.xml", _voc("img1.jpg"))
    write_jpeg(ds / "other_cam" / "img2.jpg")
    write_text(ds / "other_cam" / "img2.xml", _voc("img2.jpg"))

    disc = discover_files(ds, [".jpg"])
    cfg = DiqpConfig(
        project=ProjectConfig(name="src_not_split", dataset_root=ds),
        splits=SplitsConfig(mode="use_existing", source_folders_not_splits=["train"]),
    )
    parsed = VocXmlAdapter().parse(ds, disc, cfg)
    assert parsed.manifest.split_status == SplitStatus.not_provided
    assert all(img.split is None for img in parsed.images)


def test_partial_split_folders_marked_ambiguous(tmp_path: Path) -> None:
    ds = tmp_path / "partial_split"
    write_jpeg(ds / "train" / "img1.jpg")
    write_text(ds / "train" / "img1.xml", _voc("img1.jpg"))
    write_jpeg(ds / "misc" / "img2.jpg")
    write_text(ds / "misc" / "img2.xml", _voc("img2.jpg"))

    disc = discover_files(ds, [".jpg"])
    cfg = DiqpConfig(
        project=ProjectConfig(name="amb_split", dataset_root=ds),
        splits=SplitsConfig(mode="use_existing"),
    )
    parsed = VocXmlAdapter().parse(ds, disc, cfg)
    assert parsed.manifest.split_status == SplitStatus.ambiguous
    assert all(img.split is None for img in parsed.images)
