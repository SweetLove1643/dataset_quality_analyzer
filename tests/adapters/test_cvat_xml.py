"""Tests for the read-only CVAT XML 1.1 adapter."""

from __future__ import annotations

from pathlib import Path

from diqp.adapters import detect_format, get_adapter
from diqp.config import DiqpConfig, ProjectConfig, SplitsConfig
from diqp.core.discovery import discover_files
from diqp.core.schemas import AnnotationType, SplitStatus
from tests.conftest import write_jpeg, write_text


def test_cvat_xml_detection_and_parsing(tmp_path: Path) -> None:
    ds = tmp_path / "cvat_ds"
    write_jpeg(ds / "images" / "frame_01.jpg", 200, 100)
    write_jpeg(ds / "images" / "frame_02.jpg", 200, 100)
    write_text(
        ds / "annotations.xml",
        "<annotations><version>1.1</version>"
        "<meta><task><id>77</id><name>traffic_cam</name><labels><label><name>car</name></label><label><name>person</name></label></labels></task></meta>"
        '<image id="0" name="frame_01.jpg" subset="train" width="200" height="100">'
        '<box label="car" occluded="0" xtl="10.0" ytl="15.0" xbr="110.0" ybr="75.0" z_order="0" group_id="3">'
        '<attribute name="parked">true</attribute></box>'
        "</image>"
        '<image id="1" name="frame_02.jpg" subset="val" width="200" height="100">'
        '<polygon label="person" occluded="1" points="20.0,10.0;60.0,10.0;60.0,80.0;20.0,80.0" z_order="0"/>'
        "</image>"
        "</annotations>",
    )

    disc = discover_files(ds, [".jpg"])
    det = detect_format(ds, disc)
    assert det.status == "detected"
    assert det.selected_format == "cvat_xml"

    cfg = DiqpConfig(
        project=ProjectConfig(name="cvat", dataset_root=ds),
        splits=SplitsConfig(mode="use_existing"),
    )
    dataset = get_adapter("cvat_xml").parse(ds, disc, cfg)
    assert dataset.manifest.split_status == SplitStatus.present
    assert len(dataset.images) == 2

    im1, im2 = dataset.images
    assert im1.split == "train"
    assert im1.metadata["cvat_task_id"] == "77"
    assert im1.annotations[0].annotation_type == AnnotationType.bbox
    assert im1.annotations[0].bbox_xyxy == [10.0, 15.0, 110.0, 75.0]
    assert im1.annotations[0].attributes["parked"] == "true"

    assert im2.split == "val"
    assert im2.annotations[0].annotation_type == AnnotationType.polygon
    assert im2.annotations[0].attributes["occluded"] == "yes"
