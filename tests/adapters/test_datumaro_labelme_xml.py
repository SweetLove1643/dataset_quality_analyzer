"""Tests for Datumaro-style LabelMe XML dialect (<type>bounding_box</type>, <folder>, <attributes>)."""

from __future__ import annotations

from pathlib import Path

from diqp.adapters import get_adapter
from diqp.analysis.segmentation import run_segmentation_analysis
from diqp.config import DiqpConfig, ProjectConfig
from diqp.core.discovery import discover_files
from diqp.core.schemas import AnnotationType
from diqp.core.xml_inspector import inspect_xml_schema
from tests.conftest import write_jpeg, write_text


def test_datumaro_labelme_xml_bounding_box_and_folder_source_group(tmp_path: Path) -> None:
    ds = tmp_path / "datumaro_ds"
    write_jpeg(ds / "23_nov_2625.jpg", 1920, 1080)
    write_text(
        ds / "23_nov_2625.xml",
        "<annotation><filename>23_nov_2625.jpg</filename><folder>subset9</folder>"
        "<source><sourceImage></sourceImage><sourceAnnotation>Datumaro</sourceAnnotation></source>"
        "<imagesize><nrows>1080</nrows><ncols>1920</ncols></imagesize>"
        "<object><name>person</name><deleted>0</deleted><verified>0</verified><occluded>no</occluded>"
        "<date></date><id>0</id><parts><hasparts></hasparts><ispartof></ispartof></parts>"
        "<type>bounding_box</type>"
        "<polygon><pt><x>69.19</x><y>564.77</y></pt><pt><x>91.00</x><y>564.77</y></pt>"
        "<pt><x>91.00</x><y>612.24</y></pt><pt><x>69.19</x><y>612.24</y></pt><username></username></polygon>"
        "<attributes>rotation=0.0</attributes></object>"
        "</annotation>",
    )

    write_jpeg(ds / "23_nov_2626.jpg", 1920, 1080)
    write_text(
        ds / "23_nov_2626.xml",
        "<annotation><filename>23_nov_2626.jpg</filename><folder></folder>"
        "<imagesize><nrows>1080</nrows><ncols>1920</ncols></imagesize>"
        "<object><name>shadow</name><deleted>0</deleted><type>bounding_box</type>"
        "<polygon><pt><x>10</x><y>20</y></pt><pt><x>50</x><y>20</y></pt>"
        "<pt><x>60</x><y>80</y></pt><pt><x>10</x><y>80</y></pt></polygon>"
        "<attributes>rotation=15.0</attributes></object>"
        "</annotation>",
    )

    disc = discover_files(ds, [".jpg"])
    schema = inspect_xml_schema(ds, disc.xml_files)
    assert schema.detected_dialect == "labelme_xml"
    assert schema.has_boxes is True

    cfg = DiqpConfig(project=ProjectConfig(name="dat", dataset_root=ds))
    dataset = get_adapter("labelme_xml").parse(ds, disc, cfg)

    by_path = {im.relative_path: im for im in dataset.images}
    img1 = by_path["23_nov_2625.jpg"]
    assert img1.source_group == "subset9"
    assert img1.capture_group == "subset9"
    assert img1.metadata["source_annotation"] == "Datumaro"
    obj1 = img1.annotations[0]
    assert obj1.annotation_type == AnnotationType.bbox
    assert obj1.polygon is None
    assert obj1.bbox_xyxy == [69.19, 564.77, 91.0, 612.24]
    assert obj1.attributes["parsed_attributes"] == {"rotation": 0.0}

    # Non-zero rotation stays polygon
    img2 = by_path["23_nov_2626.jpg"]
    assert img2.source_group == "unassigned_folder"
    obj2 = img2.annotations[0]
    assert obj2.annotation_type == AnnotationType.polygon
    assert obj2.attributes["rotated_bbox"] is True

    # Pure axis-aligned bbox dataset reports segmentation not_applicable
    ds_bbox_only = tmp_path / "bbox_only"
    write_jpeg(ds_bbox_only / "a.jpg", 200, 200)
    write_text(
        ds_bbox_only / "a.xml",
        "<annotation><filename>a.jpg</filename><imagesize><nrows>200</nrows><ncols>200</ncols></imagesize>"
        "<object><name>person</name><type>bounding_box</type>"
        "<polygon><pt><x>10</x><y>10</y></pt><pt><x>50</x><y>10</y></pt><pt><x>50</x><y>50</y></pt><pt><x>10</x><y>50</y></pt></polygon>"
        "</object></annotation>",
    )
    disc_b = discover_files(ds_bbox_only, [".jpg"])
    parsed_b = get_adapter("labelme_xml").parse(ds_bbox_only, disc_b, cfg)
    seg_summary, _, _ = run_segmentation_analysis(parsed_b, cfg)
    assert seg_summary["applicable"] is False
