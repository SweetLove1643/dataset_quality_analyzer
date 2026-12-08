"""Tests for all format adapters, auto-detection, and canonical equivalence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from diqp.adapters import detect_format, get_adapter
from diqp.config import (
    DiqpConfig,
    InputConfig,
    ProjectConfig,
    XmlBboxMappingConfig,
    XmlMappingConfig,
    XmlPolygonMappingConfig,
)
from diqp.core.discovery import discover_files
from diqp.core.schemas import AnnotationType
from tests.conftest import write_jpeg, write_text


def _build_equivalent_datasets(root: Path) -> dict[str, tuple[Path, DiqpConfig]]:
    """Build identical 2-image datasets across all supported formats.

    Image 1: img_01.jpg (200x100)
      - car: bbox [20, 10, 120, 70] (polygon rectangle for seg/labelme_xml)
      - person: bbox [130, 20, 180, 90]
    Image 2: img_02.jpg (200x100)
      - car: bbox [10, 15, 90, 85]
    """
    specs: dict[str, tuple[Path, DiqpConfig]] = {}

    # 1. Pascal VOC XML
    voc_dir = root / "voc"
    write_jpeg(voc_dir / "img_01.jpg", 200, 100)
    write_jpeg(voc_dir / "img_02.jpg", 200, 100)
    write_text(
        voc_dir / "img_01.xml",
        "<annotation><filename>img_01.jpg</filename><size><width>200</width><height>100</height><depth>3</depth></size>"
        "<object><name>car</name><bndbox><xmin>20</xmin><ymin>10</ymin><xmax>120</xmax><ymax>70</ymax></bndbox></object>"
        "<object><name>person</name><bndbox><xmin>130</xmin><ymin>20</ymin><xmax>180</xmax><ymax>90</ymax></bndbox></object>"
        "</annotation>",
    )
    write_text(
        voc_dir / "img_02.xml",
        "<annotation><filename>img_02.jpg</filename><size><width>200</width><height>100</height><depth>3</depth></size>"
        "<object><name>car</name><bndbox><xmin>10</xmin><ymin>15</ymin><xmax>90</xmax><ymax>85</ymax></bndbox></object>"
        "</annotation>",
    )
    specs["voc_xml"] = (voc_dir, DiqpConfig(project=ProjectConfig(name="voc", dataset_root=voc_dir)))

    # 2. LabelMe XML
    lmx_dir = root / "labelme_xml"
    write_jpeg(lmx_dir / "img_01.jpg", 200, 100)
    write_jpeg(lmx_dir / "img_02.jpg", 200, 100)
    write_text(
        lmx_dir / "img_01.xml",
        "<annotation><filename>img_01.jpg</filename><imagesize><nrows>100</nrows><ncols>200</ncols></imagesize>"
        "<object><name>car</name><deleted>0</deleted><polygon><pt><x>20</x><y>10</y></pt><pt><x>120</x><y>10</y></pt><pt><x>120</x><y>70</y></pt><pt><x>20</x><y>70</y></pt></polygon></object>"
        "<object><name>person</name><deleted>0</deleted><polygon><pt><x>130</x><y>20</y></pt><pt><x>180</x><y>20</y></pt><pt><x>180</x><y>90</y></pt><pt><x>130</x><y>90</y></pt></polygon></object>"
        "</annotation>",
    )
    write_text(
        lmx_dir / "img_02.xml",
        "<annotation><filename>img_02.jpg</filename><imagesize><nrows>100</nrows><ncols>200</ncols></imagesize>"
        "<object><name>car</name><deleted>0</deleted><polygon><pt><x>10</x><y>15</y></pt><pt><x>90</x><y>15</y></pt><pt><x>90</x><y>85</y></pt><pt><x>10</x><y>85</y></pt></polygon></object>"
        "</annotation>",
    )
    specs["labelme_xml"] = (lmx_dir, DiqpConfig(project=ProjectConfig(name="lmx", dataset_root=lmx_dir)))

    # 3. Custom XML (xywh + points_string)
    cxml_dir = root / "custom_xml"
    write_jpeg(cxml_dir / "img_01.jpg", 200, 100)
    write_jpeg(cxml_dir / "img_02.jpg", 200, 100)
    write_text(
        cxml_dir / "img_01.xml",
        "<frame><img>img_01.jpg</img ><dims w='200' h='100'/>"
        "<items>"
        "<item id='1'><label>car</label><rect><x>20</x><y>10</y><w>100</w><h>60</h></rect></item>"
        "<item id='2'><label>person</label><rect><x>130</x><y>20</y><w>50</w><h>70</h></rect></item>"
        "</items></frame>",
    )
    write_text(
        cxml_dir / "img_02.xml",
        "<frame><img>img_02.jpg</img><dims w='200' h='100'/>"
        "<items><item id='1'><label>car</label><rect><x>10</x><y>15</y><w>80</w><h>70</h></rect></item></items></frame>",
    )
    cxml_cfg = DiqpConfig(
        project=ProjectConfig(name="cxml", dataset_root=cxml_dir),
        input=InputConfig(
            format="custom_xml",
            xml_mapping=XmlMappingConfig(
                root_tag="frame",
                filename_xpath="img",
                width_xpath="dims/@w",
                height_xpath="dims/@h",
                object_xpath=".//item",
                class_name_xpath="label",
                object_id_xpath="@id",
                bbox=XmlBboxMappingConfig(
                    format="xywh",
                    x_xpath="rect/x",
                    y_xpath="rect/y",
                    width_xpath="rect/w",
                    height_xpath="rect/h",
                ),
            ),
        ),
    )
    specs["custom_xml"] = (cxml_dir, cxml_cfg)

    # 4. LabelMe JSON
    lmj_dir = root / "labelme_json"
    write_jpeg(lmj_dir / "img_01.jpg", 200, 100)
    write_jpeg(lmj_dir / "img_02.jpg", 200, 100)
    write_text(
        lmj_dir / "img_01.json",
        json.dumps(
            {
                "imagePath": "img_01.jpg",
                "imageWidth": 200,
                "imageHeight": 100,
                "shapes": [
                    {"label": "car", "shape_type": "rectangle", "points": [[20, 10], [120, 70]]},
                    {"label": "person", "shape_type": "rectangle", "points": [[130, 20], [180, 90]]},
                ],
            }
        ),
    )
    write_text(
        lmj_dir / "img_02.json",
        json.dumps(
            {
                "imagePath": "img_02.jpg",
                "imageWidth": 200,
                "imageHeight": 100,
                "shapes": [
                    {"label": "car", "shape_type": "rectangle", "points": [[10, 15], [90, 85]]},
                ],
            }
        ),
    )
    specs["labelme_json"] = (lmj_dir, DiqpConfig(project=ProjectConfig(name="lmj", dataset_root=lmj_dir)))

    # 5. COCO JSON
    coco_dir = root / "coco"
    write_jpeg(coco_dir / "images" / "img_01.jpg", 200, 100)
    write_jpeg(coco_dir / "images" / "img_02.jpg", 200, 100)
    write_text(
        coco_dir / "annotations" / "instances.json",
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "img_01.jpg", "width": 200, "height": 100},
                    {"id": 2, "file_name": "img_02.jpg", "width": 200, "height": 100},
                ],
                "categories": [{"id": 1, "name": "car"}, {"id": 2, "name": "person"}],
                "annotations": [
                    {"id": 10, "image_id": 1, "category_id": 1, "bbox": [20, 10, 100, 60]},
                    {"id": 11, "image_id": 1, "category_id": 2, "bbox": [130, 20, 50, 70]},
                    {"id": 12, "image_id": 2, "category_id": 1, "bbox": [10, 15, 80, 70]},
                ],
            }
        ),
    )
    specs["coco"] = (coco_dir, DiqpConfig(project=ProjectConfig(name="coco", dataset_root=coco_dir)))

    # 6. YOLO Detect
    yd_dir = root / "yolo_detect"
    write_jpeg(yd_dir / "images" / "img_01.jpg", 200, 100)
    write_jpeg(yd_dir / "images" / "img_02.jpg", 200, 100)
    write_text(yd_dir / "data.yaml", "names:\n  0: car\n  1: person\n")
    write_text(yd_dir / "labels" / "img_01.txt", "0 0.35 0.40 0.50 0.60\n1 0.775 0.55 0.25 0.70\n")
    write_text(yd_dir / "labels" / "img_02.txt", "0 0.25 0.50 0.40 0.70\n")
    specs["yolo_detect"] = (yd_dir, DiqpConfig(project=ProjectConfig(name="yd", dataset_root=yd_dir)))

    # 7. YOLO Segment
    ys_dir = root / "yolo_segment"
    write_jpeg(ys_dir / "images" / "img_01.jpg", 200, 100)
    write_jpeg(ys_dir / "images" / "img_02.jpg", 200, 100)
    write_text(ys_dir / "classes.txt", "car\nperson\n")
    write_text(
        ys_dir / "labels" / "img_01.txt",
        "0 0.1 0.1 0.6 0.1 0.6 0.7 0.1 0.7\n"
        "1 0.65 0.2 0.9 0.2 0.9 0.9 0.65 0.9\n",
    )
    write_text(
        ys_dir / "labels" / "img_02.txt",
        "0 0.05 0.15 0.45 0.15 0.45 0.85 0.05 0.85\n",
    )
    specs["yolo_segment"] = (ys_dir, DiqpConfig(project=ProjectConfig(name="ys", dataset_root=ys_dir)))

    return specs


def test_canonical_equivalence_across_all_formats(tmp_path: Path) -> None:
    specs = _build_equivalent_datasets(tmp_path)
    expected = {
        "img_01.jpg": [("car", [20.0, 10.0, 120.0, 70.0]), ("person", [130.0, 20.0, 180.0, 90.0])],
        "img_02.jpg": [("car", [10.0, 15.0, 90.0, 85.0])],
    }

    for fmt_name, (ds_dir, cfg) in specs.items():
        disc = discover_files(ds_dir, cfg.input.image_extensions)
        det = detect_format(ds_dir, disc, cfg)
        assert det.status == "detected", f"{fmt_name}: {det}"
        assert det.selected_format == fmt_name
        parsed = get_adapter(fmt_name).parse(ds_dir, disc, cfg)
        assert [c.class_name for c in parsed.classes] == ["car", "person"], fmt_name
        for img in parsed.images:
            fname = Path(img.relative_path).name
            assert (img.width, img.height) == (200, 100)
            got = [(o.class_name, o.bbox_xyxy) for o in img.annotations]
            assert len(got) == len(expected[fname]), fmt_name
            for (g_cls, g_box), (e_cls, e_box) in zip(got, expected[fname], strict=True):
                assert g_cls == e_cls
                assert g_box == pytest.approx(e_box, abs=1e-3), f"{fmt_name} {fname}"


def test_custom_xml_without_mapping_requires_mapping(tmp_path: Path) -> None:
    ds = tmp_path / "custom_unmapped"
    write_jpeg(ds / "a.jpg", 100, 100)
    write_text(ds / "a.xml", "<doc><file>a.jpg</file><obj><lbl>dog</lbl></obj></doc>")
    disc = discover_files(ds, [".jpg"])
    det = detect_format(ds, disc)
    assert det.status == "requires_mapping"


def test_custom_xml_polygon_string_mapping(tmp_path: Path) -> None:
    ds = tmp_path / "custom_poly"
    write_jpeg(ds / "a.jpg", 100, 100)
    write_text(
        ds / "a.xml",
        "<doc><obj><lbl>sign</lbl><pts>10,10;50,10;50,50;10,50</pts></obj></doc>",
    )
    cfg = DiqpConfig(
        project=ProjectConfig(name="cp", dataset_root=ds),
        input=InputConfig(
            format="custom_xml",
            xml_mapping=XmlMappingConfig(
                object_xpath=".//obj",
                class_name_xpath="lbl",
                polygon=XmlPolygonMappingConfig(points_string_xpath="pts"),
            ),
        ),
    )
    disc = discover_files(ds, [".jpg"])
    parsed = get_adapter("custom_xml").parse(ds, disc, cfg)
    obj = parsed.images[0].annotations[0]
    assert obj.annotation_type == AnnotationType.polygon
    assert obj.polygon == [[10.0, 10.0], [50.0, 10.0], [50.0, 50.0], [10.0, 50.0]]
    assert obj.bbox_xyxy == [10.0, 10.0, 50.0, 50.0]


def test_coco_rle_masks_and_multi_file_diagnostic(tmp_path: Path) -> None:
    ds = tmp_path / "coco_rle"
    write_jpeg(ds / "images" / "a.jpg", 10, 10)
    coco_payload = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 10, "height": 10}],
        "categories": [{"id": 1, "name": "mask_cls"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 0, 0], "segmentation": {"size": [10, 10], "counts": [100]}},
            {"id": 2, "image_id": 1, "category_id": 1, "bbox": [1, 1, 2, 2], "segmentation": {"size": [10, 10], "counts": [11, 4, 85]}},
        ],
    }
    write_text(ds / "annotations" / "a.json", json.dumps(coco_payload))
    write_text(ds / "annotations" / "b.json", json.dumps(coco_payload))
    disc = discover_files(ds, [".jpg"])
    cfg = DiqpConfig(project=ProjectConfig(name="crle", dataset_root=ds))
    parsed = get_adapter("coco").parse(ds, disc, cfg)
    assert any(d.code == "multiple_coco_files_without_config" for d in parsed.diagnostics)
    assert parsed.images[0].annotations[0].attributes["rle_area"] == 0
    assert parsed.images[0].annotations[1].attributes["rle_area"] == 4


def test_ambiguous_mixed_formats_not_silently_selected(tmp_path: Path) -> None:
    ds = tmp_path / "mixed"
    write_jpeg(ds / "a.jpg", 100, 100)
    write_text(
        ds / "a.xml",
        "<annotation><filename>a.jpg</filename><size><width>100</width><height>100</height><depth>3</depth></size>"
        "<object><name>x</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>10</xmax><ymax>10</ymax></bndbox></object></annotation>",
    )
    write_text(
        ds / "a.json",
        json.dumps({"imagePath": "a.jpg", "shapes": [{"label": "x", "shape_type": "rectangle", "points": [[1, 1], [10, 10]]}]}),
    )
    disc = discover_files(ds, [".jpg"])
    det = detect_format(ds, disc)
    assert det.status == "ambiguous"
    assert det.selected_format is None
