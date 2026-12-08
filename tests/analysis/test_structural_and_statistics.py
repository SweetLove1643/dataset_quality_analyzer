"""Tests for Module A structural validation and Module B dataset statistics."""

from __future__ import annotations

import json
from pathlib import Path

from diqp.adapters import get_adapter
from diqp.analysis import compute_dataset_statistics, run_structural_validation
from diqp.config import DiqpConfig, InputConfig, ProjectConfig
from diqp.core.discovery import discover_files
from diqp.core.schemas import InfoCategory, Severity
from tests.conftest import write_jpeg, write_text


def test_structural_validation_catches_all_known_errors_without_aborting(tmp_path: Path) -> None:
    ds = tmp_path / "bad_voc"
    # 1. Valid image with multiple geometry bugs + duplicate object + dim mismatch + ref mismatch
    write_jpeg(ds / "good_img.jpg", 100, 80)
    write_text(
        ds / "good_img.xml",
        "<annotation><filename>wrong_ref.jpg</filename>"
        "<size><width>200</width><height>80</height><depth>3</depth></size>"
        "<object><id>1</id><name>cat</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>10</xmax><ymax>50</ymax></bndbox></object>"
        "<object><id>1</id><name>cat</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>120</xmax><ymax>50</ymax></bndbox></object>"
        "<object><name>dog</name><bndbox><xmin>5</xmin><ymin>5</ymin><xmax>30</xmax><ymax>30</ymax></bndbox></object>"
        "<object><name>dog</name><bndbox><xmin>5</xmin><ymin>5</ymin><xmax>30</xmax><ymax>30</ymax></bndbox></object>"
        "<object><name>badnum</name><bndbox><xmin>nan</xmin><ymin>5</ymin><xmax>30</xmax><ymax>30</ymax></bndbox></object>"
        "</annotation>",
    )
    # 2. Corrupt image
    write_text(ds / "corrupt.jpg", "not-actually-a-jpeg")
    write_text(ds / "corrupt.xml", "<annotation><filename>corrupt.jpg</filename></annotation>")
    # 3. Invalid XML syntax (must NOT halt parsing of good_img.xml)
    write_jpeg(ds / "broken_xml.jpg", 50, 50)
    write_text(ds / "broken_xml.xml", "<annotation><unclosed>")
    # 4. Empty XML file
    write_jpeg(ds / "empty_xml.jpg", 50, 50)
    write_text(ds / "empty_xml.xml", "   ")
    # 5. Image without annotation
    write_jpeg(ds / "neg.jpg", 50, 50)
    # 6. XML without image
    write_text(ds / "orphan.xml", "<annotation><filename>orphan.jpg</filename></annotation>")

    cfg = DiqpConfig(project=ProjectConfig(name="bad", dataset_root=ds), input=InputConfig(format="voc_xml"))
    disc = discover_files(ds, [".jpg"])
    dataset = get_adapter("voc_xml").parse(ds, disc, cfg)
    findings = run_structural_validation(dataset, cfg)
    types = {f.type for f in findings}

    assert "corrupt_image" in types
    assert "invalid_xml" in types
    assert "empty_annotation_file" in types
    assert "annotation_without_image" in types
    assert "image_without_annotation" in types
    assert "annotation_image_reference_mismatch" in types
    assert "image_dimension_mismatch" in types
    assert "duplicate_object_id" in types
    assert "non_positive_bbox" in types
    assert "bbox_out_of_bounds" in types
    assert "duplicate_annotation_record" in types
    assert "non_finite_coordinate" in types
    assert "annotation_without_objects" in types

    # Confirm negative image is informational measured_fact, not verified error
    neg_f = [f for f in findings if f.type == "image_without_annotation"][0]
    assert neg_f.severity == Severity.info
    assert neg_f.info_category == InfoCategory.measured_fact

    # Confirm valid annotations on good_img were still parsed despite broken_xml
    good_rec = next(img for img in dataset.images if img.relative_path == "good_img.jpg")
    assert len(good_rec.annotations) == 5


def test_structural_polygon_checks_and_empty_coco_rle(tmp_path: Path) -> None:
    ds = tmp_path / "poly_bugs"
    write_jpeg(ds / "p1.jpg", 100, 100)
    write_text(
        ds / "p1.json",
        json.dumps(
            {
                "imagePath": "p1.jpg",
                "shapes": [
                    # Too few points
                    {"label": "a", "shape_type": "polygon", "points": [[10, 10], [20, 20]]},
                    # Collinear zero-area polygon
                    {"label": "a", "shape_type": "polygon", "points": [[10, 10], [20, 20], [30, 30]]},
                    # Self-intersecting bow-tie polygon + out of bounds
                    {"label": "a", "shape_type": "polygon", "points": [[10, 10], [50, 50], [50, 10], [10, 120]]},
                    # Unsupported shape type
                    {"label": "a", "shape_type": "circle", "points": [[50, 50], [60, 60]]},
                ],
            }
        ),
    )
    cfg = DiqpConfig(project=ProjectConfig(name="poly", dataset_root=ds))
    disc = discover_files(ds, [".jpg"])
    dataset = get_adapter("labelme_json").parse(ds, disc, cfg)
    findings = run_structural_validation(dataset, cfg)
    types = {f.type for f in findings}
    assert "polygon_too_few_points" in types
    assert "polygon_zero_area" in types
    assert "polygon_self_intersection" in types
    assert "polygon_out_of_bounds" in types
    assert "unsupported_shape_type" in types


def test_statistics_image_vs_object_freq_cooccurrence_and_imbalance(tmp_path: Path) -> None:
    ds = tmp_path / "stats_ds"
    write_jpeg(ds / "cam1" / "img1.jpg", 100, 100)
    # 11 persons + 1 bicycle on img1, 0 objects on img2 -> imbalance 11x
    objs_xml = "".join(
        f"<object><name>person</name><bndbox><xmin>{i}</xmin><ymin>10</ymin><xmax>{i+10}</xmax><ymax>30</ymax></bndbox></object>"
        for i in range(1, 12)
    )
    objs_xml += "<object><name>bicycle</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>80</xmax><ymax>90</ymax></bndbox></object>"
    write_text(
        ds / "cam1" / "img1.xml",
        f"<annotation><filename>img1.jpg</filename><size><width>100</width><height>100</height><depth>3</depth></size>{objs_xml}</annotation>",
    )
    write_jpeg(ds / "cam2" / "img2.jpg", 200, 100)

    cfg = DiqpConfig(project=ProjectConfig(name="stats", dataset_root=ds))
    disc = discover_files(ds, [".jpg"])
    dataset = get_adapter("voc_xml").parse(ds, disc, cfg)
    stats, stat_findings = compute_dataset_statistics(dataset, cfg)

    assert stats["totals"]["total_images"] == 2
    assert stats["totals"]["total_objects"] == 12
    assert stats["totals"]["empty_or_negative_images"] == 1
    assert stats["totals"]["class_imbalance_ratio"] == 11.0
    assert stats["splits"] is None

    by_cls = {c["class_name"]: c for c in stats["classes"]}
    assert by_cls["person"]["object_count"] == 11
    assert by_cls["person"]["image_count"] == 1
    assert by_cls["person"]["image_pct"] == 50.0
    assert by_cls["bicycle"]["object_count"] == 1
    assert by_cls["bicycle"]["image_count"] == 1

    # Co-occurrence between bicycle (0) and person (1) should be 1 image
    co = stats["cooccurrence"]
    i_b = co["classes"].index("bicycle")
    i_p = co["classes"].index("person")
    assert co["matrix"][i_b][i_p] == 1

    assert any(f.type == "class_imbalance_observation" for f in stat_findings)
