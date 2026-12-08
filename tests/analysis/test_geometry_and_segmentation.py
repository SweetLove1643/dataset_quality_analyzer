"""Tests for Module G (bbox geometry quality) and Module H (segmentation quality + overlays)."""

from __future__ import annotations

import json
from pathlib import Path

from diqp.adapters import get_adapter
from diqp.analysis.geometry import run_geometry_analysis
from diqp.analysis.segmentation import generate_segmentation_overlays, run_segmentation_analysis
from diqp.config import DiqpConfig, GeometryConfig, ProjectConfig, SegmentationConfig
from diqp.core.discovery import discover_files
from tests.conftest import write_jpeg, write_text


def test_geometry_overlaps_nesting_tiny_huge_and_extreme_aspect_ratio(tmp_path: Path) -> None:
    ds = tmp_path / "geom_ds"
    write_jpeg(ds / "img1.jpg", 1000, 1000)

    # 12 normal 50x50 person boxes + 1 tiny + 1 huge + 1 extreme AR + overlapping pair + nested pair
    objs: list[str] = []
    for k in range(12):
        x = (k % 4) * 200 + 20
        y = (k // 4) * 200 + 20
        objs.append(
            f"<object><name>person</name><bndbox><xmin>{x}</xmin><ymin>{y}</ymin><xmax>{x+50}</xmax><ymax>{y+50}</ymax></bndbox></object>"
        )
    # Same-class overlap with k=0 ([20,20,70,70])
    objs.append("<object><name>person</name><bndbox><xmin>22</xmin><ymin>22</ymin><xmax>72</xmax><ymax>72</ymax></bndbox></object>")
    # Same-class nested inside [220,20,270,70]
    objs.append("<object><name>person</name><bndbox><xmin>230</xmin><ymin>30</ymin><xmax>255</xmax><ymax>55</ymax></bndbox></object>")
    # Cross-class overlap with [420,20,470,70]
    objs.append("<object><name>rider</name><bndbox><xmin>421</xmin><ymin>21</ymin><xmax>469</xmax><ymax>69</ymax></bndbox></object>")
    # Tiny box (4x4)
    objs.append("<object><name>person</name><bndbox><xmin>900</xmin><ymin>900</ymin><xmax>904</xmax><ymax>904</ymax></bndbox></object>")
    # Huge box (covers >90% image) + border clipped
    objs.append("<object><name>person</name><bndbox><xmin>0</xmin><ymin>0</ymin><xmax>960</xmax><ymax>960</ymax></bndbox></object>")
    # Extreme aspect ratio (10x200 -> 0.05 vs median 1.0)
    objs.append("<object><name>person</name><bndbox><xmin>800</xmin><ymin>100</ymin><xmax>810</xmax><ymax>300</ymax></bndbox></object>")

    write_text(
        ds / "img1.xml",
        f"<annotation><filename>img1.jpg</filename><size><width>1000</width><height>1000</height><depth>3</depth></size>{''.join(objs)}</annotation>",
    )

    cfg = DiqpConfig(project=ProjectConfig(name="geom", dataset_root=ds))
    cfg.analysis.geometry_config = GeometryConfig()
    disc = discover_files(ds, [".jpg"])
    dataset = get_adapter("voc_xml").parse(ds, disc, cfg)

    geom_summary, per_obj, findings = run_geometry_analysis(dataset, cfg)
    assert geom_summary["valid_boxes_analyzed"] == 18
    assert geom_summary["total_border_clipped"] >= 1
    assert len(per_obj) == 18

    ftypes = {f.type for f in findings}
    assert "unexpected_box_overlap" in ftypes
    assert "duplicate_or_nested_box_candidate" in ftypes
    assert "cross_class_box_overlap" in ftypes
    assert "tiny_object_candidate" in ftypes
    assert "huge_object_candidate" in ftypes
    assert "extreme_aspect_ratio" in ftypes


def test_segmentation_quality_and_overlays(tmp_path: Path) -> None:
    ds = tmp_path / "seg_ds"
    run_dir = tmp_path / "run_out"
    run_dir.mkdir(parents=True)
    write_jpeg(ds / "images" / "s1.jpg", 400, 400)

    coco = {
        "images": [{"id": 1, "file_name": "s1.jpg", "width": 400, "height": 400}],
        "categories": [{"id": 1, "name": "road"}, {"id": 2, "name": "curb"}],
        "annotations": [
            # Fragmented multipart polygon (2 components) + bbox mismatch
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [0, 0, 300, 300],
                "segmentation": [
                    [20, 20, 80, 20, 80, 80, 20, 80],
                    [150, 150, 210, 150, 210, 210, 150, 210],
                ],
            },
            # Thin polygon (200x4 -> compactness very low)
            {
                "id": 2,
                "image_id": 1,
                "category_id": 2,
                "bbox": [10, 300, 200, 4],
                "segmentation": [[10, 300, 210, 300, 210, 304, 10, 304]],
            },
            # Duplicate / overlapping polygon with component 1 of annotation 1
            {
                "id": 3,
                "image_id": 1,
                "category_id": 1,
                "bbox": [22, 22, 60, 60],
                "segmentation": [[22, 22, 82, 22, 82, 82, 22, 82]],
            },
        ],
    }
    write_text(ds / "annotations" / "instances.json", json.dumps(coco))

    cfg = DiqpConfig(project=ProjectConfig(name="seg", dataset_root=ds))
    cfg.analysis.segmentation_config = SegmentationConfig()
    disc = discover_files(ds, [".jpg"])
    dataset = get_adapter("coco").parse(ds, disc, cfg)

    seg_summary, seg_findings, flagged_ids = run_segmentation_analysis(dataset, cfg)
    assert seg_summary["applicable"] is True
    assert seg_summary["total_instances"] == 3
    ftypes = {f.type for f in seg_findings}
    assert "fragmented_mask_candidate" in ftypes
    assert "thin_mask_candidate" in ftypes
    assert "mask_box_mismatch_candidate" in ftypes
    assert "same_class_mask_overlap" in ftypes

    overlays = generate_segmentation_overlays(run_dir, dataset, flagged_ids, cfg)
    assert len(overlays) == 1
    assert (run_dir / "overlays" / f"{dataset.images[0].image_id}.png").is_file()
