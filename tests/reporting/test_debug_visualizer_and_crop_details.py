"""Tests for debug_visualizer.py (`debug_visuals/` output & BBox crop detail metadata)."""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image

from diqp.config.models import DiqpConfig, PrivacyConfig, ProjectConfig
from diqp.core.schemas import (
    AnnotationType,
    CanonicalDataset,
    ClassDefinition,
    DatasetManifest,
    FindingCategory,
    FindingRecord,
    ImageRecord,
    InfoCategory,
    ObjectAnnotationRecord,
    PairingSummary,
    Severity,
    SupportLevel,
)
from diqp.reporting.debug_visualizer import (
    build_crop_thumbnail_details,
    generate_debug_visualizations,
)
from tests.conftest import snapshot_tree, write_jpeg


def _build_debug_fixture(ds: Path) -> CanonicalDataset:
    img1_p = ds / "camera_01" / "frame_01.jpg"
    img2_p = ds / "camera_02" / "frame_01.jpg"
    img3_p = ds / "camera_02" / "empty.jpg"
    write_jpeg(img1_p, 320, 240, color=(40, 80, 120))
    write_jpeg(img2_p, 320, 240, color=(90, 50, 70))
    write_jpeg(img3_p, 320, 240, color=(20, 20, 20))

    im1 = ImageRecord(
        image_id="img_cam1_01",
        relative_path="camera_01/frame_01.jpg",
        absolute_path=str(img1_p),
        width=320,
        height=240,
        source_group="camera_01",
        annotation_file="camera_01/frame_01.xml",
        annotations=[
            ObjectAnnotationRecord(
                object_id="obj_tiny",
                image_id="img_cam1_01",
                class_id=0,
                class_name="person",
                bbox_xyxy=[20.0, 30.0, 36.0, 54.0],
                annotation_type=AnnotationType.bbox,
                source_file="camera_01/frame_01.xml",
            ),
            ObjectAnnotationRecord(
                object_id="obj_ok",
                image_id="img_cam1_01",
                class_id=0,
                class_name="person",
                bbox_xyxy=[120.0, 60.0, 210.0, 200.0],
                annotation_type=AnnotationType.bbox,
                source_file="camera_01/frame_01.xml",
            ),
        ],
    )
    im2 = ImageRecord(
        image_id="img_cam2_01",
        relative_path="camera_02/frame_01.jpg",
        absolute_path=str(img2_p),
        width=320,
        height=240,
        source_group="camera_02",
        annotation_file="camera_02/frame_01.xml",
        annotations=[
            ObjectAnnotationRecord(
                object_id="obj_wrong",
                image_id="img_cam2_01",
                class_id=1,
                class_name="shadow",
                bbox_xyxy=[40.0, 40.0, 140.0, 180.0],
                annotation_type=AnnotationType.bbox,
                source_file="camera_02/frame_01.xml",
            ),
        ],
    )
    im3 = ImageRecord(
        image_id="img_cam2_empty",
        relative_path="camera_02/empty.jpg",
        absolute_path=str(img3_p),
        width=320,
        height=240,
        source_group="camera_02",
        annotation_file="camera_02/empty.xml",
        annotations=[],
    )
    manifest = DatasetManifest(
        dataset_root=str(ds),
        detected_format="voc_xml",
        confidence=0.99,
        support_level=SupportLevel.full,
        layout_type="nested",
        source_groups=["camera_01", "camera_02"],
        pairing=PairingSummary(pairing_mode="sibling_stem", total_images=3, matched_pairs=3),
    )
    return CanonicalDataset(
        manifest=manifest,
        classes=[
            ClassDefinition(class_id=0, class_name="person", original_ids=["0"]),
            ClassDefinition(class_id=1, class_name="shadow", original_ids=["1"]),
        ],
        images=[im1, im2, im3],
    )


def test_debug_visualizations_and_crop_details(tmp_path: Path) -> None:
    ds_dir = tmp_path / "source_ds"
    run_dir = tmp_path / "ws" / "runs" / "run_001"
    run_dir.mkdir(parents=True)
    dataset = _build_debug_fixture(ds_dir)
    before = snapshot_tree(ds_dir)

    findings = [
        FindingRecord(
            finding_id="f_cross_1",
            category=FindingCategory.visual,
            info_category=InfoCategory.heuristic_review_candidate,
            type="possible_class_inconsistency",
            severity=Severity.medium,
            confidence=0.80,
            image_id="img_cam1_01",
            image_path="camera_01/frame_01.jpg",
            object_id="obj_tiny",
            class_name="person",
            source_file="camera_01/frame_01.xml",
            evidence={"nearest_other_class_neighbors": [{"class_name": "shadow"}]},
            explanation="Suspected cross-class ambiguity on tiny BBox.",
            recommended_action="Inspect crop.",
        ),
        FindingRecord(
            finding_id="f_model_1",
            category=FindingCategory.model,
            info_category=InfoCategory.model_disagreement,
            type="model_wrong_class_candidate",
            severity=Severity.high,
            confidence=0.91,
            image_id="img_cam2_01",
            image_path="camera_02/frame_01.jpg",
            object_id="obj_wrong",
            class_name="shadow",
            source_file="camera_02/frame_01.xml",
            evidence={"pred_class": "person", "pred_bbox": [42.0, 42.0, 145.0, 182.0]},
            explanation="Model predicted person.",
            recommended_action="Inspect.",
        ),
        FindingRecord(
            finding_id="f_empty_1",
            category=FindingCategory.structural,
            info_category=InfoCategory.measured_fact,
            type="annotation_without_objects",
            severity=Severity.info,
            confidence=1.0,
            image_id="img_cam2_empty",
            image_path="camera_02/empty.jpg",
            source_file="camera_02/empty.xml",
            explanation="Empty annotation.",
            recommended_action="Verify negative sample.",
        ),
    ]

    cfg = DiqpConfig(project=ProjectConfig(name="dbg", dataset_root=ds_dir, output_dir=tmp_path / "ws"))
    dbg = generate_debug_visualizations(run_dir, dataset, findings, cfg)

    assert dbg["enabled"] is True
    assert dbg["total_images_rendered"] == 3
    assert dbg["by_category"]["cross_class_inconsistency"] == 1
    assert dbg["by_category"]["model_disagreements"] == 1
    assert dbg["by_category"]["empty_annotations"] == 1
    assert Path(dbg["index_json"]).is_file()
    assert Path(dbg["index_csv"]).is_file()
    assert (run_dir / "debug_visuals" / "README.txt").is_file()

    # Verify nested same-stem images stay distinct and tiny object strip expanded image height (>240 + 28 header)
    with open(dbg["index_csv"], encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3
    rel_files = {r["debug_file_rel"] for r in rows}
    assert any("camera_01__frame_01" in f for f in rel_files)
    assert any("camera_02__frame_01" in f for f in rel_files)

    cross_img_rel = next(r["debug_file_rel"] for r in rows if r["category"] == "cross_class_inconsistency")
    with Image.open(run_dir / "debug_visuals" / cross_img_rel) as dbg_im:
        assert dbg_im.height > 240 + 28  # includes bottom zoom strip for obj_tiny

    # Verify build_crop_thumbnail_details maps crop -> relative/absolute path & debug visual
    crop_thumbs = {"obj_tiny": "../thumbnails/crops/obj_tiny.jpg"}
    details = build_crop_thumbnail_details(dataset, findings, crop_thumbs, dbg)
    assert len(details) == 1
    assert details[0]["image_relative_path"] == "camera_01/frame_01.jpg"
    assert details[0]["image_absolute_path"].endswith("camera_01\\frame_01.jpg") or details[0]["image_absolute_path"].endswith("camera_01/frame_01.jpg")
    assert details[0]["nearest_other_class"] == "shadow"
    assert details[0]["bbox_wh"] == "16x24"
    assert details[0]["debug_image_rel_path"].startswith("../debug_visuals/cross_class_inconsistency/")

    # Verify cap & disabled mode
    cfg_off = DiqpConfig(
        project=ProjectConfig(name="dbg_off", dataset_root=ds_dir, output_dir=tmp_path / "ws"),
        privacy=PrivacyConfig(store_debug_visuals=False),
    )
    run_off = tmp_path / "ws" / "runs" / "run_off"
    run_off.mkdir(parents=True)
    res_off = generate_debug_visualizations(run_off, dataset, findings, cfg_off)
    assert res_off["enabled"] is False
    assert res_off["total_images_rendered"] == 0
    assert not (run_off / "debug_visuals").exists()

    # Source dataset remained strictly untouched
    assert snapshot_tree(ds_dir) == before
