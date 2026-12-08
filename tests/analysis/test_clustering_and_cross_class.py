"""Tests for Module E (intra-class clustering/outliers) and Module F (cross-class similarity)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw
from typer.testing import CliRunner

from diqp.adapters import get_adapter
from diqp.analysis.clustering import generate_candidate_crop_thumbnails, run_clustering_analysis
from diqp.analysis.cross_class import run_cross_class_analysis
from diqp.analysis.embeddings import extract_dataset_embeddings
from diqp.cli import app
from diqp.config import ClusteringConfig, ComputeConfig, DiqpConfig, ProjectConfig
from diqp.core.discovery import discover_files
from tests.conftest import snapshot_tree, write_text

runner = CliRunner()


def _make_patch_img(path: Path, fg: tuple[int, int, int], bg: tuple[int, int, int], idx: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (128, 128), bg)
    draw = ImageDraw.Draw(im)
    # Draw distinct textured foreground patch with slight jitter per sample
    off = idx % 5
    draw.rectangle([20 + off, 20 + off, 95 + off, 95 + off], fill=fg)
    draw.line([(20, 20), (100, 100)], fill=(min(255, fg[0] + 20), min(255, fg[1] + 20), min(255, fg[2] + 20)), width=2)
    im.save(path, format="PNG")
    im.close()


def _voc(fn: str, cls_name: str) -> str:
    return (
        f"<annotation><filename>{fn}</filename>"
        "<size><width>128</width><height>128</height><depth>3</depth></size>"
        f"<object><name>{cls_name}</name><bndbox><xmin>20</xmin><ymin>20</ymin><xmax>100</xmax><ymax>100</ymax></bndbox></object>"
        "</annotation>"
    )


def _build_two_class_dataset(ds: Path) -> None:
    # 18 consistent red_box samples across 2 cameras + 1 bright-green outlier labeled red_box
    for i in range(18):
        cam = "cam_a" if i < 9 else "cam_b"
        fn = f"red_{i:02d}.png"
        _make_patch_img(ds / cam / fn, (215 - (i % 4) * 5, 35, 35), (40, 40, 45), i)
        write_text(ds / cam / f"red_{i:02d}.xml", _voc(fn, "red_box"))

    # Deliberate outlier in red_box (green patch)
    _make_patch_img(ds / "cam_a" / "red_outlier.png", (30, 220, 40), (40, 40, 45), 1)
    write_text(ds / "cam_a" / "red_outlier.xml", _voc("red_outlier.png", "red_box"))

    # 18 consistent blue_box samples + 1 red-looking patch labeled blue_box (cross-class candidate)
    for i in range(18):
        cam = "cam_a" if i < 9 else "cam_b"
        fn = f"blue_{i:02d}.png"
        _make_patch_img(ds / cam / fn, (35, 65, 220 - (i % 4) * 5), (40, 40, 45), i)
        write_text(ds / cam / f"blue_{i:02d}.xml", _voc(fn, "blue_box"))

    _make_patch_img(ds / "cam_b" / "blue_cross_cand.png", (215, 35, 35), (40, 40, 45), 2)
    write_text(ds / "cam_b" / "blue_cross_cand.xml", _voc("blue_cross_cand.png", "blue_box"))


def test_clustering_outlier_and_cross_class_inconsistency(tmp_path: Path) -> None:
    ds = tmp_path / "vis_ds"
    ws = tmp_path / "ws"
    _build_two_class_dataset(ds)

    cfg = DiqpConfig(
        project=ProjectConfig(name="vis", dataset_root=ds, output_dir=ws),
        compute=ComputeConfig(embedding_model="local_stats_v1"),
    )
    cfg.analysis.clustering_config = ClusteringConfig(
        k_neighbors=6,
        outlier_mad_z_threshold=2.5,
        cross_class_knn_k=5,
        cross_class_min_neighbor_fraction=0.60,
    )

    disc = discover_files(ds, [".png"])
    dataset = get_adapter("voc_xml").parse(ds, disc, cfg)
    bundle = extract_dataset_embeddings(dataset, cfg, ws)

    clus_sum, clus_payload, clus_findings, clus_crops = run_clustering_analysis(dataset, bundle, cfg)
    assert clus_sum["applicable"] is True
    assert clus_sum["classes_analyzed"] == 2
    isolated = [f for f in clus_findings if f.type == "isolated_object_candidate"]
    assert any(f.image_path == "cam_a/red_outlier.png" for f in isolated)
    out_f = next(f for f in isolated if f.image_path == "cam_a/red_outlier.png")
    assert "not a confirmed annotation error" in out_f.explanation
    assert "nearest_same_class" in out_f.evidence
    assert "nearest_cross_class" in out_f.evidence

    cross_sum, cross_payload, cross_findings, cross_crops = run_cross_class_analysis(dataset, bundle, cfg)
    assert cross_sum["applicable"] is True
    assert len(cross_payload["classes"]) == 2
    cross_cands = [f for f in cross_findings if f.type == "possible_class_inconsistency"]
    assert any(f.image_path == "cam_b/blue_cross_cand.png" for f in cross_cands)
    cc_f = next(f for f in cross_cands if f.image_path == "cam_b/blue_cross_cand.png")
    assert cc_f.evidence["signal_type"] == "embedding_similarity"
    assert cc_f.evidence["dominant_neighbor_class"] == "red_box"

    run_dir = ws / "runs" / "r1"
    crop_thumbs = generate_candidate_crop_thumbnails(
        run_dir, dataset, list(dict.fromkeys([*clus_crops, *cross_crops])), cfg
    )
    assert len(crop_thumbs) >= 2
    assert (run_dir / "thumbnails" / "crops").is_dir()


def test_cli_analyze_writes_m3_artifacts_and_preserves_source(tmp_path: Path) -> None:
    ds = tmp_path / "cli_vis_ds"
    ws = tmp_path / "DIQ-workspace"
    _build_two_class_dataset(ds)
    before = snapshot_tree(ds)

    res = runner.invoke(
        app,
        ["analyze", str(ds), "--workspace", str(ws), "--embedding-model", "local_stats_v1"],
    )
    assert res.exit_code == 0, res.output
    assert snapshot_tree(ds) == before

    run_dir = sorted((ws / "runs").iterdir())[-1]
    assert (run_dir / "embedding_index" / "meta.json").is_file()
    assert (run_dir / "embedding_index" / "object_embeddings.npy").is_file()
    assert (run_dir / "clusters.json").is_file()
    assert (run_dir / "cross_class_similarity.json").is_file()
    assert (ws / "cache" / "embeddings.sqlite").is_file()
