"""Tests for Module D visual embeddings, SQLite caching, polygon masking, and encoder selection."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from diqp.adapters import get_adapter
from diqp.analysis.embeddings import (
    DinoV2Encoder,
    EncoderUnavailableError,
    LightweightVisualEncoder,
    extract_dataset_embeddings,
    load_embedding_index,
    save_embedding_index,
)
from diqp.config import ComputeConfig, DiqpConfig, EmbeddingsConfig, ProjectConfig
from diqp.core.discovery import discover_files
from diqp.storage.cache import EmbeddingCache
from tests.conftest import write_text


def _textured_sample(path: Path, fg_color: tuple[int, int, int], bg_color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (120, 120), bg_color)
    draw = ImageDraw.Draw(im)
    draw.rectangle([20, 20, 80, 80], fill=fg_color)
    im.save(path, format="PNG")
    im.close()


def test_lightweight_encoder_determinism_and_normalization(tmp_path: Path) -> None:
    p = tmp_path / "a.png"
    _textured_sample(p, (200, 40, 40), (20, 20, 20))
    enc = LightweightVisualEncoder()
    with Image.open(p) as im:
        v1 = enc.encode_batch([im])
        v2 = enc.encode_batch([im])
    assert v1.shape == (1, 128)
    assert np.allclose(v1, v2, atol=1e-7)
    assert np.isclose(np.linalg.norm(v1[0]), 1.0, atol=1e-5)


def test_embedding_cache_hit_miss_and_label_only_invalidation(tmp_path: Path) -> None:
    ds = tmp_path / "emb_ds"
    ws = tmp_path / "ws"
    _textured_sample(ds / "img1.png", (220, 40, 40), (30, 30, 30))
    write_text(
        ds / "img1.xml",
        "<annotation><filename>img1.png</filename><size><width>120</width><height>120</height><depth>3</depth></size>"
        "<object><name>car</name><bndbox><xmin>20</xmin><ymin>20</ymin><xmax>80</xmax><ymax>80</ymax></bndbox></object>"
        "</annotation>",
    )

    cfg = DiqpConfig(
        project=ProjectConfig(name="emb", dataset_root=ds, output_dir=ws),
        compute=ComputeConfig(embedding_model="local_stats_v1", cache_embeddings=True),
    )
    disc = discover_files(ds, [".png"])
    dataset = get_adapter("voc_xml").parse(ds, disc, cfg)

    # First extraction: all 3 vectors (image, object, context) miss cache
    b1 = extract_dataset_embeddings(dataset, cfg, ws)
    assert b1.cache_hits == 0
    assert b1.cache_misses == 3
    assert b1.image_matrix.shape == (1, 128)
    assert b1.object_matrix.shape == (1, 128)
    assert b1.context_matrix.shape == (1, 128)

    # Second extraction: 100% cache hit
    b2 = extract_dataset_embeddings(dataset, cfg, ws)
    assert b2.cache_hits == 3
    assert b2.cache_misses == 0
    assert np.allclose(b1.object_matrix, b2.object_matrix)

    # Change ONLY label name (pixels & box geometry unchanged) -> still 100% cache hit!
    write_text(
        ds / "img1.xml",
        "<annotation><filename>img1.png</filename><size><width>120</width><height>120</height><depth>3</depth></size>"
        "<object><name>truck</name><bndbox><xmin>20</xmin><ymin>20</ymin><xmax>80</xmax><ymax>80</ymax></bndbox></object>"
        "</annotation>",
    )
    dataset2 = get_adapter("voc_xml").parse(ds, disc, cfg)
    b3 = extract_dataset_embeddings(dataset2, cfg, ws)
    assert b3.cache_hits == 3
    assert b3.cache_misses == 0

    # Change bbox geometry -> image stays cached (1 hit), object+context recomputed (2 misses)
    write_text(
        ds / "img1.xml",
        "<annotation><filename>img1.png</filename><size><width>120</width><height>120</height><depth>3</depth></size>"
        "<object><name>truck</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>90</xmax><ymax>90</ymax></bndbox></object>"
        "</annotation>",
    )
    dataset3 = get_adapter("voc_xml").parse(ds, disc, cfg)
    b4 = extract_dataset_embeddings(dataset3, cfg, ws)
    assert b4.cache_hits == 1
    assert b4.cache_misses == 2

    # Save & load embedding index roundtrip
    run_dir = ws / "runs" / "r1"
    save_embedding_index(run_dir, b4)
    loaded = load_embedding_index(run_dir)
    assert loaded is not None
    assert loaded["image_ids"] == b4.image_ids
    assert np.allclose(loaded["object_embeddings"], b4.object_matrix)


def test_masked_object_crop_ignores_background_difference(tmp_path: Path) -> None:
    ds_a = tmp_path / "ds_a"
    ds_b = tmp_path / "ds_b"
    # Same green foreground triangle on completely different backgrounds
    for ds_dir, bg in ((ds_a, (10, 10, 10)), (ds_b, (240, 240, 240))):
        ds_dir.mkdir(parents=True)
        im = Image.new("RGB", (100, 100), bg)
        draw = ImageDraw.Draw(im)
        draw.polygon([(20, 20), (80, 20), (50, 80)], fill=(30, 210, 50))
        im.save(ds_dir / "obj.png", format="PNG")
        im.close()
        write_text(
            ds_dir / "obj.json",
            json.dumps(
                {
                    "imagePath": "obj.png",
                    "shapes": [{"label": "tri", "shape_type": "polygon", "points": [[20, 20], [80, 20], [50, 80]]}],
                }
            ),
        )

    cfg_a = DiqpConfig(
        project=ProjectConfig(name="ma", dataset_root=ds_a),
        compute=ComputeConfig(embedding_model="local_stats_v1", cache_embeddings=False),
    )
    cfg_a.analysis.embeddings_config = EmbeddingsConfig(mask_object_background=True, object_padding_ratio=0.05)
    cfg_b = cfg_a.model_copy(deep=True)
    cfg_b.project.dataset_root = ds_b

    da = get_adapter("labelme_json").parse(ds_a, discover_files(ds_a, [".png"]), cfg_a)
    db = get_adapter("labelme_json").parse(ds_b, discover_files(ds_b, [".png"]), cfg_b)

    ba = extract_dataset_embeddings(da, cfg_a, tmp_path / "wsa")
    bb = extract_dataset_embeddings(db, cfg_b, tmp_path / "wsb")

    # Masked object crops should match closely despite totally opposite backgrounds
    obj_sim = float(ba.object_matrix[0] @ bb.object_matrix[0])
    ctx_sim = float(ba.context_matrix[0] @ bb.context_matrix[0])
    assert obj_sim > 0.99
    assert ctx_sim < obj_sim


def test_dinov2_encoder_unavailable_message(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path / "c.sqlite")
    assert cache.count() == 0
    cache.close()
    try:
        import torch  # noqa: F401
        pytest.skip("torch is installed in this environment")
    except ImportError:
        with pytest.raises(EncoderUnavailableError, match="embeddings"):
            DinoV2Encoder("dinov2_vits14")
