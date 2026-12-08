"""Tests for Module N active-learning shortlist selection & read-only immutability."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from diqp.analysis.active_learning import run_active_learning_selection
from diqp.config.models import (
    DiqpConfig,
    ProjectConfig,
    WorkspaceSafetyError,
    validate_workspace_outside_dataset,
)
from tests.conftest import snapshot_tree, write_jpeg


def test_active_learning_selection_and_immutability(tmp_path: Path) -> None:
    unlabeled = tmp_path / "unlabeled_pool"
    ws = tmp_path / "DIQ-workspace"
    for idx in range(6):
        grp = "cam_night" if idx < 3 else "cam_day"
        color = (20 + idx * 35, 60, 200 - idx * 30)
        write_jpeg(unlabeled / grp / f"u_{idx}.jpg", 64, 64, color=color)

    unc_file = tmp_path / "uncertainty.json"
    unc_file.write_text(json.dumps({"cam_night/u_0.jpg": 0.95}), encoding="utf-8")

    before = snapshot_tree(unlabeled)
    cfg = DiqpConfig(project=ProjectConfig(name="al_test", dataset_root=unlabeled))

    labeled_embs = np.ones((2, 128), dtype=np.float32)
    labeled_embs /= np.linalg.norm(labeled_embs, axis=1, keepdims=True)

    res = run_active_learning_selection(
        unlabeled,
        budget=4,
        config=cfg,
        workspace=ws,
        strategy="hybrid",
        labeled_image_embeddings=labeled_embs,
        uncertainty_path=unc_file,
        source_priorities={"cam_night": 1.4},
    )
    assert res["selected_count"] == 4
    assert res["pool_size"] == 6
    assert Path(res["files"]["json"]).is_file()
    assert Path(res["files"]["csv"]).is_file()
    assert Path(res["files"]["image_paths"]).is_file()
    assert "estimate" in res["estimate_disclaimer"].lower()
    assert snapshot_tree(unlabeled) == before

    # Incompatible labeled encoder must safely skip novelty delta and add note
    res_mismatch = run_active_learning_selection(
        unlabeled,
        budget=2,
        config=cfg,
        workspace=ws,
        labeled_image_embeddings=labeled_embs,
        labeled_encoder_meta={"name": "dinov2_vits14", "revision": "main", "preprocessing_version": "dinov2_imagenet224_v1"},
    )
    assert res_mismatch["novelty_note"] is not None
    assert "skipped cross-encoder" in res_mismatch["novelty_note"]

    with pytest.raises(WorkspaceSafetyError):
        validate_workspace_outside_dataset(unlabeled, unlabeled / "nested_ws")
