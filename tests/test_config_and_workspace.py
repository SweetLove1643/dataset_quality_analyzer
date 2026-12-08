"""Tests for configuration validation and read-only workspace safety guards."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from diqp.config import (
    AnalysisConfig,
    DiqpConfig,
    InputConfig,
    ProjectConfig,
    SizeBucketsConfig,
    WorkspaceSafetyError,
    XmlBboxMappingConfig,
    XmlMappingConfig,
    load_config,
    resolve_default_workspace,
    resolve_workspace,
    save_config,
    validate_workspace_outside_dataset,
)


def test_workspace_same_as_dataset_rejected(tmp_path: Path) -> None:
    ds = tmp_path / "dataset"
    ds.mkdir()
    with pytest.raises(WorkspaceSafetyError):
        validate_workspace_outside_dataset(ds, ds)


def test_workspace_inside_dataset_rejected(tmp_path: Path) -> None:
    ds = tmp_path / "dataset"
    nested = ds / "nested" / "ws"
    ds.mkdir()
    with pytest.raises(WorkspaceSafetyError):
        validate_workspace_outside_dataset(ds, nested)


def test_workspace_outside_dataset_accepted(tmp_path: Path) -> None:
    ds = tmp_path / "dataset"
    ws = tmp_path / "DIQ-workspace"
    ds.mkdir()
    r_ds, r_ws = validate_workspace_outside_dataset(ds, ws)
    assert r_ds == ds.resolve()
    assert r_ws == ws.resolve()


def test_default_workspace_resolution_outside_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = tmp_path / "my_dataset"
    ds.mkdir()
    app_data = tmp_path / "appdata"
    monkeypatch.setenv("LOCALAPPDATA", str(app_data))
    monkeypatch.setenv("XDG_DATA_HOME", str(app_data))
    ws = resolve_default_workspace(ds, project_name="My Project")
    assert str(app_data) in str(ws)
    validate_workspace_outside_dataset(ds, ws)
    assert resolve_workspace(ds, None, project_name="My Project") == ws


def test_size_buckets_validation() -> None:
    with pytest.raises(ValidationError):
        SizeBucketsConfig(small_max_rel_area=0.5, medium_max_rel_area=0.2)


def test_xml_mapping_validation() -> None:
    with pytest.raises(ValidationError):
        XmlBboxMappingConfig(format="xyxy", xmin_xpath="xmin")
    with pytest.raises(ValidationError):
        XmlMappingConfig(object_xpath=".//obj", class_name_xpath="label")


def test_save_and_load_config_roundtrip(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    ws = tmp_path / "ws"
    ds.mkdir()
    cfg = DiqpConfig(
        project=ProjectConfig(name="roundtrip", dataset_root=ds, output_dir=ws),
        input=InputConfig(image_extensions=["jpg", ".PNG"]),
        analysis=AnalysisConfig(),
    )
    assert cfg.input.image_extensions == [".jpg", ".png"]
    cfg_path = ws / "diqp.yaml"
    save_config(cfg, cfg_path)
    loaded = load_config(cfg_path)
    assert loaded.project.name == "roundtrip"
    assert loaded.input.image_extensions == [".jpg", ".png"]
