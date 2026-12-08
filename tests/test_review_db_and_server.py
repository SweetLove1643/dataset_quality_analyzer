"""Tests for SQLite ProjectDatabase, export-review CLI, and FastAPI review server."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from fastapi import HTTPException
from typer.testing import CliRunner

from diqp.cli import app
from diqp.review.server import create_review_app
from diqp.storage.database import ProjectDatabase
from tests.conftest import snapshot_tree, write_jpeg, write_text

runner = CliRunner()


def test_project_db_review_persistence_export_and_server_routes(tmp_path: Path) -> None:
    ds = tmp_path / "rev_ds"
    ws = tmp_path / "DIQ-workspace"
    write_jpeg(ds / "img1.jpg", 100, 100)
    write_text(
        ds / "img1.xml",
        "<annotation><filename>img1.jpg</filename><size><width>100</width><height>100</height><depth>3</depth></size>"
        "<object><name>person</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>140</xmax><ymax>90</ymax></bndbox></object>"
        "</annotation>",
    )
    before = snapshot_tree(ds)

    res = runner.invoke(app, ["analyze", str(ds), "--workspace", str(ws), "--no-embeddings"])
    assert res.exit_code == 0, res.output
    assert snapshot_tree(ds) == before

    run_dir = sorted((ws / "runs").iterdir())[-1]
    run_id = run_dir.name
    findings = [json.loads(line) for line in (run_dir / "findings.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert findings
    fid = findings[0]["finding_id"]

    # Record SQLite review decisions, negative mark, duplicate mark, and attribute confirmation
    with ProjectDatabase(ws / "diqp.sqlite") as db:
        assert len(db.list_runs()) == 1
        db.set_review_decision(fid, run_id, "confirmed_issue", note="Box exceeds right border", reviewer="qa1")
        with pytest.raises(ValueError):
            db.set_review_decision(fid, run_id, "invalid_decision")
        db.mark_negative_image("img_fake", "neg.jpg", True, note="Intentional negative")
        db.mark_duplicate_group("dup_1", "legitimate", note="Repeated view")
        db.confirm_attribute("img_fake", "lighting", "day")
        assert db.get_review_decisions()[fid]["decision"] == "confirmed_issue"

    # CLI export-review
    r_exp = runner.invoke(app, ["export-review", str(ds), "--workspace", str(ws), "--decision", "confirmed_issue"])
    assert r_exp.exit_code == 0, r_exp.output
    assert snapshot_tree(ds) == before
    export_dirs = sorted((ws / "exports").iterdir())
    assert export_dirs
    pkg_rows = export_dirs[-1] / "review_package.jsonl"
    assert pkg_rows.is_file()
    exported = [json.loads(ln) for ln in pkg_rows.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(exported) == 1
    assert exported[0]["review_decision"] == "confirmed_issue"

    # Verify FastAPI review app route handlers directly without binding sockets
    fapp = create_review_app(ws, default_run_id=run_id)
    routes = {r.path: r.endpoint for r in fapp.routes if hasattr(r, "endpoint")}
    html_out = routes["/"]()
    assert "Hàng đợi rà soát dữ liệu" in html_out
    for forbidden in ("Fix", "Repair", "Apply", "Relabel", "Move", "Delete", "Train", "Sync to CVAT"):
        assert not re.search(rf"<button[^>]*>\s*{re.escape(forbidden)}\s*</button>", html_out, re.IGNORECASE)

    assert len(routes["/api/runs"]()["runs"]) == 1
    assert len(routes["/api/run/{run_id}/findings"](run_id)["findings"]) == len(findings)

    # Path traversal check on artifact endpoint
    with pytest.raises(HTTPException) as exc_info:
        routes["/api/runs/{run_id}/artifact/{subpath:path}"](run_id, "../../diqp.sqlite")
    assert exc_info.value.status_code in {403, 404}
