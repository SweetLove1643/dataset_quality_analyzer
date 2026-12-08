"""Localhost FastAPI review UI & API storing decisions strictly in workspace/diqp.sqlite."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from diqp.storage.artifacts import find_latest_run_dir, load_run_artifacts
from diqp.storage.database import ProjectDatabase


class DecisionRequest(BaseModel):
    finding_id: str
    run_id: str
    decision: str
    note: str = ""
    reviewer: str = ""


class NegativeMarkRequest(BaseModel):
    image_id: str
    relative_path: str
    is_intentional_negative: bool = True
    note: str = ""


class DuplicateMarkRequest(BaseModel):
    group_id: str
    status: str
    note: str = ""


class AttributeConfirmRequest(BaseModel):
    image_id: str
    attribute_name: str
    confirmed_value: str
    note: str = ""


_REVIEW_HTML = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>DIQP — Hàng đợi rà soát dữ liệu (Chỉ đọc)</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }
    header { background: #0f172a; color: #fff; padding: 14px 24px; display: flex; justify-content: space-between; align-items: center; border-bottom: 3px solid #2563eb; }
    .pill { background: #065f46; color: #d1fae5; border: 1px solid #10b981; border-radius: 999px; padding: 4px 12px; font-size: 0.78rem; font-weight: 600; }
    main { max-width: 1320px; margin: 0 auto; padding: 18px 24px; }
    .bar { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 16px; background: #fff; padding: 12px; border: 1px solid #e2e8f0; border-radius: 8px; }
    select, input, button { padding: 7px 10px; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 0.86rem; background: #fff; }
    button { cursor: pointer; font-weight: 600; }
    button:hover { background: #f1f5f9; }
    .layout { display: grid; grid-template-columns: 1.2fr 1fr; gap: 16px; }
    .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px; }
    table { width: 100%; border-collapse: collapse; font-size: 0.84rem; }
    th, td { padding: 7px 8px; border-bottom: 1px solid #e2e8f0; text-align: left; }
    tr.row:hover { background: #eff6ff; cursor: pointer; }
    .sev-critical { color: #b91c1c; font-weight: 700; }
    .sev-high { color: #c2410c; font-weight: 700; }
    .sev-medium { color: #b45309; font-weight: 600; }
    .actions { display: flex; flex-wrap: wrap; gap: 6px; margin: 10px 0; }
    .btn-dec { background: #eff6ff; border-color: #93c5fd; color: #1e40af; }
    .btn-dec.active { background: #2563eb; color: #fff; }
    img.preview { max-width: 100%; max-height: 260px; border: 1px solid #e2e8f0; border-radius: 6px; margin-top: 8px; }
    pre { background: #0f172a; color: #e2e8f0; padding: 10px; border-radius: 6px; font-size: 0.78rem; overflow-x: auto; }
  </style>
</head>
<body>
  <header>
    <div>
      <strong>DIQP — Hàng đợi rà soát dữ liệu (Local Review UI)</strong>
      <div style="font-size:0.8rem;color:#cbd5e1;">Quyết định rà soát lưu riêng trong workspace/diqp.sqlite — Không chạm tệp dữ liệu nguồn</div>
    </div>
    <span class="pill">Chỉ đọc dữ liệu nguồn</span>
  </header>
  <main>
    <div class="bar">
      <label>Phiên chạy: <select id="run-select"></select></label>
      <select id="sev-filter">
        <option value="">Tất cả mức độ</option>
        <option value="critical">critical</option>
        <option value="high">high</option>
        <option value="medium">medium</option>
        <option value="low">low</option>
        <option value="info">info</option>
      </select>
      <select id="dec-filter">
        <option value="">Tất cả trạng thái rà soát</option>
        <option value="__unreviewed__">Chưa rà soát</option>
        <option value="confirmed_issue">Xác nhận vấn đề</option>
        <option value="valid_unusual">Mẫu lạ hợp lệ</option>
        <option value="not_issue">Không phải lỗi</option>
        <option value="policy_question">Cần làm rõ chính sách</option>
        <option value="deferred">Tạm hoãn</option>
      </select>
      <input id="q-filter" type="search" placeholder="Tìm đường dẫn, loại lỗi, lớp..." style="min-width:220px;" />
      <span id="count-lbl" style="align-self:center;color:#475569;font-size:0.85rem;"></span>
    </div>
    <div class="layout">
      <div class="card" style="max-height:76vh;overflow-y:auto;">
        <table>
          <thead><tr><th>Mức độ</th><th>Loại</th><th>Đường dẫn / Tệp</th><th>Trạng thái</th></tr></thead>
          <tbody id="tbody"></tbody>
        </table>
      </div>
      <div class="card" id="detail">
        <p style="color:#64748b;">Chọn một phát hiện ở bảng bên trái để xem ảnh, bằng chứng và lưu quyết định rà soát.</p>
      </div>
    </div>
  </main>
  <script>
    const DEC_LABELS = {
      confirmed_issue: "Xác nhận vấn đề",
      valid_unusual: "Mẫu lạ hợp lệ",
      not_issue: "Không phải lỗi",
      policy_question: "Cần làm rõ chính sách",
      deferred: "Tạm hoãn",
    };
    let currentRun = __DEFAULT_RUN__;
    let findings = [];
    let decisions = {};
    let summary = {};
    let selected = null;

    function esc(s) {
      return String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"})[c]);
    }

    async function loadRuns() {
      const r = await fetch("/api/runs");
      const data = await r.json();
      const sel = document.getElementById("run-select");
      sel.innerHTML = data.runs.map(x => `<option value="${esc(x.run_id)}">${esc(x.run_id)} (${esc(x.format_detected)})</option>`).join("");
      if (currentRun && data.runs.some(x => x.run_id === currentRun)) sel.value = currentRun;
      else if (data.runs.length) currentRun = sel.value = data.runs[0].run_id;
      if (currentRun) await loadRunData(currentRun);
    }

    async function loadRunData(runId) {
      const [rf, rs, rd] = await Promise.all([
        fetch(`/api/run/${encodeURIComponent(runId)}/findings`),
        fetch(`/api/run/${encodeURIComponent(runId)}/summary`),
        fetch("/api/review/decisions"),
      ]);
      findings = (await rf.json()).findings || [];
      summary = await rs.json();
      decisions = (await rd.json()).decisions || {};
      renderTable();
    }

    function renderTable() {
      const sev = document.getElementById("sev-filter").value;
      const dec = document.getElementById("dec-filter").value;
      const q = document.getElementById("q-filter").value.trim().toLowerCase();
      const rows = findings.filter(f => {
        if (sev && f.severity !== sev) return false;
        const d = decisions[f.finding_id]?.decision || "";
        if (dec === "__unreviewed__" && d) return false;
        if (dec && dec !== "__unreviewed__" && d !== dec) return false;
        if (q) {
          const hay = [f.type, f.image_path, f.source_file, f.class_name, f.explanation].filter(Boolean).join(" ").toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      });
      document.getElementById("count-lbl").textContent = `${rows.length} / ${findings.length} phát hiện`;
      const tbody = document.getElementById("tbody");
      tbody.innerHTML = rows.slice(0, 300).map(f => {
        const d = decisions[f.finding_id]?.decision || "";
        return `<tr class="row" data-id="${esc(f.finding_id)}">
          <td class="sev-${esc(f.severity)}">${esc(f.severity)}</td>
          <td><code>${esc(f.type)}</code></td>
          <td>${esc(f.image_path || f.source_file || "-")}</td>
          <td>${esc(DEC_LABELS[d] || "Chưa rà soát")}</td>
        </tr>`;
      }).join("");
      tbody.querySelectorAll("tr.row").forEach(tr => {
        tr.addEventListener("click", () => {
          selected = findings.find(x => x.finding_id === tr.dataset.id);
          renderDetail();
        });
      });
    }

    function renderDetail() {
      if (!selected) return;
      const f = selected;
      const curDec = decisions[f.finding_id]?.decision || "";
      const curNote = decisions[f.finding_id]?.note || "";
      const thumbRel = (summary.thumbnails || {})[f.image_id];
      const cropRel = (summary.crop_thumbnails || {})[f.object_id];
      const imgHtml = thumbRel ? `<img class="preview" src="/api/runs/${encodeURIComponent(currentRun)}/artifact/${esc(thumbRel.replace('../', ''))}" />` : "";
      const cropHtml = cropRel ? `<img class="preview" src="/api/runs/${encodeURIComponent(currentRun)}/artifact/${esc(cropRel.replace('../', ''))}" />` : "";
      const btns = Object.entries(DEC_LABELS).map(([k, lbl]) =>
        `<button type="button" class="btn-dec ${curDec === k ? 'active' : ''}" data-dec="${k}">${lbl}</button>`
      ).join("");
      document.getElementById("detail").innerHTML = `
        <h3 style="margin:0 0 8px;">${esc(f.type)} (${esc(f.severity)})</h3>
        <p><strong>Phân loại:</strong> ${esc(f.info_category)} | <strong>Độ tin cậy:</strong> ${esc(f.confidence)}</p>
        <p><strong>Ảnh:</strong> ${esc(f.image_path || "-")} | <strong>Tệp nguồn:</strong> ${esc(f.source_file || "-")}</p>
        <p><strong>Giải thích:</strong> ${esc(f.explanation)}</p>
        <p><strong>Hành động gợi ý:</strong> ${esc(f.recommended_action)}</p>
        ${cropHtml} ${imgHtml}
        <div style="margin-top:12px;">
          <strong>Lưu quyết định rà soát (chỉ lưu trong DIQ workspace):</strong>
          <div class="actions">${btns}</div>
          <input id="note-inp" type="text" value="${esc(curNote)}" placeholder="Ghi chú rà soát..." style="width:100%;box-sizing:border-box;" />
        </div>
        <h4>Bằng chứng</h4>
        <pre>${esc(JSON.stringify(f.evidence, null, 2))}</pre>
      `;
      document.querySelectorAll(".btn-dec").forEach(b => {
        b.addEventListener("click", async () => {
          const note = document.getElementById("note-inp").value;
          const resp = await fetch("/api/review/decision", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({finding_id: f.finding_id, run_id: currentRun, decision: b.dataset.dec, note}),
          });
          if (resp.ok) {
            decisions[f.finding_id] = await resp.json();
            renderTable();
            renderDetail();
          }
        });
      });
    }

    document.getElementById("run-select").addEventListener("change", e => { currentRun = e.target.value; loadRunData(currentRun); });
    ["sev-filter", "dec-filter"].forEach(id => document.getElementById(id).addEventListener("change", renderTable));
    document.getElementById("q-filter").addEventListener("input", renderTable);
    loadRuns();
  </script>
</body>
</html>
"""


def _safe_run_dir(workspace: Path, run_id: str) -> Path:
    runs_root = Path(os.path.realpath(str(workspace / "runs")))
    candidate = Path(os.path.realpath(str(runs_root / run_id)))
    if candidate.parent != runs_root or not candidate.is_dir():
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    return candidate


def create_review_app(workspace: Path, default_run_id: str | None = None) -> FastAPI:
    """Build local FastAPI review application for a DIQP workspace."""
    resolved_ws = Path(os.path.realpath(str(workspace)))
    db_path = resolved_ws / "diqp.sqlite"

    app = FastAPI(title="DIQP Local Review UI", docs_url="/api/docs")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        import json

        run_json = json.dumps(default_run_id)
        return _REVIEW_HTML.replace("__DEFAULT_RUN__", run_json)

    @app.get("/api/runs")
    def api_runs() -> dict[str, Any]:
        runs_dir = resolved_ws / "runs"
        found: list[dict[str, Any]] = []
        if runs_dir.is_dir():
            for p in sorted(runs_dir.iterdir(), key=lambda x: x.name, reverse=True):
                if p.is_dir() and (p / "manifest.json").is_file():
                    loaded = load_run_artifacts(p)
                    found.append(
                        {
                            "run_id": p.name,
                            "created_at_utc": loaded.manifest.get("created_at_utc"),
                            "format_detected": loaded.manifest.get("format_detected"),
                            "total_images": loaded.manifest.get("total_images_processed"),
                        }
                    )
        return {"runs": found}

    @app.get("/api/run/{run_id}/summary")
    def api_summary(run_id: str) -> dict[str, Any]:
        rdir = _safe_run_dir(resolved_ws, run_id)
        return load_run_artifacts(rdir).summary

    @app.get("/api/run/{run_id}/findings")
    def api_findings(run_id: str) -> dict[str, Any]:
        rdir = _safe_run_dir(resolved_ws, run_id)
        return {"findings": load_run_artifacts(rdir).findings}

    @app.get("/api/review/decisions")
    def api_decisions() -> dict[str, Any]:
        with ProjectDatabase(db_path) as db:
            return {
                "decisions": db.get_review_decisions(),
                "negative_marks": db.get_negative_image_marks(),
                "duplicate_marks": db.get_duplicate_group_marks(),
            }

    @app.post("/api/review/decision")
    def api_set_decision(payload: DecisionRequest) -> dict[str, Any]:
        with ProjectDatabase(db_path) as db:
            try:
                return db.set_review_decision(
                    payload.finding_id,
                    payload.run_id,
                    payload.decision,
                    note=payload.note,
                    reviewer=payload.reviewer,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/review/negative-image")
    def api_mark_negative(payload: NegativeMarkRequest) -> dict[str, Any]:
        with ProjectDatabase(db_path) as db:
            return db.mark_negative_image(
                payload.image_id,
                payload.relative_path,
                payload.is_intentional_negative,
                note=payload.note,
            )

    @app.post("/api/review/duplicate-group")
    def api_mark_duplicate(payload: DuplicateMarkRequest) -> dict[str, Any]:
        with ProjectDatabase(db_path) as db:
            try:
                return db.mark_duplicate_group(payload.group_id, payload.status, note=payload.note)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/review/attribute")
    def api_confirm_attr(payload: AttributeConfirmRequest) -> dict[str, Any]:
        with ProjectDatabase(db_path) as db:
            return db.confirm_attribute(
                payload.image_id,
                payload.attribute_name,
                payload.confirmed_value,
                note=payload.note,
            )

    @app.get("/api/runs/{run_id}/artifact/{subpath:path}")
    def api_artifact(run_id: str, subpath: str) -> FileResponse:
        rdir = _safe_run_dir(resolved_ws, run_id)
        target = Path(os.path.realpath(str(rdir / subpath)))
        rdir_norm = os.path.normcase(str(rdir))
        tgt_norm = os.path.normcase(str(target))
        try:
            common = os.path.commonpath([rdir_norm, tgt_norm])
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="Access denied") from exc
        if common != rdir_norm or not target.is_file():
            raise HTTPException(status_code=404, detail="Artifact not found")
        return FileResponse(target)

    return app


def serve_review_app(
    workspace: Path,
    run_id: str | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:
    """Launch localhost uvicorn server for DIQP review UI."""
    import uvicorn

    chosen_run = run_id
    if chosen_run is None:
        try:
            chosen_run = find_latest_run_dir(workspace).name
        except FileNotFoundError:
            chosen_run = None

    app = create_review_app(workspace, default_run_id=chosen_run)
    uvicorn.run(app, host=host, port=port, log_level="info")
