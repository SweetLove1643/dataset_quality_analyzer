"""Static offline HTML report renderer (Vietnamese default, English optional)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from diqp.analysis.training_advisor import build_training_readiness
from diqp.reporting.charts import (
    svg_class_distribution_chart,
    svg_cooccurrence_heatmap,
    svg_findings_by_severity_chart,
    svg_histogram_chart,
    svg_quality_gauge_chart,
    svg_readiness_breakdown_chart,
    svg_size_buckets_chart,
    svg_source_group_chart,
)
from diqp.reporting.i18n import I18N, localize_report_data
from diqp.storage.artifacts import load_run_artifacts

_TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"


def _load_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def render_html_report(run_dir: Path, *, lang: str = "vi") -> Path:
    """Render `run_dir/report/index.html` purely from persisted run artifacts."""
    if lang not in {"vi", "en"}:
        raise ValueError(f"Unsupported report language '{lang}'. Expected 'vi' or 'en'.")

    artifacts = load_run_artifacts(run_dir)
    raw_summary = artifacts.summary
    stats = raw_summary.get("statistics", {})
    dm = raw_summary.get("dataset_manifest", {})
    raw_findings = artifacts.findings
    t = I18N[lang]

    duplicate_groups = _load_optional_json(run_dir / "duplicate_groups.json") or {}
    clusters_data = _load_optional_json(run_dir / "clusters.json") or {}
    cross_class_data = _load_optional_json(run_dir / "cross_class_similarity.json") or {}
    model_audit_raw = raw_summary.get("model_audit") or _load_optional_json(run_dir / "model_audit.json")
    hard_examples_raw = raw_summary.get("hard_examples") or _load_optional_json(run_dir / "hard_examples.json")
    eval_evidence_data = raw_summary.get("evaluation_evidence") or _load_optional_json(run_dir / "evaluation_evidence.json")
    split_report_data = raw_summary.get("split_report") or _load_optional_json(run_dir / "split_report.json")
    training_readiness = raw_summary.get("training_readiness") or _load_optional_json(run_dir / "training_readiness.json")

    if training_readiness is None:
        training_readiness = build_training_readiness(
            statistics=stats,
            findings=raw_findings,
            dataset_manifest=dm,
            analysis_mode=str(raw_summary.get("analysis_mode", "full")),
            duplicates_summary=raw_summary.get("duplicates"),
            geometry_summary=raw_summary.get("geometry"),
            segmentation_summary=raw_summary.get("segmentation"),
            clustering_summary=raw_summary.get("clustering"),
            cross_class_summary=raw_summary.get("cross_class"),
            coverage_summary=raw_summary.get("coverage"),
            domain_summary=raw_summary.get("domain"),
            policy_summary=raw_summary.get("policy_consistency"),
            model_audit_summary=model_audit_raw,
        )

    loc = localize_report_data(
        lang,
        summary=raw_summary,
        findings=raw_findings,
        hard_examples=hard_examples_raw,
        model_audit=model_audit_raw,
    )
    summary = loc["summary"]
    findings = loc["findings"]
    hard_examples_data = loc["hard_examples"]
    model_audit_data = loc["model_audit"]

    verdict_lbl = str(training_readiness.get("verdict_vi" if lang == "vi" else "verdict_en", ""))
    charts = {
        "severity_svg": svg_findings_by_severity_chart(
            summary.get("findings_summary", {}).get("by_severity", {}),
            lang=lang,
        ),
        "class_dist_svg": svg_class_distribution_chart(stats.get("classes", []), lang=lang),
        "size_buckets_svg": svg_size_buckets_chart(
            stats.get("object_distributions", {}).get("size_buckets_relative", {}),
            lang=lang,
        ),
        "source_groups_svg": svg_source_group_chart(stats.get("source_groups", []), lang=lang),
        "obj_per_img_svg": svg_histogram_chart(
            stats.get("objects_per_image", {}).get("histogram", []),
            t["sec_obj_hist"],
            color="#2563eb",
            lang=lang,
        ),
        "rel_area_svg": svg_histogram_chart(
            stats.get("object_distributions", {}).get("bbox_relative_area_histogram", []),
            t["sec_area_hist"],
            color="#0d9488",
            lang=lang,
        ),
        "coocc_svg": svg_cooccurrence_heatmap(
            stats.get("cooccurrence", {}).get("classes", []),
            stats.get("cooccurrence", {}).get("matrix", []),
            lang=lang,
        ),
        "readiness_gauge_svg": svg_quality_gauge_chart(
            float(training_readiness.get("quality_score_pct", 0.0)),
            verdict_lbl,
            str(training_readiness.get("verdict_color", "#2563eb")),
            lang=lang,
        ),
        "readiness_breakdown_svg": svg_readiness_breakdown_chart(
            training_readiness.get("components", []),
            lang=lang,
        ),
    }

    finding_types = sorted({str(f.get("type", "")) for f in findings if f.get("type")})
    findings_json = json.dumps(findings).replace("</", "<\\/")
    thumbnails_json = json.dumps(summary.get("thumbnails", {})).replace("</", "<\\/")
    i18n_js_json = json.dumps(
        {
            "no_match": t["no_match"],
            "matching_fmt": t["matching_fmt"],
            "page_fmt": t["page_fmt"],
            "modal_evidence": t["modal_evidence"],
            "modal_confidence": t["modal_confidence"],
            "modal_finding_id": t["modal_finding_id"],
            "col_img_path": t["col_img_path"],
            "modal_source_file": t["modal_source_file"],
            "modal_obj_cls": t["modal_obj_cls"],
            "col_explain": t["col_explain"],
            "modal_limits": t["modal_limits"],
            "modal_action": t["modal_action"],
        }
    ).replace("</", "<\\/")

    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATE_DIR)),
        autoescape=select_autoescape(["html", "j2"]),
    )
    template = env.get_template("report.html.j2")
    html = template.render(
        lang=lang,
        t=t,
        summary=summary,
        manifest=artifacts.manifest,
        dm=dm,
        stats=stats,
        totals=stats.get("totals", {}),
        sev=summary.get("findings_summary", {}).get("by_severity", {}),
        charts=charts,
        finding_types=finding_types,
        findings_json=findings_json,
        thumbnails_json=thumbnails_json,
        i18n_js_json=i18n_js_json,
        config_raw=artifacts.config_raw,
        duplicate_groups=duplicate_groups,
        clusters_data=clusters_data,
        cross_class_data=cross_class_data,
        crop_thumbnails=summary.get("crop_thumbnails", {}),
        overlays=summary.get("overlays", {}),
        model_audit_data=model_audit_data,
        hard_examples_data=hard_examples_data,
        eval_evidence_data=eval_evidence_data,
        split_report=split_report_data,
        tr=training_readiness,
    )

    report_dir = run_dir / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    out_path = report_dir / "index.html"
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(html)
    return out_path
