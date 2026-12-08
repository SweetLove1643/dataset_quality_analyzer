"""Static offline HTML report renderer (Vietnamese default, English optional)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape

from diqp.reporting.charts import (
    svg_class_distribution_chart,
    svg_cooccurrence_heatmap,
    svg_findings_by_severity_chart,
    svg_histogram_chart,
    svg_size_buckets_chart,
    svg_source_group_chart,
)
from diqp.storage.artifacts import load_run_artifacts

_TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"

_I18N: dict[str, dict[str, str]] = {
    "vi": {
        "title": "Báo Cáo Chất Lượng Dataset DIQP",
        "header_sub": "Chỉ đọc dữ liệu gốc & cung cấp thông tin chẩn đoán",
        "tab_overview": "Tổng quan",
        "tab_structure": "Cấu trúc & Parser",
        "tab_composition": "Thành phần nhãn",
        "tab_dups_geom": "Trùng lặp & Hình học",
        "tab_visual": "Cụm ảnh & Tương đồng",
        "tab_coverage": "Độ phủ & Nguồn",
        "tab_integrity": "Phát hiện & Kiểm tra",
        "tab_model": "Mô hình & Mẫu khó",
        "tab_provenance": "Nguồn gốc & Cấu hình",
        "split_none": "Chưa cung cấp thông tin chia tập (split) — đang phân tích toàn bộ dataset như một tập hợp chung.",
        "split_present": "Đã phát hiện metadata chia tập — đang sử dụng cấu hình split hiện có.",
        "split_ambiguous": "Thông tin chia tập chưa rõ ràng — phân tích tiếp tục trên toàn bộ dataset và tạm tắt báo cáo từng split.",
        "kpi_images": "Tổng số ảnh",
        "kpi_objects": "Số đối tượng gán nhãn",
        "kpi_classes": "Số lớp (Class)",
        "kpi_pairs": "Cặp ảnh - nhãn khớp",
        "kpi_verified": "Lỗi cấu trúc đã xác minh",
        "findings_by_sev": "Phân bố phát hiện theo mức độ",
        "modules_status": "Trạng thái các Module phân tích",
        "col_module": "Module",
        "col_status": "Trạng thái",
        "col_note": "Ghi chú",
        "dims_title": "Các chiều chất lượng độc lập (Không gộp thành 1 điểm mù mờ)",
        "recs_title": "Khuyến nghị dựa trên bằng chứng",
        "sec_pairing": "Chẩn đoán ghép cặp & Cấu trúc thư mục",
        "sec_diagnostics": "Cảnh báo từ Parser",
        "sec_class_dist": "Phân bố nhãn (Số đối tượng & Số ảnh chứa nhãn)",
        "sec_class_table": "Bảng thống kê chi tiết từng nhãn",
        "sec_size_buckets": "Phân bố kích thước tương đối",
        "sec_source_groups": "Nhóm nguồn / Thư mục",
        "sec_obj_hist": "Số đối tượng trên mỗi ảnh",
        "sec_area_hist": "Diện tích tương đối BBox",
        "sec_coocc": "Ma trận đồng xuất hiện giữa các nhãn",
        "sec_dup": "Module C — Trùng lặp, gần trùng lặp, chuỗi liên tiếp & rò rỉ split",
        "sec_geom": "Module G & H — Hình học BBox & Đa giác / Mask",
        "sec_emb": "Module D, E & F — Không gian Embedding, Cụm ảnh & Tương đồng chéo nhãn",
        "sec_cov": "Module I — Độ phủ điều kiện ảnh & Tổ hợp thiếu / ít mẫu",
        "sec_dom": "Module J & K — Thiên lệch nguồn dữ liệu & Tính nhất quán quy ước gán nhãn",
        "sec_findings": "Danh sách phát hiện chi tiết (Nhấp vào một dòng để xem bằng chứng & ảnh)",
        "btn_reset": "Đặt lại bộ lọc",
        "btn_prev": "Trang trước",
        "btn_next": "Trang sau",
        "btn_close": "Đóng",
        "all_sev": "Mọi mức độ",
        "all_info": "Mọi phân loại thông tin",
        "all_types": "Mọi loại phát hiện",
        "search_ph": "Tìm theo đường dẫn ảnh, class, giải thích...",
        "no_match": "Không có phát hiện nào khớp với bộ lọc hiện tại.",
        "matching_fmt": "{n} phát hiện phù hợp",
        "page_fmt": "Trang {p} / {m}",
        "sec_model_audit": "Module L — Kiểm tra đối chiếu với dự đoán của mô hình (Tín hiệu tham khảo)",
        "sec_eval_ev": "Module P — Bằng chứng đánh giá mô hình & So sánh tương thích",
        "sec_hard_ex": "Module M — Khai thác mẫu khó (4 hàng đợi tách biệt có giải thích)",
        "sec_manifest": "Hồ sơ phiên chạy (Manifest) & Môi trường thực thi",
        "sec_limitations": "Giới hạn đã biết của báo cáo",
        "sec_config": "Cấu hình đã áp dụng (diqp.yaml)",
        "modal_title": "Chi tiết phát hiện",
        "modal_evidence": "Bằng chứng chi tiết",
        "not_run_msg": "Module chưa được chạy trong chế độ này (hoặc không có dữ liệu đầu vào tương ứng).",
    },
    "en": {
        "title": "DIQP — Dataset Intelligence & Quality Report",
        "header_sub": "Informational & Read-Only Source",
        "tab_overview": "Overview",
        "tab_structure": "Structure & Parser",
        "tab_composition": "Composition",
        "tab_dups_geom": "Duplicates & Geometry",
        "tab_visual": "Visual Clusters",
        "tab_coverage": "Coverage & Policy",
        "tab_integrity": "Integrity & Findings",
        "tab_model": "Model Audit & Hard Examples",
        "tab_provenance": "Provenance & Config",
        "split_none": "No split metadata supplied — analyzing the full dataset as one pool.",
        "split_present": "Existing split metadata detected — using the configured mapping.",
        "split_ambiguous": "Split mapping is ambiguous — analysis continued on the full pool, and split-specific reports are disabled.",
        "kpi_images": "Total Images",
        "kpi_objects": "Annotated Objects",
        "kpi_classes": "Classes",
        "kpi_pairs": "Paired Files",
        "kpi_verified": "Verified Structural Issues",
        "findings_by_sev": "Findings by Severity",
        "modules_status": "Analysis Modules Status",
        "col_module": "Module",
        "col_status": "Status",
        "col_note": "Note",
        "dims_title": "Independent Quality Dimensions (No Opaque Single Score)",
        "recs_title": "Evidence-Based Recommendations",
        "sec_pairing": "Pairing & Layout Diagnostics",
        "sec_diagnostics": "Parser Diagnostics",
        "sec_class_dist": "Class Distribution (Objects vs Images Containing Class)",
        "sec_class_table": "Class Breakdown Table",
        "sec_size_buckets": "Relative Size Buckets",
        "sec_source_groups": "Source Groups",
        "sec_obj_hist": "Objects per Image",
        "sec_area_hist": "BBox Relative Area",
        "sec_coocc": "Class Co-occurrence Matrix",
        "sec_dup": "Module C — Exact/Near Duplicates, Bursts & Split Leakage",
        "sec_geom": "Modules G & H — Box Geometry & Segmentation Topology",
        "sec_emb": "Modules D, E & F — Embedding Provenance, Clusters & Cross-Class Similarity",
        "sec_cov": "Module I — Condition Coverage & Missing/Underrepresented Slices",
        "sec_dom": "Modules J & K — Domain/Source Bias & Annotation Policy Consistency",
        "sec_findings": "Filterable Findings Log (Click any row for full evidence & thumbnail)",
        "btn_reset": "Clear Filters",
        "btn_prev": "Previous",
        "btn_next": "Next",
        "btn_close": "Close",
        "all_sev": "All severities",
        "all_info": "All classifications",
        "all_types": "All finding types",
        "search_ph": "Search path, class, explanation...",
        "no_match": "No findings match the current filters.",
        "matching_fmt": "{n} matching finding(s)",
        "page_fmt": "Page {p} of {m}",
        "sec_model_audit": "Module L — Model-Assisted Label Audit (Disagreement Signal, Not Ground Truth)",
        "sec_eval_ev": "Module P — Existing Evaluation Evidence & Compatible Comparison",
        "sec_hard_ex": "Module M — Multi-Queue Hard-Example Mining",
        "sec_manifest": "Run Manifest & Environment Provenance",
        "sec_limitations": "Known Limitations",
        "sec_config": "Resolved Configuration (diqp.yaml)",
        "modal_title": "Finding Detail",
        "modal_evidence": "Evidence",
        "not_run_msg": "This module was not executed in this run (or optional input was not provided).",
    },
}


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
    summary = artifacts.summary
    stats = summary.get("statistics", {})
    dm = summary.get("dataset_manifest", {})
    findings = artifacts.findings
    t = _I18N[lang]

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
    }

    duplicate_groups = _load_optional_json(run_dir / "duplicate_groups.json") or {}
    clusters_data = _load_optional_json(run_dir / "clusters.json") or {}
    cross_class_data = _load_optional_json(run_dir / "cross_class_similarity.json") or {}
    model_audit_data = summary.get("model_audit") or _load_optional_json(run_dir / "model_audit.json")
    hard_examples_data = summary.get("hard_examples") or _load_optional_json(run_dir / "hard_examples.json")
    eval_evidence_data = summary.get("evaluation_evidence") or _load_optional_json(run_dir / "evaluation_evidence.json")

    finding_types = sorted({str(f.get("type", "")) for f in findings if f.get("type")})
    findings_json = json.dumps(findings).replace("</", "<\\/")
    thumbnails_json = json.dumps(summary.get("thumbnails", {})).replace("</", "<\\/")
    i18n_js_json = json.dumps(
        {
            "no_match": t["no_match"],
            "matching_fmt": t["matching_fmt"],
            "page_fmt": t["page_fmt"],
            "modal_evidence": t["modal_evidence"],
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
    )

    report_dir = run_dir / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    out_path = report_dir / "index.html"
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(html)
    return out_path
