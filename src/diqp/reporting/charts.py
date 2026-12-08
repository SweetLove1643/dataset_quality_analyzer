"""Pure-Python offline inline SVG chart generators for DIQP HTML reports."""

from __future__ import annotations

from html import escape
from typing import Any


def _empty_svg(message: str, width: int = 640, height: int = 120) -> str:
    return (
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" aria-label="{escape(message)}">'
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#f8fafc" stroke="#e2e8f0"/>'
        f'<text x="{width // 2}" y="{height // 2}" text-anchor="middle" dominant-baseline="middle" '
        f'fill="#64748b" font-size="13">{escape(message)}</text>'
        "</svg>"
    )


def svg_class_distribution_chart(
    class_stats: list[dict[str, Any]],
    max_classes: int = 25,
    *,
    lang: str = "vi",
) -> str:
    """Horizontal grouped bar chart showing Object Count vs Image Count per class."""
    if not class_stats:
        msg = "Chưa phát hiện nhãn (class) nào." if lang == "vi" else "No classes detected in dataset."
        return _empty_svg(msg)

    rows = sorted(class_stats, key=lambda c: (-c["object_count"], c["class_name"]))[:max_classes]
    max_val = max(max((c["object_count"] for c in rows), default=1), 1)
    width = 760
    left_pad = 165
    right_pad = 125
    top_pad = 34
    row_h = 30
    height = top_pad + len(rows) * row_h + 24
    bar_area = width - left_pad - right_pad

    lbl_obj = "Đối tượng" if lang == "vi" else "Objects"
    lbl_img = "Ảnh có nhãn" if lang == "vi" else "Images containing class"
    unit_obj = "obj" if lang == "en" else "đt"
    unit_img = "img" if lang == "en" else "ảnh"

    parts = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" aria-label="Class distribution">',
        '<rect x="0" y="0" width="100%" height="100%" rx="8" fill="#ffffff"/>',
        '<circle cx="170" cy="15" r="5" fill="#2563eb"/>'
        f'<text x="180" y="19" font-size="11" fill="#334155">{escape(lbl_obj)}</text>',
        '<circle cx="265" cy="15" r="5" fill="#0d9488"/>'
        f'<text x="275" y="19" font-size="11" fill="#334155">{escape(lbl_img)}</text>',
    ]

    for idx, cls in enumerate(rows):
        y = top_pad + idx * row_h
        name = str(cls["class_name"])
        disp_name = name if len(name) <= 22 else f"{name[:19]}..."
        obj_cnt = int(cls["object_count"])
        img_cnt = int(cls["image_count"])
        obj_w = max(2.0, (obj_cnt / max_val) * bar_area) if obj_cnt > 0 else 0.0
        img_w = max(2.0, (img_cnt / max_val) * bar_area) if img_cnt > 0 else 0.0

        parts.append(
            f'<text x="{left_pad - 10}" y="{y + 15}" text-anchor="end" font-size="11.5" '
            f'fill="#1e293b"><title>{escape(name)}</title>{escape(disp_name)}</text>'
        )
        parts.append(
            f'<rect x="{left_pad}" y="{y + 2}" width="{obj_w:.1f}" height="10" rx="2" fill="#2563eb">'
            f'<title>{escape(name)}: {obj_cnt} ({cls.get("object_pct", 0)}%)</title></rect>'
        )
        parts.append(
            f'<rect x="{left_pad}" y="{y + 14}" width="{img_w:.1f}" height="10" rx="2" fill="#0d9488">'
            f'<title>{escape(name)}: {img_cnt} ({cls.get("image_pct", 0)}%)</title></rect>'
        )
        parts.append(
            f'<text x="{left_pad + max(obj_w, img_w) + 6:.1f}" y="{y + 15}" font-size="10.5" fill="#475569">'
            f'{obj_cnt} {unit_obj} / {img_cnt} {unit_img}</text>'
        )

    parts.append("</svg>")
    return "".join(parts)


def svg_findings_by_severity_chart(counts: dict[str, int], *, lang: str = "vi") -> str:
    """Horizontal bar chart of findings grouped by severity."""
    order = (
        [
            ("critical", "#dc2626", "Nghiêm trọng"),
            ("high", "#ea580c", "Cao"),
            ("medium", "#d97706", "Trung bình"),
            ("low", "#2563eb", "Thấp"),
            ("info", "#64748b", "Thông tin"),
        ]
        if lang == "vi"
        else [
            ("critical", "#dc2626", "Critical"),
            ("high", "#ea580c", "High"),
            ("medium", "#d97706", "Medium"),
            ("low", "#2563eb", "Low"),
            ("info", "#64748b", "Info"),
        ]
    )
    total = sum(counts.get(k, 0) for k, _, _ in order)
    if total == 0:
        msg = "Không ghi nhận phát hiện nào." if lang == "vi" else "No findings recorded."
        return _empty_svg(msg, width=460, height=130)

    max_val = max(max(counts.get(k, 0) for k, _, _ in order), 1)
    width = 460
    left_pad = 104 if lang == "vi" else 84
    right_pad = 60
    top_pad = 16
    row_h = 28
    height = top_pad + len(order) * row_h + 12
    bar_area = width - left_pad - right_pad

    parts = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" aria-label="Findings by severity">',
        '<rect x="0" y="0" width="100%" height="100%" rx="8" fill="#ffffff"/>',
    ]
    for idx, (key, color, label) in enumerate(order):
        val = counts.get(key, 0)
        y = top_pad + idx * row_h
        bw = max(2.0, (val / max_val) * bar_area) if val > 0 else 0.0
        parts.append(
            f'<text x="{left_pad - 10}" y="{y + 15}" text-anchor="end" font-size="11.5" fill="#1e293b">{label}</text>'
        )
        parts.append(
            f'<rect x="{left_pad}" y="{y + 5}" width="{bw:.1f}" height="14" rx="3" fill="{color}">'
            f'<title>{label}: {val}</title></rect>'
        )
        parts.append(
            f'<text x="{left_pad + bw + 8:.1f}" y="{y + 16}" font-size="11" fill="#334155">{val}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def svg_histogram_chart(
    bins: list[dict[str, Any]],
    title: str,
    color: str = "#3b82f6",
    *,
    lang: str = "vi",
) -> str:
    """Vertical bar histogram for numeric distributions."""
    if not bins:
        msg = f"Chưa có dữ liệu cho {title}." if lang == "vi" else f"No data for {title}."
        return _empty_svg(msg, width=480, height=180)

    max_cnt = max(max((b["count"] for b in bins), default=1), 1)
    width = 480
    height = 200
    pad_l, pad_r, pad_t, pad_b = 42, 16, 28, 46
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    n = len(bins)
    step = plot_w / max(n, 1)
    bar_w = max(8.0, step * 0.72)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" aria-label="{escape(title)}">',
        '<rect x="0" y="0" width="100%" height="100%" rx="8" fill="#ffffff"/>',
        f'<text x="{pad_l}" y="18" font-size="12" font-weight="600" fill="#0f172a">{escape(title)}</text>',
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{width - pad_r}" y2="{pad_t + plot_h}" stroke="#cbd5e1"/>',
    ]

    for idx, b in enumerate(bins):
        cnt = int(b["count"])
        bh = (cnt / max_cnt) * plot_h
        x = pad_l + idx * step + (step - bar_w) / 2.0
        y = pad_t + plot_h - bh
        lbl = str(b["label"])
        short_lbl = lbl if len(lbl) <= 9 else lbl[:8]
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="2" fill="{color}">'
            f'<title>{escape(lbl)}: {cnt}</title></rect>'
        )
        if cnt > 0:
            parts.append(
                f'<text x="{x + bar_w / 2:.1f}" y="{max(pad_t + 10, y - 4):.1f}" text-anchor="middle" '
                f'font-size="9.5" fill="#334155">{cnt}</text>'
            )
        parts.append(
            f'<text x="{x + bar_w / 2:.1f}" y="{pad_t + plot_h + 15}" text-anchor="middle" '
            f'font-size="9" fill="#64748b"><title>{escape(lbl)}</title>{escape(short_lbl)}</text>'
        )

    parts.append("</svg>")
    return "".join(parts)


def svg_size_buckets_chart(size_buckets: dict[str, dict[str, Any]], *, lang: str = "vi") -> str:
    """Bar chart of Small / Medium / Large / Unknown relative object size buckets."""
    items = (
        [
            ("small", "Nhỏ (<1%)", "#0ea5e9"),
            ("medium", "Trung bình", "#6366f1"),
            ("large", "Lớn (>=10%)", "#8b5cf6"),
            ("unknown", "Không rõ", "#94a3b8"),
        ]
        if lang == "vi"
        else [
            ("small", "Small", "#0ea5e9"),
            ("medium", "Medium", "#6366f1"),
            ("large", "Large", "#8b5cf6"),
            ("unknown", "Unknown", "#94a3b8"),
        ]
    )
    total = sum(int(size_buckets.get(k, {}).get("count", 0)) for k, _, _ in items)
    if total == 0:
        msg = "Chưa có dữ liệu kích thước bbox." if lang == "vi" else "No object size measurements available."
        return _empty_svg(msg, width=460, height=150)

    max_cnt = max(max(int(size_buckets.get(k, {}).get("count", 0)) for k, _, _ in items), 1)
    width = 460
    left_pad = 92 if lang == "vi" else 78
    right_pad = 95
    top_pad = 16
    row_h = 30
    height = top_pad + len(items) * row_h + 10
    bar_area = width - left_pad - right_pad

    parts = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" aria-label="Object size buckets">',
        '<rect x="0" y="0" width="100%" height="100%" rx="8" fill="#ffffff"/>',
    ]
    for idx, (key, label, color) in enumerate(items):
        entry = size_buckets.get(key, {})
        cnt = int(entry.get("count", 0))
        pct = entry.get("pct", 0.0)
        y = top_pad + idx * row_h
        bw = max(2.0, (cnt / max_cnt) * bar_area) if cnt > 0 else 0.0
        parts.append(
            f'<text x="{left_pad - 10}" y="{y + 15}" text-anchor="end" font-size="11.5" fill="#1e293b">{label}</text>'
        )
        parts.append(
            f'<rect x="{left_pad}" y="{y + 5}" width="{bw:.1f}" height="15" rx="3" fill="{color}">'
            f'<title>{label}: {cnt} ({pct}%)</title></rect>'
        )
        parts.append(
            f'<text x="{left_pad + bw + 8:.1f}" y="{y + 16}" font-size="10.5" fill="#334155">{cnt} ({pct}%)</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def svg_cooccurrence_heatmap(
    classes: list[str],
    matrix: list[list[int]],
    max_classes: int = 12,
    *,
    lang: str = "vi",
) -> str:
    """Render an inline SVG class co-occurrence heatmap."""
    if not classes or not matrix:
        msg = "Chưa có dữ liệu đồng xuất hiện giữa các nhãn." if lang == "vi" else "No class co-occurrence data."
        return _empty_svg(msg, width=480, height=140)

    n = min(len(classes), max_classes)
    shown_classes = classes[:n]
    max_val = max(
        max((matrix[i][j] for i in range(n) for j in range(n)), default=1),
        1,
    )
    cell = 30
    pad_l = 125
    pad_t = 95
    width = pad_l + n * cell + 20
    height = pad_t + n * cell + 20
    unit_img = "ảnh" if lang == "vi" else "images"

    parts = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" aria-label="Class co-occurrence matrix">',
        '<rect x="0" y="0" width="100%" height="100%" rx="8" fill="#ffffff"/>',
    ]
    for j, cname in enumerate(shown_classes):
        short = cname if len(cname) <= 13 else f"{cname[:11]}.."
        cx = pad_l + j * cell + cell / 2
        cy = pad_t - 8
        parts.append(
            f'<text x="{cx:.1f}" y="{cy:.1f}" transform="rotate(-40 {cx:.1f} {cy:.1f})" '
            f'text-anchor="start" font-size="10" fill="#334155"><title>{escape(cname)}</title>{escape(short)}</text>'
        )

    for i, cname_row in enumerate(shown_classes):
        short = cname_row if len(cname_row) <= 16 else f"{cname_row[:14]}.."
        ry = pad_t + i * cell
        parts.append(
            f'<text x="{pad_l - 8}" y="{ry + cell / 2 + 4:.1f}" text-anchor="end" '
            f'font-size="10.5" fill="#1e293b"><title>{escape(cname_row)}</title>{escape(short)}</text>'
        )
        for j in range(n):
            val = matrix[i][j]
            alpha = 0.08 + 0.82 * (val / max_val) if val > 0 else 0.03
            fill = f"rgba(37, 99, 235, {alpha:.2f})"
            text_color = "#ffffff" if (val / max_val) > 0.55 else "#1e293b"
            rx = pad_l + j * cell
            parts.append(
                f'<rect x="{rx}" y="{ry}" width="{cell - 2}" height="{cell - 2}" rx="3" fill="{fill}" stroke="#e2e8f0">'
                f'<title>{escape(cname_row)} + {escape(shown_classes[j])}: {val} {unit_img}</title></rect>'
            )
            parts.append(
                f'<text x="{rx + (cell - 2) / 2:.1f}" y="{ry + (cell - 2) / 2 + 4:.1f}" '
                f'text-anchor="middle" font-size="10" fill="{text_color}">{val}</text>'
            )

    parts.append("</svg>")
    return "".join(parts)


def svg_source_group_chart(
    source_groups: list[dict[str, Any]],
    max_groups: int = 16,
    *,
    lang: str = "vi",
) -> str:
    """Horizontal bar chart of images per source group."""
    if not source_groups:
        msg = "Chưa ghi nhận nhóm nguồn (source group)." if lang == "vi" else "No source groups recorded."
        return _empty_svg(msg, width=480, height=130)

    rows = sorted(source_groups, key=lambda s: (-s["image_count"], s["source_group"]))[:max_groups]
    max_val = max(max((r["image_count"] for r in rows), default=1), 1)
    width = 500
    left_pad = 135
    right_pad = 90
    top_pad = 16
    row_h = 26
    height = top_pad + len(rows) * row_h + 12
    bar_area = width - left_pad - right_pad
    unit_img = "ảnh" if lang == "vi" else "images"

    parts = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" aria-label="Source group distribution">',
        '<rect x="0" y="0" width="100%" height="100%" rx="8" fill="#ffffff"/>',
    ]
    for idx, sg in enumerate(rows):
        name = str(sg["source_group"])
        disp = name if len(name) <= 18 else f"{name[:15]}..."
        cnt = int(sg["image_count"])
        pct = sg["image_pct"]
        y = top_pad + idx * row_h
        bw = max(2.0, (cnt / max_val) * bar_area) if cnt > 0 else 0.0
        parts.append(
            f'<text x="{left_pad - 10}" y="{y + 15}" text-anchor="end" font-size="11" fill="#1e293b">'
            f'<title>{escape(name)}</title>{escape(disp)}</text>'
        )
        parts.append(
            f'<rect x="{left_pad}" y="{y + 5}" width="{bw:.1f}" height="14" rx="3" fill="#0d9488">'
            f'<title>{escape(name)}: {cnt} {unit_img} ({pct}%)</title></rect>'
        )
        parts.append(
            f'<text x="{left_pad + bw + 8:.1f}" y="{y + 15}" font-size="10.5" fill="#334155">{cnt} ({pct}%)</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def svg_quality_gauge_chart(
    score_pct: float,
    verdict_label: str,
    color: str = "#2563eb",
    *,
    lang: str = "vi",
) -> str:
    """Horizontal quality gauge SVG for the Training Readiness summary."""
    pct = max(0.0, min(100.0, float(score_pct)))
    title = "Chỉ số chất lượng Dataset" if lang == "vi" else "Overall Dataset Quality Score"
    bar_w = 380.0
    fill_w = max(4.0, (pct / 100.0) * bar_w) if pct > 0 else 0.0
    return (
        f'<svg viewBox="0 0 420 120" class="chart-svg" role="img" aria-label="{escape(title)}">'
        '<rect x="0" y="0" width="420" height="120" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>'
        f'<text x="20" y="28" font-size="12" font-weight="600" fill="#475569">{escape(title)}</text>'
        f'<text x="20" y="64" font-size="28" font-weight="800" fill="{escape(color)}">{pct:.1f}%</text>'
        f'<text x="128" y="62" font-size="12.5" font-weight="650" fill="#0f172a">{escape(verdict_label)}</text>'
        '<rect x="20" y="82" width="380" height="16" rx="8" fill="#e2e8f0"/>'
        f'<rect x="20" y="82" width="{fill_w:.1f}" height="16" rx="8" fill="{escape(color)}"/>'
        '</svg>'
    )


def svg_readiness_breakdown_chart(
    components: list[dict[str, Any]],
    *,
    lang: str = "vi",
) -> str:
    """Horizontal bar chart showing the 6 Training Readiness score components."""
    if not components:
        msg = "Chưa có điểm thành phần." if lang == "vi" else "No readiness components available."
        return _empty_svg(msg, width=640, height=130)

    width = 740
    left_pad = 225
    right_pad = 95
    top_pad = 18
    row_h = 30
    height = top_pad + len(components) * row_h + 12
    bar_area = width - left_pad - right_pad
    na_lbl = "Chưa đánh giá" if lang == "vi" else "Not assessed"

    parts = [
        f'<svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" aria-label="Quality breakdown">',
        '<rect x="0" y="0" width="100%" height="100%" rx="8" fill="#ffffff"/>',
    ]
    for idx, comp in enumerate(components):
        y = top_pad + idx * row_h
        title = str(comp.get("title_vi" if lang == "vi" else "title_en", comp.get("component_id", "")))
        assessed = bool(comp.get("assessed")) and comp.get("score_pct") is not None
        score = float(comp["score_pct"]) if assessed else 0.0
        bw = max(2.0, (score / 100.0) * bar_area) if assessed and score > 0 else 0.0
        color = "#059669" if score >= 85 else ("#2563eb" if score >= 70 else ("#d97706" if score >= 50 else "#dc2626"))
        if not assessed:
            color = "#94a3b8"
        val_txt = f"{score:.1f}%" if assessed else na_lbl

        parts.append(
            f'<text x="{left_pad - 10}" y="{y + 16}" text-anchor="end" font-size="11.5" fill="#1e293b">{escape(title)}</text>'
        )
        parts.append(
            f'<rect x="{left_pad}" y="{y + 6}" width="{bar_area}" height="14" rx="3" fill="#f1f5f9"/>'
        )
        if bw > 0:
            parts.append(
                f'<rect x="{left_pad}" y="{y + 6}" width="{bw:.1f}" height="14" rx="3" fill="{color}">'
                f'<title>{escape(title)}: {val_txt}</title></rect>'
            )
        parts.append(
            f'<text x="{left_pad + bar_area + 8}" y="{y + 17}" font-size="11" font-weight="600" fill="#334155">{escape(val_txt)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)
