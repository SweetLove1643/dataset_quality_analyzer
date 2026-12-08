"""Deterministic geometry, polygon validation, and robust summary helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np


def is_finite_list(values: Sequence[float]) -> bool:
    """Return True iff every scalar in values is finite (neither NaN nor Inf)."""
    return all(math.isfinite(v) for v in values)


def bbox_metrics(bbox_xyxy: Sequence[float]) -> tuple[float, float, float, float | None]:
    """Compute `(width, height, area, aspect_ratio)` for `[xmin, ymin, xmax, ymax]`."""
    x1, y1, x2, y2 = bbox_xyxy[0], bbox_xyxy[1], bbox_xyxy[2], bbox_xyxy[3]
    width = x2 - x1
    height = y2 - y1
    area = max(width, 0.0) * max(height, 0.0)
    aspect = (width / height) if (width > 0.0 and height > 0.0) else None
    return width, height, area, aspect


def polygon_signed_area(points: Sequence[Sequence[float]]) -> float:
    """Compute signed area using the Shoelace formula."""
    n = len(points)
    if n < 3:
        return 0.0
    total = 0.0
    for i in range(n):
        x1, y1 = points[i][0], points[i][1]
        x2, y2 = points[(i + 1) % n][0], points[(i + 1) % n][1]
        total += (x1 * y2) - (x2 * y1)
    return 0.5 * total


def polygon_area(points: Sequence[Sequence[float]]) -> float:
    """Compute unsigned area of a polygon."""
    return abs(polygon_signed_area(points))


def _orientation(p: Sequence[float], q: Sequence[float], r: Sequence[float], eps: float = 1e-9) -> int:
    val = (q[1] - p[1]) * (r[0] - q[0]) - (q[0] - p[0]) * (r[1] - q[1])
    if abs(val) <= eps:
        return 0
    return 1 if val > 0.0 else 2


def _on_segment(p: Sequence[float], q: Sequence[float], r: Sequence[float], eps: float = 1e-9) -> bool:
    return (
        min(p[0], r[0]) - eps <= q[0] <= max(p[0], r[0]) + eps
        and min(p[1], r[1]) - eps <= q[1] <= max(p[1], r[1]) + eps
    )


def _segments_intersect(
    p1: Sequence[float],
    q1: Sequence[float],
    p2: Sequence[float],
    q2: Sequence[float],
) -> bool:
    # Fast AABB rejection
    if (
        max(p1[0], q1[0]) < min(p2[0], q2[0]) - 1e-9
        or max(p2[0], q2[0]) < min(p1[0], q1[0]) - 1e-9
        or max(p1[1], q1[1]) < min(p2[1], q2[1]) - 1e-9
        or max(p2[1], q2[1]) < min(p1[1], q1[1]) - 1e-9
    ):
        return False

    o1 = _orientation(p1, q1, p2)
    o2 = _orientation(p1, q1, q2)
    o3 = _orientation(p2, q2, p1)
    o4 = _orientation(p2, q2, q1)

    if o1 != o2 and o3 != o4:
        return True
    if o1 == 0 and _on_segment(p1, p2, q1):
        return True
    if o2 == 0 and _on_segment(p1, q2, q1):
        return True
    if o3 == 0 and _on_segment(p2, p1, q2):
        return True
    if o4 == 0 and _on_segment(p2, q1, q2):
        return True
    return False


def polygon_is_self_intersecting(points: Sequence[Sequence[float]]) -> tuple[bool, str]:
    """Detect polygon self-intersections using Shapely when installed, else exact 2D check."""
    if len(points) < 4:
        return False, "too_few_vertices"

    # Strip duplicated closing point if identical to first
    pts = list(points)
    if len(pts) >= 2 and abs(pts[0][0] - pts[-1][0]) < 1e-9 and abs(pts[0][1] - pts[-1][1]) < 1e-9:
        pts = pts[:-1]
    if len(pts) < 4:
        return False, "too_few_vertices"

    try:
        from shapely.geometry import Polygon

        poly = Polygon([(p[0], p[1]) for p in pts])
        return (not poly.is_valid), "shapely_is_valid"
    except ImportError:
        pass
    except Exception:
        pass

    n = len(pts)
    for i in range(n):
        a1 = pts[i]
        a2 = pts[(i + 1) % n]
        for j in range(i + 2, n):
            # Adjacent edges share endpoint (0 and n-1 share vertex 0)
            if i == 0 and j == n - 1:
                continue
            b1 = pts[j]
            b2 = pts[(j + 1) % n]
            if _segments_intersect(a1, a2, b1, b2):
                return True, "exact_segment_intersection"
    return False, "exact_segment_intersection"


def robust_summary(values: Sequence[float]) -> dict[str, Any]:
    """Compute robust summary statistics (median, MAD, quantiles, mean, std)."""
    if not values:
        return {
            "count": 0,
            "min": None,
            "p05": None,
            "p25": None,
            "median": None,
            "mean": None,
            "p75": None,
            "p95": None,
            "max": None,
            "std": None,
            "mad": None,
        }
    arr = np.asarray(values, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 4),
        "p05": round(float(np.percentile(arr, 5)), 4),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "median": round(med, 4),
        "mean": round(float(np.mean(arr)), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "max": round(float(np.max(arr)), 4),
        "std": round(float(np.std(arr)), 4),
        "mad": round(mad, 4),
    }


def make_histogram(values: Sequence[float], num_bins: int = 10) -> list[dict[str, Any]]:
    """Compute histogram bins as JSON-friendly dictionaries."""
    if not values:
        return []
    arr = np.asarray(values, dtype=np.float64)
    if float(np.min(arr)) == float(np.max(arr)):
        val = round(float(arr[0]), 4)
        return [{"start": val, "end": val, "label": f"{val}", "count": int(arr.size)}]
    counts, edges = np.histogram(arr, bins=num_bins)
    bins: list[dict[str, Any]] = []
    for idx in range(len(counts)):
        lo = round(float(edges[idx]), 4)
        hi = round(float(edges[idx + 1]), 4)
        bins.append({"start": lo, "end": hi, "label": f"{lo:g}-{hi:g}", "count": int(counts[idx])})
    return bins
