"""Optional Cleanlab object-detection audit adapter (graceful fallback when absent)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from diqp.core.schemas import ImageRecord


def run_cleanlab_object_detection_audit(
    images: Sequence[ImageRecord],
    predictions_by_image: dict[str, list[dict[str, Any]]],
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Run Cleanlab object-detection issue ranking if installed; degrade gracefully otherwise."""
    try:
        import cleanlab
        from cleanlab.object_detection.rank import (
            find_label_issues,
            get_label_quality_scores,
        )
    except ImportError:
        return {
            "status": "not_installed",
            "available": False,
            "cleanlab_version": None,
            "message": (
                "Optional 'cleanlab' package is not installed; "
                "using DIQP deterministic bipartite model audit."
            ),
            "flagged_images": [],
        }

    class_to_idx = {name: idx for idx, name in enumerate(class_names)}
    num_classes = max(len(class_to_idx), 1)
    labels: list[dict[str, Any]] = []
    predictions: list[list[np.ndarray]] = []
    image_refs: list[ImageRecord] = []

    for img in images:
        gt_boxes: list[list[float]] = []
        gt_labels: list[int] = []
        for ann in img.annotations:
            if ann.bbox_xyxy is None or ann.class_name not in class_to_idx:
                continue
            gt_boxes.append([float(v) for v in ann.bbox_xyxy[:4]])
            gt_labels.append(class_to_idx[ann.class_name])
        labels.append(
            {
                "bboxes": (
                    np.asarray(gt_boxes, dtype=np.float32)
                    if gt_boxes
                    else np.zeros((0, 4), dtype=np.float32)
                ),
                "labels": np.asarray(gt_labels, dtype=np.int64),
            }
        )

        per_class_preds: list[list[list[float]]] = [[] for _ in range(num_classes)]
        for pred in predictions_by_image.get(img.image_id, []):
            cls_name = str(pred.get("class_name", ""))
            bbox = pred.get("bbox_xyxy")
            conf = float(pred.get("confidence", 0.0))
            if cls_name in class_to_idx and bbox is not None:
                cidx = class_to_idx[cls_name]
                per_class_preds[cidx].append([float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]), conf])
        predictions.append(
            [
                np.asarray(rows, dtype=np.float32) if rows else np.zeros((0, 5), dtype=np.float32)
                for rows in per_class_preds
            ]
        )
        image_refs.append(img)

    try:
        scores = get_label_quality_scores(labels=labels, predictions=predictions)
        issue_indices = find_label_issues(labels=labels, predictions=predictions, return_indices_ranked_by_score=True)
        flagged: list[dict[str, Any]] = []
        for idx in issue_indices[:100]:
            img = image_refs[int(idx)]
            flagged.append(
                {
                    "image_id": img.image_id,
                    "relative_path": img.relative_path,
                    "label_quality_score": round(float(scores[int(idx)]), 4),
                }
            )
        return {
            "status": "completed",
            "available": True,
            "cleanlab_version": getattr(cleanlab, "__version__", "unknown"),
            "flagged_images": flagged,
            "flagged_count": len(issue_indices),
        }
    except Exception as exc:
        return {
            "status": "incompatible",
            "available": True,
            "cleanlab_version": getattr(cleanlab, "__version__", "unknown"),
            "message": f"Cleanlab audit failed for current inputs: {exc}",
            "flagged_images": [],
        }
