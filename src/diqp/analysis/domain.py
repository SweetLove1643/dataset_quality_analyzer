"""Module J: Domain and source bias analysis."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

from diqp.analysis.geometry_utils import bbox_metrics, is_finite_list, robust_summary
from diqp.config.models import DiqpConfig
from diqp.core.ids import make_finding_id
from diqp.core.schemas import (
    CanonicalDataset,
    FindingCategory,
    FindingRecord,
    InfoCategory,
    Severity,
    SplitStatus,
)


def run_domain_analysis(
    dataset: CanonicalDataset,
    config: DiqpConfig,
    *,
    per_image_quality: dict[str, dict[str, Any]] | None = None,
    image_embeddings: dict[str, np.ndarray] | None = None,
    clusters_payload: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[FindingRecord]]:
    """Analyze source/domain composition, class-source confounding, and optional source predictability."""
    dcfg = config.analysis.domain_config
    qual = per_image_quality or {}
    findings: list[FindingRecord] = []

    by_sg_imgs: dict[str, list[Any]] = defaultdict(list)
    class_x_sg: dict[str, Counter[str]] = defaultdict(Counter)
    sg_rel_areas: dict[str, list[float]] = defaultdict(list)
    sg_bright: dict[str, list[float]] = defaultdict(list)
    sg_blur: dict[str, list[float]] = defaultdict(list)
    sg_obj_counts: Counter[str] = Counter()

    for img in dataset.images:
        sg = img.source_group
        by_sg_imgs[sg].append(img)
        q = qual.get(img.image_id, {})
        if isinstance(q.get("brightness_mean"), (int, float)):
            sg_bright[sg].append(float(q["brightness_mean"]))
        if isinstance(q.get("blur_laplacian_var"), (int, float)):
            sg_blur[sg].append(float(q["blur_laplacian_var"]))

        img_area = (
            float(img.width * img.height)
            if (img.width is not None and img.height is not None and img.width > 0 and img.height > 0)
            else None
        )
        for obj in img.annotations:
            sg_obj_counts[sg] += 1
            class_x_sg[obj.class_name][sg] += 1
            if img_area and obj.bbox_xyxy and len(obj.bbox_xyxy) == 4 and is_finite_list(obj.bbox_xyxy):
                w, h, area, _ = bbox_metrics(obj.bbox_xyxy)
                if w > 0 and h > 0:
                    sg_rel_areas[sg].append(area / img_area)

    total_imgs = max(len(dataset.images), 1)
    source_profiles: list[dict[str, Any]] = []
    for sg in sorted(by_sg_imgs.keys()):
        imgs = by_sg_imgs[sg]
        cls_dist: Counter[str] = Counter()
        for im in imgs:
            for o in im.annotations:
                cls_dist[o.class_name] += 1
        source_profiles.append(
            {
                "source_group": sg,
                "image_count": len(imgs),
                "image_pct": round(100.0 * len(imgs) / total_imgs, 2),
                "object_count": sg_obj_counts[sg],
                "class_counts": dict(sorted(cls_dist.items())),
                "object_relative_area_median": robust_summary(sg_rel_areas.get(sg, [])).get("median"),
                "brightness_median": robust_summary(sg_bright.get(sg, [])).get("median"),
                "blur_median": robust_summary(sg_blur.get(sg, [])).get("median"),
            }
        )

    # 1. Class / source confounding
    confounded_classes: list[dict[str, Any]] = []
    if len(by_sg_imgs) >= 2:
        for cname, sg_cnts in sorted(class_x_sg.items()):
            tot_c = sum(sg_cnts.values())
            if tot_c < dcfg.confounding_min_objects:
                continue
            top_sg, top_cnt = sg_cnts.most_common(1)[0]
            frac = top_cnt / tot_c
            if frac >= dcfg.confounding_min_fraction:
                entry = {
                    "class_name": cname,
                    "dominant_source_group": top_sg,
                    "dominant_count": top_cnt,
                    "total_count": tot_c,
                    "fraction": round(frac, 4),
                }
                confounded_classes.append(entry)
                findings.append(
                    FindingRecord(
                        finding_id=make_finding_id("class_source_confounding", None, None, None, None, detail_key=cname),
                        category=FindingCategory.distribution,
                        info_category=InfoCategory.statistical_observation,
                        type="class_source_confounding",
                        severity=Severity.info,
                        confidence=1.0,
                        class_name=cname,
                        evidence={
                            "method": "class_by_source_frequency",
                            **entry,
                            "all_source_counts": dict(sorted(sg_cnts.items())),
                        },
                        explanation=(
                            f"Class '{cname}' appears {top_cnt}/{tot_c} times ({frac * 100:.1f}%) in source group '{top_sg}'. "
                            "Models may associate class semantics with source background."
                        ),
                        limitations="Unequal source counts do not automatically prove harmful bias.",
                        recommended_action="Evaluate model metrics per source group to verify cross-camera generalization.",
                    )
                )

    # 2. Cluster composition by source (from Module E)
    source_dominated_clusters: list[dict[str, Any]] = []
    if clusters_payload:
        for cls_entry in clusters_payload.get("classes", []):
            cname = cls_entry.get("class_name")
            for cl in cls_entry.get("clusters", []):
                if cl.get("is_noise"):
                    continue
                sgs = cl.get("source_groups", {})
                sz = int(cl.get("size", 0))
                if sgs and sz >= 5:
                    top_sg, top_cnt = max(sgs.items(), key=lambda kv: kv[1])
                    if len(by_sg_imgs) >= 2 and (top_cnt / sz) >= 0.90:
                        source_dominated_clusters.append(
                            {
                                "class_name": cname,
                                "cluster_id": cl["cluster_id"],
                                "size": sz,
                                "dominant_source_group": top_sg,
                                "fraction": round(top_cnt / sz, 3),
                            }
                        )

    # 3. Optional source predictability diagnostic from image embeddings
    source_pred_diag: dict[str, Any] = {"ran": False, "reason": "Requires >=2 source groups and image embeddings."}
    if dcfg.enable_source_classifier and image_embeddings:
        eligible_sgs = sorted(
            sg
            for sg, imgs in by_sg_imgs.items()
            if sum(1 for im in imgs if im.image_id in image_embeddings) >= dcfg.min_images_per_source_for_clf
        )
        if len(eligible_sgs) >= 2:
            x_list: list[np.ndarray] = []
            y_list: list[int] = []
            sg_to_y = {sg: i for i, sg in enumerate(eligible_sgs)}
            for sg in eligible_sgs:
                for im in by_sg_imgs[sg]:
                    vec = image_embeddings.get(im.image_id)
                    if vec is not None:
                        x_list.append(vec)
                        y_list.append(sg_to_y[sg])
            x_arr = np.vstack(x_list)
            y_arr = np.asarray(y_list, dtype=np.int32)
            counts = Counter(y_list)
            min_cnt = min(counts.values())
            n_splits = min(5, min_cnt)
            if n_splits >= 2:
                cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
                clf = LogisticRegression(max_iter=300, C=1.0)
                scores = cross_val_score(clf, x_arr, y_arr, cv=cv, scoring="accuracy")
                acc = float(scores.mean())
                majority_baseline = max(counts.values()) / len(y_list)
                source_pred_diag = {
                    "ran": True,
                    "source_groups_tested": eligible_sgs,
                    "sample_count": len(y_list),
                    "cv_folds": n_splits,
                    "cv_accuracy": round(acc, 4),
                    "majority_baseline_accuracy": round(majority_baseline, 4),
                    "warning": (
                        "A source classifier can learn incidental background features; high accuracy "
                        "measures visual separability between sources, not automatic training defect."
                    ),
                }

    # 4. Train/Val/Test source composition & domain shift when splits exist
    split_source_matrix: dict[str, dict[str, int]] = {}
    split_embedding_shifts: list[dict[str, Any]] = []
    if dataset.manifest.split_status == SplitStatus.present:
        by_split_sg: dict[str, Counter[str]] = defaultdict(Counter)
        split_vecs: dict[str, list[np.ndarray]] = defaultdict(list)
        for im in dataset.images:
            sp = im.split or "unassigned"
            by_split_sg[sp][im.source_group] += 1
            if image_embeddings and im.image_id in image_embeddings:
                split_vecs[sp].append(image_embeddings[im.image_id])
        split_source_matrix = {sp: dict(sorted(cnts.items())) for sp, cnts in sorted(by_split_sg.items())}

        splits_present = sorted(by_split_sg.keys())
        all_sgs = sorted(by_sg_imgs.keys())
        for sg in all_sgs:
            missing_in = [sp for sp in splits_present if by_split_sg[sp].get(sg, 0) == 0]
            present_in = [sp for sp in splits_present if by_split_sg[sp].get(sg, 0) > 0]
            if missing_in and present_in:
                findings.append(
                    FindingRecord(
                        finding_id=make_finding_id("source_absent_from_split", None, None, None, None, detail_key=sg),
                        category=FindingCategory.distribution,
                        info_category=InfoCategory.statistical_observation,
                        type="source_absent_from_split",
                        severity=Severity.medium,
                        confidence=1.0,
                        evidence={
                            "method": "split_x_source_matrix",
                            "source_group": sg,
                            "present_in": present_in,
                            "absent_from": missing_in,
                        },
                        explanation=(
                            f"Source group '{sg}' is present in {', '.join(present_in)} "
                            f"but absent from {', '.join(missing_in)}."
                        ),
                        limitations="Intentional source-holdout splits exclude a source from train/test by design.",
                        recommended_action="Verify whether omitting this source from those splits is intentional.",
                    )
                )

        if len(split_vecs) >= 2:
            centroids = {}
            for sp, vecs in split_vecs.items():
                c = np.vstack(vecs).mean(axis=0)
                centroids[sp] = c / max(float(np.linalg.norm(c)), 1e-12)
            sp_list = sorted(centroids.keys())
            for i in range(len(sp_list)):
                for j in range(i + 1, len(sp_list)):
                    sa, sb = sp_list[i], sp_list[j]
                    dist = 1.0 - float(centroids[sa] @ centroids[sb])
                    split_embedding_shifts.append(
                        {"split_a": sa, "split_b": sb, "centroid_cosine_distance": round(dist, 5)}
                    )

    summary = {
        "num_source_groups": len(source_profiles),
        "source_profiles": source_profiles,
        "class_source_confounding": confounded_classes,
        "source_dominated_clusters": source_dominated_clusters,
        "source_predictability_diagnostic": source_pred_diag,
        "split_source_matrix": split_source_matrix,
        "split_embedding_shifts": split_embedding_shifts,
        "warnings": [
            "Unequal source counts do not automatically mean harmful bias.",
            "A detected shift requires review and per-source model evaluation.",
        ],
    }
    return summary, findings
