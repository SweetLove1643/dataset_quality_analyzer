"""Module E: Intra-class visual consistency, clustering, LOF, and outlier candidates."""

from __future__ import annotations

import inspect
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFile
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

from diqp.analysis.embeddings import EmbeddingBundle, _crop_with_padding
from diqp.config.models import DiqpConfig
from diqp.core.ids import make_finding_id
from diqp.core.schemas import (
    CanonicalDataset,
    FindingCategory,
    FindingRecord,
    InfoCategory,
    ObjectAnnotationRecord,
    Severity,
)

_REVIEW_NOTE = "Review candidate; not a confirmed annotation error."


def _cluster_labels(
    mat: np.ndarray,
    *,
    algorithm: str,
    min_cluster_size: int,
    dbscan_eps: float,
) -> tuple[np.ndarray, str]:
    n = mat.shape[0]
    min_cs = min(min_cluster_size, max(2, n // 3))
    use_hdbscan = algorithm == "hdbscan" or (algorithm == "auto" and n >= 15)
    if use_hdbscan:
        try:
            import hdbscan as hdbscan_pkg

            labels = hdbscan_pkg.HDBSCAN(
                min_cluster_size=min_cs,
                metric="euclidean",  # L2-normalized euclidean^2 == 2 * (1 - cosine)
            ).fit_predict(mat)
            return np.asarray(labels, dtype=np.int32), "hdbscan_pkg_l2_normalized"
        except ImportError:
            kwargs: dict[str, Any] = {"min_cluster_size": min_cs, "metric": "euclidean"}
            if "copy" in inspect.signature(HDBSCAN).parameters:
                kwargs["copy"] = True
            labels = HDBSCAN(**kwargs).fit_predict(mat)
            return np.asarray(labels, dtype=np.int32), "sklearn_hdbscan_l2_normalized"

    labels = DBSCAN(
        eps=dbscan_eps,
        min_samples=min(min_cs, max(2, n // 2)),
        metric="cosine",
    ).fit_predict(mat)
    return np.asarray(labels, dtype=np.int32), "sklearn_dbscan_cosine"


def run_clustering_analysis(
    dataset: CanonicalDataset,
    bundle: EmbeddingBundle,
    config: DiqpConfig,
) -> tuple[dict[str, Any], dict[str, Any], list[FindingRecord], list[str]]:
    """Run Module E intra-class k-NN, clustering, LOF, and object-vs-context agreement."""
    ccfg = config.analysis.clustering_config
    enc_meta = bundle.encoder_meta

    if len(bundle.object_ids) < 4:
        return (
            {
                "applicable": False,
                "clustering_scope": "bbox_object_crop",
                "object_padding_ratio": config.analysis.embeddings_config.object_padding_ratio,
                "context_padding_ratio": config.analysis.embeddings_config.context_padding_ratio,
                "mask_object_background": config.analysis.embeddings_config.mask_object_background,
                "objects_analyzed": len(bundle.object_ids),
                "classes_analyzed": 0,
                "candidate_counts": {},
                "note": "Fewer than 4 embedded objects available for clustering.",
            },
            {"encoder": enc_meta.to_dict(), "classes": []},
            [],
            [],
        )

    # Map object_id -> metadata & index in bundle
    obj_lookup: dict[str, tuple[Any, ObjectAnnotationRecord]] = {}
    for img in dataset.images:
        for obj in img.annotations:
            obj_lookup[obj.object_id] = (img, obj)

    idx_by_obj = {oid: i for i, oid in enumerate(bundle.object_ids)}
    objs_by_class: dict[str, list[str]] = defaultdict(list)
    for oid in bundle.object_ids:
        if oid in obj_lookup:
            _, obj = obj_lookup[oid]
            objs_by_class[obj.class_name].append(oid)

    # Global neighbor index for nearest cross-class neighbor context
    global_n = len(bundle.object_ids)
    global_k = min(15, global_n)
    global_nn = NearestNeighbors(n_neighbors=global_k, metric="cosine", algorithm="brute")
    global_nn.fit(bundle.object_matrix)
    g_dists, g_indices = global_nn.kneighbors(bundle.object_matrix)

    def _nearest_cross_class(oid: str, own_class: str, limit: int = 3) -> list[dict[str, Any]]:
        g_pos = idx_by_obj[oid]
        out: list[dict[str, Any]] = []
        for dist, nb_idx in zip(g_dists[g_pos], g_indices[g_pos], strict=True):
            nb_oid = bundle.object_ids[int(nb_idx)]
            if nb_oid == oid or nb_oid not in obj_lookup:
                continue
            nb_img, nb_obj = obj_lookup[nb_oid]
            if nb_obj.class_name != own_class:
                out.append(
                    {
                        "object_id": nb_oid,
                        "image_id": nb_img.image_id,
                        "image_path": nb_img.relative_path,
                        "class_name": nb_obj.class_name,
                        "cosine_distance": round(float(dist), 4),
                    }
                )
                if len(out) >= limit:
                    break
        return out

    candidates_by_type: dict[str, list[tuple[float, FindingRecord]]] = defaultdict(list)
    class_summaries: list[dict[str, Any]] = []
    candidate_crop_ids: list[str] = []
    seen_crops: set[str] = set()

    def _register_crop(oid: str) -> None:
        if oid not in seen_crops:
            seen_crops.add(oid)
            candidate_crop_ids.append(oid)

    for cname in sorted(objs_by_class.keys()):
        cls_oids = objs_by_class[cname]
        nc = len(cls_oids)
        if nc < 4:
            class_summaries.append(
                {
                    "class_name": cname,
                    "object_count": nc,
                    "analyzed": False,
                    "reason": "Fewer than 4 objects in class.",
                    "clusters": [],
                }
            )
            continue

        idxs = [idx_by_obj[oid] for oid in cls_oids]
        x_obj = bundle.object_matrix[idxs]
        x_ctx = bundle.context_matrix[idxs]

        k = min(ccfg.k_neighbors, nc - 1)
        nn_obj = NearestNeighbors(n_neighbors=k + 1, metric="cosine", algorithm="brute").fit(x_obj)
        d_obj_mat, idx_obj_mat = nn_obj.kneighbors(x_obj)
        mean_d_obj = d_obj_mat[:, 1:].mean(axis=1)

        nn_ctx = NearestNeighbors(n_neighbors=k + 1, metric="cosine", algorithm="brute").fit(x_ctx)
        d_ctx_mat, _ = nn_ctx.kneighbors(x_ctx)
        mean_d_ctx = d_ctx_mat[:, 1:].mean(axis=1)

        med_obj = float(np.median(mean_d_obj))
        mad_obj = max(float(np.median(np.abs(mean_d_obj - med_obj))), 1e-4)
        z_obj = 0.6745 * (mean_d_obj - med_obj) / mad_obj

        med_ctx = float(np.median(mean_d_ctx))
        mad_ctx = max(float(np.median(np.abs(mean_d_ctx - med_ctx))), 1e-4)
        z_ctx = 0.6745 * (mean_d_ctx - med_ctx) / mad_ctx

        labels, cluster_method = _cluster_labels(
            x_obj,
            algorithm=ccfg.algorithm,
            min_cluster_size=ccfg.min_cluster_size,
            dbscan_eps=ccfg.dbscan_eps,
        )

        lof_scores = np.ones(nc, dtype=np.float32)
        lof_outliers = np.zeros(nc, dtype=bool)
        if ccfg.enable_lof and nc >= 8:
            lof = LocalOutlierFactor(
                n_neighbors=min(k, nc - 1),
                metric="cosine",
                contamination=min(ccfg.lof_contamination, 0.45),
            )
            pred = lof.fit_predict(x_obj)
            lof_scores = -lof.negative_outlier_factor_.astype(np.float32)
            lof_outliers = pred == -1

        # Summarize clusters within class
        cluster_members: dict[int, list[int]] = defaultdict(list)
        for pos, lbl in enumerate(labels):
            cluster_members[int(lbl)].append(pos)

        non_noise_clusters = [cid for cid in cluster_members if cid >= 0]
        class_source_groups = {obj_lookup[oid][0].source_group for oid in cls_oids}
        cluster_records: list[dict[str, Any]] = []

        for cid in sorted(cluster_members.keys()):
            positions = cluster_members[cid]
            sg_counts = Counter(obj_lookup[cls_oids[p]][0].source_group for p in positions)
            centroid = x_obj[positions].mean(axis=0)
            c_norm = max(float(np.linalg.norm(centroid)), 1e-12)
            centroid = centroid / c_norm
            sims = x_obj[positions] @ centroid
            rep_order = np.argsort(-sims)[:5]
            rep_oids = [cls_oids[positions[int(r)]] for r in rep_order]

            c_rec = {
                "cluster_id": cid,
                "is_noise": cid == -1,
                "size": len(positions),
                "pct_of_class": round(100.0 * len(positions) / nc, 2),
                "source_groups": dict(sorted(sg_counts.items())),
                "median_knn_cosine_distance": round(float(np.median(mean_d_obj[positions])), 4),
                "representative_object_ids": rep_oids,
            }
            cluster_records.append(c_rec)

            if cid >= 0 and nc >= 20 and len(non_noise_clusters) >= 2:
                ratio = len(positions) / nc
                if 2 <= len(positions) and ratio <= ccfg.small_subgroup_max_ratio:
                    anchor_oid = rep_oids[0]
                    anchor_img, anchor_obj = obj_lookup[anchor_oid]
                    _register_crop(anchor_oid)
                    for roid in rep_oids[:3]:
                        _register_crop(roid)
                    candidates_by_type["small_visual_subgroup"].append(
                        (
                            1.0 - ratio,
                            FindingRecord(
                                finding_id=make_finding_id(
                                    "small_visual_subgroup",
                                    anchor_img.image_id,
                                    anchor_oid,
                                    anchor_obj.source_file,
                                    anchor_obj.source_line,
                                    detail_key=f"cluster_{cid}",
                                ),
                                category=FindingCategory.visual,
                                info_category=InfoCategory.heuristic_review_candidate,
                                type="small_visual_subgroup",
                                severity=Severity.low,
                                confidence=0.65,
                                image_id=anchor_img.image_id,
                                image_path=anchor_img.relative_path,
                                object_id=anchor_oid,
                                class_name=cname,
                                source_file=anchor_obj.source_file,
                                source_line=anchor_obj.source_line,
                                evidence={
                                    "method": cluster_method,
                                    "encoder": enc_meta.name,
                                    "encoder_revision": enc_meta.revision,
                                    "cluster_id": cid,
                                    "subgroup_size": len(positions),
                                    "class_total": nc,
                                    "subgroup_pct": round(ratio * 100.0, 2),
                                    "representative_object_ids": rep_oids,
                                    "source_groups": dict(sorted(sg_counts.items())),
                                    "note": _REVIEW_NOTE,
                                },
                                explanation=(
                                    f"Class '{cname}' contains a small visual subgroup (cluster {cid}, "
                                    f"{len(positions)}/{nc} objects = {ratio * 100:.1f}%). {_REVIEW_NOTE}"
                                ),
                                limitations="Distinct subgroups can represent valid poses, scales, or camera angles rather than mislabeling.",
                                recommended_action="Inspect the representative crops to check if this subgroup matches the class definition.",
                            ),
                        )
                    )

            # Context-dominated cluster check
            if cid >= 0 and nc >= 15 and len(positions) >= ccfg.min_cluster_size and len(class_source_groups) >= 2:
                top_sg, top_sg_cnt = sg_counts.most_common(1)[0]
                sg_dom = top_sg_cnt / len(positions)
                ctx_med_cluster = float(np.median(mean_d_ctx[positions]))
                obj_med_cluster = float(np.median(mean_d_obj[positions]))
                if sg_dom >= 0.90 or (ctx_med_cluster + 0.05 < obj_med_cluster):
                    anchor_oid = rep_oids[0]
                    anchor_img, anchor_obj = obj_lookup[anchor_oid]
                    _register_crop(anchor_oid)
                    candidates_by_type["context_dominated_cluster"].append(
                        (
                            sg_dom,
                            FindingRecord(
                                finding_id=make_finding_id(
                                    "context_dominated_cluster",
                                    anchor_img.image_id,
                                    anchor_oid,
                                    anchor_obj.source_file,
                                    anchor_obj.source_line,
                                    detail_key=f"ctx_cluster_{cid}",
                                ),
                                category=FindingCategory.visual,
                                info_category=InfoCategory.statistical_observation,
                                type="context_dominated_cluster",
                                severity=Severity.info,
                                confidence=0.65,
                                image_id=anchor_img.image_id,
                                image_path=anchor_img.relative_path,
                                object_id=anchor_oid,
                                class_name=cname,
                                source_file=anchor_obj.source_file,
                                source_line=anchor_obj.source_line,
                                evidence={
                                    "method": f"{cluster_method}+context_comparison",
                                    "encoder": enc_meta.name,
                                    "cluster_id": cid,
                                    "dominant_source_group": top_sg,
                                    "dominant_source_fraction": round(sg_dom, 3),
                                    "median_object_knn_dist": round(obj_med_cluster, 4),
                                    "median_context_knn_dist": round(ctx_med_cluster, 4),
                                    "note": _REVIEW_NOTE,
                                },
                                explanation=(
                                    f"Cluster {cid} in class '{cname}' ({len(positions)} objects) is strongly tied to "
                                    f"source/context ('{top_sg}': {sg_dom * 100:.0f}%). {_REVIEW_NOTE}"
                                ),
                                limitations="Clustering by camera or background can reflect capture conditions rather than label errors.",
                                recommended_action="Verify whether model features rely on background/camera cues for this subgroup.",
                            ),
                        )
                    )

        # Object-level outlier & object-vs-context disagreement candidates
        p95_dist = float(np.percentile(mean_d_obj, 95))
        for pos in range(nc):
            oid = cls_oids[pos]
            img, obj = obj_lookup[oid]
            zv_obj = float(z_obj[pos])
            zv_ctx = float(z_ctx[pos])
            dist_obj = float(mean_d_obj[pos])
            dist_ctx = float(mean_d_ctx[pos])
            cid = int(labels[pos])
            is_lof = bool(lof_outliers[pos])

            same_nbs = [
                {
                    "object_id": cls_oids[int(idx_obj_mat[pos, r])],
                    "image_path": obj_lookup[cls_oids[int(idx_obj_mat[pos, r])]][0].relative_path,
                    "cosine_distance": round(float(d_obj_mat[pos, r]), 4),
                }
                for r in range(1, min(4, d_obj_mat.shape[1]))
            ]
            cross_nbs = _nearest_cross_class(oid, cname, limit=3)

            is_isolated = zv_obj > ccfg.outlier_mad_z_threshold or (
                cid == -1 and is_lof and dist_obj >= p95_dist
            )
            if is_isolated:
                both_agree = zv_ctx > (ccfg.outlier_mad_z_threshold * 0.75)
                strong = both_agree and is_lof
                sev = Severity.medium if strong else Severity.low
                conf = 0.78 if strong else (0.68 if is_lof else 0.58)
                _register_crop(oid)
                for sn in same_nbs:
                    _register_crop(sn["object_id"])
                for cn in cross_nbs:
                    _register_crop(cn["object_id"])

                candidates_by_type["isolated_object_candidate"].append(
                    (
                        zv_obj + (0.5 * float(lof_scores[pos])),
                        FindingRecord(
                            finding_id=make_finding_id(
                                "isolated_object_candidate",
                                img.image_id,
                                oid,
                                obj.source_file,
                                obj.source_line,
                            ),
                            category=FindingCategory.visual,
                            info_category=InfoCategory.heuristic_review_candidate,
                            type="isolated_object_candidate",
                            severity=sev,
                            confidence=conf,
                            image_id=img.image_id,
                            image_path=img.relative_path,
                            object_id=oid,
                            class_name=cname,
                            source_file=obj.source_file,
                            source_line=obj.source_line,
                            evidence={
                                "method": f"knn_cosine_mad+{cluster_method}" + ("+lof" if ccfg.enable_lof else ""),
                                "encoder": enc_meta.name,
                                "encoder_revision": enc_meta.revision,
                                "cluster_id": cid,
                                "mean_knn_distance_object": round(dist_obj, 4),
                                "mean_knn_distance_context": round(dist_ctx, 4),
                                "modified_z_object": round(zv_obj, 3),
                                "modified_z_context": round(zv_ctx, 3),
                                "lof_score": round(float(lof_scores[pos]), 3),
                                "object_and_context_agree": both_agree,
                                "nearest_same_class": same_nbs,
                                "nearest_cross_class": cross_nbs,
                                "note": _REVIEW_NOTE,
                            },
                            explanation=(
                                f"Object '{oid}' (class '{cname}') is distant from its {k} nearest same-class neighbors "
                                f"(cosine dist={dist_obj:.3f}, z={zv_obj:.2f}, cluster={cid}). {_REVIEW_NOTE}"
                            ),
                            limitations="Rare pose, occlusion, unusual lighting, or small crop size can appear visually isolated while being valid.",
                            recommended_action="Compare the object crop against its nearest same-class and cross-class neighbors.",
                        ),
                    )
                )

            if abs(zv_obj - zv_ctx) > ccfg.outlier_mad_z_threshold and (
                (zv_obj > ccfg.outlier_mad_z_threshold and zv_ctx < 1.0)
                or (zv_ctx > ccfg.outlier_mad_z_threshold and zv_obj < 1.0)
            ):
                _register_crop(oid)
                candidates_by_type["embedding_neighborhood_disagreement"].append(
                    (
                        abs(zv_obj - zv_ctx),
                        FindingRecord(
                            finding_id=make_finding_id(
                                "embedding_neighborhood_disagreement",
                                img.image_id,
                                oid,
                                obj.source_file,
                                obj.source_line,
                            ),
                            category=FindingCategory.visual,
                            info_category=InfoCategory.heuristic_review_candidate,
                            type="embedding_neighborhood_disagreement",
                            severity=Severity.info,
                            confidence=0.60,
                            image_id=img.image_id,
                            image_path=img.relative_path,
                            object_id=oid,
                            class_name=cname,
                            source_file=obj.source_file,
                            source_line=obj.source_line,
                            evidence={
                                "method": "object_vs_context_knn_disagreement",
                                "encoder": enc_meta.name,
                                "modified_z_object": round(zv_obj, 3),
                                "modified_z_context": round(zv_ctx, 3),
                                "cluster_id": cid,
                                "nearest_same_class": same_nbs,
                                "note": _REVIEW_NOTE,
                            },
                            explanation=(
                                f"Object-crop (z={zv_obj:.2f}) and context-crop (z={zv_ctx:.2f}) disagree strongly "
                                f"for '{oid}' in class '{cname}'. {_REVIEW_NOTE}"
                            ),
                            limitations="Suggests either unusual object appearance in a normal scene or normal object in an unusual scene.",
                            recommended_action="Inspect both object crop and surrounding context crop.",
                        ),
                    )
                )

        class_summaries.append(
            {
                "class_name": cname,
                "object_count": nc,
                "analyzed": True,
                "clustering_method": cluster_method,
                "median_knn_cosine_distance": round(med_obj, 4),
                "cluster_count": len(non_noise_clusters),
                "noise_count": len(cluster_members.get(-1, [])),
                "clusters": cluster_records,
            }
        )

    emitted: list[FindingRecord] = []
    candidate_counts: dict[str, int] = {}
    cap = ccfg.max_findings_per_type
    for ftype, items in sorted(candidates_by_type.items()):
        candidate_counts[ftype] = len(items)
        items.sort(key=lambda pair: (-pair[0], pair[1].finding_id))
        emitted.extend(rec for _, rec in items[:cap])

    summary = {
        "applicable": True,
        "clustering_scope": "bbox_object_crop",
        "object_padding_ratio": config.analysis.embeddings_config.object_padding_ratio,
        "context_padding_ratio": config.analysis.embeddings_config.context_padding_ratio,
        "mask_object_background": config.analysis.embeddings_config.mask_object_background,
        "encoder": enc_meta.to_dict(),
        "objects_analyzed": len(bundle.object_ids),
        "classes_analyzed": sum(1 for c in class_summaries if c.get("analyzed")),
        "candidate_counts": candidate_counts,
    }
    clusters_payload = {
        "encoder": enc_meta.to_dict(),
        "summary": summary,
        "classes": class_summaries,
    }
    return summary, clusters_payload, emitted, candidate_crop_ids


def generate_candidate_crop_thumbnails(
    run_dir: Path,
    dataset: CanonicalDataset,
    candidate_object_ids: list[str],
    config: DiqpConfig,
) -> dict[str, str]:
    """Generate small JPEG crops inside `run_dir/thumbnails/crops/` for candidate & neighbor review."""
    ecfg = config.analysis.embeddings_config
    if not ecfg.save_crop_thumbnails or ecfg.max_crop_thumbnails <= 0 or not candidate_object_ids:
        return {}

    selected_ids = candidate_object_ids[: ecfg.max_crop_thumbnails]
    selected_set = set(selected_ids)
    crop_dir = run_dir / "thumbnails" / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)

    max_sz = ecfg.crop_thumbnail_size
    pad_ratio = ecfg.object_padding_ratio
    created: dict[str, str] = {}

    prev_trunc = ImageFile.LOAD_TRUNCATED_IMAGES
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    try:
        for img in dataset.images:
            if not img.readable:
                continue
            target_objs = [o for o in img.annotations if o.object_id in selected_set and o.bbox_xyxy]
            if not target_objs:
                continue
            try:
                with open(img.absolute_path, "rb") as fh:
                    with Image.open(fh) as src:
                        rgb = src.convert("RGB")
                for obj in target_objs:
                    assert obj.bbox_xyxy is not None
                    crop = _crop_with_padding(rgb, obj.bbox_xyxy, pad_ratio)
                    if crop is None:
                        continue
                    cw, ch = crop.size
                    longest = max(cw, ch)
                    target_min = min(max_sz, 96)
                    if 0 < longest < target_min:
                        scale = target_min / float(longest)
                        nw = max(1, int(round(cw * scale)))
                        nh = max(1, int(round(ch * scale)))
                        crop = crop.resize((nw, nh), Image.Resampling.BICUBIC)
                    elif longest > max_sz:
                        crop.thumbnail((max_sz, max_sz))
                    out_name = f"{obj.object_id}.jpg"
                    crop.save(crop_dir / out_name, format="JPEG", quality=84)
                    created[obj.object_id] = f"../thumbnails/crops/{out_name}"
            except Exception:
                continue
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = prev_trunc

    return created
