"""Module F: Cross-class visual similarity and class-definition ambiguity clues."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import numpy as np
from sklearn.neighbors import NearestNeighbors

from diqp.analysis.embeddings import EmbeddingBundle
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


def run_cross_class_analysis(
    dataset: CanonicalDataset,
    bundle: EmbeddingBundle,
    config: DiqpConfig,
) -> tuple[dict[str, Any], dict[str, Any], list[FindingRecord], list[str]]:
    """Analyze cross-class k-NN embedding overlap independently of any trained model."""
    ccfg = config.analysis.clustering_config
    enc_meta = bundle.encoder_meta

    obj_lookup: dict[str, tuple[Any, ObjectAnnotationRecord]] = {}
    for img in dataset.images:
        for obj in img.annotations:
            obj_lookup[obj.object_id] = (img, obj)

    valid_positions = [i for i, oid in enumerate(bundle.object_ids) if oid in obj_lookup]
    classes_present = sorted({obj_lookup[bundle.object_ids[i]][1].class_name for i in valid_positions})

    if len(classes_present) < 2 or len(valid_positions) < 4:
        empty_summary = {
            "applicable": False,
            "clustering_scope": "bbox_object_crop",
            "classes_count": len(classes_present),
            "note": "Need at least 2 classes and 4 embedded objects for cross-class similarity analysis.",
        }
        return empty_summary, {"encoder": enc_meta.to_dict(), "summary": empty_summary}, [], []

    cls_to_idx = {c: i for i, c in enumerate(classes_present)}
    n_cls = len(classes_present)
    mat = bundle.object_matrix[valid_positions]
    oids = [bundle.object_ids[i] for i in valid_positions]
    n_total = len(oids)

    k = min(ccfg.cross_class_knn_k, n_total - 1)
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine", algorithm="brute").fit(mat)
    dists_mat, idx_mat = nn.kneighbors(mat)

    neighbor_counts = [[0 for _ in range(n_cls)] for _ in range(n_cls)]
    class_centroids: dict[str, np.ndarray] = {}
    by_cls_pos: dict[str, list[int]] = defaultdict(list)

    candidates: list[tuple[float, FindingRecord]] = []
    crop_ids: list[str] = []

    for pos, oid in enumerate(oids):
        img, obj = obj_lookup[oid]
        own_cls = obj.class_name
        own_i = cls_to_idx[own_cls]
        by_cls_pos[own_cls].append(pos)

        nb_classes: list[str] = []
        cross_nbs: list[dict[str, Any]] = []
        same_nbs: list[dict[str, Any]] = []
        for r in range(1, k + 1):
            nb_pos = int(idx_mat[pos, r])
            nb_oid = oids[nb_pos]
            nb_img, nb_obj = obj_lookup[nb_oid]
            nb_cls = nb_obj.class_name
            nb_classes.append(nb_cls)
            neighbor_counts[own_i][cls_to_idx[nb_cls]] += 1
            entry = {
                "object_id": nb_oid,
                "image_path": nb_img.relative_path,
                "class_name": nb_cls,
                "cosine_distance": round(float(dists_mat[pos, r]), 4),
            }
            if nb_cls == own_cls and len(same_nbs) < 3:
                same_nbs.append(entry)
            elif nb_cls != own_cls and len(cross_nbs) < 3:
                cross_nbs.append(entry)

        other_cnt = sum(1 for c in nb_classes if c != own_cls)
        other_frac = other_cnt / max(len(nb_classes), 1)
        if other_frac >= ccfg.cross_class_min_neighbor_fraction and cross_nbs:
            top_other_cls, top_other_cnt = Counter(c for c in nb_classes if c != own_cls).most_common(1)[0]
            crop_ids.append(oid)
            for nb in cross_nbs[:2]:
                crop_ids.append(nb["object_id"])
            for nb in same_nbs[:1]:
                crop_ids.append(nb["object_id"])
            candidates.append(
                (
                    other_frac,
                    FindingRecord(
                        finding_id=make_finding_id(
                            "possible_class_inconsistency",
                            img.image_id,
                            oid,
                            obj.source_file,
                            obj.source_line,
                        ),
                        category=FindingCategory.visual,
                        info_category=InfoCategory.heuristic_review_candidate,
                        type="possible_class_inconsistency",
                        severity=Severity.low,
                        confidence=round(0.45 + 0.40 * other_frac, 3),
                        image_id=img.image_id,
                        image_path=img.relative_path,
                        object_id=oid,
                        class_name=own_cls,
                        source_file=obj.source_file,
                        source_line=obj.source_line,
                        evidence={
                            "signal_type": "embedding_similarity",
                            "method": "global_cross_class_knn",
                            "encoder": enc_meta.name,
                            "encoder_revision": enc_meta.revision,
                            "k_neighbors": k,
                            "cross_class_neighbor_fraction": round(other_frac, 3),
                            "dominant_neighbor_class": top_other_cls,
                            "dominant_neighbor_count": top_other_cnt,
                            "nearest_cross_class": cross_nbs,
                            "nearest_same_class": same_nbs,
                            "note": _REVIEW_NOTE,
                        },
                        explanation=(
                            f"Object '{oid}' labeled '{own_cls}' has {other_cnt}/{k} nearest embedding "
                            f"neighbors belonging to other classes (mostly '{top_other_cls}'). {_REVIEW_NOTE}"
                        ),
                        limitations=(
                            "Embedding similarity reflects visual closeness (color, background, pose), "
                            "not model confusion or proof of mislabeling."
                        ),
                        recommended_action=(
                            "Inspect the object alongside its cross-class neighbors to decide if this is "
                            "valid visual similarity, class-definition ambiguity, or a possible label issue."
                        ),
                    ),
                )
            )

    # Normalize neighbor fractions per row and compute class-pair similarity
    neighbor_fractions: list[list[float]] = []
    for i in range(n_cls):
        row_sum = max(sum(neighbor_counts[i]), 1)
        neighbor_fractions.append([round(neighbor_counts[i][j] / row_sum, 4) for j in range(n_cls)])

    for cname, pos_list in by_cls_pos.items():
        cent = mat[pos_list].mean(axis=0)
        cent = cent / max(float(np.linalg.norm(cent)), 1e-12)
        class_centroids[cname] = cent

    pair_similarities: list[dict[str, Any]] = []
    for i in range(n_cls):
        for j in range(i + 1, n_cls):
            ca, cb = classes_present[i], classes_present[j]
            cos_sim = float(class_centroids[ca] @ class_centroids[cb])
            f_ab = neighbor_fractions[i][j]
            f_ba = neighbor_fractions[j][i]
            asym = abs(f_ab - f_ba)
            clue = None
            if asym >= 0.25:
                smaller = ca if f_ab > f_ba else cb
                broader = cb if f_ab > f_ba else ca
                clue = f"Asymmetric overlap: '{smaller}' neighbors frequently land in '{broader}' (possible subtype/superclass or rare-class confusion)."
            pair_similarities.append(
                {
                    "class_a": ca,
                    "class_b": cb,
                    "centroid_cosine_similarity": round(cos_sim, 4),
                    "a_to_b_neighbor_fraction": f_ab,
                    "b_to_a_neighbor_fraction": f_ba,
                    "superclass_subtype_clue": clue,
                }
            )
    pair_similarities.sort(key=lambda item: (-item["centroid_cosine_similarity"], item["class_a"]))

    candidates.sort(key=lambda item: (-item[0], item[1].finding_id))
    emitted = [rec for _, rec in candidates[: ccfg.max_findings_per_type]]

    summary = {
        "applicable": True,
        "clustering_scope": "bbox_object_crop",
        "encoder": enc_meta.to_dict(),
        "signal_type": "embedding_similarity",
        "classes_count": n_cls,
        "objects_analyzed": n_total,
        "possible_class_inconsistency_candidates": len(candidates),
        "emitted_findings": len(emitted),
        "top_similar_class_pairs": pair_similarities[:10],
    }
    payload = {
        "encoder": enc_meta.to_dict(),
        "summary": summary,
        "classes": classes_present,
        "neighbor_counts_matrix": neighbor_counts,
        "neighbor_fractions_matrix": neighbor_fractions,
        "class_pairs": pair_similarities,
    }
    return summary, payload, emitted, list(dict.fromkeys(crop_ids))
