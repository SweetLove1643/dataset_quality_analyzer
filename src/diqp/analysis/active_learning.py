"""Module N: Read-only active-learning shortlist selection on unlabeled image pools."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFile

from diqp.analysis.embeddings import BaseEmbeddingEncoder, resolve_encoder
from diqp.config.models import DiqpConfig
from diqp.core.discovery import discover_files

ImageFile.LOAD_TRUNCATED_IMAGES = True


def _load_uncertainty_map(path: Path | None) -> dict[str, float]:
    if path is None or not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        return {str(k): float(v) for k, v in raw.items() if isinstance(v, (int, float))}
    return {}


def _source_group_from_rel(rel_path: str) -> str:
    parts = Path(rel_path).parts
    return parts[0] if len(parts) > 1 else "root"


def _encoder_compatible(
    labeled_meta: dict[str, Any] | None,
    current_encoder: BaseEmbeddingEncoder,
) -> tuple[bool, str | None]:
    if not labeled_meta:
        return True, None
    cur = current_encoder.metadata
    if (
        str(labeled_meta.get("name")) != cur.name
        or str(labeled_meta.get("revision")) != cur.revision
        or str(labeled_meta.get("preprocessing_version")) != cur.preprocessing_version
    ):
        return (
            False,
            f"Baseline labeled embeddings used encoder '{labeled_meta.get('name')}:{labeled_meta.get('revision')}', "
            f"whereas current selection uses '{cur.name}:{cur.revision}'; skipped cross-encoder novelty comparison.",
        )
    return True, None


def run_active_learning_selection(
    unlabeled_root: Path,
    *,
    budget: int,
    config: DiqpConfig,
    workspace: Path,
    strategy: str = "hybrid",
    labeled_image_embeddings: np.ndarray | None = None,
    labeled_encoder_meta: dict[str, Any] | None = None,
    uncertainty_path: Path | None = None,
    source_priorities: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Select an informative batch of unlabeled images without modifying source folders."""
    resolved_unlabeled = unlabeled_root.resolve()
    if not resolved_unlabeled.is_dir():
        raise FileNotFoundError(f"Unlabeled directory does not exist: {resolved_unlabeled}")

    discovery = discover_files(
        resolved_unlabeled,
        config.input.image_extensions,
        recursive=True,
        follow_symlinks=config.input.follow_symlinks,
    )
    candidate_rels = discovery.images[: config.analysis.active_learning_config.max_candidates_pool]
    if not candidate_rels:
        raise RuntimeError(f"No unlabeled images found under {resolved_unlabeled}")

    encoder: BaseEmbeddingEncoder = resolve_encoder(config)
    batch_size = max(1, int(config.compute.batch_size))

    rel_paths: list[str] = []
    vec_chunks: list[np.ndarray] = []
    skipped_unreadable = 0
    pending_imgs: list[Image.Image] = []
    pending_rels: list[str] = []

    def _flush() -> None:
        if not pending_imgs:
            return
        vecs = encoder.encode_batch(pending_imgs)
        vec_chunks.append(vecs)
        rel_paths.extend(pending_rels)
        for im in pending_imgs:
            im.close()
        pending_imgs.clear()
        pending_rels.clear()

    for rel in candidate_rels:
        abs_p = resolved_unlabeled / rel
        try:
            with Image.open(abs_p) as im:
                rgb = im.convert("RGB")
            pending_imgs.append(rgb)
            pending_rels.append(rel)
        except Exception:
            skipped_unreadable += 1
            continue
        if len(pending_imgs) >= batch_size:
            _flush()
    _flush()

    if not rel_paths or not vec_chunks:
        raise RuntimeError(f"No readable unlabeled images found under {resolved_unlabeled}")

    unlabeled_vecs = np.vstack(vec_chunks).astype(np.float32)

    # Normalize vectors for cosine distance computation
    norms = np.linalg.norm(unlabeled_vecs, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    unit_unlabeled = unlabeled_vecs / norms

    compatible, novelty_note = _encoder_compatible(labeled_encoder_meta, encoder)
    if (
        compatible
        and labeled_image_embeddings is not None
        and labeled_image_embeddings.size > 0
        and labeled_image_embeddings.shape[1] == unit_unlabeled.shape[1]
    ):
        lnorms = np.linalg.norm(labeled_image_embeddings, axis=1, keepdims=True)
        lnorms = np.where(lnorms == 0.0, 1.0, lnorms)
        unit_labeled = labeled_image_embeddings / lnorms
        sim_to_labeled = unit_unlabeled @ unit_labeled.T
        max_sim_labeled = np.max(sim_to_labeled, axis=1)
        novelty_dists = np.clip(1.0 - max_sim_labeled, 0.0, 2.0)
    else:
        max_sim_labeled = np.zeros(len(rel_paths), dtype=np.float32)
        novelty_dists = np.ones(len(rel_paths), dtype=np.float32)

    unc_map = _load_uncertainty_map(uncertainty_path)
    unc_scores = np.asarray(
        [unc_map.get(p, unc_map.get(Path(p).name, 0.0)) for p in rel_paths],
        dtype=np.float32,
    )
    prio_map = source_priorities or {}
    prio_scores = np.asarray(
        [float(prio_map.get(_source_group_from_rel(p), 1.0)) for p in rel_paths],
        dtype=np.float32,
    )

    cfg = config.analysis.active_learning_config
    w_nov = cfg.novelty_weight if strategy in ("hybrid", "novelty", "coverage") else 0.25
    w_div = cfg.diversity_weight if strategy in ("hybrid", "diversity", "coverage") else 0.25
    w_unc = cfg.uncertainty_weight if unc_map or strategy == "uncertainty" else 0.0
    if strategy == "uncertainty":
        w_unc = 1.0
        w_nov = 0.2
        w_div = 0.2

    k = min(max(budget, 1), len(rel_paths))
    selected_indices: list[int] = []
    min_dist_to_selected = np.full(len(rel_paths), 1.0, dtype=np.float32)
    selected_mask = np.zeros(len(rel_paths), dtype=bool)
    shortlist: list[dict[str, Any]] = []

    for step in range(k):
        if not selected_indices:
            div_term = np.ones(len(rel_paths), dtype=np.float32)
        else:
            last_vec = unit_unlabeled[selected_indices[-1]]
            dist_last = np.clip(1.0 - (unit_unlabeled @ last_vec), 0.0, 2.0)
            min_dist_to_selected = np.minimum(min_dist_to_selected, dist_last)
            div_term = min_dist_to_selected

        total_scores = (
            (w_nov * novelty_dists) + (w_div * div_term) + (w_unc * unc_scores)
        ) * prio_scores
        total_scores = np.where(selected_mask, -1e9, total_scores)
        best_idx = int(np.argmax(total_scores))
        selected_mask[best_idx] = True
        selected_indices.append(best_idx)

        rel = rel_paths[best_idx]
        src_grp = _source_group_from_rel(rel)
        nov = float(novelty_dists[best_idx])
        div_gain = float(div_term[best_idx])
        redundancy = float(max_sim_labeled[best_idx])
        reason_parts = [f"novelty={nov:.3f}", f"diversity_gain={div_gain:.3f}"]
        if w_unc > 0:
            reason_parts.append(f"uncertainty={float(unc_scores[best_idx]):.3f}")
        if float(prio_scores[best_idx]) != 1.0:
            reason_parts.append(f"source_priority={float(prio_scores[best_idx]):.2f}")

        shortlist.append(
            {
                "rank": step + 1,
                "relative_path": rel,
                "absolute_path": str(resolved_unlabeled / rel),
                "source_group": src_grp,
                "selection_score": round(float(total_scores[best_idx]), 4),
                "novelty_distance": round(nov, 4),
                "diversity_gain": round(div_gain, 4),
                "redundancy_with_labeled_estimate": round(redundancy, 4),
                "uncertainty_score": round(float(unc_scores[best_idx]), 4),
                "coverage_benefit_estimate": (
                    "HIGH_ESTIMATE (novel region relative to labeled embeddings)"
                    if nov >= 0.35
                    else "MODERATE_ESTIMATE (adds within-cluster diversity)"
                ),
                "selection_reason": "; ".join(reason_parts),
            }
        )

    batch_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = workspace.resolve() / "active_learning" / f"shortlist_{batch_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "shortlist.json"
    csv_path = out_dir / "shortlist.csv"
    txt_path = out_dir / "image_paths.txt"

    encoder_id = f"{encoder.metadata.name}:{encoder.metadata.revision}"
    payload: dict[str, Any] = {
        "strategy": strategy,
        "encoder_id": encoder_id,
        "encoder_meta": encoder.metadata.to_dict(),
        "unlabeled_root": str(resolved_unlabeled),
        "pool_size": len(rel_paths),
        "skipped_unreadable": skipped_unreadable,
        "selected_count": len(shortlist),
        "novelty_note": novelty_note,
        "estimate_disclaimer": (
            "Coverage benefit and redundancy are embedding-space estimates, "
            "not ground-truth class predictions."
        ),
        "shortlist": shortlist,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    fieldnames = [
        "rank",
        "relative_path",
        "source_group",
        "selection_score",
        "novelty_distance",
        "diversity_gain",
        "redundancy_with_labeled_estimate",
        "uncertainty_score",
        "coverage_benefit_estimate",
        "selection_reason",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in shortlist:
            writer.writerow({k: row[k] for k in fieldnames})

    txt_path.write_text(
        "\n".join(row["absolute_path"] for row in shortlist) + "\n",
        encoding="utf-8",
    )

    payload["export_dir"] = str(out_dir)
    payload["files"] = {
        "json": str(json_path),
        "csv": str(csv_path),
        "image_paths": str(txt_path),
    }
    return payload
