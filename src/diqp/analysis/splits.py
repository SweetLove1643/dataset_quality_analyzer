"""Informational split reporting and group-aware split simulation (Section 17).

This module NEVER creates directories, copies/moves files, or modifies source data.
All proposals are labeled 'Suggested split simulation — not applied' and saved only in the workspace.
"""

from __future__ import annotations

import csv
import random
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from diqp import __version__
from diqp.core.schemas import CanonicalDataset, ImageRecord, SplitStatus

_SEQ_RE = re.compile(r"^(.*?)(\d+)$")


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def build_split_report(
    dataset: CanonicalDataset,
    duplicate_groups_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize existing split metadata and cross-split duplicate/burst leakage."""
    split_status = dataset.manifest.split_status
    groups = (duplicate_groups_payload or {}).get("groups", [])
    leakage_groups = [g for g in groups if g.get("crosses_splits")]

    per_split: list[dict[str, Any]] = []
    if split_status == SplitStatus.present:
        by_split: dict[str, list[ImageRecord]] = defaultdict(list)
        for img in dataset.images:
            by_split[img.split or "unassigned"].append(img)
        total_imgs = max(len(dataset.images), 1)
        total_objs = max(sum(len(im.annotations) for im in dataset.images), 1)
        for sp_name in sorted(by_split.keys()):
            imgs = by_split[sp_name]
            cls_counts: Counter[str] = Counter()
            sg_counts: Counter[str] = Counter()
            for im in imgs:
                sg_counts[im.source_group] += 1
                for obj in im.annotations:
                    cls_counts[obj.class_name] += 1
            obj_cnt = sum(cls_counts.values())
            per_split.append(
                {
                    "split": sp_name,
                    "image_count": len(imgs),
                    "image_pct": round(100.0 * len(imgs) / total_imgs, 2),
                    "object_count": obj_cnt,
                    "object_pct": round(100.0 * obj_cnt / total_objs, 2),
                    "class_counts": dict(sorted(cls_counts.items())),
                    "source_groups": dict(sorted(sg_counts.items())),
                }
            )

    warnings = list(dataset.manifest.split_warnings)
    if split_status != SplitStatus.present:
        warnings.append(
            "Dataset is currently unsplit (one pool). No unbiased test performance can be claimed "
            "until a defensible holdout split is designed."
        )
    if leakage_groups:
        warnings.append(
            f"Detected {len(leakage_groups)} duplicate/near-duplicate/burst group(s) crossing existing splits."
        )

    return {
        "dataset_root": dataset.manifest.dataset_root,
        "dataset_fingerprint": dataset.dataset_fingerprint,
        "split_status": split_status.value,
        "total_images": len(dataset.images),
        "per_split": per_split,
        "duplicate_and_burst_summary": (duplicate_groups_payload or {}).get("summary", {}),
        "leakage_groups": leakage_groups,
        "warnings": warnings,
        "applied": False,
    }


def _load_group_csv(group_csv: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    with open(group_csv, encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            gid = (row.get("group_id") or row.get("group") or "").strip()
            if not gid:
                continue
            for key_col in ("relative_path", "image_path", "image_id"):
                val = (row.get(key_col) or "").strip().replace("\\", "/")
                if val:
                    mapping[val] = gid
    return mapping


def _chronological_sort_key(img: ImageRecord) -> tuple[str, int, str]:
    stem = Path(img.relative_path).stem
    m = _SEQ_RE.match(stem)
    if m:
        return (f"{img.source_group}::{m.group(1)}", int(m.group(2)), img.relative_path)
    return (img.source_group, 0, img.relative_path)


def simulate_split_proposal(
    dataset: CanonicalDataset,
    *,
    strategy: str = "group_stratified",
    ratios: dict[str, float] | None = None,
    seed: int = 42,
    group_by: str | None = None,
    include_exact_duplicates: bool = True,
    include_near_duplicates: bool = True,
    include_burst_groups: bool = True,
    group_csv: Path | None = None,
    duplicate_groups_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Simulate a non-destructive, reproducible split proposal manifest (never applied)."""
    supported_strategies = {
        "random",
        "stratified",
        "group",
        "group_stratified",
        "chronological",
        "source_holdout",
    }
    if strategy not in supported_strategies:
        raise ValueError(
            f"Unsupported split strategy '{strategy}'. Choose from: {', '.join(sorted(supported_strategies))}"
        )

    req_ratios = dict(ratios or {"train": 0.70, "val": 0.20, "test": 0.10})
    active_splits = [(k, float(v)) for k, v in req_ratios.items() if float(v) > 0.0]
    if not active_splits:
        raise ValueError("At least one split in ratios must be > 0.")
    total_ratio = sum(v for _, v in active_splits)
    if abs(total_ratio - 1.0) > 1e-3:
        raise ValueError(f"Split ratios must sum to 1.0 (got {total_ratio:.4f}).")

    images = sorted(dataset.images, key=lambda im: im.relative_path)
    n = len(images)
    idx_by_id = {im.image_id: idx for idx, im in enumerate(images)}
    uf = _UnionFind(n)
    constraints_used: list[str] = []
    warnings: list[str] = []

    if n == 0:
        return {
            "status": "impossible_constraints",
            "title": "Suggested split simulation — not applied",
            "applied": False,
            "reason": "Dataset has 0 images.",
            "dataset_fingerprint": dataset.dataset_fingerprint,
            "strategy": strategy,
            "seed": seed,
            "ratios_requested": req_ratios,
            "group_by": group_by,
            "constraints": [],
            "assignments": [],
            "created_at_utc": datetime.now(UTC).isoformat(),
            "tool_version": __version__,
        }

    # 1. Apply hard grouping constraints unless user explicitly picks naive random image-level split
    csv_map = _load_group_csv(group_csv) if group_csv is not None else {}
    if csv_map:
        constraints_used.append(f"group_csv:{group_csv}")
        by_csv_gid: dict[str, list[int]] = defaultdict(list)
        for idx, im in enumerate(images):
            gval = csv_map.get(im.relative_path) or csv_map.get(im.image_id)
            if gval:
                by_csv_gid[gval].append(idx)
        for members in by_csv_gid.values():
            for m_idx in members[1:]:
                uf.union(members[0], m_idx)

    if strategy == "source_holdout" and group_by is None:
        group_by = "source_group"

    if strategy != "random" or group_by is not None:
        if group_by:
            constraints_used.append(f"group_by:{group_by}")
            by_key: dict[str, list[int]] = defaultdict(list)
            for idx, im in enumerate(images):
                if group_by in {"source_group", "camera_id"}:
                    key = im.source_group
                elif group_by in {"capture_group", "xml_folder", "video_id", "capture_session"}:
                    key = str(im.capture_group or im.metadata.get("xml_folder") or im.source_group)
                elif group_by == "relative_dir":
                    key = im.relative_dir or "root"
                else:
                    key = str(im.metadata.get(group_by) or im.source_group)
                by_key[key].append(idx)
            for members in by_key.values():
                for m_idx in members[1:]:
                    uf.union(members[0], m_idx)

        dup_groups = (duplicate_groups_payload or {}).get("groups", [])
        for grp in dup_groups:
            method = grp.get("method", "")
            should_link = (
                (method == "sha256_exact" and include_exact_duplicates)
                or (method in {"phash", "dhash", "embedding_cosine"} and include_near_duplicates)
                or (method == "burst_sequence" and include_burst_groups)
            )
            if not should_link:
                continue
            if method not in constraints_used:
                constraints_used.append(method)
            member_idxs = [
                idx_by_id[m["image_id"]]
                for m in grp.get("members", [])
                if m.get("image_id") in idx_by_id
            ]
            for m_idx in member_idxs[1:]:
                uf.union(member_idxs[0], m_idx)
    else:
        dup_groups = (duplicate_groups_payload or {}).get("groups", [])
        if dup_groups:
            warnings.append(
                f"Naive random image-level split ignores {len(dup_groups)} detected duplicate/burst group(s); "
                "correlated frames may leak across splits!"
            )

    # Build indivisible groups
    raw_groups: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        raw_groups[uf.find(idx)].append(idx)

    group_list: list[dict[str, Any]] = []
    for root_idx, member_idxs in sorted(raw_groups.items()):
        cls_counts: Counter[str] = Counter()
        sg_counts: Counter[str] = Counter()
        for idx in member_idxs:
            im = images[idx]
            sg_counts[im.source_group] += 1
            for obj in im.annotations:
                cls_counts[obj.class_name] += 1
        gid = f"grp_{root_idx:05d}"
        if group_by in {"source_group", "camera_id"}:
            gid = f"{images[member_idxs[0]].source_group}_{root_idx:05d}"
        group_list.append(
            {
                "group_id": gid,
                "indices": member_idxs,
                "size": len(member_idxs),
                "class_counts": cls_counts,
                "source_counts": sg_counts,
                "chrono_key": min(_chronological_sort_key(images[idx]) for idx in member_idxs),
            }
        )

    # Check hard feasibility
    if len(group_list) < len(active_splits):
        return {
            "status": "impossible_constraints",
            "title": "Suggested split simulation — not applied",
            "applied": False,
            "reason": (
                f"Requested {len(active_splits)} non-zero splits ({', '.join(k for k, _ in active_splits)}), "
                f"but grouping constraints produced only {len(group_list)} indivisible group(s). "
                "Cannot satisfy leakage-prevention constraints without breaking indivisible groups."
            ),
            "dataset_fingerprint": dataset.dataset_fingerprint,
            "strategy": strategy,
            "seed": seed,
            "ratios_requested": req_ratios,
            "group_by": group_by,
            "constraints": constraints_used,
            "group_count": len(group_list),
            "warnings": warnings,
            "assignments": [],
            "created_at_utc": datetime.now(UTC).isoformat(),
            "tool_version": __version__,
        }

    # Check rare-class group count and dominant group size warnings
    total_class_objs: Counter[str] = Counter()
    class_group_presence: Counter[str] = Counter()
    for g in group_list:
        for cname, cnt in g["class_counts"].items():
            total_class_objs[cname] += cnt
            if cnt > 0:
                class_group_presence[cname] += 1

    for cname, g_cnt in sorted(class_group_presence.items()):
        if g_cnt < len(active_splits):
            warnings.append(
                f"Class '{cname}' appears in only {g_cnt} indivisible group(s), fewer than "
                f"{len(active_splits)} target splits; full class coverage across all splits is impossible."
            )

    max_group_frac = max(g["size"] for g in group_list) / n
    max_target_ratio = max(r for _, r in active_splits)
    if max_group_frac > max_target_ratio + 0.15:
        warnings.append(
            f"Largest indivisible group holds {max_group_frac * 100:.1f}% of all images "
            f"(exceeding largest split ratio {max_target_ratio * 100:.1f}%); achieved ratios will deviate."
        )

    # Assign groups deterministically
    rng = random.Random(seed)
    split_names = [k for k, _ in active_splits]
    target_counts = {k: r * n for k, r in active_splits}
    assigned_img_cnt: dict[str, int] = {k: 0 for k in split_names}
    assigned_cls_cnt: dict[str, Counter[str]] = {k: Counter() for k in split_names}
    group_to_split: dict[str, str] = {}

    if strategy == "chronological":
        ordered_groups = sorted(group_list, key=lambda g: g["chrono_key"])
        # Cumulative allocation preserving chronological order and ensuring >=1 group per split
        cum_targets: list[tuple[str, float]] = []
        running = 0.0
        for sp, r in active_splits:
            running += r * n
            cum_targets.append((sp, running))
        seen_imgs = 0
        sp_idx = 0
        for g_pos, g in enumerate(ordered_groups):
            remaining_groups = len(ordered_groups) - g_pos
            remaining_splits = len(split_names) - sp_idx
            while (
                sp_idx < len(split_names) - 1
                and seen_imgs >= cum_targets[sp_idx][1]
                and remaining_groups > (remaining_splits - 1)
            ):
                sp_idx += 1
                remaining_splits = len(split_names) - sp_idx
            chosen_sp = split_names[sp_idx]
            group_to_split[g["group_id"]] = chosen_sp
            assigned_img_cnt[chosen_sp] += g["size"]
            assigned_cls_cnt[chosen_sp].update(g["class_counts"])
            seen_imgs += g["size"]
    elif strategy in {"group_stratified", "stratified"}:
        # Sort groups by rarity-weighted class presence then size, with deterministic seeded jitter
        rarity_weights = {
            c: 1.0 / max(class_group_presence[c], 1) for c in total_class_objs
        }
        scored_groups = []
        for g in group_list:
            rarity_score = sum(cnt * rarity_weights[c] for c, cnt in g["class_counts"].items())
            scored_groups.append((rarity_score, g["size"], rng.random(), g))
        scored_groups.sort(key=lambda item: (-item[0], -item[1], item[2]))

        for _, _, _, g in scored_groups:
            # Ensure every active split receives at least one group if empty splits remain
            empty_splits = [sp for sp in split_names if assigned_img_cnt[sp] == 0]
            cand_splits = empty_splits if empty_splits else split_names

            best_sp = cand_splits[0]
            best_cost = float("inf")
            for sp in cand_splits:
                sp_ratio = dict(active_splits)[sp]
                new_img = assigned_img_cnt[sp] + g["size"]
                img_err = ((new_img - target_counts[sp]) / max(target_counts[sp], 1.0)) ** 2
                cls_err = 0.0
                for c, tot_c in total_class_objs.items():
                    if tot_c == 0:
                        continue
                    t_c = tot_c * sp_ratio
                    new_c = assigned_cls_cnt[sp][c] + g["class_counts"].get(c, 0)
                    cls_err += ((new_c - t_c) / max(t_c, 1.0)) ** 2
                cost = img_err + 0.5 * cls_err
                if cost < best_cost:
                    best_cost = cost
                    best_sp = sp

            group_to_split[g["group_id"]] = best_sp
            assigned_img_cnt[best_sp] += g["size"]
            assigned_cls_cnt[best_sp].update(g["class_counts"])
    else:
        # group / source_holdout / random
        shuffled = list(group_list)
        rng.shuffle(shuffled)
        shuffled.sort(key=lambda g: -g["size"])
        for g in shuffled:
            empty_splits = [sp for sp in split_names if assigned_img_cnt[sp] == 0]
            cand_splits = empty_splits if empty_splits else split_names
            best_sp = min(
                cand_splits,
                key=lambda sp: (assigned_img_cnt[sp] + g["size"]) / max(target_counts[sp], 1e-6),
            )
            group_to_split[g["group_id"]] = best_sp
            assigned_img_cnt[best_sp] += g["size"]
            assigned_cls_cnt[best_sp].update(g["class_counts"])

    assignments: list[dict[str, Any]] = []
    group_splits_seen: dict[str, set[str]] = defaultdict(set)
    per_source_dist: dict[str, dict[str, int]] = {sp: defaultdict(int) for sp in split_names}

    for g in group_list:
        sp = group_to_split[g["group_id"]]
        for idx in g["indices"]:
            im = images[idx]
            group_splits_seen[g["group_id"]].add(sp)
            per_source_dist[sp][im.source_group] += 1
            assignments.append(
                {
                    "image_id": im.image_id,
                    "relative_path": im.relative_path,
                    "split": sp,
                    "group_id": g["group_id"],
                    "source_group": im.source_group,
                }
            )
    assignments.sort(key=lambda a: a["relative_path"])

    forbidden_crossings = sum(1 for sp_set in group_splits_seen.values() if len(sp_set) > 1)
    ratios_achieved = {
        sp: round(assigned_img_cnt[sp] / n, 4) for sp in split_names
    }
    per_split_summary = {
        sp: {
            "images": assigned_img_cnt[sp],
            "ratio_achieved": ratios_achieved[sp],
            "objects": sum(assigned_cls_cnt[sp].values()),
            "class_counts": dict(sorted(assigned_cls_cnt[sp].items())),
            "source_groups": dict(sorted(per_source_dist[sp].items())),
        }
        for sp in split_names
    }

    return {
        "status": "ok",
        "title": "Suggested split simulation — not applied",
        "applied": False,
        "dataset_fingerprint": dataset.dataset_fingerprint,
        "strategy": strategy,
        "seed": seed,
        "ratios_requested": req_ratios,
        "ratios_achieved": ratios_achieved,
        "group_by": group_by,
        "constraints": constraints_used,
        "group_count": len(group_list),
        "total_images": n,
        "forbidden_group_crossings": forbidden_crossings,
        "per_split_summary": per_split_summary,
        "warnings": warnings,
        "assumptions": [
            "Simulation only: no files were moved, copied, symlinked, or modified.",
            "Indivisible groups were kept intact even when exact target ratios could not be matched.",
        ],
        "limitations": [
            "When a single source group or burst dominates the dataset, achieved ratios reflect group sizes.",
        ],
        "created_at_utc": datetime.now(UTC).isoformat(),
        "tool_version": __version__,
        "assignments": assignments,
    }


def check_split_manifest_staleness(
    manifest_dict: dict[str, Any],
    current_dataset: CanonicalDataset,
) -> dict[str, Any]:
    """Detect whether a previously generated split proposal is stale relative to current dataset."""
    old_fp = manifest_dict.get("dataset_fingerprint", "")
    cur_fp = current_dataset.dataset_fingerprint
    old_paths = {a["relative_path"] for a in manifest_dict.get("assignments", []) if "relative_path" in a}
    cur_paths = {im.relative_path for im in current_dataset.images}
    added = sorted(cur_paths - old_paths)
    removed = sorted(old_paths - cur_paths)
    is_stale = (old_fp != cur_fp) or bool(added) or bool(removed)
    return {
        "is_stale": is_stale,
        "manifest_fingerprint": old_fp,
        "current_fingerprint": cur_fp,
        "added_images": added,
        "removed_images": removed,
    }
