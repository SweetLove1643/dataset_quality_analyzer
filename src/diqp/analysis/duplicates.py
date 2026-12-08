"""Module C: Exact duplicates, perceptual near-duplicates, burst sequences, and split leakage."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFile

from diqp.config.models import DiqpConfig
from diqp.core.ids import compute_file_sha256, make_finding_id
from diqp.core.schemas import (
    CanonicalDataset,
    FindingCategory,
    FindingRecord,
    ImageRecord,
    InfoCategory,
    Severity,
    SplitStatus,
)

_FRAME_RE = re.compile(r"^(.*?)(\d+)$")

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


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


def _bits_to_uint64(bits: np.ndarray) -> np.uint64:
    flat = bits.astype(np.uint8).ravel()[:64]
    packed = np.packbits(flat)
    val = 0
    for b in packed:
        val = (val << 8) | int(b)
    return np.uint64(val)


def _compute_perceptual_hashes(path: Path) -> tuple[np.uint64, np.uint64] | None:
    """Compute 64-bit `(phash, dhash)` strictly read-only."""
    prev_trunc = ImageFile.LOAD_TRUNCATED_IMAGES
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    try:
        with open(path, "rb") as fh:
            with Image.open(fh) as im:
                try:
                    import imagehash

                    ph = imagehash.phash(im)
                    dh = imagehash.dhash(im)
                    return _bits_to_uint64(ph.hash), _bits_to_uint64(dh.hash)
                except ImportError:
                    # Pure Pillow + NumPy fallback
                    gray32 = np.asarray(im.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
                    # 2D DCT via separable 1D cosine matrix
                    n = 32
                    k = np.arange(n)[:, None]
                    i = np.arange(n)[None, :]
                    c = np.cos(np.pi * (2 * i + 1) * k / (2.0 * n))
                    dct = c @ gray32 @ c.T
                    low = dct[:8, :8]
                    med = float(np.median(low.ravel()[1:]))
                    ph_bits = low > med

                    gray_d = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.float64)
                    dh_bits = gray_d[:, 1:] > gray_d[:, :-1]
                    return _bits_to_uint64(ph_bits), _bits_to_uint64(dh_bits)
    except Exception:
        return None
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = prev_trunc


def _hamming_matrix_rows(hashes: np.ndarray, idx: int, candidate_indices: np.ndarray) -> np.ndarray:
    xor = np.bitwise_xor(hashes[idx], hashes[candidate_indices])
    bytes_view = xor.view(np.uint8).reshape(-1, 8)
    return _POPCOUNT_LUT[bytes_view].sum(axis=1)


def _make_group_record(
    *,
    method: str,
    threshold: str,
    members: list[ImageRecord],
    distances: dict[str, float | int],
    split_status: SplitStatus,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ordered = sorted(members, key=lambda m: m.relative_path)
    anchor = ordered[0].image_id
    sig = "|".join([method, *(m.image_id for m in ordered)])
    gid = f"dup_{hashlib.sha256(sig.encode('utf-8')).hexdigest()[:12]}"

    splits_spanned = sorted({m.split for m in ordered if m.split is not None})
    crosses = split_status == SplitStatus.present and len(splits_spanned) >= 2

    payload: dict[str, Any] = {
        "group_id": gid,
        "method": method,
        "threshold": threshold,
        "member_count": len(ordered),
        "anchor_image_id": anchor,
        "splits_spanned": splits_spanned,
        "crosses_splits": crosses,
        "review_status": "unreviewed",
        "members": [
            {
                "image_id": m.image_id,
                "relative_path": m.relative_path,
                "split": m.split,
                "source_group": m.source_group,
                "distance_to_anchor": distances.get(m.image_id, 0),
            }
            for m in ordered
        ],
    }
    if extra:
        payload.update(extra)
    return payload


def _extract_burst_key(img: ImageRecord) -> tuple[str, str, int] | None:
    stem = Path(img.relative_path).stem
    m = _FRAME_RE.match(stem)
    if not m:
        return None
    prefix, digits = m.group(1), m.group(2)
    # Ignore pure long numeric timestamps/UUID hashes >= 10 digits with empty prefix
    if not prefix and len(digits) >= 10:
        return None
    return (f"{img.relative_dir}::{img.source_group}", prefix, int(digits))


def _find_hash_near_duplicate_groups(
    readable_imgs: list[ImageRecord],
    hashes: np.ndarray,
    *,
    max_distance: int,
    method_name: str,
    exact_group_by_img: dict[str, int],
    split_status: SplitStatus,
) -> tuple[list[dict[str, Any]], list[str]]:
    n = len(readable_imgs)
    warnings: list[str] = []
    if n < 2:
        return [], warnings

    uf = _UnionFind(n)
    anchor_dist: dict[tuple[int, int], int] = {}

    if n <= 5000:
        all_idx = np.arange(n, dtype=np.int32)
        for i in range(n - 1):
            candidates = all_idx[i + 1 :]
            dists = _hamming_matrix_rows(hashes, i, candidates)
            hits = np.where(dists <= max_distance)[0]
            for h_pos in hits:
                j = int(candidates[h_pos])
                d = int(dists[h_pos])
                ei = exact_group_by_img.get(readable_imgs[i].image_id)
                ej = exact_group_by_img.get(readable_imgs[j].image_id)
                if ei is not None and ei == ej:
                    continue
                uf.union(i, j)
                anchor_dist[(min(i, j), max(i, j))] = d
    else:
        # Multi-band LSH over 4x16-bit chunks to avoid O(N^2) blowup on massive datasets
        warnings.append(
            f"Dataset has {n} readable images (>5000); using 4-band 16-bit LSH acceleration for {method_name}."
        )
        buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
        for idx, h_val in enumerate(hashes):
            raw = int(h_val)
            for band in range(4):
                part = (raw >> (band * 16)) & 0xFFFF
                buckets[(band, part)].append(idx)
        seen_pairs: set[tuple[int, int]] = set()
        for members in buckets.values():
            if len(members) < 2:
                continue
            arr = np.asarray(members, dtype=np.int32)
            for pos, i in enumerate(members[:-1]):
                cands = arr[pos + 1 :]
                dists = _hamming_matrix_rows(hashes, i, cands)
                for h_pos in np.where(dists <= max_distance)[0]:
                    j = int(cands[h_pos])
                    pair = (min(i, j), max(i, j))
                    if pair in seen_pairs:
                        continue
                    seen_pairs.add(pair)
                    ei = exact_group_by_img.get(readable_imgs[i].image_id)
                    ej = exact_group_by_img.get(readable_imgs[j].image_id)
                    if ei is not None and ei == ej:
                        continue
                    uf.union(i, j)
                    anchor_dist[pair] = int(dists[h_pos])

    clusters: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        clusters[uf.find(i)].append(i)

    groups: list[dict[str, Any]] = []
    for member_indices in clusters.values():
        if len(member_indices) < 2:
            continue
        group_members = [readable_imgs[idx] for idx in member_indices]
        # Skip groups where EVERY pair is actually the exact same SHA-256 group
        exact_ids = {exact_group_by_img.get(m.image_id) for m in group_members}
        if len(exact_ids) == 1 and None not in exact_ids:
            continue
        anchor_idx = min(member_indices, key=lambda idx: readable_imgs[idx].relative_path)
        dists_map: dict[str, float | int] = {}
        for idx in member_indices:
            if idx == anchor_idx:
                dists_map[readable_imgs[idx].image_id] = 0
            else:
                pair = (min(anchor_idx, idx), max(anchor_idx, idx))
                if pair in anchor_dist:
                    dists_map[readable_imgs[idx].image_id] = anchor_dist[pair]
                else:
                    xor_val = int(hashes[anchor_idx]) ^ int(hashes[idx])
                    dists_map[readable_imgs[idx].image_id] = xor_val.bit_count()

        groups.append(
            _make_group_record(
                method=method_name,
                threshold=f"hamming <= {max_distance}",
                members=group_members,
                distances=dists_map,
                split_status=split_status,
            )
        )

    groups.sort(key=lambda g: (-g["member_count"], g["group_id"]))
    return groups, warnings


def run_duplicate_detection(
    dataset: CanonicalDataset,
    config: DiqpConfig,
    *,
    image_embeddings: dict[str, np.ndarray] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[FindingRecord]]:
    """Run Module C exact, perceptual, burst, and optional embedding duplicate detection."""
    dcfg = config.analysis.duplicates
    split_status = dataset.manifest.split_status
    readable_imgs = [img for img in dataset.images if img.readable]
    warnings: list[str] = []

    exact_groups: list[dict[str, Any]] = []
    exact_group_by_img: dict[str, int] = {}

    if dcfg.exact_sha256:
        by_sha: dict[str, list[ImageRecord]] = defaultdict(list)
        for img in readable_imgs:
            sha = img.sha256
            if sha is None:
                try:
                    sha = compute_file_sha256(Path(img.absolute_path))
                    img.sha256 = sha
                except OSError:
                    continue
            by_sha[sha].append(img)

        for g_idx, (_, grp_members) in enumerate(sorted(by_sha.items())):
            if len(grp_members) < 2:
                continue
            for m in grp_members:
                exact_group_by_img[m.image_id] = g_idx
            exact_groups.append(
                _make_group_record(
                    method="sha256_exact",
                    threshold="sha256 == exact",
                    members=grp_members,
                    distances={m.image_id: 0 for m in grp_members},
                    split_status=split_status,
                )
            )
        exact_groups.sort(key=lambda g: (-g["member_count"], g["group_id"]))

    phash_groups: list[dict[str, Any]] = []
    dhash_groups: list[dict[str, Any]] = []
    if dcfg.perceptual_hash and len(readable_imgs) >= 2:
        ph_vals: list[np.uint64] = []
        dh_vals: list[np.uint64] = []
        valid_imgs: list[ImageRecord] = []
        for img in readable_imgs:
            res = _compute_perceptual_hashes(Path(img.absolute_path))
            if res is not None:
                valid_imgs.append(img)
                ph_vals.append(res[0])
                dh_vals.append(res[1])

        if len(valid_imgs) >= 2:
            ph_arr = np.asarray(ph_vals, dtype=np.uint64)
            dh_arr = np.asarray(dh_vals, dtype=np.uint64)
            phash_groups, w_ph = _find_hash_near_duplicate_groups(
                valid_imgs,
                ph_arr,
                max_distance=dcfg.phash_max_distance,
                method_name="phash",
                exact_group_by_img=exact_group_by_img,
                split_status=split_status,
            )
            dhash_groups, w_dh = _find_hash_near_duplicate_groups(
                valid_imgs,
                dh_arr,
                max_distance=dcfg.dhash_max_distance,
                method_name="dhash",
                exact_group_by_img=exact_group_by_img,
                split_status=split_status,
            )
            warnings.extend(w_ph + w_dh)

    burst_groups: list[dict[str, Any]] = []
    if dcfg.burst_grouping and len(dataset.images) >= 2:
        seq_buckets: dict[tuple[str, str], list[tuple[int, ImageRecord]]] = defaultdict(list)
        for img in dataset.images:
            parsed_key = _extract_burst_key(img)
            if parsed_key is not None:
                dir_sg, prefix, frame_num = parsed_key
                seq_buckets[(dir_sg, prefix)].append((frame_num, img))

        for (_, prefix), items in sorted(seq_buckets.items()):
            if len(items) < 2:
                continue
            items.sort(key=lambda pair: (pair[0], pair[1].relative_path))
            current_run: list[tuple[int, ImageRecord]] = [items[0]]
            for frame_num, img in items[1:]:
                prev_frame = current_run[-1][0]
                if 0 <= (frame_num - prev_frame) <= dcfg.burst_max_frame_gap:
                    current_run.append((frame_num, img))
                else:
                    if len(current_run) >= 2:
                        burst_groups.append(
                            _make_group_record(
                                method="burst_sequence",
                                threshold=f"frame_gap <= {dcfg.burst_max_frame_gap}",
                                members=[m for _, m in current_run],
                                distances={m.image_id: f - current_run[0][0] for f, m in current_run},
                                split_status=split_status,
                                extra={
                                    "sequence_prefix": prefix,
                                    "start_frame": current_run[0][0],
                                    "end_frame": current_run[-1][0],
                                },
                            )
                        )
                    current_run = [(frame_num, img)]
            if len(current_run) >= 2:
                burst_groups.append(
                    _make_group_record(
                        method="burst_sequence",
                        threshold=f"frame_gap <= {dcfg.burst_max_frame_gap}",
                        members=[m for _, m in current_run],
                        distances={m.image_id: f - current_run[0][0] for f, m in current_run},
                        split_status=split_status,
                        extra={
                            "sequence_prefix": prefix,
                            "start_frame": current_run[0][0],
                            "end_frame": current_run[-1][0],
                        },
                    )
                )
        burst_groups.sort(key=lambda g: (-g["member_count"], g["group_id"]))

    embedding_groups: list[dict[str, Any]] = []
    if dcfg.embedding_similarity and image_embeddings:
        emb_imgs = [img for img in readable_imgs if img.image_id in image_embeddings]
        if len(emb_imgs) >= 2:
            mat = np.vstack([image_embeddings[m.image_id] for m in emb_imgs]).astype(np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-12)
            mat = mat / norms
            uf = _UnionFind(len(emb_imgs))
            sims_cache: dict[tuple[int, int], float] = {}
            for i in range(len(emb_imgs) - 1):
                sims = mat[i + 1 :] @ mat[i]
                for hit_off in np.where(sims >= dcfg.embedding_min_cosine)[0]:
                    j = i + 1 + int(hit_off)
                    ei = exact_group_by_img.get(emb_imgs[i].image_id)
                    ej = exact_group_by_img.get(emb_imgs[j].image_id)
                    if ei is not None and ei == ej:
                        continue
                    uf.union(i, j)
                    sims_cache[(i, j)] = float(sims[hit_off])
            emb_clusters: dict[int, list[int]] = defaultdict(list)
            for idx in range(len(emb_imgs)):
                emb_clusters[uf.find(idx)].append(idx)
            for idxs in emb_clusters.values():
                if len(idxs) < 2:
                    continue
                members = [emb_imgs[k] for k in idxs]
                anchor_i = idxs[0]
                dists = {
                    emb_imgs[k].image_id: round(1.0 - float(mat[anchor_i] @ mat[k]), 4)
                    for k in idxs
                }
                embedding_groups.append(
                    _make_group_record(
                        method="embedding_cosine",
                        threshold=f"cosine >= {dcfg.embedding_min_cosine}",
                        members=members,
                        distances=dists,
                        split_status=split_status,
                    )
                )

    all_groups = exact_groups + phash_groups + dhash_groups + burst_groups + embedding_groups
    leakage_groups = [g for g in all_groups if g["crosses_splits"]]

    findings: list[FindingRecord] = []
    for grp in all_groups:
        anchor_member = grp["members"][0]
        method = grp["method"]
        sample_paths = [m["relative_path"] for m in grp["members"][:8]]

        if method == "sha256_exact":
            ftype = "exact_duplicate_group"
            sev = Severity.medium
            conf = 1.0
            info_cat = InfoCategory.measured_fact
            expl = (
                f"Exact SHA-256 duplicate group '{grp['group_id']}' contains {grp['member_count']} "
                f"identical image files (e.g., {', '.join(sample_paths[:3])})."
            )
            action = "Review whether identical copies are intentional across cameras/subsets."
        elif method in {"phash", "dhash", "embedding_cosine"}:
            ftype = "near_duplicate_group"
            sev = Severity.low
            conf = 0.80
            info_cat = InfoCategory.heuristic_review_candidate
            expl = (
                f"Perceptual near-duplicate group '{grp['group_id']}' ({method}, {grp['threshold']}) "
                f"clusters {grp['member_count']} visually similar images (e.g., {', '.join(sample_paths[:3])})."
            )
            action = "Inspect near-duplicate group; mark as legitimate if repeated views are intentional."
        else:
            ftype = "burst_frame_sequence"
            sev = Severity.info
            conf = 0.85
            info_cat = InfoCategory.statistical_observation
            expl = (
                f"Sequential frame burst '{grp['group_id']}' spans {grp['member_count']} consecutive "
                f"frames ({grp.get('start_frame')}..{grp.get('end_frame')}) in '{anchor_member['source_group']}'."
            )
            action = "Keep burst frames grouped together when planning train/val/test splits to avoid leakage."

        findings.append(
            FindingRecord(
                finding_id=make_finding_id(ftype, anchor_member["image_id"], None, None, None, detail_key=grp["group_id"]),
                category=FindingCategory.distribution if ftype == "burst_frame_sequence" else FindingCategory.visual,
                info_category=info_cat,
                type=ftype,
                severity=sev,
                confidence=conf,
                image_id=anchor_member["image_id"],
                image_path=anchor_member["relative_path"],
                evidence={
                    "method": method,
                    "threshold": grp["threshold"],
                    "group_id": grp["group_id"],
                    "member_count": grp["member_count"],
                    "sample_members": sample_paths,
                    "crosses_splits": grp["crosses_splits"],
                },
                explanation=expl,
                limitations="Visual/filename similarity does not prove images have identical labels or are redundant.",
                recommended_action=action,
            )
        )

        if grp["crosses_splits"]:
            if method == "sha256_exact":
                ltype = "exact_duplicate_split_leakage"
                lsev = Severity.critical
                lconf = 1.0
                linfo = InfoCategory.verified_structural_issue
            elif method == "burst_sequence":
                ltype = "burst_sequence_split_leakage"
                lsev = Severity.high
                lconf = 0.85
                linfo = InfoCategory.heuristic_review_candidate
            else:
                ltype = "near_duplicate_split_leakage"
                lsev = Severity.high
                lconf = 0.88
                linfo = InfoCategory.heuristic_review_candidate

            findings.append(
                FindingRecord(
                    finding_id=make_finding_id(ltype, anchor_member["image_id"], None, None, None, detail_key=grp["group_id"]),
                    category=FindingCategory.leakage,
                    info_category=linfo,
                    type=ltype,
                    severity=lsev,
                    confidence=lconf,
                    image_id=anchor_member["image_id"],
                    image_path=anchor_member["relative_path"],
                    evidence={
                        "method": method,
                        "threshold": grp["threshold"],
                        "group_id": grp["group_id"],
                        "splits_spanned": grp["splits_spanned"],
                        "member_count": grp["member_count"],
                        "sample_members": sample_paths,
                    },
                    explanation=(
                        f"Potential split leakage: group '{grp['group_id']}' ({method}) spans splits "
                        f"{', '.join(grp['splits_spanned'])} across {grp['member_count']} images."
                    ),
                    limitations="Review whether cross-split overlap represents true contamination.",
                    recommended_action="Keep all members of this group in a single split before training or evaluation.",
                )
            )

    summary = {
        "exact_duplicate_groups": len(exact_groups),
        "exact_duplicate_images": sum(g["member_count"] for g in exact_groups),
        "phash_near_duplicate_groups": len(phash_groups),
        "phash_near_duplicate_images": len({m["image_id"] for g in phash_groups for m in g["members"]}),
        "dhash_near_duplicate_groups": len(dhash_groups),
        "dhash_near_duplicate_images": len({m["image_id"] for g in dhash_groups for m in g["members"]}),
        "burst_sequence_groups": len(burst_groups),
        "burst_sequence_images": len({m["image_id"] for g in burst_groups for m in g["members"]}),
        "embedding_near_duplicate_groups": len(embedding_groups),
        "split_leakage_groups": len(leakage_groups),
        "thresholds": {
            "phash_max_distance": dcfg.phash_max_distance,
            "dhash_max_distance": dcfg.dhash_max_distance,
            "burst_max_frame_gap": dcfg.burst_max_frame_gap,
            "embedding_min_cosine": dcfg.embedding_min_cosine,
        },
        "warnings": warnings,
    }
    groups_payload = {
        "summary": summary,
        "groups": all_groups,
    }
    return summary, groups_payload, findings
