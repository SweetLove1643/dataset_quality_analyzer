"""Read-only dataset file discovery, Section 20 pairing, and split resolution."""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from diqp.config.models import SplitsConfig
from diqp.core.schemas import PairingSummary, SplitStatus

_SPLIT_SYNONYMS: dict[str, str] = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "test": "test",
    "testing": "test",
}

_CONTAINER_DIRS = {
    "images",
    "image",
    "imgs",
    "jpegimages",
    "annotations",
    "annotation",
    "annots",
    "labels",
    "label",
}


@dataclass(slots=True)
class DiscoveryResult:
    """Result of streaming read-only directory discovery."""

    dataset_root: Path
    images: list[str] = field(default_factory=list)
    xml_files: list[str] = field(default_factory=list)
    json_files: list[str] = field(default_factory=list)
    txt_files: list[str] = field(default_factory=list)
    yaml_files: list[str] = field(default_factory=list)
    other_files: list[str] = field(default_factory=list)
    directories: list[str] = field(default_factory=list)
    skipped_external_symlinks: list[str] = field(default_factory=list)
    skipped_symlinks: list[str] = field(default_factory=list)
    layout_type: str = "flat"


@dataclass(slots=True)
class MatchedPair:
    """Paired image and annotation relative paths."""

    image_rel: str
    annotation_rel: str
    pairing_kind: str


@dataclass(slots=True)
class AmbiguousPair:
    """Ambiguous image/annotation candidates sharing the same directory and stem."""

    directory: str
    stem: str
    image_candidates: list[str] = field(default_factory=list)
    annotation_candidates: list[str] = field(default_factory=list)
    reason: str = ""


@dataclass(slots=True)
class PairingResult:
    """Outcome of image/annotation pairing."""

    pairing_mode: str
    matched_pairs: list[MatchedPair] = field(default_factory=list)
    images_without_annotation: list[str] = field(default_factory=list)
    annotations_without_image: list[str] = field(default_factory=list)
    ambiguous_pairs: list[AmbiguousPair] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_summary(self, total_images: int, total_annotation_files: int) -> PairingSummary:
        """Convert to canonical PairingSummary schema."""
        return PairingSummary(
            pairing_mode=self.pairing_mode,
            total_images=total_images,
            total_annotation_files=total_annotation_files,
            matched_pairs=len(self.matched_pairs),
            images_without_annotation=len(self.images_without_annotation),
            annotations_without_image=len(self.annotations_without_image),
            ambiguous_pairs=len(self.ambiguous_pairs),
            unmatched_images=list(self.images_without_annotation),
            unmatched_annotations=list(self.annotations_without_image),
            ambiguous_details=[
                {
                    "directory": item.directory,
                    "stem": item.stem,
                    "image_candidates": item.image_candidates,
                    "annotation_candidates": item.annotation_candidates,
                    "reason": item.reason,
                }
                for item in self.ambiguous_pairs
            ],
        )


def _is_within_root(resolved_root: Path, candidate: Path) -> bool:
    root_norm = os.path.normcase(os.path.realpath(str(resolved_root)))
    cand_norm = os.path.normcase(os.path.realpath(str(candidate)))
    try:
        return os.path.commonpath([root_norm, cand_norm]) == root_norm
    except ValueError:
        return False


def _rel_posix(dataset_root: Path, target: Path) -> str:
    rel = os.path.relpath(str(target), str(dataset_root))
    return Path(rel).as_posix()


def discover_files(
    dataset_root: Path,
    image_extensions: Sequence[str],
    *,
    recursive: bool = True,
    follow_symlinks: bool = False,
) -> DiscoveryResult:
    """Discover files under `dataset_root` strictly read-only without loading image pixels."""
    resolved_root = Path(os.path.realpath(str(dataset_root)))
    if not resolved_root.exists() or not resolved_root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist or is not a directory: {dataset_root}")

    ext_set = {ext.lower() for ext in image_extensions}
    result = DiscoveryResult(dataset_root=resolved_root)

    has_root_files = False
    has_nested_files = False
    nested_dirs: set[str] = set()

    for current_dir, dirnames, filenames in os.walk(resolved_root, followlinks=follow_symlinks):
        cur_path = Path(current_dir)

        # Deterministic traversal order and symlink boundary enforcement.
        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            dpath = cur_path / dname
            rel_dir = _rel_posix(resolved_root, dpath)
            if dpath.is_symlink():
                target = Path(os.path.realpath(str(dpath)))
                if not _is_within_root(resolved_root, target):
                    result.skipped_external_symlinks.append(rel_dir)
                    continue
                if not follow_symlinks:
                    result.skipped_symlinks.append(rel_dir)
                    continue
            kept_dirs.append(dname)
            nested_dirs.add(rel_dir)

        if recursive:
            dirnames[:] = kept_dirs
        else:
            dirnames[:] = []

        rel_parent = "" if cur_path == resolved_root else _rel_posix(resolved_root, cur_path)

        for fname in sorted(filenames):
            fpath = cur_path / fname
            rel_file = fname if not rel_parent else f"{rel_parent}/{fname}"

            if fpath.is_symlink():
                target = Path(os.path.realpath(str(fpath)))
                if not _is_within_root(resolved_root, target):
                    result.skipped_external_symlinks.append(rel_file)
                    continue
                if not follow_symlinks:
                    result.skipped_symlinks.append(rel_file)
                    continue

            if rel_parent:
                has_nested_files = True
            else:
                has_root_files = True

            suffix = fpath.suffix.lower()
            if suffix in ext_set:
                result.images.append(rel_file)
            elif suffix == ".xml":
                result.xml_files.append(rel_file)
            elif suffix == ".json":
                result.json_files.append(rel_file)
            elif suffix == ".txt":
                result.txt_files.append(rel_file)
            elif suffix in (".yaml", ".yml"):
                result.yaml_files.append(rel_file)
            else:
                result.other_files.append(rel_file)

    result.directories = sorted(nested_dirs)
    if has_nested_files and has_root_files:
        result.layout_type = "mixed"
    elif has_nested_files:
        result.layout_type = "nested"
    else:
        result.layout_type = "flat"

    return result


def _split_dir_and_stem(rel_path: str, case_insensitive_stem: bool) -> tuple[str, str, str]:
    posix = Path(rel_path)
    parent = posix.parent.as_posix()
    if parent == ".":
        parent = ""
    stem = posix.stem
    norm_stem = stem.casefold() if case_insensitive_stem else stem
    return parent, norm_stem, posix.suffix.lower()


def _resolve_preferred_image(
    candidates: list[str],
    preferred_image_extensions: Sequence[str],
) -> tuple[str | None, list[str]]:
    if len(candidates) == 1:
        return candidates[0], []
    if not preferred_image_extensions:
        return None, []
    pref_rank = {ext.lower(): idx for idx, ext in enumerate(preferred_image_extensions)}
    ranked: list[tuple[int, str]] = []
    for cand in candidates:
        ext = Path(cand).suffix.lower()
        if ext in pref_rank:
            ranked.append((pref_rank[ext], cand))
    if not ranked:
        return None, []
    ranked.sort(key=lambda item: item[0])
    best_rank = ranked[0][0]
    best = [cand for r, cand in ranked if r == best_rank]
    if len(best) == 1:
        chosen = best[0]
        ignored = [c for c in candidates if c != chosen]
        return chosen, ignored
    return None, []


def pair_sibling_files(
    image_paths: Sequence[str],
    annotation_paths: Sequence[str],
    *,
    case_insensitive_stem: bool = False,
    preferred_image_extensions: Sequence[str] = (),
) -> PairingResult:
    """Pair images and annotation files per directory independently (Section 20.2)."""
    img_buckets: dict[tuple[str, str], list[str]] = {}
    ann_buckets: dict[tuple[str, str], list[str]] = {}

    for img in sorted(image_paths):
        parent, norm_stem, _ = _split_dir_and_stem(img, case_insensitive_stem)
        img_buckets.setdefault((parent, norm_stem), []).append(img)

    for ann in sorted(annotation_paths):
        parent, norm_stem, _ = _split_dir_and_stem(ann, case_insensitive_stem)
        ann_buckets.setdefault((parent, norm_stem), []).append(ann)

    result = PairingResult(pairing_mode="sibling")
    all_keys = sorted(set(img_buckets.keys()) | set(ann_buckets.keys()))

    for key in all_keys:
        parent, norm_stem = key
        imgs = img_buckets.get(key, [])
        anns = ann_buckets.get(key, [])

        if imgs and anns:
            chosen_img = imgs[0] if len(imgs) == 1 else None
            if len(imgs) > 1:
                chosen_img, ignored_imgs = _resolve_preferred_image(imgs, preferred_image_extensions)
                if chosen_img is not None:
                    result.notes.append(
                        f"Resolved multi-extension image collision in '{parent or '.'}' for stem "
                        f"'{norm_stem}' using preferred_image_extensions: chose {chosen_img}, "
                        f"left {ignored_imgs} unmatched."
                    )
                    for extra in ignored_imgs:
                        result.images_without_annotation.append(extra)
                else:
                    result.ambiguous_pairs.append(
                        AmbiguousPair(
                            directory=parent or ".",
                            stem=norm_stem,
                            image_candidates=imgs,
                            annotation_candidates=anns,
                            reason="Multiple image files share the same directory and stem.",
                        )
                    )
                    continue

            if len(anns) > 1:
                result.ambiguous_pairs.append(
                    AmbiguousPair(
                        directory=parent or ".",
                        stem=norm_stem,
                        image_candidates=imgs,
                        annotation_candidates=anns,
                        reason="Multiple annotation files share the same directory and stem.",
                    )
                )
                continue

            assert chosen_img is not None
            result.matched_pairs.append(
                MatchedPair(
                    image_rel=chosen_img,
                    annotation_rel=anns[0],
                    pairing_kind="sibling",
                )
            )
        elif imgs and not anns:
            if len(imgs) > 1:
                # Multiple images with same stem and no annotation are still individually unannotated.
                result.images_without_annotation.extend(imgs)
            else:
                result.images_without_annotation.extend(imgs)
        elif anns and not imgs:
            result.annotations_without_image.extend(anns)

    return result


def _strip_mirrored_prefix(
    rel_path: str,
    prefixes: Sequence[str],
) -> tuple[str, str] | None:
    parts = Path(rel_path).parts
    if len(parts) < 2:
        return None
    lowered_prefixes = {p.lower() for p in prefixes}
    if parts[0].lower() in lowered_prefixes:
        return parts[0], Path(*parts[1:]).as_posix()
    # Also allow `<split>/<container>/...` or `<group>/<container>/...` when second component matches.
    if len(parts) >= 3 and parts[1].lower() in lowered_prefixes:
        subpath = Path(parts[0], *parts[2:]).as_posix()
        return parts[1], subpath
    return None


def pair_mirrored_directories(
    image_paths: Sequence[str],
    annotation_paths: Sequence[str],
    *,
    image_containers: Sequence[str] = ("images", "JPEGImages", "imgs"),
    annotation_containers: Sequence[str] = ("annotations", "Annotations", "labels"),
    case_insensitive_stem: bool = False,
    preferred_image_extensions: Sequence[str] = (),
) -> PairingResult:
    """Pair mirrored container directories (e.g., images/cam1/a.jpg <-> annotations/cam1/a.xml)."""
    img_buckets: dict[tuple[str, str], list[str]] = {}
    ann_buckets: dict[tuple[str, str], list[str]] = {}
    unmapped_images: list[str] = []
    unmapped_anns: list[str] = []

    for img in sorted(image_paths):
        stripped = _strip_mirrored_prefix(img, image_containers)
        if stripped is None:
            unmapped_images.append(img)
            continue
        _, subpath = stripped
        parent, norm_stem, _ = _split_dir_and_stem(subpath, case_insensitive_stem)
        img_buckets.setdefault((parent, norm_stem), []).append(img)

    for ann in sorted(annotation_paths):
        stripped = _strip_mirrored_prefix(ann, annotation_containers)
        if stripped is None:
            unmapped_anns.append(ann)
            continue
        _, subpath = stripped
        parent, norm_stem, _ = _split_dir_and_stem(subpath, case_insensitive_stem)
        ann_buckets.setdefault((parent, norm_stem), []).append(ann)

    result = PairingResult(pairing_mode="mirrored")
    all_keys = sorted(set(img_buckets.keys()) | set(ann_buckets.keys()))

    for key in all_keys:
        parent, norm_stem = key
        imgs = img_buckets.get(key, [])
        anns = ann_buckets.get(key, [])
        if imgs and anns:
            chosen_img = imgs[0] if len(imgs) == 1 else None
            if len(imgs) > 1:
                chosen_img, ignored_imgs = _resolve_preferred_image(imgs, preferred_image_extensions)
                if chosen_img is not None:
                    result.images_without_annotation.extend(ignored_imgs)
                else:
                    result.ambiguous_pairs.append(
                        AmbiguousPair(
                            directory=parent or ".",
                            stem=norm_stem,
                            image_candidates=imgs,
                            annotation_candidates=anns,
                            reason="Multiple image files map to the same mirrored annotation stem.",
                        )
                    )
                    continue
            if len(anns) > 1:
                result.ambiguous_pairs.append(
                    AmbiguousPair(
                        directory=parent or ".",
                        stem=norm_stem,
                        image_candidates=imgs,
                        annotation_candidates=anns,
                        reason="Multiple annotation files map to the same mirrored image stem.",
                    )
                )
                continue
            assert chosen_img is not None
            result.matched_pairs.append(
                MatchedPair(
                    image_rel=chosen_img,
                    annotation_rel=anns[0],
                    pairing_kind="mirrored",
                )
            )
        elif imgs:
            result.images_without_annotation.extend(imgs)
        elif anns:
            result.annotations_without_image.extend(anns)

    result.images_without_annotation.extend(unmapped_images)
    result.annotations_without_image.extend(unmapped_anns)
    result.images_without_annotation.sort()
    result.annotations_without_image.sort()
    return result


def pair_images_and_annotations(
    image_paths: Sequence[str],
    annotation_paths: Sequence[str],
    *,
    pairing_mode: str = "auto",
    case_insensitive_stem: bool = False,
    preferred_image_extensions: Sequence[str] = (),
    image_containers: Sequence[str] = ("images", "JPEGImages", "imgs"),
    annotation_containers: Sequence[str] = ("annotations", "Annotations", "labels"),
) -> PairingResult:
    """Pair images and annotation files honoring Section 20 sibling default and mirrored fallback."""
    if pairing_mode == "sibling":
        return pair_sibling_files(
            image_paths,
            annotation_paths,
            case_insensitive_stem=case_insensitive_stem,
            preferred_image_extensions=preferred_image_extensions,
        )
    if pairing_mode == "mirrored":
        return pair_mirrored_directories(
            image_paths,
            annotation_paths,
            image_containers=image_containers,
            annotation_containers=annotation_containers,
            case_insensitive_stem=case_insensitive_stem,
            preferred_image_extensions=preferred_image_extensions,
        )

    sibling_res = pair_sibling_files(
        image_paths,
        annotation_paths,
        case_insensitive_stem=case_insensitive_stem,
        preferred_image_extensions=preferred_image_extensions,
    )
    if sibling_res.matched_pairs or sibling_res.ambiguous_pairs:
        return sibling_res

    mirrored_res = pair_mirrored_directories(
        image_paths,
        annotation_paths,
        image_containers=image_containers,
        annotation_containers=annotation_containers,
        case_insensitive_stem=case_insensitive_stem,
        preferred_image_extensions=preferred_image_extensions,
    )
    if mirrored_res.matched_pairs or mirrored_res.ambiguous_pairs:
        return mirrored_res

    return sibling_res


def _match_split_prefix(rel_path: str, patterns: str | Sequence[str] | None) -> bool:
    if not patterns:
        return False
    pattern_list = [patterns] if isinstance(patterns, str) else list(patterns)
    norm_path = rel_path.strip("/").lower()
    parts = [p.lower() for p in Path(rel_path).parts[:-1]]
    for pat in pattern_list:
        cleaned = pat.strip("/").replace("\\", "/").lower()
        if not cleaned:
            continue
        if "/" in cleaned:
            if norm_path.startswith(f"{cleaned}/"):
                return True
        elif cleaned in parts:
            return True
    return False


def resolve_splits_for_paths(
    relative_paths: Iterable[str],
    splits_config: SplitsConfig,
    metadata_splits: dict[str, str] | None = None,
) -> tuple[SplitStatus, dict[str, tuple[str | None, str]], list[str]]:
    """Resolve optional logical splits without inventing splits for unsplit datasets (Section 17)."""
    paths = list(relative_paths)
    assignments: dict[str, tuple[str | None, str]] = {p: (None, "none") for p in paths}
    warnings: list[str] = []

    excluded = {s.strip().lower() for s in splits_config.source_folders_not_splits if s.strip()}

    if splits_config.mode in {"none", "simulate_proposal"}:
        split_like_dirs: set[str] = set()
        for p in paths:
            for seg in Path(p).parts[:-1]:
                low = seg.lower()
                if low in _SPLIT_SYNONYMS and low not in excluded:
                    split_like_dirs.add(seg)
        if split_like_dirs:
            warnings.append(
                "Detected folder names matching split conventions "
                f"({', '.join(sorted(split_like_dirs))}), but splits.mode is 'none'; "
                "analyzing all images as one unsplit pool."
            )
        return SplitStatus.not_provided, assignments, warnings

    # mode == "use_existing"
    explicit_configured = any([splits_config.train, splits_config.val, splits_config.test])
    resolved_any = False
    unassigned_count = 0
    conflicts: list[str] = []

    for p in paths:
        matched: list[tuple[str, str]] = []
        if explicit_configured:
            if _match_split_prefix(p, splits_config.train):
                matched.append(("train", "config"))
            if _match_split_prefix(p, splits_config.val):
                matched.append(("val", "config"))
            if _match_split_prefix(p, splits_config.test):
                matched.append(("test", "config"))

        if not matched and metadata_splits:
            stem = Path(p).stem
            if p in metadata_splits:
                matched.append((metadata_splits[p], "metadata"))
            elif stem in metadata_splits:
                matched.append((metadata_splits[stem], "metadata"))

        if not matched and splits_config.infer_from_directory_names:
            dir_matches: list[str] = []
            for seg in Path(p).parts[:-1]:
                low = seg.lower()
                if low in excluded:
                    continue
                if low in _SPLIT_SYNONYMS:
                    canon = _SPLIT_SYNONYMS[low]
                    if canon not in dir_matches:
                        dir_matches.append(canon)
            if len(dir_matches) == 1:
                matched.append((dir_matches[0], "directory_heuristic"))
            elif len(dir_matches) > 1:
                conflicts.append(f"{p}: multiple split segments {dir_matches}")

        unique_splits = {m[0] for m in matched}
        if len(unique_splits) == 1 and matched:
            assignments[p] = matched[0]
            resolved_any = True
        elif len(unique_splits) > 1:
            conflicts.append(f"{p}: conflicting split assignments {sorted(unique_splits)}")
        else:
            unassigned_count += 1

    if conflicts:
        warnings.append(
            f"Split mapping is ambiguous ({len(conflicts)} conflicts, e.g. {conflicts[0]}). "
            "Split-specific reports are disabled."
        )
        return SplitStatus.ambiguous, {p: (None, "none") for p in paths}, warnings

    if not resolved_any:
        warnings.append(
            "splits.mode='use_existing' was requested, but no split metadata or matching "
            "split directories were found. Treating dataset as unsplit."
        )
        return SplitStatus.not_provided, {p: (None, "none") for p in paths}, warnings

    if unassigned_count > 0:
        warnings.append(
            f"Split mapping is partial/ambiguous: {unassigned_count} of {len(paths)} images "
            "have no assigned split. Split-specific reports are disabled."
        )
        return SplitStatus.ambiguous, {p: (None, "none") for p in paths}, warnings

    return SplitStatus.present, assignments, warnings


def compute_source_group(relative_path: str, split_value: str | None = None) -> str:
    """Derive source_group from relative directory without confusing containers/splits."""
    parts = list(Path(relative_path).parts[:-1])
    if not parts:
        return "root"

    filtered: list[str] = []
    for idx, seg in enumerate(parts):
        low = seg.lower()
        if idx == 0 and low in _CONTAINER_DIRS:
            continue
        if split_value is not None and _SPLIT_SYNONYMS.get(low) == split_value:
            continue
        if filtered and low in _CONTAINER_DIRS:
            continue
        filtered.append(seg)

    if not filtered:
        return parts[0]
    return filtered[0]
