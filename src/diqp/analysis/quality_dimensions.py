"""Independent quality dimensions and Section 21.6 non-destructive recommendations."""

from __future__ import annotations

from collections import Counter
from typing import Any

from diqp.core.schemas import (
    AnnotationType,
    CanonicalDataset,
    FindingRecord,
    InfoCategory,
    QualityDimension,
    RecommendationItem,
    Severity,
)


def build_quality_dimensions(
    dataset: CanonicalDataset,
    findings: list[FindingRecord],
    statistics: dict[str, Any],
    *,
    duplicates_summary: dict[str, Any] | None = None,
    geometry_summary: dict[str, Any] | None = None,
    segmentation_summary: dict[str, Any] | None = None,
    embeddings_summary: dict[str, Any] | None = None,
    clustering_summary: dict[str, Any] | None = None,
    cross_class_summary: dict[str, Any] | None = None,
    coverage_summary: dict[str, Any] | None = None,
    domain_summary: dict[str, Any] | None = None,
    policy_summary: dict[str, Any] | None = None,
    model_audit_summary: dict[str, Any] | None = None,
) -> list[QualityDimension]:
    """Produce independent quality dimensions without collapsing into one opaque score."""
    totals = statistics.get("totals", {})
    total_images = int(totals.get("total_images", len(dataset.images)))
    readable_images = int(totals.get("readable_images", 0))
    total_objects = int(totals.get("total_objects", 0))

    verified_issues = [
        f for f in findings if f.info_category == InfoCategory.verified_structural_issue
    ]
    structural_issues = [f for f in verified_issues if f.category.value == "structural"]
    geometry_verified = [f for f in verified_issues if f.category.value == "annotation"]

    images_with_structural_err = {
        f.image_id
        for f in structural_issues
        if f.image_id is not None and f.severity in {Severity.critical, Severity.high}
    }
    valid_structural_imgs = max(total_images - len(images_with_structural_err), 0)
    struct_ratio = round(valid_structural_imgs / total_images, 4) if total_images > 0 else None

    objects_with_geom_err = {f.object_id for f in geometry_verified if f.object_id is not None}
    valid_geom_objs = max(total_objects - len(objects_with_geom_err), 0)
    geom_ratio = round(valid_geom_objs / total_objects, 4) if total_objects > 0 else None

    geom_cand_counts = (geometry_summary or {}).get("candidate_counts", {})
    geom_heuristics_total = sum(int(v) for v in geom_cand_counts.values())
    geom_clipped = int((geometry_summary or {}).get("total_border_clipped", 0))

    seg_objs = [
        obj
        for img in dataset.images
        for obj in img.annotations
        if obj.annotation_type in {AnnotationType.polygon, AnnotationType.mask}
    ]
    seg_err_types = {
        "polygon_too_few_points",
        "polygon_zero_area",
        "polygon_self_intersection",
        "polygon_out_of_bounds",
        "empty_mask",
        "mask_box_mismatch_candidate",
    }
    seg_err_ids = {f.object_id for f in findings if f.type in seg_err_types and f.object_id is not None}
    seg_cand_counts = (segmentation_summary or {}).get("candidate_counts", {})

    if duplicates_summary is not None:
        exact_g = int(duplicates_summary.get("exact_duplicate_groups", 0))
        ph_g = int(duplicates_summary.get("phash_near_duplicate_groups", 0))
        dh_g = int(duplicates_summary.get("dhash_near_duplicate_groups", 0))
        burst_g = int(duplicates_summary.get("burst_sequence_groups", 0))
        leak_g = int(duplicates_summary.get("split_leakage_groups", 0))
        dup_status: Any = "assessed"
        dup_label = (
            f"{exact_g} exact group(s), {ph_g + dh_g} perceptual near-dup group(s), "
            f"{burst_g} burst sequence(s), {leak_g} split leakage group(s)"
        )
        dup_summary_text = (
            f"SHA-256 exact groups: {exact_g}; pHash/dHash near-duplicate groups: {ph_g}/{dh_g}; "
            f"sequential bursts: {burst_g}; cross-split leakage groups: {leak_g}."
        )
        dup_indicators = [
            {"name": "exact_duplicate_groups", "value": exact_g},
            {"name": "phash_near_duplicate_groups", "value": ph_g},
            {"name": "dhash_near_duplicate_groups", "value": dh_g},
            {"name": "burst_sequence_groups", "value": burst_g},
            {"name": "split_leakage_groups", "value": leak_g},
        ]
        dup_conf = "sha256_plus_perceptual"
        dup_lim = "Perceptual hashes and burst prefixes detect visual/sequence similarity, not whether annotations differ."
    else:
        dup_status = "not_run"
        dup_label = "Not run in current mode"
        dup_summary_text = "Duplicate and leakage detection was skipped in this run."
        dup_indicators = []
        dup_conf = "not_assessed"
        dup_lim = "Module C was not enabled."

    vis_status: Any = "not_run"
    vis_label = "Not run in current mode"
    vis_summary = "Visual embeddings and clustering were skipped in this run."
    vis_indicators: list[dict[str, Any]] = []
    vis_conf = "not_assessed"
    vis_lim = "Module D/E/F were not enabled."
    if embeddings_summary is not None:
        enc_info = embeddings_summary.get("encoder", {})
        enc_name = enc_info.get("name", "unknown")
        cc = (clustering_summary or {}).get("candidate_counts", {})
        isolated_cnt = int(cc.get("isolated_object_candidate", 0))
        subgrp_cnt = int(cc.get("small_visual_subgroup", 0))
        cross_cnt = int((cross_class_summary or {}).get("possible_class_inconsistency_candidates", 0))
        vis_status = "assessed"
        vis_label = (
            f"Encoder '{enc_name}': {isolated_cnt} outlier(s), {subgrp_cnt} small subgroup(s), "
            f"{cross_cnt} cross-class candidate(s)"
        )
        vis_summary = (
            f"Embedded {embeddings_summary.get('images_embedded', 0)} image(s) and "
            f"{embeddings_summary.get('objects_embedded', 0)} object/context crop(s) via '{enc_name}' "
            f"(cache hits={embeddings_summary.get('cache_hits', 0)})."
        )
        vis_indicators = [
            {"name": "encoder", "value": enc_name},
            {"name": "objects_embedded", "value": embeddings_summary.get("objects_embedded", 0)},
            {"name": "isolated_object_candidates", "value": isolated_cnt},
            {"name": "small_visual_subgroups", "value": subgrp_cnt},
            {"name": "cross_class_inconsistency_candidates", "value": cross_cnt},
        ]
        vis_conf = "embedding_knn_heuristic"
        vis_lim = (
            "Embeddings reflect visual similarity under the selected encoder, not semantic proof. "
            "Candidates may be valid rare poses, lighting, or camera conditions."
        )

    dimensions: list[QualityDimension] = [
        QualityDimension(
            dimension_id="structural_integrity",
            title="1. Structural Integrity",
            status="assessed",
            label=(
                "No critical/high structural errors"
                if not images_with_structural_err and not structural_issues
                else f"{len(structural_issues)} verified structural issue(s) detected"
            ),
            summary=(
                f"{readable_images}/{total_images} images decoded cleanly; "
                f"{len(structural_issues)} verified structural issue(s) across pairing, files, and schemas."
            ),
            indicators=[
                {"name": "readable_images", "value": readable_images, "denominator": total_images},
                {"name": "verified_structural_issues", "value": len(structural_issues)},
                {"name": "orphan_annotations", "value": dataset.manifest.pairing.annotations_without_image},
                {"name": "images_without_annotation", "value": dataset.manifest.pairing.images_without_annotation},
            ],
            numerator=valid_structural_imgs,
            denominator=total_images,
            ratio=struct_ratio,
            threshold_note="Deterministic file/schema checks; images without annotations are informational.",
            confidence="deterministic",
            limitations="Does not evaluate semantic correctness of labels.",
        ),
        QualityDimension(
            dimension_id="annotation_geometry_integrity",
            title="2. Annotation Geometry Integrity",
            status="assessed" if total_objects > 0 else "not_applicable",
            label=(
                "No objects present"
                if total_objects == 0
                else (
                    f"{valid_geom_objs}/{total_objects} deterministic valid; "
                    f"{geom_heuristics_total} heuristic geometry candidate(s)"
                    if geometry_summary is not None
                    else f"{valid_geom_objs}/{total_objects} deterministic valid"
                )
            ),
            summary=(
                f"{valid_geom_objs}/{total_objects} objects passed bounds/finite/positive checks. "
                + (
                    f"Module G flagged {geom_heuristics_total} heuristic candidate(s) "
                    f"(overlaps, nesting, tiny/huge, extreme AR) and {geom_clipped} border-clipped box(es)."
                    if geometry_summary is not None
                    else ""
                )
            ),
            indicators=[
                {"name": "valid_geometry_objects", "value": valid_geom_objs, "denominator": total_objects},
                {"name": "verified_geometry_issues", "value": len(geometry_verified)},
                {"name": "heuristic_geometry_candidates", "value": geom_heuristics_total},
                {"name": "border_clipped_boxes", "value": geom_clipped},
            ],
            numerator=valid_geom_objs if total_objects > 0 else None,
            denominator=total_objects if total_objects > 0 else None,
            ratio=geom_ratio,
            threshold_note="Uses robust median/MAD statistics for aspect ratio and configurable IoU thresholds.",
            confidence="deterministic_plus_robust_heuristic",
            limitations="Extreme aspect ratios or crowded overlaps can be valid depending on scene and class.",
        ),
        QualityDimension(
            dimension_id="class_and_source_coverage",
            title="3. Class & Source Coverage",
            status="assessed",
            label=(
                f"{totals.get('num_classes', 0)} class(es), {totals.get('num_source_groups', 0)} source group(s)"
                + (
                    f"; {len(coverage_summary.get('missing_combinations', []))} missing coverage slice(s)"
                    if coverage_summary is not None
                    else ""
                )
            ),
            summary=(
                f"Observed {total_objects} objects across {totals.get('num_classes', 0)} classes and "
                f"{totals.get('num_source_groups', 0)} source groups."
                + (
                    f" Max/min class object ratio: {totals['class_imbalance_ratio']}x."
                    if totals.get("class_imbalance_ratio") is not None
                    else ""
                )
                + (
                    f" Confounded classes: {len((domain_summary or {}).get('class_source_confounding', []))}; "
                    f"policy variance findings: {(policy_summary or {}).get('candidate_findings_count', 0)}."
                    if (domain_summary is not None or policy_summary is not None)
                    else ""
                )
            ),
            indicators=[
                {"name": "num_classes", "value": totals.get("num_classes", 0)},
                {"name": "num_source_groups", "value": totals.get("num_source_groups", 0)},
                {"name": "class_imbalance_ratio", "value": totals.get("class_imbalance_ratio")},
                {"name": "missing_coverage_slices", "value": len((coverage_summary or {}).get("missing_combinations", []))},
                {"name": "class_source_confounding", "value": len((domain_summary or {}).get("class_source_confounding", []))},
            ],
            confidence="measured_metadata_and_visual_proxies",
            limitations="Visual brightness/blur proxies are pixel estimates unless confirmed by external metadata CSV.",
        ),
        QualityDimension(
            dimension_id="redundancy_and_leakage",
            title="4. Redundancy & Split Leakage",
            status=dup_status,
            label=dup_label,
            summary=dup_summary_text,
            indicators=dup_indicators,
            confidence=dup_conf,
            limitations=dup_lim,
        ),
        QualityDimension(
            dimension_id="segmentation_integrity",
            title="5. Segmentation Integrity",
            status="assessed" if seg_objs else "not_applicable",
            label=(
                "Not applicable (no polygon or mask annotations)"
                if not seg_objs
                else f"{len(seg_objs) - len(seg_err_ids)}/{len(seg_objs)} polygon/mask instances valid; "
                f"{sum(int(v) for v in seg_cand_counts.values())} heuristic candidate(s)"
            ),
            summary=(
                "No polygon or mask annotations in dataset (detection bounding boxes only)."
                if not seg_objs
                else f"Checked {len(seg_objs)} polygon/mask instances for topology, compactness, simplification sensitivity, and mask overlaps."
            ),
            numerator=(len(seg_objs) - len(seg_err_ids)) if seg_objs else None,
            denominator=len(seg_objs) if seg_objs else None,
            ratio=round((len(seg_objs) - len(seg_err_ids)) / len(seg_objs), 4) if seg_objs else None,
            confidence="deterministic_plus_heuristic",
            limitations="Thin shapes or occluded multi-part polygons can be legitimate.",
        ),
        QualityDimension(
            dimension_id="visual_consistency",
            title="6. Visual Consistency Candidates",
            status=vis_status,
            label=vis_label,
            summary=vis_summary,
            indicators=vis_indicators,
            confidence=vis_conf,
            limitations=vis_lim,
        ),
        QualityDimension(
            dimension_id="model_agreement",
            title="7. Model Agreement (Optional)",
            status="assessed" if model_audit_summary is not None else "not_supplied",
            label=(
                f"TP={model_audit_summary['counts'].get('matched_tp', 0)}, "
                f"FN-missing={model_audit_summary['counts'].get('model_missing_object_candidate', 0)}, "
                f"FP-extra={model_audit_summary['counts'].get('model_extra_annotation_candidate', 0)}, "
                f"wrong-class={model_audit_summary['counts'].get('model_wrong_class_candidate', 0)}"
                if model_audit_summary is not None
                else "No model predictions supplied"
            ),
            summary=(
                f"Compared GT annotations against predictions from "
                f"'{model_audit_summary['model'].get('model_name', 'model')}' "
                f"(conf>={model_audit_summary['thresholds']['conf_threshold']}, "
                f"IoU>={model_audit_summary['thresholds']['iou_threshold']})."
                if model_audit_summary is not None
                else "Model-assisted prediction audit runs when existing predictions are supplied via 'diqp audit-predictions' or --predictions."
            ),
            indicators=(
                [
                    {"name": "matched_tp", "value": model_audit_summary["counts"].get("matched_tp", 0)},
                    {"name": "missing_object_candidates", "value": model_audit_summary["counts"].get("model_missing_object_candidate", 0)},
                    {"name": "extra_annotation_candidates", "value": model_audit_summary["counts"].get("model_extra_annotation_candidate", 0)},
                    {"name": "wrong_class_candidates", "value": model_audit_summary["counts"].get("model_wrong_class_candidate", 0)},
                ]
                if model_audit_summary is not None
                else []
            ),
            confidence="model_disagreement_signal" if model_audit_summary is not None else "not_assessed",
            limitations="Model disagreement is a review signal, not ground truth.",
        ),
    ]
    return dimensions


def build_recommendations(
    dataset: CanonicalDataset,
    findings: list[FindingRecord],
    statistics: dict[str, Any],
    *,
    duplicates_summary: dict[str, Any] | None = None,
    geometry_summary: dict[str, Any] | None = None,
    segmentation_summary: dict[str, Any] | None = None,
    embeddings_summary: dict[str, Any] | None = None,
    clustering_summary: dict[str, Any] | None = None,
    cross_class_summary: dict[str, Any] | None = None,
    coverage_summary: dict[str, Any] | None = None,
    domain_summary: dict[str, Any] | None = None,
    policy_summary: dict[str, Any] | None = None,
    model_audit_summary: dict[str, Any] | None = None,
) -> list[RecommendationItem]:
    """Generate transparent Section 21.6 recommendations based solely on observed evidence."""
    recs: list[RecommendationItem] = []
    type_counts = Counter(f.type for f in findings)
    totals = statistics.get("totals", {})

    corrupt_cnt = type_counts.get("corrupt_image", 0) + type_counts.get("missing_image", 0)
    if corrupt_cnt > 0:
        recs.append(
            RecommendationItem(
                title="Inspect unreadable or missing image files",
                observation=f"{corrupt_cnt} image file(s) failed strict pixel decoding or were missing.",
                evidence=[
                    f"corrupt_image findings: {type_counts.get('corrupt_image', 0)}",
                    f"missing_image findings: {type_counts.get('missing_image', 0)}",
                    "Verified with Pillow strict decoding (LOAD_TRUNCATED_IMAGES = False).",
                ],
                interpretation="Truncated or corrupt images can raise data-loader exceptions or silently degrade training batches.",
                suggested_human_action="Open the flagged image paths listed in the Integrity & Findings tab and re-export or verify source storage.",
            )
        )

    orphan_cnt = type_counts.get("annotation_without_image", 0)
    amb_cnt = type_counts.get("ambiguous_pair", 0)
    if orphan_cnt > 0 or amb_cnt > 0:
        recs.append(
            RecommendationItem(
                title="Resolve unmatched annotation files or ambiguous stem pairs",
                observation=f"Found {orphan_cnt} annotation file(s) without paired images and {amb_cnt} ambiguous stem collision(s).",
                evidence=[
                    f"Pairing mode used: {dataset.manifest.pairing.pairing_mode}",
                    f"annotations_without_image: {orphan_cnt}",
                    f"ambiguous_pairs: {amb_cnt}",
                ],
                interpretation="Orphan annotations indicate an incomplete export or moved image files; ambiguous stems occur when multiple extensions share one basename in a directory.",
                suggested_human_action="Verify whether missing images exist elsewhere or configure `input.preferred_image_extensions` in diqp.yaml.",
            )
        )

    if duplicates_summary is not None:
        leak_g = int(duplicates_summary.get("split_leakage_groups", 0))
        exact_g = int(duplicates_summary.get("exact_duplicate_groups", 0))
        near_g = int(duplicates_summary.get("phash_near_duplicate_groups", 0)) + int(
            duplicates_summary.get("dhash_near_duplicate_groups", 0)
        )
        burst_g = int(duplicates_summary.get("burst_sequence_groups", 0))
        if leak_g > 0:
            recs.append(
                RecommendationItem(
                    title="Address potential split leakage across train/val/test",
                    observation=f"{leak_g} duplicate, near-duplicate, or burst sequence group(s) span multiple splits.",
                    evidence=[
                        f"split_leakage_groups: {leak_g}",
                        f"exact_duplicate_groups: {exact_g}, near_duplicate_groups: {near_g}, burst_groups: {burst_g}",
                    ],
                    interpretation="Similar or identical scenes across train and validation/test splits inflate evaluation metrics.",
                    suggested_human_action="Use `diqp plan-splits --strategy group_stratified` to simulate a group-aware split without modifying source data.",
                )
            )
        elif exact_g > 0 or near_g > 0 or burst_g > 0:
            recs.append(
                RecommendationItem(
                    title="Keep duplicate and burst-frame groups together when splitting",
                    observation=(
                        f"Detected {exact_g} exact duplicate group(s), {near_g} perceptual near-duplicate group(s), "
                        f"and {burst_g} sequential burst group(s)."
                    ),
                    evidence=[
                        f"exact_duplicate_images: {duplicates_summary.get('exact_duplicate_images', 0)}",
                        f"burst_sequence_images: {duplicates_summary.get('burst_sequence_images', 0)}",
                    ],
                    interpretation="Sequential CCTV/video frames and near-duplicates are correlated; naive random image splitting would cause leakage.",
                    suggested_human_action="Inspect `duplicate_groups.json` and run `diqp plan-splits --strategy group_stratified` before creating training splits.",
                )
            )

    if geometry_summary is not None:
        cand = geometry_summary.get("candidate_counts", {})
        overlap_cnt = cand.get("unexpected_box_overlap", 0) + cand.get("duplicate_or_nested_box_candidate", 0)
        tiny_cnt = cand.get("tiny_object_candidate", 0)
        if overlap_cnt > 0 or tiny_cnt > 0:
            recs.append(
                RecommendationItem(
                    title="Review overlapping, nested, or tiny bounding-box candidates",
                    observation=f"Module G flagged {overlap_cnt} same-class overlap/nesting candidate(s) and {tiny_cnt} tiny box candidate(s).",
                    evidence=[
                        f"unexpected_box_overlap: {cand.get('unexpected_box_overlap', 0)}",
                        f"duplicate_or_nested_box_candidate: {cand.get('duplicate_or_nested_box_candidate', 0)}",
                        f"tiny_object_candidate: {tiny_cnt}",
                    ],
                    interpretation="High same-class overlaps may reflect double-labeled objects or dense crowds; tiny boxes may be distant valid targets or noise.",
                    suggested_human_action="Filter the Integrity & Findings table by `unexpected_box_overlap` or `tiny_object_candidate` to spot-check representative crops.",
                )
            )

    if segmentation_summary and segmentation_summary.get("applicable"):
        scand = segmentation_summary.get("candidate_counts", {})
        seg_total_cands = sum(int(v) for v in scand.values())
        if seg_total_cands > 0:
            recs.append(
                RecommendationItem(
                    title="Inspect segmentation mask topology and overlap candidates",
                    observation=f"Module H detected {seg_total_cands} segmentation quality candidate(s) across {segmentation_summary.get('total_instances', 0)} instance(s).",
                    evidence=[f"{k}: {v}" for k, v in sorted(scand.items())],
                    interpretation="Fragmented, thin, or overlapping masks can indicate occlusion splits or boundary inaccuracies.",
                    suggested_human_action="Review generated boundary overlays in `overlays/` and filter findings by segmentation types.",
                )
            )

    unannotated = type_counts.get("image_without_annotation", 0) + type_counts.get("annotation_without_objects", 0)
    if unannotated > 0:
        recs.append(
            RecommendationItem(
                title="Confirm whether empty/unannotated images are intentional negative samples",
                observation=f"{unannotated} of {totals.get('total_images', 0)} image(s) have zero annotated objects.",
                evidence=[
                    f"image_without_annotation: {type_counts.get('image_without_annotation', 0)}",
                    f"annotation_without_objects: {type_counts.get('annotation_without_objects', 0)}",
                ],
                interpretation="Images with zero objects may be intentional background/negative examples or missed annotations.",
                suggested_human_action="Spot-check these images to verify they legitimately contain no target objects.",
            )
        )

    if clustering_summary and clustering_summary.get("applicable"):
        cc = clustering_summary.get("candidate_counts", {})
        iso_cnt = int(cc.get("isolated_object_candidate", 0))
        sub_cnt = int(cc.get("small_visual_subgroup", 0))
        if iso_cnt > 0 or sub_cnt > 0:
            enc_name = (embeddings_summary or {}).get("encoder", {}).get("name", "unknown")
            recs.append(
                RecommendationItem(
                    title="Inspect visually isolated object and subgroup review candidates",
                    observation=f"Module E surfaced {iso_cnt} isolated object candidate(s) and {sub_cnt} small visual subgroup(s).",
                    evidence=[
                        f"encoder: {enc_name}",
                        f"isolated_object_candidate: {iso_cnt}",
                        f"small_visual_subgroup: {sub_cnt}",
                    ],
                    interpretation="Visually distant crops or subgroups may reflect rare viewpoints, occlusion, camera conditions, class ambiguity, or label noise.",
                    suggested_human_action="Review candidate crops alongside nearest same-class and cross-class neighbors before making any relabeling decision elsewhere.",
                )
            )

    if cross_class_summary and cross_class_summary.get("applicable"):
        xc_cnt = int(cross_class_summary.get("possible_class_inconsistency_candidates", 0))
        if xc_cnt > 0:
            recs.append(
                RecommendationItem(
                    title="Review cross-class embedding similarity candidates",
                    observation=f"Module F found {xc_cnt} object(s) whose nearest visual neighbors mostly belong to another class.",
                    evidence=[
                        "signal_type: embedding_similarity (not model confusion)",
                        f"possible_class_inconsistency_candidates: {xc_cnt}",
                    ],
                    interpretation="High cross-class visual closeness can arise from shared backgrounds, overlapping class definitions, or annotation noise.",
                    suggested_human_action="Compare side-by-side crops in `cross_class_similarity.json` and Integrity & Findings.",
                )
            )

    if coverage_summary is not None:
        miss_cnt = len(coverage_summary.get("missing_combinations", []))
        if miss_cnt > 0:
            recs.append(
                RecommendationItem(
                    title="Inspect underrepresented or missing class/source/scale slices",
                    observation=f"Module I observed {miss_cnt} missing class × source/scale combination(s).",
                    evidence=[
                        f"missing_combinations: {miss_cnt}",
                        f"underrepresented_combinations: {len(coverage_summary.get('underrepresented_combinations', []))}",
                    ],
                    interpretation="Missing slices are coverage observations (not annotation errors) showing conditions absent from current data.",
                    suggested_human_action="Decide whether targeted data collection is needed for missing camera/scale slices.",
                )
            )

    if domain_summary is not None and domain_summary.get("class_source_confounding"):
        conf_list = domain_summary["class_source_confounding"]
        recs.append(
            RecommendationItem(
                title="Check class/source confounding before evaluating generalization",
                observation=f"{len(conf_list)} class(es) originate predominantly (>=85%) from a single source group.",
                evidence=[
                    f"{c['class_name']}: {c['dominant_count']}/{c['total_count']} in '{c['dominant_source_group']}'"
                    for c in conf_list[:5]
                ],
                interpretation="When a class appears mainly in one camera/source, models may learn camera background cues instead of object appearance.",
                suggested_human_action="Evaluate per-source model metrics or hold out source groups when validating generalization.",
            )
        )

    if policy_summary is not None and policy_summary.get("candidate_findings_count", 0) > 0:
        recs.append(
            RecommendationItem(
                title="Audit annotation policy consistency across sources/annotators",
                observation=f"Module K surfaced {policy_summary['candidate_findings_count']} statistical annotation-convention candidate(s).",
                evidence=[
                    f"annotator_metadata_present: {policy_summary.get('has_annotator_metadata')}",
                    f"candidate_findings_count: {policy_summary['candidate_findings_count']}",
                ],
                interpretation="Small-object cutoffs, edge truncation boxing, or overlap separation may vary across batches or cameras.",
                suggested_human_action="Inspect the paired example images in `policy_consistency.json` against your labeling guidelines.",
            )
        )

    if model_audit_summary is not None:
        m_counts = model_audit_summary.get("counts", {})
        disagree_total = (
            int(m_counts.get("model_missing_object_candidate", 0))
            + int(m_counts.get("model_extra_annotation_candidate", 0))
            + int(m_counts.get("model_wrong_class_candidate", 0))
            + int(m_counts.get("model_poor_localization_candidate", 0))
        )
        if disagree_total > 0:
            recs.append(
                RecommendationItem(
                    title="Review model-assisted disagreement candidates (FN / FP / wrong-class)",
                    observation=f"Model audit surfaced {disagree_total} disagreement candidate(s) using '{model_audit_summary['model'].get('model_name')}'.",
                    evidence=[
                        f"missing_object_candidates: {m_counts.get('model_missing_object_candidate', 0)}",
                        f"extra_annotation_candidates: {m_counts.get('model_extra_annotation_candidate', 0)}",
                        f"wrong_class_candidates: {m_counts.get('model_wrong_class_candidate', 0)}",
                    ],
                    interpretation="Model disagreements highlight either missing/noisy annotations or classes/sizes where the model struggles.",
                    suggested_human_action="Inspect the 'model_failure_candidates' and 'annotation_review_candidates' queues in Hard Examples.",
                )
            )

    imbalance_ratio = totals.get("class_imbalance_ratio")
    if isinstance(imbalance_ratio, (int, float)) and imbalance_ratio >= 10.0:
        recs.append(
            RecommendationItem(
                title="Review class distribution imbalance before training",
                observation=f"Class object counts span a {imbalance_ratio}x range across classes.",
                evidence=[
                    f"num_classes: {totals.get('num_classes', 0)}",
                    f"total_objects: {totals.get('total_objects', 0)}",
                    f"class_imbalance_ratio: {imbalance_ratio}x",
                ],
                interpretation="Strong class imbalance is a statistical observation that may affect minority-class recall.",
                suggested_human_action="Inspect the Composition tab (object counts vs image frequencies) to plan sampling or collection.",
            )
        )

    if not recs:
        recs.append(
            RecommendationItem(
                title="Baseline structural, geometry, and redundancy checks passed",
                observation=f"Inspected {totals.get('total_images', 0)} image(s) and {totals.get('total_objects', 0)} object(s) with no critical violations.",
                evidence=[
                    f"format_detected: {dataset.manifest.detected_format}",
                    f"split_status: {dataset.manifest.split_status.value}",
                ],
                interpretation="Files, schemas, and geometry are consistent under Release 0.2 checks.",
                suggested_human_action="Review class and source-group summaries before planning splits or training.",
            )
        )

    return recs
