# Finding Taxonomy & Epistemic Labels

DIQP deliberately separates **fact verification** from **statistical observations**, **embedding heuristics**, and **model disagreements** so AI engineers avoid acting blindly on noisy signals.

## 1. Epistemic Classification (`info_category`)

- `verified_structural_issue`: Deterministic syntax, decoding, path, or geometric validity error (e.g., unreadable image, XML parse error, `bbox_out_of_bounds`, non-finite coordinate, inverted `xmin >= xmax`, zero-area/self-intersecting polygon).
- `measured_fact`: Direct measurement from file bytes, headers, or raster pixels (e.g., exact SHA-256 duplicate, low-sharpness/dark pixel measurement).
- `statistical_observation`: Distribution or policy statistic across slices/groups (e.g., coverage slice gaps, class/source confounding `>= 85%`, annotator small-object cutoff variance, incompatible evaluation summary refusal).
- `heuristic_review_candidate`: Visual similarity or heuristic review signal (e.g., perceptual pHash near-duplicate, intra-class embedding outlier, cross-class nearest-neighbor ambiguity `signal_type="embedding_similarity"`, extreme aspect-ratio MAD outlier).
- `model_disagreement`: Prediction vs ground-truth mismatch from Module L (always displays `model_name`, `model_version`, `model_hash`, `conf_threshold`, `iou_threshold`, and disclaimer *"Model disagreement is a review signal, not ground truth"*).

## 2. Severity vs Confidence

- **`severity`** (`critical`, `high`, `medium`, `low`, `info`) expresses triage urgency.
- **`confidence`** (`0.0`–`1.0`) expresses certainty of the measurement/signal itself (a high-severity cross-class suspicion from embeddings may have moderate confidence `0.60`, whereas an unreadable JPEG file has confidence `1.0`).

## 3. Key Finding Types by Module

- **Module A (Structural):** `unreadable_image`, `xml_parse_error`, `image_without_annotation`, `orphan_annotation`, `ambiguous_pair`, `missing_image_reference`, `non_finite_coordinate`, `invalid_bbox_order`, `zero_area_bbox`, `bbox_out_of_bounds`.
- **Module C (Redundancy/Leakage):** `exact_duplicate_image`, `near_duplicate_phash`, `near_duplicate_embedding`, `sequential_burst_group`, `cross_split_leakage_exact`, `cross_split_leakage_near`.
- **Module E/F (Visual Space):** `class_visual_outlier_candidate`, `possible_class_inconsistency`.
- **Module G/H (Geometry/Masks):** `border_clipped_bbox`, `high_overlap_same_class_bboxes`, `high_overlap_cross_class_bboxes`, `tiny_bbox_candidate`, `aspect_ratio_outlier`, `invalid_polygon_topology`, `low_compactness_polygon`, `high_mask_overlap`.
- **Module I/J/K (Coverage/Domain/Policy):** `coverage_gap_observation`, `image_quality_observation`, `class_source_confounding`, `domain_shift_split_warning`, `policy_small_object_variance`, `policy_truncation_variance`.
- **Module L/P (Model/Eval):** `model_missing_object_candidate`, `model_extra_annotation_candidate`, `model_wrong_class_candidate`, `model_poor_localization_candidate`, `model_duplicate_prediction_candidate`, `eval_dataset_fingerprint_mismatch`, `incompatible_evaluation_comparison`.
