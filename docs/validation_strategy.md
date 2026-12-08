# Validation Strategy & Engineering Safeguards

DIQP is verified across unit, adapter-equivalence, analysis-module, review-server, and end-to-end CLI tests (`pytest`).

## 1. Source Dataset Immutability Verification

- Every CLI integration and active-learning test snapshots the source directory (`snapshot_tree` capturing all relative file paths, file sizes, SHA-256 hashes, and `mtime_ns`) **before** and **after** running `inspect`, `init`, `scan`, `analyze`, `report`, `split-report`, `plan-splits`, `audit-predictions`, and `select-unlabeled`.
- Workspace paths equal to or nested inside `dataset_root` (or `unlabeled_dir`) raise `WorkspaceSafetyError` and exit non-zero without touching source files.
- Symlinks escaping `dataset_root` are blocked by default (`follow_symlinks=False`).

## 2. Cross-Format Canonical Equivalence

- Identical synthetic scenes authored in `voc_xml`, `labelme_xml`, `labelme_json`, `coco`, `yolo_detect`, `yolo_segment`, and `cvat` XML 1.1 are parsed and asserted to yield equivalent `ImageRecord` dimensions, pixel `[xmin, ymin, xmax, ymax]` boxes, polygon geometry, and class totals.
- Sibling directory collisions (`camera_01/frame_01.jpg` + `camera_02/frame_01.jpg`) are verified to resolve per-directory rather than overwriting by filename stem.

## 3. Epistemic & Scientific Guardrails

- **No Mutation UI Buttons:** Both static HTML reports (`lang="vi"` and `lang="en"`) and the FastAPI review UI are checked by automated regex/HTTP tests for zero `<button>` elements labeled `Fix`, `Repair`, `Apply`, `Relabel`, `Move`, `Delete`, `Train`, `Sync to CVAT`, or Vietnamese equivalents.
- **Encoder Compatibility Guard (Modules D, N, O):** Run comparison (`compare_runs`) and active-learning novelty (`run_active_learning_selection`) refuse direct cosine-distance comparisons when `(name, revision, preprocessing_version)` differs between baseline and candidate embeddings.
- **Evaluation Compatibility Guard (Module P):** `analyze_evaluation_evidence` refuses metric delta calculations unless `dataset_fingerprint`, `metric_definitions`, and `evaluation_protocol` match strictly across compared evaluation summaries.
- **Algorithmic Integrity:** Duplicate/near-duplicate LSH clustering handles >5,000 image budgets without O(N^2) hangs, polygon topology uses Shapely `is_valid` or exact 2D segment intersection fallback, and model prediction matching uses optimal Hungarian assignment (`scipy.optimize.linear_sum_assignment`).
