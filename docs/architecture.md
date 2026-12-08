# DIQP System Architecture

DIQP (`diqp`) is structured into strictly isolated, read-only ingestion, analysis, workspace persistence, review UI, and reporting layers.

## Architectural Guarantees

1. **Read-Only Dataset Boundary:** `validate_workspace_outside_dataset(dataset_root, workspace)` resolves real/canonical paths and rejects any workspace equal to or nested inside `dataset_root`. Source dataset files are never created, modified, moved, renamed, or deleted.
2. **Canonical Intermediate Representation:** Format adapters (`src/diqp/adapters/`) normalize diverse annotations (VOC XML, LabelMe XML/JSON, Custom XML, COCO JSON, YOLO Detect/Segment, CVAT XML 1.1) into unified Pydantic v2 `CanonicalDataset`, `ImageRecord`, and `ObjectAnnotationRecord` schemas in `src/diqp/core/schemas.py`.
3. **Directory Pairing & Unsplit First-Class Support:** `src/diqp/core/discovery.py` recursively discovers files with symlink boundary enforcement, performs per-directory sibling stem matching (plus mirrored `images/` vs `labels|annotations/` matching), and keeps `split=None` (`SplitStatus.not_provided`) as a valid first-class state.

## Analysis Modules (`src/diqp/analysis/`)

| Module | File | Responsibility |
|---|---|---|
| **A** | `structural.py` | Image readability/decode checks, box finiteness/bounds, annotation schema integrity |
| **B** | `statistics.py` | Object/image counts, imbalances, size buckets, co-occurrence, source-group breakdown |
| **C** | `duplicates.py` | SHA-256 exact duplicates, pHash/dHash perceptual clusters (+LSH >5k), burst sequences, leakage |
| **D** | `embeddings.py` | Pluggable visual encoders (`local_stats_v1` CPU default, optional `dinov2_*`), image/object/context crops |
| **E** | `clustering.py` | Per-class k-NN cosine + DBSCAN/HDBSCAN + LOF visual outliers + crop thumbnails |
| **F** | `cross_class.py` | Cross-class k-NN similarity matrix & ambiguity candidates tagged `embedding_similarity` |
| **G** | `geometry.py` | Vectorized IoU/containment overlaps, border clipping, MAD aspect-ratio outliers |
| **H** | `segmentation.py` | Polygon/mask topology, compactness, simplification sensitivity, PNG overlays |
| **I** | `coverage.py` | Pixel brightness/contrast/blur, crowding, occlusion proxy, external CSV metadata, slice gaps |
| **J** | `domain.py` | Per-source profiles, class/source confounding (>=85%), CV `LogisticRegression` source predictability |
| **K** | `policy_consistency.py` | Policy variance across `source_group` & `annotator` (small-object cutoff, truncation, density) |
| **L** | `model_audit.py` + `integrations/cleanlab_adapter.py` | Bipartite Hungarian IoU matching (FN/FP/wrong-class/poor-loc/dup), polygon Mask IoU/Dice, optional Cleanlab |
| **M** | `hard_examples.py` | 4 separate ranked queues (`annotation_review`, `model_failure`, `rare_coverage`, `difficult_but_valid`) |
| **N** | `active_learning.py` | Read-only k-center diversity + novelty + uncertainty shortlist export |
| **O** | `versioning.py` | Immutable run comparison with strict encoder-compatibility guard & regression alerts |
| **P** | `impact.py` | Read-only evaluation summary validation & strict compatible delta comparison (no training execution) |

## Storage & Review Layer

- **Immutable Run Directory (`src/diqp/storage/artifacts.py`):** Each run writes under `workspace/runs/<run_id>/` with `manifest.json`, `config.resolved.yaml`, `summary.json`, `findings.jsonl`, `training_readiness.json`, CSV statistics, `thumbnails/crops/`, `debug_visuals/` (annotated frames + `index.json`/`index.csv` generated read-only by `src/diqp/reporting/debug_visualizer.py`), and `report/index.html`.
- **SQLite Project DB & Embedding Cache (`src/diqp/storage/database.py`, `cache.py`):** Tracks run history, user review decisions/notes (`diqp.sqlite`), and WAL-mode embedding BLOB cache (`cache/embeddings.sqlite`).
- **Offline HTML & FastAPI Review UI (`src/diqp/reporting/`, `src/diqp/review/server.py`):** Pure static inline-SVG HTML (Vietnamese default, English optional) and localhost FastAPI UI with zero source-mutation actions.
