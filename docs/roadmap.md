# DIQP Implementation Roadmap

This roadmap breaks down the Dataset Intelligence & Quality Platform (`diqp`) defined in `build_guide.md` into five incremental, independently verifiable milestones. Across all milestones, the core tool remains **read-only** with respect to the source dataset and writes outputs strictly to a separate workspace directory.

| Milestone | Release | Scope | Status |
|---|---|---|---|
| **Milestone 1** | **Release 0.1** | Foundation, multi-format ingestion, sibling image/XML pairing, XML inspector & custom mapping, Module A (structural validation), Module B (statistics), independent quality dimensions, offline HTML report, CLI (`init`, `inspect`, `scan`, `analyze`, `report`), test suite & source immutability verification | Done |
| **Milestone 2** | **Release 0.2** | Exact & perceptual duplicate detection (SHA-256, pHash/dHash, burst grouping), split leakage detection, Module G (bounding-box geometry quality with robust statistics), Module H (instance segmentation topology/masks/overlays), informational split analysis (`split-report`, `plan-splits` simulation) | Done |
| **Milestone 3** | **Release 0.3** | Module D (pluggable visual embeddings with DINOv2 backend, image/object/context crops, workspace cache, CPU/CUDA auto-detect), Module E (intra-class clustering, k-NN, DBSCAN/HDBSCAN, LOF, outlier candidates), Module F (cross-class similarity), neighbor galleries in HTML report | Done |
| **Milestone 4** | **Release 0.4** | Module I (layered coverage & measurable visual quality attributes), Module J (domain/source bias), Module K (annotation policy consistency), SQLite review state + local review UI (`diqp review`) + `diqp export-review`, optional read-only CVAT adapter, Module O (`diqp compare RUN_A RUN_B` versioning & regression alerts) | Done |
| **Milestone 5** | **Release 0.5–0.7** | Module L (`diqp audit-predictions` optimal matching + optional Cleanlab adapter), Module P (evaluation evidence & compatible comparisons), Module M (4 hard-example queues), Module N (`diqp select-unlabeled`), 3-level analysis (`quick-check` / `standard-check` / `full-check`), Training Readiness & Model Advisor tab, full Vietnamese HTML report, per-BBox clustering metadata & crop path copy icons, and annotated `debug_visuals/` export folder | Done |

---

## Completed Release Capabilities (v0.1 – v0.7)

- **Read-Only Ingestion & Schema Discovery:** Pascal VOC XML, LabelMe XML (including Datumaro `<type>bounding_box</type>`), Custom XML (`input.xml_mapping`), LabelMe JSON, COCO JSON, YOLO Detection, YOLO Instance Segmentation, and read-only CVAT XML 1.1.
- **Full Diagnostics Pipeline (Modules A–P):** Deterministic structural checks, robust class/object/size statistics, SHA-256 + pHash/dHash + LSH duplicates & leakage, pluggable CPU/GPU visual embeddings & clustering, geometry/segmentation topology, coverage/domain/policy bias checks, optional model-assisted audit + Cleanlab adapter, evaluation evidence validation, 4-queue hard-example mining, read-only active learning shortlist, run versioning (`compare`), and interactive SQLite review UI (`review` / `export-review`).
- **Offline Bilingual Reporting:** Static single-file HTML report defaulting to **Vietnamese** (`--lang vi`) with optional **English** (`--lang en`), plus [docs/cli_guide_vi.md](cli_guide_vi.md).
