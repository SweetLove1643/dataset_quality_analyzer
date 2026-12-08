# DIQP — Dataset Intelligence & Quality Platform (`v0.7.0`)

**DIQP (`diqp`)** is a local-first, **strictly read-only**, informational quality analysis platform for computer-vision datasets. It inspects source datasets without ever modifying, renaming, moving, relabeling, splitting, or deleting source files, and writes all configuration, caches, SQLite state, exports, training-readiness assessments, and offline HTML reports to a separate workspace directory.

- **3 Analysis Levels + Single-Command Shortcuts:** Run `quick-check` (fast structural + stats), `standard-check` (balanced CPU-friendly diagnostics without embeddings), or `full-check` (one-command complete pipeline + optional split planning / active learning).
- **Training Readiness & Model Advisor Page:** Every report includes a transparent `0–100%` quality breakdown, trainability verdict (`blocked` / `needs_cleanup` / `ready_with_caveats` / `ready`), and tailored model/hyperparameter starter recommendations (`YOLO all versions`, `YOLO+SAHI`, `RF-DETR`, `RT-DETR`, `YOLOv9`, `Faster R-CNN`, `YOLO-Seg`, `Mask2Former`).
- **Per-BBox Visual Clustering & Annotated `debug_visuals/` Folder (`v0.7.0`):** Modules E & F cluster directly on individual **BBox object crops** (`--bbox-padding`, default `0.10`), render an interactive crop gallery with one-click copy-path icons, and export annotated full-frame images + zoomed tiny-object inset strips under `run_dir/debug_visuals/` (`--no-debug-visuals` to disable).
- **Vietnamese HTML Reports by Default (`--lang vi`):** Generated `report/index.html` reports default to Vietnamese with standard technical terms preserved (switchable cleanly back via `--lang en`).
- **Vietnamese User Guides:**
  - [Hướng dẫn nhanh CLI Tiếng Việt](docs/cli_guide_vi.md)
  - [Hướng dẫn cài đặt & vận hành: CPU-only vs GPU CUDA](docs/deployment_and_hardware_vi.md)

## Quick Setup (CPU-only vs GPU CUDA)

### CPU-only (Fast Setup, No PyTorch Required)
```powershell
# Windows PowerShell
.\scripts\setup_windows.ps1 -Profile cpu

# Linux / macOS
bash scripts/setup_linux.sh --profile cpu
```

### GPU NVIDIA CUDA (PyTorch CUDA + DINOv2 Support)
```powershell
# Windows PowerShell (CUDA 12.4)
.\scripts\setup_windows.ps1 -Profile cuda -CudaTag cu124

# Linux
bash scripts/setup_linux.sh --profile cuda --cuda-tag cu124
```

## Quickstart CLI Commands (3 Levels + Utilities)

```bash
# Level 1 (Quick/Light): Structural validation, stats, SHA-256 duplicates, readiness %, HTML report
diqp quick-check /path/to/dataset --workspace /path/to/DIQ-workspace

# Level 2 (Standard/Balanced CPU): Adds pHash/dHash/bursts, geometry, seg, coverage, domain, policy, hard examples
diqp standard-check /path/to/dataset --workspace /path/to/DIQ-workspace

# Level 3 (Full Combined): Auto-init + all Modules A-K, M + visual embeddings + split report + HTML report
diqp full-check /path/to/dataset --workspace /path/to/DIQ-workspace

# Or use `diqp analyze` with explicit --mode (quick|fast, standard|medium, full|detailed)
diqp analyze /path/to/dataset --workspace /path/to/DIQ-workspace --mode standard --lang vi

# Rebuild HTML report from stored run artifacts in Vietnamese or English
diqp report --workspace /path/to/DIQ-workspace --lang vi

# Split diagnostics & workspace-only split simulation
diqp split-report /path/to/dataset --workspace /path/to/DIQ-workspace
diqp plan-splits /path/to/dataset --workspace /path/to/DIQ-workspace --strategy group_stratified

# Model-assisted audit (Module L) & evaluation evidence verification (Module P)
diqp audit-predictions /path/to/dataset --predictions preds.json --eval-summary eval.json --workspace /path/to/DIQ-workspace

# Active-learning unlabeled selection (Module N, read-only)
diqp select-unlabeled /path/to/unlabeled --workspace /path/to/DIQ-workspace --budget 100

# Local SQLite review UI, export & run comparison (Module O)
diqp review --workspace /path/to/DIQ-workspace
diqp export-review --workspace /path/to/DIQ-workspace
diqp compare RUN_A RUN_B --workspace /path/to/DIQ-workspace
```

## Supported Formats

- **Pascal VOC XML** (`voc_xml`)
- **LabelMe XML** (`labelme_xml`, including Datumaro `<type>bounding_box</type>` exports)
- **Custom XML** (`custom_xml` via explicit `input.xml_mapping` + `diqp inspect --xml-sample`)
- **LabelMe JSON** (`labelme_json`)
- **COCO JSON** (`coco`)
- **YOLO Detection** (`yolo_detect`)
- **YOLO Instance Segmentation** (`yolo_segment`)
- **CVAT XML 1.1** (`cvat`, strictly read-only)

## Documentation

- [Hướng dẫn nhanh DIQP CLI bằng Tiếng Việt](docs/cli_guide_vi.md)
- [Hướng dẫn cài đặt & phần cứng (CPU-only vs GPU CUDA)](docs/deployment_and_hardware_vi.md)
- [System Architecture](docs/architecture.md)
- [Supported Formats & Pairing](docs/formats.md)
- [Finding Taxonomy & Epistemic Labels](docs/findings.md)
- [Validation Strategy & Safeguards](docs/validation_strategy.md)
- [Implementation Roadmap](docs/roadmap.md)
- [Technical References & Checked Package Versions](docs/references.md)
- [Example Configuration](examples/diqp.example.yaml)
- [Example Custom XML Mapping](examples/custom_xml_mapping.example.yaml)
