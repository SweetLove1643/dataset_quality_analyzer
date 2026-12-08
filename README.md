# DIQP — Dataset Intelligence & Quality Platform (`v0.5.0`)

**DIQP (`diqp`)** is a local-first, **strictly read-only**, informational quality analysis platform for computer-vision datasets. It inspects source datasets without ever modifying, renaming, moving, relabeling, splitting, or deleting source files, and writes all configuration, caches, SQLite state, exports, and offline HTML reports to a separate workspace directory.

- **Vietnamese HTML Reports by Default (`--lang vi`):** Generated `report/index.html` reports default to Vietnamese (switchable via `--lang en`).
- **Vietnamese CLI Quick Guide:** See [docs/cli_guide_vi.md](docs/cli_guide_vi.md) for concise Vietnamese explanations of every CLI command, flag, and English terminal output field.

## Key Principles

- **Strict Read-Only Source Contract:** DIQP never writes inside `dataset_root` (or `unlabeled_dir`). Workspace paths equal to or inside source directories are rejected.
- **Flat & Unsplit Datasets First-Class:** Unsplit exports (`split=null`) analyze cleanly without inventing train/val/test folders.
- **No Opaque Global Quality Score:** Reports present 7 independent quality dimensions, exact denominators, verified structural issues, heuristic review candidates, and model disagreements separately.
- **Zero Training or Write-Back:** Model-audit and evaluation comparison modules (Modules L & P) consume user-supplied artifacts read-only and never launch training or mutate CVAT projects.

## Supported Formats

- **Pascal VOC XML** (`voc_xml`)
- **LabelMe XML** (`labelme_xml`, including Datumaro `<type>bounding_box</type>` exports)
- **Custom XML** (`custom_xml` via explicit `input.xml_mapping` + sanitized `diqp inspect --xml-sample`)
- **LabelMe JSON** (`labelme_json`)
- **COCO JSON** (`coco`)
- **YOLO Detection** (`yolo_detect`)
- **YOLO Instance Segmentation** (`yolo_segment`)
- **CVAT XML 1.1** (`cvat`, strictly read-only)

## Project-Local Setup (Python 3.11)

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
.\.venv\Scripts\python.exe -m pip install -e ".[dev,vision,analytics,review]"
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\diqp.exe --help
```

## Quickstart CLI Commands (v0.5.0)

```bash
# 1. Inspect format, image/annotation pairing, and XML schema (read-only)
diqp inspect /path/to/dataset --xml-sample

# 2. Initialize project config in a separate workspace
diqp init /path/to/dataset --workspace /path/to/DIQ-workspace

# 3. Fast structural validation only (Module A)
diqp scan /path/to/dataset --workspace /path/to/DIQ-workspace

# 4. Full analysis (Modules A-K, M) + Vietnamese offline HTML report
diqp analyze /path/to/dataset --workspace /path/to/DIQ-workspace --lang vi

# 5. Rebuild HTML report purely from saved run artifacts (vi or en)
diqp report --workspace /path/to/DIQ-workspace --lang vi

# 6. Informational split report & workspace-only split simulation
diqp split-report /path/to/dataset --workspace /path/to/DIQ-workspace
diqp plan-splits /path/to/dataset --workspace /path/to/DIQ-workspace --strategy group_stratified

# 7. Interactive local SQLite review UI & read-only review package export
diqp review --workspace /path/to/DIQ-workspace
diqp export-review --workspace /path/to/DIQ-workspace

# 8. Compare two immutable analysis runs (Module O)
diqp compare RUN_A RUN_B --workspace /path/to/DIQ-workspace

# 9. Audit existing model predictions & evaluation summaries (Modules L & P)
diqp audit-predictions /path/to/dataset --predictions preds.json --eval-summary eval.json --workspace /path/to/DIQ-workspace

# 10. Select unlabeled batch for annotation without touching unlabeled folder (Module N)
diqp select-unlabeled /path/to/unlabeled --workspace /path/to/DIQ-workspace --budget 100 --strategy hybrid
```

## Documentation

- [Hướng dẫn nhanh DIQP CLI bằng Tiếng Việt](docs/cli_guide_vi.md)
- [System Architecture](docs/architecture.md)
- [Supported Formats & Pairing](docs/formats.md)
- [Finding Taxonomy & Epistemic Labels](docs/findings.md)
- [Validation Strategy & Safeguards](docs/validation_strategy.md)
- [Implementation Roadmap](docs/roadmap.md)
- [Technical References & Checked Package Versions](docs/references.md)
- [Example Configuration](examples/diqp.example.yaml)
- [Example Custom XML Mapping](examples/custom_xml_mapping.example.yaml)
