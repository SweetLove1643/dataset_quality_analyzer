# Supported Dataset Formats & Auto-Detection

DIQP auto-detects dataset formats via `src/diqp/adapters/__init__.py` or uses an explicit override (`--format <name>`). All adapters produce equivalent canonical objects with pixel coordinates `[xmin, ymin, xmax, ymax]` and preserve relative directory paths in `source_group`.

## 1. Format Matrix

| Format Key | Support | Geometry | Notes |
|---|---|---|---|
| `voc_xml` | Full | BBox | Pascal VOC `<annotation>/<object>/<bndbox>` (`xmin, ymin, xmax, ymax`) |
| `labelme_xml` | Full | Polygon, BBox | Standard LabelMe `<polygon>` plus Datumaro/CVAT `<type>bounding_box</type>` 4-point boxes, `<folder>`, `<occluded>`, `<attributes>` |
| `custom_xml` | Mapping | BBox / Polygon | Requires explicit `input.xml_mapping` XPath config (generate starter template with `diqp inspect --xml-sample`) |
| `labelme_json` | Full | Polygon, BBox | Supports `rectangle` (2-point), `polygon`, `imageData` absent/present, relative `imagePath` resolution |
| `coco` | Full | BBox, Polygon, RLE | Auto-detects `images`, `annotations`, `categories`; `[x, y, w, h]` converted to `[x1, y1, x2, y2]`; optional `pycocotools` RLE |
| `yolo_detect` | Full | BBox | Normalized `class cx cy w h` -> pixel coordinates via `data.yaml` or `classes.txt` |
| `yolo_segment` | Full | Polygon | Normalized `class x1 y1 x2 y2 ...` polygons |
| `cvat` | Full (Read-Only) | BBox, Polygon | CVAT XML 1.1 exports (`<annotations><meta>...<image><box/polygon>`) — strictly read-only, no CVAT write-back |

## 2. Sibling & Mirrored Pairing Rules

- Annotation files and image files are matched **per parent directory** by stem (`img_01.jpg` + `img_01.xml`), preventing basename collisions across folders such as `camera_01/frame_01.jpg` vs `camera_02/frame_01.jpg`.
- If sibling XML/TXT/JSON files are absent, DIQP checks mirrored container folders (`images/` <-> `annotations/`, `labels/`, `annots/`, `xml/`).
- Multiple candidate files sharing the same directory + stem are recorded explicitly as `ambiguous_pairs` rather than guessed.

## 3. Unsplit Datasets vs Existing Splits

- Flat exports without `train/`/`val/`/`test/` folders resolve cleanly with `split=None` and `split_status="not_provided"`.
- Folder names that look like camera sources (`subset2/`, `camera_01/`, `batch_a/`) are preserved as `source_group` metadata, never silently promoted to logical splits unless configured under `splits.mode="use_existing"`.
