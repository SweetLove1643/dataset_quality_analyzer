# Technical References & Checked Package Versions

**Last verified:** `2026-12-08`
**Python runtime:** `3.11.9` (project-local `.venv`)

## Installed Core, Analytics, Review & Dev Packages (`v0.7.0`)

| Package | Version | Role in DIQP | Primary Documentation |
|---|---|---|---|
| `typer` | `0.29.3` | CLI commands and argument validation | https://typer.tiangolo.com/ |
| `rich` | `14.3.4` | Console formatting and tables | https://rich.readthedocs.io/ |
| `pydantic` | `2.14.4` | Configuration and canonical schemas | https://docs.pydantic.dev/latest/ |
| `PyYAML` | `6.0.4` | `diqp.yaml` and YOLO `data.yaml` parsing | https://pyyaml.org/wiki/PyYAMLDocumentation |
| `Pillow` | `11.3.0` | Read-only image checks, thumbnails, mask rasterization | https://pillow.readthedocs.io/en/stable/ |
| `lxml` | `6.2.1` | Hardened XML parsing and XPath evaluation | https://lxml.de/ |
| `numpy` | `2.4.6` | Quantiles, histograms, embeddings, vectorized IoU | https://numpy.org/doc/stable/ |
| `jinja2` | `3.1.6` | Autoescaped offline HTML report rendering (`vi` / `en`) | https://jinja.palletsprojects.com/ |
| `ImageHash` | `4.3.2` | Perceptual pHash / dHash near-duplicate detection | https://github.com/JohannesBuchner/imagehash |
| `shapely` | `2.2.0` | Polygon validity & segmentation geometry | https://shapely.readthedocs.io/ |
| `scikit-learn` | `1.9.1` | Clustering (`DBSCAN`, `HDBSCAN`), LOF, source classifier | https://scikit-learn.org/ |
| `scipy` | `1.17.1` | Hungarian assignment (`linear_sum_assignment`) & components | https://docs.scipy.org/ |
| `fastapi` | `0.165.2` | Localhost read-only + SQLite review server | https://fastapi.tiangolo.com/ |
| `uvicorn` | `0.56.0` | ASGI server for `diqp review` | https://www.uvicorn.org/ |
| `pytest` | `8.4.2` | Automated test suite | https://docs.pytest.org/ |
| `pytest-cov` | `6.3.0` | Coverage reporting | https://pytest-cov.readthedocs.io/ |
| `ruff` | `0.17.6` | Linting and static style checks | https://docs.astral.sh/ruff/ |
| `mypy` | `1.20.2` | Static type checking | https://mypy.readthedocs.io/ |
| `types-PyYAML` | `6.0.12.20261206` | Type stubs for PyYAML | https://pypi.org/project/types-PyYAML/ |

## Format & Algorithm References

- **Pascal VOC Format:** Everingham et al., PASCAL Visual Object Classes Challenge — `<annotation>`, `<size>`, `<object>`, `<bndbox>` pixel `xmin/ymin/xmax/ymax`.
- **LabelMe XML / JSON & Datumaro:** Russell et al., MIT CSAIL (`<polygon>`, plus Datumaro `<type>bounding_box</type>` 4-pt boxes and `<occluded>`/`<attributes>`).
- **COCO Dataset Format:** https://cocodataset.org/#format-data (`images`, `annotations`, `categories`, `[x, y, width, height]`, polygons, and optional `pycocotools` RLE).
- **Ultralytics YOLO Detection & Segmentation:** https://docs.ultralytics.com/datasets/detect/ and https://docs.ultralytics.com/datasets/segment/.
- **CVAT XML 1.1:** https://docs.cvat.ai/ (read-only adapter in DIQP).
- **DINOv2 (optional `.[embeddings]`):** Oquab et al., 2023 — https://arxiv.org/abs/2304.07193.
- **Cleanlab (optional `.[cleanlab]`):** https://docs.cleanlab.ai/ (optional adapter with deterministic fallback when absent).
