# Dataset Intelligence & Quality Tool

## Build Guide --- Implementation Specification for an AI Coding Agent

**Document purpose:** A complete product and engineering blueprint for
building a local-first, information-first tool that reads computer-vision
datasets, normalizes supported annotation formats internally, analyzes
dataset composition and annotation quality, identifies samples worth
reviewing, and produces evidence-rich reports. The tool is read-only with
respect to the source dataset: it informs the user and does not perform
repairs, relabeling, dataset restructuring, splitting, or model training.

**Primary use case:** The user exports a dataset to a folder (commonly a
`labelme_xml`-style export) and points the tool at that folder. The tool
scans it, identifies the annotation format, validates the data, runs
quality analyses, and produces a browsable report with exact image paths
and object-level findings.

**Product principle:** This is an informational decision-support tool,
not an automatic truth oracle or dataset-management pipeline. It must
distinguish *verified structural errors*, *heuristic warnings*, *model
disagreements*, and *unusual-but-potentially-valid data*. It reads source
data and writes reports only to a separate output/workspace directory.
It never silently or automatically rewrites, moves, renames, relabels,
splits, or deletes source data.

------------------------------------------------------------------------

# 1. Product vision

Build a **Dataset Intelligence & Quality Platform (DIQP)** that answers
these questions:

1.  Is the dataset readable and structurally valid?
2.  Are annotations syntactically and geometrically valid?
3.  Are the labels consistent with the visual content?
4.  Do samples within the same class represent coherent visual concepts,
    or are there suspicious subgroups?
5.  Are important visual conditions underrepresented (viewpoint, scale,
    lighting, occlusion, camera/source, environment)?
6.  Are there duplicates or near-duplicates that waste annotation and
    training effort?
7.  Are train/validation/test splits contaminated by duplicates, video
    frames, or related scenes?
8.  Which images and objects should a human reviewer inspect first?
9.  If a trained model is available, where does model behavior disagree
    with annotations or fail systematically?
10. What evidence should the user consider before deciding whether to
    review, rebalance, relabel, or collect more data?
11. When existing model predictions or evaluation metrics are supplied,
    where do they disagree with annotations or reveal performance gaps?

The tool should produce evidence and ranked review candidates rather
than a single opaque "dataset quality score".

## 1.1 Main product capabilities

  -------------------------------------------------------------------------------
  Capability             No trained model Output
                                required? 
  ----------------- --------------------- ---------------------------------------
  Format discovery                    Yes Detected format, parser diagnostics
  and parsing                             

  Structural                          Yes Errors and warnings with exact
  validation                              locations

  Dataset                             Yes Counts, distributions,
  statistics                              class/object/image summaries

  Duplicate and                       Yes Duplicate groups and split-leakage
  near-duplicate                          candidates
  detection                               

  Visual embeddings   Usually; pretrained Similarity groups, outliers, visual
  and clustering         encoder required subgroups

  Intra-class        Yes, with embeddings Suspicious object/image candidates
  consistency                             
  analysis                                

  Annotation                          Yes Invalid boxes/polygons and unusual
  geometry analysis                       geometry

  Segmentation mask                   Yes Empty, fragmented, thin, tiny, or
  analysis                                unusual masks

  Dataset coverage                 Partly Coverage gaps and attribute
  and diversity                           distributions

  Domain/source                    Partly Source/camera/environment imbalance and
  bias analysis                           shifts

  Cross-class        Yes, with embeddings Potentially overlapping class
  similarity                              definitions
  analysis                                

  Model-assisted                       No Missing/wrong-class/poor-localization
  annotation audit                        candidates

  Hard-example                         No Difficult samples ranked by failure
  mining                                  type

  Active-learning          Optional model Images most valuable to annotate
  shortlist                               

  Dataset version                     Yes Added/removed/changed data and quality
  comparison                              regressions

  Existing model evidence No, existing Import/prediction disagreements and
  analysis                  artifacts   compatible metric comparisons
                                 pipeline 

  Review workflow                     Yes Human decisions, CSV/JSON/HTML review
  and exports                             packages
  -------------------------------------------------------------------------------

## 1.2 Non-goals and safety rails

-   Do not claim an outlier is a mislabeled object merely because it
    looks different.
-   Do not delete or modify images/labels automatically.
-   Do not automatically change class names or annotation coordinates.
-   Do not infer semantic attributes with certainty from embeddings
    alone.
-   Do not combine all quality dimensions into one score without
    exposing the underlying evidence.
-   Do not train or fine-tune models as part of the core tool.
-   Do not compare model metrics across experiments unless the
    evaluation set and evaluation procedure are held constant.
-   Do not treat training-set performance as evidence of generalization.
-   Do not make a proposed correction, split, or dataset change on the
    user's behalf; show the evidence and let the user act elsewhere.
-   Do not leak source images, labels, or embeddings to an external
    service by default.
-   Do not require CVAT, a database server, or a cloud account for the
    core workflow.

------------------------------------------------------------------------

# 2. Supported tasks and annotation formats

## 2.1 Initial task scope

Support these tasks in the first major release:

-   Object Detection: bounding boxes and class labels.
-   Instance Segmentation: per-instance polygon or mask and class label.
-   Image-level classification metadata, where present, for dataset
    summaries only.

Do not implement semantic segmentation, oriented bounding boxes,
pose/keypoints, or video tracking in the initial release. Design the
internal schema so these can be added later without rewriting the core.

## 2.2 Format adapter architecture

Implement one adapter per source format. Every adapter must convert its
source into the same canonical internal schema.

### Required adapters

1.  **LabelMe JSON**
    -   Standard LabelMe JSON files with `imagePath`, `imageWidth`,
        `imageHeight`, and `shapes`.
    -   Support rectangle, polygon, and supported point/line types only
        where meaningful.
    -   Convert rectangles to canonical boxes and polygons to canonical
        instance masks.
    -   Preserve original shape labels, flags, group IDs, and source
        metadata.
2.  **Pascal VOC XML**
    -   Standard VOC-style XML with image filename, image dimensions,
        object names, and `bndbox`.
    -   Support optional polygon/mask extensions only if the actual
        export schema defines them.
    -   Never assume that a file named `labelme_xml` is standard VOC.
        Detect the XML structure and ask for a mapping/configuration if
        it is a custom XML dialect.
3.  **COCO JSON**
    -   Support `images`, `annotations`, `categories`, bounding boxes,
        `segmentation` polygons, and RLE masks where feasible.
    -   Correctly resolve `image_id`, `category_id`, and annotation IDs.
    -   Support multiple annotation JSON files only through explicit
        configuration.
4.  **YOLO Detection**
    -   Standard image/label directory structure and normalized
        `class x_center y_center width height` rows.
    -   Read `data.yaml` class names and split definitions where
        available.
    -   Support user-provided class mapping if the YAML is absent or
        inconsistent.
5.  **YOLO Instance Segmentation**
    -   Standard normalized class plus polygon coordinate rows.
    -   Validate polygon point count, coordinate range, and degeneracy.
    -   Support documented Ultralytics dataset conventions; record which
        convention was detected.
6.  **CVAT exports**
    -   Prefer documented CVAT COCO or VOC exports initially.
    -   Add CVAT XML as a separate adapter only after fixtures from the
        exact export variants are available.
    -   Preserve task/job/frame identifiers where present.

### Image/annotation pairing rules (mandatory)

For the user's primary XML workflow: - Discover supported image files
recursively. - Discover XML files recursively. - Pair an image and XML
when their relative parent directory and basename match, ignoring only
the file extension and applying case-insensitive extension comparison. -
Support configurable image extensions: `.jpg`, `.jpeg`, `.png`, `.bmp`,
`.webp`, `.tif`, `.tiff`. - Do not pair solely on basename across
different directories. - If multiple images share the same basename in
one directory (for example `.jpg` and `.png`), mark the pair as
ambiguous unless configuration specifies a preference. - If an image has
no XML, classify it as `image_without_annotation`; this may be a valid
negative image and must not automatically be treated as an error. - If
an XML has no image, classify it as `annotation_without_image`. - If XML
references an `imagePath` or filename, validate that reference against
the paired file and report disagreement. The same-directory basename
pairing remains the default contract unless the user config overrides
it. - Preserve the exact source image path and XML path in every
canonical record and finding. - Do not rename, move, rewrite, or copy
source files during scanning.

### Adapter contract

Each adapter must implement:

-   `detect(dataset_root) -> DetectionResult`
-   `inspect(dataset_root) -> DatasetManifest`
-   `parse(dataset_root, config) -> CanonicalDataset`
-   `validate_source(source_file) -> list[ParseDiagnostic]`

Each adapter must report: - detected format and confidence; - files
inspected; - unsupported annotation types; - missing image references; -
parse errors with file path and line/record context where available; -
assumptions and coordinate conventions; - whether the format is fully or
partially supported.

### Format detection

Detection should use file contents and directory structure, not folder
names alone.

Suggested detection order: 1. Look for COCO JSON signatures (`images`,
`annotations`, `categories`). 2. Inspect XML root/child structure to
distinguish VOC from custom XML. 3. Inspect LabelMe JSON signatures
(`shapes`, `imagePath`, dimensions). 4. Inspect YOLO directory patterns
and label row structure. 5. If ambiguous, show candidate formats and
request an explicit format selection.

Never silently select a parser when confidence is low.

------------------------------------------------------------------------

# 3. Input folder and configuration

## 3.1 User workflow

The primary workflow must be simple and must keep all output outside the
source dataset:

```bash
diqp init /path/to/exported_dataset --workspace /path/to/DIQ-workspace
diqp inspect /path/to/exported_dataset --workspace /path/to/DIQ-workspace
diqp scan /path/to/exported_dataset --workspace /path/to/DIQ-workspace
diqp analyze /path/to/exported_dataset --workspace /path/to/DIQ-workspace
diqp report /path/to/exported_dataset --workspace /path/to/DIQ-workspace
```

`init` creates the `diqp.yaml` project configuration inside the
DIQ-workspace, never inside the input dataset. If `--workspace` is
omitted by the user, resolve a safe application-data directory outside
the dataset root and print the resolved path.

## 3.2 Example folder structures

### Important: flat, unsplit exports are first-class inputs

The following is a fully valid input and must work without any split
creation:

``` text
exported_dataset/
├── images/
│   ├── frame_000001.jpg
│   ├── frame_000002.jpg
│   └── frame_000003.jpg
├── annotations/
│   ├── frame_000001.xml
│   ├── frame_000002.xml
│   └── frame_000003.xml
└── classes.txt
```

It may also be a flat folder containing paired image and annotation
files, or nested folders grouped by camera/date but not by split. The
tool must preserve the original folder hierarchy as source metadata and
must not interpret arbitrary folder names as train/val/test unless they
match a known convention or the user confirms the mapping.

The parser must not require one rigid directory layout. It should
support common structures such as:

``` text
my_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
└── data.yaml
```

``` text
labelme_export/
├── camera_01/
│   ├── image_001.jpg
│   ├── image_001.json
│   ├── image_002.jpg
│   └── image_002.json
└── camera_02/
    ├── image_003.jpg
    └── image_003.json
```

``` text
voc_export/
├── JPEGImages/
├── Annotations/
└── ImageSets/
```

``` text
coco_export/
├── images/
└── annotations/
    └── instances.json
```

For custom `labelme_xml` exports, allow a configuration that maps XML
tags/attributes to the canonical fields. Include a command to print a
compact XML structure sample for adapter development.

## 3.3 Example configuration

``` yaml
project:
  name: "cctv_objects_v1"
  task: "auto"              # auto | detection | instance_segmentation
  dataset_root: "/path/to/source_dataset"
  output_dir: "/path/to/DIQ-workspace"

input:
  format: "auto"            # auto | labelme_json | voc_xml | coco | yolo_detect | yolo_segment | cvat_xml | custom_xml
  image_extensions: [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
  recursive: true
  follow_symlinks: false
  xml_mapping: null
  class_names: null
  coordinate_mode: "auto"

splits:
  mode: "none"             # none | use_existing | simulate_proposal
  train: null
  val: null
  test: null
  infer_from_directory_names: true
  group_by: null            # optional: camera_id | video_id | capture_session | source_group
  seed: 42
  ratios: {train: 0.70, val: 0.20, test: 0.10}

analysis:
  structural_validation: true
  duplicate_detection: true
  embeddings: true
  clustering: true
  geometry: true
  segmentation: true
  domain_analysis: true
  prediction_audit: false

compute:
  device: "auto"            # auto | cpu | cuda
  batch_size: 32
  num_workers: 4
  embedding_model: "dinov2_vits14"
  cache_embeddings: true

privacy:
  local_only: true
  copy_source_files: false
  store_thumbnails: true
```

Configuration values are examples, not hardcoded defaults. Validate the
configuration with Pydantic and show actionable errors.

------------------------------------------------------------------------

# 4. Canonical internal data model

All algorithms must operate on canonical records, never directly on
parser-specific structures.

## 4.1 Image record

``` json
{
  "image_id": "stable-content-or-path-derived-id",
  "relative_path": "images/train/frame_0001.jpg",
  "absolute_path": "/dataset/images/train/frame_0001.jpg",
  "width": 1920,
  "height": 1080,
  "channels": 3,
  "file_size": 123456,
  "sha256": "...",
  "split": "train",
  "source_group": "camera_01",
  "capture_group": null,
  "annotations": [],
  "metadata": {}
}
```

## 4.2 Object annotation record

``` json
{
  "object_id": "stable-object-id",
  "image_id": "image-id",
  "class_id": 0,
  "class_name": "person",
  "bbox_xyxy": [100.0, 120.0, 300.0, 500.0],
  "polygon": [[100.0, 120.0], [300.0, 120.0], [300.0, 500.0]],
  "mask_ref": null,
  "annotation_type": "polygon",
  "group_id": null,
  "source_annotation_id": "optional-original-id",
  "source_file": "labels/frame_0001.json",
  "attributes": {},
  "diagnostics": []
}
```

Canonical conventions: - Bounding boxes are pixel coordinates in `xyxy`
format. - Polygon coordinates are pixel coordinates in image space. -
Masks are binary or encoded references, not duplicated as large arrays
in JSON. - Class IDs are normalized to a contiguous internal index,
while original IDs are retained. - Every object links to its source
annotation record for traceability. - Stable IDs should be reproducible
across runs when source content and annotation identity have not
changed.

## 4.3 Findings schema

Every detected issue must use a consistent record:

``` json
{
  "finding_id": "stable-finding-id",
  "category": "structural | annotation | visual | distribution | leakage | model",
  "type": "bbox_out_of_bounds",
  "severity": "critical | high | medium | low | info",
  "confidence": 0.99,
  "image_id": "image-id",
  "object_id": "optional-object-id",
  "class_name": "person",
  "evidence": {
    "measured_value": 1.2,
    "threshold_or_reference": 1.0,
    "method": "bbox_geometry_validator"
  },
  "explanation": "Bounding box extends beyond the image boundary.",
  "recommended_action": "Review source annotation.",
  "status": "new",
  "review_decision": null
}
```

Severity describes urgency, not certainty. Confidence describes how
strongly the method supports the finding. Keep these separate.

------------------------------------------------------------------------

# 5. Analysis engine: modules and capabilities

## Module A --- Ingestion and structural validation

Run this module first. It should be deterministic, fast, and work
without GPU.

### Checks

-   Image file missing or unreadable.
-   Corrupt/truncated image.
-   Unsupported image format.
-   Annotation file missing.
-   Annotation references missing image.
-   Image dimensions in annotation disagree with actual image
    dimensions.
-   Empty annotation file.
-   Invalid XML/JSON.
-   Unknown class or class ID outside configured range.
-   NaN/Inf values.
-   Negative or zero box width/height.
-   Box outside image boundary.
-   Polygon with too few points.
-   Polygon with self-intersection or zero area.
-   Duplicate object IDs where IDs are expected to be unique.
-   Unsupported shape type.
-   Multiple annotations resolving to the same object unexpectedly.
-   Image has no annotation (flag only; may be valid negative sample).
-   Annotation file has no objects (flag only; may be valid negative
    sample).

### Output

A structural validation report with counts by severity and exact source
file, image, object, and parser location. Critical parsing errors must
not prevent analysis of unrelated valid records.

------------------------------------------------------------------------

## Module B --- Dataset statistics and class balance

Calculate at image and object level:

-   Total images and total annotated objects.
-   Images per split and source group.
-   Objects per class.
-   Images containing each class.
-   Class co-occurrence matrix.
-   Objects per image.
-   Bounding-box width, height, area, aspect ratio, and relative image
    area.
-   Object size buckets (small/medium/large), with thresholds
    configurable and normalized to image dimensions.
-   Image resolution and aspect-ratio distribution.
-   Empty/negative images.
-   Class distribution per split and source group.
-   Annotation density and object count distribution.

Show raw counts and percentages together. Do not report class balance
based only on object counts: image frequency and co-occurrence matter.

------------------------------------------------------------------------

## Module C --- Duplicate, near-duplicate, and split leakage detection

Use several independent methods:

1.  SHA-256 exact file hash.
2.  Perceptual hash (pHash/dHash) for resized/recompressed copies.
3.  Image embedding similarity for visually similar frames/scenes.
4.  Optional video/frame grouping when timestamps or sequence names
    exist.

Detect: - Exact duplicate files. - Same image saved with a different
encoding. - Near-identical images with small crop/brightness changes. -
Burst or adjacent video frames. - Similar images crossing train/val/test
boundaries.

Important behavior: - Produce duplicate groups, not just a flat list. -
Show the similarity method and threshold. - Treat similarity thresholds
as configurable and empirically calibrated. - Never auto-delete. - Flag
split leakage separately from ordinary redundancy. - Allow a user to
mark a group as legitimate (e.g. different labels or intentional
repeated views).

------------------------------------------------------------------------

## Module D --- Visual embeddings and representation space

Use a pretrained image encoder to represent images and object crops.

### Recommended baseline

-   DINOv2 as the initial general-purpose visual feature extractor.
-   Support CPU and CUDA.
-   Pin model identifier and model revision in the run manifest.
-   Keep the encoder interface pluggable so a domain-specific encoder
    can be tested later.

### Extract two levels of embeddings

**Image-level embedding** - Represents the whole image and helps
identify scene/source/domain similarity. - Useful for duplicate
candidates, scene clusters, and domain shift.

**Object-level embedding** - Crop each annotated object using its
bounding box. - Add configurable padding around the crop. - For
segmentation, optionally mask the crop background. - Produce a context
crop that includes the object and surrounding scene. - Store object-crop
and context embeddings separately.

Why two object representations: - Masked crops focus on object
appearance. - Context crops retain scene clues and can reveal
camera/environment dependence. - A class may legitimately contain
different appearances; the two representations help distinguish object
variation from context variation.

### Cache

Cache embeddings using a key derived from: - image content hash; -
annotation geometry hash; - crop/padding configuration; - encoder name
and revision; - preprocessing version.

Do not recompute unchanged embeddings. If only labels change but image
pixels do not, image-level embeddings remain reusable; object embeddings
may need recomputation if crop geometry changes.

### Important caveat

Embeddings measure visual similarity under a chosen encoder. They do not
prove semantic correctness. A model may group objects by background,
camera, color, or pose rather than class semantics. Reports must display
representative images and nearest neighbors.

------------------------------------------------------------------------

## Module E --- Intra-class consistency, clustering, and outlier candidates

For each class: - Build object-level embedding neighborhoods. - Compute
k-nearest-neighbor cosine distances. - Run HDBSCAN or DBSCAN where
appropriate. - Calculate local outlier factor (LOF) as an optional
detector. - Identify isolated points and small unusual clusters. -
Identify subclusters within a class. - Compare object-only and
context-aware results.

### Findings

-   `isolated_object_candidate`
-   `small_visual_subgroup`
-   `possible_class_inconsistency`
-   `context_dominated_cluster`
-   `embedding_neighborhood_disagreement`

### What the tool must show

For every candidate: - Source image and crop. - Class label. - Nearest
same-class neighbors. - Nearest cross-class neighbors. - Distance/score
and method. - Cluster ID. - Whether object-only and context embeddings
agree. - A clear note: "Review candidate; not a confirmed annotation
error."

### Avoid false conclusions

A rare pose, lighting condition, occlusion, unusual camera, or small
object can be a valid sample. The report should not use "wrong label"
unless a stronger source of evidence exists.

------------------------------------------------------------------------

## Module F --- Cross-class similarity and class-definition ambiguity

Find objects whose nearest visual neighbors belong to other classes.

Analyze: - Cross-class nearest-neighbor similarity. - Confusion between
class clusters. - Class overlap in embedding space. - Whether class
definitions may be visually ambiguous. - Whether a class is a broad
superclass while another is a subtype.

Keep two separate signals: 1. **Embedding similarity:** visual closeness
in representation space. 2. **Model confusion:** actual prediction
confusion from a trained model.

A high embedding similarity is a review clue, not proof that labels are
wrong. Show examples side-by-side and allow a reviewer to classify the
issue as valid similarity, class-definition ambiguity, or annotation
error.

------------------------------------------------------------------------

## Module G --- Bounding-box geometry quality

For every box, compute: - Width, height, area, aspect ratio. - Relative
area against image dimensions. - Distance to image borders. - Border
clipping indicator. - Box overlap with other boxes. - IoU between
same-class boxes and cross-class boxes. - Containment/nesting
relationships. - Extremely thin or tiny box candidates. - Unusually
large box candidates. - Distribution deviations per class and source
group.

Potential findings: - `zero_area_bbox` - `bbox_out_of_bounds` -
`extreme_aspect_ratio` - `tiny_object_candidate` -
`unexpected_box_overlap` - `duplicate_or_nested_box_candidate`

Use robust statistics (median, MAD, quantiles) rather than mean/std
alone when distributions are heavy-tailed. Do not assume an unusual
aspect ratio is wrong; classes such as poles, bicycles, or partially
visible objects can be naturally unusual.

------------------------------------------------------------------------

## Module H --- Instance segmentation quality

This module applies only when polygon or mask annotations exist.

### Geometry and topology

-   Empty masks.
-   Zero-area or degenerate polygons.
-   Too few polygon points.
-   Self-intersecting polygons.
-   Polygon outside image bounds.
-   Disconnected components.
-   Number of connected components.
-   Mask area and relative image area.
-   Perimeter, compactness, and contour complexity.
-   Thin structures and narrow regions.
-   Holes, if the format supports them.
-   Polygon simplification sensitivity.
-   Mask-to-box consistency.

### Inter-instance relationships

-   Overlap between masks.
-   Same-class instance touching/merging candidates.
-   Different-class overlap candidates.
-   Duplicate masks.
-   Implausible containment.
-   Instance separation consistency.

### Boundary review

Generate optional overlays showing: - original image; - mask fill; -
contour; - bounding box; - object ID and class; - overlap with other
instances.

If a model prediction is available, calculate mask IoU and boundary
distances between prediction and annotation. Model disagreement is a
review signal, not a definitive annotation defect.

------------------------------------------------------------------------

## Module I --- Dataset coverage and visual diversity

This module identifies whether the dataset represents a sufficiently
broad range of visual conditions.

### Coverage dimensions

-   Object scale.
-   Viewpoint and pose.
-   Occlusion.
-   Lighting and time-of-day appearance.
-   Weather/visibility, if visually inferable.
-   Camera/source.
-   Indoor/outdoor or scene type.
-   Background/context.
-   Image resolution and compression quality.
-   Crowding and object density.

### Implementation strategy

Use a layered approach:

1.  **Known metadata first:** directory names, camera IDs, timestamps,
    user-provided tags, CVAT task metadata.
2.  **Measurable visual properties:** brightness, contrast, blur,
    resolution, object size, occlusion proxies, crowding.
3.  **Pretrained attribute classifiers or vision-language models:**
    optional suggestions only; expose model and confidence.
4.  **Human confirmation:** allow users to correct or confirm inferred
    attributes.

Do not claim precise weather, location, identity, or semantic scene
attributes from raw embeddings alone.

### Coverage report

For each class and source group: - distribution by attribute; -
underrepresented combinations; - missing combinations; - overrepresented
conditions; - examples from each bucket; - confidence/source of each
attribute.

Example insight: "Class `person` has many medium/large objects from
camera A, but few small objects from camera B. This is a coverage
observation, not proof of a training defect."

------------------------------------------------------------------------

## Module J --- Domain and source bias analysis

Analyze whether dataset composition is strongly tied to source, camera,
location, or collection period.

Inputs: - user-defined source groups; - folder hierarchy; - filename
patterns; - optional CSV metadata mapping image path to
source/camera/time; - image-level and context embeddings.

Capabilities: - Class frequency by source. - Object size and image
quality by source. - Embedding clusters by source. - Train/val/test
source composition. - Source predictability from embeddings as a
diagnostic (optional classifier). - Domain-shift candidates between
train and validation/test. - Class/source confounding (e.g. one class
appears almost exclusively in one camera).

Warnings: - Unequal source counts do not automatically mean harmful
bias. - A source classifier can learn incidental background features. -
A detected shift requires review and, ideally, model evaluation by
source.

------------------------------------------------------------------------

## Module K --- Annotation policy consistency

This is a high-value extension beyond visual outlier detection.

Look for patterns suggesting annotators applied inconsistent rules: -
Some objects are annotated while visually similar objects are omitted. -
Partially visible objects are treated inconsistently. - Truncated
objects are boxed differently. - One class is split into subtypes in
some images but not others. - Overlapping instances are merged in some
images but separated in others. - Segmentation boundaries follow
different conventions. - Small-object annotation thresholds vary.

Without annotator metadata, detect statistical candidates only. If
annotation author/worker metadata exists, compare patterns by annotator,
task, or time period without treating differences as proof of individual
error.

Provide a policy-audit report with paired examples and a reviewer
decision.

------------------------------------------------------------------------

## Module L --- Model-assisted label audit (optional)

This module is activated only when the user supplies a trained model or
inference results.

### Detection

Compare model predictions with ground truth using configurable
confidence and IoU matching. Surface: - possible missing object
(prediction without matching annotation); - possible extra annotation
(annotation without matching prediction); - possible wrong class; - poor
localization; - duplicate predictions; - systematic class confusion; -
performance by object size and source group.

Use a matching algorithm that handles multiple objects, not a naive
one-to-one greedy match where it can distort results. Record confidence
thresholds, IoU thresholds, model hash, and inference configuration.

### Segmentation

Compare predicted masks and annotated masks using: - mask IoU; - Dice; -
boundary F-score or boundary distance; - connected-component
differences; - per-instance matching.

### Cleanlab integration

Provide an optional adapter to Cleanlab's object-detection label issue
workflow if the installed version and task format support it. Pin and
test the supported version. Do not make Cleanlab a hard dependency for
the core application.

### Model disagreement is not ground truth

A model can be wrong, biased, undertrained, or out of domain. Every
model-assisted finding must display the model identity and thresholds
and remain reviewable by a human.

------------------------------------------------------------------------

## Module M --- Hard-example mining

Rank samples that are informative for debugging or future training.

Signals: - false positives; - false negatives; - poor localization; -
class confusion; - low confidence; - high uncertainty; - rare but valid
visual conditions; - high loss, if available; - high disagreement among
model checkpoints or augmentations; - underrepresented
class/source/scale combinations.

Produce separate queues: - annotation-review candidates; - model-failure
candidates; - rare-coverage candidates; - difficult-but-valid examples.

Do not collapse all candidates into one list without explaining the
reason.

------------------------------------------------------------------------

## Module N --- Active-learning shortlist

When unlabeled images are available, recommend which images to annotate
next.

Selection criteria: - uncertainty; - diversity in embedding space; -
class/condition coverage gaps; - novelty relative to the labeled set; -
expected annotation effort; - user-defined source priorities.

Use a configurable selection strategy such as: - uncertainty sampling; -
diversity sampling (k-center or clustering); - hybrid uncertainty +
diversity; - coverage-aware selection.

Output: - ranked image list; - selection reason; - estimated redundancy
with already labeled data; - predicted class/condition coverage benefit
(clearly labeled as estimate); - export package compatible with the
user's annotation workflow.

The first version should export image lists and folders. Direct CVAT API
integration is a later optional adapter, not a prerequisite.

------------------------------------------------------------------------

## Module O --- Dataset versioning and regression

Every analysis run creates an immutable manifest containing: - dataset
fingerprint; - image hashes; - annotation hashes; - parser and schema
version; - configuration; - model/encoder identifiers; - package
versions; - timestamp; - analysis status.

Compare two versions: - added/removed/changed images; -
added/removed/changed objects; - class distribution changes; -
source/split changes; - duplicate/leakage changes; - new structural
errors; - new visual outlier candidates; - geometry/mask distribution
changes; - embedding drift (only when encoder and preprocessing are
compatible).

Provide regression alerts such as: - "New version has 12 additional
out-of-bounds boxes." - "Validation split now contains near-duplicates
from training." - "Class X decreased by 30%." - "Source group B is
absent from validation."

Never compare embedding distances across different encoder revisions as
if they were directly equivalent.

------------------------------------------------------------------------

## Module P --- Existing model evidence and dataset-slice analysis

This module is optional and consumes artifacts that already exist. It
does not launch training, change hyperparameters, or modify model files.

### Supported inputs

- Existing prediction files with image IDs/paths and class/box/mask data.
- Existing evaluation summaries with metric definitions and evaluation
  dataset fingerprints.
- Existing per-class, per-size, or per-source metrics.
- Experiment metadata supplied by the user, such as model version,
  confidence threshold, image size, and evaluation configuration.

### Analysis

1. Validate that prediction records can be mapped to canonical images.
2. Match predictions to annotations using a documented IoU/matching
   policy when the necessary fields exist.
3. Summarize possible missed objects, extra predictions, class
   disagreements, and localization disagreements.
4. Summarize existing metrics by class, object size, or source only when
   the required metadata and denominators are available.
5. Compare two existing evaluation summaries only when their evaluation
   datasets, metric definitions, and procedures are compatible.
6. Explain missing or incomparable fields rather than guessing.

Every finding must identify the prediction source, model/version metadata,
matching policy, thresholds, and source annotation. Model disagreement is
a review candidate, not proof that the annotation is wrong.

**Acceptance:** the user can inspect existing model evidence and receive
a transparent report without the tool starting or managing any training
job.

------------------------------------------------------------------------

# 6. Human review experience

A useful tool must make findings easy to verify.

## 6.1 Local web report

Build a local web interface served on localhost. The initial release can
be a static HTML report with interactive filtering; later releases can
use a lightweight local API.

Required views: 1. Overview dashboard. 2. Dataset structure and parser
diagnostics. 3. Class distribution. 4. Duplicate groups. 5. Embedding
clusters and outlier candidates. 6. Detection geometry findings. 7.
Segmentation mask findings. 8. Domain/source coverage. 9. Model-assisted
audit. 10. Version comparison. 11. Review queue.

## 6.2 Finding detail

Every finding should show: - original image; - annotated object crop; -
bounding box/mask overlay; - class and object ID; - reason and
evidence; - nearest neighbors or comparison samples; - source annotation
file and line/record if available; - method, score, threshold, and model
version; - review actions.

Review decisions: - Confirmed issue. - Valid unusual sample. - Not an
issue. - Needs policy clarification. - Defer.

Review decisions must be stored separately from source labels. Export
decisions to JSONL/CSV as informational review notes. Applying approved
corrections belongs to a separate annotation/editing workflow and is not
a feature of this tool.

## 6.3 Filtering and prioritization

Filters: - severity; - confidence; - finding category/type; - class; -
split; - source/camera; - image/object; - review status; - analysis
method.

Sort by: - severity; - confidence; - rarity; - estimated impact; -
source or class.

The UI must clearly separate "high confidence structural error" from
"low confidence visual anomaly".

------------------------------------------------------------------------

# 7. Reports and outputs

Every run writes to a new run directory. Never overwrite prior reports
by default.

Suggested output:

``` text
diqp_output/
├── runs/
│   └── 2026-12-07_203000_ab12cd/
│       ├── manifest.json
│       ├── config.resolved.yaml
│       ├── summary.json
│       ├── findings.jsonl
│       ├── images.parquet
│       ├── objects.parquet
│       ├── class_statistics.csv
│       ├── duplicate_groups.json
│       ├── clusters.json
│       ├── embedding_index/
│       ├── thumbnails/
│       ├── overlays/
│       └── report/
│           └── index.html
├── cache/
└── project.sqlite
```

Required outputs: - HTML report. - Machine-readable JSON summary. -
JSONL findings. - CSV exports for images, objects, class statistics, and
review queues. - Optional Parquet for large datasets. - Optional
annotated thumbnails/overlays. - Run manifest and resolved
configuration.

The summary must include: - counts by finding category and severity; -
parser coverage and parse errors; - classes and splits; - analysis
modules completed/skipped; - runtime and compute device; - model/encoder
identifiers; - known limitations.

------------------------------------------------------------------------

# 8. Quality scoring philosophy

Avoid one global score as the primary result.

Use independent dimensions:

1.  Structural integrity.
2.  Annotation geometry integrity.
3.  Visual consistency candidates.
4.  Class and source coverage.
5.  Redundancy and leakage.
6.  Segmentation integrity.
7.  Model agreement (if available).
8.  Model performance impact (if experiments exist).

Each dimension should show: - measured indicators; -
numerator/denominator; - threshold; - confidence; - limitations; - trend
compared with prior dataset version.

If a user requests a summary score, provide a configurable score only as
a secondary convenience. Always expose the formula and weights. Do not
compare scores across materially different configurations or
parser/encoder versions without warning.

Recommended labels: - **Verified error:** deterministic structural
violation. - **Strong review candidate:** multiple independent signals
support review. - **Review candidate:** one heuristic or model signal. -
**Coverage observation:** distribution gap, not an error. -
**Informational:** descriptive statistic.

------------------------------------------------------------------------

# 9. Architecture

## 9.1 Recommended architecture

``` text
CLI / Local Web UI
        |
Project Manager + Config Validator
        |
Dataset Discovery
        |
Format Adapter Layer
(LabelMe JSON | VOC XML | COCO | YOLO | CVAT/custom XML)
        |
Canonical Dataset Store
        |
+-------------------- Analysis Orchestrator --------------------+
| Structural | Statistics | Duplicates | Geometry | Masks       |
| Embeddings | Clustering | Coverage   | Domain   | Policy       |
| Model Audit| Hard Mining| Active Learning | Version Compare   |
+---------------------------------------------------------------+
        |
Findings Store + Run Manifest + Cache
        |
HTML Report / CSV / JSONL / Review Export / Optional CVAT Adapter
        |
Optional Existing-Prediction / Existing-Metrics Import Adapter
```

## 9.2 Technology recommendation

Prefer a modular Python application. The first release must work in a
project-local virtual environment and must support a CPU-only installation:

-   Python 3.11 (use Python 3.11.x consistently for the initial release).
-   Typer for CLI.
-   Pydantic for configuration and schemas.
-   Pillow and OpenCV for image processing.
-   lxml for XML parsing.
-   jsonschema or Pydantic validation for JSON inputs.
-   pycocotools for COCO mask support where available.
-   Shapely for polygon geometry.
-   NumPy and pandas.
-   PyArrow for Parquet.
-   PyTorch and torchvision for embedding inference.
-   DINOv2 as the first embedding backend.
-   scikit-learn for neighbors and baseline clustering.
-   HDBSCAN as an optional dependency.
-   imagehash for perceptual hashing.
-   SQLite for project metadata/review state.
-   Jinja2 plus Plotly for reports.
-   FastAPI only when the interactive local application needs an API.

Keep dependencies optional by feature group. A user who only wants
parsing and structural validation should not need to install PyTorch,
CUDA, or HDBSCAN.

## 9.3 Suggested repository structure

``` text
dataset-intelligence/
├── pyproject.toml
├── README.md
├── docs/
│   ├── architecture.md
│   ├── formats.md
│   ├── findings.md
│   └── validation_strategy.md
├── src/diqp/
│   ├── cli.py
│   ├── config/
│   ├── core/
│   │   ├── schemas.py
│   │   ├── manifest.py
│   │   ├── findings.py
│   │   └── orchestrator.py
│   ├── adapters/
│   │   ├── base.py
│   │   ├── labelme_json.py
│   │   ├── voc_xml.py
│   │   ├── custom_xml.py
│   │   ├── coco.py
│   │   ├── yolo_detect.py
│   │   ├── yolo_segment.py
│   │   └── cvat.py
│   ├── analysis/
│   │   ├── structural.py
│   │   ├── statistics.py
│   │   ├── duplicates.py
│   │   ├── embeddings.py
│   │   ├── clustering.py
│   │   ├── geometry.py
│   │   ├── segmentation.py
│   │   ├── coverage.py
│   │   ├── domain.py
│   │   ├── policy_consistency.py
│   │   ├── model_audit.py
│   │   ├── hard_examples.py
│   │   ├── active_learning.py
│   │   ├── versioning.py
│   │   └── impact.py
│   ├── storage/
│   │   ├── cache.py
│   │   ├── database.py
│   │   └── artifacts.py
│   ├── review/
│   ├── reporting/
│   └── integrations/
│       ├── cleanlab_adapter.py
│       ├── cvat_adapter.py
│       └── yolo26_adapter.py
├── tests/
│   ├── fixtures/
│   ├── adapters/
│   ├── analysis/
│   ├── integration/
│   └── golden_reports/
└── examples/
```

The implementation agent may adjust names but must preserve module
boundaries and contracts.

------------------------------------------------------------------------

# 10. CLI design

Implement these commands incrementally.

```bash
diqp init /path/to/dataset --workspace /path/to/DIQ-workspace
diqp inspect /path/to/dataset --workspace /path/to/DIQ-workspace
diqp scan /path/to/dataset --workspace /path/to/DIQ-workspace
diqp analyze /path/to/dataset --workspace /path/to/DIQ-workspace
diqp report /path/to/dataset --workspace /path/to/DIQ-workspace
diqp review /path/to/dataset --workspace /path/to/DIQ-workspace
diqp compare RUN_A RUN_B --workspace /path/to/DIQ-workspace
diqp export-review /path/to/dataset --workspace /path/to/DIQ-workspace
diqp audit-predictions /path/to/dataset --predictions /path/to/predictions --workspace /path/to/DIQ-workspace
diqp select-unlabeled /path/to/unlabeled --budget 500 --workspace /path/to/DIQ-workspace
diqp split-report /path/to/dataset --workspace /path/to/DIQ-workspace
diqp plan-splits /path/to/dataset --strategy group-stratified --group-by camera_id --workspace /path/to/DIQ-workspace
```

### Command semantics

-   `init`: create a starter configuration inside the separate DIQ workspace (never inside the dataset root). Require or resolve a workspace path outside the source dataset.
-   `inspect`: identify format, summarize directory structure, show
    parser candidates.
-   `scan`: parse and run structural validation only.
-   `analyze`: execute enabled analysis modules.
-   `report`: render or rebuild report from existing run artifacts.
-   `review`: open local review UI.
-   `compare`: compare two immutable runs/dataset versions.
-   `export-review`: export selected findings and images/metadata
    without modifying source.
-   `audit-predictions`: run optional model-assisted comparison.
-   `select-unlabeled`: produce an active-learning shortlist.
-   `split-report`: summarize existing split metadata and possible leakage.
-   `plan-splits`: simulate and export a proposed group-aware split report; never apply it or restructure the dataset.

All commands must support `--help`, clear progress, structured logs, and
nonzero exit codes for fatal errors. Partial parse errors should be
recorded and should not abort the entire dataset unless explicitly
configured.

------------------------------------------------------------------------

# 11. Performance and scalability

The tool should work on a laptop for small datasets and scale to
hundreds of thousands of images through batching and caching.

Requirements: - Stream file discovery; avoid loading all images into
RAM. - Parse annotations incrementally. - Batch image decoding and
embedding inference. - Store embeddings as NumPy arrays or memory-mapped
arrays with an index. - Cache each analysis stage independently. -
Support CPU-only mode. - Detect available CUDA device but do not require
it. - Allow a maximum image count/sample mode for quick trials. - Allow
class-specific and split-specific analysis. - Persist progress so an
interrupted run can resume. - Avoid copying source images by default. -
Make thumbnail generation configurable. - Include runtime and throughput
metrics.

Provide two modes: - **Quick scan:** parser, structural validation,
statistics, hashes. - **Full analysis:** all configured modules,
including embeddings and clustering.

------------------------------------------------------------------------

# 12. Validation and scientific evaluation

The implementation must prove that the tool works; a successful run is
not sufficient.

## 12.1 Synthetic test datasets

Create small fixtures with known issues: - missing image; - corrupt
image; - invalid class ID; - out-of-bounds box; - zero-area box; -
malformed polygon; - empty mask; - duplicate image; - near-duplicate
image; - split leakage; - deliberately inconsistent class label; - valid
but rare viewpoint/lighting/scale examples.

For every fixture, assert the expected finding type and evidence.

## 12.2 Real-data validation

On a representative dataset: 1. Sample candidates from each finding
type. 2. Have a human reviewer label each candidate as true issue, valid
unusual sample, or uncertain. 3. Calculate precision for each detector.
4. Measure review yield: fraction of reviewed candidates that lead to a
useful correction or policy clarification. 5. Track false-positive rate
and time per reviewed finding. 6. Tune thresholds using a calibration
set, not the final test set.

Do not promise recall unless there is a reliable ground-truth audit set.

## 12.3 Embedding/clustering validation

Compare: - image-level vs object-level embeddings; - masked object vs
unmasked crop; - object-only vs context crop; - KNN vs LOF vs HDBSCAN; -
at least two embedding backbones if feasible.

Use human-labeled pairs or reviewed clusters to assess whether nearest
neighbors and outlier candidates are useful.

## 12.4 Model impact validation

Use fixed splits and controlled training experiments. Report per-class
and per-domain metrics. Do not claim that a dataset cleaning action
improved a model unless the experiment isolates that action and the
result is repeatable enough to be meaningful.

------------------------------------------------------------------------

# 13. Roadmap and implementation order

Do not attempt every module in one coding pass. Deliver working vertical
slices.

## Phase 0 --- Foundation

-   Repository, package, CLI.
-   Pydantic config and canonical schemas.
-   Adapter interface.
-   Run manifest and output directories.
-   Logging and tests.

**Acceptance:** `diqp inspect` identifies the dataset and prints a clear
format diagnosis without changing source data.

## Phase 1 --- Multi-format ingestion and deterministic checks

-   LabelMe JSON.
-   Pascal VOC XML.
-   Custom XML mapping mechanism.
-   COCO JSON.
-   YOLO detection.
-   YOLO segmentation.
-   Structural validation.
-   Dataset statistics.

**Acceptance:** fixtures for every adapter parse to equivalent canonical
records for equivalent annotations. Parser errors are actionable.

## Phase 2 --- Duplicate and geometry analysis

-   SHA-256.
-   pHash.
-   Bounding-box geometry.
-   Polygon/mask geometry.
-   Split leakage candidates.
-   CSV/JSON/HTML reports.

**Acceptance:** synthetic known issues are found with correct evidence
and source references.

## Phase 3 --- Visual representation and clustering

-   DINOv2 backend.
-   Image/object/context crops.
-   Embedding cache.
-   KNN similarity.
-   HDBSCAN/LOF optional modules.
-   Neighbor gallery and review queue.

**Acceptance:** a user can inspect a candidate and see its image, object
crop, neighbors, class, score, and explanation.

## Phase 4 --- Coverage, domain, and annotation policy

-   Source metadata mapping.
-   Coverage metrics.
-   Domain shift diagnostics.
-   Cross-class similarity.
-   Annotation policy consistency candidates.

**Acceptance:** report distinguishes measured metadata from inferred
attributes and shows evidence.

## Phase 5 --- Interactive review and optional CVAT workflow

-   Local review UI.
-   Review decisions.
-   Export review packages.
-   Optional CVAT import/export integration after validating actual
    API/export versions.

**Acceptance:** reviewer decisions persist and can be exported without
altering original dataset files.

## Phase 6 --- Model-assisted audit and hard examples

-   Prediction ingestion.
-   Detection matching.
-   Segmentation mask comparison.
-   Optional Cleanlab adapter.
-   Hard-example queues.

**Acceptance:** all model findings record model hash/configuration and
are explicitly marked as model-assisted candidates.

## Phase 7 --- Active learning and dataset versioning

-   Unlabeled selection.
-   Version fingerprints.
-   Run comparison.
-   Regression alerts.

**Acceptance:** the same dataset and config reproduce the same
deterministic findings, except documented nondeterministic
model/embedding operations.

## Phase 8 --- Existing model evidence (optional)

-   Import existing predictions from supported formats.
-   Import existing evaluation summaries and per-class/per-slice metrics.
-   Associate metrics with dataset fingerprints and model/config metadata.
-   Produce comparisons and slice reports without launching training.

**Acceptance:** the user can inspect existing model evidence and compare
results only when evaluation set, metric definitions, and evaluation
procedure are compatible. The tool must not start training or modify a
model.

------------------------------------------------------------------------

# 14. Definition of Done

The product is not complete merely because it can generate embeddings or
a dashboard.

A release is acceptable when:

1.  It can ingest the user's actual exported dataset format, including
    the exact `labelme_xml` variant after inspecting real sample files.
2.  It supports at least LabelMe JSON, Pascal VOC XML, COCO JSON, YOLO
    Detection, and YOLO Segmentation.
3.  It converts all supported formats into the same canonical schema.
4.  It reports structural errors with exact image and annotation
    references.
5.  It provides dataset statistics and class/split/source summaries.
6.  It detects exact and near-duplicate candidates.
7.  It analyzes bounding-box and segmentation geometry.
8.  It can extract embeddings and show same-class neighbors/outlier
    candidates.
9.  It distinguishes verified errors from heuristic candidates and model
    disagreements.
10. It generates a usable HTML report and machine-readable exports.
11. It does not mutate source files.
12. It caches expensive computations and supports CPU-only execution.
13. It has automated tests with synthetic fixtures.
14. It records configuration, versions, and provenance for every run.
15. It supports human review decisions.
16. It documents limitations and avoids unsupported quality claims.
17. Source dataset access is read-only in every command and UI workflow.
18. Python dependencies are installed in the project-local `.venv/`, not
    into system Python or an existing shared Conda environment.
19. The core product provides information and recommendations only; it
    does not apply corrections or restructure datasets.

------------------------------------------------------------------------

# 15. Instructions to the implementation agent

Build this as a maintainable product, not a single large script.

Before implementing: 1. Inspect the repository and the user's real
dataset export structure. 2. Ask for or inspect a small representative
sample of the `labelme_xml` files and their paired images. 3. Determine
whether `labelme_xml` is standard Pascal VOC XML, a LabelMe-derived XML
dialect, or a custom export. 4. Document the exact schema and coordinate
conventions. 5. Create fixtures from the real format without copying
sensitive dataset content into source control. 6. Propose the adapter
mapping and get it tested before implementing the analysis modules.

Implementation rules: - Preserve source files; all generated files go
under the configured output directory. - Every finding must be traceable
to the original image and annotation. - Use stable IDs and deterministic
operations wherever possible. - Keep parsing, canonical data, analysis,
storage, reporting, and integrations separate. - Use optional
dependencies for expensive modules. - Never hide parser assumptions. -
Never label an object "wrong" based only on embedding distance or model
disagreement. - Include tests and example commands with each phase. - Do
not implement all roadmap phases before delivering the first usable
release. - At the end of each phase, report changed files, tests run,
known limitations, and the exact next command for the user.

First deliverable should be a working Phase 0 + Phase 1: format
inspection, exact `labelme_xml` support, canonical normalization,
structural validation, statistics, and a simple HTML report. This gives
the user a useful tool before advanced AI analysis is added.

------------------------------------------------------------------------

# 16. Research and implementation references

Use primary documentation and papers when implementing each module.
Verify API compatibility against the installed package version rather
than relying on old examples.

-   **DINOv2:** Oquab et al., "DINOv2: Learning Robust Visual Features
    without Supervision," 2023. https://arxiv.org/abs/2304.07193
-   **Cleanlab:** Object detection label issue documentation.
    https://docs.cleanlab.ai/
-   **FiftyOne:** Dataset visualization, embeddings, similarity, and
    brain methods. https://docs.voxel51.com/
-   **Ultralytics:** Detection and segmentation dataset format
    documentation. https://docs.ultralytics.com/datasets/
-   **COCO API:** https://github.com/cocodataset/cocoapi
-   **CVAT documentation:** https://docs.cvat.ai/
-   **HDBSCAN documentation:** https://hdbscan.readthedocs.io/
-   **Shapely documentation:** https://shapely.readthedocs.io/

The agent should add a `docs/references.md` containing the exact API
pages, paper versions, package versions, and date checked for the
implementations actually used.

# 17. Critical design addition --- split-free datasets and split analysis

This section is normative. The tool must treat the absence of
train/validation/test folders as a normal and fully supported state.

## 17.1 Core principle

**Ingestion and dataset-quality analysis must work independently of
train/val/test assignment.**

A dataset has two distinct concepts: - **Source organization:** the
physical folder hierarchy and filenames as exported. - **Evaluation
split:** an optional logical assignment such as train, validation, or
test.

Never confuse the two. A folder named `camera_01`, `December`,
`batch_3`, or `reviewed` is not a split unless the user explicitly maps
it.

The canonical `split` field must be nullable. Use: - `null` /
`unassigned` when no split is supplied; - a recognized split value when
reliably detected or explicitly configured; - a separate `split_source`
field recording whether it came from user configuration, dataset
metadata, or a heuristic.

## 17.2 Operating modes

Provide three explicit modes:

### Mode A --- Analyze only (default)

-   Accept flat or nested unsplit exports.
-   Parse all images and annotations.
-   Run structural validation, statistics, duplicate detection,
    embeddings, clustering, geometry, coverage, and other
    split-independent analyses.
-   Do not create train/val/test directories.
-   Do not assign logical splits.
-   Report `split_status: not_provided`.

This must be the default because it is non-destructive and makes no
hidden assumptions.

### Mode B --- Respect existing splits

-   Use splits only when they are clearly defined by standard metadata,
    an explicit config, or user confirmation.
-   Support common directory names and COCO split annotations only where
    the format defines them.
-   If split detection is ambiguous, ask the user to map directories or
    provide a split manifest.
-   Preserve the original assignment and record its provenance.
-   Do not silently move or copy files.

### Mode C --- Simulate a split proposal (informational only)

-   Only run when the user explicitly asks for split analysis or a
    hypothetical split proposal.
-   Generate a proposed assignment manifest in the DIQ workspace only.
-   Show expected class/source/object distributions and leakage warnings.
-   Label the output clearly as a simulation that has not been applied.
-   Do not create folders, copy/link files, rewrite paths, or apply
    assignments. Dataset preparation is outside this product.

## 17.3 Split-independent analysis

The following modules must run even if every image has `split=null`: -
parser and structural validation; - class/object/image statistics; -
object-size and geometry statistics; - exact and near-duplicate
detection; - visual embeddings and clustering; - intra-class outlier
candidates; - cross-class similarity; - segmentation geometry; -
coverage and source/domain analysis, when metadata exists; -
annotation-policy consistency candidates; - image quality metrics (blur,
brightness, contrast, resolution); - review queue generation; - dataset
fingerprinting and version comparison.

Reports must not label a dataset "incomplete" merely because no split is
present. Show "No split metadata supplied" as informational.

## 17.4 Split proposal simulation must account for leakage

A naive random image-level split is dangerous for CCTV and other
correlated datasets. This section defines how to evaluate a hypothetical
proposal; the tool never applies it. Adjacent frames from the same video, camera burst,
capture session, or near-identical scene may land in both training and
test sets, inflating evaluation metrics.

Build a split planner that can use grouping constraints: - video ID; -
camera ID; - capture session; - timestamp window; - scene/location group
supplied by the user; - exact/near-duplicate group; - user-defined group
CSV.

### Group-aware split rules

1.  All frames from the same video should normally remain in one split.
2.  All members of an exact duplicate group must remain in one split.
3.  Near-duplicate groups should normally remain in one split or be
    explicitly reviewed.
4.  If the goal is generalization to unseen cameras, group by camera so
    cameras do not cross splits.
5.  If the goal is generalization to future time periods, use
    chronological splitting rather than random splitting.
6.  If the goal is ordinary within-camera performance, use a documented
    session/time grouping strategy to reduce adjacent-frame leakage.
7.  Never assume one grouping strategy is universally correct; ask the
    user to choose the evaluation scenario or explain the trade-off.

### Split strategies

Support: - random image-level split (only for independent images; warn
when correlation is likely); - stratified image-level split; -
group-aware split; - stratified group split where feasible; -
chronological split; - source/camera holdout split; - custom
manifest-based split.

The planner should report when the requested ratios cannot be met
because groups are indivisible or rare classes occur in too few groups.
Do not break leakage-prevention constraints silently just to hit exact
ratios.

## 17.5 Split planning algorithm

Suggested workflow:

1.  Build image-level metadata: classes present, object counts by class,
    source group, timestamp, video/session ID, dimensions, and
    duplicate-group ID.
2.  Construct indivisible groups according to the selected leakage
    constraints.
3.  Estimate class and source distributions at group level.
4.  Assign groups to train/val/test using a deterministic seeded
    optimizer or a well-tested grouped stratification method.
5.  Optimize approximate target ratios and class coverage while
    respecting hard grouping constraints.
6.  Produce a proposal manifest.
7.  Validate no forbidden group crosses splits.
8.  Show distribution differences and rare-class warnings.
9.  Ask for user confirmation.
10. Save the confirmed split manifest as a versioned artifact.

The split planner must support an "impossible constraints" result with a
clear explanation rather than producing a misleading split.

## 17.6 Split manifest

Use a portable manifest that does not require moving source files:

``` json
{
  "dataset_fingerprint": "sha256:...",
  "strategy": "group_stratified",
  "seed": 42,
  "ratios_requested": {"train": 0.70, "val": 0.20, "test": 0.10},
  "group_by": ["camera_id", "capture_session"],
  "assignments": [
    {"image_id": "img_001", "split": "train", "group_id": "session_A"},
    {"image_id": "img_002", "split": "val", "group_id": "session_B"}
  ]
}
```

The manifest must include: - dataset fingerprint; - split strategy and
seed; - group keys and constraints; - image-to-split assignments; -
achieved ratios; - per-class and per-source distributions; - warnings
and exceptions; - creation time and tool version.

If the source dataset changes, the tool must detect a stale manifest and
explain which records are new, removed, or changed.

## 17.7 Evaluation-set governance

When model-impact analysis is added: - A test set should be frozen and
changed only through an explicit versioned operation. - Do not use the
test set repeatedly to tune thresholds or choose training changes. -
Prefer a stable validation set for iteration and a held-out test set for
final evaluation. - If the dataset has only one pool of images, clearly
state that no unbiased test performance can be claimed until a
defensible holdout is created. - Keep the split manifest and evaluation
dataset fingerprint with every experiment.

## 17.8 User experience for unsplit datasets

On first scan, the dashboard should display one of: - "No split metadata
supplied --- analyzing the full dataset as one pool." - "Existing split
metadata detected --- using the configured mapping." - "Split mapping is
ambiguous --- analysis can continue, but split-specific reports are
disabled."

Do not block the user with a setup wizard just because no split exists.

In the dashboard, keep: - a global "All data" view; - optional split
filter only when split metadata exists; - an optional "Simulate split"
report action that writes only to the DIQ workspace; - clear warnings if
near-duplicates or correlated groups would cross proposed splits. Never
provide a button to apply the proposal.

## 17.9 Acceptance tests for unsplit input

Add fixtures: 1. Flat folder with paired images and XML. 2. Nested
folders by camera, no split names. 3. One folder named `train` but user
marks it as a source folder, not a split. 4. Dataset with no metadata
and no source grouping. 5. Dataset with video/session metadata and no
split. 6. Dataset with duplicate groups that make requested ratios
infeasible.

Acceptance: - All fixtures can be scanned and analyzed without split
assignment. - No source files are moved or renamed. - No split is
invented in analyze-only mode. - Reports accurately show split status. -
Split simulation is opt-in and reproducible. - Group leakage constraints
are evaluated and included in the proposal report; nothing is applied.

------------------------------------------------------------------------

# 18. Revised first-run experience

Create or choose a workspace outside the source dataset, then initialize
its project configuration:

```bash
diqp init /path/to/export --workspace /path/to/DIQ-workspace
diqp inspect /path/to/export --workspace /path/to/DIQ-workspace
```

It should answer what image and annotation files were found, the detected
format/schema and confidence, whether image/annotation pairs resolve,
which classes are present, whether the source is flat/nested/mixed,
whether split metadata exists, which source groups are available, and
which analyses can run immediately.

Then:

```bash
diqp analyze /path/to/export --workspace /path/to/DIQ-workspace
```

This command must work when no train/validation/test split exists. It
creates a report in the DIQ workspace and does not modify the input.

Optional informational split analysis:

```bash
diqp split-report /path/to/export
diqp plan-splits /path/to/export --strategy group-stratified --group-by camera_id
```

`plan-splits` writes a simulation/proposal to the configured output
workspace only. There is no `apply-split-plan` command in this product.
The tool does not create split folders, copy or symlink files, or rewrite
paths and annotations.

------------------------------------------------------------------------

# 19. Revised Definition of Done additions

The release is not acceptable unless: - An unsplit flat dataset is a
fully supported input. - The canonical split field can be null. - Every
split-dependent module degrades gracefully when splits are absent. -
Analyze-only mode never creates splits. - Split planning is opt-in,
reproducible, and group-aware. - The tool detects or accepts
duplicate/video/session groups to prevent leakage. - Split plans are
reviewable manifests and do not mutate source data by default. - Reports
distinguish source folder hierarchy from logical split assignment.

# 20. Final input contract --- image and XML in the same directory

This section overrides any ambiguity in earlier example layouts and is
mandatory for the first implementation.

## 20.1 Expected primary input

The user's normal export is expected to look like:

``` text
dataset_export/
├── image_001.jpg
├── image_001.xml
├── image_002.jpg
├── image_002.xml
├── image_003.jpg
├── image_003.xml
└── ...
```

The image and XML annotation are siblings in the same directory and
share the same basename. The dataset may optionally contain nested
directories:

``` text
dataset_export/
├── camera_01/
│   ├── image_001.jpg
│   ├── image_001.xml
│   └── image_002.jpg
│       image_002.xml
└── camera_02/
    ├── image_001.jpg
    └── image_001.xml
```

The tool must recursively scan by default and preserve the relative
directory as source metadata. It must not mistake `camera_01` or
`camera_02` for train/val/test.

## 20.2 Pairing algorithm

For each directory independently: 1. Enumerate supported image files. 2.
Enumerate XML files. 3. Normalize each stem for matching
(case-insensitive comparison may be configurable; preserve original
spelling). 4. Pair files only when the parent relative directory and
normalized stem match. 5. Detect ambiguous cases, including multiple
image extensions with the same stem. 6. Record unmatched images and
unmatched XML files. 7. Parse the XML only after the pair mapping is
recorded. 8. Validate XML-referenced image filename/dimensions against
the actual paired image. 9. Store exact relative paths in the canonical
dataset.

Do not use basename-only global matching: two camera directories may
legitimately contain the same frame filename.

## 20.3 Negative images and incomplete pairs

An image without XML may be: - a valid negative image with no objects; -
an image whose annotation was omitted; - an incomplete export.

The tool cannot know which interpretation is correct from the missing
file alone. Report it as a reviewable state and allow the user to mark
the image as an intentional negative sample.

An XML without an image is a stronger export-integrity problem and
should be reported clearly.

## 20.4 XML schema discovery

The label `labelme_xml` is not enough to identify the actual XML
dialect. On `inspect`, show: - root element; - common child elements; -
representative object/shape fields; - coordinate fields; - class-name
fields; - image filename/dimension fields; - whether polygons or only
boxes are represented.

If the schema is not recognized, generate a sanitized structure preview
and request a mapping/configuration. Do not guess the meaning of XML
tags.

## 20.5 Required inspect summary

Example:

``` text
Dataset: /data/my_export
Images found: 12,450
XML files found: 12,438
Matched image/XML pairs: 12,430
Images without XML: 20
XML without image: 8
Ambiguous pairs: 0
Nested source directories: 4
Train/val/test metadata: not supplied
Detected annotation schema: custom XML (mapping required)
```

Numbers above are illustrative only.

## 20.6 Acceptance tests

The implementation must test: - image/XML sibling pairs; - image without
XML; - XML without image; - same basename in different subdirectories; -
same stem with `.jpg` and `.png` in one directory; - uppercase/lowercase
extensions; - XML `imagePath` inconsistent with the actual paired
image; - nested camera directories; - a flat dataset with no
train/val/test; - custom XML schema requiring explicit mapping.

The first usable release is not accepted until the user's real XML
sample and paired image pass these tests.


------------------------------------------------------------------------

# 21. Mandatory product definition --- an informational, read-only tool

This section is normative and overrides any earlier wording that could be
interpreted as permission to modify a dataset or execute a training
workflow.

## 21.1 What the product is

Build a **Dataset Intelligence & Quality Tool (DIQ)**. Its job is to help
a computer-vision practitioner understand a dataset before training,
while reviewing a dataset, or when investigating model behavior.

The tool should answer questions such as:

- What exactly is inside this dataset folder?
- How many images, annotations, objects, classes, and source groups are
  present?
- Which annotation format and XML schema are being used?
- Are image/annotation pairs missing, ambiguous, corrupt, or inconsistent?
- Which classes dominate the dataset, and which classes have very few
  examples or objects?
- What are the image-size, aspect-ratio, object-size, and bounding-box
  distributions?
- Are exact duplicates or visually similar images present?
- Are there suspiciously unusual samples within a class?
- Do objects assigned to the same class appear to form multiple visual
  subgroups?
- Are some classes visually similar enough to deserve a human policy
  review?
- Are some cameras, scenes, lighting conditions, viewpoints, or other
  known sources underrepresented?
- Are there potential annotation geometry problems, such as boxes outside
  image boundaries, tiny boxes, degenerate polygons, or inconsistent
  shapes?
- Which samples should a human inspect first, and what evidence supports
  that recommendation?
- When existing predictions are supplied, where do predictions and
  annotations disagree?

The output is information: summaries, charts, tables, image galleries,
findings, comparisons, limitations, and suggested next actions.

## 21.2 What the product is not

The core product must not:

- edit XML, JSON, TXT, YAML, image files, masks, or any source annotation;
- rename, move, delete, overwrite, or reorganize source files;
- automatically add, remove, or change object annotations;
- automatically change class names or class IDs;
- create or apply train/validation/test folders or split assignments;
- copy or symlink a dataset into a new training structure;
- launch YOLO, PyTorch, or another model-training job;
- fine-tune, export, or replace model weights;
- write changes back to CVAT or another annotation platform;
- upload the dataset or embeddings to a remote service by default.

Do not add buttons named **Fix**, **Repair**, **Apply**, **Relabel**,
**Move**, **Delete**, **Train**, or **Sync to CVAT** in the first release.
If a future product direction requires one of these operations, it must be
implemented as a separate explicitly requested tool with its own safety,
confirmation, backup, and audit requirements. It is not part of this
information tool.

## 21.3 Read-only source contract

Treat the input dataset as immutable and read-only.

1. The scanner may open and read source directories and files.
2. The scanner may compute hashes, metadata, thumbnails, embeddings, and
   temporary caches, but only under the configured DIQ output/workspace
   directory.
3. Never create `.diq/`, cache, thumbnail, report, or database folders
   inside the source dataset unless the user explicitly selected that
   directory as the tool's output directory. The default output location
   must be separate from the source.
4. Never write a temporary file next to an image or annotation.
5. Never update source file timestamps intentionally.
6. Do not follow symlinks outside the selected dataset root by default.
   Report skipped external symlinks. Provide an explicit opt-in setting
   only if a later use case requires following them.
7. Before and after a scan, optionally compare source file count and
   metadata fingerprints to detect accidental mutation during development.
8. Add automated tests that hash fixture files before and after every
   command and assert that the hashes and relative paths are unchanged.

All generated outputs must be written to a separate path, for example:

```text
DIQ-workspace/
├── project.yaml
├── runs/
│   └── <run_id>/
│       ├── manifest.json
│       ├── summary.json
│       ├── findings.jsonl
│       ├── statistics/
│       ├── charts/
│       ├── thumbnails/
│       └── report/
│           └── index.html
├── cache/
└── diq.sqlite
```

The user may choose the workspace location, but it must always be
outside the source dataset root. Resolve both paths before execution and
reject the configuration if the workspace is the same as, or a child of,
the source dataset directory. A safe default is a dedicated folder under
the user's home/application-data directory, keyed by a project name or
dataset fingerprint. If the workspace is placed inside the code
repository, it must be ignored by Git. Never put generated output,
configuration, cache, SQLite databases, or thumbnails inside the input
dataset directory.

## 21.4 Information categories and how to present them

Every displayed item must be classified so that users do not confuse a
measurement with a guess.

| Category | Meaning | Example |
|---|---|---|
| **Measured fact** | Directly computed from files or parsed annotations | 4,200 images; 7,850 objects; image width distribution |
| **Verified structural issue** | A deterministic rule is violated | XML cannot be parsed; box coordinate is outside image bounds |
| **Statistical observation** | A distribution or unusual frequency is measured | Class A has 68% of all objects |
| **Heuristic review candidate** | A method suggests that a sample deserves inspection | Object embedding is far from its same-class neighbors |
| **Model disagreement** | Existing model output differs from the annotation | Model predicts another class with high confidence |
| **Recommendation** | A human-oriented next step based on evidence | Review the 18 rare samples from camera 4 |
| **Unknown / not assessed** | Required metadata or a supported method is unavailable | Lighting condition cannot be measured reliably |

Each finding must include, where applicable:

- stable finding ID;
- finding category and type;
- source image path and annotation path;
- object ID/class ID/class name;
- measurement, score, or observed value;
- method and algorithm version;
- threshold/configuration used;
- confidence or evidence strength, with a clear definition;
- comparison context (for example, same-class neighbors);
- plain-language explanation;
- known limitations and likely false-positive causes;
- recommended human review action.

Do not use a single opaque quality score as the main result. Show
independent dimensions and their denominators. A statement such as
"class A is imbalanced" must show counts and the comparison basis. A
statement such as "this object is an outlier" must show the distance or
rank, reference population, embedding model, and threshold.

## 21.5 The primary user experience

The application should guide the user from understanding the dataset to
investigating evidence, not from scanning to automatically changing data.

**Screen 1 --- Dataset overview**

Show:

- dataset root and scan timestamp;
- image, annotation, pair, and unmatched-file counts;
- detected task and annotation format/schema;
- number of classes, objects, and source subdirectories;
- split status: present, absent, or ambiguous;
- file-read and parse coverage;
- analysis modules completed, skipped, or failed;
- the most important findings, each linked to its evidence.

**Screen 2 --- Dataset composition**

Show:

- image count and object count by class;
- per-class image frequency and object frequency separately;
- objects per image;
- image width, height, aspect ratio, and file-size distributions;
- object width, height, area, aspect ratio, and relative image area;
- annotation type distribution (box, polygon, mask if supported);
- known source/camera/session distributions;
- optional split distributions only when split metadata is reliable.

Always distinguish the number of images containing a class from the
number of annotated objects of that class. These quantities are not
interchangeable.

**Screen 3 --- Data integrity**

Show:

- corrupt/unreadable image files;
- missing or ambiguous image/XML pairs;
- XML parse errors and unsupported XML structures;
- image filename and dimension mismatches;
- duplicate annotation IDs where relevant;
- invalid class references;
- bounding boxes outside image boundaries;
- zero-area or negative-size boxes;
- invalid, self-intersecting, or degenerate polygons when the selected
  geometry library can verify them;
- images with no annotation, clearly marked as *possibly intentional
  negative samples* rather than automatically erroneous.

**Screen 4 --- Class and visual consistency**

Show:

- per-class sample galleries;
- same-class nearest-neighbor galleries;
- clusters/subgroups within each class;
- outlier candidates;
- cross-class nearest neighbors;
- object crops and optional context crops;
- distances, ranks, and method details.

Do not automatically call a visual subgroup a new class. The report may
say that a class contains visually distinct subgroups and recommend that
the dataset owner check whether the annotation policy intends them to
share one class.

**Screen 5 --- Coverage and possible bias**

Show measurable coverage gaps using available metadata and explicitly
label inferred visual attributes as estimates. Examples include camera,
source folder, image size, day/night metadata, viewpoint metadata, or
annotated object scale. Do not claim to know lighting, weather, location,
or scene semantics unless reliable metadata or a validated classifier
supports the claim.

**Screen 6 --- Review queue**

Rank candidates for human inspection. Users may record a review status
inside the DIQ workspace, such as `confirmed_issue`, `valid_unusual`,
`not_issue`, `policy_question`, or `deferred`. These are DIQ review notes
only. They must never be written into the original annotation files.

## 21.6 Recommendation format

Recommendations must be actionable but non-destructive. Use a format
like this:

```text
Observation:
  Class `person` contains a small visual subgroup with unusually low
  similarity to the rest of the class.

Evidence:
  - 23 objects in the candidate subgroup
  - median same-class neighbor distance is above the configured threshold
  - candidates originate from two source directories
  - embedding backend and version are recorded in the report

Interpretation:
  These objects may represent a valid appearance variation, a different
  capture domain, a class-policy ambiguity, or annotation noise.
  The analysis cannot determine which explanation is correct by itself.

Suggested human action:
  Review the candidate gallery and compare it with the written class
  definition before changing any labels or collecting more data.

Tool action:
  None. Source data remains unchanged.
```

Avoid language such as "wrong label" unless a deterministic source
contradiction proves it. Prefer "possible label issue" or "review
candidate" for uncertain findings.

## 21.7 Split analysis is informational only

The tool must work without train/val/test folders. If split metadata is
absent, analyze all records as one dataset pool.

Allowed:

- report whether split metadata exists;
- summarize class/source distribution by an existing split;
- detect duplicate or correlated samples that cross existing splits;
- simulate a proposed group-aware split and report expected ratios,
  class coverage, and constraints in JSON/CSV/HTML.

Not allowed:

- creating split directories;
- assigning source files to train/val/test in place;
- copying or symlinking images;
- rewriting dataset YAML or annotation paths;
- applying a split proposal.

The proposal is an informational artifact only. It should be titled
"Suggested split simulation — not applied" and should include its seed,
assumptions, constraints, and limitations.

## 21.8 Model-related analysis is informational only

The tool does not train a model. Optional model-assisted functions may
only consume artifacts that already exist, such as prediction files,
model outputs, confusion matrices, or evaluation summaries.

Allowed:

- compare supplied predictions against parsed annotations;
- summarize per-class precision/recall/AP when the user supplies valid
  evaluation outputs;
- show failure examples and dataset slices;
- compare compatible experiment summaries;
- identify samples that may be hard examples or useful review candidates.

Not allowed:

- starting or managing training jobs;
- changing model hyperparameters;
- exporting or replacing weights;
- claiming that a dataset change improved a model unless controlled,
  comparable experiment evidence has been supplied.

## 21.9 Privacy and local-first operation

The default workflow must remain local. Do not send source images,
annotations, embeddings, filenames, or metadata to third-party services.
Do not add telemetry that contains dataset paths or sample content.
If a future optional external service is introduced, it must be disabled
by default, explain exactly what data leaves the machine, and require an
explicit user action.

------------------------------------------------------------------------

# 22. Project-local Python environment and dependency management

This requirement is mandatory. The coding agent must install the tool's
Python dependencies in a virtual environment located inside the project
folder. Do not install project dependencies into system Python and do not
modify the user's shared Conda environments.

## 22.1 Required project layout

Use this layout (names may be extended, but `.venv` must remain at the
project root):

```text
dataset-intelligence/
├── .venv/                    # project-local Python virtual environment
├── .gitignore
├── pyproject.toml
├── README.md
├── requirements-lock.txt     # optional lock/export file if used
├── scripts/
│   ├── setup_linux.sh
│   └── setup_windows.ps1
├── src/
│   └── diq/
├── tests/
├── docs/
└── examples/
```

The `.venv/` directory must be added to `.gitignore` and must never be
committed to source control. Also ignore Python caches, local run output,
large embedding caches, local SQLite files, and generated HTML reports
unless the user deliberately chooses to version a small example report.

Suggested `.gitignore` entries:

```gitignore
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
.mypy_cache/
.ruff_cache/
.coverage
htmlcov/
.DS_Store
.idea/
.vscode/
.diq-workspace/
DIQ-workspace/
*.sqlite
*.sqlite3
```

Do not ignore `pyproject.toml`, source files, tests, documentation, or a
small, sanitized example configuration.

## 22.2 Linux setup instructions

The setup script should detect Python 3.11 and fail with a helpful
message if it is missing. It must not invoke `sudo` or install OS-level
packages automatically.

Manual commands:

```bash
cd /path/to/dataset-intelligence
python3.11 --version
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e '.[dev]'
```

After installation:

```bash
python -m pip check
diqp --help
diqp inspect --help
pytest
```

If the machine exposes only `python3`, the setup script may use it only
after confirming that its version is Python 3.11.x. It must not silently
create an environment with an incompatible Python version.

## 22.3 Windows PowerShell setup instructions

```powershell
Set-Location C:\path\to\dataset-intelligence
py -3.11 --version
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e '.[dev]'
```

If PowerShell blocks activation, document the session-scoped command:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Do not change the machine-wide execution policy. Users can also run the
environment's executable directly without activating it:

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\diqp.exe --help
```

## 22.4 Dependency groups

Keep the default installation small. Organize dependencies using
`pyproject.toml` optional dependency groups or extras:

- `core`: CLI, schemas/configuration, image metadata, XML/JSON parsing,
  tabular summaries, local reports, and SQLite;
- `dev`: pytest, coverage, linting, formatting, and type checking;
- `vision`: OpenCV and additional image processing;
- `embeddings`: PyTorch/torchvision and the selected pretrained encoder;
- `clustering`: optional HDBSCAN and additional clustering tools;
- `coco`: optional COCO mask utilities;
- `all`: convenience extra only if dependency compatibility is tested.

The exact package list and version constraints must be recorded in
`pyproject.toml`. Use compatible bounded versions and validate them in a
clean environment. Do not blindly install every optional dependency on
the first setup.

Example install flow:

```bash
# Minimal useful tool: parsing, deterministic checks, statistics, report
python -m pip install -e '.[dev]'

# Install image-analysis extras only when that phase is implemented
python -m pip install -e '.[vision]'

# Install embedding support only when the user is ready for that phase
python -m pip install -e '.[embeddings,clustering]'
```

The examples above are illustrative; the agent must ensure the extras
are actually declared in `pyproject.toml` before documenting them as
working commands.

## 22.5 PyTorch, CUDA, and optional GPU support

Do not assume that CUDA is available. The first useful release must run
on CPU. Do not install CUDA toolkits, NVIDIA drivers, or replace existing
GPU libraries automatically.

For embedding inference:

1. Detect whether PyTorch is installed and whether CUDA is available.
2. Allow an explicit `--device cpu`, `--device cuda`, or `--device auto`.
3. Make CPU the safe fallback when GPU support is unavailable.
4. Print the selected device and encoder version in the run manifest.
5. If a CUDA-enabled PyTorch build is desired, show the user the
   appropriate official installation command for their environment;
   do not guess the CUDA wheel or alter the host installation.
6. Keep the core parsing/statistics/report workflow usable when the
   embedding extra is absent.

## 22.6 Environment reproducibility

The agent must:

- create `.venv/` in the repository root;
- install dependencies only after activating `.venv` or invoking its
  Python executable directly;
- use `python -m pip`, not an ambiguous global `pip` command;
- declare runtime and development dependencies in `pyproject.toml`;
- add a lock file or documented version export when dependency versions
  have been validated;
- provide setup scripts for Linux and Windows;
- provide a `make` target or equivalent convenience commands only when
  they work on the supported platforms;
- record Python version and package versions in diagnostic output;
- never request `sudo pip install`;
- never run `conda install`, `conda update`, or `conda activate` against
  an existing shared environment unless the user explicitly asks for it.

At the end of setup, print the exact environment interpreter path and
verify that `sys.prefix` points inside the project's `.venv` directory.

------------------------------------------------------------------------

# 23. Revised first-release scope and execution plan

Do not implement every advanced capability at once. The first version
must deliver a genuinely useful information tool with a low-friction
setup and a trustworthy report.

## Release 0.1 --- Dataset profile and structural information

Implement first:

1. Project setup with `.venv`, `pyproject.toml`, `.gitignore`, README,
   and automated tests.
2. CLI commands `diqp inspect`, `diqp scan`, `diqp analyze`, and
   `diqp report`.
3. Recursive image discovery.
4. Same-directory, same-basename image/XML pairing as specified in
   Section 20.
5. XML schema inspection and explicit custom XML mapping.
6. Parsing for the user's real XML format first; then add other adapters
   through fixtures.
7. Canonical image/object records.
8. Structural checks and parser diagnostics.
9. Dataset/class/image/object statistics.
10. Basic HTML report with tables and charts.
11. JSON summary and CSV/JSONL exports.
12. Immutable source verification tests.

The first report should already be useful without PyTorch, CUDA, DINOv2,
HDBSCAN, Cleanlab, CVAT API access, or a trained model.

## Release 0.2 --- Geometry and redundancy information

Add:

- box and polygon geometry checks;
- file hashes and exact duplicate detection;
- perceptual hashes and near-duplicate candidates;
- existing split leakage analysis when split metadata exists;
- visual evidence galleries and configurable review thresholds.

All results remain informational and read-only.

## Release 0.3 --- Visual similarity and outlier exploration

Add:

- optional pretrained DINOv2 embeddings;
- image-level, object-crop, and context-crop embeddings;
- nearest-neighbor galleries;
- intra-class subgroups and outlier candidates;
- cross-class similarity analysis;
- cached embeddings in the DIQ workspace.

Every result must show the encoder, preprocessing, distance metric,
threshold, and relevant comparison population.

## Release 0.4 --- Coverage and human review

Add:

- source/camera/session metadata summaries;
- coverage and imbalance observations;
- review queue and persistent DIQ-only review notes;
- report comparison between immutable scan runs;
- exportable review lists without editing the dataset.

## Release 0.5 --- Optional existing model evidence

Add only when useful:

- import existing prediction files;
- compare predictions against annotations;
- import existing metrics and compare compatible experiment summaries;
- hard-example and active-learning candidate reports.

Do not implement training orchestration in this product.

## First-release acceptance checklist

The first release is ready for practical use when:

- a user can create `.venv` and install the core tool without touching
  system Python or a shared Conda environment;
- `diqp inspect <dataset>` correctly reports files, pairs, formats, and
  XML schema uncertainty;
- `diqp analyze <dataset>` works with a flat, unsplit folder;
- the report shows image, annotation, class, object, and geometry
  statistics;
- parser failures identify the exact source file and useful context;
- the report can be regenerated from stored run artifacts;
- CPU-only operation works;
- all generated artifacts live outside the input dataset by default;
- hashes/paths of all source fixture files remain unchanged after tests;
- no UI or CLI command can apply a correction, split, or training action.

## Agent delivery protocol

At the end of each implementation phase, the coding agent must provide:

1. What was implemented and why.
2. Exact files created or changed.
3. Exact commands used to create/activate `.venv` and install packages.
4. Dependencies and versions installed.
5. Tests executed and their results.
6. A sample of the generated report or a summary of its sections.
7. Known limitations and findings that need real-data validation.
8. The exact next command the user should run.

Do not report a feature as complete merely because its module exists.
It must be exercised through a test or a working end-to-end example.

------------------------------------------------------------------------

# 24. Final instruction to the coding agent

Build an **information tool, not a dataset editor**. Its primary product
is a clear, trustworthy explanation of what is inside a computer-vision
dataset and which parts deserve human attention.

Start with the user's real export, verify the XML schema, implement the
read-only scanner and core report, and establish the project-local
`.venv`. Do not start with advanced AI modules. Do not modify the source
dataset. Make every important observation traceable to the exact file,
annotation, count, chart, algorithm, or model artifact that supports it.
