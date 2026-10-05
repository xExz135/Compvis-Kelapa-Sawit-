# Data Dictionary

## `metadata/phase6G_final_tile_manifest_PUBLIC.csv`

| Field | Meaning |
|---|---|
| `tile_id` | Anonymized unique identifier for a canonical 640 × 640 RGB tile. |
| `batch_id` | Internal production-batch label retained for dataset QC traceability; it does not encode plantation location. |
| `split` | Frozen benchmark partition: `train`, `validation`, or `test`. |
| `anchor_type` | Sampling role used when selecting the tile, e.g. positive- or negative-context anchor. It is not an image-derived diagnosis. |
| `filename` | Public PNG filename corresponding to the tile. |

## `metadata/phase6G_final_object_annotations_PUBLIC.csv`

| Field | Meaning |
|---|---|
| `object_id` | Anonymized unique identifier for a candidate palm-crown object. |
| `tile_id` | Public tile identifier linking the object to its image. |
| `batch_id` | Production-batch label used for QC traceability. |
| `split` | Frozen benchmark partition. |
| `object_status` | Field-linked benchmark status: `ganoderma_positive` or `survey_negative_normal`. |
| `tile_x_px` | Palm anchor x-position in tile pixel coordinates used during annotation/QC. |
| `tile_y_px` | Palm anchor y-position in tile pixel coordinates used during annotation/QC. |
| `human_bbox_xmin` | Final reviewed bounding-box left coordinate in pixels. |
| `human_bbox_ymin` | Final reviewed bounding-box top coordinate in pixels. |
| `human_bbox_xmax` | Final reviewed bounding-box right coordinate in pixels. |
| `human_bbox_ymax` | Final reviewed bounding-box bottom coordinate in pixels. |
| `center_qc` | Center-location quality-control result. |
| `geometry_qc` | Crown bounding-box geometry quality-control result. |
| `final_status` | Final production decision. `ACCEPT` objects are included in canonical COCO annotations; excluded objects are not. |

### Candidate versus accepted counts
The object metadata contain 9,439 candidate objects. The canonical COCO benchmark contains the 9,400 objects with final accepted status; 39 candidates were excluded during QC.

## COCO annotation files

- `instances_all.json`: all accepted canonical annotations.
- `instances_train.json`: accepted annotations for training images.
- `instances_validation.json`: accepted annotations for validation images.
- `instances_test.json`: accepted annotations for test images.

### COCO category mapping
| ID | Category |
|---:|---|
| 1 | `ganoderma_affected_palm` |
| 2 | `survey_negative_normal_palm` |

Bounding boxes follow COCO `[x, y, width, height]` pixel coordinates.

## `metadata/dataset_summary.json`
Machine-readable summary of release dimensions, counts, splitting strategy, annotation method, augmentation policy, and privacy policy.

## `SHA256SUMS.csv`
Contains public file paths, SHA-256 hashes, and file sizes for release-integrity verification.
