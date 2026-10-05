# UAV RGB Image Dataset for Object Detection of Ganoderma-Affected Oil Palm Trees

## Dataset overview
This dataset provides canonical UAV RGB image tiles and crown-level bounding-box annotations for object-detection research on Ganoderma-affected oil palms. The public release was reconstructed from source geospatial data to support geographically independent benchmarking and to avoid image-level leakage caused by random splitting of spatially related aerial imagery.

The release contains **1,352 RGB tiles**, each **640 × 640 pixels**, extracted at the native ground sampling distance of approximately **0.0408 m/pixel**. The corresponding tile footprint is approximately **26.12 × 26.12 m**. The final COCO annotations contain **9,400 accepted palm-crown instances**: **722 Ganoderma-affected palm instances** and **8,678 survey-negative/normal palm instances**.

## Repository structure

The files below are at the root of this release. If you embed the release in
another project, it may instead be placed in a `PUBLIC_RELEASE/` subdirectory;
the supplied `src/config.py` supports both layouts automatically.

```text
.
├── README.md
├── DATASET_CARD.md
├── DATA_DICTIONARY.md
├── annotations/
│   ├── instances_all.json
│   ├── instances_train.json
│   ├── instances_validation.json
│   └── instances_test.json
├── images/
│   ├── train/
│   ├── validation/
│   └── test/
├── metadata/
│   ├── dataset_summary.json
│   ├── phase6G_final_object_annotations_PUBLIC.csv
│   ├── phase6G_final_tile_manifest_PUBLIC.csv
└── SHA256SUMS.csv
```

## Source imagery and canonical tile generation
The canonical images were derived from an August 2023 UAV RGB orthomosaic. The source orthomosaic uses WGS 84 / UTM Zone 47N internally; exact coordinates are not included in the public release. Tiles were extracted at the native image resolution without resizing the source pixels. Each public image is 640 × 640 pixels.

The canonical repository contains **no augmented copies**. Any augmentation used in downstream model development should be applied only after the provided train/validation/test partition has been adopted, and only to the training data.

## Field-derived disease labels
Ganoderma-positive status originates from plantation field census evidence spatially linked to individual counted palms. The RGB annotation workflow does **not** assign disease status from visual appearance. RGB reviewers validate palm-crown location and bounding-box geometry only.

The public negative category is named `survey_negative_normal_palm`. It represents a counted palm without a matched field-positive Ganoderma record under the curated survey-linkage protocol used to construct this benchmark. It must **not** be interpreted as laboratory-confirmed absence of Ganoderma infection.

## Annotation workflow
Palm-crown bounding boxes were produced using a human-calibrated semi-automatic workflow. Candidate crown boxes were generated from the spatial palm locations and calibrated against manually reviewed crowns. Risk-based human quality control was then used to inspect cases requiring manual review. Final accepted annotations passed center and geometry quality-control rules. Disease status remained field-derived throughout this process.

A total of **9,439 candidate object instances** entered the final production annotation workflow. **9,400** were accepted into the canonical COCO benchmark and **39** were excluded during final quality control. The public object-level metadata retains the QC outcome for transparency, while the COCO files contain accepted annotations only.

## Geographic benchmark design
The benchmark uses a **geographically disjoint plantation-block holdout**. Geographic partitioning was frozen before final image extraction and annotation. Operational block identifiers were mapped to anonymized public identifiers before release.

Final image/object counts are:

| Split | Images | Accepted objects |
|---|---:|---:|
| Train | 1,128 | 8,001 |
| Validation | 106 | 759 |
| Test | 118 | 640 |
| **Total** | **1,352** | **9,400** |

Final integrity auditing confirmed zero operational-block overlap and zero anchor-palm overlap across the three splits. SHA-256 auditing also found no byte-identical image shared across splits.

## COCO categories
The COCO annotation files use two categories:

1. `ganoderma_affected_palm`
2. `survey_negative_normal_palm`

## Recommended benchmark use
For comparable experiments, researchers should use the supplied train, validation, and test partitions without redistributing images between splits. Model selection should use the validation partition; the test partition should be reserved for final evaluation. Augmentation, if used, should be restricted to training images.

Because the benchmark is geographically separated, results should be interpreted primarily as evidence of cross-area generalization within the represented plantation environment rather than as a random image-level split result.

## Privacy and anonymization
The public release excludes operational plantation block codes, persistent internal palm identifiers, and exact UTM coordinates. Public metadata are intended to support reproducibility of the benchmark without disclosing the operational spatial identifiers retained in the internal research archive.

## Integrity checks
Before release, the dataset passed a final integrity audit covering image availability and readability, 640 × 640 dimensions, COCO image/annotation references, bounding-box validity, category validity, split overlap, SHA-256 cross-split duplicate images, and public privacy fields. All critical release-gate checks passed.

## Important limitations
- The public benchmark represents imagery from **August 2023** and therefore should not by itself be treated as a multi-temporal disease-progression benchmark.
- `survey_negative_normal_palm` is an operational survey-negative/normal label, not a laboratory-confirmed healthy class.
- Other foliar stress categories were not independently field-labelled in this release and must not be inferred from RGB appearance.
- The dataset originates from a single plantation environment; external validation in other plantations, seasons, sensors, and acquisition conditions is recommended before broader deployment claims are made.

## Files and checksums
`SHA256SUMS.csv` provides cryptographic hashes for the public release files so that users can verify file integrity after download.
