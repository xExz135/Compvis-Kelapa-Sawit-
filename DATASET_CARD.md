# Dataset Card

## Dataset name
**UAV RGB Image Dataset for Object Detection of Ganoderma-Affected Oil Palm Trees**

## Task
Crown-level object detection using UAV RGB imagery with field-derived palm status.

## Canonical release
- Source month: August 2023
- Images: 1,352
- Image size: 640 × 640 px
- Native GSD: ~0.0408 m/px
- Accepted crown annotations: 9,400
- Ganoderma-affected instances: 722
- Survey-negative/normal instances: 8,678
- Annotation format: COCO JSON
- Canonical augmentation: none

## Splitting strategy
Geographically disjoint plantation-block holdout. The split was frozen before final image extraction. Integrity audit confirmed zero block overlap and zero anchor-palm overlap across train, validation, and test.

## Label provenance
Disease status is field-derived. RGB review validates crown geometry rather than diagnosing Ganoderma from imagery.

## Intended uses
- Object-detection benchmarking
- Cross-area generalization studies using the supplied geographic split
- Reproducible comparison of computer-vision methods on the released benchmark

## Uses requiring caution
- Do not reinterpret `survey_negative_normal_palm` as laboratory-confirmed healthy.
- Do not infer unlabelled nutrient, drought, pest, or other foliar-stress classes.
- Do not create a random image-level split and describe it as an independent geographic benchmark.
- Do not make broad deployment claims without external validation.

## Privacy
Operational block codes, persistent internal palm IDs, and exact UTM coordinates are withheld from the public release.

## Known limitations
Single plantation environment; canonical benchmark uses one acquisition month; no independently field-labelled confounding-stress classes are provided.
