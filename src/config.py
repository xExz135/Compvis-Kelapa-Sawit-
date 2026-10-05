"""
Central configuration for the Ganoderma oil-palm detection benchmark pipeline.

All notebooks import paths and constants from here so that the project can be
relocated (e.g. moved into Google Colab / a different drive mount) by editing
a single file.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Project root & dataset layout
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# The release is distributed in either of two equivalent layouts:
#
# 1. nested: PROJECT_ROOT/PUBLIC_RELEASE/{annotations, images, metadata}
# 2. flat:   PROJECT_ROOT/{annotations, images, metadata}
#
# The public archive uses the flat layout, while an enclosing project can use
# the nested layout. Prefer the nested directory when it exists so existing
# projects retain their previous behaviour.
_NESTED_DATASET_ROOT = PROJECT_ROOT / "PUBLIC_RELEASE"
if (_NESTED_DATASET_ROOT / "annotations").is_dir():
    DATASET_ROOT = _NESTED_DATASET_ROOT
else:
    DATASET_ROOT = PROJECT_ROOT

ANNOTATIONS_DIR = DATASET_ROOT / "annotations"
IMAGES_DIR = DATASET_ROOT / "images"
METADATA_DIR = DATASET_ROOT / "metadata"

COCO_ALL = ANNOTATIONS_DIR / "instances_all.json"
COCO_TRAIN = ANNOTATIONS_DIR / "instances_train.json"
COCO_VAL = ANNOTATIONS_DIR / "instances_validation.json"
COCO_TEST = ANNOTATIONS_DIR / "instances_test.json"

TILE_MANIFEST_CSV = METADATA_DIR / "phase6G_final_tile_manifest_PUBLIC.csv"
OBJECT_ANNOTATIONS_CSV = METADATA_DIR / "phase6G_final_object_annotations_PUBLIC.csv"
DATASET_SUMMARY_JSON = METADATA_DIR / "dataset_summary.json"
SHA256SUMS_CSV = DATASET_ROOT / "SHA256SUMS.csv"

# ---------------------------------------------------------------------------
# Derived / working directories (created by 03_data_preparation.ipynb)
# ---------------------------------------------------------------------------
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"

YOLO_DIR = PROCESSED_DIR / "yolo"            # YOLO-format labels + data.yaml
YOLO_IMAGES_DIR = YOLO_DIR / "images"
YOLO_LABELS_DIR = YOLO_DIR / "labels"
YOLO_DATA_YAML = YOLO_DIR / "data.yaml"

COCO_WORK_DIR = PROCESSED_DIR / "coco"        # re-indexed COCO copies for
                                               # torchvision / effdet / nanodet

RESULTS_DIR = PROJECT_ROOT / "results"        # per-model metrics json + weights
CONFIGS_DIR = PROJECT_ROOT / "configs"

# ---------------------------------------------------------------------------
# Dataset constants (mirrors DATASET_CARD.md / DATA_DICTIONARY.md)
# ---------------------------------------------------------------------------
IMG_SIZE = 640
NATIVE_GSD_M_PER_PX = 0.0408  # ground sampling distance, metres/pixel

# COCO category ids -> names, as defined by the release (1-indexed)
COCO_CATEGORIES = {
    1: "ganoderma_affected_palm",
    2: "survey_negative_normal_palm",
}
# 0-indexed class list for YOLO-style frameworks (order matters!)
YOLO_CLASS_NAMES = ["ganoderma_affected_palm", "survey_negative_normal_palm"]
NUM_CLASSES = len(YOLO_CLASS_NAMES)

# Positive class of clinical interest (used for recall-focused reporting,
# since missing a diseased palm is costlier than a false positive)
POSITIVE_CLASS_NAME = "ganoderma_affected_palm"
POSITIVE_CLASS_ID_COCO = 1
POSITIVE_CLASS_ID_YOLO = 0

SPLITS = ["train", "validation", "test"]

# Expected counts from DATASET_CARD.md — used as a release-integrity sanity
# check in 01_dataset_exploration.ipynb (not enforced, just warned on).
EXPECTED_COUNTS = {
    "train": {"images": 1128, "objects": 8001},
    "validation": {"images": 106, "objects": 759},
    "test": {"images": 118, "objects": 640},
}
EXPECTED_TOTAL_IMAGES = 1352
EXPECTED_TOTAL_OBJECTS = 9400
EXPECTED_POSITIVE_OBJECTS = 722
EXPECTED_NEGATIVE_OBJECTS = 8678

RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Models compared in this benchmark (see 10_model_comparison.ipynb)
# ---------------------------------------------------------------------------
MODEL_KEYS = [
    "yolov5n",
    "yolov8n",
    "yolo11n",
    "ssd_mobilenet",
    "efficientdet_d0",
    "nanodet",
]


def ensure_dirs():
    """Create all working directories that notebooks are expected to write to."""
    for d in [
        PROCESSED_DIR,
        YOLO_DIR,
        YOLO_IMAGES_DIR,
        YOLO_LABELS_DIR,
        COCO_WORK_DIR,
        RESULTS_DIR,
        CONFIGS_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)
