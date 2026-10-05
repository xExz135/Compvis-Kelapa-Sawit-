"""
Shared data-loading and summary-statistics helpers.

Used by 01_dataset_exploration, 02_annotation_analysis and
03_data_preparation so that the three notebooks agree on exactly how the
release files are parsed.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from . import config as cfg


# ---------------------------------------------------------------------------
# Raw file loaders
# ---------------------------------------------------------------------------
def load_coco(split: Optional[str] = None) -> dict:
    """Load a COCO json. split in {None ('all'), 'train', 'validation', 'test'}."""
    path = {
        None: cfg.COCO_ALL,
        "all": cfg.COCO_ALL,
        "train": cfg.COCO_TRAIN,
        "validation": cfg.COCO_VAL,
        "test": cfg.COCO_TEST,
    }[split]
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path}. Place the released dataset under "
            f"{cfg.DATASET_ROOT} (see README.md) before running this notebook."
        )
    with open(path, "r") as f:
        return json.load(f)


def load_tile_manifest() -> pd.DataFrame:
    return pd.read_csv(cfg.TILE_MANIFEST_CSV)


def load_object_annotations() -> pd.DataFrame:
    return pd.read_csv(cfg.OBJECT_ANNOTATIONS_CSV)


def load_dataset_summary() -> dict:
    with open(cfg.DATASET_SUMMARY_JSON, "r") as f:
        return json.load(f)


def load_sha256sums() -> pd.DataFrame:
    return pd.read_csv(cfg.SHA256SUMS_CSV)


# ---------------------------------------------------------------------------
# COCO -> tidy DataFrame helpers
# ---------------------------------------------------------------------------
def coco_to_dataframe(coco: dict) -> pd.DataFrame:
    """Flatten a COCO dict into one row per annotation, with image metadata
    and human-readable category names joined in. Bounding boxes are COCO
    [x, y, w, h] in pixel space, matching DATA_DICTIONARY.md.
    """
    images = {im["id"]: im for im in coco["images"]}
    cats = {c["id"]: c["name"] for c in coco["categories"]}

    rows = []
    for ann in coco["annotations"]:
        im = images[ann["image_id"]]
        x, y, w, h = ann["bbox"]
        rows.append(
            {
                "annotation_id": ann["id"],
                "image_id": ann["image_id"],
                "file_name": im.get("file_name"),
                "img_width": im.get("width"),
                "img_height": im.get("height"),
                "category_id": ann["category_id"],
                "category_name": cats.get(ann["category_id"], "unknown"),
                "bbox_x": x,
                "bbox_y": y,
                "bbox_w": w,
                "bbox_h": h,
                "bbox_area_px2": w * h,
                "bbox_aspect_ratio": (w / h) if h else float("nan"),
                "is_ganoderma_positive": cats.get(ann["category_id"])
                == cfg.POSITIVE_CLASS_NAME,
            }
        )
    return pd.DataFrame(rows)


def images_to_dataframe(coco: dict) -> pd.DataFrame:
    return pd.DataFrame(coco["images"])


def split_summary(splits: Optional[List[str]] = None) -> pd.DataFrame:
    """Per-split image / object / class-balance counts, directly comparable
    to the table in DATASET_CARD.md."""
    splits = splits or cfg.SPLITS
    rows = []
    for split in splits:
        coco = load_coco(split)
        df = coco_to_dataframe(coco)
        rows.append(
            {
                "split": split,
                "images": len(coco["images"]),
                "objects": len(coco["annotations"]),
                "ganoderma_affected_palm": int((df["category_name"] == "ganoderma_affected_palm").sum()),
                "survey_negative_normal_palm": int((df["category_name"] == "survey_negative_normal_palm").sum()),
            }
        )
    out = pd.DataFrame(rows)
    out.loc["total"] = out.drop(columns="split").sum(numeric_only=True)
    out.loc["total", "split"] = "total"
    return out.reset_index(drop=True)


def check_release_integrity(verbose: bool = True) -> Dict[str, bool]:
    """Lightweight, notebook-friendly re-check of a few claims made in
    DATASET_CARD.md (image count, object count, class counts, zero image-id
    overlap across splits). This is NOT a replacement for SHA256SUMS.csv
    verification, just a fast sanity check.
    """
    results = {}
    all_coco = load_coco("all")
    df_all = coco_to_dataframe(all_coco)

    results["total_images_match"] = len(all_coco["images"]) == cfg.EXPECTED_TOTAL_IMAGES
    results["total_objects_match"] = len(all_coco["annotations"]) == cfg.EXPECTED_TOTAL_OBJECTS
    results["positive_count_match"] = (
        int((df_all["category_name"] == cfg.POSITIVE_CLASS_NAME).sum())
        == cfg.EXPECTED_POSITIVE_OBJECTS
    )
    results["negative_count_match"] = (
        int((df_all["category_name"] == "survey_negative_normal_palm").sum())
        == cfg.EXPECTED_NEGATIVE_OBJECTS
    )

    # Cross-split file_name overlap check
    file_sets = {}
    for split in cfg.SPLITS:
        coco = load_coco(split)
        file_sets[split] = {im["file_name"] for im in coco["images"]}
    overlaps = {}
    splits = list(file_sets)
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            a, b = splits[i], splits[j]
            overlaps[f"{a}_vs_{b}"] = file_sets[a] & file_sets[b]
    results["zero_cross_split_overlap"] = all(len(v) == 0 for v in overlaps.values())

    if verbose:
        for k, v in results.items():
            flag = "OK" if v else "MISMATCH"
            print(f"[{flag:8s}] {k}")
        if not results["zero_cross_split_overlap"]:
            for pair, files in overlaps.items():
                if files:
                    print(f"  overlap {pair}: {len(files)} files")
    return results
