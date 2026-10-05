"""
Convert the released COCO-format annotations into YOLO-format label .txt
files (one per image, normalized cx,cy,w,h) plus a data.yaml, for the
YOLOv5n / YOLOv8n / YOLO11n notebooks (04-06).

The canonical COCO files remain the source of truth; this module only
derives a working copy under data/processed/yolo/. It never modifies
PUBLIC_RELEASE/ in place.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict

import yaml

from . import config as cfg


def _coco_to_yolo_bbox(x, y, w, h, img_w, img_h):
    cx = (x + w / 2) / img_w
    cy = (y + h / 2) / img_h
    return cx, cy, w / img_w, h / img_h


def convert_split(split: str, category_id_to_yolo: Dict[int, int], link_images: bool = True):
    """Write YOLO labels for one split and symlink (or copy) its images into
    data/processed/yolo/images/<split>/ so the resulting directory is a
    self-contained YOLO dataset root.
    """
    coco_path = {
        "train": cfg.COCO_TRAIN,
        "validation": cfg.COCO_VAL,
        "test": cfg.COCO_TEST,
    }[split]
    with open(coco_path) as f:
        coco = json.load(f)

    images_out = cfg.YOLO_IMAGES_DIR / split
    labels_out = cfg.YOLO_LABELS_DIR / split
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    images_by_id = {im["id"]: im for im in coco["images"]}
    anns_by_image = {}
    for ann in coco["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)

    n_images, n_boxes = 0, 0
    for image_id, im in images_by_id.items():
        file_name = im["file_name"]
        img_w, img_h = im["width"], im["height"]
        src = cfg.IMAGES_DIR / split / file_name
        dst = images_out / file_name

        if link_images and src.exists() and not dst.exists():
            try:
                dst.symlink_to(src.resolve())
            except OSError:
                shutil.copy2(src, dst)

        label_lines = []
        for ann in anns_by_image.get(image_id, []):
            x, y, w, h = ann["bbox"]
            cx, cy, nw, nh = _coco_to_yolo_bbox(x, y, w, h, img_w, img_h)
            yolo_cls = category_id_to_yolo[ann["category_id"]]
            label_lines.append(f"{yolo_cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            n_boxes += 1

        label_path = labels_out / (Path(file_name).stem + ".txt")
        label_path.write_text("\n".join(label_lines))
        n_images += 1

    return {"split": split, "images": n_images, "boxes": n_boxes}


def build_yolo_dataset(link_images: bool = True):
    """Convert all three splits and write data.yaml. Returns a per-split
    summary dict for sanity-checking against DATASET_CARD.md counts."""
    cfg.ensure_dirs()
    # COCO category id -> 0-indexed YOLO class id, using the fixed ordering
    # in config.YOLO_CLASS_NAMES so it matches across every model notebook.
    name_to_yolo_id = {name: i for i, name in enumerate(cfg.YOLO_CLASS_NAMES)}
    category_id_to_yolo = {
        coco_id: name_to_yolo_id[name] for coco_id, name in cfg.COCO_CATEGORIES.items()
    }

    summary = [convert_split(s, category_id_to_yolo, link_images) for s in cfg.SPLITS]

    data_yaml = {
        "path": str(cfg.YOLO_DIR),
        "train": "images/train",
        "val": "images/validation",
        "test": "images/test",
        "names": {i: name for i, name in enumerate(cfg.YOLO_CLASS_NAMES)},
    }
    with open(cfg.YOLO_DATA_YAML, "w") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    return summary
