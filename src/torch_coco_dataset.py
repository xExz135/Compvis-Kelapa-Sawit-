"""
A minimal torchvision-style COCO detection Dataset, shared by notebooks
07 (SSD-MobileNet), 08 (EfficientDet) and 09 (NanoDet) so all three train
on an identical sample format instead of each notebook rolling its own.

Boxes are returned in absolute pixel [x1, y1, x2, y2] format and labels are
1-indexed (0 reserved for background), matching the convention torchvision's
detection models and effdet both expect.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional

import torch
from PIL import Image
from torch.utils.data import Dataset

from . import config as cfg


class CocoDetectionDataset(Dataset):
    def __init__(self, split: str, transforms: Optional[Callable] = None):
        assert split in cfg.SPLITS
        self.split = split
        self.images_dir = cfg.IMAGES_DIR / split
        coco_path = cfg.COCO_WORK_DIR / f"instances_{split}.json"
        if not coco_path.exists():
            # Fall back to the canonical file if 03_data_preparation hasn't
            # been (re)run since a fresh checkout.
            coco_path = {
                "train": cfg.COCO_TRAIN,
                "validation": cfg.COCO_VAL,
                "test": cfg.COCO_TEST,
            }[split]
        with open(coco_path) as f:
            self.coco = json.load(f)

        self.images = self.coco["images"]
        self.anns_by_image = {}
        for ann in self.coco["annotations"]:
            self.anns_by_image.setdefault(ann["image_id"], []).append(ann)

        self.transforms = transforms

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        im_meta = self.images[idx]
        img_path = self.images_dir / im_meta["file_name"]
        img = Image.open(img_path).convert("RGB")

        anns = self.anns_by_image.get(im_meta["id"], [])
        boxes, labels = [], []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            boxes.append([x, y, x + w, y + h])
            labels.append(ann["category_id"])  # already 1-indexed COCO ids

        boxes = torch.as_tensor(boxes, dtype=torch.float32) if boxes else torch.zeros((0, 4), dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64) if labels else torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([im_meta["id"]]),
            "orig_size": torch.tensor([im_meta["height"], im_meta["width"]]),
        }

        if self.transforms is not None:
            img, target = self.transforms(img, target)
        return img, target


def collate_fn(batch):
    return tuple(zip(*batch))


class ToTensor:
    """Simplest possible transform: PIL -> float tensor in [0, 1], no resize
    (all release tiles are already a fixed 640x640, see DATASET_CARD.md).
    Augmentation, if you add any, should only be applied to the training
    split, per the dataset's own recommended-use guidance.
    """

    def __call__(self, img, target):
        import torchvision.transforms.functional as F

        return F.to_tensor(img), target
