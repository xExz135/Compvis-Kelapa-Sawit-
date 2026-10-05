"""
Thin wrapper around pycocotools so notebooks 07-09 (which use torchvision /
effdet / nanodet rather than ultralytics' built-in validator) can all report
mAP the same way ultralytics does, on the same test split.

Expects a list of predictions in COCO-results format:
    [{"image_id": int, "category_id": int, "bbox": [x,y,w,h], "score": float}, ...]
"""
from __future__ import annotations

from typing import List

from . import config as cfg


def evaluate_predictions(predictions: List[dict], split: str = "test") -> dict:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt_path = {
        "train": cfg.COCO_TRAIN,
        "validation": cfg.COCO_VAL,
        "test": cfg.COCO_TEST,
    }[split]

    coco_gt = COCO(str(gt_path))
    coco_dt = coco_gt.loadRes(predictions) if predictions else coco_gt.loadRes(
        [{"image_id": -1, "category_id": 1, "bbox": [0, 0, 1, 1], "score": 0.0}]
    )

    evaluator = COCOeval(coco_gt, coco_dt, iouType="bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    # evaluator.stats indices follow the standard COCOeval ordering
    stats = evaluator.stats
    result = {
        "map_50_95": float(stats[0]),
        "map_50": float(stats[1]),
        "map_75": float(stats[2]),
        "ar_100": float(stats[8]),
    }

    # Per-class AP@[.5:.95]
    per_class = {}
    precisions = evaluator.eval["precision"]  # [T, R, K, A, M]
    for coco_id, name in cfg.COCO_CATEGORIES.items():
        k = coco_gt.getCatIds().index(coco_id)
        p = precisions[:, :, k, 0, -1]
        p = p[p > -1]
        per_class[name] = float(p.mean()) if p.size else float("nan")
    result["per_class_ap"] = per_class
    return result
