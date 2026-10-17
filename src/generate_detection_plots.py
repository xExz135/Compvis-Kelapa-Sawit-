"""Generate YOLO-style validation plots for the torchvision and effdet models.

Run from the project root with:
    python -m src.generate_detection_plots

The script loads the saved checkpoints, evaluates the validation split, and
writes plots under results/runs/<model_key>/ without retraining either model.
"""
from __future__ import annotations

import argparse
import json
import os
from functools import partial
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config as cfg
from . import coco_eval
from .torch_coco_dataset import CocoDetectionDataset, ToTensor, collate_fn


CURVE_IOU = 0.50
CONFUSION_CONF = 0.25
CONFUSION_IOU = 0.45
SCORE_FLOOR = 0.001
CLASS_COLORS = ["#d62728", "#2ca02c"]


def _load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    # These checkpoints were saved as state_dicts by notebooks 07 and 08.
    return torch.load(path, map_location=device, weights_only=True)


def _build_ssd(device: torch.device) -> torch.nn.Module:
    from torchvision.models.detection import ssdlite320_mobilenet_v3_large
    from torchvision.models.detection._utils import retrieve_out_channels
    from torchvision.models.detection.ssdlite import SSDLiteClassificationHead

    model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
    in_channels = retrieve_out_channels(model.backbone, (320, 320))
    num_anchors = model.anchor_generator.num_anchors_per_location()
    norm_layer = partial(torch.nn.BatchNorm2d, eps=0.001, momentum=0.03)
    model.head.classification_head = SSDLiteClassificationHead(
        in_channels, num_anchors, cfg.NUM_CLASSES + 1, norm_layer
    )
    model.load_state_dict(_load_checkpoint(cfg.RESULTS_DIR / "ssd_mobilenet.pt", device))
    return model.to(device).eval()


def _build_effdet(device: torch.device) -> torch.nn.Module:
    from effdet import DetBenchPredict, create_model

    base_model = create_model(
        "efficientdet_d0",
        bench_task="",
        num_classes=cfg.NUM_CLASSES,
        image_size=(cfg.IMG_SIZE, cfg.IMG_SIZE),
        pretrained=False,
        pretrained_backbone=False,
    )
    base_model.load_state_dict(
        _load_checkpoint(cfg.RESULTS_DIR / "efficientdet_d0.pt", device)
    )
    return DetBenchPredict(base_model).to(device).eval()


def _as_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy()


@torch.inference_mode()
def _predict_ssd(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[dict[int, dict[str, np.ndarray]], list[dict[str, Any]]]:
    ground_truth: dict[int, dict[str, np.ndarray]] = {}
    predictions: list[dict[str, Any]] = []
    for images, targets in loader:
        outputs = model([image.to(device) for image in images])
        for output, target in zip(outputs, targets):
            image_id = int(target["image_id"].item())
            ground_truth[image_id] = {
                "boxes": _as_numpy(target["boxes"]).astype(np.float32),
                "labels": _as_numpy(target["labels"]).astype(np.int64),
            }
            boxes = _as_numpy(output["boxes"]).astype(np.float32)
            scores = _as_numpy(output["scores"]).astype(np.float32)
            labels = _as_numpy(output["labels"]).astype(np.int64)
            for box, score, label in zip(boxes, scores, labels):
                if score < SCORE_FLOOR:
                    continue
                predictions.append(
                    {
                        "image_id": image_id,
                        "label": int(label),  # torchvision/COCO ids are 1-based
                        "box": box,
                        "score": float(score),
                    }
                )
    return ground_truth, predictions


@torch.inference_mode()
def _predict_effdet(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[dict[int, dict[str, np.ndarray]], list[dict[str, Any]]]:
    ground_truth: dict[int, dict[str, np.ndarray]] = {}
    predictions: list[dict[str, Any]] = []
    for images, targets in loader:
        images_tensor = torch.stack(images).to(device)
        img_scale = torch.ones(len(images), device=device)
        img_size = torch.stack([target["orig_size"].float() for target in targets]).to(device)
        detections = model(images_tensor, {"img_scale": img_scale, "img_size": img_size})
        for det, target in zip(detections, targets):
            image_id = int(target["image_id"].item())
            ground_truth[image_id] = {
                "boxes": _as_numpy(target["boxes"]).astype(np.float32),
                "labels": _as_numpy(target["labels"]).astype(np.int64),
            }
            for x1, y1, x2, y2, score, class_id in _as_numpy(det).astype(np.float32):
                if score < SCORE_FLOOR:
                    continue
                label = int(class_id) + 1  # effdet class ids are 0-based
                if not 1 <= label <= cfg.NUM_CLASSES:
                    continue
                predictions.append(
                    {
                        "image_id": image_id,
                        "label": label,
                        "box": np.asarray([x1, y1, x2, y2], dtype=np.float32),
                        "score": float(score),
                    }
                )
    return ground_truth, predictions


def _box_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    top_left = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    bottom_right = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    wh = np.maximum(bottom_right - top_left, 0)
    intersection = wh[..., 0] * wh[..., 1]
    area_a = np.maximum(boxes_a[:, 2] - boxes_a[:, 0], 0) * np.maximum(
        boxes_a[:, 3] - boxes_a[:, 1], 0
    )
    area_b = np.maximum(boxes_b[:, 2] - boxes_b[:, 0], 0) * np.maximum(
        boxes_b[:, 3] - boxes_b[:, 1], 0
    )
    return intersection / np.maximum(area_a[:, None] + area_b[None, :] - intersection, 1e-9)


def _ranked_matches(
    ground_truth: dict[int, dict[str, np.ndarray]],
    predictions: list[dict[str, Any]],
    class_id: int,
    iou_threshold: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return score-ranked TP/FP flags using one-to-one IoU matching."""
    pred_rows = [row for row in predictions if row["label"] == class_id]
    gt_count = sum(
        int(np.count_nonzero(item["labels"] == class_id))
        for item in ground_truth.values()
    )
    pred_rows.sort(key=lambda row: row["score"], reverse=True)

    used_gt: dict[int, set[int]] = {}
    tp = np.zeros(len(pred_rows), dtype=np.float64)
    fp = np.zeros(len(pred_rows), dtype=np.float64)
    for index, pred in enumerate(pred_rows):
        image_id = pred["image_id"]
        gt = ground_truth[image_id]
        gt_labels = gt["labels"]
        candidate_idx = np.flatnonzero(gt_labels == class_id)
        already_used = used_gt.setdefault(image_id, set())
        if already_used:
            candidate_idx = np.asarray(
                [i for i in candidate_idx if int(i) not in already_used], dtype=np.int64
            )
        if len(candidate_idx):
            ious = _box_iou(
                gt["boxes"][candidate_idx], np.asarray(pred["box"], dtype=np.float32)[None, :]
            )[:, 0]
            best_local = int(np.argmax(ious))
            if ious[best_local] >= iou_threshold:
                already_used.add(int(candidate_idx[best_local]))
                tp[index] = 1
                continue
        fp[index] = 1
    return tp, fp, gt_count


def _counts_on_confidence_grid(
    scores: np.ndarray, tp: np.ndarray, fp: np.ndarray, thresholds: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if len(tp) == 0:
        zeros = np.zeros(len(thresholds), dtype=np.float64)
        return zeros, zeros.copy()
    # Detections were ranked by descending score; search on the reversed sign
    # counts scores >= each threshold, including all tied scores.
    keep_count = np.searchsorted(-scores, -thresholds, side="right")
    tp_cumulative = np.concatenate(([0.0], np.cumsum(tp)))
    fp_cumulative = np.concatenate(([0.0], np.cumsum(fp)))
    return tp_cumulative[keep_count], fp_cumulative[keep_count]


def _precision_recall_envelope(
    tp: np.ndarray, fp: np.ndarray, gt_count: int
) -> tuple[float, np.ndarray, np.ndarray]:
    recall_grid = np.linspace(0.0, 1.0, 101)
    if gt_count == 0 or len(tp) == 0:
        return 0.0, recall_grid, np.zeros_like(recall_grid)
    tp_cumulative = np.cumsum(tp)
    fp_cumulative = np.cumsum(fp)
    recall = tp_cumulative / gt_count
    precision = tp_cumulative / np.maximum(tp_cumulative + fp_cumulative, 1e-12)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    interpolated = np.interp(recall_grid, mrec, mpre)
    ap = float(
        np.sum((interpolated[:-1] + interpolated[1:]) * np.diff(recall_grid) * 0.5)
    )
    return ap, recall_grid, interpolated


def _curve_data(
    ground_truth: dict[int, dict[str, np.ndarray]],
    predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    thresholds = np.linspace(0.0, 1.0, 1001)
    output: dict[str, Any] = {
        "thresholds": thresholds,
        "pr_recall_grid": np.linspace(0.0, 1.0, 101),
        "classes": {},
    }
    all_scores: list[np.ndarray] = []
    all_tp: list[np.ndarray] = []
    all_fp: list[np.ndarray] = []

    for class_id, class_name in cfg.COCO_CATEGORIES.items():
        tp, fp, gt_count = _ranked_matches(ground_truth, predictions, class_id, CURVE_IOU)
        class_rows = [row for row in predictions if row["label"] == class_id]
        class_rows.sort(key=lambda row: row["score"], reverse=True)
        scores = np.asarray([row["score"] for row in class_rows], dtype=np.float64)
        tp_count, fp_count = _counts_on_confidence_grid(scores, tp, fp, thresholds)
        denominator = tp_count + fp_count
        precision = np.divide(
            tp_count,
            denominator,
            out=np.ones_like(tp_count),
            where=denominator > 0,
        )
        recall = tp_count / max(gt_count, 1)
        f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
        ap50, recall_grid, pr_precision = _precision_recall_envelope(tp, fp, gt_count)
        output["classes"][class_id] = {
            "name": class_name,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "ap50": ap50,
            "pr_recall": recall_grid,
            "pr_precision": pr_precision,
            "gt_count": gt_count,
            "prediction_count": len(scores),
        }
        all_scores.append(scores)
        all_tp.append(tp)
        all_fp.append(fp)

    tp = np.concatenate(all_tp) if all_tp else np.empty(0)
    fp = np.concatenate(all_fp) if all_fp else np.empty(0)
    scores = np.concatenate(all_scores) if all_scores else np.empty(0)
    order = np.argsort(-scores, kind="stable")
    scores, tp, fp = scores[order], tp[order], fp[order]
    gt_count = sum(len(item["labels"]) for item in ground_truth.values())
    tp_count, fp_count = _counts_on_confidence_grid(scores, tp, fp, thresholds)
    class_values = list(output["classes"].values())
    output["all"] = {
        # Ultralytics' bold curve is the unweighted mean across classes.
        "precision": np.mean([values["precision"] for values in class_values], axis=0),
        "recall": np.mean([values["recall"] for values in class_values], axis=0),
        "f1": np.mean([values["f1"] for values in class_values], axis=0),
        "ap50": float(np.mean([values["ap50"] for values in class_values])),
        "pr_recall": output["pr_recall_grid"],
        "pr_precision": np.mean(
            [values["pr_precision"] for values in class_values], axis=0
        ),
    }
    return output


def _plot_curves(curves: dict[str, Any], output_dir: Path) -> None:
    thresholds = curves["thresholds"]
    specifications = [
        ("BoxP_curve.png", "precision", "Confidence", "Precision"),
        ("BoxR_curve.png", "recall", "Confidence", "Recall"),
        ("BoxF1_curve.png", "f1", "Confidence", "F1"),
    ]
    for filename, key, xlabel, ylabel in specifications:
        fig, ax = plt.subplots(figsize=(9, 6))
        for index, (class_id, values) in enumerate(curves["classes"].items()):
            ax.plot(
                thresholds,
                values[key],
                color=CLASS_COLORS[index % len(CLASS_COLORS)],
                linewidth=1.8,
                label=values["name"],
            )
        ax.plot(
            thresholds,
            curves["all"][key],
            color="#0000ff",
            linewidth=2.5,
            label="all classes",
        )
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel=xlabel, ylabel=ylabel)
        ax.set_title(f"{ylabel} vs. confidence (IoU ≥ {CURVE_IOU:.2f})")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / filename, dpi=160)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))
    for index, values in enumerate(curves["classes"].values()):
        ax.plot(
            values["pr_recall"],
            values["pr_precision"],
            color=CLASS_COLORS[index % len(CLASS_COLORS)],
            linewidth=1.8,
            label=f"{values['name']} {values['ap50']:.3f}",
        )
    ax.plot(
        curves["all"]["pr_recall"],
        curves["all"]["pr_precision"],
        color="#0000ff",
        linewidth=2.5,
        label=f"all classes {curves['all']['ap50']:.3f} mAP@0.5",
    )
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Recall", ylabel="Precision")
    ax.set_title(f"Precision-Recall curve (IoU ≥ {CURVE_IOU:.2f})")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "BoxPR_curve.png", dpi=160)
    plt.close(fig)


def _confusion_matrix(
    ground_truth: dict[int, dict[str, np.ndarray]],
    predictions: list[dict[str, Any]],
) -> np.ndarray:
    """Build a YOLO-style matrix: rows are predicted, columns are true."""
    nc = cfg.NUM_CLASSES
    background = nc
    matrix = np.zeros((nc + 1, nc + 1), dtype=np.int64)
    predictions_by_image: dict[int, list[dict[str, Any]]] = {}
    for row in predictions:
        if row["score"] > CONFUSION_CONF:
            predictions_by_image.setdefault(row["image_id"], []).append(row)

    for image_id, gt in ground_truth.items():
        true_labels = gt["labels"] - 1  # matrix uses 0-based class indices
        detections = predictions_by_image.get(image_id, [])
        pred_boxes = np.asarray([row["box"] for row in detections], dtype=np.float32).reshape(-1, 4)
        pred_labels = np.asarray([row["label"] - 1 for row in detections], dtype=np.int64)
        ious = _box_iou(gt["boxes"], pred_boxes)
        gt_idx, det_idx = np.where(ious > CONFUSION_IOU)
        if len(gt_idx):
            matches = np.column_stack((gt_idx, det_idx, ious[gt_idx, det_idx]))
            matches = matches[np.argsort(-matches[:, 2], kind="stable")]
            _, first = np.unique(matches[:, 1], return_index=True)
            matches = matches[np.sort(first)]
            matches = matches[np.argsort(-matches[:, 2], kind="stable")]
            _, first = np.unique(matches[:, 0], return_index=True)
            matches = matches[np.sort(first)].astype(np.int64)
        else:
            matches = np.empty((0, 3), dtype=np.int64)

        matched_gt: set[int] = set()
        matched_det: set[int] = set()
        for gt_i, det_i, _ in matches:
            gt_i, det_i = int(gt_i), int(det_i)
            matrix[pred_labels[det_i], true_labels[gt_i]] += 1
            matched_gt.add(gt_i)
            matched_det.add(det_i)
        for gt_i, true_label in enumerate(true_labels):
            if gt_i not in matched_gt:
                matrix[background, true_label] += 1
        for det_i, pred_label in enumerate(pred_labels):
            if det_i not in matched_det:
                matrix[pred_label, background] += 1
    return matrix


def _plot_confusion_matrix(matrix: np.ndarray, output_dir: Path, normalize: bool) -> None:
    names = [*cfg.YOLO_CLASS_NAMES, "background"]
    values = matrix.astype(np.float64)
    if normalize:
        values = values / np.maximum(values.sum(axis=0, keepdims=True), 1e-12)
    shown = values.copy()
    shown[shown < 0.005] = np.nan
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(shown, cmap="Blues", vmin=0, interpolation="none")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.05)
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = shown[row, col]
            if np.isnan(value):
                continue
            label = f"{value:.2f}" if normalize else f"{int(matrix[row, col])}"
            threshold = 0.45 if normalize else 0.45 * max(float(np.nanmax(shown)), 1)
            ax.text(
                col,
                row,
                label,
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
                fontsize=10,
            )
    ax.set_xticks(range(len(names)), names, rotation=90)
    ax.set_yticks(range(len(names)), names)
    ax.set_xlabel("True")
    ax.set_ylabel("Predicted")
    title = "Confusion Matrix Normalized" if normalize else "Confusion Matrix"
    ax.set_title(title)
    fig.tight_layout()
    filename = "confusion_matrix_normalized.png" if normalize else "confusion_matrix.png"
    fig.savefig(output_dir / filename, dpi=180)
    plt.close(fig)


def _run_model(model_key: str, loader: DataLoader, device: torch.device) -> None:
    print(f"Loading {model_key} checkpoint on {device}...")
    if model_key == "ssd_mobilenet":
        model = _build_ssd(device)
        ground_truth, predictions = _predict_ssd(model, loader, device)
    elif model_key == "efficientdet_d0":
        model = _build_effdet(device)
        ground_truth, predictions = _predict_effdet(model, loader, device)
    else:
        raise ValueError(f"Unsupported model: {model_key}")

    curves = _curve_data(ground_truth, predictions)
    matrix = _confusion_matrix(ground_truth, predictions)
    output_dir = cfg.RESULTS_DIR / "runs" / model_key
    output_dir.mkdir(parents=True, exist_ok=True)
    _plot_curves(curves, output_dir)
    _plot_confusion_matrix(matrix, output_dir, normalize=False)
    _plot_confusion_matrix(matrix, output_dir, normalize=True)

    coco_predictions = [
        {
            "image_id": row["image_id"],
            "category_id": row["label"],
            "bbox": [
                float(row["box"][0]),
                float(row["box"][1]),
                float(row["box"][2] - row["box"][0]),
                float(row["box"][3] - row["box"][1]),
            ],
            "score": row["score"],
        }
        for row in predictions
    ]
    metrics = coco_eval.evaluate_predictions(coco_predictions, split="validation")
    summary = {
        "model_key": model_key,
        "split": "validation",
        "images": len(ground_truth),
        "ground_truth_objects": sum(len(x["labels"]) for x in ground_truth.values()),
        "predictions_at_score_floor": len(predictions),
        "curve_iou_threshold": CURVE_IOU,
        "confusion_matrix_confidence_threshold": CONFUSION_CONF,
        "confusion_matrix_iou_threshold": CONFUSION_IOU,
        "confusion_matrix_rows": [*cfg.YOLO_CLASS_NAMES, "background (predicted)"],
        "confusion_matrix_columns": [*cfg.YOLO_CLASS_NAMES, "background (true)"],
        "confusion_matrix": matrix.tolist(),
        "validation_metrics": metrics,
    }
    (output_dir / "evaluation.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"Saved plots to {output_dir} | images={len(ground_truth)}, "
        f"predictions={len(predictions)}, mAP50={metrics['map_50']:.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["ssd_mobilenet", "efficientdet_d0"],
        default=["ssd_mobilenet", "efficientdet_d0"],
    )
    args = parser.parse_args()

    cfg.ensure_dirs()
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_ds = CocoDetectionDataset("validation", transforms=ToTensor())
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )
    for model_key in args.models:
        _run_model(model_key, val_loader, device)


if __name__ == "__main__":
    main()
