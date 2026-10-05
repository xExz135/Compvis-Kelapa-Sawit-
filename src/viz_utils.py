"""Plotting helpers shared by the exploration / analysis notebooks."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from . import config as cfg

CATEGORY_COLORS = {
    "ganoderma_affected_palm": "#d62728",       # red = disease signal
    "survey_negative_normal_palm": "#2ca02c",   # green = survey-negative
}


def draw_boxes_on_image(
    image_path: Path,
    boxes_df: pd.DataFrame,
    ax: Optional[plt.Axes] = None,
    title: Optional[str] = None,
):
    """boxes_df must have bbox_x, bbox_y, bbox_w, bbox_h, category_name
    columns (as produced by data_utils.coco_to_dataframe), already filtered
    to the annotations belonging to this one image."""
    img = Image.open(image_path).convert("RGB")
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.imshow(img)
    for _, row in boxes_df.iterrows():
        color = CATEGORY_COLORS.get(row["category_name"], "#1f77b4")
        rect = patches.Rectangle(
            (row["bbox_x"], row["bbox_y"]),
            row["bbox_w"],
            row["bbox_h"],
            linewidth=2,
            edgecolor=color,
            facecolor="none",
        )
        ax.add_patch(rect)
    ax.set_title(title or image_path.name, fontsize=9)
    ax.axis("off")
    return ax


def plot_split_bar(split_df: pd.DataFrame, ax: Optional[plt.Axes] = None):
    """Stacked bar of ganoderma-positive vs survey-negative counts per split."""
    df = split_df[split_df["split"] != "total"]
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    ax.bar(
        df["split"],
        df["ganoderma_affected_palm"],
        label="ganoderma_affected_palm",
        color=CATEGORY_COLORS["ganoderma_affected_palm"],
    )
    ax.bar(
        df["split"],
        df["survey_negative_normal_palm"],
        bottom=df["ganoderma_affected_palm"],
        label="survey_negative_normal_palm",
        color=CATEGORY_COLORS["survey_negative_normal_palm"],
    )
    ax.set_ylabel("accepted object count")
    ax.set_title("Class balance per split")
    ax.legend()
    return ax


def plot_bbox_size_distribution(ann_df: pd.DataFrame, ax: Optional[plt.Axes] = None):
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    for cat, color in CATEGORY_COLORS.items():
        subset = ann_df[ann_df["category_name"] == cat]
        ax.hist(
            subset["bbox_area_px2"] ** 0.5,  # sqrt(area) ~ equivalent side length
            bins=40,
            alpha=0.6,
            label=cat,
            color=color,
        )
    ax.set_xlabel("sqrt(bbox area) [px]  (equivalent square side length)")
    ax.set_ylabel("count")
    ax.set_title("Crown bounding-box size distribution")
    ax.legend()
    return ax
