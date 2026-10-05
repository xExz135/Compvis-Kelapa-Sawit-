"""
Every model notebook (04-09) ends by calling `save_model_result(...)` so that
10_model_comparison.ipynb can load one consistent schema per model instead of
each notebook inventing its own metrics format.
"""
from __future__ import annotations

import json
import platform
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

from . import config as cfg


@dataclass
class ModelResult:
    model_key: str                       # one of config.MODEL_KEYS
    framework: str                       # e.g. "ultralytics", "torchvision", "effdet"
    params_millions: Optional[float] = None
    model_size_mb: Optional[float] = None
    train_epochs: Optional[int] = None
    train_time_sec: Optional[float] = None

    # Standard COCO-style detection metrics on the TEST split
    map_50_95: Optional[float] = None
    map_50: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None

    # Per-class AP, keyed by class name (esp. the disease-positive class)
    ap_ganoderma_affected_palm: Optional[float] = None
    ap_survey_negative_normal_palm: Optional[float] = None

    # Deployment-relevant numbers (drone / edge inference)
    inference_ms_cpu: Optional[float] = None
    inference_ms_gpu: Optional[float] = None

    notes: str = ""
    logged_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))
    python_version: str = field(default_factory=platform.python_version)


def save_model_result(result: ModelResult):
    cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = cfg.RESULTS_DIR / f"{result.model_key}.json"
    with open(out_path, "w") as f:
        json.dump(asdict(result), f, indent=2)
    print(f"Saved metrics -> {out_path}")
    return out_path


def load_all_results():
    """Load every results/<model_key>.json that exists yet. Missing models
    (notebooks not run) are skipped with a warning rather than raising, so
    10_model_comparison.ipynb can be run after only some models finish."""
    found = {}
    for key in cfg.MODEL_KEYS:
        path = cfg.RESULTS_DIR / f"{key}.json"
        if path.exists():
            with open(path) as f:
                found[key] = json.load(f)
        else:
            print(f"[skip] no results yet for '{key}' ({path} not found)")
    return found
