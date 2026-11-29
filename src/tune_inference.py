"""Select class-specific detection thresholds using the validation partition only."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from src.evaluate import calculate_metrics
from src.make_manifest import load_config


def filter_predictions(
    predictions: list[dict[str, Any]], thresholds: dict[str, float]
) -> list[dict[str, Any]]:
    """Retain only detections that pass their class-specific validation threshold."""
    return [
        {
            **row,
            "detections": [
                detection
                for detection in row["detections"]
                if float(detection["score"]) >= float(thresholds[detection["category"]])
            ],
        }
        for row in predictions
    ]


def _candidate_thresholds(scores: list[float], count: int, floor: float) -> list[float]:
    if not scores:
        return [floor]
    quantiles = np.linspace(0.25, 0.995, max(2, count))
    return sorted({floor, *(float(v) for v in np.quantile(scores, quantiles))})


def tune_and_write_predictions(
    config_path: Path,
    annotations_path: Path,
    candidate_path: Path,
    output_path: Path,
    threshold_report_path: Path,
    variant: str,
) -> dict[str, float]:
    """Optimize F1 per class on validation candidates and save final predictions."""
    cfg = load_config(config_path)
    records = json.loads(annotations_path.read_text(encoding="utf-8"))
    candidates = json.loads(candidate_path.read_text(encoding="utf-8"))
    floor = float(cfg["inference"]["candidate_confidence_threshold"])
    candidate_count = int(cfg["inference"]["threshold_tuning_quantiles"])
    thresholds: dict[str, float] = {}

    for label in tqdm(cfg["dataset"]["classes"], desc=f"Tuning thresholds ({variant})", unit="class", file=sys.stdout, dynamic_ncols=True):
        scores = [float(d["score"]) for row in candidates for d in row["detections"] if d["category"] == label]
        best: tuple[float, float, float] | None = None
        for threshold in _candidate_thresholds(scores, candidate_count, floor):
            report, _, _ = calculate_metrics(cfg, records, filter_predictions(candidates, {**thresholds, label: threshold, **{name: floor for name in cfg["dataset"]["classes"] if name not in thresholds and name != label}}))
            metric = report["classes"][label]
            candidate = (float(metric["f1"]), float(metric["precision"]), threshold)
            if best is None or candidate > best:
                best = candidate
        thresholds[label] = best[2] if best else floor
        print(f"  {label}: threshold={thresholds[label]:.4f}", flush=True)

    final_predictions = filter_predictions(candidates, thresholds)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(final_predictions, indent=2), encoding="utf-8")

    payload = {
        "variant": variant,
        "selection_split": "validation",
        "objective": "per-class F1@0.5",
        "candidate_floor": floor,
        "thresholds": thresholds,
        "candidate_predictions": str(candidate_path),
        "final_predictions": str(output_path),
    }
    existing = json.loads(threshold_report_path.read_text(encoding="utf-8")) if threshold_report_path.exists() else {}
    existing[variant] = payload
    threshold_report_path.parent.mkdir(parents=True, exist_ok=True)
    threshold_report_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return thresholds
