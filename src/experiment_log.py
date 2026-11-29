"""Persist one reproducible record for each completed validation or test run."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo


def _mean_class_metric(metrics: dict[str, Any], key: str) -> float:
    values = [float(item[key]) for item in metrics["classes"].values()]
    return sum(values) / len(values) if values else 0.0


def _configuration_snapshot(config: dict[str, Any]) -> dict[str, Any]:
    """Keep only parameters that affect data, model, inference, and evaluation."""
    return {key: config[key] for key in ("dataset", "features", "training", "inference", "evaluation")}


def append_experiment_records(
    reports_dir: Path,
    config: dict[str, Any],
    split: str,
    model_metrics: dict[str, dict[str, Any]],
    artifact_paths: dict[str, str],
    note: str = "",
) -> str:
    """Append JSONL and Markdown records, returning the shared experiment ID."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(ZoneInfo("Asia/Jakarta"))
    experiment_id = f"{split}-{timestamp.strftime('%Y%m%d-%H%M%S-%f')}"
    snapshot = _configuration_snapshot(config)
    config_hash = hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    records: list[dict[str, Any]] = []

    for model, metrics in model_metrics.items():
        records.append(
            {
                "experiment_id": experiment_id,
                "timestamp_wib": timestamp.isoformat(timespec="seconds"),
                "split": split,
                "model": model,
                "mAP@0.5": float(metrics["mAP@0.5"]),
                "precision": _mean_class_metric(metrics, "precision"),
                "recall": _mean_class_metric(metrics, "recall"),
                "f1": _mean_class_metric(metrics, "f1"),
                "seconds_per_image": float(metrics["seconds_per_image"]),
                "image_count": int(metrics["images"]),
                "config_hash": config_hash,
                "artifacts": artifact_paths.get(model, ""),
                "note": note,
                "config": snapshot,
            }
        )

    history_path = reports_dir / "experiment_history.jsonl"
    with history_path.open("a", encoding="utf-8") as history:
        for record in records:
            history.write(json.dumps(record, ensure_ascii=False) + "\n")

    markdown_path = reports_dir / "experiment_log.md"
    with markdown_path.open("a", encoding="utf-8") as log:
        for record in records:
            note_suffix = f"; {note}" if note else ""
            log.write(
                f"| {timestamp.strftime('%Y-%m-%d %H:%M')} WIB | {experiment_id} | "
                f"{record['model']} | {split} | {record['mAP@0.5']:.4f} | "
                f"{record['precision']:.4f} | {record['recall']:.4f} | "
                f"{record['f1']:.4f} | {record['seconds_per_image']:.3f} | "
                f"images={record['image_count']}; cfg={config_hash}; {record['artifacts']}{note_suffix} |\n"
            )

    return experiment_id
