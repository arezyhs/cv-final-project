"""Tests for automatic experiment-history persistence."""

from __future__ import annotations

import json
from pathlib import Path

from src.experiment_log import append_experiment_records


def test_append_experiment_records_updates_markdown_and_jsonl(tmp_path: Path) -> None:
    log_path = tmp_path / "experiment_log.md"
    log_path.write_text(
        "# Experiment Log\n\n| Date | Experiment ID | Model | Split | mAP@0.5 | Precision | Recall | F1 | Seconds/image | Notes |\n|---|---|---|---|---:|---:|---:|---:|---:|---|\n",
        encoding="utf-8",
    )
    config = {
        "dataset": {"classes": ["car"]},
        "features": {"resize_width": 64},
        "training": {"svm_c_candidates": [0.01]},
        "inference": {"confidence_threshold": 0.0},
        "evaluation": {"iou_threshold": 0.5},
    }
    metrics = {
        "hog": {
            "mAP@0.5": 0.25,
            "seconds_per_image": 1.5,
            "images": 10,
            "classes": {"car": {"precision": 0.4, "recall": 0.5, "f1": 0.44}},
        }
    }

    experiment_id = append_experiment_records(tmp_path, config, "validation", metrics, {"hog": "reports/metric.json"})

    history = (tmp_path / "experiment_history.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(history) == 1
    record = json.loads(history[0])
    assert record["experiment_id"] == experiment_id
    assert record["model"] == "hog"
    assert record["config_hash"]
    assert experiment_id in log_path.read_text(encoding="utf-8")
