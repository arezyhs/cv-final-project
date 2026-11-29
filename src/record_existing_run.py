"""Record completed metrics when automatic logging was added after an experiment run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.experiment_log import append_experiment_records
from src.make_manifest import load_config


def record_existing_run(config_path: Path, reports_dir: Path, split: str, metric_paths: list[Path]) -> str:
    """Append completed metric files to the experiment log."""
    metrics: dict[str, dict] = {}
    artifacts: dict[str, str] = {}
    for path in metric_paths:
        model = path.name.removeprefix(f"{split}_").removesuffix("_metrics.json")
        metrics[model] = json.loads(path.read_text(encoding="utf-8"))
        artifacts[model] = str(path)
    return append_experiment_records(
        reports_dir,
        load_config(config_path),
        split,
        metrics,
        artifacts,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Record existing metrics in the experiment history.")
    parser.add_argument("metrics", nargs="+", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/project_config.yaml"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--split", default="validation")
    args = parser.parse_args()
    print(record_existing_run(args.config, args.reports_dir, args.split, args.metrics))
