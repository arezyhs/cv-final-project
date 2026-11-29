"""Run the complete experiment in numbered stages and collect report artefacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.build_training_data import build_training_data
from src.download_dataset import download_dataset
from src.eda import run_eda
from src.evaluate import evaluate
from src.experiment_log import append_experiment_records
from src.make_manifest import run_make_manifest
from src.predict import predict_manifest
from src.summarize_results import summarize
from src.train_svm import train_all
from src.visualize_detections import visualize


def _run_stage(summary: dict[str, Any], number: str, title: str, action: Any) -> None:
    """Run one numbered stage and retain its output in the final JSON summary."""
    print(f"\n{'=' * 72}\nSTAGE {number} — {title}\n{'=' * 72}")
    summary[f"stage_{number}"] = {"title": title, "result": action()}


def run(config: Path, run_test: bool = False, download: bool = False) -> dict[str, Any]:
    """Run stages 1–8; stage 1 and stage 8 are optional by command flag."""
    interim = Path("data/interim")
    reports = Path("reports")
    figures = reports / "figures"
    models = Path("models")
    outputs = Path("outputs")
    summary: dict[str, Any] = {"config": str(config), "run_test": run_test}

    # 1. Optional download/preparation. Use only when the selected BDD100K subset is absent.
    if download:
        _run_stage(summary, "01", "Download and prepare BDD100K subset", lambda: download_dataset(config, interim))
    else:
        summary["stage_01"] = {"title": "Download and prepare BDD100K subset", "result": "Skipped; use --download for a new workspace."}

    # 2. Parse labels and deterministically make train/validation/test manifests.
    _run_stage(summary, "02", "Create manifests and deterministic data split", lambda: run_make_manifest(config, interim))

    # 3. Produce positive ground-truth crops and random background crops.
    _run_stage(summary, "03", "Build balanced training crops", lambda: build_training_data(config, interim, figures))

    # 4. Analyze the prepared data and save EDA numbers plus charts.
    _run_stage(summary, "04", "Run exploratory data analysis", lambda: run_eda(interim, reports, figures, config))

    # 5. Train baseline HOG and proposed HOG-LBP Linear SVM models.
    _run_stage(summary, "05", "Train HOG and HOG-LBP Linear SVM models", lambda: train_all(config, interim / "training_samples.csv", models))

    # 6. Run validation inference and create prediction JSON for both variants.
    validation = interim / "validation_annotations.json"
    validation_predictions: dict[str, Path] = {}
    def run_validation_prediction() -> dict[str, Any]:
        result: dict[str, Any] = {}
        for variant in ("hog", "hog_lbp"):
            prediction_path = outputs / f"validation_{variant}.json"
            result[variant] = predict_manifest(config, models / f"linear_svm_{variant}.joblib", validation, prediction_path)
            validation_predictions[variant] = prediction_path
        return result
    _run_stage(summary, "06", "Run validation inference for both models", run_validation_prediction)

    # 7. Calculate metrics, PR curves, visualization, and the ablation comparison.
    metric_paths: list[Path] = []
    def evaluate_validation() -> dict[str, Any]:
        result: dict[str, Any] = {}
        for variant, prediction_path in validation_predictions.items():
            metric_path = reports / f"validation_{variant}_metrics.json"
            result[variant] = evaluate(config, validation, prediction_path, metric_path, figures)
            metric_paths.append(metric_path)
            result[f"{variant}_visualizations"] = visualize(validation, prediction_path, figures / f"detections_{variant}")
        result["comparison"] = summarize(metric_paths, reports, figures)
        result["experiment_id"] = append_experiment_records(
            reports,
            load_config(config),
            split="validation",
            model_metrics={variant: result[variant] for variant in validation_predictions},
            artifact_paths={variant: str(reports / f"validation_{variant}_metrics.json") for variant in validation_predictions},
        )
        return result
    _run_stage(summary, "07", "Evaluate validation and create report artefacts", evaluate_validation)

    # 8. Final test is deliberately optional and should run only after validation decisions are fixed.
    if run_test:
        test = interim / "test_annotations.json"
        test_prediction = outputs / "test_hog_lbp.json"
        def run_final_test() -> dict[str, Any]:
            prediction = predict_manifest(config, models / "linear_svm_hog_lbp.joblib", test, test_prediction)
            metrics = evaluate(config, test, test_prediction, reports / "test_hog_lbp_metrics.json", figures)
            visualizations = visualize(test, test_prediction, figures / "detections_test_hog_lbp")
            experiment_id = append_experiment_records(
                reports,
                load_config(config),
                split="test",
                model_metrics={"hog_lbp": metrics},
                artifact_paths={"hog_lbp": str(reports / "test_hog_lbp_metrics.json")},
            )
            return {"prediction": prediction, "metrics": metrics, "visualizations": visualizations, "experiment_id": experiment_id}
        _run_stage(summary, "08", "Run final test for selected HOG-LBP model", run_final_test)
    else:
        summary["stage_08"] = {"title": "Run final test for selected HOG-LBP model", "result": "Skipped; use --run-test after validation tuning is complete."}

    reports.mkdir(exist_ok=True)
    (reports / "pipeline_run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nCompleted. Read reports/README.md for the generated artefacts.")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run numbered HOG versus HOG-LBP experiment stages.")
    parser.add_argument("--config", type=Path, default=Path("configs/project_config.yaml"))
    parser.add_argument("--download", action="store_true", help="Run optional stage 01 to download/prepare the BDD100K subset.")
    parser.add_argument("--run-test", action="store_true", help="Run optional stage 08 after validation choices are final.")
    args = parser.parse_args()
    print(json.dumps(run(args.config, args.run_test, args.download), indent=2))
