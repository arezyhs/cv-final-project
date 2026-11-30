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
from src.make_manifest import load_config, run_make_manifest
from src.predict import predict_manifest
from src.summarize_results import summarize
from src.tune_inference import filter_predictions, tune_and_write_predictions
from src.train_svm import train_all
from src.visualize_detections import visualize


def _run_stage(summary: dict[str, Any], number: str, title: str, action: Any) -> None:
    """Run one numbered stage and retain its output in the final JSON summary."""
    print(f"\n{'=' * 72}\nSTAGE {number} — {title}\n{'=' * 72}", flush=True)
    summary[f"stage_{number}"] = {"title": title, "result": action()}


def run(config: Path, run_test: bool = False, download: bool = False, from_stage: int = 2) -> dict[str, Any]:
    """Run stages 1–8; stage 1 and stage 8 are optional by command flag."""
    interim = Path("data/interim")
    reports = Path("reports")
    figures = reports / "figures"
    models = Path("models")
    outputs = Path("outputs")
    if from_stage < 1 or from_stage > 8:
        raise ValueError("from_stage must be between 1 and 8")
    summary: dict[str, Any] = {"config": str(config), "run_test": run_test, "from_stage": from_stage}

    # 1. Optional download/preparation. Use only when the selected BDD100K subset is absent.
    if download and from_stage <= 1:
        _run_stage(summary, "01", "Download and prepare BDD100K subset", lambda: download_dataset(config, interim))
    else:
        summary["stage_01"] = {"title": "Download and prepare BDD100K subset", "result": "Skipped; use --download for a new workspace."}

    # 2. Parse labels and deterministically make train/validation/test manifests.
    if from_stage <= 2:
        _run_stage(summary, "02", "Create manifests and deterministic data split", lambda: run_make_manifest(config, interim))
    else:
        summary["stage_02"] = {"title": "Create manifests and deterministic data split", "result": "Skipped by --from-stage."}

    # 3. Produce positive ground-truth crops and random background crops.
    if from_stage <= 3:
        _run_stage(summary, "03", "Build balanced training crops", lambda: build_training_data(config, interim, figures))
    else:
        summary["stage_03"] = {"title": "Build balanced training crops", "result": "Skipped by --from-stage."}

    # 4. Analyze the prepared data and save EDA numbers plus charts.
    if from_stage <= 4:
        _run_stage(summary, "04", "Run exploratory data analysis", lambda: run_eda(interim, reports, figures, config))
    else:
        summary["stage_04"] = {"title": "Run exploratory data analysis", "result": "Skipped by --from-stage."}

    # 5. Train baseline HOG and proposed HOG-LBP Linear SVM models.
    if from_stage <= 5:
        _run_stage(summary, "05", "Train HOG and HOG-LBP Linear SVM models", lambda: train_all(config, interim / "training_samples.csv", models))
    else:
        summary["stage_05"] = {"title": "Train HOG and HOG-LBP Linear SVM models", "result": "Skipped by --from-stage."}

    # 6. Run validation inference once with a permissive candidate floor.
    validation = interim / "validation_annotations.json"
    validation_predictions: dict[str, Path] = {variant: outputs / f"validation_{variant}_candidates.json" for variant in ("hog", "hog_lbp")}
    def run_validation_prediction() -> dict[str, Any]:
        result: dict[str, Any] = {}
        for variant in ("hog", "hog_lbp"):
            prediction_path = outputs / f"validation_{variant}_candidates.json"
            result[variant] = predict_manifest(config, models / f"linear_svm_{variant}.joblib", validation, prediction_path)
            validation_predictions[variant] = prediction_path
        return result
    if from_stage <= 6:
        _run_stage(summary, "06", "Run validation inference for both models", run_validation_prediction)
    else:
        summary["stage_06"] = {"title": "Run validation inference for both models", "result": "Skipped by --from-stage."}

    # 7. Select thresholds from validation only, then calculate report artefacts.
    metric_paths: list[Path] = []
    def evaluate_validation() -> dict[str, Any]:
        result: dict[str, Any] = {}
        for variant, prediction_path in validation_predictions.items():
            final_prediction_path = outputs / f"validation_{variant}.json"
            thresholds = tune_and_write_predictions(
                config,
                validation,
                prediction_path,
                final_prediction_path,
                reports / "validation_thresholds.json",
                variant,
            )
            metric_path = reports / f"validation_{variant}_metrics.json"
            result[variant] = evaluate(
                config,
                validation,
                final_prediction_path,
                metric_path,
                figures,
                candidate_predictions=prediction_path,
            )
            result[variant]["confidence_thresholds"] = thresholds
            metric_path.write_text(json.dumps(result[variant], indent=2), encoding="utf-8")
            metric_paths.append(metric_path)
            result[f"{variant}_visualizations"] = visualize(validation, final_prediction_path, figures / f"detections_{variant}")
        result["comparison"] = summarize(metric_paths, reports, figures)
        result["experiment_id"] = append_experiment_records(
            reports,
            load_config(config),
            split="validation",
            model_metrics={variant: result[variant] for variant in validation_predictions},
            artifact_paths={variant: str(reports / f"validation_{variant}_metrics.json") for variant in validation_predictions},
        )
        return result
    if from_stage <= 7:
        _run_stage(summary, "07", "Evaluate validation and create report artefacts", evaluate_validation)
    else:
        summary["stage_07"] = {"title": "Evaluate validation and create report artefacts", "result": "Skipped by --from-stage."}

    # 8. Final test is deliberately optional and should run only after validation decisions are fixed.
    if run_test and from_stage <= 8:
        test = interim / "test_annotations.json"
        test_candidates = outputs / "test_hog_lbp_candidates.json"
        test_prediction = outputs / "test_hog_lbp.json"
        def run_final_test() -> dict[str, Any]:
            threshold_data = json.loads((reports / "validation_thresholds.json").read_text(encoding="utf-8"))
            thresholds = threshold_data["hog_lbp"]["thresholds"]
            prediction = predict_manifest(config, models / "linear_svm_hog_lbp.joblib", test, test_candidates)
            filtered = filter_predictions(json.loads(test_candidates.read_text(encoding="utf-8")), thresholds)
            test_prediction.write_text(json.dumps(filtered, indent=2), encoding="utf-8")
            metrics = evaluate(
                config,
                test,
                test_prediction,
                reports / "test_hog_lbp_metrics.json",
                figures,
                candidate_predictions=test_candidates,
            )
            metrics["confidence_thresholds"] = thresholds
            (reports / "test_hog_lbp_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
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
    print("\nCompleted. Read reports/README.md for the generated artefacts.", flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run numbered HOG versus HOG-LBP experiment stages.")
    parser.add_argument("--config", type=Path, default=Path("configs/project_config.yaml"))
    parser.add_argument("--download", action="store_true", help="Run optional stage 01 to download/prepare the BDD100K subset.")
    parser.add_argument("--run-test", action="store_true", help="Run optional stage 08 after validation choices are final.")
    parser.add_argument("--from-stage", type=int, default=2, help="Resume from this numbered stage (1-8).")
    args = parser.parse_args()
    print(json.dumps(run(args.config, args.run_test, args.download, args.from_stage), indent=2))
