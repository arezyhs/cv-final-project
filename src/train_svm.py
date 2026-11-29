"""Train and save the HOG baseline plus the HOG-LBP proposed Linear SVM models."""
from __future__ import annotations
import argparse, csv, json, sys, time
from collections import Counter
from pathlib import Path
from typing import Any
import cv2, joblib, numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.svm import LinearSVC
from tqdm import tqdm
from src.features import extract_feature
from src.make_manifest import load_config

def load_training_matrix(samples_csv: Path, cfg: dict[str, Any], variant: str) -> tuple[np.ndarray, np.ndarray]:
    rows = list(csv.DictReader(samples_csv.open(encoding="utf-8")))
    labels, vectors = [], []
    for row in tqdm(rows, desc=f"Extracting {variant} features", unit="crop", file=sys.stdout, dynamic_ncols=True):
        image = cv2.imread(row["crop_path"])
        if image is None: continue
        vectors.append(extract_feature(image, cfg["features"], variant)); labels.append(row["label"])
    if not vectors: raise ValueError(f"No readable crops in {samples_csv}")
    return np.vstack(vectors), np.asarray(labels)

def _make_model(cfg: dict[str, Any], c_value: float):
    return make_pipeline(StandardScaler(), LinearSVC(C=c_value, class_weight="balanced", max_iter=int(cfg["training"]["svm_max_iter"])))


def select_c_value(x: np.ndarray, y: np.ndarray, cfg: dict[str, Any]) -> tuple[float, list[dict[str, float]]]:
    """Choose C on a deterministic, stratified crop holdout before final fitting."""
    seed = int(cfg["project"]["random_seed"])
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, holdout_idx = next(splitter.split(x, y))
    trials: list[dict[str, float]] = []
    for c_value in tqdm([float(v) for v in cfg["training"]["svm_c_candidates"]], desc="Selecting SVM C", unit="trial", file=sys.stdout, dynamic_ncols=True):
        model = _make_model(cfg, c_value)
        model.fit(x[train_idx], y[train_idx])
        score = balanced_accuracy_score(y[holdout_idx], model.predict(x[holdout_idx]))
        trials.append({"C": c_value, "balanced_accuracy": float(score)})
        print(f"  C={c_value:g} | holdout balanced accuracy={score:.4f}", flush=True)
    best = max(trials, key=lambda item: (item["balanced_accuracy"], -item["C"]))
    return float(best["C"]), trials


def train_variant(samples_csv: Path, cfg: dict[str, Any], variant: str) -> dict[str, Any]:
    x, y = load_training_matrix(samples_csv, cfg, variant)
    c_value, c_trials = select_c_value(x, y, cfg)
    model = _make_model(cfg, c_value)
    print(f"Fitting final {variant} Linear SVM with C={c_value:g}", flush=True)
    started = time.perf_counter(); model.fit(x, y); elapsed = time.perf_counter() - started
    return {"variant": variant, "model": model, "classes": list(model.classes_), "feature_length": int(x.shape[1]), "sample_counts": dict(Counter(y)), "train_seconds": elapsed, "C": c_value, "C_selection": c_trials}

def train_all(config: Path, samples: Path, models_dir: Path) -> dict[str, Any]:
    cfg = load_config(config); models_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}
    for variant in ("hog", "hog_lbp"):
        bundle = train_variant(samples, cfg, variant)
        joblib.dump(bundle, models_dir / f"linear_svm_{variant}.joblib")
        report[variant] = {k: v for k, v in bundle.items() if k != "model"}
    (models_dir / "training_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("--config",type=Path,default=Path("configs/project_config.yaml")); p.add_argument("--samples",type=Path,default=Path("data/interim/training_samples.csv")); p.add_argument("--models-dir",type=Path,default=Path("models")); a=p.parse_args(); print(json.dumps(train_all(a.config,a.samples,a.models_dir),indent=2))
