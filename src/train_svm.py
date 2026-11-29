"""Train and save the HOG baseline plus the HOG-LBP proposed Linear SVM models."""
from __future__ import annotations
import argparse, csv, json, time
from collections import Counter
from pathlib import Path
from typing import Any
import cv2, joblib, numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from src.features import extract_feature
from src.make_manifest import load_config

def load_training_matrix(samples_csv: Path, cfg: dict[str, Any], variant: str) -> tuple[np.ndarray, np.ndarray]:
    rows = list(csv.DictReader(samples_csv.open(encoding="utf-8")))
    labels, vectors = [], []
    for row in rows:
        image = cv2.imread(row["crop_path"])
        if image is None: continue
        vectors.append(extract_feature(image, cfg["features"], variant)); labels.append(row["label"])
    if not vectors: raise ValueError(f"No readable crops in {samples_csv}")
    return np.vstack(vectors), np.asarray(labels)

def train_variant(samples_csv: Path, cfg: dict[str, Any], variant: str, c_value: float) -> dict[str, Any]:
    x, y = load_training_matrix(samples_csv, cfg, variant)
    model = make_pipeline(StandardScaler(), LinearSVC(C=c_value, class_weight="balanced", max_iter=int(cfg["training"]["svm_max_iter"])))
    started = time.perf_counter(); model.fit(x, y); elapsed = time.perf_counter() - started
    return {"variant": variant, "model": model, "classes": list(model.classes_), "feature_length": int(x.shape[1]), "sample_counts": dict(Counter(y)), "train_seconds": elapsed, "C": c_value}

def train_all(config: Path, samples: Path, models_dir: Path) -> dict[str, Any]:
    cfg = load_config(config); models_dir.mkdir(parents=True, exist_ok=True)
    c_value = float(cfg["training"]["svm_c_candidates"][1])
    report: dict[str, Any] = {}
    for variant in ("hog", "hog_lbp"):
        bundle = train_variant(samples, cfg, variant, c_value)
        joblib.dump(bundle, models_dir / f"linear_svm_{variant}.joblib")
        report[variant] = {k: v for k, v in bundle.items() if k != "model"}
    (models_dir / "training_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("--config",type=Path,default=Path("configs/project_config.yaml")); p.add_argument("--samples",type=Path,default=Path("data/interim/training_samples.csv")); p.add_argument("--models-dir",type=Path,default=Path("models")); a=p.parse_args(); print(json.dumps(train_all(a.config,a.samples,a.models_dir),indent=2))
