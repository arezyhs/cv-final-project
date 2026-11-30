"""Train and save the HOG baseline plus the HOG-LBP proposed Linear SVM models."""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.svm import LinearSVC
from tqdm import tqdm

from src.build_training_data import compute_iou
from src.features import extract_feature
from src.make_manifest import load_config
from src.predict import selective_search


def load_training_matrix(samples_csv: Path, cfg: dict[str, Any], variant: str) -> tuple[np.ndarray, np.ndarray]:
    rows = list(csv.DictReader(samples_csv.open(encoding="utf-8")))
    labels, vectors = [], []
    for row in tqdm(rows, desc=f"Extracting {variant} features", unit="crop", file=sys.stdout, dynamic_ncols=True):
        image = cv2.imread(row["crop_path"])
        if image is None:
            continue
        vectors.append(extract_feature(image, cfg["features"], variant))
        labels.append(row["label"])
    if not vectors:
        raise ValueError(f"No readable crops in {samples_csv}")
    return np.vstack(vectors), np.asarray(labels)


def _make_model(cfg: dict[str, Any], c_value: float) -> LinearSVC:
    return LinearSVC(
        C=c_value,
        class_weight=None,
        max_iter=int(cfg["training"]["svm_max_iter"]),
        random_state=int(cfg["project"]["random_seed"]),
    )


def select_c_value(x: np.ndarray, y: np.ndarray, cfg: dict[str, Any]) -> tuple[float, list[dict[str, float]]]:
    """Choose C on a deterministic, stratified crop holdout before final fitting."""
    seed = int(cfg["project"]["random_seed"])
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, holdout_idx = next(splitter.split(x, y))
    trials: list[dict[str, float]] = []
    for c_value in tqdm(
        [float(v) for v in cfg["training"]["svm_c_candidates"]],
        desc="Selecting SVM C",
        unit="trial",
        file=sys.stdout,
        dynamic_ncols=True,
    ):
        model = _make_model(cfg, c_value)
        model.fit(x[train_idx], y[train_idx])
        score = balanced_accuracy_score(y[holdout_idx], model.predict(x[holdout_idx]))
        trials.append({"C": c_value, "balanced_accuracy": float(score)})
        print(f"  C={c_value:g} | holdout balanced accuracy={score:.4f}", flush=True)
    best = max(trials, key=lambda item: (item["balanced_accuracy"], -item["C"]))
    return float(best["C"]), trials


def _hnm_proposals_worker(task: tuple[dict[str, Any], dict[str, Any]]) -> tuple[str, list[tuple[int, int, int, int]]]:
    rec, cfg = task
    image = cv2.imread(rec["image_path"])
    if image is None:
        return rec["image_name"], []
    proposals = selective_search(image, cfg)
    gt_boxes = [(b["x1"], b["y1"], b["x2"], b["y2"]) for b in rec["boxes"]]
    neg_iou_max = float(cfg["training"]["negative_iou_max"])
    filtered = [
        box
        for box in proposals
        if max((compute_iou(box, gt) for gt in gt_boxes), default=0.0) < neg_iou_max
    ]
    return rec["image_name"], filtered


def _sample_hnm_records(train_annotations: Path, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = json.loads(train_annotations.read_text(encoding="utf-8"))
    seed = int(cfg["project"]["random_seed"])
    source_count = min(len(records), int(cfg["training"].get("hard_negative_source_images", 400)))
    pool = list(records)
    random.Random(seed + 99).shuffle(pool)
    return pool[:source_count]


def _precompute_hnm_proposals(
    hnm_records: list[dict[str, Any]],
    cfg: dict[str, Any],
    workers: int | None = None,
) -> dict[str, list[tuple[int, int, int, int]]]:
    max_workers = workers or max(1, (os.cpu_count() or 2) - 2)
    proposals_by_image: dict[str, list[tuple[int, int, int, int]]] = {}
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_hnm_proposals_worker, (rec, cfg)) for rec in hnm_records]
        for fut in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="HNM Selective Search proposals",
            unit="image",
            file=sys.stdout,
            dynamic_ncols=True,
        ):
            img_name, boxes = fut.result()
            proposals_by_image[img_name] = boxes
    return proposals_by_image


def mine_hard_negatives(
    model: LinearSVC,
    hnm_records: list[dict[str, Any]],
    cfg: dict[str, Any],
    variant: str,
    proposals_by_image: dict[str, list[tuple[int, int, int, int]]] | None = None,
) -> np.ndarray:
    """Mine top-scoring false positives on train images where max_iou < negative_iou_max."""
    background = str(cfg["dataset"]["background_label"])
    neg_iou_max = float(cfg["training"]["negative_iou_max"])
    max_samples = int(cfg["training"].get("hard_negative_max_samples", 6000))
    classes = np.asarray(model.classes_)
    hard_items: list[tuple[float, np.ndarray]] = []

    for rec in tqdm(hnm_records, desc=f"Hard Negative Mining ({variant})", unit="image", file=sys.stdout, dynamic_ncols=True):
        image = cv2.imread(rec["image_path"])
        if image is None:
            continue
        if proposals_by_image is not None:
            neg_boxes = proposals_by_image.get(rec["image_name"], [])
        else:
            gt_boxes = [(b["x1"], b["y1"], b["x2"], b["y2"]) for b in rec["boxes"]]
            neg_boxes = [
                box
                for box in selective_search(image, cfg)
                if max((compute_iou(box, gt) for gt in gt_boxes), default=0.0) < neg_iou_max
            ]
        if not neg_boxes:
            continue

        feats = np.vstack(
            [extract_feature(image, cfg["features"], variant, box=box) for box in neg_boxes]
        )
        scores = np.asarray(model.decision_function(feats))
        if scores.ndim == 1:
            scores = np.column_stack((-scores, scores))
        winners = scores.argmax(axis=1)
        for i, idx in enumerate(winners):
            if str(classes[idx]) != background:
                hard_items.append((float(scores[i, idx]), feats[i]))

        if len(hard_items) > max_samples * 2:
            hard_items.sort(key=lambda item: item[0], reverse=True)
            hard_items = hard_items[:max_samples]

    if not hard_items:
        return np.empty((0, 0), dtype=np.float32)

    hard_items.sort(key=lambda item: item[0], reverse=True)
    hard_items = hard_items[:max_samples]
    return np.vstack([vec for _, vec in hard_items]).astype(np.float32)


def train_variant(
    samples_csv: Path,
    cfg: dict[str, Any],
    variant: str,
    hnm_records: list[dict[str, Any]] | None = None,
    proposals_by_image: dict[str, list[tuple[int, int, int, int]]] | None = None,
) -> dict[str, Any]:
    x, y = load_training_matrix(samples_csv, cfg, variant)
    c_round1, c_trials_round1 = select_c_value(x, y, cfg)
    model_round1 = _make_model(cfg, c_round1)
    print(f"Fitting Round 1 {variant} Linear SVM with C={c_round1:g}", flush=True)
    started = time.perf_counter()
    model_round1.fit(x, y)

    hnm_rounds = int(cfg["training"].get("hard_negative_mining_rounds", 0))
    hard_negatives_added = 0
    model = model_round1
    c_final = c_round1
    c_trials_final = c_trials_round1

    if hnm_rounds > 0:
        if hnm_records is None:
            train_ann = samples_csv.parent / "train_annotations.json"
            if train_ann.is_file():
                hnm_records = _sample_hnm_records(train_ann, cfg)
            else:
                hnm_records = []

        if hnm_records:
            background = str(cfg["dataset"]["background_label"])
            for round_idx in range(hnm_rounds):
                x_hard = mine_hard_negatives(model, hnm_records, cfg, variant, proposals_by_image=proposals_by_image)
                if x_hard.size == 0:
                    print(f"  HNM round {round_idx + 1}: no false positives found.", flush=True)
                    break
                y_hard = np.full(x_hard.shape[0], background, dtype=y.dtype)
                x = np.vstack((x, x_hard))
                y = np.concatenate((y, y_hard))
                hard_negatives_added += int(x_hard.shape[0])
                print(f"  HNM round {round_idx + 1}: added {x_hard.shape[0]} hard negatives (total={len(y)})", flush=True)
                c_final, c_trials_final = select_c_value(x, y, cfg)
                model = _make_model(cfg, c_final)
                print(f"Fitting Round {round_idx + 2} {variant} Linear SVM with C={c_final:g}", flush=True)
                model.fit(x, y)

    elapsed = time.perf_counter() - started
    return {
        "variant": variant,
        "model": model,
        "classes": list(model.classes_),
        "feature_length": int(x.shape[1]),
        "sample_counts": dict(Counter(y)),
        "hard_negatives_added": hard_negatives_added,
        "train_seconds": elapsed,
        "C_round1": c_round1,
        "C": c_final,
        "C_selection": c_trials_final,
    }


def train_all(config: Path, samples: Path, models_dir: Path) -> dict[str, Any]:
    cfg = load_config(config)
    models_dir.mkdir(parents=True, exist_ok=True)
    hnm_rounds = int(cfg["training"].get("hard_negative_mining_rounds", 0))
    hnm_records: list[dict[str, Any]] | None = None
    proposals_by_image: dict[str, list[tuple[int, int, int, int]]] | None = None
    if hnm_rounds > 0:
        train_ann = samples.parent / "train_annotations.json"
        if train_ann.is_file():
            hnm_records = _sample_hnm_records(train_ann, cfg)
            proposals_by_image = _precompute_hnm_proposals(hnm_records, cfg)

    report: dict[str, Any] = {}
    for variant in ("hog", "hog_lbp"):
        bundle = train_variant(
            samples,
            cfg,
            variant,
            hnm_records=hnm_records,
            proposals_by_image=proposals_by_image,
        )
        joblib.dump(bundle, models_dir / f"linear_svm_{variant}.joblib")
        report[variant] = {k: v for k, v in bundle.items() if k != "model"}
    (models_dir / "training_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/project_config.yaml"))
    p.add_argument("--samples", type=Path, default=Path("data/interim/training_samples.csv"))
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    a = p.parse_args()
    print(json.dumps(train_all(a.config, a.samples, a.models_dir), indent=2))
