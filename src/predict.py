"""Selective Search inference for one saved HOG or HOG-LBP model."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import joblib
import numpy as np
from tqdm import tqdm

from src.features import extract_feature
from src.make_manifest import load_config


def selective_search(
    image: np.ndarray,
    cfg: dict[str, Any],
    max_proposals_override: int | None = None,
) -> list[tuple[int, int, int, int]]:
    """Run Selective Search with geometric pre-filtering and deduplication."""
    inf = cfg["inference"]
    scale = float(inf["downscale"])
    h, w = image.shape[:2]
    small = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)

    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(small)
    if inf["selective_search_mode"] == "quality":
        ss.switchToSelectiveSearchQuality()
    else:
        ss.switchToSelectiveSearchFast()

    min_w = int(inf["min_proposal_width"])
    min_h = int(inf["min_proposal_height"])
    max_area = float(inf.get("max_proposal_area_ratio", 1.0)) * float(w * h)
    min_ar = float(inf.get("min_proposal_aspect_ratio", 0.0))
    max_ar = float(inf.get("max_proposal_aspect_ratio", float("inf")))
    limit = int(max_proposals_override if max_proposals_override is not None else inf["max_proposals"])

    boxes: list[tuple[int, int, int, int]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for x, y, bw, bh in ss.process():
        x1 = max(0, round(x / scale))
        y1 = max(0, round(y / scale))
        x2 = min(w, round((x + bw) / scale))
        y2 = min(h, round((y + bh) / scale))
        pw = x2 - x1
        ph = y2 - y1
        if pw < min_w or ph < min_h:
            continue
        if (pw * ph) > max_area:
            continue
        ar = pw / max(ph, 1)
        if ar < min_ar or ar > max_ar:
            continue
        box = (x1, y1, x2, y2)
        if box in seen:
            continue
        seen.add(box)
        boxes.append(box)
        if len(boxes) >= limit:
            break
    return boxes


def detect(
    image: np.ndarray,
    bundle: dict[str, Any],
    cfg: dict[str, Any],
    confidence_thresholds: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Run Selective Search + feature extraction + LinearSVC + class-wise NMS."""
    proposals = selective_search(image, cfg)
    if not proposals:
        return []

    inf = cfg["inference"]
    background = cfg["dataset"]["background_label"]
    feats = np.vstack(
        [extract_feature(image, cfg["features"], bundle["variant"], box=box) for box in proposals]
    )
    scores = np.asarray(bundle["model"].decision_function(feats))
    if scores.ndim == 1:
        scores = np.column_stack((-scores, scores))

    classes = np.asarray(bundle["classes"])
    winners = scores.argmax(axis=1)
    candidate_floor = float(inf["candidate_confidence_threshold"])
    ar_bounds = inf.get("class_aspect_ratio_bounds", {})

    detections: list[dict[str, Any]] = []
    for box, idx, row in zip(proposals, winners, scores):
        label = str(classes[idx])
        score = float(row[idx])
        threshold = confidence_thresholds.get(label, candidate_floor) if confidence_thresholds else candidate_floor
        if label == background or score < threshold:
            continue
        x1, y1, x2, y2 = box
        if label in ar_bounds:
            min_ar, max_ar = float(ar_bounds[label][0]), float(ar_bounds[label][1])
            ar = (x2 - x1) / max(y2 - y1, 1)
            if ar < min_ar or ar > max_ar:
                continue
        detections.append({"category": label, "score": score, "x1": x1, "y1": y1, "x2": x2, "y2": y2})

    final: list[dict[str, Any]] = []
    nms_iou = float(inf["nms_iou_threshold"])
    for label in cfg["dataset"]["classes"]:
        items = [d for d in detections if d["category"] == label]
        if not items:
            continue
        min_score = min(d["score"] for d in items)
        shifted_scores = [float(d["score"] - min_score + 1.0) for d in items]
        indices = cv2.dnn.NMSBoxes(
            [[d["x1"], d["y1"], d["x2"] - d["x1"], d["y2"] - d["y1"]] for d in items],
            shifted_scores,
            0.0,
            nms_iou,
        )
        final.extend(items[int(i)] for i in np.asarray(indices).reshape(-1))
    return sorted(final, key=lambda d: d["score"], reverse=True)


def predict_manifest(
    config: Path,
    model: Path,
    annotations: Path,
    output: Path,
    confidence_thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    cfg = load_config(config)
    bundle = joblib.load(model)
    records = json.loads(annotations.read_text(encoding="utf-8"))
    output.parent.mkdir(parents=True, exist_ok=True)
    results = []
    total = 0.0
    for rec in tqdm(records, desc=f"Inference {bundle['variant']}", unit="image", file=sys.stdout, dynamic_ncols=True):
        image = cv2.imread(rec["image_path"])
        if image is None:
            continue
        started = time.perf_counter()
        detections = detect(image, bundle, cfg, confidence_thresholds)
        elapsed = time.perf_counter() - started
        total += elapsed
        results.append({"image_name": rec["image_name"], "detections": detections, "seconds": elapsed})
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return {"images": len(results), "seconds_per_image": total / max(len(results), 1), "predictions": str(output)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/project_config.yaml"))
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--annotations", type=Path, default=Path("data/interim/validation_annotations.json"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(predict_manifest(a.config, a.model, a.annotations, a.output), indent=2))
