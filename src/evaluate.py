"""Evaluate detections and write machine-readable metrics plus presentation-ready figures."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from src.build_training_data import compute_iou
from src.make_manifest import load_config


def compute_voc_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """Compute PASCAL VOC monotonic precision envelope Average Precision."""
    if len(recall) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def calculate_metrics(
    cfg: dict[str, Any],
    records: list[dict[str, Any]],
    predicted: list[dict[str, Any]],
    split: str = "validation",
) -> tuple[dict[str, Any], dict[str, tuple[np.ndarray, np.ndarray]], list[dict[str, Any]]]:
    """Calculate metrics in memory so threshold selection never writes temporary reports."""
    threshold = float(cfg["evaluation"]["iou_threshold"])
    pred_by_image = {row["image_name"]: row for row in predicted}
    report: dict[str, Any] = {
        "split": split,
        "iou_threshold": threshold,
        "images": len(records),
        "classes": {},
        "seconds_per_image": float(np.mean([r.get("seconds", 0) for r in predicted])) if predicted else 0.0,
    }
    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    rows: list[dict[str, Any]] = []
    ap_values: list[float] = []

    for label in cfg["dataset"]["classes"]:
        gt = {r["image_name"]: [b for b in r["boxes"] if b["category"] == label] for r in records}
        used = {name: set() for name in gt}
        total = sum(len(v) for v in gt.values())
        detections = [
            (name, d)
            for name, result in pred_by_image.items()
            for d in result["detections"]
            if d["category"] == label
        ]
        detections.sort(key=lambda item: item[1]["score"], reverse=True)
        tp, fp = [], []
        for name, det in detections:
            box = (det["x1"], det["y1"], det["x2"], det["y2"])
            overlaps = [compute_iou(box, (b["x1"], b["y1"], b["x2"], b["y2"])) for b in gt.get(name, [])]
            best = int(np.argmax(overlaps)) if overlaps else -1
            matched = best >= 0 and overlaps[best] >= threshold and best not in used[name]
            tp.append(int(matched))
            fp.append(int(not matched))
            if matched:
                used[name].add(best)

        ctp, cfp = np.cumsum(tp), np.cumsum(fp)
        recall = ctp / max(total, 1)
        precision = ctp / np.maximum(ctp + cfp, 1)
        ap = compute_voc_ap(recall, precision)
        p = float(precision[-1]) if len(precision) else 0.0
        r = float(recall[-1]) if len(recall) else 0.0
        metrics = {
            "AP@0.5": ap,
            "precision": p,
            "recall": r,
            "f1": 2 * p * r / max(p + r, 1e-12),
            "ground_truth": total,
            "TP": int(ctp[-1]) if len(ctp) else 0,
            "FP": int(cfp[-1]) if len(cfp) else 0,
            "FN": max(total - (int(ctp[-1]) if len(ctp) else 0), 0),
        }
        report["classes"][label] = metrics
        rows.append({"class": label, **metrics})
        curves[label] = (recall, precision)
        ap_values.append(ap)

    report["mAP@0.5"] = float(np.mean(ap_values)) if ap_values else 0.0
    return report, curves, rows


def evaluate(
    config: Path,
    annotations: Path,
    predictions: Path,
    output: Path,
    figures_dir: Path | None = None,
    candidate_predictions: Path | None = None,
) -> dict[str, Any]:
    cfg = load_config(config)
    split = annotations.stem.replace("_annotations", "")
    records = json.loads(annotations.read_text(encoding="utf-8"))
    predicted = json.loads(predictions.read_text(encoding="utf-8"))
    report, curves, rows = calculate_metrics(cfg, records, predicted, split)

    if candidate_predictions is not None and candidate_predictions.is_file():
        candidates = json.loads(candidate_predictions.read_text(encoding="utf-8"))
        cand_report, cand_curves, _ = calculate_metrics(cfg, records, candidates, split)
        for label in cfg["dataset"]["classes"]:
            report["classes"][label]["AP@0.5"] = cand_report["classes"][label]["AP@0.5"]
        for row in rows:
            row["AP@0.5"] = cand_report["classes"][row["class"]]["AP@0.5"]
        report["mAP@0.5"] = cand_report["mAP@0.5"]
        if cand_report["seconds_per_image"] > 0:
            report["seconds_per_image"] = cand_report["seconds_per_image"]
        curves = cand_curves

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    if figures_dir:
        figures_dir.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(6, 5))
        for label, (recall, precision) in curves.items():
            ax.plot(recall, precision, label=f"{label} (AP={report['classes'][label]['AP@0.5']:.3f})")
        ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.05), title=f"Precision-Recall — {output.stem}")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures_dir / f"{output.stem}_pr_curve.png", dpi=160)
        plt.close(fig)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/project_config.yaml"))
    parser.add_argument("--annotations", type=Path, default=Path("data/interim/validation_annotations.json"))
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--candidate-predictions", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figures-dir", type=Path, default=Path("reports/figures"))
    args = parser.parse_args()
    print(json.dumps(evaluate(args.config, args.annotations, args.predictions, args.output, args.figures_dir, args.candidate_predictions), indent=2))
