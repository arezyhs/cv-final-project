"""Exploratory Data Analysis (EDA) on prepared BDD100K manifests and training crops."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from src.make_manifest import load_config


def _summarize_numeric(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "min": 0.0, "median": 0.0, "mean": 0.0, "p90": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 2),
        "median": round(float(np.median(arr)), 2),
        "mean": round(float(np.mean(arr)), 2),
        "p90": round(float(np.percentile(arr, 90)), 2),
        "max": round(float(np.max(arr)), 2),
    }


def _analyze_split_images(records: list[dict[str, Any]], desc: str) -> dict[str, Any]:
    resolutions: Counter[str] = Counter()
    brightness: list[float] = []
    boxes_per_image: list[int] = []
    class_counts: Counter[str] = Counter()
    widths_by_cls: dict[str, list[float]] = defaultdict(list)
    heights_by_cls: dict[str, list[float]] = defaultdict(list)
    areas_by_cls: dict[str, list[float]] = defaultdict(list)
    ratios_by_cls: dict[str, list[float]] = defaultdict(list)

    for rec in tqdm(records, desc=desc, unit="image", file=sys.stdout, dynamic_ncols=True):
        img = cv2.imread(rec["image_path"])
        if img is not None:
            h, w = img.shape[:2]
            resolutions[f"{w}x{h}"] += 1
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            brightness.append(float(np.mean(gray)))

        boxes = rec.get("boxes", [])
        boxes_per_image.append(len(boxes))
        for box in boxes:
            cat = box["category"]
            bw = float(box["width"])
            bh = float(box["height"])
            class_counts[cat] += 1
            widths_by_cls[cat].append(bw)
            heights_by_cls[cat].append(bh)
            areas_by_cls[cat].append(bw * bh)
            ratios_by_cls[cat].append(bw / bh if bh > 0 else 0.0)

    dark_images = sum(1 for b in brightness if b < 60.0)
    return {
        "image_count": len(records),
        "resolutions": dict(resolutions),
        "brightness": brightness,
        "brightness_stats": _summarize_numeric(brightness),
        "dark_images_lt_60": dark_images,
        "boxes_per_image": boxes_per_image,
        "boxes_per_image_stats": _summarize_numeric([float(x) for x in boxes_per_image]),
        "class_counts": dict(sorted(class_counts.items())),
        "widths_by_cls": dict(widths_by_cls),
        "heights_by_cls": dict(heights_by_cls),
        "areas_by_cls": dict(areas_by_cls),
        "ratios_by_cls": dict(ratios_by_cls),
    }


def _check_training_crops(
    samples_csv: Path,
    expected_width: int,
    expected_height: int,
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    label_counts: Counter[str] = Counter()
    missing_crops = 0
    bad_shape_crops = 0
    examples_by_label: dict[str, list[str]] = defaultdict(list)

    with samples_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for row in tqdm(rows, desc="Verifying training crops", unit="crop", file=sys.stdout, dynamic_ncols=True):
        label = row["label"]
        label_counts[label] += 1
        crop_path = Path(row["crop_path"])
        if not crop_path.is_file():
            missing_crops += 1
            continue
        img = cv2.imread(str(crop_path))
        if img is None or img.shape != (expected_height, expected_width, 3):
            bad_shape_crops += 1
            continue
        if len(examples_by_label[label]) < 5:
            examples_by_label[label].append(str(crop_path))

    return (
        {
            "total_samples": len(rows),
            "label_counts": dict(sorted(label_counts.items())),
            "missing_crops": missing_crops,
            "bad_shape_crops": bad_shape_crops,
        },
        dict(examples_by_label),
    )


def _plot_class_distribution(
    train_raw_counts: dict[str, int],
    balanced_crop_counts: dict[str, int],
    val_counts: dict[str, int],
    out_path: Path,
) -> None:
    classes = sorted(train_raw_counts.keys())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    panels = [
        (axes[0], classes, [train_raw_counts[c] for c in classes], "Train Raw GT Boxes (Imbalanced)", "#4c72b0"),
        (
            axes[1],
            sorted(balanced_crop_counts.keys()),
            [balanced_crop_counts[c] for c in sorted(balanced_crop_counts.keys())],
            "Training Crops (Balanced Positives + Neg)",
            "#55a868",
        ),
        (axes[2], classes, [val_counts[c] for c in classes], "Val GT Boxes (Natural Distribution)", "#c44e52"),
    ]

    for ax, labels, vals, title, color in panels:
        bars = ax.bar(labels, vals, color=color, edgecolor="black", alpha=0.85)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylabel("Count")
        ax.tick_params(axis="x", rotation=20)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v, str(v), ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_bbox_geometry(train_info: dict[str, Any], out_path: Path) -> None:
    classes = sorted(train_info["class_counts"].keys())
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Boxplot of bounding box areas (log scale)
    area_data = [train_info["areas_by_cls"][c] for c in classes]
    axes[0].boxplot(area_data, tick_labels=classes, showfliers=False)
    axes[0].set_yscale("log")
    axes[0].set_title("Train Bounding Box Area per Class (px², log)", fontweight="bold")
    axes[0].set_ylabel("Area (px²)")

    # Boxplot of aspect ratios (width / height)
    ratio_data = [train_info["ratios_by_cls"][c] for c in classes]
    axes[1].boxplot(ratio_data, tick_labels=classes, showfliers=False)
    axes[1].axhline(1.0, color="gray", linestyle="--", linewidth=1, label="Square (1:1)")
    axes[1].set_title("Train Bounding Box Aspect Ratio (Width / Height)", fontweight="bold")
    axes[1].set_ylabel("Width / Height")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_brightness_and_density(
    train_info: dict[str, Any],
    val_info: dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    axes[0].hist(train_info["brightness"], bins=25, alpha=0.65, label="Train (600)", density=True)
    axes[0].hist(val_info["brightness"], bins=25, alpha=0.65, label="Val (150)", density=True)
    axes[0].axvline(60, color="red", linestyle="--", linewidth=1, label="Dark threshold (60)")
    axes[0].set_title("Image Mean Brightness Distribution (0-255)", fontweight="bold")
    axes[0].set_xlabel("Mean Grayscale Intensity")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    axes[1].hist(train_info["boxes_per_image"], bins=range(1, 22), alpha=0.65, label="Train", density=True)
    axes[1].hist(val_info["boxes_per_image"], bins=range(1, 22), alpha=0.65, label="Val", density=True)
    axes[1].set_title("Target Objects per Image", fontweight="bold")
    axes[1].set_xlabel("Valid GT Boxes per Image")
    axes[1].set_ylabel("Density")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_sample_crops(examples_by_label: dict[str, list[str]], out_path: Path) -> None:
    order = [c for c in ["car", "truck", "bus", "person", "background"] if c in examples_by_label]
    if not order:
        return
    cols = 5
    fig, axes = plt.subplots(len(order), cols, figsize=(10, 2 * len(order)))
    if len(order) == 1:
        axes = [axes]

    for row_idx, label in enumerate(order):
        paths = examples_by_label[label]
        for col_idx in range(cols):
            ax = axes[row_idx][col_idx]
            ax.axis("off")
            if col_idx < len(paths):
                img = cv2.imread(paths[col_idx])
                if img is not None:
                    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if col_idx == 0:
                ax.set_title(label, fontsize=10, fontweight="bold", loc="left")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_eda(
    interim_dir: Path,
    reports_dir: Path,
    figures_dir: Path,
    config_path: Path = Path("configs/project_config.yaml"),
) -> dict[str, Any]:
    """Run full EDA on interim manifests and training crops."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    config = load_config(config_path)
    features = config["features"]
    train_records = json.loads((interim_dir / "train_annotations.json").read_text(encoding="utf-8"))
    eval_annotations = interim_dir / "validation_annotations.json"
    if not eval_annotations.exists():
        eval_annotations = interim_dir / "val_annotations.json"
    val_records = json.loads(eval_annotations.read_text(encoding="utf-8"))

    train_info = _analyze_split_images(train_records, desc="EDA train images")
    val_info = _analyze_split_images(val_records, desc="EDA val images")
    crop_info, crop_examples = _check_training_crops(
        interim_dir / "training_samples.csv",
        expected_width=int(features["resize_width"]),
        expected_height=int(features["resize_height"]),
    )

    _plot_class_distribution(
        train_info["class_counts"],
        crop_info["label_counts"],
        val_info["class_counts"],
        figures_dir / "eda_class_distribution.png",
    )
    _plot_bbox_geometry(train_info, figures_dir / "eda_bbox_geometry.png")
    _plot_brightness_and_density(train_info, val_info, figures_dir / "eda_brightness_and_density.png")
    _plot_sample_crops(crop_examples, figures_dir / "eda_sample_crops.png")

    geometry_summary = {
        cls_name: {
            "width": _summarize_numeric(train_info["widths_by_cls"][cls_name]),
            "height": _summarize_numeric(train_info["heights_by_cls"][cls_name]),
            "aspect_ratio": _summarize_numeric(train_info["ratios_by_cls"][cls_name]),
        }
        for cls_name in sorted(train_info["class_counts"].keys())
    }

    summary = {
        "train": {
            "image_count": train_info["image_count"],
            "resolutions": train_info["resolutions"],
            "brightness": train_info["brightness_stats"],
            "dark_images_lt_60": train_info["dark_images_lt_60"],
            "boxes_per_image": train_info["boxes_per_image_stats"],
            "class_counts": train_info["class_counts"],
            "bbox_geometry": geometry_summary,
        },
        "val": {
            "image_count": val_info["image_count"],
            "resolutions": val_info["resolutions"],
            "brightness": val_info["brightness_stats"],
            "dark_images_lt_60": val_info["dark_images_lt_60"],
            "boxes_per_image": val_info["boxes_per_image_stats"],
            "class_counts": val_info["class_counts"],
        },
        "training_crops": crop_info,
    }

    out_json = reports_dir / "eda_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EDA on prepared BDD100K dataset.")
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--figures-dir", type=Path, default=Path("reports/figures"))
    parser.add_argument("--config", type=Path, default=Path("configs/project_config.yaml"))
    args = parser.parse_args()

    summary = run_eda(args.interim_dir, args.reports_dir, args.figures_dir, args.config)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
