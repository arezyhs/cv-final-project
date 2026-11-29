"""Stage 1: Parse BDD100K annotations, validate bounding boxes, and build reproducible train/val manifests."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: Path) -> dict[str, Any]:
    """Load YAML configuration from disk."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_valid_boxes(
    labels: list[dict[str, Any]] | None,
    allowed_classes: set[str],
    min_width: float,
    min_height: float,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Filter BDD100K labels to valid 2D bounding boxes for the target classes."""
    if not labels:
        return [], Counter()

    valid_boxes: list[dict[str, Any]] = []
    rejected = Counter()

    for label in labels:
        category = label.get("category")
        if category not in allowed_classes:
            continue

        box2d = label.get("box2d")
        if not isinstance(box2d, dict):
            rejected["missing_box2d"] += 1
            continue

        try:
            x1 = float(box2d["x1"])
            y1 = float(box2d["y1"])
            x2 = float(box2d["x2"])
            y2 = float(box2d["y2"])
        except (KeyError, TypeError, ValueError):
            rejected["invalid_coords"] += 1
            continue

        if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
            rejected["degenerate_box"] += 1
            continue

        width = x2 - x1
        height = y2 - y1
        if width < min_width or height < min_height:
            rejected["too_small"] += 1
            continue

        valid_boxes.append(
            {
                "category": category,
                "x1": round(x1, 2),
                "y1": round(y1, 2),
                "x2": round(x2, 2),
                "y2": round(y2, 2),
                "width": round(width, 2),
                "height": round(height, 2),
            }
        )

    return valid_boxes, rejected


def process_split(
    split_name: str,
    labels_path: Path,
    images_dir: Path,
    allowed_classes: set[str],
    min_width: float,
    min_height: float,
    image_limit: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load labels for one split, filter valid samples, and sample deterministically."""
    if not labels_path.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    with labels_path.open("r", encoding="utf-8") as f:
        raw_items = json.load(f)

    candidates: list[dict[str, Any]] = []
    missing_images = 0
    empty_after_filter = 0
    rejected_boxes: Counter[str] = Counter()

    for item in raw_items:
        image_name = item.get("name")
        if not image_name:
            continue

        image_path = images_dir / image_name
        if not image_path.is_file():
            missing_images += 1
            continue

        valid_boxes, item_rejected = parse_valid_boxes(
            item.get("labels"),
            allowed_classes=allowed_classes,
            min_width=min_width,
            min_height=min_height,
        )
        rejected_boxes.update(item_rejected)

        if not valid_boxes:
            empty_after_filter += 1
            continue

        candidates.append(
            {
                "image_name": image_name,
                "split": split_name,
                "image_path": image_path.as_posix(),
                "seed": seed,
                "boxes": valid_boxes,
            }
        )

    # Sort deterministically before sampling so manifest is independent of JSON order.
    candidates.sort(key=lambda rec: rec["image_name"])
    rng = random.Random(seed)
    sample_count = min(image_limit, len(candidates)) if image_limit > 0 else len(candidates)
    sampled = rng.sample(candidates, sample_count) if sample_count < len(candidates) else list(candidates)
    sampled.sort(key=lambda rec: rec["image_name"])

    class_counts: Counter[str] = Counter()
    for rec in sampled:
        for box in rec["boxes"]:
            class_counts[box["category"]] += 1

    stats = {
        "split": split_name,
        "raw_label_entries": len(raw_items),
        "missing_images_on_disk": missing_images,
        "images_without_valid_boxes": empty_after_filter,
        "eligible_images": len(candidates),
        "sampled_images": len(sampled),
        "total_sampled_boxes": sum(class_counts.values()),
        "class_box_counts": dict(sorted(class_counts.items())),
        "rejected_boxes": dict(sorted(rejected_boxes.items())),
    }
    return sampled, stats


def write_split_outputs(
    split_name: str,
    records: list[dict[str, Any]],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Write CSV manifest and JSON annotations for a split."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{split_name}_manifest.csv"
    json_path = output_dir / f"{split_name}_annotations.json"

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_name",
                "split",
                "image_path",
                "seed",
                "num_boxes",
                "classes_present",
            ],
        )
        writer.writeheader()
        for rec in records:
            classes_present = sorted({box["category"] for box in rec["boxes"]})
            writer.writerow(
                {
                    "image_name": rec["image_name"],
                    "split": rec["split"],
                    "image_path": rec["image_path"],
                    "seed": rec["seed"],
                    "num_boxes": len(rec["boxes"]),
                    "classes_present": "|".join(classes_present),
                }
            )

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    return csv_path, json_path


def run_make_manifest(config_path: Path, output_dir: Path) -> dict[str, Any]:
    """Execute manifest generation for train and val splits from config."""
    cfg = load_config(config_path)
    ds = cfg["dataset"]

    raw_root = Path(ds["raw_root"])
    allowed_classes = set(ds["classes"])
    seed = int(cfg.get("project", {}).get("random_seed", ds.get("random_seed", 42)))
    min_width = float(ds["min_box_width"])
    min_height = float(ds["min_box_height"])

    train_records, train_stats = process_split(
        split_name="train",
        labels_path=raw_root / ds["train_labels"],
        images_dir=raw_root / ds["train_images"],
        allowed_classes=allowed_classes,
        min_width=min_width,
        min_height=min_height,
        image_limit=int(ds["train_image_limit"]),
        seed=seed,
    )
    val_records, val_stats = process_split(
        split_name="val",
        labels_path=raw_root / ds["val_labels"],
        images_dir=raw_root / ds["val_images"],
        allowed_classes=allowed_classes,
        min_width=min_width,
        min_height=min_height,
        image_limit=int(ds["val_image_limit"]),
        seed=seed,
    )

    if bool(ds.get("require_configured_image_limits", False)):
        missing_requirements: list[str] = []
        if len(train_records) < int(ds["train_image_limit"]):
            missing_requirements.append(
                f"train: {len(train_records)}/{int(ds['train_image_limit'])} image tersedia"
            )
        if len(val_records) < int(ds["val_image_limit"]):
            missing_requirements.append(
                f"official val: {len(val_records)}/{int(ds['val_image_limit'])} image tersedia"
            )
        if missing_requirements:
            detail = "; ".join(missing_requirements)
            raise RuntimeError(
                f"Subset lokal belum sesuai konfigurasi ({detail}). "
                "Jalankan 'python -m src.run_pipeline --download' untuk menyiapkan ulang subset BDD100K."
            )

    write_split_outputs("train", train_records, output_dir)
    # BDD100K test labels are not public. Reserve two disjoint deterministic
    # subsets from official labelled val for validation and final test instead.
    val_limit = int(ds.get("validation_image_limit", 0))
    test_limit = int(ds.get("test_image_limit", 0))
    if val_limit and test_limit:
        shuffled = list(val_records)
        random.Random(seed).shuffle(shuffled)
        validation_records, test_records = shuffled[:val_limit], shuffled[val_limit:val_limit + test_limit]
        for rec in validation_records:
            rec["split"] = "validation"
        for rec in test_records:
            rec["split"] = "test"
        write_split_outputs("validation", validation_records, output_dir)
        write_split_outputs("test", test_records, output_dir)
        val_stats["validation_images"] = len(validation_records)
        val_stats["test_images"] = len(test_records)
    else:
        write_split_outputs("val", val_records, output_dir)

    summary = {
        "classes": sorted(allowed_classes),
        "random_seed": seed,
        "min_box_width": min_width,
        "min_box_height": min_height,
        "splits": {
            "train": train_stats,
            "val": val_stats,
            "official_val": val_stats,
        },
    }
    stats_path = output_dir / "dataset_stats.json"
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build reproducible train/val manifests from BDD100K annotations."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/project_config.yaml"),
        help="Path to project configuration YAML.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/interim"),
        help="Directory to write manifests and dataset_stats.json.",
    )
    args = parser.parse_args()

    summary = run_make_manifest(args.config, args.output_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
