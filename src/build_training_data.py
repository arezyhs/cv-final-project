"""Stage 2: Build class-balanced positive crops and Selective Search negative crops."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from src.make_manifest import load_config


def compute_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    """Compute Intersection over Union (IoU) between two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0.0 else 0.0


def extract_selective_search_proposals(
    image_bgr: np.ndarray,
    mode: str = "fast",
    max_proposals: int = 600,
    min_width: int = 32,
    min_height: int = 32,
) -> list[tuple[int, int, int, int]]:
    """Run OpenCV Selective Search and return filtered (x1, y1, x2, y2) proposals."""
    ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
    ss.setBaseImage(image_bgr)
    if mode == "quality":
        ss.switchToSelectiveSearchQuality()
    else:
        ss.switchToSelectiveSearchFast()

    rects = ss.process()
    img_h, img_w = image_bgr.shape[:2]
    proposals: list[tuple[int, int, int, int]] = []
    seen: set[tuple[int, int, int, int]] = set()

    for x, y, w, h in rects:
        if w < min_width or h < min_height:
            continue
        x1 = max(0, int(x))
        y1 = max(0, int(y))
        x2 = min(img_w, int(x + w))
        y2 = min(img_h, int(y + h))
        if (x2 - x1) < min_width or (y2 - y1) < min_height:
            continue
        box = (x1, y1, x2, y2)
        if box in seen:
            continue
        seen.add(box)
        proposals.append(box)
        if len(proposals) >= max_proposals:
            break

    return proposals


def crop_and_resize(
    image_bgr: np.ndarray,
    box: tuple[float, float, float, float],
    target_width: int,
    target_height: int,
    horizontal_flip: bool = False,
) -> np.ndarray:
    """Crop a bounding box from image_bgr, optionally flip horizontally, and resize."""
    img_h, img_w = image_bgr.shape[:2]
    x1 = max(0, min(img_w - 1, int(round(box[0]))))
    y1 = max(0, min(img_h - 1, int(round(box[1]))))
    x2 = max(x1 + 1, min(img_w, int(round(box[2]))))
    y2 = max(y1 + 1, min(img_h, int(round(box[3]))))

    crop = image_bgr[y1:y2, x1:x2]
    if horizontal_flip:
        crop = cv2.flip(crop, 1)

    interp = cv2.INTER_AREA if (crop.shape[1] >= target_width and crop.shape[0] >= target_height) else cv2.INTER_LINEAR
    return cv2.resize(crop, (target_width, target_height), interpolation=interp)


def sample_balanced_positives(
    records: list[dict[str, Any]],
    classes: list[str],
    seed: int,
    allow_hflip_augment: bool = True,
) -> tuple[list[dict[str, Any]], int]:
    """Select an equal number of positive boxes per class (using hflip for minority classes)."""
    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        for box in rec["boxes"]:
            cat = box["category"]
            if cat in classes:
                by_class[cat].append(
                    {
                        "category": cat,
                        "image_name": rec["image_name"],
                        "image_path": rec["image_path"],
                        "x1": box["x1"],
                        "y1": box["y1"],
                        "x2": box["x2"],
                        "y2": box["y2"],
                    }
                )

    counts = sorted(len(by_class[c]) for c in classes)
    if not counts or counts[0] == 0:
        raise ValueError(f"Cannot balance classes; empty class found: { {c: len(by_class[c]) for c in classes} }")

    min_count = counts[0]
    if allow_hflip_augment and len(counts) > 1 and counts[1] > min_count:
        target_per_class = min(min_count * 2, counts[1])
    else:
        target_per_class = min_count

    selected: list[dict[str, Any]] = []
    for idx, cls_name in enumerate(sorted(classes)):
        pool = list(by_class[cls_name])
        rng = random.Random(seed + idx + 1)
        rng.shuffle(pool)

        if len(pool) >= target_per_class:
            for item in pool[:target_per_class]:
                selected.append({**item, "hflip": False})
        else:
            for item in pool:
                selected.append({**item, "hflip": False})
            needed_aug = target_per_class - len(pool)
            for item in pool[:needed_aug]:
                selected.append({**item, "hflip": True})

    return selected, target_per_class


def _process_negative_image(task: tuple[dict[str, Any], dict[str, Any]]) -> list[dict[str, Any]]:
    """Worker function: run Selective Search on one image and return negative crop specs."""
    rec, params = task
    img = cv2.imread(rec["image_path"])
    if img is None:
        return []

    proposals = extract_selective_search_proposals(
        img,
        mode=params["ss_mode"],
        max_proposals=params["max_proposals"],
        min_width=params["min_prop_w"],
        min_height=params["min_prop_h"],
    )
    gt_boxes = [(b["x1"], b["y1"], b["x2"], b["y2"]) for b in rec["boxes"]]

    neg_candidates: list[tuple[tuple[int, int, int, int], float]] = []
    for prop in proposals:
        max_iou = max((compute_iou(prop, gt) for gt in gt_boxes), default=0.0)
        if max_iou <= params["negative_iou_max"]:
            neg_candidates.append((prop, max_iou))

    rng = random.Random(f"{params['seed']}:{rec['image_name']}")
    limit = min(params["neg_per_image"], len(neg_candidates))
    chosen = rng.sample(neg_candidates, limit) if limit < len(neg_candidates) else neg_candidates

    out_dir = Path(params["neg_dir"])
    rows: list[dict[str, Any]] = []
    stem = Path(rec["image_name"]).stem
    for idx, (box, max_iou) in enumerate(chosen):
        crop = crop_and_resize(img, box, params["resize_w"], params["resize_h"], horizontal_flip=False)
        crop_path = out_dir / f"{stem}_neg_{idx:02d}.png"
        cv2.imwrite(str(crop_path), crop)
        rows.append(
            {
                "sample_id": f"{stem}_neg_{idx:02d}",
                "split": "train",
                "label": "background",
                "is_positive": 0,
                "source_image": rec["image_name"],
                "image_path": rec["image_path"],
                "crop_path": crop_path.as_posix(),
                "x1": box[0],
                "y1": box[1],
                "x2": box[2],
                "y2": box[3],
                "max_iou": round(max_iou, 4),
                "hflip": 0,
                "seed": params["seed"],
            }
        )

    return rows


def save_region_proposal_visualization(
    records: list[dict[str, Any]],
    neg_rows: list[dict[str, Any]],
    out_path: Path,
    num_images: int = 4,
) -> None:
    """Save a 2x2 visualization of GT boxes and sampled negative Selective Search boxes."""
    negs_by_img: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in neg_rows:
        negs_by_img[row["source_image"]].append(row)

    chosen = [r for r in records if negs_by_img.get(r["image_name"])][:num_images]
    if not chosen:
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for ax, rec in zip(axes.flat, chosen):
        img_bgr = cv2.imread(rec["image_path"])
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(img_rgb)

        for box in rec["boxes"]:
            rect = plt.Rectangle(
                (box["x1"], box["y1"]),
                box["x2"] - box["x1"],
                box["y2"] - box["y1"],
                fill=False,
                edgecolor="lime",
                linewidth=2,
            )
            ax.add_patch(rect)
            ax.text(
                box["x1"],
                max(0, box["y1"] - 4),
                box["category"],
                color="lime",
                fontsize=8,
                bbox=dict(facecolor="black", alpha=0.5, pad=1),
            )

        for neg in negs_by_img[rec["image_name"]]:
            rect = plt.Rectangle(
                (neg["x1"], neg["y1"]),
                neg["x2"] - neg["x1"],
                neg["y2"] - neg["y1"],
                fill=False,
                edgecolor="red",
                linewidth=1,
                linestyle="--",
            )
            ax.add_patch(rect)

        ax.set_title(f"{rec['image_name']} (GT: green, Neg SS: red)", fontsize=9)
        ax.axis("off")

    for ax in axes.flat[len(chosen):]:
        ax.axis("off")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def build_training_data(
    config_path: Path,
    interim_dir: Path,
    figures_dir: Path,
    workers: int | None = None,
) -> dict[str, Any]:
    """Generate class-balanced positive crops and Selective Search negative crops."""
    t_start = time.perf_counter()
    cfg = load_config(config_path)
    ds = cfg["dataset"]
    feat = cfg["features"]
    tr = cfg["training"]
    inf = cfg["inference"]

    ann_path = interim_dir / "train_annotations.json"
    if not ann_path.is_file():
        raise FileNotFoundError(f"Train annotations not found: {ann_path}")

    with ann_path.open("r", encoding="utf-8") as f:
        train_records: list[dict[str, Any]] = json.load(f)

    seed = int(ds["random_seed"])
    classes = list(ds["classes"])
    resize_w = int(feat["resize_width"])
    resize_h = int(feat["resize_height"])

    crops_root = interim_dir / "crops"
    pos_root = crops_root / "positives"
    neg_root = crops_root / "negatives"
    neg_root.mkdir(parents=True, exist_ok=True)
    for cls_name in classes:
        (pos_root / cls_name).mkdir(parents=True, exist_ok=True)

    # 1. Class-balanced positive crops
    pos_specs, target_per_class = sample_balanced_positives(
        train_records, classes=classes, seed=seed, allow_hflip_augment=True
    )
    specs_by_img: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for idx, spec in enumerate(pos_specs):
        specs_by_img[spec["image_path"]].append((idx, spec))

    pos_rows: list[dict[str, Any]] = []
    pos_class_counts: Counter[str] = Counter()
    pos_hflip_counts: Counter[str] = Counter()

    for img_path, indexed_specs in tqdm(specs_by_img.items(), desc="Saving positive crops"):
        img = cv2.imread(img_path)
        if img is None:
            continue
        for idx, spec in indexed_specs:
            crop = crop_and_resize(
                img,
                (spec["x1"], spec["y1"], spec["x2"], spec["y2"]),
                target_width=resize_w,
                target_height=resize_h,
                horizontal_flip=spec["hflip"],
            )
            sample_id = f"{Path(spec['image_name']).stem}_{spec['category']}_{idx:04d}"
            crop_path = pos_root / spec["category"] / f"{sample_id}.png"
            cv2.imwrite(str(crop_path), crop)

            pos_class_counts[spec["category"]] += 1
            if spec["hflip"]:
                pos_hflip_counts[spec["category"]] += 1

            pos_rows.append(
                {
                    "sample_id": sample_id,
                    "split": "train",
                    "label": spec["category"],
                    "is_positive": 1,
                    "source_image": spec["image_name"],
                    "image_path": spec["image_path"],
                    "crop_path": crop_path.as_posix(),
                    "x1": spec["x1"],
                    "y1": spec["y1"],
                    "x2": spec["x2"],
                    "y2": spec["y2"],
                    "max_iou": 1.0,
                    "hflip": int(spec["hflip"]),
                    "seed": seed,
                }
            )

    # 2. Negative crops via Selective Search (parallelized across CPU cores)
    neg_params = {
        "ss_mode": str(inf["selective_search_mode"]),
        "max_proposals": int(inf["max_proposals"]),
        "min_prop_w": int(inf["min_proposal_width"]),
        "min_prop_h": int(inf["min_proposal_height"]),
        "negative_iou_max": float(tr["negative_iou_max"]),
        "neg_per_image": int(tr["initial_negative_proposals_per_image"]),
        "resize_w": resize_w,
        "resize_h": resize_h,
        "neg_dir": neg_root.as_posix(),
        "seed": seed,
    }
    max_workers = workers or max(1, (os.cpu_count() or 2) - 2)
    neg_rows: list[dict[str, Any]] = []

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_process_negative_image, (rec, neg_params)) for rec in train_records]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Selective Search negatives"):
            neg_rows.extend(fut.result())

    neg_rows.sort(key=lambda r: r["sample_id"])
    all_rows = pos_rows + neg_rows

    samples_csv = interim_dir / "training_samples.csv"
    fieldnames = [
        "sample_id",
        "split",
        "label",
        "is_positive",
        "source_image",
        "image_path",
        "crop_path",
        "x1",
        "y1",
        "x2",
        "y2",
        "max_iou",
        "hflip",
        "seed",
    ]
    with samples_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    vis_path = figures_dir / "region_proposals_sample.png"
    save_region_proposal_visualization(train_records, neg_rows, vis_path)

    elapsed = round(time.perf_counter() - t_start, 2)
    total_pos = len(pos_rows)
    total_neg = len(neg_rows)
    stats = {
        "train_images": len(train_records),
        "crop_size": [resize_w, resize_h],
        "target_positives_per_class": target_per_class,
        "total_positives": total_pos,
        "positives_per_class": dict(sorted(pos_class_counts.items())),
        "hflip_augmented_per_class": dict(sorted(pos_hflip_counts.items())),
        "total_negatives": total_neg,
        "neg_to_pos_ratio": round(total_neg / total_pos, 2) if total_pos > 0 else 0.0,
        "selective_search_mode": neg_params["ss_mode"],
        "max_proposals": neg_params["max_proposals"],
        "negative_iou_max": neg_params["negative_iou_max"],
        "seed": seed,
        "elapsed_seconds": elapsed,
    }
    stats_path = interim_dir / "training_data_stats.json"
    with stats_path.open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build balanced positive and Selective Search negative crops.")
    parser.add_argument("--config", type=Path, default=Path("configs/project_config.yaml"))
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--figures-dir", type=Path, default=Path("reports/figures"))
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    stats = build_training_data(
        config_path=args.config,
        interim_dir=args.interim_dir,
        figures_dir=args.figures_dir,
        workers=args.workers,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
