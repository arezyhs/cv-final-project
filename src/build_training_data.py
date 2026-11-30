"""Stage 3: Build balanced positive crops and proposal-aligned background crops."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
from tqdm import tqdm

from src.features import expand_box_with_padding
from src.make_manifest import load_config
from src.predict import selective_search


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


def crop_and_resize(
    image_bgr: np.ndarray,
    box: tuple[float, float, float, float],
    target_width: int,
    target_height: int,
    horizontal_flip: bool = False,
    context_padding: float = 0.0,
) -> np.ndarray:
    """Crop a bounding box (with optional context padding), optionally flip horizontally, and resize."""
    img_h, img_w = image_bgr.shape[:2]
    x1, y1, x2, y2 = expand_box_with_padding(box, img_w, img_h, context_padding=context_padding)

    crop = image_bgr[y1:y2, x1:x2]
    if horizontal_flip:
        crop = cv2.flip(crop, 1)

    interp = cv2.INTER_AREA if (crop.shape[1] >= target_width and crop.shape[0] >= target_height) else cv2.INTER_LINEAR
    return cv2.resize(crop, (target_width, target_height), interpolation=interp)


def sample_balanced_positives(
    records: list[dict[str, Any]],
    classes: list[str],
    seed: int,
    max_per_class: int,
    allow_hflip_augment: bool = True,
    extra_positives: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Select one deterministic, balanced positive set with optional proposal jitter and flip augmentation."""
    gt_by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        for box in rec["boxes"]:
            cat = box["category"]
            if cat in classes:
                gt_by_class[cat].append(
                    {
                        "category": cat,
                        "image_name": rec["image_name"],
                        "image_path": rec["image_path"],
                        "x1": box["x1"],
                        "y1": box["y1"],
                        "x2": box["x2"],
                        "y2": box["y2"],
                        "max_iou": 1.0,
                        "is_proposal": False,
                    }
                )

    prop_by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in extra_positives or []:
        cat = item["category"]
        if cat in classes:
            prop_by_class[cat].append({**item, "is_proposal": True})

    counts = [len(gt_by_class[c]) + len(prop_by_class[c]) for c in classes]
    if not counts or min(counts) == 0:
        raise ValueError(
            f"Cannot balance classes; empty class found: { {c: len(gt_by_class[c]) for c in classes} }"
        )

    selected: list[dict[str, Any]] = []
    for idx, cls_name in enumerate(sorted(classes)):
        rng = random.Random(seed + idx + 1)
        gt_pool = list(gt_by_class[cls_name])
        prop_pool = list(prop_by_class[cls_name])
        rng.shuffle(gt_pool)
        rng.shuffle(prop_pool)

        if prop_pool:
            prop_quota = min(len(prop_pool), max_per_class // 4)
            gt_quota = min(len(gt_pool), max_per_class - prop_quota)
            chosen = gt_pool[:gt_quota] + prop_pool[:prop_quota]
            remaining = max_per_class - len(chosen)
            if remaining > 0:
                backfill = gt_pool[gt_quota:] + prop_pool[prop_quota:]
                chosen.extend(backfill[:remaining])
        else:
            chosen = gt_pool[:max_per_class]

        for item in chosen:
            selected.append({**item, "hflip": False})
        if allow_hflip_augment and len(chosen) < max_per_class:
            needed = max_per_class - len(chosen)
            for item in chosen[:needed]:
                selected.append({**item, "hflip": True})

    return selected, max_per_class


def _process_proposal_image(
    task: tuple[dict[str, Any], dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract proposal-aligned background crops and optional IoU>=0.65 proposal positives."""
    rec, params = task
    img = cv2.imread(rec["image_path"])
    if img is None:
        return [], []

    gt_items = [
        (b["category"], (b["x1"], b["y1"], b["x2"], b["y2"]))
        for b in rec["boxes"]
    ]
    rng = random.Random(f"{params['seed']}:{rec['image_name']}")
    proposals = selective_search(
        img,
        params["cfg"],
        max_proposals_override=params["candidate_count"],
    )

    neg_candidates: list[tuple[tuple[int, int, int, int], float]] = []
    pos_candidates: list[dict[str, Any]] = []
    pos_iou_min = float(params["positive_proposal_iou_min"])
    neg_iou_max = float(params["negative_iou_max"])
    include_pos = bool(params["include_proposal_positives"])
    target_classes = set(params["classes"])

    for box in proposals:
        best_iou = 0.0
        best_cat = ""
        for cat, gt_box in gt_items:
            iou = compute_iou(box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_cat = cat
        if best_iou < neg_iou_max:
            neg_candidates.append((box, best_iou))
        elif include_pos and best_iou >= pos_iou_min and best_cat in target_classes:
            pos_candidates.append(
                {
                    "category": best_cat,
                    "image_name": rec["image_name"],
                    "image_path": rec["image_path"],
                    "x1": box[0],
                    "y1": box[1],
                    "x2": box[2],
                    "y2": box[3],
                    "max_iou": round(best_iou, 4),
                }
            )

    rng.shuffle(neg_candidates)
    chosen = neg_candidates[: params["neg_per_image"]]

    out_dir = Path(params["neg_dir"])
    neg_rows: list[dict[str, Any]] = []
    stem = Path(rec["image_name"]).stem
    for idx, (box, max_iou) in enumerate(chosen):
        crop = crop_and_resize(
            img,
            box,
            params["resize_w"],
            params["resize_h"],
            horizontal_flip=False,
            context_padding=params["context_padding"],
        )
        crop_path = out_dir / f"{stem}_neg_{idx:02d}.png"
        cv2.imwrite(str(crop_path), crop)
        neg_rows.append(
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

    return neg_rows, pos_candidates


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

        ax.set_title(f"{rec['image_name']} (GT: green, random background: red)", fontsize=9)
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

    ann_path = interim_dir / "train_annotations.json"
    if not ann_path.is_file():
        raise FileNotFoundError(f"Train annotations not found: {ann_path}")

    with ann_path.open("r", encoding="utf-8") as f:
        train_records: list[dict[str, Any]] = json.load(f)

    seed = int(cfg.get("project", {}).get("random_seed", ds.get("random_seed", 42)))
    classes = list(ds["classes"])
    resize_w = int(feat["resize_width"])
    resize_h = int(feat["resize_height"])
    context_padding = float(feat.get("context_padding", 0.0))

    crops_root = interim_dir / "crops"
    pos_root = crops_root / "positives"
    neg_root = crops_root / "negatives"
    if crops_root.exists():
        shutil.rmtree(crops_root)
    neg_root.mkdir(parents=True, exist_ok=True)
    for cls_name in classes:
        (pos_root / cls_name).mkdir(parents=True, exist_ok=True)

    # 1. Run Selective Search on training images to collect negatives and optional proposal-jittered positives.
    include_proposal_positives = bool(tr.get("include_proposal_positives", False))
    prop_params = {
        "cfg": cfg,
        "classes": classes,
        "negative_iou_max": float(tr["negative_iou_max"]),
        "include_proposal_positives": include_proposal_positives,
        "positive_proposal_iou_min": float(tr.get("positive_proposal_iou_min", 0.65)),
        "neg_per_image": int(tr["proposal_negative_crops_per_image"]),
        "candidate_count": int(tr["proposal_negative_candidates_per_image"]),
        "resize_w": resize_w,
        "resize_h": resize_h,
        "context_padding": context_padding,
        "neg_dir": neg_root.as_posix(),
        "seed": seed,
    }
    max_workers = workers or max(1, (os.cpu_count() or 2) - 2)
    neg_rows: list[dict[str, Any]] = []
    proposal_positives: list[dict[str, Any]] = []

    negative_source_count = min(len(train_records), int(tr["proposal_negative_source_images"]))
    negative_sources = list(train_records)
    random.Random(seed).shuffle(negative_sources)
    negative_sources = negative_sources[:negative_source_count]
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_process_proposal_image, (rec, prop_params)) for rec in negative_sources]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Selective Search proposals", unit="image", file=sys.stdout, dynamic_ncols=True):
            n_rows, p_cands = fut.result()
            neg_rows.extend(n_rows)
            if p_cands:
                proposal_positives.extend(p_cands)

    neg_rows.sort(key=lambda r: r["sample_id"])
    rng = random.Random(seed)
    max_background = int(tr["max_background_samples"])
    if len(neg_rows) > max_background:
        neg_rows = rng.sample(neg_rows, max_background)
        neg_rows.sort(key=lambda r: r["sample_id"])

    # 2. Class-balanced positive crops (GT + optional proposal-jittered positives + optional hflip).
    allow_hflip = bool(tr.get("allow_hflip_augment", True))
    pos_specs, target_per_class = sample_balanced_positives(
        train_records,
        classes=classes,
        seed=seed,
        max_per_class=int(tr["max_positive_per_class"]),
        allow_hflip_augment=allow_hflip,
        extra_positives=proposal_positives if include_proposal_positives else None,
    )
    specs_by_img: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for idx, spec in enumerate(pos_specs):
        specs_by_img[spec["image_path"]].append((idx, spec))

    pos_rows: list[dict[str, Any]] = []
    pos_class_counts: Counter[str] = Counter()
    pos_hflip_counts: Counter[str] = Counter()
    pos_proposal_counts: Counter[str] = Counter()

    for img_path, indexed_specs in tqdm(specs_by_img.items(), desc="Saving positive crops", unit="image", file=sys.stdout, dynamic_ncols=True):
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
                context_padding=context_padding,
            )
            sample_id = f"{Path(spec['image_name']).stem}_{spec['category']}_{idx:04d}"
            crop_path = pos_root / spec["category"] / f"{sample_id}.png"
            cv2.imwrite(str(crop_path), crop)

            pos_class_counts[spec["category"]] += 1
            if spec["hflip"]:
                pos_hflip_counts[spec["category"]] += 1
            if spec.get("is_proposal"):
                pos_proposal_counts[spec["category"]] += 1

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
                    "max_iou": spec.get("max_iou", 1.0),
                    "hflip": int(spec["hflip"]),
                    "seed": seed,
                }
            )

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
        "context_padding": context_padding,
        "allow_hflip_augment": allow_hflip,
        "include_proposal_positives": include_proposal_positives,
        "target_positives_per_class": target_per_class,
        "total_positives": total_pos,
        "positives_per_class": dict(sorted(pos_class_counts.items())),
        "hflip_augmented_per_class": dict(sorted(pos_hflip_counts.items())),
        "proposal_positives_per_class": dict(sorted(pos_proposal_counts.items())),
        "total_negatives": total_neg,
        "proposal_negative_source_images": negative_source_count,
        "neg_to_pos_ratio": round(total_neg / total_pos, 2) if total_pos > 0 else 0.0,
        "negative_sampling": "Selective Search proposals with IoU below the configured maximum",
        "negative_iou_max": prop_params["negative_iou_max"],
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
