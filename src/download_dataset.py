"""Download BDD100K labels and sampled train/val images via KaggleHub."""

from __future__ import annotations

import argparse
import os
import random
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import kagglehub
from tqdm import tqdm

from src.make_manifest import load_config, parse_valid_boxes, run_make_manifest

DATASET_SLUG = "solesensei/solesensei_bdd100k"
KAGGLE_LABEL_PREFIX = "bdd100k_labels_release/bdd100k/labels"
KAGGLE_IMAGE_PREFIX = "bdd100k/bdd100k/images/100k"


def _download_one(kaggle_path: str, dest_path: Path) -> Path:
    """Download a single file from KaggleHub and copy it to dest_path."""
    if dest_path.is_file() and dest_path.stat().st_size > 0:
        return dest_path
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    cached_path = Path(kagglehub.dataset_download(DATASET_SLUG, path=kaggle_path))
    shutil.copy2(cached_path, dest_path)
    return dest_path


def _select_image_names(
    labels_path: Path,
    allowed_classes: set[str],
    min_width: float,
    min_height: float,
    limit: int,
    seed: int,
) -> list[str]:
    """Deterministically select image filenames that have valid target-class boxes."""
    import json

    with labels_path.open("r", encoding="utf-8") as f:
        raw_items: list[dict[str, Any]] = json.load(f)

    eligible: list[str] = []
    for item in raw_items:
        name = item.get("name")
        if not name:
            continue
        valid_boxes, _ = parse_valid_boxes(
            item.get("labels"),
            allowed_classes=allowed_classes,
            min_width=min_width,
            min_height=min_height,
        )
        if valid_boxes:
            eligible.append(name)

    eligible.sort()
    rng = random.Random(seed)
    if limit > 0 and limit < len(eligible):
        selected = rng.sample(eligible, limit)
        selected.sort()
        return selected
    return eligible


def download_dataset(
    config_path: Path,
    output_dir: Path,
    workers: int = 8,
    keep_cache: bool = False,
) -> None:
    """Download labels, sample train/val images, and generate interim manifests."""
    cfg = load_config(config_path)
    ds = cfg["dataset"]
    raw_root = Path(ds["raw_root"])
    cache_dir = raw_root / "_kaggle_cache"
    os.environ["KAGGLEHUB_CACHE"] = str(cache_dir.resolve())

    # 1. Download full dataset archive in a single KaggleHub call (avoids API 429 rate limits)
    print(f"Downloading dataset {DATASET_SLUG} via KaggleHub...")
    dataset_root = Path(kagglehub.dataset_download(DATASET_SLUG))

    # 2. Copy label JSONs to raw_root/labels/
    for split, label_rel in [("train", ds["train_labels"]), ("val", ds["val_labels"])]:
        dest = raw_root / label_rel
        if not (dest.is_file() and dest.stat().st_size > 0):
            src_label = dataset_root / KAGGLE_LABEL_PREFIX / Path(label_rel).name
            if not src_label.is_file():
                raise FileNotFoundError(f"Expected {split} labels at {src_label}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_label, dest)

    # 3. Copy deterministic image subsets per split
    allowed_classes = set(ds["classes"])
    seed = int(cfg.get("project", {}).get("random_seed", ds.get("random_seed", 42)))
    min_w = float(ds["min_box_width"])
    min_h = float(ds["min_box_height"])

    splits = [
        ("train", raw_root / ds["train_labels"], raw_root / ds["train_images"], int(ds["train_image_limit"])),
        ("val", raw_root / ds["val_labels"], raw_root / ds["val_images"], int(ds["val_image_limit"])),
    ]

    for split_name, labels_path, images_dir, limit in splits:
        names = _select_image_names(
            labels_path=labels_path,
            allowed_classes=allowed_classes,
            min_width=min_w,
            min_height=min_h,
            limit=limit,
            seed=seed,
        )
        images_dir.mkdir(parents=True, exist_ok=True)
        src_img_dir = dataset_root / KAGGLE_IMAGE_PREFIX / split_name
        available_imgs = {p.name: p for p in src_img_dir.rglob("*.jpg")}
        copied = 0
        for name in tqdm(names, desc=f"Copying {split_name}"):
            dest_img = images_dir / name
            if dest_img.is_file() and dest_img.stat().st_size > 0:
                copied += 1
                continue
            src_img = available_imgs.get(name)
            if src_img is not None and src_img.is_file():
                shutil.copy2(src_img, dest_img)
                copied += 1
        print(f"Prepared {copied}/{len(names)} {split_name} images.")

    if not keep_cache and cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)

    # 3. Generate manifests and annotation stats
    summary = run_make_manifest(config_path, output_dir)
    print("Dataset preparation complete:")
    for split_name, split_stats in summary["splits"].items():
        print(
            f"  {split_name}: {split_stats['sampled_images']} images, "
            f"{split_stats['total_sampled_boxes']} boxes {split_stats['class_box_counts']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download BDD100K subset and build manifests.")
    parser.add_argument("--config", type=Path, default=Path("configs/project_config.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--keep-cache", action="store_true")
    args = parser.parse_args()

    download_dataset(
        config_path=args.config,
        output_dir=args.output_dir,
        workers=args.workers,
        keep_cache=args.keep_cache,
    )


if __name__ == "__main__":
    main()
