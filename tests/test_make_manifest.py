"""Unit tests for Stage 1 dataset manifest and annotation validation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.make_manifest import parse_valid_boxes, run_make_manifest


def _write_dummy_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fake-jpg-bytes")


def test_parse_valid_boxes_filters_classes_and_invalid_boxes() -> None:
    labels = [
        {"category": "car", "box2d": {"x1": 10, "y1": 20, "x2": 90, "y2": 80}},
        {"category": "person", "box2d": {"x1": 5, "y1": 5, "x2": 40, "y2": 65}},
        {"category": "truck", "box2d": {"x1": 0, "y1": 0, "x2": 20, "y2": 50}},  # too narrow
        {"category": "bus", "box2d": {"x1": 50, "y1": 50, "x2": 40, "y2": 100}},  # degenerate
        {"category": "car", "box2d": {"x1": -5, "y1": 10, "x2": 50, "y2": 60}},  # negative
        {"category": "lane", "poly2d": []},  # non-box2d category
        {"category": "traffic light", "box2d": {"x1": 10, "y1": 10, "x2": 60, "y2": 70}},  # excluded class
    ]

    valid, rejected = parse_valid_boxes(
        labels,
        allowed_classes={"car", "truck", "bus", "person"},
        min_width=32,
        min_height=32,
    )

    assert len(valid) == 2
    assert {b["category"] for b in valid} == {"car", "person"}
    assert rejected["too_small"] == 1
    assert rejected["degenerate_box"] == 2


def test_run_make_manifest_reproducible_and_separates_splits(tmp_path: Path) -> None:
    raw_root = tmp_path / "bdd100k"
    train_img_dir = raw_root / "images" / "100k" / "train"
    val_img_dir = raw_root / "images" / "100k" / "val"
    labels_dir = raw_root / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    train_entries = []
    for idx, cat in enumerate(["car", "truck", "bus", "person", "car"]):
        name = f"train_{idx:02d}.jpg"
        if idx != 4:
            _write_dummy_image(train_img_dir / name)
        train_entries.append(
            {
                "name": name,
                "labels": [
                    {"category": cat, "box2d": {"x1": 10, "y1": 10, "x2": 60, "y2": 60}}
                ],
            }
        )

    val_entries = [
        {
            "name": "val_00.jpg",
            "labels": [
                {"category": "bus", "box2d": {"x1": 20, "y1": 20, "x2": 120, "y2": 100}},
                {"category": "person", "box2d": {"x1": 5, "y1": 5, "x2": 45, "y2": 85}},
            ],
        },
        {
            "name": "val_01.jpg",
            "labels": [
                {"category": "car", "box2d": {"x1": 0, "y1": 0, "x2": 10, "y2": 10}},  # too small
            ],
        },
    ]
    _write_dummy_image(val_img_dir / "val_00.jpg")
    _write_dummy_image(val_img_dir / "val_01.jpg")

    (labels_dir / "train.json").write_text(json.dumps(train_entries), encoding="utf-8")
    (labels_dir / "val.json").write_text(json.dumps(val_entries), encoding="utf-8")

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        f"""
dataset:
  raw_root: "{raw_root.as_posix()}"
  train_images: "images/100k/train"
  val_images: "images/100k/val"
  train_labels: "labels/train.json"
  val_labels: "labels/val.json"
  classes: ["car", "truck", "bus", "person"]
  train_image_limit: 3
  val_image_limit: 5
  random_seed: 42
  min_box_width: 32
  min_box_height: 32
""",
        encoding="utf-8",
    )

    out_a = tmp_path / "out_a"
    out_b = tmp_path / "out_b"
    summary_a = run_make_manifest(cfg_path, out_a)
    summary_b = run_make_manifest(cfg_path, out_b)

    assert summary_a == summary_b
    assert summary_a["splits"]["train"]["missing_images_on_disk"] == 1
    assert summary_a["splits"]["train"]["sampled_images"] == 3
    assert summary_a["splits"]["val"]["images_without_valid_boxes"] == 1
    assert summary_a["splits"]["val"]["sampled_images"] == 1

    with (out_a / "train_manifest.csv").open("r", encoding="utf-8") as f:
        train_rows = list(csv.DictReader(f))
    with (out_a / "val_manifest.csv").open("r", encoding="utf-8") as f:
        val_rows = list(csv.DictReader(f))

    assert len(train_rows) == 3
    assert all(r["split"] == "train" for r in train_rows)
    assert len(val_rows) == 1
    assert val_rows[0]["image_name"] == "val_00.jpg"
    assert val_rows[0]["classes_present"] == "bus|person"
    assert (out_a / "dataset_stats.json").is_file()
    assert (out_a / "train_annotations.json").is_file()
    assert (out_a / "val_annotations.json").is_file()
