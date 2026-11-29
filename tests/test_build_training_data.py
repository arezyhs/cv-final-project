"""Unit tests for Stage 2 balanced positive and negative crop generation."""

from __future__ import annotations

import numpy as np

from src.build_training_data import compute_iou, crop_and_resize, sample_balanced_positives


def test_compute_iou_cases() -> None:
    assert compute_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert compute_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    iou = compute_iou((0, 0, 10, 10), (5, 0, 15, 10))
    assert abs(iou - (50.0 / 150.0)) < 1e-6


def test_crop_and_resize_shape_and_hflip() -> None:
    img = np.zeros((100, 120, 3), dtype=np.uint8)
    img[:, :60] = [255, 0, 0]
    img[:, 60:] = [0, 255, 0]

    crop_orig = crop_and_resize(img, (20, 10, 100, 90), 96, 96, horizontal_flip=False)
    crop_flip = crop_and_resize(img, (20, 10, 100, 90), 96, 96, horizontal_flip=True)

    assert crop_orig.shape == (96, 96, 3)
    assert crop_flip.shape == (96, 96, 3)
    assert not np.array_equal(crop_orig, crop_flip)


def test_sample_balanced_positives_balances_minority_with_hflip() -> None:
    records = []
    for i in range(6):
        boxes = [{"category": "car", "x1": 10, "y1": 10, "x2": 60, "y2": 60} for _ in range(5)]
        if i < 4:
            boxes.append({"category": "person", "x1": 10, "y1": 10, "x2": 50, "y2": 80})
        if i < 2:
            boxes.append({"category": "bus", "x1": 20, "y1": 20, "x2": 100, "y2": 90})
        records.append(
            {
                "image_name": f"img_{i}.jpg",
                "image_path": f"fake/img_{i}.jpg",
                "boxes": boxes,
            }
        )

    selected, target = sample_balanced_positives(
        records,
        classes=["car", "person", "bus"],
        seed=42,
        allow_hflip_augment=True,
    )

    assert target == 4  # bus has 2 -> doubled to 4, matching person=4
    counts = {c: sum(1 for s in selected if s["category"] == c) for c in ["car", "person", "bus"]}
    assert counts == {"car": 4, "person": 4, "bus": 4}
    bus_flips = sum(1 for s in selected if s["category"] == "bus" and s["hflip"])
    assert bus_flips == 2
