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


def test_sample_balanced_positives_respects_per_class_cap() -> None:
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
        max_per_class=3,
        allow_hflip_augment=False,
    )

    assert target == 3
    counts = {c: sum(1 for s in selected if s["category"] == c) for c in ["car", "person", "bus"]}
    assert counts == {"car": 3, "person": 3, "bus": 2}
    bus_flips = sum(1 for s in selected if s["category"] == "bus" and s["hflip"])
    assert bus_flips == 0


def test_sample_balanced_positives_with_hflip_augment_and_context_padding() -> None:
    records = [
        {
            "image_name": "img_0.jpg",
            "image_path": "fake/img_0.jpg",
            "boxes": [
                {"category": "car", "x1": 10, "y1": 10, "x2": 60, "y2": 60},
                {"category": "car", "x1": 70, "y1": 10, "x2": 110, "y2": 60},
                {"category": "person", "x1": 20, "y1": 20, "x2": 50, "y2": 80},
            ],
        }
    ]
    selected, _ = sample_balanced_positives(
        records,
        classes=["car", "person"],
        seed=42,
        max_per_class=2,
        allow_hflip_augment=True,
    )
    assert sum(1 for s in selected if s["category"] == "person") == 2
    assert sum(1 for s in selected if s["category"] == "person" and s["hflip"]) == 1

    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[20:80, 20:80] = [255, 255, 255]
    no_pad = crop_and_resize(img, (20, 20, 80, 80), 64, 64, context_padding=0.0)
    with_pad = crop_and_resize(img, (20, 20, 80, 80), 64, 64, context_padding=0.10)
    assert np.all(no_pad == 255)
    assert with_pad[0, 0, 0] == 0
