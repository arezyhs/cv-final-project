"""Unit tests for HOG/HOG-LBP feature dimensions, context padding, and VOC AP."""
from __future__ import annotations

import numpy as np

from src.evaluate import compute_voc_ap
from src.features import extract_feature


def test_feature_dimensions_and_l2_fusion() -> None:
    features_cfg = {
        "resize_width": 64,
        "resize_height": 64,
        "context_padding": 0.10,
        "hog_orientations": 9,
        "hog_pixels_per_cell": [8, 8],
        "hog_cells_per_block": [2, 2],
        "lbp_radius": 1,
        "lbp_n_points": 8,
        "lbp_method": "uniform",
        "lbp_grid": [4, 4],
        "lbp_weight": 0.75,
    }
    rng = np.random.default_rng(42)
    img = rng.integers(0, 256, size=(120, 160, 3), dtype=np.uint8)

    hog_vec = extract_feature(img, features_cfg, "hog", box=(20, 20, 100, 100))
    hog_lbp_vec = extract_feature(img, features_cfg, "hog_lbp", box=(20, 20, 100, 100))

    assert hog_vec.shape == (1764,)
    assert hog_lbp_vec.shape == (1924,)
    assert abs(float(np.linalg.norm(hog_vec)) - 1.0) < 1e-4
    lbp_part = hog_lbp_vec[1764:]
    assert abs(float(np.linalg.norm(lbp_part)) - 0.75) < 1e-4


def test_compute_voc_ap_monotonic_envelope() -> None:
    recall = np.array([0.25, 0.25, 0.50, 0.75, 1.00], dtype=np.float64)
    precision = np.array([1.00, 0.50, 0.67, 0.75, 0.80], dtype=np.float64)
    ap = compute_voc_ap(recall, precision)
    # Monotonic envelope: [1.0, 0.8, 0.8, 0.8, 0.8] -> 0.25*1.0 + 0.75*0.8 = 0.85
    assert abs(ap - 0.85) < 1e-6
    assert compute_voc_ap(np.array([]), np.array([])) == 0.0


def test_detect_handles_negative_candidate_scores(monkeypatch) -> None:
    from src import predict

    class DummyModel:
        def decision_function(self, x):
            return np.array([[-0.3, -0.8], [-0.4, -0.9]], dtype=np.float32)

    img = np.zeros((100, 100, 3), dtype=np.uint8)
    monkeypatch.setattr(predict, "selective_search", lambda image, cfg: [(10, 10, 50, 50), (12, 12, 52, 52)])
    bundle = {"variant": "hog", "classes": ["car", "background"], "model": DummyModel()}
    cfg = {
        "dataset": {"classes": ["car"], "background_label": "background"},
        "features": {
            "resize_width": 64,
            "resize_height": 64,
            "context_padding": 0.10,
            "hog_orientations": 9,
            "hog_pixels_per_cell": [8, 8],
            "hog_cells_per_block": [2, 2],
        },
        "inference": {
            "candidate_confidence_threshold": -0.5,
            "nms_iou_threshold": 0.4,
            "class_aspect_ratio_bounds": {"car": [0.5, 2.0]},
        },
    }
    dets = predict.detect(img, bundle, cfg)
    assert len(dets) == 1
    assert abs(dets[0]["score"] - (-0.3)) < 1e-6
