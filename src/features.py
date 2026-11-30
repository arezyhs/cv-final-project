"""Shared handcrafted feature extraction for the HOG and HOG-LBP experiments."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern


def expand_box_with_padding(
    box: tuple[float, float, float, float],
    img_w: int,
    img_h: int,
    context_padding: float = 0.0,
) -> tuple[int, int, int, int]:
    """Expand (x1, y1, x2, y2) by context_padding on each side and clip to image bounds."""
    bx1, by1, bx2, by2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    pad_x = max(0.0, bx2 - bx1) * max(0.0, float(context_padding))
    pad_y = max(0.0, by2 - by1) * max(0.0, float(context_padding))
    x1 = max(0, min(img_w - 1, int(round(bx1 - pad_x))))
    y1 = max(0, min(img_h - 1, int(round(by1 - pad_y))))
    x2 = max(x1 + 1, min(img_w, int(round(bx2 + pad_x))))
    y2 = max(y1 + 1, min(img_h, int(round(by2 + pad_y))))
    return x1, y1, x2, y2


def normalize_crop(
    image_bgr: np.ndarray,
    features: dict[str, Any],
    box: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Crop (with context padding when box is given) and resize a BGR ROI to fixed size."""
    roi = image_bgr
    if box is not None:
        img_h, img_w = image_bgr.shape[:2]
        x1, y1, x2, y2 = expand_box_with_padding(
            box, img_w, img_h, float(features.get("context_padding", 0.0))
        )
        roi = image_bgr[y1:y2, x1:x2]

    target_w = int(features["resize_width"])
    target_h = int(features["resize_height"])
    if roi.shape[1] == target_w and roi.shape[0] == target_h:
        return roi
    interp = cv2.INTER_AREA if (roi.shape[1] >= target_w and roi.shape[0] >= target_h) else cv2.INTER_LINEAR
    return cv2.resize(roi, (target_w, target_h), interpolation=interp)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return (vec / max(norm, 1e-6)).astype(np.float32)


def _hog_from_gray(gray: np.ndarray, features: dict[str, Any]) -> np.ndarray:
    vec = hog(
        gray,
        orientations=int(features["hog_orientations"]),
        pixels_per_cell=tuple(features["hog_pixels_per_cell"]),
        cells_per_block=tuple(features["hog_cells_per_block"]),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)
    return _l2_normalize(vec)


def _lbp_from_gray(gray: np.ndarray, features: dict[str, Any]) -> np.ndarray:
    points = int(features["lbp_n_points"])
    radius = int(features["lbp_radius"])
    method = str(features["lbp_method"])
    grid_rows, grid_cols = (int(v) for v in features.get("lbp_grid", [4, 4]))
    num_bins = points + 2

    codes = local_binary_pattern(gray, P=points, R=radius, method=method)
    h, w = codes.shape[:2]
    row_edges = np.linspace(0, h, grid_rows + 1, dtype=int)
    col_edges = np.linspace(0, w, grid_cols + 1, dtype=int)

    cell_hists: list[np.ndarray] = []
    for r in range(grid_rows):
        for c in range(grid_cols):
            cell = codes[row_edges[r] : row_edges[r + 1], col_edges[c] : col_edges[c + 1]]
            hist = np.bincount(cell.astype(np.int32).ravel(), minlength=num_bins)[:num_bins].astype(np.float32)
            cell_hists.append(hist / max(float(hist.sum()), 1.0))

    return _l2_normalize(np.concatenate(cell_hists).astype(np.float32))


def hog_feature(
    image_bgr: np.ndarray,
    features: dict[str, Any],
    box: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    gray = cv2.cvtColor(normalize_crop(image_bgr, features, box=box), cv2.COLOR_BGR2GRAY)
    return _hog_from_gray(gray, features)


def lbp_feature(
    image_bgr: np.ndarray,
    features: dict[str, Any],
    box: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    gray = cv2.cvtColor(normalize_crop(image_bgr, features, box=box), cv2.COLOR_BGR2GRAY)
    return _lbp_from_gray(gray, features)


def extract_feature(
    image_bgr: np.ndarray,
    features: dict[str, Any],
    variant: str,
    box: tuple[float, float, float, float] | None = None,
) -> np.ndarray:
    """Return L2-normalized HOG for baseline or weighted HOG-LBP fusion for proposed model."""
    gray = cv2.cvtColor(normalize_crop(image_bgr, features, box=box), cv2.COLOR_BGR2GRAY)
    base = _hog_from_gray(gray, features)
    if variant == "hog":
        return base
    if variant == "hog_lbp":
        lbp_vec = _lbp_from_gray(gray, features)
        lbp_weight = float(features.get("lbp_weight", 0.75))
        return np.hstack((base, lbp_weight * lbp_vec)).astype(np.float32)
    raise ValueError("variant must be 'hog' or 'hog_lbp'")
