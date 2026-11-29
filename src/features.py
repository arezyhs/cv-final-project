"""Shared handcrafted feature extraction for the HOG and HOG-LBP experiments."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern


def normalize_crop(image_bgr: np.ndarray, features: dict[str, Any]) -> np.ndarray:
    """Resize a BGR region of interest to the fixed experiment size."""
    return cv2.resize(image_bgr, (int(features["resize_width"]), int(features["resize_height"])), interpolation=cv2.INTER_AREA)


def hog_feature(image_bgr: np.ndarray, features: dict[str, Any]) -> np.ndarray:
    gray = cv2.cvtColor(normalize_crop(image_bgr, features), cv2.COLOR_BGR2GRAY)
    return hog(gray, orientations=int(features["hog_orientations"]), pixels_per_cell=tuple(features["hog_pixels_per_cell"]),
               cells_per_block=tuple(features["hog_cells_per_block"]), block_norm="L2-Hys", feature_vector=True).astype(np.float32)


def lbp_feature(image_bgr: np.ndarray, features: dict[str, Any]) -> np.ndarray:
    gray = cv2.cvtColor(normalize_crop(image_bgr, features), cv2.COLOR_BGR2GRAY)
    points, radius = int(features["lbp_n_points"]), int(features["lbp_radius"])
    codes = local_binary_pattern(gray, P=points, R=radius, method=str(features["lbp_method"]))
    hist, _ = np.histogram(codes, bins=np.arange(points + 3), range=(0, points + 2))
    return (hist.astype(np.float32) / max(float(hist.sum()), 1.0))


def extract_feature(image_bgr: np.ndarray, features: dict[str, Any], variant: str) -> np.ndarray:
    """Return HOG for baseline or concatenated HOG-LBP for the proposed model."""
    base = hog_feature(image_bgr, features)
    if variant == "hog":
        return base
    if variant == "hog_lbp":
        return np.hstack((base, lbp_feature(image_bgr, features))).astype(np.float32)
    raise ValueError("variant must be 'hog' or 'hog_lbp'")
