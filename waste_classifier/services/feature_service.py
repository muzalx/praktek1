"""Layanan ekstraksi fitur untuk citra sampah menggunakan histogram warna dan LBP.

Fungsi yang disediakan di file ini:
- load_image: memuat citra dari path lalu melakukan resize standar.
- extract_color_histogram: membentuk vektor fitur histogram warna HSV.
- extract_lbp_histogram: membentuk vektor fitur tekstur LBP grayscale.
- extract_feature_vector: menggabungkan fitur warna + tekstur dalam satu vektor.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from skimage.feature import local_binary_pattern


class FeatureService:
    def __init__(
        self,
        image_size: tuple[int, int],
        color_bins: int,
        lbp_points: int,
        lbp_radius: int,
    ) -> None:
        self.image_size = image_size
        self.color_bins = color_bins
        self.lbp_points = lbp_points
        self.lbp_radius = lbp_radius

    def load_image(self, image_path: Path) -> np.ndarray:
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Gagal membaca gambar: {image_path}")
        resized = cv2.resize(image, self.image_size)
        return resized

    def extract_color_histogram(self, image_bgr: np.ndarray) -> np.ndarray:
        hsv_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist(
            [hsv_image],
            [0, 1, 2],
            None,
            [self.color_bins, self.color_bins, self.color_bins],
            [0, 180, 0, 256, 0, 256],
        )
        normalized = cv2.normalize(hist, hist).flatten()
        return normalized.astype(np.float32)

    def extract_lbp_histogram(self, image_bgr: np.ndarray) -> np.ndarray:
        gray_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        lbp = local_binary_pattern(
            gray_image,
            P=self.lbp_points,
            R=self.lbp_radius,
            method="uniform",
        )
        n_bins = self.lbp_points + 2
        hist, _ = np.histogram(
            lbp.ravel(),
            bins=n_bins,
            range=(0, n_bins),
            density=True,
        )
        return hist.astype(np.float32)

    def extract_feature_vector(self, image_path: Path) -> np.ndarray:
        image = self.load_image(image_path)
        color_hist = self.extract_color_histogram(image)
        lbp_hist = self.extract_lbp_histogram(image)
        return np.concatenate([color_hist, lbp_hist]).astype(np.float32)
