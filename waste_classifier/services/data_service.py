"""Layanan pemuatan dataset dari struktur folder kelas.

Fungsi yang disediakan di file ini:
- collect_image_paths: mengumpulkan daftar path gambar dan label dari folder dataset.
- build_feature_matrix: mengubah semua gambar menjadi matriks fitur dan target label.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from waste_classifier.services.feature_service import FeatureService


class DataService:
    def __init__(self, dataset_dir: Path, class_names: tuple[str, ...], feature_service: FeatureService) -> None:
        self.dataset_dir = dataset_dir
        self.class_names = class_names
        self.feature_service = feature_service

    def collect_image_paths(self) -> list[tuple[Path, str]]:
        items: list[tuple[Path, str]] = []
        for class_name in self.class_names:
            class_dir = self.dataset_dir / class_name
            if not class_dir.exists():
                continue
            for image_path in sorted(class_dir.glob("*")):
                if image_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    items.append((image_path, class_name))
        if not items:
            raise ValueError(
                f"Dataset tidak ditemukan atau kosong di {self.dataset_dir}. "
                "Pastikan struktur folder per kelas sudah benar."
            )
        return items

    def build_feature_matrix(self) -> tuple[np.ndarray, np.ndarray]:
        rows = self.collect_image_paths()
        features: list[np.ndarray] = []
        labels: list[str] = []
        for image_path, label in rows:
            feature_vector = self.feature_service.extract_feature_vector(image_path)
            features.append(feature_vector)
            labels.append(label)
        x_matrix = np.vstack(features).astype(np.float32)
        y_vector = np.array(labels)
        return x_matrix, y_vector
