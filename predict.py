"""Entry point inferensi satu gambar sampah.

Fungsi yang dibangun dalam file ini:
- parse_args: membaca argumen CLI (path gambar dan model).
- run_prediction: memuat model, mengekstrak fitur, lalu menampilkan label + confidence.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from waste_classifier.config import CONFIG
from waste_classifier.services.feature_service import FeatureService
from waste_classifier.services.model_service import ModelService


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prediksi jenis sampah dari satu citra.")
    parser.add_argument("--image", type=Path, required=True, help="Path ke file gambar.")
    parser.add_argument(
        "--model",
        type=Path,
        default=CONFIG.model_dir / "waste_svm.joblib",
        help="Path model .joblib hasil training.",
    )
    return parser.parse_args()


def run_prediction(image_path: Path, model_path: Path) -> dict[str, str | float]:
    feature_service = FeatureService(
        image_size=CONFIG.image_size,
        color_bins=CONFIG.color_bins,
        lbp_points=CONFIG.lbp_points,
        lbp_radius=CONFIG.lbp_radius,
    )
    model_service = ModelService(feature_service=feature_service)
    model_service.load_model(model_path)
    return model_service.predict_single(image_path)


if __name__ == "__main__":
    args = parse_args()
    result = run_prediction(args.image, args.model)
    print(f"Prediksi: {result['label']}")
    print(f"Confidence: {result['confidence']:.4f}")
