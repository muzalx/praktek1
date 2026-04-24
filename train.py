"""Entry point training model klasifikasi sampah.

Fungsi yang dibangun dalam file ini:
- build_services: inisialisasi semua service agar konfigurasi terpusat.
- run_training: alur end-to-end mulai dari ekstraksi fitur, split data, train, evaluasi, simpan model.
"""

from __future__ import annotations

from pathlib import Path

from sklearn.model_selection import train_test_split

from waste_classifier.config import CONFIG
from waste_classifier.services.data_service import DataService
from waste_classifier.services.feature_service import FeatureService
from waste_classifier.services.model_service import ModelService


def build_services() -> tuple[DataService, ModelService]:
    feature_service = FeatureService(
        image_size=CONFIG.image_size,
        color_bins=CONFIG.color_bins,
        lbp_points=CONFIG.lbp_points,
        lbp_radius=CONFIG.lbp_radius,
    )
    data_service = DataService(
        dataset_dir=CONFIG.dataset_dir,
        class_names=CONFIG.class_names,
        feature_service=feature_service,
    )
    model_service = ModelService(feature_service=feature_service)
    return data_service, model_service


def run_training(model_filename: str = "waste_svm.joblib") -> Path:
    data_service, model_service = build_services()
    x_matrix, y_vector = data_service.build_feature_matrix()

    x_train, x_test, y_train, y_test = train_test_split(
        x_matrix,
        y_vector,
        test_size=CONFIG.test_size,
        random_state=CONFIG.random_state,
        stratify=y_vector,
    )

    model_service.train(x_train, y_train)
    metrics = model_service.evaluate(x_test, y_test)

    print(f"Validation Accuracy: {metrics['accuracy']:.4f}")
    print("Classification Report:")
    print(metrics["report"])

    model_path = CONFIG.model_dir / model_filename
    model_service.save_model(model_path)
    print(f"Model tersimpan di: {model_path}")
    return model_path


if __name__ == "__main__":
    run_training()
