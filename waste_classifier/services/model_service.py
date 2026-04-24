"""Layanan pelatihan, evaluasi, penyimpanan, dan prediksi model klasifikasi.

Fungsi yang disediakan di file ini:
- train: melatih pipeline StandardScaler + SVM probabilistik.
- evaluate: menghitung metrik klasifikasi pada data validasi.
- save_model / load_model: menyimpan dan memuat model ke artefak.
- predict_single: menghasilkan label prediksi dan confidence score untuk satu gambar.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from waste_classifier.services.feature_service import FeatureService


class ModelService:
    def __init__(self, feature_service: FeatureService) -> None:
        self.feature_service = feature_service
        self.model: Pipeline | None = None

    def train(self, x_train: np.ndarray, y_train: np.ndarray) -> Pipeline:
        pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("svm", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42)),
            ]
        )
        pipeline.fit(x_train, y_train)
        self.model = pipeline
        return pipeline

    def evaluate(self, x_test: np.ndarray, y_test: np.ndarray) -> dict[str, str | float]:
        if self.model is None:
            raise ValueError("Model belum dilatih.")
        y_pred = self.model.predict(x_test)
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred)
        return {"accuracy": float(acc), "report": report}

    def save_model(self, output_path: Path) -> None:
        if self.model is None:
            raise ValueError("Model belum tersedia untuk disimpan.")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, output_path)

    def load_model(self, model_path: Path) -> Pipeline:
        loaded_model = joblib.load(model_path)
        self.model = loaded_model
        return loaded_model

    def predict_single(self, image_path: Path) -> dict[str, str | float]:
        if self.model is None:
            raise ValueError("Model belum dimuat atau dilatih.")
        vector = self.feature_service.extract_feature_vector(image_path)
        vector = vector.reshape(1, -1)
        pred_label = self.model.predict(vector)[0]
        probabilities = self.model.predict_proba(vector)[0]
        confidence = float(np.max(probabilities))
        return {"label": str(pred_label), "confidence": confidence}
