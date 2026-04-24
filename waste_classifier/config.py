"""Konfigurasi terpusat untuk jalur dataset, label kelas, dan parameter fitur/model."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AppConfig:
    dataset_dir: Path = Path("data/trashnet")
    model_dir: Path = Path("artifacts")
    image_size: tuple[int, int] = (128, 128)
    color_bins: int = 16
    lbp_points: int = 24
    lbp_radius: int = 3
    random_state: int = 42
    test_size: float = 0.2
    class_names: tuple[str, ...] = ("cardboard", "glass", "metal", "paper", "plastic", "trash")


CONFIG = AppConfig()
