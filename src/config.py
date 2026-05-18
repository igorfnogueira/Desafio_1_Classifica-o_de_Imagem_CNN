"""Configuração centralizada dos experimentos."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

# Projeto focado apenas na CNN personalizada (SimpleCNN)
ArchitectureName = Literal["custom_cnn"]
OptimizerName = Literal["adam", "adamw", "sgd"]


@dataclass
class AugmentationConfig:
    horizontal_flip: bool = True
    rotation_degrees: float = 20.0
    random_resized_crop: bool = True
    color_jitter_brightness: float = 0.2
    color_jitter_contrast: float = 0.2
    gaussian_blur: bool = True
    gaussian_noise_std: float = 0.02


@dataclass
class TrainingConfig:
    image_size: tuple[int, int] = (224, 224)
    batch_size: int = 32
    epochs: int = 25
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.3
    optimizer: OptimizerName = "adamw"
    label_smoothing: float = 0.1
    mixup_alpha: float = 0.2
    cutmix_alpha: float = 0.0
    use_mixup: bool = True
    early_stopping_patience: int = 6
    lr_scheduler: Literal["plateau", "cosine", "none"] = "cosine"
    fine_tune_epochs: int = 10
    freeze_backbone_epochs: int = 5
    num_workers: int = 2
    seed: int = 42
    use_amp: bool = True
    k_folds: int = 0  # 0 = sem K-Fold; 5 para cross-validation


@dataclass
class ExperimentConfig:
    """Configuração global da pipeline AutoML."""

    project_root: Path = field(default_factory=lambda: Path("."))
    data_dir: Path = field(default_factory=lambda: Path("data"))
    run_name: str = field(default_factory=lambda: f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    dataset_name: str = "tf_flowers"
    train_ratio: float = 0.8

    # Apenas CNN customizada — hiperparâmetros variam no grid/Optuna
    architectures: list[ArchitectureName] = field(default_factory=lambda: ["custom_cnn"])
    cnn_only: bool = True
    training: TrainingConfig = field(default_factory=TrainingConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)

    # Grid de hiperparâmetros (produto cartesiano reduzido)
    learning_rates: list[float] = field(default_factory=lambda: [1e-4, 3e-4, 1e-3])
    batch_sizes: list[int] = field(default_factory=lambda: [16, 32])
    dropouts: list[float] = field(default_factory=lambda: [0.2, 0.4])

    use_optuna: bool = True
    optuna_trials: int = 30
    optuna_timeout_minutes: int | None = None

    use_tta: bool = True
    tta_passes: int = 5
    use_ensemble_top_k: int = 3

    max_experiments: int | None = None  # limite para grid manual

    def run_dir(self) -> Path:
        return self.project_root / "experiments" / self.run_name

    def save(self, path: Path | None = None) -> Path:
        path = path or (self.run_dir() / "config.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        data = asdict(self)
        data["project_root"] = str(self.project_root)
        data["data_dir"] = str(self.data_dir)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        return path
