"""Busca de hiperparâmetros com Optuna."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.config import ExperimentConfig
from src.trainer import ModelTrainer

try:
    import optuna
    from optuna.pruners import MedianPruner

    _HAS_OPTUNA = True
except ImportError:
    _HAS_OPTUNA = False


def run_optuna_search(
    cfg: ExperimentConfig,
    train_ds,
    val_ds,
    class_names: list[str],
    device,
    architecture: str = "custom_cnn",
    logger=None,
) -> dict[str, Any]:
    if not _HAS_OPTUNA:
        raise ImportError("Optuna não instalado. pip install optuna")

    trainer = ModelTrainer(device, logger)

    def objective(trial: optuna.Trial) -> float:
        lr = trial.suggest_float("learning_rate", 1e-5, 5e-3, log=True)
        bs = trial.suggest_categorical("batch_size", [16, 32, 48])
        drop = trial.suggest_float("dropout", 0.1, 0.5)
        wd = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
        mixup = trial.suggest_float("mixup_alpha", 0.0, 0.4)

        trial_cfg = ExperimentConfig(
            project_root=cfg.project_root,
            data_dir=cfg.data_dir,
            run_name=cfg.run_name,
            training=cfg.training,
            augmentation=cfg.augmentation,
        )
        trial_cfg.training.learning_rate = lr
        trial_cfg.training.weight_decay = wd
        trial_cfg.training.mixup_alpha = mixup
        trial_cfg.training.use_mixup = mixup > 0.05
        trial_cfg.training.epochs = min(cfg.training.epochs, 15)
        trial_cfg.training.freeze_backbone_epochs = 3
        trial_cfg.training.fine_tune_epochs = 7

        result = trainer.train(
            architecture,
            train_ds,
            val_ds,
            class_names,
            trial_cfg,
            learning_rate=lr,
            batch_size=bs,
            dropout=drop,
            experiment_id=f"optuna_trial_{trial.number}",
        )
        trial.set_user_attr("metrics", result["metrics"])
        return result["metrics"]["f1_macro"]

    study = optuna.create_study(
        direction="maximize",
        pruner=MedianPruner(n_startup_trials=3, n_warmup_steps=2),
        study_name=f"{cfg.run_name}_optuna",
    )
    study.optimize(
        objective,
        n_trials=cfg.optuna_trials,
        timeout=cfg.optuna_timeout_minutes * 60 if cfg.optuna_timeout_minutes else None,
        show_progress_bar=True,
    )

    out_dir = cfg.run_dir() / "optuna"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        import optuna.visualization as vis
        fig = vis.plot_optimization_history(study)
        fig.write_image(str(out_dir / "history.png"))
    except Exception:
        pass

    return {
        "best_params": study.best_params,
        "best_value": study.best_value,
        "n_trials": len(study.trials),
        "study": study,
    }
