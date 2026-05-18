"""Orquestrador de experimentos automáticos."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.config import ExperimentConfig
from src.dataset import load_flower_dataset
from src.ensemble import ensemble_predict
from src.gpu_config import configure_gpu
from src.logging_utils import ResultsLogger, setup_run_logging
from src.metrics import compute_metrics
from src.optuna_search import run_optuna_search
from src.plots import plot_confusion_matrix, plot_leaderboard, plot_overfitting_scatter, plot_training_history
from src.trainer import ModelTrainer
from src.tta import predict_with_tta


class ExperimentRunner:
    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg
        self.run_dir = cfg.run_dir()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "checkpoints").mkdir(exist_ok=True)
        (self.run_dir / "plots").mkdir(exist_ok=True)

        self.logger = setup_run_logging(self.run_dir)
        self.results = ResultsLogger(self.run_dir)
        self.device = configure_gpu().device
        self.trainer = ModelTrainer(self.device, self.logger)

        self.train_ds, self.val_ds, self.info = load_flower_dataset(
            cfg.data_dir, train_ratio=cfg.train_ratio, seed=cfg.training.seed
        )
        self.class_names = self.info.class_names
        cfg.save()

    def _grid_configs(self) -> list[dict]:
        tc = self.cfg.training
        combos = list(itertools.product(
            self.cfg.architectures,
            self.cfg.learning_rates,
            self.cfg.batch_sizes,
            self.cfg.dropouts,
        ))
        configs = []
        for arch, lr, bs, drop in combos:
            configs.append({
                "architecture": arch,
                "learning_rate": lr,
                "batch_size": bs,
                "dropout": drop,
            })
        if self.cfg.max_experiments:
            configs = configs[: self.cfg.max_experiments]
        return configs

    def run_grid(self) -> list[dict]:
        self.logger.info("Iniciando grid search (%d configs)", len(self._grid_configs()))
        outputs = []
        for i, hp in enumerate(self._grid_configs()):
            exp_id = f"{hp['architecture']}_lr{hp['learning_rate']:.0e}_bs{hp['batch_size']}_dr{hp['dropout']}"
            self.logger.info("=== Experimento %d/%d: %s ===", i + 1, len(self._grid_configs()), exp_id)
            try:
                result = self.trainer.train(
                    hp["architecture"],
                    self.train_ds,
                    self.val_ds,
                    self.class_names,
                    self.cfg,
                    learning_rate=hp["learning_rate"],
                    batch_size=hp["batch_size"],
                    dropout=hp["dropout"],
                    experiment_id=exp_id,
                    checkpoint_dir=self.run_dir / "checkpoints",
                )
                self._log_result(result)
                outputs.append(result)
            except Exception as e:
                self.logger.exception("Falha em %s: %s", exp_id, e)
        return outputs

    def run_optuna(self, architecture: str = "efficientnet_b0") -> dict:
        self.logger.info("Iniciando Optuna (%d trials)", self.cfg.optuna_trials)
        return run_optuna_search(
            self.cfg, self.train_ds, self.val_ds, self.class_names, self.device, architecture, self.logger
        )

    def _log_result(self, result: dict) -> None:
        record = {
            "experiment_id": result["experiment_id"],
            "architecture": result["architecture"],
            "learning_rate": result["learning_rate"],
            "batch_size": result["batch_size"],
            "dropout": result["dropout"],
            "train_time_sec": result["train_time_sec"],
            "overfitting_risk": result["overfitting_risk"],
            **{f"metrics_{k}": v for k, v in result["metrics"].items()},
        }
        self.results.log(record)

        plot_training_history(
            result["history"],
            self.run_dir / "plots" / f"{result['experiment_id']}_curves.png",
            title=result["experiment_id"],
        )
        plot_confusion_matrix(
            np.array(result["confusion_matrix"]),
            self.class_names,
            self.run_dir / "plots" / f"{result['experiment_id']}_cm.png",
            title=result["experiment_id"],
        )

    def finalize(self, results: list[dict]) -> dict[str, Any]:
        df = self.results.to_dataframe()
        if df.empty:
            return {}

        rank_col = "metrics_f1_macro" if "metrics_f1_macro" in df.columns else "metrics_accuracy"
        df_sorted = df.sort_values(rank_col, ascending=False)
        df_sorted.to_csv(self.run_dir / "leaderboard.csv", index=False)
        plot_leaderboard(df_sorted, self.run_dir / "plots" / "leaderboard.png", rank_col)
        plot_overfitting_scatter(df_sorted, self.run_dir / "plots" / "overfitting.png")
        self.results.save_summary()

        best_row = df_sorted.iloc[0]
        best_result = next(r for r in results if r["experiment_id"] == best_row["experiment_id"])

        final = self._train_best_and_save(best_result)
        return {"leaderboard": df_sorted, "best": final}

    def _train_best_and_save(self, best: dict) -> dict[str, Any]:
        """Retreina melhor config com TTA e ensemble opcional."""
        self.logger.info("Melhor modelo: %s (F1=%.4f)", best["experiment_id"], best["metrics"]["f1_macro"])

        model = best["model"]
        ckpt = self.run_dir / "best_model.pt"
        torch.save({
            "state_dict": model.state_dict(),
            "architecture": best["architecture"],
            "class_names": self.class_names,
            "config": self.cfg.training.__dict__,
            "metrics": best["metrics"],
        }, ckpt)

        out = {"checkpoint": str(ckpt), "metrics": best["metrics"]}

        if self.cfg.use_tta:
            yt, yp = predict_with_tta(
                model,
                self.val_ds,
                self.device,
                self.cfg.training.image_size,
                n_passes=self.cfg.tta_passes,
                cnn_norm=self.cfg.cnn_only,
            )
            tta_m = compute_metrics(yt, yp, self.class_names)
            out["tta_metrics"] = tta_m.to_dict()
            self.logger.info("TTA F1 macro: %.4f", tta_m.f1_macro)

        return out

    def run_full_pipeline(self) -> dict[str, Any]:
        """Grid + Optuna + ranking + melhor modelo."""
        grid_results = self.run_grid()
        optuna_out = {}
        if self.cfg.use_optuna:
            optuna_out = self.run_optuna("custom_cnn")
            with open(self.run_dir / "optuna_best.json", "w", encoding="utf-8") as f:
                json.dump({
                    "best_params": optuna_out.get("best_params"),
                    "best_value": optuna_out.get("best_value"),
                }, f, indent=2)

        final = self.finalize(grid_results)
        return {"grid_count": len(grid_results), "optuna": optuna_out, "final": final}
