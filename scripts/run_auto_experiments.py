#!/usr/bin/env python3
"""Executa pipeline AutoML completa."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ExperimentConfig, TrainingConfig
from src.experiment_runner import ExperimentRunner


def main():
    parser = argparse.ArgumentParser(description="AutoML CNN — classificação de flores")
    parser.add_argument("--quick", action="store_true", help="Poucos experimentos (teste)")
    parser.add_argument("--no-optuna", action="store_true")
    parser.add_argument("--max-experiments", type=int, default=None)
    parser.add_argument("--optuna-trials", type=int, default=30)
    parser.add_argument("--run-name", type=str, default=None)
    args = parser.parse_args()

    cfg = ExperimentConfig(project_root=PROJECT_ROOT, data_dir=PROJECT_ROOT / "data")
    if args.run_name:
        cfg.run_name = args.run_name
    cfg.use_optuna = not args.no_optuna
    cfg.optuna_trials = args.optuna_trials
    cfg.max_experiments = args.max_experiments

    if args.quick:
        cfg.architectures = ["custom_cnn"]
        cfg.learning_rates = [1e-3]
        cfg.batch_sizes = [32]
        cfg.dropouts = [0.3]
        cfg.training = TrainingConfig(epochs=8, freeze_backbone_epochs=2, fine_tune_epochs=4)
        cfg.use_optuna = False
        cfg.max_experiments = 2

    runner = ExperimentRunner(cfg)
    summary = runner.run_full_pipeline()
    print("\n=== Concluído ===")
    print(f"Resultados em: {cfg.run_dir()}")
    if summary.get("final", {}).get("checkpoint"):
        print(f"Melhor modelo: {summary['final']['checkpoint']}")


if __name__ == "__main__":
    main()
