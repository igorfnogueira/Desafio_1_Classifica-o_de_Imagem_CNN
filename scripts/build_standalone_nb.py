"""Gera notebook autocontido a partir do projeto."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "cnn_classificacao_standalone.ipynb"

# Ordem de merge: sem imports from src
MODULES = []  # filled by reading files in build()


def _read(name: str) -> str:
    return (ROOT / "src" / name).read_text(encoding="utf-8")


def _strip_src_imports(code: str) -> str:
    lines = code.splitlines()
    out: list[str] = []
    skip_until_close = False
    for line in lines:
        s = line.strip()
        if skip_until_close:
            if ")" in line:
                skip_until_close = False
            continue
        if s.startswith("from src.") or s.startswith("import src"):
            if "(" in line and ")" not in line:
                skip_until_close = True
            continue
        out.append(line)
    return "\n".join(out)


def _clean_visualize(code: str) -> str:
    code = _strip_src_imports(code)
    # Remove bloco try/except de imports opcionais
    code = code.replace(
        "try:\nexcept ImportError:\n    build_cnn_eval_transform = None\n    _build_eval_transform = None\n\n\n",
        "_build_eval_transform = build_eval_transform\n\n\n",
    )
    return code


def _clean_trainer(code: str) -> str:
    return _strip_src_imports(code)


def _strip_future_annotations(code: str) -> str:
    return "\n".join(
        line for line in code.splitlines()
        if line.strip() != "from __future__ import annotations"
    )


def _merge_modules() -> str:
    parts = []

    # config (no src deps)
    parts.append(_strip_future_annotations(_strip_src_imports(_read("config.py"))))

    def add(code: str) -> None:
        parts.append(_strip_future_annotations(code))

    # model inlined before factory
    add(_read("model.py"))

    # preprocessing
    add(_strip_src_imports(_read("preprocessing.py")))

    # augmentation - fix AugmentationConfig ref (same namespace)
    aug = _read("augmentation.py").replace(
        "from src.config import AugmentationConfig\n\n", ""
    )
    add(aug)

    # dataset
    add(_read("dataset.py"))

    # metrics
    add(_read("metrics.py"))

    # gpu
    add(_read("gpu_config.py"))

    # logging
    add(_read("logging_utils.py"))

    # plots
    add(_read("plots.py"))

    # tta
    add(_strip_src_imports(_read("tta.py")))

    # factory simplified (cnn only)
    add(
        '''
def build_model(architecture, num_classes, *, dropout=0.3, pretrained=True):
    if architecture == "custom_cnn":
        return SimpleCNN(num_classes, dropout=dropout)
    raise ValueError(f"Arquitetura não suportada neste notebook: {architecture}")


def freeze_backbone(model):
    if isinstance(model, SimpleCNN):
        for p in model.features.parameters():
            p.requires_grad = False


def unfreeze_backbone(model, unfreeze_ratio=0.3):
    if isinstance(model, SimpleCNN):
        for p in model.parameters():
            p.requires_grad = True
'''
    )

    # trainer
    add(_clean_trainer(_read("trainer.py")))

    # experiment_runner without ensemble
    er = _strip_src_imports(_read("experiment_runner.py"))
    er = er.replace("from src.ensemble import ensemble_predict\n", "")
    add(er)

    # visualize
    add(_clean_visualize(_read("visualize.py")))

    return "\n\n".join(parts)


def _cell_md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()] or [text],
    }


def _cell_code(text: str) -> dict:
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    return {
        "cell_type": "code",
        "metadata": {},
        "source": lines,
        "outputs": [],
        "execution_count": None,
    }


def main():
    lib_code = _merge_modules()

    cells = [
        _cell_md(
            """# Classificação de Imagens com CNN (notebook autocontido)

Este arquivo contém **todo o código do projeto** — não é necessário a pasta `src/`.

**Requisitos:** Python 3.10+, GPU NVIDIA com CUDA, pacotes: `torch`, `torchvision`, `matplotlib`, `seaborn`, `pandas`, `scikit-learn`, `numpy`.

**Dados:** baixados automaticamente na primeira execução (flower_photos).

**Modo rápido:** `QUICK_MODE = True` (padrão para entrega). **Grid completo:** `QUICK_MODE = False`."""
        ),
        _cell_code(
            """# Instale dependências se necessário (descomente em ambiente novo):
# %pip install torch torchvision matplotlib seaborn pandas scikit-learn numpy"""
        ),
        _cell_code(
            """from __future__ import annotations

import copy
import csv
import itertools
import json
import logging
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.datasets.utils import download_and_extract_archive
from torchvision.transforms import functional as TF

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

print(f"PyTorch: {torch.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")"""
        ),
        _cell_code(lib_code),
        _cell_md("## Configuração e pipeline"),
        _cell_code(
            """# Diretório de trabalho = pasta onde está este .ipynb (ou pai se em notebooks/)
PROJECT_ROOT = Path.cwd().resolve()
if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent

QUICK_MODE = True  # False = grid completo (12 experimentos, ~1h)

DEVICE = setup_training_device(enable_mixed_precision=True, gpu_index=0).device

cfg = ExperimentConfig(
    project_root=PROJECT_ROOT,
    data_dir=PROJECT_ROOT / "data",
)
cfg.architectures = ["custom_cnn"]
cfg.cnn_only = True

if QUICK_MODE:
    cfg.learning_rates = [1e-3]
    cfg.batch_sizes = [32]
    cfg.dropouts = [0.3]
    cfg.training = TrainingConfig(
        image_size=(224, 224),
        epochs=12,
        freeze_backbone_epochs=3,
        fine_tune_epochs=7,
        batch_size=32,
    )
    cfg.max_experiments = 1
else:
    cfg.training.image_size = (224, 224)

SHOW_IMAGES_AFTER_TRAINING = True
N_IMAGES_SHOW = 8

print(f"Run: {cfg.run_name}")
print(f"Saída: {cfg.run_dir()}")"""
        ),
        _cell_md("## Dataset (tf_flowers)"),
        _cell_code(
            """runner = ExperimentRunner(cfg)
train_ds = runner.train_ds
val_ds = runner.val_ds
CLASS_NAMES = runner.class_names
RUN_DIR = runner.run_dir

print(f"Classes: {CLASS_NAMES}")
print(f"Treino: {len(train_ds)} | Val: {len(val_ds)}")"""
        ),
        _cell_md("## Grid search + ranking"),
        _cell_code(
            """grid_results = runner.run_grid()
summary = runner.finalize(grid_results)
print(f"Experimentos concluídos: {len(grid_results)}")"""
        ),
        _cell_md("## Leaderboard"),
        _cell_code(
            """from IPython.display import display

lb_path = RUN_DIR / "leaderboard.csv"
if lb_path.exists():
    display(pd.read_csv(lb_path))
else:
    print("Leaderboard ainda não gerado.")"""
        ),
        _cell_md("## Visualização"),
        _cell_code(
            """if grid_results and SHOW_IMAGES_AFTER_TRAINING:
    best_idx = max(range(len(grid_results)), key=lambda i: grid_results[i]["metrics"]["f1_macro"])
    best_result = grid_results[best_idx]

    show_training_gallery(
        train_ds, val_ds, CLASS_NAMES, best_result, DEVICE,
        n_per_split=N_IMAGES_SHOW, results_dir=RUN_DIR / "plots",
        imagenet_norm=False,
        image_size=tuple(cfg.training.image_size),
    )
    show_misclassified(
        best_result["model"], val_ds, CLASS_NAMES,
        tuple(cfg.training.image_size), device=DEVICE,
        max_show=N_IMAGES_SHOW,
        title=f"Erros — {best_result['experiment_id']}",
        imagenet_norm=False,
        result=best_result,
    )

if summary.get("final", {}).get("tta_metrics"):
    print("\\nMétricas com TTA:", summary["final"]["tta_metrics"])"""
        ),
        _cell_md("## Gráficos salvos"),
        _cell_code(
            """from IPython.display import Image, display

for name in ["leaderboard.png", "overfitting.png"]:
    p = RUN_DIR / "plots" / name
    if p.exists():
        print(name)
        display(Image(filename=str(p)))"""
        ),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "pygments_lexer": "ipython3",
            },
        },
        "cells": cells,
    }

    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Gerado: {OUT} ({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
