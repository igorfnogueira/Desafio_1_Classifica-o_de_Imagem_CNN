"""Gráficos automáticos dos experimentos."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_training_history(history: dict, save_path: Path, title: str = "") -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history.get("train_acc", []), label="train")
    axes[0].plot(history.get("val_acc", []), label="val")
    axes[0].set_title("Accuracy")
    axes[0].legend()
    axes[0].set_xlabel("Época")

    axes[1].plot(history.get("train_loss", []), label="train")
    axes[1].plot(history.get("val_loss", []), label="val")
    axes[1].set_title("Loss")
    axes[1].legend()
    axes[1].set_xlabel("Época")

    if title:
        fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], save_path: Path, title: str = "") -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")
    ax.set_title(title or "Matriz de confusão")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()


def plot_leaderboard(df: pd.DataFrame, save_path: Path, metric: str = "metrics_f1_macro") -> None:
    if metric not in df.columns:
        metric = "metrics_accuracy"
    top = df.nlargest(min(15, len(df)), metric)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(top["experiment_id"].astype(str), top[metric], color="#2ecc71")
    ax.set_xlabel(metric)
    ax.set_title("Ranking dos modelos")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()


def plot_overfitting_scatter(df: pd.DataFrame, save_path: Path) -> None:
    if "metrics_train_val_gap" not in df.columns:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(df["metrics_train_val_gap"], df["metrics_f1_macro"], alpha=0.7)
    for _, row in df.iterrows():
        ax.annotate(str(row.get("architecture", ""))[:12], (row["metrics_train_val_gap"], row["metrics_f1_macro"]), fontsize=7)
    ax.axvline(0.1, color="red", ls="--", alpha=0.5, label="gap=0.10")
    ax.set_xlabel("Train-Val accuracy gap (overfitting)")
    ax.set_ylabel("F1 macro")
    ax.legend()
    ax.set_title("Overfitting vs desempenho")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()
