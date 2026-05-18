"""Treinamento e avaliação com PyTorch (somente GPU)."""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from src.dataset import build_dataloader
from src.gpu_config import GpuConfig, configure_gpu
from src.model import build_simple_cnn
from src.preprocessing import FilterMode, TransformSubset, build_transforms

_GPU_CONFIG: GpuConfig | None = None


def get_device() -> torch.device:
    global _GPU_CONFIG
    if _GPU_CONFIG is None:
        _GPU_CONFIG = configure_gpu()
    return _GPU_CONFIG.device


def setup_training_device(**kwargs) -> GpuConfig:
    global _GPU_CONFIG
    _GPU_CONFIG = configure_gpu(
        gpu_index=kwargs.get("gpu_index", 0),
        enable_mixed_precision=kwargs.get("enable_mixed_precision", True),
    )
    return _GPU_CONFIG


def _build_loaders(
    train_ds: Dataset,
    val_ds: Dataset | None,
    eval_ds: Dataset,
    *,
    image_size: tuple[int, int],
    filter_mode: FilterMode,
    batch_size: int,
    num_workers: int,
) -> tuple:
    train_t = build_transforms(image_size, filter_mode)
    eval_t = build_transforms(image_size, filter_mode)

    train_wrapped = TransformSubset(train_ds, train_t)
    eval_wrapped = TransformSubset(eval_ds, eval_t)
    val_wrapped = TransformSubset(val_ds, eval_t) if val_ds is not None else None

    pin = True
    train_loader = build_dataloader(
        train_wrapped, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin
    )
    eval_loader = build_dataloader(
        eval_wrapped, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin
    )
    val_loader = None
    if val_wrapped is not None:
        val_loader = build_dataloader(
            val_wrapped, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin
        )
    return train_loader, val_loader, eval_loader


def _run_epoch(
    model: nn.Module,
    loader,
    criterion,
    optimizer=None,
    *,
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler | None,
    train: bool,
) -> tuple[float, float]:
    model.train() if train else model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                with torch.amp.autocast("cuda"):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
        else:
            with torch.no_grad():
                if scaler is not None:
                    with torch.amp.autocast("cuda"):
                        outputs = model(images)
                        loss = criterion(outputs, labels)
                else:
                    outputs = model(images)
                    loss = criterion(outputs, labels)

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def train_and_evaluate(
    splits: dict[str, Dataset],
    *,
    num_classes: int,
    image_size: tuple[int, int],
    filter_mode: FilterMode = "none",
    epochs: int = 10,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    dropout: float = 0.3,
    experiment_name: str = "experiment",
    eval_split: str = "val",
    early_stopping_patience: int = 3,
    verbose: int = 1,
    save_model: bool = True,
    models_dir: Path | None = None,
    num_workers: int = 0,
    **_,
) -> dict[str, Any]:
    """Treina CNN apenas em GPU CUDA e avalia no split indicado."""
    gpu_cfg = setup_training_device()
    device = gpu_cfg.device

    if eval_split not in splits:
        eval_split = "val" if "val" in splits else "test"

    train_ds = splits["train"]
    val_ds = splits.get("val")
    eval_ds = splits[eval_split]

    train_loader, val_loader, eval_loader = _build_loaders(
        train_ds,
        val_ds,
        eval_ds,
        image_size=image_size,
        filter_mode=filter_mode,
        batch_size=batch_size,
        num_workers=num_workers,
    )

    model = build_simple_cnn(num_classes, dropout=dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6
    )
    scaler = torch.amp.GradScaler("cuda") if gpu_cfg.mixed_precision else None

    history: dict[str, list[float]] = {
        "loss": [],
        "accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
    }

    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    patience_counter = 0
    epochs_run = 0
    t_start = time.perf_counter()

    for epoch in range(epochs):
        epochs_run = epoch + 1
        train_loss, train_acc = _run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device=device,
            scaler=scaler,
            train=True,
        )
        history["loss"].append(train_loss)
        history["accuracy"].append(train_acc)

        if val_loader is not None:
            val_loss, val_acc = _run_epoch(
                model,
                val_loader,
                criterion,
                device=device,
                scaler=scaler,
                train=False,
            )
            history["val_loss"].append(val_loss)
            history["val_accuracy"].append(val_acc)
            scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_weights = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if verbose:
                print(
                    f"Epoch {epoch + 1}/{epochs} — "
                    f"loss: {train_loss:.4f}, acc: {train_acc:.4f} | "
                    f"val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f}"
                )

            if patience_counter >= early_stopping_patience:
                if verbose:
                    print(f"Early stopping na época {epoch + 1}")
                break
        elif verbose:
            print(f"Epoch {epoch + 1}/{epochs} — loss: {train_loss:.4f}, acc: {train_acc:.4f}")

    model.load_state_dict(best_weights)
    test_loss, test_acc = _run_epoch(
        model, eval_loader, criterion, device=device, scaler=scaler, train=False
    )

    y_true, y_pred = [], []
    model.eval()
    with torch.no_grad():
        for images, labels in eval_loader:
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            y_pred.extend(preds)
            y_true.extend(labels.numpy())

    elapsed = time.perf_counter() - t_start

    result: dict[str, Any] = {
        "experiment_name": experiment_name,
        "filter_mode": filter_mode,
        "image_size": image_size,
        "epochs_requested": epochs,
        "epochs_run": epochs_run,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "dropout": dropout,
        "eval_split": eval_split,
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "val_accuracy_max": float(max(history["val_accuracy"]) if history["val_accuracy"] else 0),
        "train_accuracy_final": float(history["accuracy"][-1]),
        "history": history,
        "y_true": np.array(y_true),
        "y_pred": np.array(y_pred),
        "model": model,
        "device": str(device),
        "using_gpu": True,
        "mixed_precision": gpu_cfg.mixed_precision,
        "train_time_sec": elapsed,
    }

    if save_model and models_dir is not None:
        models_dir = Path(models_dir)
        models_dir.mkdir(parents=True, exist_ok=True)
        path = models_dir / f"{experiment_name}.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "num_classes": num_classes,
                "image_size": image_size,
                "filter_mode": filter_mode,
            },
            path,
        )
        result["model_path"] = str(path)

    if verbose:
        print(f"Acurácia ({eval_split}): {test_acc:.4f} | Tempo: {elapsed / 60:.1f} min")

    return result
