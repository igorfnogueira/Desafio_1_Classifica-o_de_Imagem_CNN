"""Trainer profissional: AMP, MixUp, schedulers, checkpoints."""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.augmentation import (
    build_cnn_eval_transform,
    build_cnn_train_transform,
    build_eval_transform,
    build_train_transform,
)
from src.config import ExperimentConfig, TrainingConfig
from src.dataset import build_dataloader
from src.metrics import ClassificationMetrics, compute_metrics
from src.models.factory import build_model, freeze_backbone, unfreeze_backbone
from src.preprocessing import TransformSubset


def _mixup_data(x, y, alpha: float, device):
    if alpha <= 0:
        return x, y, y, 1.0
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


def _mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


class ModelTrainer:
    def __init__(self, device: torch.device, logger=None):
        self.device = device
        self.logger = logger

    def _log(self, msg: str):
        if self.logger:
            self.logger.info(msg)

    def _make_loaders(
        self,
        train_ds: Dataset,
        val_ds: Dataset,
        cfg: ExperimentConfig,
        batch_size: int,
        architecture: str = "custom_cnn",
    ):
        tc = cfg.training
        if architecture == "custom_cnn" or cfg.cnn_only:
            train_t = build_cnn_train_transform(tc.image_size, cfg.augmentation)
            eval_t = build_cnn_eval_transform(tc.image_size)
        else:
            train_t = build_train_transform(tc.image_size, cfg.augmentation)
            eval_t = build_eval_transform(tc.image_size)
        train_w = TransformSubset(train_ds, train_t)
        val_w = TransformSubset(val_ds, eval_t)
        train_loader = build_dataloader(
            train_w, batch_size=batch_size, shuffle=True, num_workers=tc.num_workers
        )
        val_loader = build_dataloader(
            val_w, batch_size=batch_size, shuffle=False, num_workers=tc.num_workers
        )
        return train_loader, val_loader, eval_t

    def _build_optimizer(self, model, tc: TrainingConfig, lr: float):
        params = [p for p in model.parameters() if p.requires_grad]
        if tc.optimizer == "adamw":
            return torch.optim.AdamW(params, lr=lr, weight_decay=tc.weight_decay)
        if tc.optimizer == "sgd":
            return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=tc.weight_decay)
        return torch.optim.Adam(params, lr=lr, weight_decay=tc.weight_decay)

    def _run_epoch(
        self,
        model,
        loader,
        criterion,
        optimizer=None,
        *,
        scaler,
        train: bool,
        mixup_alpha: float = 0.0,
    ):
        model.train() if train else model.eval()
        total_loss, correct, total = 0.0, 0, 0

        for images, labels in loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            if train and mixup_alpha > 0:
                images, ya, yb, lam = _mixup_data(images, labels, mixup_alpha, self.device)

            if train:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    with torch.amp.autocast("cuda"):
                        out = model(images)
                        loss = (
                            _mixup_criterion(criterion, out, ya, yb, lam)
                            if mixup_alpha > 0
                            else criterion(out, labels)
                        )
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    out = model(images)
                    loss = (
                        _mixup_criterion(criterion, out, ya, yb, lam)
                        if mixup_alpha > 0
                        else criterion(out, labels)
                    )
                    loss.backward()
                    optimizer.step()
                preds = out.argmax(1)
                if mixup_alpha > 0:
                    correct += (lam * (preds == ya) + (1 - lam) * (preds == yb)).sum().item()
                else:
                    correct += (preds == labels).sum().item()
            else:
                with torch.no_grad():
                    if scaler:
                        with torch.amp.autocast("cuda"):
                            out = model(images)
                            loss = criterion(out, labels)
                    else:
                        out = model(images)
                        loss = criterion(out, labels)
                    correct += (out.argmax(1) == labels).sum().item()

            total_loss += loss.item() * labels.size(0)
            total += labels.size(0)

        return total_loss / total, correct / total

    def train(
        self,
        architecture: str,
        train_ds: Dataset,
        val_ds: Dataset,
        class_names: list[str],
        cfg: ExperimentConfig,
        *,
        learning_rate: float | None = None,
        batch_size: int | None = None,
        dropout: float | None = None,
        experiment_id: str = "exp",
        checkpoint_dir: Path | None = None,
    ) -> dict[str, Any]:
        tc = cfg.training
        lr = learning_rate or tc.learning_rate
        bs = batch_size or tc.batch_size
        drop = dropout if dropout is not None else tc.dropout

        is_cnn = architecture == "custom_cnn"
        train_loader, val_loader, eval_t = self._make_loaders(
            train_ds, val_ds, cfg, bs, architecture=architecture
        )
        model = build_model(
            architecture,
            len(class_names),
            dropout=drop,
            pretrained=not is_cnn,
        ).to(self.device)

        criterion = nn.CrossEntropyLoss(label_smoothing=tc.label_smoothing)
        scaler = torch.amp.GradScaler("cuda") if tc.use_amp else None
        history: dict[str, list[float]] = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

        best_val_loss = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        patience = 0
        mixup = tc.mixup_alpha if tc.use_mixup else 0.0

        def fit_phase(epochs: int, phase_lr: float, mixup_alpha: float):
            nonlocal best_val_loss, best_state, patience, model
            opt = self._build_optimizer(model, tc, phase_lr)
            sched = None
            if tc.lr_scheduler == "cosine":
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
            elif tc.lr_scheduler == "plateau":
                sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)

            for ep in range(epochs):
                tr_loss, tr_acc = self._run_epoch(
                    model, train_loader, criterion, opt, scaler=scaler, train=True, mixup_alpha=mixup_alpha
                )
                vl_loss, vl_acc = self._run_epoch(
                    model, val_loader, criterion, scaler=scaler, train=False
                )
                history["train_loss"].append(tr_loss)
                history["train_acc"].append(tr_acc)
                history["val_loss"].append(vl_loss)
                history["val_acc"].append(vl_acc)

                if sched:
                    if isinstance(sched, torch.optim.lr_scheduler.ReduceLROnPlateau):
                        sched.step(vl_loss)
                    else:
                        sched.step()

                self._log(
                    f"{experiment_id} ep{ep+1} | tr_acc={tr_acc:.3f} val_acc={vl_acc:.3f} "
                    f"gap={tr_acc-vl_acc:.3f} val_loss={vl_loss:.4f}"
                )

                if vl_loss < best_val_loss:
                    best_val_loss = vl_loss
                    best_state = copy.deepcopy(model.state_dict())
                    patience = 0
                    if checkpoint_dir:
                        torch.save(best_state, checkpoint_dir / f"{experiment_id}_best.pt")
                else:
                    patience += 1
                if patience >= tc.early_stopping_patience:
                    self._log(f"Early stopping em {experiment_id}")
                    break

        t0 = time.perf_counter()
        if is_cnn:
            # CNN do zero: treino end-to-end (sem transfer learning)
            total_epochs = tc.freeze_backbone_epochs + tc.fine_tune_epochs
            fit_phase(total_epochs, lr, mixup)
        else:
            freeze_backbone(model)
            fit_phase(tc.freeze_backbone_epochs, lr, 0.0)
            unfreeze_backbone(model)
            fit_phase(tc.fine_tune_epochs, lr * 0.1, mixup)

        model.load_state_dict(best_state)
        y_true, y_pred = self._predict_loader(model, val_loader)
        metrics = compute_metrics(
            y_true, y_pred, class_names,
            train_acc=history["train_acc"][-1] if history["train_acc"] else None,
            val_acc=history["val_acc"][-1] if history["val_acc"] else None,
        )

        return {
            "experiment_id": experiment_id,
            "experiment_name": experiment_id,
            "architecture": architecture,
            "image_size": tc.image_size,
            "filter_mode": "none",
            "learning_rate": lr,
            "batch_size": bs,
            "dropout": drop,
            "metrics": metrics.to_dict(),
            "confusion_matrix": metrics.confusion.tolist(),
            "classification_report": metrics.report,
            "history": history,
            "train_time_sec": time.perf_counter() - t0,
            "model": model,
            "eval_transform": eval_t,
            "overfitting_risk": "alto" if (metrics.train_val_gap or 0) > 0.12 else (
                "moderado" if (metrics.train_val_gap or 0) > 0.06 else "baixo"
            ),
        }

    @torch.no_grad()
    def _predict_loader(self, model, loader) -> tuple[np.ndarray, np.ndarray]:
        model.eval()
        yt, yp = [], []
        for images, labels in loader:
            images = images.to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
                out = model(images)
            yp.extend(out.argmax(1).cpu().numpy())
            yt.extend(labels.numpy())
        return np.array(yt), np.array(yp)
