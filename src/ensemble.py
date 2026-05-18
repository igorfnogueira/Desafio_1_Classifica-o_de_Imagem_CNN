"""Ensemble dos melhores modelos."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.preprocessing import TransformSubset


@torch.no_grad()
def ensemble_predict(
    models: list[tuple[nn.Module, object]],
    dataset,
    device: torch.device,
    *,
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Média de probabilidades de K modelos — reduz variância, melhora F1."""
    for m, _ in models:
        m.eval()

    loader = DataLoader(
        TransformSubset(dataset, models[0][1]),
        batch_size=batch_size,
        shuffle=False,
    )
    y_true, prob_sum = [], None

    for images, labels in loader:
        images = images.to(device)
        batch_probs = None
        for model, _ in models:
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                p = torch.softmax(model(images), dim=1).cpu().numpy()
            batch_probs = p if batch_probs is None else batch_probs + p
        batch_probs /= len(models)
        prob_sum = batch_probs if prob_sum is None else np.concatenate([prob_sum, batch_probs])
        y_true.extend(labels.numpy())

    y_pred = prob_sum.argmax(axis=1)
    return np.array(y_true), y_pred
