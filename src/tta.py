"""Test Time Augmentation (TTA)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.augmentation import build_cnn_eval_transform, build_eval_transform
from src.preprocessing import TransformSubset


@torch.no_grad()
def predict_with_tta(
    model: nn.Module,
    dataset: Dataset,
    device: torch.device,
    image_size: tuple[int, int],
    *,
    n_passes: int = 5,
    batch_size: int = 16,
    cnn_norm: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Média das probabilidades em augmentations leves na inferência."""
    model.eval()
    if cnn_norm:
        tta_transforms = [
            build_cnn_eval_transform(image_size),
            transforms.Compose([
                transforms.Resize(int(image_size[0] * 1.12)),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
            ]),
        ]
    else:
        base_t = build_eval_transform(image_size)
        tta_transforms = [base_t]

    all_probs = []
    y_true = []

    for t in tta_transforms[: max(1, n_passes)]:
        wrapped = TransformSubset(dataset, t)
        loader = DataLoader(wrapped, batch_size=batch_size, shuffle=False)
        probs_pass = []
        for images, labels in loader:
            images = images.to(device)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(images)
            probs_pass.append(torch.softmax(logits, dim=1).cpu().numpy())
            if len(y_true) < len(dataset):
                y_true.extend(labels.numpy())
        all_probs.append(np.concatenate(probs_pass, axis=0))

    mean_probs = np.mean(all_probs, axis=0)
    y_pred = mean_probs.argmax(axis=1)
    return np.array(y_true), y_pred
