"""Factory de arquiteturas CNN (custom + timm pretrained)."""

from __future__ import annotations

import torch.nn as nn

from src.config import ArchitectureName
from src.model import SimpleCNN

try:
    import timm

    _HAS_TIMM = True
except ImportError:
    _HAS_TIMM = False

_TIMM_MAP: dict[str, str] = {
    "resnet18": "resnet18.a1_in1k",
    "resnet50": "resnet50.a1_in1k",
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
    "mobilenetv3_small": "mobilenetv3_small_100.lamb_in1k",
    "densenet121": "densenet121.ra_in1k",
}


def build_model(
    architecture: ArchitectureName,
    num_classes: int,
    *,
    dropout: float = 0.3,
    pretrained: bool = True,
) -> nn.Module:
    if architecture == "custom_cnn":
        return SimpleCNN(num_classes, dropout=dropout)

    if not _HAS_TIMM:
        raise ImportError(
            f"Arquitetura '{architecture}' requer timm. Instale: pip install timm"
        )

    timm_name = _TIMM_MAP.get(architecture)
    if not timm_name:
        raise ValueError(f"Arquitetura desconhecida: {architecture}")

    model = timm.create_model(
        timm_name,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=dropout,
    )
    return model


def freeze_backbone(model: nn.Module) -> None:
    """Congela camadas exceto classificador (transfer learning fase 1)."""
    if isinstance(model, SimpleCNN):
        for p in model.features.parameters():
            p.requires_grad = False
        return

    for name, param in model.named_parameters():
        if "classifier" in name or "head" in name or "fc" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False


def unfreeze_backbone(model: nn.Module, unfreeze_ratio: float = 0.3) -> None:
    """Fine-tuning gradual: descongela últimas camadas do backbone."""
    if isinstance(model, SimpleCNN):
        for p in model.parameters():
            p.requires_grad = True
        return

    params = list(model.named_parameters())
    n = len(params)
    start = int(n * (1 - unfreeze_ratio))
    for i, (_, p) in enumerate(params):
        p.requires_grad = i >= start
