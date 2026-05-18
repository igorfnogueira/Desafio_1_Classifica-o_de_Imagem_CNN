"""Pipeline de pré-processamento (torchvision transforms)."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms import functional as TF

FilterMode = Literal["none", "grayscale", "edges", "grayscale_edges"]


class ApplyFilterTransform:
    """Filtros opcionais após resize e ToTensor (tensor [C,H,W] em [0,1])."""

    def __init__(self, filter_mode: FilterMode):
        self.filter_mode = filter_mode

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return apply_optional_filters(tensor, self.filter_mode)


def _sobel_magnitude(gray: torch.Tensor) -> torch.Tensor:
    """gray: [1, H, W]"""
    gx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=gray.device,
        dtype=gray.dtype,
    ).view(1, 1, 3, 3)
    gy = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        device=gray.device,
        dtype=gray.dtype,
    ).view(1, 1, 3, 3)
    g = gray.unsqueeze(0)
    edge_x = F.conv2d(g, gx, padding=1)
    edge_y = F.conv2d(g, gy, padding=1)
    magnitude = torch.sqrt(edge_x**2 + edge_y**2 + 1e-8).squeeze(0)
    max_val = magnitude.max()
    return torch.clamp(magnitude / (max_val + 1e-8), 0.0, 1.0)


def apply_optional_filters(tensor: torch.Tensor, filter_mode: FilterMode) -> torch.Tensor:
    """Processamento opcional em tensor CHW [0,1]."""
    if filter_mode == "none":
        return tensor

    if filter_mode == "grayscale":
        gray = TF.rgb_to_grayscale(tensor, num_output_channels=3)
        return gray

    if filter_mode == "edges":
        gray = TF.rgb_to_grayscale(tensor, num_output_channels=1)
        edges = _sobel_magnitude(gray)
        return edges.repeat(3, 1, 1)

    if filter_mode == "grayscale_edges":
        gray = TF.rgb_to_grayscale(tensor, num_output_channels=3)
        gray1 = TF.rgb_to_grayscale(tensor, num_output_channels=1)
        edges = _sobel_magnitude(gray1).repeat(3, 1, 1)
        return torch.clamp(0.5 * gray + 0.5 * edges, 0.0, 1.0)

    raise ValueError(f"filter_mode inválido: {filter_mode}")


def build_transforms(
    image_size: tuple[int, int],
    filter_mode: FilterMode = "none",
) -> transforms.Compose:
    """Resize + ToTensor [0,1] + filtros opcionais."""
    ops: list = [
        transforms.Resize(image_size),
        transforms.ToTensor(),
    ]
    if filter_mode != "none":
        ops.append(ApplyFilterTransform(filter_mode))
    return transforms.Compose(ops)


class TransformSubset(torch.utils.data.Dataset):
    """Aplica transform apenas na leitura (evita duplicar imagens em disco)."""

    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        image, label = self.subset[idx]
        if self.transform:
            image = self.transform(image)
        return image, label
