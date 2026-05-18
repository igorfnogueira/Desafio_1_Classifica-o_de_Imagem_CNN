"""Data augmentation para treino e avaliação."""

from __future__ import annotations

from torchvision import transforms

from src.config import AugmentationConfig


def build_train_transform(
    image_size: tuple[int, int],
    aug: AugmentationConfig,
) -> transforms.Compose:
    """Augmentation agressiva no treino — reduz overfitting e melhora generalização."""
    ops: list = []
    if aug.random_resized_crop:
        ops.append(transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)))
    else:
        ops.append(transforms.Resize(image_size))
        ops.append(transforms.RandomCrop(image_size))

    if aug.horizontal_flip:
        ops.append(transforms.RandomHorizontalFlip())
    if aug.rotation_degrees > 0:
        ops.append(transforms.RandomRotation(aug.rotation_degrees))

    ops.append(
        transforms.ColorJitter(
            brightness=aug.color_jitter_brightness,
            contrast=aug.color_jitter_contrast,
            saturation=0.15,
            hue=0.03,
        )
    )
    if aug.gaussian_blur:
        ops.append(transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.25))

    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    if aug.gaussian_noise_std > 0:
        ops.append(_GaussianNoise(aug.gaussian_noise_std))
    return transforms.Compose(ops)


def build_cnn_train_transform(
    image_size: tuple[int, int],
    aug: AugmentationConfig,
) -> transforms.Compose:
    """Augmentation para CNN treinada do zero (pixels [0, 1], sem ImageNet)."""
    ops: list = []
    if aug.random_resized_crop:
        ops.append(transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)))
    else:
        ops.append(transforms.Resize(image_size))
        ops.append(transforms.RandomCrop(image_size))
    if aug.horizontal_flip:
        ops.append(transforms.RandomHorizontalFlip())
    if aug.rotation_degrees > 0:
        ops.append(transforms.RandomRotation(aug.rotation_degrees))
    ops.append(
        transforms.ColorJitter(
            brightness=aug.color_jitter_brightness,
            contrast=aug.color_jitter_contrast,
            saturation=0.15,
            hue=0.03,
        )
    )
    if aug.gaussian_blur:
        ops.append(transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.25))
    ops.append(transforms.ToTensor())
    if aug.gaussian_noise_std > 0:
        ops.append(_GaussianNoise(aug.gaussian_noise_std))
    return transforms.Compose(ops)


def build_cnn_eval_transform(image_size: tuple[int, int]) -> transforms.Compose:
    """Avaliação CNN — resize + tensor [0, 1]."""
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
    ])


def build_eval_transform(image_size: tuple[int, int]) -> transforms.Compose:
    """Transformação determinística para val/test/TTA."""
    return transforms.Compose([
        transforms.Resize(int(image_size[0] * 1.14)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


class _GaussianNoise:
    def __init__(self, std: float):
        self.std = std

    def __call__(self, tensor):
        import torch
        return tensor + torch.randn_like(tensor) * self.std
