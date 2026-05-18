"""Carregamento do dataset de flores (equivalente ao tf_flowers do TFDS)."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import ImageFolder
from torchvision.datasets.utils import download_and_extract_archive

FLOWER_PHOTOS_URL = (
    "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
)
# MD5 omitido — o checksum do torchvision pode falhar em alguns downloads
FLOWER_PHOTOS_MD5 = None


@dataclass
class FlowerDatasetInfo:
    name: str
    num_classes: int
    class_names: list[str]
    num_train: int
    num_val: int
    data_dir: Path


def download_flower_photos(data_dir: Path) -> Path:
    """Baixa e extrai flower_photos (mesma fonte do tf_flowers)."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    root = data_dir / "flower_photos"
    if root.is_dir() and any(root.iterdir()):
        return root
    download_and_extract_archive(
        FLOWER_PHOTOS_URL,
        download_root=str(data_dir),
        filename="flower_photos.tgz",
        md5=FLOWER_PHOTOS_MD5,
    )
    return root


def _split_indices(n: int, train_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    indices = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(indices)
    split = int(n * train_ratio)
    return indices[:split], indices[split:]


def load_flower_dataset(
    data_dir: Path,
    *,
    train_ratio: float = 0.8,
    seed: int = 42,
) -> tuple[Dataset, Dataset, FlowerDatasetInfo]:
    """
    Retorna datasets PyTorch de treino e validação (80/20).
    Não há split test oficial — validação serve como conjunto de teste.
    """
    root = download_flower_photos(data_dir)
    full_ds = ImageFolder(root=root)

    train_idx, val_idx = _split_indices(len(full_ds), train_ratio, seed)
    train_ds = Subset(full_ds, train_idx)
    val_ds = Subset(full_ds, val_idx)

    info = FlowerDatasetInfo(
        name="tf_flowers",
        num_classes=len(full_ds.classes),
        class_names=full_ds.classes,
        num_train=len(train_idx),
        num_val=len(val_idx),
        data_dir=root,
    )
    return train_ds, val_ds, info


def get_splits_dict(
    train_ds: Dataset, val_ds: Dataset
) -> dict[str, Dataset]:
    return {"train": train_ds, "val": val_ds}


def build_dataloader(
    dataset: Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    pin_memory: bool = True,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
    )
