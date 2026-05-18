"""Baixa o dataset de flores (mesma fonte do tf_flowers) para data/."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import download_flower_photos, load_flower_dataset  # noqa: E402


def main() -> None:
    data_dir = PROJECT_ROOT / "data"
    root = download_flower_photos(data_dir)
    train_ds, val_ds, info = load_flower_dataset(data_dir)
    print(f"Dados em: {root}")
    print(f"Classes ({info.num_classes}): {info.class_names}")
    print(f"Treino: {info.num_train} | Val: {info.num_val}")
    img, label = train_ds[0]
    print(f"Amostra bruta: {img.size}, label={label} ({info.class_names[label]})")
    print("OK.")


if __name__ == "__main__":
    main()
