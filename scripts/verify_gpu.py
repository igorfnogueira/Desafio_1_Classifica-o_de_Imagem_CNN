"""Verifica CUDA para treino PyTorch."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.gpu_config import configure_gpu  # noqa: E402


def main() -> int:
    import torch

    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA disponível: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPUs: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  [{i}] {torch.cuda.get_device_name(i)}")

    try:
        cfg = configure_gpu()
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1

    print(f"\nTreino configurado em: {cfg.device}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
