"""Configuração de GPU (CUDA obrigatória para treino)."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class GpuConfig:
    device: torch.device
    device_name: str
    gpu_index: int
    mixed_precision: bool


def configure_gpu(
    *,
    gpu_index: int = 0,
    enable_mixed_precision: bool = True,
) -> GpuConfig:
    """
    Configura treino exclusivamente em GPU CUDA.
    Levanta RuntimeError se CUDA não estiver disponível.
    """
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA não disponível. Este projeto exige GPU para treino.\n"
            "  - Instale PyTorch com CUDA: https://pytorch.org/get-started/locally/\n"
            "  - Windows: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124\n"
            "  - Verifique drivers NVIDIA atualizados."
        )

    if gpu_index >= torch.cuda.device_count():
        raise ValueError(
            f"gpu_index={gpu_index} inválido; há {torch.cuda.device_count()} GPU(s)."
        )

    device = torch.device(f"cuda:{gpu_index}")
    torch.cuda.set_device(device)
    name = torch.cuda.get_device_name(gpu_index)

    print(f"GPU: [{gpu_index}] {name}")
    print(f"Dispositivo de treino: {device}")
    if enable_mixed_precision:
        print("Mixed precision: torch.amp.autocast (cuda)")

    return GpuConfig(
        device=device,
        device_name=name,
        gpu_index=gpu_index,
        mixed_precision=enable_mixed_precision,
    )


# Alias para compatibilidade com notebook
def setup_training_device(
    *,
    require_gpu: bool = True,
    enable_mixed_precision: bool = True,
    gpu_index: int = 0,
) -> GpuConfig:
    del require_gpu  # sempre obrigatório neste projeto
    return configure_gpu(
        gpu_index=gpu_index,
        enable_mixed_precision=enable_mixed_precision,
    )
