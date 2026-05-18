"""Grade de experimentos para análise comparativa."""

from __future__ import annotations

from typing import Any

FilterMode = str


def build_experiment_grid(
    *,
    quick: bool = False,
    baseline_epochs: tuple[int, ...] = (5, 8, 10, 15, 20),
    filter_modes: tuple[FilterMode, ...] = ("edges", "grayscale", "grayscale_edges"),
    filter_epochs: tuple[int, ...] = (5, 10, 15),
    include_image_sizes: bool = True,
    image_sizes: tuple[tuple[int, int], ...] = ((64, 64), (224, 224)),
    include_lr_sweep: bool = True,
    lr_values: tuple[float, ...] = (1e-4, 5e-3),
) -> list[dict[str, Any]]:
    """
    Monta lista de experimentos para o notebook.

    quick=True: subconjunto rápido (4 runs) para testar o pipeline.
    quick=False: grade completa (18 runs) para análise detalhada.
    """
    if quick:
        baseline_epochs = (5, 10)
        filter_modes = ("edges",)
        filter_epochs = (5, 10)
        include_image_sizes = False
        include_lr_sweep = False

    experiments: list[dict[str, Any]] = []

    for ep in baseline_epochs:
        experiments.append({
            "name": f"baseline_{ep}ep",
            "filter_mode": "none",
            "epochs": ep,
            "group": "baseline",
        })

    for mode in filter_modes:
        for ep in filter_epochs:
            experiments.append({
                "name": f"{mode}_{ep}ep",
                "filter_mode": mode,
                "epochs": ep,
                "group": "filtros",
            })

    if include_image_sizes:
        for size in image_sizes:
            h, w = size
            experiments.append({
                "name": f"baseline_10ep_{h}x{w}",
                "filter_mode": "none",
                "epochs": 10,
                "image_size": size,
                "group": "tamanho_imagem",
            })

    if include_lr_sweep:
        for lr in lr_values:
            lr_tag = f"{lr:.0e}".replace("-", "m")
            experiments.append({
                "name": f"baseline_10ep_lr{lr_tag}",
                "filter_mode": "none",
                "epochs": 10,
                "learning_rate": lr,
                "group": "learning_rate",
            })

    return experiments
