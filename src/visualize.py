"""Visualização de imagens do dataset e predições do modelo."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.transforms import functional as TF

from src.preprocessing import FilterMode, TransformSubset, build_transforms

try:
    from src.augmentation import build_cnn_eval_transform, build_eval_transform as _build_eval_transform
except ImportError:
    build_cnn_eval_transform = None
    _build_eval_transform = None


def _result_meta(
    result: dict,
    *,
    image_size: tuple[int, int] | None = None,
) -> tuple[str, tuple[int, int], FilterMode, object | None]:
    """Extrai metadados de resultados legados ou do pipeline AutoML."""
    exp_name = result.get("experiment_name") or result.get("experiment_id", "exp")
    size = result.get("image_size_used") or result.get("image_size") or image_size
    if size is None:
        raise KeyError(
            "image_size ausente no result. Passe image_size= em show_training_gallery "
            "ou inclua image_size no dict retornado pelo trainer."
        )
    filter_mode = result.get("filter_mode", "none")
    return exp_name, tuple(size), filter_mode, result.get("eval_transform")


def _resolve_eval_transform(
    image_size: tuple[int, int],
    filter_mode: FilterMode,
    *,
    eval_transform=None,
    imagenet_norm: bool = False,
):
    if eval_transform is not None:
        return eval_transform
    if imagenet_norm and _build_eval_transform:
        return _build_eval_transform(image_size)
    if build_cnn_eval_transform is not None and filter_mode == "none":
        return build_cnn_eval_transform(image_size)
    return build_transforms(image_size, filter_mode)


def _tensor_to_numpy(img: torch.Tensor) -> np.ndarray:
    """CHW [0,1] -> HWC para imshow."""
    if img.dim() == 3:
        return img.detach().cpu().permute(1, 2, 0).numpy()
    return img.detach().cpu().numpy()


def show_image_grid(
    images: list[torch.Tensor] | torch.Tensor,
    labels: list[int] | np.ndarray,
    class_names: list[str],
    *,
    preds: list[int] | np.ndarray | None = None,
    title: str = "Amostras",
    ncol: int = 4,
    figsize: tuple[float, float] | None = None,
    save_path: Path | str | None = None,
) -> None:
    """Exibe grade de imagens com rótulo real e opcionalmente predito."""
    if isinstance(images, torch.Tensor):
        n = images.shape[0]
        tensors = [images[i] for i in range(n)]
    else:
        tensors = images
        n = len(tensors)

    labels = np.asarray(labels)
    preds_arr = np.asarray(preds) if preds is not None else None

    nrow = int(np.ceil(n / ncol))
    if figsize is None:
        figsize = (3.2 * ncol, 3.2 * nrow)

    fig, axes = plt.subplots(nrow, ncol, figsize=figsize)
    axes = np.atleast_1d(axes).ravel()

    for i in range(len(axes)):
        ax = axes[i]
        if i >= n:
            ax.axis("off")
            continue
        ax.imshow(np.clip(_tensor_to_numpy(tensors[i]), 0, 1))
        true_name = class_names[int(labels[i])]
        if preds_arr is not None:
            pred_name = class_names[int(preds_arr[i])]
            ok = int(labels[i]) == int(preds_arr[i])
            mark = "OK" if ok else "ERRO"
            ax.set_title(
                f"{mark}\nTarget: {true_name}\nPredicted: {pred_name}",
                fontsize=8,
            )
        else:
            ax.set_title(f"{true_name}", fontsize=9)
        ax.axis("off")

    plt.suptitle(title, fontsize=12)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def collect_samples_from_subset(
    subset: Dataset,
    transform,
    indices: list[int],
    device: torch.device,
    model: torch.nn.Module | None = None,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray | None]:
    """Carrega imagens transformadas e opcionalmente predições."""
    wrapped = TransformSubset(subset, transform)
    images_list = []
    labels_list = []
    preds_list = [] if model is not None else None

    model_was_training = model.training if model is not None else False
    if model is not None:
        model.eval()

    with torch.no_grad():
        for idx in indices:
            img, label = wrapped[idx]
            images_list.append(img)
            labels_list.append(int(label))
            if model is not None:
                batch = img.unsqueeze(0).to(device)
                if next(model.parameters()).is_cuda:
                    with torch.amp.autocast("cuda"):
                        out = model(batch)
                else:
                    out = model(batch)
                preds_list.append(int(out.argmax(dim=1).item()))

    if model is not None and model_was_training:
        model.train()

    images = torch.stack(images_list)
    labels = np.array(labels_list)
    preds = np.array(preds_list) if preds_list is not None else None
    return images, labels, preds


def show_dataset_samples(
    subset: Dataset,
    class_names: list[str],
    image_size: tuple[int, int],
    filter_mode: FilterMode = "none",
    *,
    n: int = 8,
    seed: int = 42,
    title: str | None = None,
    save_path: Path | str | None = None,
    imagenet_norm: bool = False,
    transform=None,
) -> None:
    """Exibe amostras do conjunto (como o modelo as vê após pré-processamento)."""
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(subset), size=min(n, len(subset)), replace=False).tolist()
    transform = _resolve_eval_transform(
        image_size, filter_mode, eval_transform=transform, imagenet_norm=imagenet_norm
    )
    images, labels, _ = collect_samples_from_subset(subset, transform, indices, torch.device("cpu"))

    if title is None:
        title = f"Amostras ({filter_mode}) — {n} imagens"
    show_image_grid(images, labels, class_names, title=title, save_path=save_path)


def show_model_predictions(
    model: torch.nn.Module,
    subset: Dataset,
    class_names: list[str],
    image_size: tuple[int, int],
    filter_mode: FilterMode,
    device: torch.device,
    *,
    n: int = 12,
    seed: int = 42,
    title: str = "Predições do modelo",
    save_path: Path | str | None = None,
    imagenet_norm: bool = False,
    transform=None,
) -> None:
    """Exibe imagens com rótulo verdadeiro vs predito."""
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(subset), size=min(n, len(subset)), replace=False).tolist()
    transform = _resolve_eval_transform(
        image_size, filter_mode, eval_transform=transform, imagenet_norm=imagenet_norm
    )
    images, labels, preds = collect_samples_from_subset(
        subset, transform, indices, device, model
    )
    show_image_grid(images, labels, class_names, preds=preds, title=title, save_path=save_path)


def show_misclassified(
    model: torch.nn.Module,
    subset: Dataset,
    class_names: list[str],
    image_size: tuple[int, int],
    filter_mode: FilterMode = "none",
    device: torch.device | None = None,
    *,
    max_show: int = 8,
    batch_size: int = 32,
    title: str = "Exemplos classificados incorretamente",
    save_path: Path | str | None = None,
    imagenet_norm: bool = False,
    transform=None,
    result: dict | None = None,
) -> None:
    """Exibe até max_show imagens em que o modelo errou (conjunto de validação)."""
    if result is not None:
        _, image_size, filter_mode, transform = _result_meta(result, image_size=image_size)
        model = result.get("model", model)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = _resolve_eval_transform(
        image_size, filter_mode, eval_transform=transform, imagenet_norm=imagenet_norm
    )
    wrapped = TransformSubset(subset, transform)
    loader = DataLoader(wrapped, batch_size=batch_size, shuffle=False)

    wrong_images, wrong_true, wrong_pred = [], [], []
    model.eval()

    with torch.no_grad():
        for images, labels in loader:
            images_gpu = images.to(device)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                outputs = model(images_gpu)
            preds = outputs.argmax(dim=1).cpu()
            labels_cpu = labels.cpu()
            for i in range(len(labels_cpu)):
                if preds[i] != labels_cpu[i]:
                    wrong_images.append(images[i])
                    wrong_true.append(int(labels_cpu[i]))
                    wrong_pred.append(int(preds[i]))
                    if len(wrong_images) >= max_show:
                        break
            if len(wrong_images) >= max_show:
                break

    if not wrong_images:
        print("Nenhum erro encontrado neste conjunto (acurácia 100%).")
        return

    show_image_grid(
        torch.stack(wrong_images),
        wrong_true,
        class_names,
        preds=wrong_pred,
        title=title,
        save_path=save_path,
    )


def show_training_gallery(
    train_subset: Dataset,
    val_subset: Dataset,
    class_names: list[str],
    result: dict,
    device: torch.device,
    *,
    n_per_split: int = 8,
    results_dir: Path | str | None = None,
    imagenet_norm: bool = False,
    image_size: tuple[int, int] | None = None,
) -> None:
    """
    Após um experimento: exibe amostras de treino e validação com predições.
    Compatível com resultados legados e com o dict retornado por ExperimentTrainer.
    """
    exp_name, image_size, filter_mode, eval_transform = _result_meta(
        result, image_size=image_size
    )
    model = result["model"]

    print(f"\n>>> Visualizando imagens — {exp_name}")

    imagenet = imagenet_norm or (
        filter_mode == "none"
        and eval_transform is None
        and _build_eval_transform is not None
    )

    show_dataset_samples(
        train_subset,
        class_names,
        image_size,
        filter_mode,
        n=n_per_split,
        seed=42,
        title=f"Treino ({exp_name}) — entrada da CNN",
        save_path=Path(results_dir) / f"amostras_treino_{exp_name}.png" if results_dir else None,
        imagenet_norm=imagenet,
        transform=eval_transform,
    )

    show_model_predictions(
        model,
        val_subset,
        class_names,
        image_size,
        filter_mode,
        device,
        n=n_per_split,
        title=f"Validação ({exp_name}) — real vs predito",
        save_path=Path(results_dir) / f"predicoes_val_{exp_name}.png" if results_dir else None,
        imagenet_norm=imagenet,
        transform=eval_transform,
    )
