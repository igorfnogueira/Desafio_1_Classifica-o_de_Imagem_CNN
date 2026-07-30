# Image Classification with CNN — Flowers Dataset

**Language / Idioma:** English | [Português](README.pt-BR.md)

Academic **Computer Vision** project: flower image classification (`tf_flowers` / flower_photos) using a **custom CNN** built with **PyTorch + GPU (CUDA)**.

## Summary

- **5 classes:** daisy, dandelion, roses, sunflowers, tulips
- **3,670 images**, 80% train / 20% validation split
- **Grid search** over hyperparameters (learning rate × batch size × dropout — up to 12 experiments)
- Training with augmentation, MixUp, early stopping and mixed precision
- Ranking by **macro F1**, plots, checkpoints and error visualization
- Best result recorded: **macro F1 ~69.9%** and accuracy ~71.1%

## How to run

```bash
.\scripts\setup_windows.ps1
python scripts/download_tfds_flowers.py
jupyter notebook notebooks/cnn_classificacao_tfds.ipynb
```

- `QUICK_MODE=True` — quick smoke test
- `QUICK_MODE=False` — full grid (~1 h)
- CLI: `python scripts/run_auto_experiments.py`
- Single-file submission: `notebooks/cnn_classificacao_standalone.ipynb`
  (regenerate with `python scripts/build_standalone_nb.py`)

## Structure

| Path | Purpose |
|------|---------|
| `notebooks/` | Main and standalone notebooks |
| `src/` | Dataset, model, training, metrics and plots |
| `scripts/` | Setup, download and automation |
| `experiments/` | Local run outputs (not versioned) |

## Requirements

Python 3.10+, PyTorch with CUDA and dependencies listed in `requirements.txt`.
