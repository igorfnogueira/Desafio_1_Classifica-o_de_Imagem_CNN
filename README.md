# Classificação de Imagens com CNN

Projeto da disciplina de **Visão Computacional**: classificar flores com uma **CNN customizada** em **PyTorch**, usando **GPU (CUDA)**.

## Objetivo

Treinar e comparar configurações de uma rede convolucional (`SimpleCNN`) no dataset **tf_flowers** (flower_photos), com 5 classes e divisão 80% treino / 20% validação.

## Pipeline

1. Download dos dados (`scripts/download_tfds_flowers.py`)
2. **Grid search** de hiperparâmetros (learning rate, batch size, dropout) — 12 experimentos no modo completo
3. Treino com augmentation, MixUp, early stopping e mixed precision
4. Ranking por **F1 macro**, gráficos e exportação do melhor modelo (`best_model.pt`)
5. Visualização de amostras e erros de classificação

Saídas em `experiments/run_YYYYMMDD_HHMMSS/` (leaderboard, métricas, plots, checkpoints).

## Como executar

```bash
# Ambiente (Windows)
.\scripts\setup_windows.ps1

# Dados
python scripts/download_tfds_flowers.py

# Notebook principal
jupyter notebook notebooks/cnn_classificacao_tfds.ipynb
```

No notebook, `QUICK_MODE=True` roda um teste rápido; `QUICK_MODE=False` executa o grid completo (~1 h).

Alternativa via CLI: `python scripts/run_auto_experiments.py`

## Estrutura

| Pasta / arquivo | Descrição |
|-----------------|-----------|
| `notebooks/cnn_classificacao_tfds.ipynb` | Entrada principal do projeto |
| `src/` | Dataset, modelo, treino, grid, métricas, plots e visualização |
| `experiments/` | Resultados de cada execução |
| `scripts/` | Download, GPU e automação |

## Requisitos

Python 3.10+, PyTorch com CUDA, dependências em `requirements.txt`.
