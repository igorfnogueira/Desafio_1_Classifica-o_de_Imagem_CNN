# Classificação de Imagens com CNN — Dataset de Flores

**Language / Idioma:** [English](README.md) | Português

Projeto acadêmico de **Visão Computacional**: classificação de flores (`tf_flowers` / flower_photos) com uma **CNN customizada** em **PyTorch + GPU (CUDA)**.

## Resumo

- **5 classes:** daisy, dandelion, roses, sunflowers, tulips
- **3.670 imagens**, split 80% treino / 20% validação
- **Grid search** de hiperparâmetros (learning rate × batch size × dropout — até 12 experimentos)
- Treino com augmentation, MixUp, early stopping e mixed precision
- Ranking por **F1 macro**, gráficos, checkpoints e visualização de erros
- Melhor resultado registrado: **F1 macro ~69,9%** e acurácia ~71,1%

## Como executar

```bash
.\scripts\setup_windows.ps1
python scripts/download_tfds_flowers.py
jupyter notebook notebooks/cnn_classificacao_tfds.ipynb
```

- `QUICK_MODE=True` — teste rápido
- `QUICK_MODE=False` — grid completo (~1 h)
- CLI: `python scripts/run_auto_experiments.py`
- Entrega em um único arquivo: `notebooks/cnn_classificacao_standalone.ipynb`
  (regenerar com `python scripts/build_standalone_nb.py`)

## Estrutura

| Caminho | Função |
|---------|--------|
| `notebooks/` | Notebooks principal e standalone |
| `src/` | Dataset, modelo, treino, métricas e plots |
| `scripts/` | Setup, download e automação |
| `experiments/` | Saídas locais de cada run (não versionadas) |

## Requisitos

Python 3.10+, PyTorch com CUDA e dependências em `requirements.txt`.
