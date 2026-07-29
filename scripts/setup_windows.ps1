# Ambiente Windows com PyTorch + CUDA (GPU obrigatória para treino)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

if (-not (Test-Path ".venv")) {
    py -3.12 -m venv .venv
}

$pip = Join-Path $ProjectRoot ".venv\Scripts\pip.exe"
$python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

& $pip install -U pip
& $pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
& $pip install matplotlib seaborn numpy pandas scikit-learn jupyter ipykernel

Write-Host "==> Verificando CUDA..."
& $python scripts/verify_gpu.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "Instale drivers NVIDIA e PyTorch com CUDA (cu124 ou compatível)."
    exit 1
}
Write-Host "`nAtive: .\.venv\Scripts\Activate.ps1"
