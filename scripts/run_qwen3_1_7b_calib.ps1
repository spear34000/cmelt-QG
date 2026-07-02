# Qwen3-1.7B calibration script
Write-Host "C-MELT-QG: Collecting baseline for Qwen3-1.7B" -ForegroundColor Cyan

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot

python -m cmelt.cli collect-baseline --config configs/qwen3_1_7b.yaml

if ($LASTEXITCODE -eq 0) {
    Write-Host "Baseline collection completed." -ForegroundColor Green
} else {
    Write-Host "Baseline collection failed." -ForegroundColor Red
    exit 1
}
