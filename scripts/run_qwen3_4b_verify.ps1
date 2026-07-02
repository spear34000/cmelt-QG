# Qwen3-4B verify script
Write-Host "C-MELT-QG: Verifying compression for Qwen3-4B" -ForegroundColor Cyan

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot

python -m cmelt.cli verify --config configs/qwen3_4b.yaml

if ($LASTEXITCODE -eq 0) {
    Write-Host "Verification completed." -ForegroundColor Green
} else {
    Write-Host "Verification failed." -ForegroundColor Red
    exit 1
}
