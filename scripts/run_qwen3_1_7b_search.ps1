# Qwen3-1.7B search script
Write-Host "C-MELT-QG: Running cumulative rollback search for Qwen3-1.7B" -ForegroundColor Cyan

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot

python -m cmelt.cli search --config configs/qwen3_1_7b.yaml

if ($LASTEXITCODE -eq 0) {
    Write-Host "Search completed." -ForegroundColor Green
} else {
    Write-Host "Search failed." -ForegroundColor Red
    exit 1
}
