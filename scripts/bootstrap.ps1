# Bootstrap the local development environment.
# Creates .venv (Python 3.11), installs the package with dev extras.
# Usage:  pwsh -File scripts\bootstrap.ps1

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not (Test-Path ".venv")) {
    py -3.11 -m venv .venv
    Write-Host "Created virtual environment .venv (Python 3.11)"
}

& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
& .\.venv\Scripts\pre-commit.exe install

Write-Host ""
Write-Host "Done. Activate with:  .\.venv\Scripts\Activate.ps1"