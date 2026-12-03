# One command, no Docker (Windows PowerShell): ./run.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path .venv)) { py -3.12 -m venv .venv }
.\.venv\Scripts\python.exe -m pip install --quiet --no-deps --require-hashes -r requirements.txt
$env:PYTHONPATH = "src"; $env:PYTHONHASHSEED = "0"
.\.venv\Scripts\python.exe -m pytest
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
.\.venv\Scripts\python.exe -m bondengine run --data data/sample --out out @args
