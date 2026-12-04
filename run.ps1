# One command, no Docker (Windows PowerShell): ./run.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path .venv)) {
    # The py launcher picks Python 3.12 when several are installed; without it, use python on PATH.
    $made = $false
    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3.12 -m venv .venv
        $made = ($LASTEXITCODE -eq 0)
    }
    if (-not $made) {
        & python -m venv .venv
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}
.\.venv\Scripts\python.exe -m pip install --quiet --no-deps --require-hashes -r requirements.txt
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$env:PYTHONPATH = "src"; $env:PYTHONHASHSEED = "0"
.\.venv\Scripts\python.exe -m pytest
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
.\.venv\Scripts\python.exe -m bondengine run --data data/sample --out out @args
exit $LASTEXITCODE
