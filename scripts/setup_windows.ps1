# Project-local Windows PowerShell setup script for DIQP
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

function Resolve-Python311 {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        try {
            $ver = & py -3.11 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
            if ($LASTEXITCODE -eq 0 -and $ver.Trim() -eq "3.11") {
                return @("py", "-3.11")
            }
        } catch {}
    }
    if (Get-Command python -ErrorAction SilentlyContinue) {
        $ver = & python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
        if ($LASTEXITCODE -eq 0 -and $ver.Trim() -eq "3.11") {
            return @("python")
        }
    }
    Write-Error "Python 3.11.x is required but was not found on PATH. Install Python 3.11 and re-run this script."
    exit 1
}

$PyCmd = Resolve-Python311
Write-Host "Using Python 3.11 via: $($PyCmd -join ' ')"

if (-not (Test-Path ".venv")) {
    if ($PyCmd.Count -eq 2) {
        & $PyCmd[0] $PyCmd[1] -m venv .venv
    } else {
        & $PyCmd[0] -m venv .venv
    }
}

$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Error "Expected virtual environment interpreter at $VenvPython"
    exit 1
}

& $VenvPython -m pip install --upgrade pip setuptools wheel
& $VenvPython -m pip install -e ".[dev]"
& $VenvPython -m pip check
& $VenvPython -c "import sys; print('Executable:', sys.executable); print('Prefix:', sys.prefix)"
Write-Host "Setup complete. Run '.\.venv\Scripts\diqp.exe --help' or activate '.\.venv\Scripts\Activate.ps1'."
