#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN=""
if command -v python3.11 >/dev/null 2>&1; then
    PYTHON_BIN="python3.11"
elif command -v python3 >/dev/null 2>&1; then
    PY_VER="$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
    if [ "$PY_VER" = "3.11" ]; then
        PYTHON_BIN="python3"
    fi
fi

if [ -z "$PYTHON_BIN" ]; then
    echo "Error: Python 3.11.x is required but python3.11 (or python3 == 3.11.x) was not found." >&2
    exit 1
fi

echo "Using Python interpreter: $PYTHON_BIN ($($PYTHON_BIN --version))"

if [ ! -d ".venv" ]; then
    "$PYTHON_BIN" -m venv .venv
fi

VENV_PY="$REPO_ROOT/.venv/bin/python"
"$VENV_PY" -m pip install --upgrade pip setuptools wheel
"$VENV_PY" -m pip install -e ".[dev]"
"$VENV_PY" -m pip check
"$VENV_PY" -c "import sys; print('Executable:', sys.executable); print('Prefix:', sys.prefix)"
echo "Setup complete. Activate with: source .venv/bin/activate"
