#!/usr/bin/env bash
set -euo pipefail

PROFILE="cpu"
CUDA_TAG="cu124"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --profile)
            PROFILE="${2:-cpu}"
            shift 2
            ;;
        --cuda-tag)
            CUDA_TAG="${2:-cu124}"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1 (supported: --profile cpu|cuda, --cuda-tag cu121|cu124)" >&2
            exit 2
            ;;
    esac
done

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

echo "Using Python interpreter: $PYTHON_BIN ($($PYTHON_BIN --version)) | Profile: $PROFILE"

if [ ! -d ".venv" ]; then
    "$PYTHON_BIN" -m venv .venv
fi

VENV_PY="$REPO_ROOT/.venv/bin/python"
"$VENV_PY" -m pip install --upgrade pip setuptools wheel
"$VENV_PY" -m pip install -e ".[dev,vision,analytics,review]"

if [ "$PROFILE" = "cuda" ]; then
    echo "Installing PyTorch CUDA ($CUDA_TAG) wheels for GPU embeddings..."
    "$VENV_PY" -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/$CUDA_TAG"
    "$VENV_PY" -c "import torch; print('torch:', torch.__version__, 'cuda_available:', torch.cuda.is_available(), 'device_count:', torch.cuda.device_count())"
elif [ "$PROFILE" != "cpu" ]; then
    echo "Invalid --profile '$PROFILE'. Expected 'cpu' or 'cuda'." >&2
    exit 2
fi

"$VENV_PY" -m pip check
"$VENV_PY" -c "import sys; print('Executable:', sys.executable); print('Prefix:', sys.prefix)"
echo "Setup complete ($PROFILE). Activate with: source .venv/bin/activate"
