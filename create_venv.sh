#!/usr/bin/env bash
# Bootstrap script: create the 'vox' virtual environment and install uv into it.
# All other project dependencies are handled by installer.py through uv.
set -euo pipefail

PYTHON_CMD="python"
VENV_DIR="vox"

if ! command -v "$PYTHON_CMD" >/dev/null 2>&1; then
  echo "Error: python executable not found in PATH."
  exit 1
fi

echo "Using $($PYTHON_CMD --version 2>&1)"

if [[ ! -d "$VENV_DIR" ]]; then
  echo "Creating virtual environment '$VENV_DIR'..."
  "$PYTHON_CMD" -m venv "$VENV_DIR"
else
  echo "Virtual environment '$VENV_DIR' already exists."
fi

# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"

if [[ "${VIRTUAL_ENV:-}" != "$(pwd)/$VENV_DIR" ]]; then
  echo "Error: failed to activate vox virtual environment."
  exit 1
fi

python -m pip install --upgrade pip
python -m pip install uv

echo "Bootstrap complete. uv is installed in '$VENV_DIR'."
echo "Next: with vox active, run 'python installer.py' to install/update project deps."
echo "To re-activate vox in future shells: source $VENV_DIR/bin/activate"
