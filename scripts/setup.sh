#!/usr/bin/env bash
# Python environments, both CPython 3.12:
#   .venv         the API server, scripts/download.py and the benchmarks (requirements.txt)
#   .venv-assets  PyTorch 2.14 (CUDA 13.0 wheels) for scripts/prepare_assets.py (requirements-assets.txt, ~6 GB)
# Uses uv to fetch Python 3.12 when python3.12 is not installed.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
make_venv() {
  local dir="$1"
  if [[ -x "$dir/bin/python" ]]; then
    "$dir/bin/python" -m pip --version >/dev/null 2>&1 && return
    if command -v uv >/dev/null 2>&1; then
      uv pip install --python "$dir/bin/python" --quiet pip && return
    elif "$dir/bin/python" -m ensurepip --upgrade >/dev/null 2>&1; then
      return
    fi
    rm -rf "$dir"
  fi
  if command -v uv > /dev/null; then
    uv venv --seed --python 3.12 "$dir"
  elif command -v python3.12 > /dev/null; then
    if ! python3.12 -m venv "$dir"; then
      rm -rf "$dir"
      echo "setup.sh: python3.12 -m venv failed (usually missing ensurepip). Install python3.12-venv (sudo apt install -y python3.12-venv) or uv (curl -LsSf https://astral.sh/uv/install.sh | sh)." >&2
      exit 2
    fi
  else
    echo "setup.sh: install uv (https://docs.astral.sh/uv/) or Python 3.12" >&2; exit 2
  fi
}
echo "Setting up .venv (API & download tools)..."
make_venv "$ROOT/.venv"
"$ROOT/.venv/bin/python" -m pip install --disable-pip-version-check -r "$ROOT/requirements.txt"
echo "Setting up .venv-assets (PyTorch 2.14 + CUDA 13.0 wheels, ~6 GB)..."
make_venv "$ROOT/.venv-assets"
# pip, not uv pip: torch comes from the PyTorch CUDA 13.0 index, everything else from PyPI.
"$ROOT/.venv-assets/bin/python" -m pip install --disable-pip-version-check -r "$ROOT/requirements-assets.txt"
"$ROOT/.venv/bin/python" -c 'import fastapi, tokenizers, huggingface_hub; print("API environment OK")'
"$ROOT/.venv-assets/bin/python" -c 'import torch; print("asset environment OK: torch", torch.__version__)'
