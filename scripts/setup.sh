#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-$ROOT_DIR/.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TORCH_FLAVOR="${QWEN_TTS_TORCH_FLAVOR:-auto}"

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  if command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
  else
    echo "Python is not installed or not on PATH." >&2
    exit 1
  fi
fi

if [[ ! -d "$VENV_DIR" ]]; then
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

"$VENV_DIR/bin/python" -m pip install --upgrade pip

if [[ "$TORCH_FLAVOR" == "auto" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1 && [[ "$(uname -s)" != "Darwin" ]]; then
    TORCH_FLAVOR="cu128"
  else
    TORCH_FLAVOR="default"
  fi
fi

if [[ "$TORCH_FLAVOR" == "cu128" ]]; then
  echo "[setup] Installing CUDA torch runtime (cu128)."
  "$VENV_DIR/bin/python" -m pip install --upgrade --index-url https://download.pytorch.org/whl/cu128 torch==2.10.0+cu128 torchaudio==2.10.0+cu128
elif [[ "$TORCH_FLAVOR" == "cpu" ]]; then
  echo "[setup] Installing CPU torch runtime."
  "$VENV_DIR/bin/python" -m pip install --upgrade --index-url https://download.pytorch.org/whl/cpu torch==2.10.0+cpu torchaudio==2.10.0+cpu
elif [[ "$TORCH_FLAVOR" == "default" ]]; then
  echo "[setup] Installing default torch runtime."
  "$VENV_DIR/bin/python" -m pip install --upgrade torch torchaudio
elif [[ "$TORCH_FLAVOR" == "skip" ]]; then
  echo "[setup] Skipping torch install (QWEN_TTS_TORCH_FLAVOR=skip)."
else
  echo "Unsupported QWEN_TTS_TORCH_FLAVOR: $TORCH_FLAVOR (supported: auto, cu128, cpu, default, skip)" >&2
  exit 1
fi

"$VENV_DIR/bin/python" -m pip install -r "$ROOT_DIR/requirements.txt"
