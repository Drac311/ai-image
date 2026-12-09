#!/usr/bin/env bash
# Arranca el motor local de AI Image Local (Linux / WSL).
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
command -v "$PY" >/dev/null || { echo "Necesitas Python 3.10 - 3.12"; exit 1; }

if [ ! -x .venv/bin/python ]; then
  echo "  Creando entorno virtual..."
  "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

if [ ! -f .venv/.instalado ]; then
  echo "  Instalando dependencias (solo la primera vez, unos minutos)..."
  python -m pip install --upgrade pip
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
  pip install -r server/requirements.txt
  touch .venv/.instalado
fi

export AI_IMAGE_OFFLOAD="${AI_IMAGE_OFFLOAD:-model}"
export AI_IMAGE_PORT="${AI_IMAGE_PORT:-7860}"

( sleep 8; command -v xdg-open >/dev/null && xdg-open "http://127.0.0.1:${AI_IMAGE_PORT}/" >/dev/null 2>&1 || true ) &

exec python server/server.py
