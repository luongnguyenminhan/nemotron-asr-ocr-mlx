#!/usr/bin/env bash
# One command to set up and run the streaming ASR server on Apple Silicon.
#   ./run.sh
# Idempotent: reuses the venv on subsequent runs.
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v uv >/dev/null 2>&1; then
  echo "error: uv not found. Install: curl -LsSf https://astral.sh/uv/install.sh | sh"
  exit 1
fi

# Audio decode deps (harmless if already installed).
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "==> installing ffmpeg via brew"
  brew install ffmpeg
fi

echo "==> ensuring Python 3.11"
uv python install 3.11

if [ ! -d .venv ]; then
  echo "==> creating venv (.venv)"
  uv venv --python 3.11
fi

echo "==> installing dependencies"
uv pip install --python .venv/bin/python \
  "git+https://github.com/Blaizzy/mlx-audio.git" \
  mlx-vlm \
  fastapi "uvicorn[standard]" numpy "python-multipart" pillow

echo ""
echo "==> starting server at http://localhost:8000  (first run downloads the model ~0.6GB)"
echo ""
exec .venv/bin/uvicorn server:app --host 127.0.0.1 --port 8000
