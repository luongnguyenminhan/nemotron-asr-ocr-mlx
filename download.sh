#!/usr/bin/env bash
# Download the model into ./models so it loads offline / from a fixed path.
# Run after ./run.sh has created .venv (needs the `hf` CLI from huggingface_hub).
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/hf ] && [ ! -x .venv/bin/huggingface-cli ]; then
  echo "error: .venv not ready. Run ./run.sh once first."
  exit 1
fi

pull() {
  local repo="$1" dest="models/$2"
  echo "==> downloading $repo -> $dest"
  if [ -x .venv/bin/hf ]; then
    .venv/bin/hf download "$repo" --local-dir "$dest"
  else
    .venv/bin/huggingface-cli download "$repo" --local-dir "$dest"
  fi
}

pull "mlx-community/nemotron-3.5-asr-streaming-0.6b-8bit" "nemotron-3.5-asr-streaming-0.6b-8bit"
pull "sahilchachra/unlimited-ocr-8bit-mlx" "unlimited-ocr-8bit-mlx"

echo ""
echo "Done. server.py auto-detects ./models/* and loads on demand."
