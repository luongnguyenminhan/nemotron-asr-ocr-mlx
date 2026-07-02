# Nemotron Streaming ASR — on-device (Mac M4)

Live microphone speech-to-text in the browser, powered by NVIDIA
`nemotron-3.5-asr-streaming-0.6b` (8-bit MLX port) running natively on Apple
Silicon via [`mlx-audio`](https://github.com/Blaizzy/mlx-audio).

No CUDA, no cloud, no vLLM — the model runs on the M4 GPU through MLX.

## Run (one command)

```bash
./run.sh
```

Then open <http://localhost:8000>, press **Start**, and speak.

`run.sh` is idempotent. It:
1. pins **Python 3.11** with `uv` (system Python 3.14 has no MLX/torch wheels),
2. creates `.venv` and installs `mlx-audio`, `fastapi`, `uvicorn`, `numpy`,
3. launches the server. First run downloads the model (~0.6 GB).

### Requirements
- Apple Silicon Mac (M-series).
- [`uv`](https://astral.sh/uv) — `curl -LsSf https://astral.sh/uv/install.sh | sh`
- `ffmpeg` — `run.sh` installs it via Homebrew if missing.

## How it works

```
Browser (static/index.html + worklet.js)     Python (server.py)
  mic → AudioWorklet (→16kHz mono float32)     FastAPI + uvicorn
  → binary WS frames (~200ms)          ──WS──► mlx-audio: load(8-bit nemotron)
  live transcript UI                   ◄─WS──  partial + final text
```

The server accumulates incoming PCM and re-transcribes the growing buffer with
`mlx-audio` roughly every 0.5 s, streaming **partial** results live and a
**final** result when you press Stop.

## Notes / limits
- Localhost only; mic works over `http://localhost` without HTTPS.
- Single user, no auth, no persistence (by design).
- Long continuous sessions re-transcribe a growing buffer — best for utterance /
  short-session use. Press Stop to commit and reset the buffer.

## Files
- `run.sh` — setup + launch
- `server.py` — FastAPI WebSocket ASR server
- `static/index.html` — polished UI (record button, mic meter, partial/final, copy)
- `static/worklet.js` — mic downsampler (browser rate → 16kHz mono)
- `docs/superpowers/specs/2026-07-02-nemotron-streaming-asr-mac-design.md` — design spec
