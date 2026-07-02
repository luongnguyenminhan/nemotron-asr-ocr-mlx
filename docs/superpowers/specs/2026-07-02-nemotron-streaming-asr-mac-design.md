# Streaming ASR on Mac M4 — Nemotron 3.5 (mlx-audio) + HTML frontend

**Date:** 2026-07-02
**Status:** Approved design, pre-implementation

## Goal

Run NVIDIA `nemotron-3.5-asr-streaming-0.6b` (8-bit MLX port) locally on a Mac Mini M4 and stream-recognize live microphone audio through a browser page.

## Key constraints & decisions

- **vLLM is not usable.** The model is a FastConformer-RNNT (NeMo) architecture. vLLM serves LLMs, not RNNT ASR encoders. Rejected.
- **No CUDA on M4.** Runs natively on Apple Silicon GPU via **MLX** using the `mlx-audio` library and the 8-bit MLX port `mlx-community/nemotron-3.5-asr-streaming-0.6b-8bit`.
- **Python 3.11 venv.** System Python is 3.14 (no MLX/torch wheels). mlx-audio requires Python 3.10+.
- **Model:** `mlx-community/nemotron-3.5-asr-streaming-0.6b-8bit` (8-bit, chosen for speed/size on M4).
- **Frontend:** polished single-page UI.
- **Deployment:** localhost, single user, served over `http://localhost` (browser allows mic there without HTTPS).

## Architecture

```
Browser (index.html)                    Python server (server.py)
  getUserMedia mic                        FastAPI + uvicorn
  → AudioWorklet (48kHz → 16kHz mono)     mlx_audio.stt.load(<8bit model>)  [once]
  → binary WS frames (~200ms float32) ──► per-connection streaming transcribe
  live transcript UI            ◄──WS──── incremental text (partial + final)
```

## Components

### 1. `server.py`
- FastAPI app, single WebSocket endpoint `/ws`.
- Load model **once** at process startup: `model = mlx_audio.stt.load("mlx-community/nemotron-3.5-asr-streaming-0.6b-8bit")`. Abort startup with a clear log if load fails.
- Per WebSocket connection: receive binary audio frames (16kHz mono float32 PCM), feed into the transcription stream, send back JSON `{type: "partial"|"final", text: "..."}`.
- Serve `index.html` and the AudioWorklet JS as static files.

### 2. Streaming strategy (de-risked, two paths)
- **Primary — native cache-aware streaming:** if mlx-audio accepts live incremental audio for the Nemotron cache-aware model, feed each chunk and emit its incremental result. Lowest latency.
- **Fallback — rolling buffer:** if the API only accepts a complete/growing audio source, accumulate incoming PCM in a buffer and call `model.generate(buffer, stream=True)` on a growing/windowed buffer every ~500ms, emitting the latest text as a partial and committing on silence/stop.
- Implementation picks the primary if a streaming-feed API exists; otherwise the fallback. Both produce the same WS message contract.

### 3. `index.html` + `worklet.js` (polished UI)
- Mic capture via `getUserMedia({audio:true})`.
- `AudioWorklet` downsamples browser sample rate (typically 48kHz) to **16kHz mono float32**, posts frames (~200ms) to the main thread.
- WebSocket client sends frames as binary; receives JSON text messages.
- UI: styled page, record/stop button, **mic level meter**, **partial text** (muted) vs **final text** (solid) styling, **copy transcript** button, connection status indicator.

### 4. Setup (`setup.sh` + `README`)
- Create Python 3.11 venv.
- `brew install ffmpeg libsndfile` (audio deps).
- `pip install "git+https://github.com/Blaizzy/mlx-audio.git" fastapi "uvicorn[standard]"`.
- Run: `uvicorn server:app --host 127.0.0.1 --port 8000`, open `http://localhost:8000`.

## Data flow

mic → AudioWorklet (16kHz mono) → WS binary frame → server buffer/stream → mlx-audio transcribe → text → WS JSON → DOM (partial updates in place, final appended).

## Error handling

- **Mic permission denied:** browser catch → visible UI message, disable record.
- **WebSocket drop:** client auto-reconnect with backoff; UI status shows disconnected.
- **Model load failure:** server logs error and exits at startup (fail fast, not per request).
- **Bad/empty audio frame:** server skips frame, does not crash the connection.

## Testing

1. **Model smoke test:** run `python -m mlx_audio.stt.generate --model <8bit model> --audio sample.wav` — confirms MLX + model work on M4 before wiring the server.
2. **File-through-stream:** feed a `.wav` into the server's streaming path (no browser) — confirms WS contract + incremental output.
3. **Live mic:** open browser, speak, verify partial→final transcript updates in real time.

## OCR feature (added 2026-07-02)

Second on-device feature in the same app: image → text via `mlx-vlm` and
`sahilchachra/unlimited-ocr-8bit-mlx` (DeepSeek-OCR arch: SAM+CLIP encoder,
DeepSeek-V2 MoE decoder).

**Single-model residency (requirement):** only ONE model in memory at a time to
cut memory pressure. A `ModelManager` holds one slot; requesting a feature
unloads the other model (drop refs + `gc.collect()` + `mlx.core.clear_cache()`)
before loading the needed one. Load + inference run under one `asyncio.Lock`, so
a model swap never races an in-flight request. Loading is lazy — no model is
loaded at startup; the first mic use loads ASR, the first OCR use loads OCR.

- **Endpoint:** `POST /ocr` (multipart image) → `manager.run("ocr", …)` →
  `mlx_vlm.generate(prompt="<image>document parsing.", image=<tmp>, max_tokens=4096)`
  → `{ "text": ... }`. Temp file cleaned up after.
- **Frontend:** two tabs in one page — 🎙️ Speech (unchanged) and 📄 OCR
  (drag/drop, click-to-pick, or paste a screenshot; preview; Extract button;
  copy). A spinner covers the possible model swap.
- **Deps added:** `mlx-vlm`, `python-multipart`, `pillow` in `run.sh`;
  `download.sh` also pulls the OCR model to `models/unlimited-ocr-8bit-mlx`.
- **Tradeoff:** switching features reloads a model from disk (~seconds). Accepted
  as the cost of keeping only one model resident.

## Out of scope (YAGNI)

- No auth, no HTTPS/TLS (localhost only).
- No multi-user session management.
- No transcript persistence / database.
- No diarization or translation.

## Open implementation risk

Whether mlx-audio exposes a true incremental live-feed streaming API for the Nemotron cache-aware model (vs. file/growing-buffer only). The rolling-buffer fallback guarantees a working result either way; the primary path is a latency optimization to confirm during implementation.
