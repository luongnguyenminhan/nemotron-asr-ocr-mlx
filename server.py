"""On-device multimodal server for Apple Silicon (MLX).

Two features, ONE model resident at a time to keep memory low:
- Speech  : streaming ASR  via mlx-audio (nemotron-3.5-asr-streaming-0.6b-8bit)
- OCR     : image -> text  via mlx-vlm   (unlimited-ocr-8bit-mlx)

A ModelManager holds a single slot; requesting a feature unloads the other
model (frees unified memory) before loading the one needed. All load + inference
runs under one lock, so swaps never race a request.
"""
import asyncio
import gc
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from fastapi import FastAPI, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

HERE = Path(__file__).parent
STATIC = HERE / "static"
SR = 16000                     # target sample rate (browser resamples to this)
RETRANSCRIBE_EVERY = SR // 2   # emit a partial roughly every 0.5s of new audio


def _resolve(env_key: str, repo_id: str, local_name: str) -> str:
    """Prefer ./models/<local_name> if present, else the HF repo id. Env overrides."""
    override = os.environ.get(env_key)
    if override:
        return override
    local = HERE / "models" / local_name
    return str(local) if local.is_dir() else repo_id


ASR_MODEL = _resolve("ASR_MODEL", "mlx-community/nemotron-3.5-asr-streaming-0.6b-8bit",
                     "nemotron-3.5-asr-streaming-0.6b-8bit")
OCR_MODEL = _resolve("OCR_MODEL", "sahilchachra/unlimited-ocr-8bit-mlx",
                     "unlimited-ocr-8bit-mlx")


def _free_mlx():
    gc.collect()
    try:
        import mlx.core as mx
        mx.clear_cache()
    except Exception:
        pass


class ModelManager:
    """Single-slot loader. At most one model (ASR or OCR) in memory."""

    def __init__(self):
        self.kind = None      # "asr" | "ocr" | None
        self.obj = None       # asr: model ; ocr: (model, processor)
        self.lock = asyncio.Lock()

    def _load(self, kind):
        if kind == "asr":
            from mlx_audio.stt import load as load_asr
            print(f"[model] loading ASR: {ASR_MODEL}", flush=True)
            return load_asr(ASR_MODEL)
        from mlx_vlm import load as load_vlm
        print(f"[model] loading OCR: {OCR_MODEL}", flush=True)
        return load_vlm(OCR_MODEL)

    async def run(self, kind, fn):
        """Ensure `kind` is the loaded model (unloading the other), then run fn(obj)."""
        async with self.lock:
            if self.kind != kind:
                if self.obj is not None:
                    print(f"[model] unloading {self.kind}", flush=True)
                    self.obj = None
                    self.kind = None
                    _free_mlx()
                loop = asyncio.get_event_loop()
                self.obj = await loop.run_in_executor(None, self._load, kind)
                self.kind = kind
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, fn, self.obj)


app = FastAPI()
manager = ModelManager()


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")


# ---------------------------------------------------------------- Speech (ASR)
def _transcribe(model, buf: np.ndarray) -> str:
    if buf.size == 0:
        return ""
    try:
        result = model.generate(buf)
        return getattr(result, "text", str(result)).strip()
    except Exception as e:  # noqa: BLE001 - never kill the socket on a bad chunk
        print("[asr] transcribe error:", e, flush=True)
        return ""


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    buf = np.zeros(0, dtype=np.float32)
    last_len = 0
    try:
        while True:
            msg = await sock.receive()
            if msg["type"] == "websocket.disconnect":
                break

            data = msg.get("bytes")
            if data:
                chunk = np.frombuffer(data, dtype=np.float32)
                buf = np.concatenate([buf, chunk])
                if len(buf) - last_len >= RETRANSCRIBE_EVERY:
                    last_len = len(buf)
                    text = await manager.run("asr", lambda m, b=buf: _transcribe(m, b))
                    await sock.send_text(json.dumps({"type": "partial", "text": text}))
                continue

            text_msg = msg.get("text")
            if text_msg:
                ctrl = json.loads(text_msg)
                if ctrl.get("cmd") == "stop":
                    text = await manager.run("asr", lambda m, b=buf: _transcribe(m, b))
                    await sock.send_text(json.dumps({"type": "final", "text": text}))
                    buf = np.zeros(0, dtype=np.float32)
                    last_len = 0
    except WebSocketDisconnect:
        pass


# ------------------------------------------------------------------------ OCR
def _ocr(model_and_proc, image_path: str) -> str:
    from mlx_vlm import generate
    model, processor = model_and_proc
    result = generate(
        model, processor,
        prompt="<image>document parsing.",
        image=image_path,
        max_tokens=4096,
        verbose=False,
    )
    return getattr(result, "text", str(result)).strip()


@app.post("/ocr")
async def ocr(image: UploadFile):
    suffix = Path(image.filename or "img.png").suffix or ".png"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        tmp.write(await image.read())
        tmp.close()
        text = await manager.run("ocr", lambda mp, p=tmp.name: _ocr(mp, p))
        return JSONResponse({"text": text})
    except Exception as e:  # noqa: BLE001
        print("[ocr] error:", e, flush=True)
        return JSONResponse({"error": str(e)}, status_code=500)
    finally:
        os.unlink(tmp.name)
