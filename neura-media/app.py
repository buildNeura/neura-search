"""
neura-media — the self-hosted FREE media tier for Search Brain uploads.

Bundles faster-whisper (ASR), ffmpeg (via faster-whisper's decoder), Tesseract (OCR) and a
small VLM (Florence-2 / Moondream2) for image captioning. Four routes:
  POST /transcribe  (audio/video)  -> {text, minutes}
  POST /ocr         (image)        -> {text}
  POST /caption     (image)        -> {text}
  POST /frames      (video)        -> {frames: [base64 jpeg], duration}   <- NO model, pure ffmpeg
Models lazy-load on first use and are cached. Every route degrades to empty text on error so the
search_brain caller can fall back to the paid path. CPU-only by default; set MEDIA_DEVICE=cuda if a
GPU is present.
"""
from __future__ import annotations

import base64
import io
import os
import shutil
import subprocess
import tempfile

from fastapi import FastAPI, File, Form, UploadFile
from loguru import logger

app = FastAPI(title="neura-media", version="1.0")

_WHISPER = None
_CAPTION = None  # (model, processor, kind)

WHISPER_SIZE = os.getenv("MEDIA_WHISPER_SIZE", "base")        # tiny|base|small|medium|large-v3
CAPTION_MODEL = os.getenv("MEDIA_CAPTION_MODEL", "microsoft/Florence-2-base")
DEVICE = os.getenv("MEDIA_DEVICE", "cpu")
COMPUTE = os.getenv("MEDIA_WHISPER_COMPUTE", "int8")


@app.get("/health")
async def health() -> dict:
    return {"ok": True, "whisper": WHISPER_SIZE, "caption": CAPTION_MODEL, "device": DEVICE}


def _whisper():
    global _WHISPER
    if _WHISPER is None:
        from faster_whisper import WhisperModel
        _WHISPER = WhisperModel(WHISPER_SIZE, device=DEVICE, compute_type=COMPUTE)
        logger.info(f"faster-whisper loaded: {WHISPER_SIZE} ({DEVICE}/{COMPUTE})")
    return _WHISPER


def _caption_model():
    global _CAPTION
    if _CAPTION is None:
        import torch
        from transformers import AutoModelForCausalLM, AutoProcessor
        model = AutoModelForCausalLM.from_pretrained(
            CAPTION_MODEL, trust_remote_code=True, torch_dtype=torch.float32).to(DEVICE).eval()
        proc = AutoProcessor.from_pretrained(CAPTION_MODEL, trust_remote_code=True)
        kind = "florence" if "florence" in CAPTION_MODEL.lower() else "generic"
        _CAPTION = (model, proc, kind)
        logger.info(f"caption model loaded: {CAPTION_MODEL} ({kind})")
    return _CAPTION


@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)) -> dict:
    """ASR an audio/video file → {text, minutes}. faster-whisper decodes most containers via ffmpeg."""
    data = await file.read()
    if not data:
        return {"text": "", "minutes": 0.0}
    suffix = os.path.splitext(file.filename or "media")[1] or ".bin"
    path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
            tf.write(data)
            path = tf.name
        segments, info = _whisper().transcribe(path, beam_size=1, vad_filter=True)
        text = " ".join(s.text.strip() for s in segments if s.text).strip()
        minutes = round(float(getattr(info, "duration", 0.0)) / 60.0, 3)
        return {"text": text, "minutes": minutes}
    except Exception as e:
        logger.warning(f"transcribe failed: {e}")
        return {"text": "", "minutes": 0.0}
    finally:
        if path and os.path.exists(path):
            try:
                os.unlink(path)
            except Exception:
                pass


def _probe_duration(path: str) -> float:
    """Video length in seconds via ffprobe; 0.0 if it can't be read."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            capture_output=True, text=True, timeout=30, check=False)
        return max(0.0, float((out.stdout or "0").strip() or 0))
    except Exception:
        return 0.0


@app.post("/frames")
async def frames(file: UploadFile = File(...), count: int = Form(4),
                 max_edge: int = Form(900)) -> dict:
    """Sample evenly-spaced keyframes from a video → {frames: [base64 jpeg], duration, count}.

    Deliberately model-free: this is ffmpeg and nothing else, so it costs CPU and no tokens.
    Vision models take stills, so a video becomes a handful of stills and whoever owns the
    model reads them. Empty list on any failure — the caller decides what that means.
    """
    data = await file.read()
    if not data:
        return {"frames": [], "duration": 0.0, "count": 0}
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        logger.warning("frames: ffmpeg/ffprobe not on PATH")
        return {"frames": [], "duration": 0.0, "count": 0}

    count = max(1, min(int(count or 4), 8))          # bounded: each frame is a vision call upstream
    max_edge = max(256, min(int(max_edge or 900), 1600))
    suffix = os.path.splitext(file.filename or "video")[1] or ".mp4"
    path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
            tf.write(data)
            path = tf.name
        duration = _probe_duration(path)
        # Skip the first/last 8% — titles and fades carry no information about the subject.
        if duration > 0:
            span = duration * 0.84
            stamps = [duration * 0.08 + span * (i + 0.5) / count for i in range(count)]
        else:
            stamps = [0.0]                            # unknown length → just take the opening frame

        out: list[str] = []
        for ts in stamps:
            try:
                # -ss BEFORE -i = keyframe seek (fast). scale keeps aspect, bounds the long edge.
                proc = subprocess.run(
                    ["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{ts:.3f}", "-i", path,
                     "-frames:v", "1",
                     "-vf", f"scale='if(gt(iw,ih),min({max_edge},iw),-2)':"
                            f"'if(gt(iw,ih),-2,min({max_edge},ih))'",
                     "-f", "image2", "-c:v", "mjpeg", "-q:v", "4", "pipe:1"],
                    capture_output=True, timeout=60, check=False)
                if proc.returncode == 0 and proc.stdout:
                    out.append(base64.b64encode(proc.stdout).decode())
            except Exception as e:
                logger.warning(f"frames: sample at {ts:.2f}s failed: {e}")
        return {"frames": out, "duration": round(duration, 3), "count": len(out)}
    except Exception as e:
        logger.warning(f"frames failed: {e}")
        return {"frames": [], "duration": 0.0, "count": 0}
    finally:
        if path and os.path.exists(path):
            try:
                os.unlink(path)
            except Exception:
                pass


@app.post("/ocr")
async def ocr(file: UploadFile = File(...)) -> dict:
    """Tesseract OCR an image → {text} (printed/embedded text only)."""
    data = await file.read()
    if not data:
        return {"text": ""}
    try:
        import pytesseract
        from PIL import Image
        img = Image.open(io.BytesIO(data)).convert("RGB")
        return {"text": (pytesseract.image_to_string(img) or "").strip()}
    except Exception as e:
        logger.warning(f"ocr failed: {e}")
        return {"text": ""}


@app.post("/caption")
async def caption(file: UploadFile = File(...)) -> dict:
    """Caption + describe an image with a small VLM (Florence-2/Moondream2) → {text}."""
    data = await file.read()
    if not data:
        return {"text": ""}
    try:
        from PIL import Image
        img = Image.open(io.BytesIO(data)).convert("RGB")
        model, proc, kind = _caption_model()
        if kind == "florence":
            task = "<MORE_DETAILED_CAPTION>"
            inputs = proc(text=task, images=img, return_tensors="pt").to(DEVICE)
            ids = model.generate(input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"],
                                 max_new_tokens=256, num_beams=3, do_sample=False)
            out = proc.batch_decode(ids, skip_special_tokens=False)[0]
            parsed = proc.post_process_generation(out, task=task, image_size=(img.width, img.height))
            return {"text": (parsed.get(task) or "").strip() if isinstance(parsed, dict) else str(parsed).strip()}
        # generic caption model (e.g. Moondream2 exposes .caption / .answer_question)
        if hasattr(model, "caption"):
            enc = model.encode_image(img)
            return {"text": (model.caption(enc)["caption"] if isinstance(model.caption(enc), dict)
                             else model.caption(enc)).strip()}
        return {"text": ""}
    except Exception as e:
        logger.warning(f"caption failed: {e}")
        return {"text": ""}
