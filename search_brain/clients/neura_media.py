"""
Client for the self-hosted `neura-media` service (the FREE media tier).

The service bundles faster-whisper (ASR) + ffmpeg + Tesseract (OCR) + Florence-2/Moondream2
(image caption) and exposes three small routes: POST /transcribe, /ocr, /caption. We call it
for free-tier uploads so transcription/OCR/captioning cost only CPU time. If the service is
unset or unreachable, every call returns ("", {}) and the caller falls back to the paid path —
so this is always safe to ship before the container exists.
"""
from __future__ import annotations

from typing import Optional

import httpx
from loguru import logger

from config import get_settings

settings = get_settings()
_TIMEOUT = 600.0   # CPU transcription of long media is slow; generous ceiling


def available() -> bool:
    return bool((settings.neura_media_url or "").strip())


async def _post_file(route: str, data: bytes, filename: str, content_type: str) -> Optional[dict]:
    if not available() or not data:
        return None
    url = settings.neura_media_url.rstrip("/") + route
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            r = await client.post(url, files={"file": (filename or "media", data, content_type)})
            if r.status_code != 200:
                logger.warning(f"neura_media {route} -> HTTP {r.status_code}")
                return None
            return r.json()
    except Exception as e:
        logger.warning(f"neura_media {route} unreachable ({url}): {e}")
        return None


async def transcribe(data: bytes, filename: str, content_type: str = "application/octet-stream") -> tuple[str, dict]:
    """ASR an audio/video file → (transcript, usage{minutes,calls})."""
    j = await _post_file("/transcribe", data, filename, content_type)
    if not j:
        return "", {}
    return (j.get("text") or "").strip(), {"minutes": float(j.get("minutes") or 0.0), "calls": 1}


async def ocr(data: bytes, filename: str, content_type: str = "image/png") -> tuple[str, dict]:
    """Tesseract OCR an image → (text, usage)."""
    j = await _post_file("/ocr", data, filename, content_type)
    if not j:
        return "", {}
    return (j.get("text") or "").strip(), {"calls": 1}


async def frames(data: bytes, filename: str, count: int = 4,
                 max_edge: int = 900) -> tuple[list[bytes], float]:
    """Sample keyframes from a video → ([jpeg bytes], duration_seconds). ffmpeg only — no model,
    no tokens. Returns ([], 0.0) when the service is unset/unreachable, so the caller can say so
    honestly rather than silently degrade."""
    import base64
    if not available() or not data:
        return [], 0.0
    url = settings.neura_media_url.rstrip("/") + "/frames"
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            r = await client.post(
                url,
                files={"file": (filename or "video", data, "application/octet-stream")},
                data={"count": str(int(count)), "max_edge": str(int(max_edge))})
            if r.status_code != 200:
                logger.warning(f"neura_media /frames -> HTTP {r.status_code}")
                return [], 0.0
            j = r.json()
            out = []
            for b64 in (j.get("frames") or []):
                try:
                    out.append(base64.b64decode(b64))
                except Exception:
                    continue
            return out, float(j.get("duration") or 0.0)
    except Exception as e:
        logger.warning(f"neura_media /frames unreachable ({url}): {e}")
        return [], 0.0


async def caption(data: bytes, filename: str, content_type: str = "image/png") -> tuple[str, dict]:
    """Florence-2/Moondream2 caption + tags for an image → (text, usage). Combined with OCR upstream."""
    j = await _post_file("/caption", data, filename, content_type)
    if not j:
        return "", {}
    return (j.get("text") or "").strip(), {"calls": 1}
