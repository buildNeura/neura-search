"""
Pluggable multimodal extractors for the crawler.

The crawler routes a discovered URL here when it's an image / audio / video instead of an
HTML page. Each handler turns the media into TEXT (a description / transcript) that flows
through the same Q&A extraction + indexing + cost-audit path as web pages. Raw media is
archived in MinIO (the raw layer) the same way raw pages are.

Design: a registry keyed by modality. Adding a real handler = implement one async function
and register it. Detection is by file extension (cheap); content-type sniffing can be added.

STATUS: detection + dispatch are live and the extractors are IMPLEMENTED — image
(vision-caption + OCR via a vision model), audio (STT/Whisper), video (best-effort STT on
the audio track). Each turns media into search-indexable text that flows through the same
Q&A extraction + indexing + cost-audit path as web pages. Models are admin-configurable via
the sb_settings "media" key; the whole modality (or any single handler) can be disabled
there, in which case the handler returns empty text and the crawler simply skips that URL
(no cost, no broken nodes). Video keyframe vision is deferred (needs ffmpeg in the image).

Speech to text uses the operator's own model when STT_URL is set (clients/speech.py, any
OpenAI-compatible server), and nothing else: a failure there is not sent on to another provider.
Media on the web is fetched by our own bot first (crawl_policy), and only the bytes go to a model.
"""
from __future__ import annotations

from typing import Awaitable, Callable, Optional

from loguru import logger

import billing as billing_mod
from clients import llm_provider
from clients import neura_media
from clients import speech
from config import get_settings

_EXT = {
    "image": (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tiff"),
    "audio": (".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac"),
    "video": (".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"),
}

# Admin-configurable in sb_settings("media"). Cheap, capable defaults on DeepInfra.
_MEDIA_DEFAULTS = {
    "enabled": True,            # master switch for all multimodal ingestion
    "image": True,
    "audio": True,
    "video": True,
    "vision_provider": "deepinfra",                     # deepinfra | atlascloud (both have vision models)
    "vision_model": "Qwen/Qwen3-VL-30B-A3B-Instruct",  # vision-caption + OCR (live catalog)
    "stt_provider": "deepinfra",                        # only DeepInfra has a Whisper/STT model
    "stt_model": "openai/whisper-large-v3",             # speech-to-text (live DeepInfra catalog)
    # Media tier engine: "auto" routes free seats → self-hosted neura-media, paid seats → DeepInfra;
    # "free" forces self-hosted everywhere; "paid" forces DeepInfra everywhere.
    "engine": "auto",
}


def _free_engine(cfg: dict, prefer_free: bool) -> bool:
    """Should this call use the self-hosted neura-media service rather than the paid API?"""
    mode = (cfg.get("engine") or "auto").lower()
    if mode == "free":
        return neura_media.available()
    if mode == "paid":
        return False
    return prefer_free and neura_media.available()   # auto

# Each handler returns (text, title, usage, media_model, media_provider) — the model fields record
# WHICH vision/STT model perceived the raw media so the resulting nodes can be labelled with it.
# usage = {"input","output","calls"} so media LLM/STT cost folds into the same audit.
Handler = Callable[[str, object], Awaitable[tuple[str, str, dict, Optional[str], Optional[str]]]]


_MIME = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
    ".webp": "image/webp", ".bmp": "image/bmp", ".tiff": "image/tiff",
}


def detect(url: str) -> Optional[str]:
    """Return 'image'|'audio'|'video' for a media URL/filename, else None (treat as text/web)."""
    u = (url or "").split("?")[0].lower()
    for modality, exts in _EXT.items():
        if u.endswith(exts):
            return modality
    return None


def _mime_for(name: str) -> str:
    n = (name or "").split("?")[0].lower()
    for ext, mime in _MIME.items():
        if n.endswith(ext):
            return mime
    return "image/png"


async def _cfg() -> dict:
    c = await billing_mod.get_setting("media", {})
    return {**_MEDIA_DEFAULTS, **(c or {})}


def _name(url: str) -> str:
    return (url or "").split("?")[0].rsplit("/", 1)[-1] or "media"


def _vision_plan(cfg: dict, base):
    return billing_mod.media_plan(cfg.get("vision_provider"), cfg.get("vision_model"), base)


def _stt_plan(cfg: dict, base):
    return billing_mod.media_plan(cfg.get("stt_provider"), cfg.get("stt_model"), base)


async def _image(url: str, plan) -> tuple[str, str, dict, Optional[str], Optional[str]]:
    """Vision-caption + OCR an image into descriptive, indexable text."""
    cfg = await _cfg()
    if not (cfg.get("enabled") and cfg.get("image")):
        return "", "", {}, None, None
    data = await speech.fetch(url, llm_provider._IMG_MAX_BYTES)       # our bot reads it, not the model's
    if not data:
        return "", "", {}, None, None
    text, usage = await llm_provider.describe_image(image_bytes=data, mime=_mime_for(url),
                                                    plan=_vision_plan(cfg, plan))
    if not text or not text.strip():
        return "", "", {}, None, None
    return text, f"Image: {_name(url)}", {
        "input": int(usage.get("input", 0)), "output": int(usage.get("output", 0)), "calls": 1
    }, cfg.get("vision_model"), cfg.get("vision_provider")


def _stt_cap() -> int:
    return speech.max_bytes() if speech.configured() else llm_provider._STT_MAX_BYTES


async def _speech(modality: str, name: str, data: bytes, cfg: dict, plan,
                  prefer_free: bool = False) -> tuple[str, str, dict, Optional[str], Optional[str]]:
    """Audio or video bytes → transcript, by the first speech-to-text the install has: the
    operator's STT_URL; else the bundled media service; else the provider in the media settings."""
    label = "Audio" if modality == "audio" else "Video"
    if speech.configured():
        text = await speech.transcribe(data, name)
        if not text:
            return "", "", {}, None, None
        return text, f"{label}: {name}", {"input": 0, "output": 0, "calls": 1}, \
            get_settings().stt_model, speech.where()
    if _free_engine(cfg, True):                    # the bundled service, when it runs
        try:
            text, usage = await neura_media.transcribe(data, name)
            if text:
                return text, f"{label}: {name}", {"minutes": float(usage.get("minutes") or 0.0), "calls": 1}, \
                    "faster-whisper", "neura-media"
        except Exception as e:
            logger.warning(f"media: bundled transcription failed for {name}: {e}")
    text, usage = await llm_provider.transcribe_media(media_bytes=data, filename=name,
                                                      plan=_stt_plan(cfg, plan))
    if not text or not text.strip():
        return "", "", {}, None, None
    return text, f"{label}: {name}", {"input": 0, "output": 0, "calls": int(usage.get("calls", 1)),
                                      "minutes": float(usage.get("minutes") or 0.0)}, \
        cfg.get("stt_model"), cfg.get("stt_provider")


async def _audio(url: str, plan) -> tuple[str, str, dict, Optional[str], Optional[str]]:
    """Fetch (politely) + speech to text → transcript text."""
    cfg = await _cfg()
    if not (cfg.get("enabled") and cfg.get("audio")):
        return "", "", {}, None, None
    data = await speech.fetch(url, _stt_cap())
    if not data:
        return "", "", {}, None, None
    return await _speech("audio", _name(url), data, cfg, plan)


async def _video(url: str, plan) -> tuple[str, str, dict, Optional[str], Optional[str]]:
    """Best-effort: transcribe the video's audio track (most STT servers accept mp4/webm
    containers). Keyframe vision is deferred — it needs ffmpeg to sample frames."""
    cfg = await _cfg()
    if not (cfg.get("enabled") and cfg.get("video")):
        return "", "", {}, None, None
    data = await speech.fetch(url, _stt_cap())
    if not data:
        return "", "", {}, None, None
    out = await _speech("video", _name(url), data, cfg, plan)
    if not out[0]:
        logger.info(f"media: no speech found in {url}; skipping")
    return out


_HANDLERS: dict[str, Handler] = {"image": _image, "audio": _audio, "video": _video}


async def extract(modality: str, url: str, plan) -> tuple[str, str, dict, Optional[str], Optional[str]]:
    """Dispatch to the modality handler → (text, title, usage, media_model, media_provider).
    Empty text → caller skips."""
    h = _HANDLERS.get(modality)
    if not h:
        return "", "", {}, None, None
    try:
        return await h(url, plan)
    except Exception as e:
        logger.warning(f"media extract ({modality}) failed for {url}: {e}")
        return "", "", {}, None, None


async def _free_extract_bytes(modality: str, name: str, data: bytes,
                              cfg: dict) -> tuple[str, str, dict, Optional[str], Optional[str]]:
    """FREE tier: self-hosted neura-media. Images = Tesseract OCR + Florence-2 caption (so text-less
    images still index); audio/video = faster-whisper. Returns transcript minutes in usage for metering."""
    if modality == "image":
        ocr_text, _ = await neura_media.ocr(data, name, _mime_for(name))
        cap_text, _ = await neura_media.caption(data, name, _mime_for(name))
        parts = [p for p in (cap_text, (("Text in image: " + ocr_text) if ocr_text else "")) if p]
        text = "\n\n".join(parts).strip()
        if text:
            return text, f"Image: {name}", {"calls": 1}, "florence-2+tesseract", "neura-media"
    elif modality in ("audio", "video"):
        text, usage = await neura_media.transcribe(data, name)
        if text:
            label = "Audio" if modality == "audio" else "Video"
            return text, f"{label}: {name}", {"minutes": float(usage.get("minutes") or 0.0), "calls": 1}, \
                "faster-whisper", "neura-media"
    return "", "", {}, None, None


async def extract_bytes(modality: str, filename: str, data: bytes, plan,
                        prefer_free: bool = False) -> tuple[str, str, dict, Optional[str], Optional[str]]:
    """Upload path: turn an uploaded image/audio/video file (raw bytes) into indexable text.
    Mirrors extract() but works on bytes (no URL to fetch). `prefer_free` (non-premium seat) routes to
    the self-hosted neura-media service when available; premium seats use the DeepInfra Whisper/Qwen-VL
    path. Returns the media model used so nodes can be labelled with it. Empty text → caller skips."""
    cfg = await _cfg()
    if not cfg.get("enabled") or not data:
        return "", "", {}, None, None
    name = filename or "media"
    if not cfg.get(modality, True):
        return "", "", {}, None, None
    if modality in ("audio", "video"):
        try:
            return await _speech(modality, name, data, cfg, plan, prefer_free)
        except Exception as e:
            logger.warning(f"media extract_bytes ({modality}) failed for {name}: {e}")
            return "", "", {}, None, None
    # FREE engine first when chosen; if it yields nothing (service down/blank) fall through to paid.
    if _free_engine(cfg, prefer_free):
        try:
            out = await _free_extract_bytes(modality, name, data, cfg)
            if out[0]:
                return out
        except Exception as e:
            logger.warning(f"media free extract_bytes ({modality}) failed for {name}: {e}")
    try:
        if modality == "image":
            text, usage = await llm_provider.describe_image(
                image_bytes=data, mime=_mime_for(name), plan=_vision_plan(cfg, plan))
            if text and text.strip():
                return text, f"Image: {name}", {
                    "input": int(usage.get("input", 0)), "output": int(usage.get("output", 0)), "calls": 1
                }, cfg.get("vision_model"), cfg.get("vision_provider")
        elif modality in ("audio", "video"):
            text, usage = await llm_provider.transcribe_media(
                media_bytes=data, filename=name, plan=_stt_plan(cfg, plan))
            if text and text.strip():
                label = "Audio" if modality == "audio" else "Video"
                return text, f"{label}: {name}", {"input": 0, "output": 0, "calls": int(usage.get("calls", 1)),
                                                  "minutes": float(usage.get("minutes") or 0.0)}, \
                    cfg.get("stt_model"), cfg.get("stt_provider")
    except Exception as e:
        logger.warning(f"media extract_bytes ({modality}) failed for {name}: {e}")
    return "", "", {}, None, None
