"""
Speech to text, with the operator's choice of model, like the embedding model and the reranker
(docs/models.md). Any server speaking the OpenAI audio API (POST /audio/transcriptions):

    STT_URL=https://api.openai.com/v1      STT_MODEL=whisper-1         STT_API_KEY=sk-...
    STT_URL=http://stt:8000/v1             STT_MODEL=Systran/faster-whisper-large-v3

Media found on the web is fetched by this install's own bot first (crawl_policy: robots.txt, the
site's pace, public addresses only), and only the bytes go to the model. The model's provider
never fetches other people's sites for us.
"""
from __future__ import annotations

import mimetypes
from typing import Optional
from urllib.parse import urlsplit

import httpx
from loguru import logger

import crawl_policy
from config import get_settings

TIMEOUT_S = 300.0


def configured() -> bool:
    return bool((get_settings().stt_url or "").strip())


def max_bytes() -> int:
    return max(1, int(get_settings().stt_max_mb)) * 1024 * 1024


def where() -> Optional[str]:
    """The model server's host, to label what made a transcript."""
    try:
        return urlsplit(get_settings().stt_url).hostname
    except ValueError:
        return None


async def fetch(url: str, cap: int) -> Optional[bytes]:
    """A media file from the web, read the polite way; None when it may not be fetched, is not
    there, or is larger than `cap`."""
    try:
        r = await crawl_policy.fetch(url, timeout=120.0, max_bytes=cap + 1, max_wait=30.0)
    except crawl_policy.Refused as e:
        logger.info(f"media: not fetching {url}: {e}")
        return None
    except Exception as e:
        logger.warning(f"media: could not fetch {url}: {type(e).__name__}")
        return None
    if r.status != 200 or not r.content:
        return None
    if len(r.content) > cap:
        logger.info(f"media: {url} is larger than {cap // (1024 * 1024)} MB; skipped")
        return None
    return r.content


async def transcribe(data: bytes, filename: str) -> str:
    """The transcript from the operator's STT_URL, or '' when none is set or it fails."""
    s = get_settings()
    if not configured() or not data:
        return ""
    if len(data) > max_bytes():
        logger.info(f"stt: {filename} is larger than STT_MAX_MB; skipped")
        return ""
    url = s.stt_url.rstrip("/") + "/audio/transcriptions"
    mime = mimetypes.guess_type(filename or "")[0] or "application/octet-stream"
    headers = {"Authorization": f"Bearer {s.stt_api_key}"} if s.stt_api_key else {}
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
            r = await client.post(url, headers=headers,
                                  data={"model": s.stt_model, "response_format": "json"},
                                  files={"file": (filename or "media", data, mime)})
            r.raise_for_status()
            body = r.json()
    except Exception as e:
        logger.warning(f"stt: the speech-to-text server did not answer ({type(e).__name__})")
        return ""
    return str((body or {}).get("text") or "").strip()
