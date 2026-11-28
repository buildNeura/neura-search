"""
Model-agnostic LLM provider. Now **plan-aware** (M-C): callers pass an LlmPlan
(billing.resolve_llm_access) to route a request to the tenant's paid model
(DeepSeek-V4-pro via DeepInfra → AtlasCloud failover) or the user's BYOM provider.
Without a plan it falls back to env defaults (internal/test use).

generate_json returns (json_obj | None, usage) where usage = {"input","output","total"}
so callers can meter against the tenant's monthly token pool.
"""
from __future__ import annotations

import json
from typing import Any, Optional

from loguru import logger

from config import get_settings

settings = get_settings()

_anthropic = None

_ENV_PROVIDER_BASE = {
    "deepinfra":  "https://api.deepinfra.com/v1/openai",
    "atlascloud": "https://api.atlascloud.ai/v1",
}


def _extract_json(text: str) -> dict[str, Any]:
    """Tolerant JSON extraction: strip fences, take the outermost object."""
    t = (text or "").strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.lstrip().lower().startswith("json"):
            t = t.lstrip()[4:]
    start, end = t.find("{"), t.rfind("}")
    if start != -1 and end != -1 and end > start:
        t = t[start:end + 1]
    return json.loads(t)


def _usage(inp: int, out: int) -> dict[str, int]:
    return {"input": int(inp or 0), "output": int(out or 0), "total": int(inp or 0) + int(out or 0)}


async def _anthropic_call(system: str, user: str, max_tokens: int, model: str, api_key: str) -> tuple[dict, dict]:
    global _anthropic
    from anthropic import AsyncAnthropic
    client = _anthropic or AsyncAnthropic(api_key=api_key or settings.anthropic_api_key, timeout=120.0)
    resp = await client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": user}],
    )
    text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
    u = getattr(resp, "usage", None)
    return _extract_json(text), _usage(getattr(u, "input_tokens", 0), getattr(u, "output_tokens", 0))


async def _openai_call(system: str, user: str, max_tokens: int, model: str, api_key: str, base_url: str,
                       response_schema: Optional[dict[str, Any]] = None) -> tuple[dict, dict]:
    from openai import AsyncOpenAI
    # 120s: long extraction generations (≤3k tokens) on cheaper models (DeepSeek V4 Flash) routinely
    # take 30-60s — the old 60s timeout caused spurious failovers + retry storms.
    client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=120.0)
    kwargs: dict[str, Any] = dict(
        model=model, max_tokens=max_tokens,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    # Constrained decoding ladder: json_schema (strongest — guarantees valid shape, ~50% faster decode)
    # → json_object → plain. Each provider/model supports a different rung, so fall back gracefully.
    formats: list = []
    if response_schema:
        formats.append({"type": "json_schema",
                        "json_schema": {"name": "extraction", "schema": response_schema, "strict": True}})
    formats.append({"type": "json_object"})
    formats.append(None)
    resp = None
    for fmt in formats:
        try:
            resp = (await client.chat.completions.create(response_format=fmt, **kwargs) if fmt
                    else await client.chat.completions.create(**kwargs))
            break
        except Exception:
            continue
    if resp is None:
        raise RuntimeError("openai call failed for all response_format rungs")
    u = getattr(resp, "usage", None)
    return (_extract_json(resp.choices[0].message.content),
            _usage(getattr(u, "prompt_tokens", 0), getattr(u, "completion_tokens", 0)))


def _attempts(plan) -> list[tuple]:
    """Ordered (provider, base_url, api_key, model) attempts."""
    if plan is not None:
        if getattr(plan, "failover", None):           # paid: full provider chain
            return list(plan.failover)
        return [(plan.provider, plan.base_url, plan.api_key, plan.model)]  # byom: single
    # env default (no plan) — internal/test
    prov = (settings.sb_gen_provider or "").lower() or next(
        (p for p, k in (("deepinfra", settings.deepinfra_api_key), ("atlascloud", settings.atlascloud_api_key),
                        ("anthropic", settings.anthropic_api_key)) if k), "deepinfra")
    if prov == "anthropic":
        return [("anthropic", "", settings.anthropic_api_key, settings.gen_model_for(prov))]
    key = settings.atlascloud_api_key if prov == "atlascloud" else settings.deepinfra_api_key
    return [(prov, _ENV_PROVIDER_BASE.get(prov, ""), key, settings.gen_model_for(prov))]


async def generate_json(system: str, user: str, max_tokens: int = 1024, plan=None,
                        response_schema: Optional[dict[str, Any]] = None) -> tuple[Optional[dict[str, Any]], dict[str, int]]:
    """Generate JSON via the planned provider(s) with failover. Returns (obj|None, usage).
    `response_schema` (a JSON Schema) enables constrained decoding on OpenAI-compatible providers
    (DeepInfra/AtlasCloud) — guarantees a valid shape and decodes faster; ignored by Anthropic."""
    last_err = None
    for (prov, base, key, model) in _attempts(plan):
        try:
            if prov == "anthropic":
                return await _anthropic_call(system, user, max_tokens, model, key)
            return await _openai_call(system, user, max_tokens, model, key, base, response_schema=response_schema)
        except Exception as e:
            last_err = e
            logger.warning(f"llm provider '{prov}' ({model}) failed: {e}; trying next")
    logger.error(f"generate_json: all providers failed ({last_err})")
    return None, {}


async def warm_ping(plan, max_tokens: int = 1) -> dict[str, Any]:
    """Fire a minimal completion at the plan's PRIMARY (provider, model) to keep its serverless
    route resident — defeats DeepInfra-style scale-from-zero cold starts. Pings only the primary
    (what a real request hits first); a few tokens per call, so ~free. Returns {ok, provider,
    model, ms, input_tokens, output_tokens, error} so the caller can cost-audit it. Never raises."""
    import time
    attempts = _attempts(plan)
    if not attempts:
        return {"ok": False, "error": "no provider in plan"}
    prov, base, key, model = attempts[0]
    t0 = time.monotonic()
    try:
        if prov == "anthropic":
            from anthropic import AsyncAnthropic
            client = _anthropic or AsyncAnthropic(api_key=key or settings.anthropic_api_key, timeout=120.0)
            resp = await client.messages.create(model=model, max_tokens=max_tokens,
                                                messages=[{"role": "user", "content": "ping"}])
            u = getattr(resp, "usage", None)
            inp, out = int(getattr(u, "input_tokens", 0) or 0), int(getattr(u, "output_tokens", 0) or 0)
        else:
            from openai import AsyncOpenAI
            client = AsyncOpenAI(api_key=key, base_url=base, timeout=120.0)
            resp = await client.chat.completions.create(model=model, max_tokens=max_tokens,
                                                        messages=[{"role": "user", "content": "ping"}])
            u = getattr(resp, "usage", None)
            inp, out = int(getattr(u, "prompt_tokens", 0) or 0), int(getattr(u, "completion_tokens", 0) or 0)
        return {"ok": True, "provider": prov, "model": model, "ms": int((time.monotonic() - t0) * 1000),
                "input_tokens": inp, "output_tokens": out}
    except Exception as e:
        return {"ok": False, "provider": prov, "model": model,
                "ms": int((time.monotonic() - t0) * 1000), "error": str(e),
                "input_tokens": 0, "output_tokens": 0}


# ── Token streaming (chat) ─────────────────────────────────────────────────────
# generate_stream yields {"type":"token","text":...} per chunk then {"type":"usage",...}
# (or {"type":"error",...}). Multi-turn: `messages` is a list of {role, content}.

async def _openai_stream(system, messages, max_tokens, model, api_key, base_url):
    from openai import AsyncOpenAI
    client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=120.0)
    msgs = [{"role": "system", "content": system}] + list(messages)
    stream = await client.chat.completions.create(
        model=model, max_tokens=max_tokens, messages=msgs,
        stream=True, stream_options={"include_usage": True})
    usage = None
    async for chunk in stream:
        if getattr(chunk, "choices", None):
            delta = chunk.choices[0].delta
            t = getattr(delta, "content", None)
            if t:
                yield ("token", t)
        if getattr(chunk, "usage", None):
            u = chunk.usage
            usage = _usage(getattr(u, "prompt_tokens", 0), getattr(u, "completion_tokens", 0))
    yield ("usage", usage or _usage(0, 0))


async def _anthropic_stream(system, messages, max_tokens, model, api_key):
    from anthropic import AsyncAnthropic
    client = AsyncAnthropic(api_key=api_key or settings.anthropic_api_key, timeout=120.0)
    inp = out = 0
    async with client.messages.stream(
            model=model, max_tokens=max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=list(messages)) as stream:
        async for text in stream.text_stream:
            if text:
                yield ("token", text)
        final = await stream.get_final_message()
        u = getattr(final, "usage", None)
        inp, out = getattr(u, "input_tokens", 0), getattr(u, "output_tokens", 0)
    yield ("usage", _usage(inp, out))


async def generate_stream(system: str, messages: list[dict], max_tokens: int = 1024, plan=None):
    """Stream a chat completion token-by-token via the planned provider(s).
    Yields {"type":"token","text"} chunks, then {"type":"usage",...}; {"type":"error"} on failure.
    Failover only happens BEFORE the first token (can't cleanly restart mid-stream)."""
    last_err = None
    for (prov, base, key, model) in _attempts(plan):
        started = False
        try:
            gen = (_anthropic_stream(system, messages, max_tokens, model, key) if prov == "anthropic"
                   else _openai_stream(system, messages, max_tokens, model, key, base))
            async for kind, val in gen:
                if kind == "token":
                    started = True
                    yield {"type": "token", "text": val}
                else:
                    yield {"type": "usage", **(val or {})}
            return
        except Exception as e:
            last_err = e
            logger.warning(f"stream provider '{prov}' ({model}) failed: {e}; trying next")
            if started:                       # partial output already sent — don't restart on another model
                yield {"type": "error", "text": str(e)}
                return
    logger.error(f"generate_stream: all providers failed ({last_err})")
    yield {"type": "error", "text": "All providers failed"}


# ── Multimodal helpers (crawler media handlers) ────────────────────────────────
# Vision + speech-to-text reuse the plan's provider routing (base_url/api_key/failover
# chain) but with a media-capable MODEL override, since the text extraction model
# (e.g. DeepSeek-V4-pro) can't see images or hear audio. Anthropic attempts are skipped
# here — media goes through the OpenAI-compatible providers (DeepInfra/AtlasCloud).

async def _openai_vision_call(system: str, prompt: str, image_url: str, max_tokens: int,
                              model: str, api_key: str, base_url: str) -> tuple[str, dict]:
    from openai import AsyncOpenAI
    client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=90.0)
    resp = await client.chat.completions.create(
        model=model, max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": image_url}},
            ]},
        ],
    )
    u = getattr(resp, "usage", None)
    return ((resp.choices[0].message.content or ""),
            _usage(getattr(u, "prompt_tokens", 0), getattr(u, "completion_tokens", 0)))


_STT_MAX_BYTES = 25 * 1024 * 1024   # Whisper endpoints cap uploads ~25MB; skip larger media
_IMG_MAX_BYTES = 20 * 1024 * 1024


def _data_url(data: bytes, mime: str) -> str:
    import base64
    return f"data:{mime or 'image/png'};base64,{base64.b64encode(data).decode()}"


async def describe_image(image_url: Optional[str] = None, plan=None, model: Optional[str] = None,
                         max_tokens: int = 700, *, image_bytes: Optional[bytes] = None,
                         mime: str = "image/png") -> tuple[str, dict]:
    """Vision-caption + OCR an image → descriptive text (+ usage). '' on total failure.
    Accepts a remote ``image_url`` (crawler) OR raw ``image_bytes`` (user upload → data URL)."""
    if image_bytes is not None:
        if len(image_bytes) > _IMG_MAX_BYTES:
            logger.warning(f"describe_image: image too large ({len(image_bytes)}B); skipping")
            return "", {}
        image_url = _data_url(image_bytes, mime)
    if not image_url:
        return "", {}
    system = "You are a precise vision system that produces factual, search-indexable text."
    prompt = ("Describe this image in detail for a knowledge index, then transcribe ALL visible "
              "text verbatim (OCR). Return plain prose: a factual description first, then a line "
              "'Text:' followed by any text found (omit the line if there is none). No preamble.")
    last_err = None
    for (prov, base, key, m) in _attempts(plan):
        if prov == "anthropic" or not base:
            continue
        try:
            return await _openai_vision_call(system, prompt, image_url, max_tokens, model or m, key, base)
        except Exception as e:
            last_err = e
            logger.warning(f"vision provider '{prov}' ({model or m}) failed: {e}; trying next")
    logger.error(f"describe_image failed ({last_err})")
    return "", {}


async def transcribe_media(media_url: Optional[str] = None, plan=None, model: Optional[str] = None,
                           timeout: float = 180.0, *, media_bytes: Optional[bytes] = None,
                           filename: Optional[str] = None) -> tuple[str, dict]:
    """Transcribe audio/video via an OpenAI-compatible STT endpoint (Whisper).
    Accepts a remote ``media_url`` (crawler, downloaded here) OR raw ``media_bytes`` (user upload).
    Returns (transcript, usage{calls}); '' on failure. STT bills by audio-minute, not tokens, so
    usage carries calls=1 and zero tokens (cost audited separately)."""
    import httpx
    from openai import AsyncOpenAI
    blob = media_bytes
    if blob is None:
        if not media_url:
            return "", {}
        from clients import speech                     # our bot fetches it, the polite way
        blob = await speech.fetch(media_url, _STT_MAX_BYTES)
    if not blob:
        return "", {}
    if len(blob) > _STT_MAX_BYTES:
        logger.warning(f"transcribe_media: media too large ({len(blob)}B > {_STT_MAX_BYTES}); skipping")
        return "", {}
    fname = filename or (media_url.split("?")[0].rsplit("/", 1)[-1] if media_url else "media") or "media"
    last_err = None
    for (prov, base, key, _m) in _attempts(plan):
        if prov == "anthropic" or not base:
            continue
        try:
            client = AsyncOpenAI(api_key=key, base_url=base, timeout=timeout)
            resp = await client.audio.transcriptions.create(
                model=model or "openai/whisper-large-v3", file=(fname, blob))
            return (getattr(resp, "text", "") or ""), {"input": 0, "output": 0, "total": 0, "calls": 1}
        except Exception as e:
            last_err = e
            logger.warning(f"stt provider '{prov}' ({model}) failed: {e}; trying next")
    logger.error(f"transcribe_media failed ({last_err})")
    return "", {}
