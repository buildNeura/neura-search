"""
Caller-funded perception for POST /v1/match.

match's retrieval core is ZERO-LLM and stays that way — `retrieval/match.py` is untouched by
this module. But when a caller hands match an image or a video instead of (or alongside) text
clues, something has to turn pixels into clues. That something is the CALLER'S OWN MODEL, on
the caller's key, billed to the caller's provider. Neura runs no model here and pays for no
tokens.

One model, two roles. It perceives INSIDE our boundary (this module) and concludes OUTSIDE it
(the caller's own loop), and it is the same model in both places — so the caller never has to
reconcile two models' vocabularies, and our LLM bill for the feature is exactly zero.

Three properties this module must never lose:

1. **Fail closed.** No caller model configured => an error telling them how to fix it. We never
   fall back to a server-funded model; that would silently put OUR tokens on the caller's
   identification and quietly break the zero-LLM claim.
2. **Show our work.** Every clue the model produced comes back in `derived_clues` with the item
   it came from, plus a `perception` audit block naming the provider/model and who paid. The
   caller can reject what its model said and re-call with explicit `attributes`. That keeps the
   two-way loop intact instead of hiding a model behind the boundary.
3. **Never name the entity.** The perception prompt forbids naming a variety/brand/model/
   cultivar and asks only for observable attributes. If the model were allowed to guess a name,
   match would degenerate into confirming that guess — retrieval must identify from evidence,
   not rubber-stamp a hallucination. Naming is the brain's job, from sources.

Video is handled the same way: ffmpeg (in the neura-media sidecar) samples keyframes — pure
CPU, no model, no tokens — and the caller's vision model reads the stills.
"""
from __future__ import annotations

import asyncio
import base64
import json
import re
from typing import Any, Optional

import httpx
from loguru import logger

import billing as billing_mod
from config import crawler_user_agent as _settings_ua
from ingest_guard import sanitize_source_url

MAX_MEDIA_ITEMS = 4
# Clues are UNLIMITED up to match's own facet ceiling (16) — perception reports everything
# genuinely distinguishing rather than stopping at an arbitrary count, and the media items
# share that budget. NOT a scoring lever: the exact-half abstention that made even counts look
# cursed was a bug in the coverage threshold itself, fixed in retrieval/match.py. Never tune
# this to work around a scoring rule.
MAX_CLUES_PER_ITEM = 16
MAX_VIDEO_FRAMES = 4
_FETCH_TIMEOUT = 30.0
_FETCH_UA = {"User-Agent": _settings_ua("match-media")}
_MODEL_TIMEOUT = 120.0

_IMAGE_EXT = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tiff")
_VIDEO_EXT = (".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v")
_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
         ".webp": "image/webp", ".bmp": "image/bmp", ".tiff": "image/tiff"}


class PerceptionError(Exception):
    """Caller-fixable problem (no model configured, unreadable media, provider rejected us).
    Surfaced as a 400-style field in the match response, never a 500."""


# ---------------------------------------------------------------- the caller's model

class CallerModel:
    """Where the tokens are spent. `mode` is how we got here, for the audit block."""

    def __init__(self, *, kind: str, base_url: str, api_key: str, model: str, mode: str):
        self.kind = kind          # "anthropic" | "openai"  (wire format, not vendor)
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.mode = mode          # "inline" | "byom"

    def audit(self) -> dict:
        return {"mode": self.mode, "model": self.model,
                "endpoint": self.base_url, "billed_to": "caller"}


def _wire_kind(provider: str, base_url: str) -> str:
    return "anthropic" if (provider or "").lower() == "anthropic" or "anthropic.com" in base_url else "openai"


async def resolve_caller_model(args: dict, user_id: str) -> CallerModel:
    """Inline `caller_model` first, then the tenant's stored BYOM key. Never a server key.

    Inline wins because it is explicit and per-request — a caller running several models
    shouldn't have to mutate stored settings to switch the one that reads this photo.
    """
    spec = args.get("caller_model")
    if isinstance(spec, dict):
        model = str(spec.get("model") or "").strip()
        api_key = str(spec.get("api_key") or "").strip()
        provider = str(spec.get("provider") or "").strip().lower()
        base_url = str(spec.get("base_url") or "").strip()
        if not model or not api_key:
            raise PerceptionError(
                "caller_model needs both `model` and `api_key` — the perception step runs on "
                "YOUR model and YOUR tokens, so there is no server-funded fallback.")
        if not base_url:
            base_url = billing_mod.BYOM_PROVIDERS.get(provider, "")
            if not base_url:
                raise PerceptionError(
                    f"unknown provider '{provider}' — pass an explicit `base_url`, or use one of: "
                    + ", ".join(sorted(billing_mod.BYOM_PROVIDERS)))
        # SSRF: base_url is an outbound target WE dial. A caller must not be able to point it at
        # our internal network and use the brain as a proxy. Same guard as user-supplied source_url.
        if not sanitize_source_url(base_url):
            raise PerceptionError("caller_model.base_url must be a public http(s) endpoint")
        return CallerModel(kind=_wire_kind(provider, base_url), base_url=base_url,
                           api_key=api_key, model=model, mode="inline")

    # Stored BYOM key on the tenant's own account — their key, their provider, their bill.
    byo = await billing_mod.first_byom(user_id)
    if byo:
        provider, key = byo
        base_url = billing_mod.BYOM_PROVIDERS.get(provider, "")
        model = str(args.get("model") or "").strip()
        if not model:
            raise PerceptionError(
                f"a stored {provider} key was found, but `model` is required — name the "
                "vision-capable model to run (it should be the same model your agent concludes with).")
        if base_url:
            return CallerModel(kind=_wire_kind(provider, base_url), base_url=base_url,
                               api_key=key, model=model, mode="byom")

    raise PerceptionError(
        "media perception runs on YOUR model and YOUR tokens — Neura funds no LLM here. "
        "Either pass caller_model={provider|base_url, model, api_key}, or store a BYOM key on "
        "your account and pass `model`. To skip perception entirely, send text `attributes`.")


# ---------------------------------------------------------------- media → stills

def _kind_of(name: str, mime: str) -> str:
    m, n = (mime or "").lower(), (name or "").split("?")[0].lower()
    if m.startswith("image/") or n.endswith(_IMAGE_EXT):
        return "image"
    if m.startswith("video/") or n.endswith(_VIDEO_EXT):
        return "video"
    if m.startswith("audio/"):
        return "audio"
    return "unknown"


def _mime_for(name: str, fallback: str = "image/jpeg") -> str:
    n = (name or "").split("?")[0].lower()
    for ext, mime in _MIME.items():
        if n.endswith(ext):
            return mime
    return fallback


async def _load_bytes(item: dict, max_bytes: int) -> tuple[bytes, str, str]:
    """(data, filename, mime) from inline base64 or a public URL. Raises PerceptionError."""
    name = str(item.get("filename") or "")
    mime = str(item.get("mime") or "")

    b64 = item.get("content_base64")
    if b64:
        raw = str(b64)
        if raw.startswith("data:"):                    # tolerate a full data: URL
            head, _, tail = raw.partition(",")
            raw = tail
            if not mime:
                mime = head[5:].split(";")[0]
        # Cheap pre-check: base64 inflates ~4/3, so reject before allocating the decode.
        if len(raw) > max_bytes * 4 // 3 + 1024:
            raise PerceptionError(f"media '{name or 'item'}' exceeds the {max_bytes // (1024*1024)}MB limit")
        try:
            data = base64.b64decode(raw, validate=False)
        except Exception:
            raise PerceptionError(f"media '{name or 'item'}' has unreadable base64 content")
        if not data:
            raise PerceptionError(f"media '{name or 'item'}' decoded to zero bytes")
        if len(data) > max_bytes:
            raise PerceptionError(f"media '{name or 'item'}' exceeds the {max_bytes // (1024*1024)}MB limit")
        return data, (name or "upload"), (mime or _mime_for(name))

    url = str(item.get("url") or "").strip()
    if not url:
        raise PerceptionError("each media item needs `content_base64` or `url`")
    safe = sanitize_source_url(url)
    if not safe:
        raise PerceptionError(f"media url must be a public http(s) link: {url[:120]}")
    try:
        # No redirect following: a public URL that 302s to 169.254.169.254 is the classic bypass.
        # Identify ourselves — an anonymous client is 403'd by a lot of hosts (Wikimedia among
        # them), which surfaced to the caller as "could not fetch media url" on a perfectly good
        # public image. Same convention as the feed subscriber.
        async with httpx.AsyncClient(timeout=_FETCH_TIMEOUT, follow_redirects=False,
                                     headers=_FETCH_UA) as c:
            r = await c.get(safe)
            r.raise_for_status()
            data = r.content
            mime = mime or (r.headers.get("content-type") or "").split(";")[0]
    except Exception as e:
        raise PerceptionError(f"could not fetch media url ({str(e)[:120]})")
    if not data:
        raise PerceptionError(f"media url returned no bytes: {safe[:120]}")
    if len(data) > max_bytes:
        raise PerceptionError(f"media at {safe[:80]} exceeds the {max_bytes // (1024*1024)}MB limit")
    return data, (name or safe.rsplit("/", 1)[-1] or "media"), (mime or _mime_for(safe))


async def _stills(data: bytes, name: str, mime: str) -> tuple[list[tuple[bytes, str]], dict]:
    """Whatever arrived → a list of (jpeg/png bytes, mime) the caller's vision model can read.
    Images pass through; video goes to ffmpeg for keyframes. Returns (stills, note)."""
    kind = _kind_of(name, mime)
    if kind == "image":
        return [(data, _mime_for(name, mime or "image/jpeg"))], {"kind": "image", "frames": 1}
    if kind == "video":
        from clients import neura_media
        if not neura_media.available():
            raise PerceptionError(
                "video perception needs the media sidecar for keyframe sampling and it is not "
                "configured — send stills as images, or send text attributes.")
        got, duration = await neura_media.frames(data, name, count=MAX_VIDEO_FRAMES)
        if not got:
            raise PerceptionError(f"could not sample any frame from '{name}' — is it a valid video?")
        return ([(f, "image/jpeg") for f in got],
                {"kind": "video", "frames": len(got), "duration_seconds": duration})
    if kind == "audio":
        raise PerceptionError(
            "audio isn't perceived here — a chat model can't hear. Transcribe it with your own "
            "provider and pass the transcript as text attributes.")
    raise PerceptionError(f"unsupported media type for '{name}' ({mime or 'unknown'})")


# ---------------------------------------------------------------- the prompt

_SYSTEM = (
    "You are the perception step of an identification pipeline. You describe the SUBJECT, never "
    "the photograph. You report only what is OBSERVABLE.\n"
    "You DO name the general KIND of thing you are looking at — 'mango', 'sedan car', 'running "
    "shoe', 'circuit board' — because every clue you write becomes a search query and a bare "
    "attribute is contextless.\n"
    "You DO transcribe any text you can literally READ in the image — on stickers, labels, "
    "packaging, engravings, badges — VERBATIM and in full, INCLUDING brand, product and model "
    "names. Reading what is printed is observation, and it is usually the single most "
    "identifying thing present. Never omit it.\n"
    "You do NOT INFER an identity that is not written down. Do not guess a variety, cultivar, "
    "breed, brand or model from appearance alone — that is what the pipeline determines from "
    "sourced evidence, and a guessed identity would corrupt it.\n"
    "The line is simple: printed and legible = report it; deduced from looks = stay silent."
)

# Attributes of the IMAGE rather than the thing in it. Each clue becomes its own retrieval query,
# so "white background setting" spends a slot on something no knowledge source will ever
# corroborate — and worse, it steers the clue-driven web grow toward photography pages. A live
# run burned 2 of 6 clues on "two fruits positioned side by side" and "white background setting".
_NOT_ATTRIBUTES = ("background", "lighting", "how many are in frame", "camera angle", "framing",
                   "image quality", "watermarks", "shadows", "the surface it rests on")


def _prompt(request_text: str, n_clues: int, n_frames: int) -> str:
    """The perception instruction.

    Kept SHORT and led by the output shape. Every fix this file has taken added another
    emphatic paragraph, and the cumulative prompt (1000+ tokens, the TEXT rule shouting
    loudest) made the model answer only the loudest rule — one clue and stop. Worse, the JSON
    template showed a single-element array, and a model mirrors the shape of the example far
    more reliably than it follows prose. The template below therefore shows several entries,
    and the count is stated as part of the deliverable rather than buried in argument.
    """
    floor = min(6, n_clues)
    frames_line = (f"These are {n_frames} keyframes of ONE subject. Describe the subject, not the "
                   "footage.\n" if n_frames > 1 else "")
    ask = f'Goal: "{request_text}"\n' if request_text else ""
    return (
        f"{frames_line}{ask}"
        f"Return between {floor} and {n_clues} search clues describing THIS subject.\n\n"
        "RULES\n"
        f"1. Give at least {floor} clues. Fewer is a failed reading.\n"
        "2. Name the kind of thing in EVERY clue — 'mango with oblong shape', never 'oblong "
        "shape'. Each clue is searched on its own, and a bare attribute matches nothing.\n"
        "3. Describe the SUBJECT: colour and pattern, shape, proportion, size, texture, "
        "markings, condition. Not the photo — no background, lighting, framing or angle.\n"
        "4. Text: if characters are legible on the subject, ONE clue quotes them exactly, with "
        "is_text true. If nothing is legible, include no such clue and invent no label.\n"
        "5. Name the category, never the identity — no variety, breed, brand or model.\n"
        "6. No hedging ('appears', 'possibly').\n\n"
        "Return JSON only, in this shape:\n"
        '{"kind":"mango","clues":[\n'
        '  {"text":"<kind> with <attribute>","is_text":false},\n'
        '  {"text":"<kind> with <attribute>","is_text":false},\n'
        '  {"text":"<kind> with <attribute>","is_text":false},\n'
        '  {"text":"<kind> with <attribute>","is_text":false},\n'
        '  {"text":"<kind> with <attribute>","is_text":false},\n'
        '  {"text":"<kind> with <attribute>","is_text":false}\n'
        "]}"
    )


def _parse_clues(text: str, limit: int) -> tuple[list[str], dict[str, bool]]:
    """Models wander outside the JSON contract; recover rather than fail the whole call."""
    raw = (text or "").strip()
    if raw.startswith("```"):                        # strip a fenced block
        raw = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", raw).strip()
    obj = None
    try:
        obj = json.loads(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw, re.S)          # first JSON object anywhere in the reply
        if m:
            try:
                obj = json.loads(m.group(0))
            except Exception:
                obj = None
    out: list[str] = []
    text_flags: dict[str, bool] = {}

    def _take(c):
        s = (c.get("text") if isinstance(c, dict) else c)
        if isinstance(s, str) and s.strip():
            s = s.strip()
            out.append(s)
            if isinstance(c, dict) and c.get("is_text"):
                text_flags[s.lower()] = True

    if isinstance(obj, dict):
        for c in (obj.get("clues") or []):
            _take(c)
    elif isinstance(obj, list):
        for c in obj:
            _take(c)
    if not out:
        # Structural recovery. Models truncate or drop a closing brace often enough that a
        # strict parse is not a safe contract — Qwen3-VL returned six perfect clues as
        # '{"clues":[{"text":"..."},...]' with the final '}' missing, and everything above
        # rejected it. Pull the "text" values out directly; malformed wrapping can't hide them.
        out = [m.group(1).strip() for m in
               re.finditer(r'"text"\s*:\s*"((?:\\.|[^"\\])*)"', raw) if m.group(1).strip()]
    if not out:                                       # last resort: bullet/newline list
        for line in raw.splitlines():
            line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('",')
            if 3 <= len(line) <= 200 and not line.startswith("{"):
                out.append(line)
    seen, uniq = set(), []
    for t in out:
        k = t.lower()
        if k not in seen:
            seen.add(k)
            uniq.append(t[:400])
    # Returned, never stashed on the function: perception fans out over media items with
    # asyncio.gather, and shared module state would let one image's text flag land on another's.
    return uniq[:limit], {k: True for k in text_flags if k in {u.lower() for u in uniq[:limit]}}


# ---------------------------------------------------------------- the model call

async def _call_model(cm: CallerModel, stills: list[tuple[bytes, str]],
                      request_text: str, n_clues: int) -> tuple[str, dict]:
    prompt = _prompt(request_text, n_clues, len(stills))
    if cm.kind == "anthropic":
        content: list[dict] = [{"type": "text", "text": prompt}]
        for data, mime in stills:
            content.append({"type": "image", "source": {
                "type": "base64", "media_type": mime, "data": base64.b64encode(data).decode()}})
        payload = {"model": cm.model, "max_tokens": 600, "system": _SYSTEM,
                   "messages": [{"role": "user", "content": content}]}
        url = f"{cm.base_url}/messages"
        headers = {"x-api-key": cm.api_key, "anthropic-version": "2023-06-01",
                   "Content-Type": "application/json"}
    else:
        content = [{"type": "text", "text": prompt}]
        for data, mime in stills:
            content.append({"type": "image_url", "image_url": {
                "url": f"data:{mime};base64,{base64.b64encode(data).decode()}"}})
        payload = {"model": cm.model, "max_tokens": 600,
                   "messages": [{"role": "system", "content": _SYSTEM},
                                {"role": "user", "content": content}]}
        url = f"{cm.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {cm.api_key}", "Content-Type": "application/json"}

    try:
        async with httpx.AsyncClient(timeout=_MODEL_TIMEOUT) as c:
            r = await c.post(url, json=payload, headers=headers)
    except Exception as e:
        raise PerceptionError(f"your model endpoint was unreachable ({str(e)[:140]})")
    if r.status_code >= 400:
        # Their provider's own words — a text-only model, a bad key, or a rate limit are all
        # things only the caller can fix, so pass the reason through instead of flattening it.
        detail = (r.text or "")[:240].replace("\n", " ")
        raise PerceptionError(f"your model returned {r.status_code}: {detail}")
    try:
        body = r.json()
    except Exception:
        raise PerceptionError("your model returned a non-JSON response")

    if cm.kind == "anthropic":
        text = "".join(b.get("text", "") for b in (body.get("content") or [])
                       if isinstance(b, dict) and b.get("type") == "text")
        u = body.get("usage") or {}
        usage = {"input": int(u.get("input_tokens") or 0), "output": int(u.get("output_tokens") or 0)}
    else:
        choices = body.get("choices") or []
        text = ((choices[0].get("message") or {}).get("content") or "") if choices else ""
        u = body.get("usage") or {}
        usage = {"input": int(u.get("prompt_tokens") or 0), "output": int(u.get("completion_tokens") or 0)}
    return text, usage


# ---------------------------------------------------------------- entry point

async def derive_clues(args: dict, user_id: str, *, reserved: int, max_total: int,
                       max_mb: int) -> dict:
    """media[] → clues, using the caller's model. Returns

        {clues: [{text, weight}], derived: [...audit rows...], perception: {...}}

    `reserved` = clues the caller already supplied by hand; the derived set fills what's left of
    `max_total` so the combined list can never exceed match's facet ceiling. Raises
    PerceptionError for anything the caller can fix.
    """
    items = args.get("media")
    if not isinstance(items, list) or not items:
        return {}
    if len(items) > MAX_MEDIA_ITEMS:
        raise PerceptionError(f"at most {MAX_MEDIA_ITEMS} media items per call ({len(items)} given)")
    items = [i for i in items if isinstance(i, dict)]
    if not items:
        raise PerceptionError("each media item must be an object with `content_base64` or `url`")

    room = max(0, int(max_total) - int(reserved))
    if room <= 0:
        raise PerceptionError(
            f"you already supplied {reserved} attributes — the {max_total}-facet ceiling leaves no "
            "room for derived clues. Send fewer attributes, or drop the media.")
    # Split the whole remaining facet budget across the items — no arbitrary per-item cap.
    per_item = max(1, min(MAX_CLUES_PER_ITEM, room // len(items) or 1))

    cm = await resolve_caller_model(args, user_id)
    request_text = str(args.get("text") or args.get("request_text") or "").strip()[:400]
    max_bytes = max(1, int(max_mb)) * 1024 * 1024

    async def _one(idx: int, item: dict) -> dict:
        data, name, mime = await _load_bytes(item, max_bytes)
        stills, shape = await _stills(data, name, mime)
        text, usage = await _call_model(cm, stills, request_text, per_item)
        kind = ""
        try:
            kind = str((json.loads(text[text.index("{"):text.rindex("}") + 1]) or {}).get("kind") or "")
        except Exception:
            m = re.search(r'"kind"\s*:\s*"([^"]{1,60})"', text)
            kind = m.group(1) if m else ""
        clues, flags = _parse_clues(text, per_item)
        if not clues:
            # Log what it actually said. "no usable clues" alone is undiagnosable — the first
            # real failure was a missing closing brace, invisible without the raw text.
            logger.warning(f"perception: unparseable reply from {cm.model} for '{name}': {text[:400]!r}")
            raise PerceptionError(f"your model returned no usable clues for '{name}'")
        return {"index": idx, "filename": name, **shape, "clues": clues, "usage": usage,
                "text_flags": flags, "subject_kind": kind.strip()[:60]}

    # Items are independent — perceive them concurrently, but surface the FIRST failure rather
    # than half-identifying from a partial view of the evidence the caller sent.
    settled = await asyncio.gather(*[_one(i, it) for i, it in enumerate(items)],
                                   return_exceptions=True)
    rows: list[dict] = []
    for s in settled:
        if isinstance(s, PerceptionError):
            raise s
        if isinstance(s, BaseException):
            logger.warning(f"match perception failed: {s}")
            raise PerceptionError(f"perception failed ({str(s)[:140]})")
        rows.append(s)

    clues: list[dict] = []
    derived: list[dict] = []
    seen: set[str] = set()
    for row in rows:
        for t in row["clues"]:
            k = t.lower()
            if k in seen or len(clues) >= room:
                continue
            seen.add(k)
            # A transcribed label outranks appearance. "sticker reading TJC" identifies; "yellow
            # skin" narrows. Weighting them equally let six colour clues drown the one that
            # actually names the thing.
            is_text = bool((row.get("text_flags") or {}).get(k))
            clues.append({"text": t, "weight": 2.5 if is_text else 1.0})
            derived.append({"text": t, "from_media": row["index"],
                            "filename": row["filename"], "kind": row["kind"],
                            **({"from_label_text": True} if is_text else {})})

    tok_in = sum(r["usage"].get("input", 0) for r in rows)
    tok_out = sum(r["usage"].get("output", 0) for r in rows)
    return {
        "clues": clues,
        "derived": derived,
        "perception": {
            **cm.audit(),
            "media": [{"index": r["index"], "filename": r["filename"], "kind": r["kind"],
                       "frames": r["frames"],
                       **({"duration_seconds": r["duration_seconds"]} if "duration_seconds" in r else {})}
                      for r in rows],
            "clues_derived": len(clues),
            # What the caller's model thought it was looking at, in its own words. Every clue
            # carries this word, which is what makes a bare attribute searchable.
            **({"subject_kind": next((r["subject_kind"] for r in rows if r.get("subject_kind")), "")}
               if any(r.get("subject_kind") for r in rows) else {}),
            "tokens": {"input": tok_in, "output": tok_out},
            # Said plainly and returned on every call, because it is the whole point: the
            # matching core ran no model, and this step ran on the caller's account.
            "neura_llm_calls": 0,
        },
    }
