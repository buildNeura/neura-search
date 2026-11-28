"""
Model access, usage metering, limits and the settings store for a self-hosted install.

There are no paid plans. The operator configures the AI model once (a local OpenAI-compatible
server such as vLLM or Ollama via LLM_BASE_URL, or a hosted provider key); every active member
of a company may use it. Optional limits (sb_settings "limits") cap tokens per company per month,
media minutes, storage and daily uploads; all default to unlimited.

The module keeps its historical name because about fifty modules import its settings store
(get_setting/set_setting), model plans and rate limiters.
"""
from __future__ import annotations

import datetime as _dt
import json
from dataclasses import dataclass, field
from typing import Optional

from loguru import logger

from config import get_settings
from database import get_pool

settings = get_settings()

# OpenAI-compatible endpoints a developer-API caller may name for their OWN key (caller_model).
BYOM_PROVIDERS = {
    "openai":    "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
    "google":    "https://generativelanguage.googleapis.com/v1beta/openai/",
    "deepseek":  "https://api.deepseek.com/v1",
    "mistral":   "https://api.mistral.ai/v1",
    "xai":       "https://api.x.ai/v1",
    "qwen":      "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
    "glm":       "https://open.bigmodel.cn/api/paas/v4",
}
# Endpoints for the install's own model providers. "local" is any OpenAI-compatible server the
# operator runs (vLLM, Ollama, LM Studio, llama.cpp...) at LLM_BASE_URL; it is the default when set.
_TIER_PROVIDERS = {
    "deepinfra":  "https://api.deepinfra.com/v1/openai",
    "atlascloud": "https://api.atlascloud.ai/v1",
    "anthropic":  "https://api.anthropic.com/v1",
}
if settings.llm_base_url:
    _TIER_PROVIDERS["local"] = settings.llm_base_url.rstrip("/")


def _default_provider() -> str:
    """The provider used when a setting names none: local first, then whichever key is set."""
    if settings.llm_base_url:
        return "local"
    for p, key in (("deepinfra", settings.deepinfra_api_key), ("atlascloud", settings.atlascloud_api_key),
                   ("anthropic", settings.anthropic_api_key)):
        if key:
            return p
    return "deepinfra"


def _default_model(role: str) -> str:
    """Model for a role ("extraction", "fast", "generation") when a setting names none."""
    if settings.llm_base_url:
        if role == "fast" and settings.llm_fast_model:
            return settings.llm_fast_model
        return settings.llm_model
    prov = _default_provider()
    if prov == "anthropic":
        return settings.gen_model_for(prov)
    return {"extraction": "deepseek-ai/DeepSeek-V4-Flash",
            "fast": "Qwen/Qwen3-235B-A22B-Instruct-2507"}.get(role, settings.gen_model_for(prov))


def llm_configured() -> bool:
    return bool((settings.llm_base_url and settings.llm_model) or settings.deepinfra_api_key
                or settings.atlascloud_api_key or settings.anthropic_api_key)


@dataclass
class LlmPlan:
    mode: str                                   # "byom" | "paid"
    provider: str
    base_url: str
    api_key: str
    model: str
    failover: list = field(default_factory=list)  # [(provider, base_url, model), ...]
    meter: bool = True                          # deduct from the tenant token pool
    tenant_id: Optional[str] = None


def _fernet():
    from cryptography.fernet import Fernet
    key = settings.byom_encryption_key
    return Fernet(key.encode() if isinstance(key, str) else key) if key else None


def _as_list(v) -> list:
    if isinstance(v, list):
        return v
    if isinstance(v, str):
        try:
            return json.loads(v)
        except Exception:
            return []
    return []


def _as_dict(v) -> dict:
    if isinstance(v, dict):
        return v
    if isinstance(v, str):
        try:
            return json.loads(v)
        except Exception:
            return {}
    return {}


# Short-TTL settings cache (cost audit 2026-07-25 §9.2 item 8): get_setting was a raw PG SELECT
# with zero memoization, and the SEARCH HOT PATH reads it twice per request (query_intent +
# reranker) — pure per-search DB tax. 10s keeps admin changes effectively live (same-process
# writes invalidate instantly via set_setting; other processes converge within the TTL, faster
# than the 15-30s worker poll loops that consume these flags).
_SETTING_TTL_S = 10.0
_setting_cache: dict[str, tuple[float, dict]] = {}


async def get_setting(key: str, default: dict | None = None) -> dict:
    """Read an admin-configurable system setting (sb_settings). TTL-cached (10s)."""
    import time as _t
    hit = _setting_cache.get(key)
    if hit is not None and (_t.monotonic() - hit[0]) < _SETTING_TTL_S:
        return dict(hit[1]) or (default or {})
    pool = await get_pool()
    async with pool.acquire() as conn:
        v = await conn.fetchval("SELECT value FROM sb_settings WHERE key=$1", key)
    parsed = _as_dict(v)
    _setting_cache[key] = (_t.monotonic(), parsed)
    return dict(parsed) or (default or {})


async def set_setting(key: str, value: dict) -> None:
    import time as _t
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO sb_settings (key, value) VALUES ($1,$2::jsonb) "
            "ON CONFLICT (key) DO UPDATE SET value=EXCLUDED.value, updated_at=NOW()",
            key, json.dumps(value))
    _setting_cache[key] = (_t.monotonic(), dict(value))   # write-through: same-process reads see it instantly


async def extraction_plan(tenant_id: str) -> LlmPlan:
    """The admin-configured EXTRACTION model (index-building: ingest / growth / node-fill),
    server-funded keys but metered against the triggering tenant's token pool."""
    s = await get_setting("extraction", {})
    provider = s.get("provider") or _default_provider()
    # Hosted default = DeepSeek V4 Flash: cheapest-capable for structured extraction; a local
    # server uses LLM_MODEL.
    model = s.get("model") or _default_model("extraction")
    order = _as_list(s.get("failover")) or [provider]
    if provider not in order:
        order = [provider] + order
    chain = [(p, _TIER_PROVIDERS[p], _provider_key(p), model) for p in order if p in _TIER_PROVIDERS]
    if not chain:
        d = _default_provider()
        chain = [(d, _TIER_PROVIDERS.get(d, ""), _provider_key(d), model)]
    first = chain[0]
    return LlmPlan(mode="paid", provider=first[0], base_url=first[1], api_key=first[2],
                   model=first[3], failover=chain, meter=True, tenant_id=tenant_id)


async def query_intent_plan(tenant_id: str, cfg: Optional[dict] = None) -> LlmPlan:
    """Server-funded plan for query understanding + the free dated answer. Admin-configurable model
    via sb_settings("query_intent") (model_provider/model); defaults to Qwen3-235B-A22B-Instruct-2507
    on DeepInfra — frontier-class, ~$0.00002/call. NOT metered against any tenant (free for all, like
    grow). Falls back to the extraction model's provider key chain."""
    if cfg is None:
        cfg = await get_setting("query_intent", {})
    provider = (cfg.get("model_provider") or _default_provider()).lower()
    model = cfg.get("model") or _default_model("fast")
    order = [provider] + [p for p in ("local", "deepinfra", "atlascloud") if p != provider]
    chain = [(p, _TIER_PROVIDERS[p], _provider_key(p), model)
             for p in order if p in _TIER_PROVIDERS and _provider_key(p)]
    if not chain:
        d = _default_provider()
        chain = [(d, _TIER_PROVIDERS.get(d, ""), _provider_key(d), model)]
    f = chain[0]
    return LlmPlan(mode="paid", provider=f[0], base_url=f[1], api_key=f[2], model=f[3],
                   failover=chain, meter=False, tenant_id=None)


async def synthesis_plan(tenant_id: str, cfg: Optional[dict] = None) -> LlmPlan:
    """Server-funded plan for the read-path dated-answer SYNTHESIS — independent of query_intent so it
    can run on a SMALLER/FASTER model (admin sb_settings('synthesis').model) or be turned off entirely
    (enabled=false → pure retrieval + extractive, no read-path LLM). Defaults to the query_intent model
    (Qwen3-235B) so behaviour is unchanged until an admin picks a lighter model. Not metered (free)."""
    if cfg is None:
        cfg = await get_setting("synthesis", {})
    provider = (cfg.get("model_provider") or _default_provider()).lower()
    model = cfg.get("model") or _default_model("fast")
    order = [provider] + [p for p in ("local", "deepinfra", "atlascloud") if p != provider]
    chain = [(p, _TIER_PROVIDERS[p], _provider_key(p), model)
             for p in order if p in _TIER_PROVIDERS and _provider_key(p)]
    if not chain:
        d = _default_provider()
        chain = [(d, _TIER_PROVIDERS.get(d, ""), _provider_key(d), model)]
    f = chain[0]
    return LlmPlan(mode="paid", provider=f[0], base_url=f[1], api_key=f[2], model=f[3],
                   failover=chain, meter=False, tenant_id=None)


def warm_plan(provider: str, model: str) -> Optional[LlmPlan]:
    """A minimal server-funded plan targeting one (provider, model) — used by the keep-warm
    worker to ping a serverless route so it stays resident (no metering, no failover chain)."""
    provider = (provider or _default_provider()).lower()
    base = _TIER_PROVIDERS.get(provider)
    key = _provider_key(provider)
    if not base or not key:
        return None
    return LlmPlan(mode="paid", provider=provider, base_url=base, api_key=key, model=model,
                   failover=[(provider, base, key, model)], meter=False, tenant_id=None)


def media_plan(provider: str, model: str, base: Optional[LlmPlan] = None) -> LlmPlan:
    """Route a media (vision/STT) call to the chosen provider FIRST, with the other
    OpenAI-compatible provider as failover, using the chosen media model. Inherits tenant_id/meter
    from the triggering base plan when given (so vision/STT can route to either DeepInfra OR
    AtlasCloud regardless of the extraction model's provider chain)."""
    provider = (provider or _default_provider()).lower()
    order = [provider] + [p for p in ("local", "deepinfra", "atlascloud") if p != provider]
    chain = [(p, _TIER_PROVIDERS[p], _provider_key(p), model)
             for p in order if p in _TIER_PROVIDERS and _provider_key(p)]
    if not chain:
        d = _default_provider()
        chain = [(d, _TIER_PROVIDERS.get(d, ""), _provider_key(d), model)]
    f = chain[0]
    return LlmPlan(mode="paid", provider=f[0], base_url=f[1], api_key=f[2], model=f[3],
                   failover=chain, meter=(base.meter if base else False),
                   tenant_id=(base.tenant_id if base else None))


def _provider_key(provider: str) -> str:
    return {
        "deepinfra": settings.deepinfra_api_key,
        "atlascloud": settings.atlascloud_api_key,
        "anthropic": settings.anthropic_api_key,
        # local servers often need no key; the OpenAI client still requires a non-empty string
        "local": settings.llm_api_key or ("none" if settings.llm_base_url else ""),
    }.get(provider, "")


# Operator limits (sb_settings "limits"); 0 = unlimited. Set from the admin settings page or
# POST /brain/admin/limits.
DEFAULT_LIMITS = {
    "tokens_per_month_per_company": 0,   # AI tokens a company may use per calendar month
    "media_minutes_per_month": 0,        # audio/video minutes transcribed per company per month
    "storage_gb_per_company": 0,         # stored upload bytes per company
    "uploads_per_user_per_day": 0,       # file uploads + pasted text per member per day
    "api_requests_per_month": 0,         # developer-API calls per company per month
    "api_requests_per_second": 10,       # developer-API burst per credential
}


async def limits() -> dict:
    cfg = await get_setting("limits", {})
    out = dict(DEFAULT_LIMITS)
    for k in DEFAULT_LIMITS:
        try:
            if k in cfg:
                out[k] = max(0, int(float(cfg[k])))
        except (TypeError, ValueError):
            pass
    return out


async def tokens_used_this_month(tenant_id: str) -> int:
    now = _dt.datetime.utcnow()
    pool = await get_pool()
    async with pool.acquire() as conn:
        used = await conn.fetchval(
            "SELECT total_tokens FROM sb_usage WHERE tenant_id=$1::uuid AND period_year=$2 AND period_month=$3",
            tenant_id, now.year, now.month) or 0
    return int(used)


async def record_usage(tenant_id: str, tokens: int) -> None:
    if not tenant_id or tokens <= 0:
        return
    now = _dt.datetime.utcnow()
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """INSERT INTO sb_usage (tenant_id, period_year, period_month, total_tokens, request_count)
               VALUES ($1::uuid,$2,$3,$4,1)
               ON CONFLICT (tenant_id, period_year, period_month)
               DO UPDATE SET total_tokens = sb_usage.total_tokens + EXCLUDED.total_tokens,
                             request_count = sb_usage.request_count + 1, updated_at = NOW()""",
            tenant_id, now.year, now.month, int(tokens))


async def tenant_quota(tenant_id: str) -> dict:
    """A company's media and storage caps from the operator's limits (0 = unlimited). Every company
    on a self-hosted install has every feature ("premium" is kept for the callers that ask)."""
    lim = await limits()
    return {
        "premium": True,
        "seats": 0,
        "media_minutes": lim["media_minutes_per_month"],
        "storage_bytes": lim["storage_gb_per_company"] * 1024 * 1024 * 1024,
        "overage_mode": "block",
    }


async def usage_now(tenant_id: str) -> dict:
    """This month's metered usage for a tenant (tokens, media minutes, bytes stored)."""
    now = _dt.datetime.utcnow()
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT total_tokens, media_minutes, bytes_stored FROM sb_usage "
            "WHERE tenant_id=$1::uuid AND period_year=$2 AND period_month=$3",
            tenant_id, now.year, now.month)
    if not row:
        return {"tokens": 0, "media_minutes": 0, "bytes_stored": 0}
    return {"tokens": int(row["total_tokens"] or 0), "media_minutes": int(row["media_minutes"] or 0),
            "bytes_stored": int(row["bytes_stored"] or 0)}


async def record_media(tenant_id: str, minutes: float = 0.0, bytes_stored: int = 0) -> None:
    """Meter media minutes + bytes stored against the tenant's monthly row (fair-use accounting)."""
    if not tenant_id or (minutes <= 0 and bytes_stored <= 0):
        return
    now = _dt.datetime.utcnow()
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """INSERT INTO sb_usage (tenant_id, period_year, period_month, media_minutes, bytes_stored)
               VALUES ($1::uuid,$2,$3,$4,$5)
               ON CONFLICT (tenant_id, period_year, period_month)
               DO UPDATE SET media_minutes = sb_usage.media_minutes + EXCLUDED.media_minutes,
                             bytes_stored  = sb_usage.bytes_stored  + EXCLUDED.bytes_stored,
                             updated_at = NOW()""",
            tenant_id, now.year, now.month, int(round(minutes)), int(bytes_stored))


async def media_quota_ok(tenant_id: str) -> tuple[bool, str]:
    """Soft-block check before a metered media upload: (allowed, reason). When overage_mode='meter'
    (or there are no caps) it always allows; 'block' denies once a cap is reached."""
    q = await tenant_quota(tenant_id)
    if q["overage_mode"] != "block":
        return True, ""
    used = await usage_now(tenant_id)
    if q["media_minutes"] and used["media_minutes"] >= q["media_minutes"]:
        return False, "This company reached its monthly media-minutes limit. An admin can raise it."
    if q["storage_bytes"] and used["bytes_stored"] >= q["storage_bytes"]:
        return False, "This company reached its storage limit. An admin can raise it."
    return True, ""


async def growth_count_today(tenant_id: str) -> int:
    """How many web-growth runs this tenant has done today (MH6 budget guard)."""
    if not tenant_id:
        return 0
    pool = await get_pool()
    async with pool.acquire() as conn:
        return await conn.fetchval(
            "SELECT count(*) FROM sb_events WHERE tenant_id=$1::uuid AND event_type='growth' "
            "AND created_at::date = CURRENT_DATE", tenant_id) or 0


async def anon_grow_allow(ip: str) -> bool:
    """Per-IP daily cap for ANONYMOUS web-growth (no tenant to meter). Returns True if this IP may
    grow again today. Generous cap (real users never hit it) — purely an abuse/cost guard on the
    Tavily spend. Redis-backed; if Redis is down or cap<=0, fail OPEN (never block a real user)."""
    cap = int(getattr(settings, "sb_anon_growth_daily_cap", 0) or 0)
    if cap <= 0:
        return True
    try:
        from clients.redis_client import get_client
        r = get_client()
        if r is None:
            return True
        key = f"sb:anongrow:{ip or 'unknown'}:{_dt.datetime.utcnow():%Y%m%d}"
        n = await r.incr(key)
        if n == 1:
            await r.expire(key, 90000)   # ~25h: auto-clears the daily counter
        return int(n) <= cap
    except Exception as e:
        logger.warning(f"anon_grow_allow check failed (failing open): {e}")
        return True


async def fetch_rate_allow(bucket: str, ident: str, limit: int, ttl: int = 3600) -> bool:
    """Generic fixed-window rate limit: True while `ident` is under `limit` calls per `ttl` seconds
    in `bucket`. For surfaces that trigger a server-side FETCH but aren't a full grow (the pasted-
    link site card) — cheap enough not to spend the daily grow cap, expensive enough that an
    unbounded caller must not be able to aim it at the web. Redis-backed; fails OPEN if Redis is
    down (a real user is never blocked by our own outage), which is safe because every such surface
    also passes the SSRF guard and answers from cache on repeats.

    NAME: deliberately not `rate_allow`. This module already defines a keyword-only `rate_allow`
    (per_minute/per_day) below; two same-named defs meant the later one silently won and every
    positional caller here died with `takes 1 positional argument but 4 were given` — a 500 on an
    unauthenticated route. Keep the names distinct."""
    if limit <= 0:
        return True
    key = f"sb:rl:{bucket}:{(ident or 'unknown')[:120]}"
    try:
        from clients.redis_client import get_client
        r = get_client()
        if r is None:
            return True
        n = await r.incr(key)
        if n == 1:
            await r.expire(key, max(60, int(ttl)))
        return int(n) <= limit
    except Exception as e:
        logger.warning(f"fetch_rate_allow({bucket}) failed (failing open): {e}")
        return True


async def free_ingest_allow(user_id: str, premium: bool = True) -> tuple[bool, str]:
    """Per-member daily ingest cap (file uploads + pasted text) from the operator's limits
    ("uploads_per_user_per_day", 0 = unlimited). `premium` is ignored: every member is equal.
    Redis-backed day counter, fails open (an abuse guard, not an authorization boundary)."""
    cap = int((await limits())["uploads_per_user_per_day"] or 0)
    if cap <= 0 or not user_id:
        return True, ""
    try:
        from clients.redis_client import get_client
        r = get_client()
        if r is None:
            return True, ""
        key = f"sb:freeingest:{user_id}:{_dt.datetime.utcnow():%Y%m%d}"
        n = await r.incr(key)
        if n == 1:
            await r.expire(key, 90000)   # ~25h: auto-clears the daily counter
        if int(n) > cap:
            return False, f"Daily upload limit reached ({cap} a day). An admin can raise it."
        return True, ""
    except Exception as e:
        logger.warning(f"free_ingest_allow check failed (failing open): {e}")
        return True, ""


async def rate_allow(bucket: str, *, per_minute: int = 0, per_day: int = 0) -> bool:
    """Generic Redis sliding-window limiter for hostile-input surfaces (embed search, reactions).
    `bucket` should already include the actor (key id / user id / IP). Either cap may be 0 = off.
    Fail OPEN like the sibling guards (Redis down must never block a real user; every caller
    additionally serves only data the actor is allowed to see, so the limiter is a cost/abuse
    guard, not an authorization boundary)."""
    if per_minute <= 0 and per_day <= 0:
        return True
    try:
        from clients.redis_client import get_client
        r = get_client()
        if r is None:
            return True
        now = _dt.datetime.utcnow()
        if per_minute > 0:
            mkey = f"sb:rate:m:{bucket}:{now:%Y%m%d%H%M}"
            n = await r.incr(mkey)
            if n == 1:
                await r.expire(mkey, 120)
            if int(n) > per_minute:
                return False
        if per_day > 0:
            dkey = f"sb:rate:d:{bucket}:{now:%Y%m%d}"
            n = await r.incr(dkey)
            if n == 1:
                await r.expire(dkey, 90000)   # ~25h: auto-clears the daily counter
            if int(n) > per_day:
                return False
        return True
    except Exception as e:
        logger.warning(f"rate_allow check failed (failing open): {e}")
        return True


async def log_growth(tenant_id: str, query: str) -> None:
    if not tenant_id:
        return
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO sb_events (event_type, query, tenant_id) VALUES ('growth',$1,$2::uuid)",
            query, tenant_id)


async def first_byom(user_id: str) -> Optional[tuple]:
    """Stored per-user model keys do not exist on a self-hosted install (the operator configures
    the model once). Kept so the developer API's caller_model path reads the same."""
    return None


async def resolve_llm_access(user_id: str, tenant_id: str) -> Optional[LlmPlan]:
    """The model plan for a signed-in member's AI features (chat, reason, analyze, skills...).

    Allowed when: the caller is signed in and an active member of a company, a model is
    configured, and the company is under the operator's monthly token limit (if any).
    Provider and model come from sb_settings "generation" ({provider, model, failover}), else the
    install default. None => the feature answers "not available" (no LLM call is made)."""
    if not user_id or not tenant_id or not llm_configured():
        return None
    cap = (await limits())["tokens_per_month_per_company"]
    if cap and await tokens_used_this_month(tenant_id) >= cap:
        return None
    cfg = await get_setting("generation", {})
    prov = (cfg.get("provider") or _default_provider()).lower()
    model = cfg.get("model") or _default_model("generation")
    order = _as_list(cfg.get("failover")) or [prov]
    if prov not in order:
        order = [prov] + order
    chain = [(p, _TIER_PROVIDERS[p], _provider_key(p), model)
             for p in order if p in _TIER_PROVIDERS and _provider_key(p)]
    if not chain:
        return None
    first = chain[0]
    return LlmPlan(mode="paid", provider=first[0], base_url=first[1], api_key=first[2],
                   model=first[3], failover=chain, meter=True, tenant_id=tenant_id)
