"""
The signed-in user's summary (/brain/me) and the operator's settings endpoints
(/brain/admin/*: limits, models, crawler, growth, analytics...). No plans or payments:
on a self-hosted install every active member has every feature.
"""
from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from database import get_pool, get_knowledge_pool
from auth import current_principal, require_admin, Principal
import billing as billing_mod

router = APIRouter(prefix="/brain", tags=["billing"])


def _initials(name: str | None, email: str | None) -> str:
    """Two-letter avatar initials from the name (else the email)."""
    src = (name or "").strip()
    if src:
        parts = [p for p in src.split() if p]
        if len(parts) >= 2:
            return (parts[0][0] + parts[-1][0]).upper()
        return parts[0][:2].upper()
    return ((email or "?").strip()[:2] or "?").upper()


@router.get("/me")
async def me(principal: Principal = Depends(current_principal)) -> dict:
    """Who am I + what I can use + profile (drives the viewer's avatar menu and feature gating)."""
    if principal.is_anonymous:
        return {"anonymous": True}
    tenant_id = principal.viewer.tenant_id
    # Profile fields (name/email/company) — the caller's own, never secret.
    full_name = email = tenant_name = tenant_kind = None
    location = None      # manually set profile location (None = follow IP; the viewer holds the IP copy)
    role = (principal.viewer.roles[0] if principal.viewer.roles else None)
    try:
        pool = await get_pool()
        async with pool.acquire() as conn:
            urow = await conn.fetchrow(
                "SELECT full_name, email, loc_label, loc_suburb, loc_city, loc_region, loc_country, loc_cc "
                "FROM users WHERE user_id=$1::uuid", principal.user_id)
            if urow:
                full_name, email = urow["full_name"], urow["email"]
                if urow["loc_city"] or urow["loc_cc"] or urow["loc_label"]:
                    location = {"source": "profile", "label": urow["loc_label"] or "",
                                "suburb": urow["loc_suburb"],
                                "city": urow["loc_city"], "region": urow["loc_region"],
                                "country": urow["loc_country"], "country_code": urow["loc_cc"]}
            if tenant_id:
                trow = await conn.fetchrow(
                    "SELECT name, kind FROM tenants WHERE tenant_id=$1::uuid", tenant_id)
                if trow:
                    tenant_name, tenant_kind = trow["name"], trow["kind"]
    except Exception:
        pass
    can_use_llm = (await billing_mod.resolve_llm_access(principal.user_id, tenant_id)) is not None
    plan = None
    if tenant_id:
        cap = (await billing_mod.limits())["tokens_per_month_per_company"]
        used = await billing_mod.tokens_used_this_month(tenant_id) if cap else 0
        plan = {
            "tier": "self-hosted",
            "display_name": "Self-hosted",
            "unlimited": cap == 0,
            "tokens_per_month": cap,                     # 0 = no monthly limit
            "tokens_remaining": max(0, cap - used) if cap else None,
        }
    return {
        "anonymous": False,
        "user_id": principal.user_id,
        "tenant_id": tenant_id,
        "full_name": full_name,
        "email": email,
        "initials": _initials(full_name, email),
        "tenant_name": tenant_name,
        "tenant_kind": tenant_kind,
        "role": role,
        "is_admin": principal.is_platform_admin,
        "location": location,
        "plan": plan,
        "can_use_llm": can_use_llm,
        "can_save_history": can_use_llm,
        "can_manage_people": any(r in principal.viewer.roles for r in ("owner", "admin")),
    }


class LimitsBody(BaseModel):
    tokens_per_month_per_company: int | None = None
    media_minutes_per_month: int | None = None
    storage_gb_per_company: int | None = None
    uploads_per_user_per_day: int | None = None
    api_requests_per_month: int | None = None
    api_requests_per_second: int | None = None


@router.get("/admin/limits")
async def get_limits(_: Principal = Depends(require_admin)) -> dict:
    """Operator limits (0 = unlimited)."""
    return await billing_mod.limits()


@router.post("/admin/limits")
async def set_limits(req: LimitsBody, _: Principal = Depends(require_admin)) -> dict:
    current = await billing_mod.limits()
    for k, v in req.model_dump().items():
        if v is not None:
            if v < 0:
                raise HTTPException(status_code=400, detail=f"{k} cannot be negative.")
            current[k] = int(v)
    await billing_mod.set_setting("limits", current)
    return {"ok": True, "limits": current}


class GenerationModel(BaseModel):
    provider: str                       # local | deepinfra | atlascloud | anthropic
    model: str
    failover: list[str] | None = None


@router.get("/admin/generation_model")
async def get_generation_model(_: Principal = Depends(require_admin)) -> dict:
    """The model members' AI features use (chat, reason, analyze, skills). Empty = install default."""
    return await billing_mod.get_setting("generation", {})


@router.post("/admin/generation_model")
async def set_generation_model(req: GenerationModel, _: Principal = Depends(require_admin)) -> dict:
    if req.provider not in billing_mod._TIER_PROVIDERS:
        raise HTTPException(status_code=400, detail=f"Unknown or unconfigured provider '{req.provider}'.")
    value = {"provider": req.provider, "model": req.model, "failover": req.failover or [req.provider]}
    await billing_mod.set_setting("generation", value)
    return {"ok": True, "generation": value}


class RerankerSetting(BaseModel):
    enabled: bool
    top_n: int | None = None            # how many top results it re-reads (2-20)


@router.get("/admin/reranker")
async def get_reranker(_: Principal = Depends(require_admin)) -> dict:
    from retrieval import reranker
    shown = {**reranker._DEFAULTS, **(await billing_mod.get_setting("reranker", {}) or {})}
    if reranker.settings.rerank_url:
        # The model is whatever RERANK_URL serves; rerank-2.5 is only the hosted (Voyage) default.
        shown["model"] = reranker.settings.rerank_model or "the model your RERANK_URL serves"
    return {**shown, "available": reranker.available()}


@router.post("/admin/reranker")
async def set_reranker(req: RerankerSetting, _: Principal = Depends(require_admin)) -> dict:
    value = {"enabled": req.enabled}
    if req.top_n is not None:
        value["top_n"] = max(2, min(20, int(req.top_n)))
    await billing_mod.set_setting("reranker", value)
    return {"ok": True, "reranker": value}


class ExtractionModel(BaseModel):
    provider: str                       # deepinfra | atlascloud | anthropic
    model: str                          # e.g. deepseek-ai/DeepSeek-V4-pro
    failover: list[str] | None = None   # ordered provider fallbacks


@router.get("/admin/extraction_model")
async def get_extraction_model(_: Principal = Depends(require_admin)) -> dict:
    return await billing_mod.get_setting("extraction", {})


@router.post("/admin/extraction_model")
async def set_extraction_model(req: ExtractionModel, _: Principal = Depends(require_admin)) -> dict:
    """Admin: set the model used for index-building extraction (ingest / growth / node-fill)."""
    value = {"provider": req.provider, "model": req.model,
             "failover": req.failover or [req.provider]}
    await billing_mod.set_setting("extraction", value)
    return {"ok": True, "extraction": value}


# ---- Multimodal media models (crawler image/audio/video extractors) ----
_MEDIA_DEFAULTS = {
    "enabled": True, "image": True, "audio": True, "video": True,
    "vision_provider": "deepinfra", "vision_model": "Qwen/Qwen3-VL-30B-A3B-Instruct",
    "stt_provider": "deepinfra", "stt_model": "openai/whisper-large-v3",
    # Tier engine: auto (free seats→self-hosted, paid→DeepInfra) | free | paid.
    "engine": "auto",
    # Self-hosted (neura-media) free-tier model choices.
    "free_whisper_size": "base", "free_caption_model": "microsoft/Florence-2-base",
}


class MediaConfig(BaseModel):
    enabled: bool | None = None
    image: bool | None = None
    audio: bool | None = None
    video: bool | None = None
    vision_provider: str | None = None  # deepinfra | atlascloud
    vision_model: str | None = None     # paid vision-caption + OCR model (Qwen-VL)
    stt_provider: str | None = None     # deepinfra (only provider with a Whisper/STT model)
    stt_model: str | None = None        # paid speech-to-text model (whisper-large-v3)
    engine: str | None = None           # auto | free | paid
    free_whisper_size: str | None = None    # tiny|base|small|medium|large-v3 (self-hosted)
    free_caption_model: str | None = None   # Florence-2 / Moondream2 (self-hosted)


@router.get("/admin/media")
async def get_media(_: Principal = Depends(require_admin)) -> dict:
    """Current multimodal crawler config (per-modality switches + vision/STT models)."""
    return {**_MEDIA_DEFAULTS, **(await billing_mod.get_setting("media", {}) or {})}


@router.post("/admin/media")
async def set_media(req: MediaConfig, _: Principal = Depends(require_admin)) -> dict:
    """Admin: enable/disable each modality + pick the vision/STT models (no deploy needed)."""
    cur = {**_MEDIA_DEFAULTS, **(await billing_mod.get_setting("media", {}) or {})}
    for k, v in req.model_dump().items():
        if v is not None:
            cur[k] = v
    await billing_mod.set_setting("media", cur)
    return {"ok": True, "media": cur}


# ---- Grow extraction mode (raw web text vs LLM Q&A extraction) ----
_GROW_DEFAULTS = {"extract_mode": "raw", "scrape_full": True, "node_chars": 4000, "embed_chars": 1000,
                  "search_provider": "searxng", "tavily_raw_content": False, "searxng_url": "",
                  "enriched_results": 30}


class GrowConfig(BaseModel):
    extract_mode: str | None = None   # "raw" = store cleaned web text directly (no LLM); "llm" = mine Q&A
    scrape_full: bool | None = None   # Firecrawl-scrape the full page (vs. the search snippet)
    node_chars: int | None = None     # max chars of cleaned prose stored per raw node
    embed_chars: int | None = None    # chars of content lead folded into the embedding key
    search_provider: str | None = None    # "tavily" | "searxng" — link-discovery provider
    tavily_raw_content: bool | None = None # Tavily only: fetch full page text inline (richer, slower)
    searxng_url: str | None = None         # SearXNG instance base URL (overrides the env default)
    enriched_results: int | None = None    # how many web results to turn into nodes per grow (target count)


@router.get("/admin/grow")
async def get_grow(_: Principal = Depends(require_admin)) -> dict:
    """Current grow mode: 'raw' stores web text directly as nodes (no extraction LLM — cheap),
    'llm' mines Q&A pairs with the extraction model. Read-time retrieval (Qwen) is unaffected."""
    return {**_GROW_DEFAULTS, **(await billing_mod.get_setting("grow", {}) or {})}


@router.post("/admin/grow")
async def set_grow(req: GrowConfig, _: Principal = Depends(require_admin)) -> dict:
    """Admin: switch grow between raw (no-LLM, cheap) and llm (Q&A extraction) + tune raw params. No deploy."""
    cur = {**_GROW_DEFAULTS, **(await billing_mod.get_setting("grow", {}) or {})}
    for k, v in req.model_dump().items():
        if v is not None:
            cur[k] = v
    if cur.get("extract_mode") not in ("raw", "llm"):
        cur["extract_mode"] = "raw"
    if cur.get("search_provider") not in ("searxng",):
        cur["search_provider"] = "tavily"
    await billing_mod.set_setting("grow", cur)
    return {"ok": True, "grow": cur}


# ---- Read-path synthesis (the free dated-answer LLM) — enable + model, decoupled from query_intent ----
_SYNTHESIS_DEFAULTS = {"enabled": True, "model_provider": None, "model": None}


class SynthesisConfig(BaseModel):
    enabled: bool | None = None          # False → pure retrieval + extractive (NO read-path LLM)
    model_provider: str | None = None    # deepinfra | atlascloud (None → deepinfra)
    model: str | None = None             # None → inherit query_intent model (Qwen3-235B); set a lighter one to go cheaper/faster


@router.get("/admin/synthesis")
async def get_synthesis(_: Principal = Depends(require_admin)) -> dict:
    """Read-path synthesis config: whether the free 'as of <date>' answer runs, and on which model.
    Independent of query_intent — turn it off for a fully LLM-free read path (agents use depth=analysis)."""
    return {**_SYNTHESIS_DEFAULTS, **(await billing_mod.get_setting("synthesis", {}) or {})}


@router.post("/admin/synthesis")
async def set_synthesis(req: SynthesisConfig, _: Principal = Depends(require_admin)) -> dict:
    """Admin: enable/disable read-path synthesis + pick a smaller/faster model (no deploy)."""
    cur = {**_SYNTHESIS_DEFAULTS, **(await billing_mod.get_setting("synthesis", {}) or {})}
    for k, v in req.model_dump().items():
        if v is not None:
            cur[k] = v
    await billing_mod.set_setting("synthesis", cur)
    return {"ok": True, "synthesis": cur}


# ---- Clusters (§7e): list + force LLM relabel ----
class ClusterRelabel(BaseModel):
    all: bool = False           # True → clear all summaries first (force a full re-name)


@router.get("/admin/clusters")
async def list_clusters(_: Principal = Depends(require_admin)) -> dict:
    """All clusters with LLM label/summary, hierarchy, related links, and label status."""
    pool = await get_knowledge_pool()
    rows = await pool.fetch(
        """SELECT cluster_id::text AS cluster_id, label, summary, level,
                  parent_cluster_id::text AS parent_cluster_id, member_count,
                  related_clusters, labeled_at, labeled_member_count, updated_at
           FROM sb_clusters ORDER BY level DESC, member_count DESC""")
    out = []
    for r in rows:
        d = dict(r)
        rc = d.get("related_clusters")
        d["related_clusters"] = json.loads(rc) if isinstance(rc, str) else (rc or [])
        out.append(d)
    pending = sum(1 for r in rows if r["summary"] is None and r["member_count"] > 0)
    return {"clusters": out, "count": len(out), "pending_label": pending}


@router.post("/admin/clusters/relabel")
async def relabel_clusters(req: ClusterRelabel, _: Principal = Depends(require_admin)) -> dict:
    """Force the LLM to (re)name clusters. all=true clears every summary first (full re-name);
    otherwise only clusters currently missing a summary are named. Runs synchronously here."""
    import cluster_labeler
    pool = await get_knowledge_pool()
    if req.all:
        await pool.execute("UPDATE sb_clusters SET summary=NULL")
    named = 0
    while True:
        n = await cluster_labeler.label_pending()
        named += n
        if n == 0:
            break
    await cluster_labeler.refresh_paths()
    return {"ok": True, "named": named}


# ---- Auto-growth crawler config (Start/Pause + knobs) + cost-audit log ----
_GROWTH_DEFAULTS = {
    "enabled": False, "interval_seconds": 20, "daily_node_cap": 1000,
    "max_results": 5, "max_nodes_per_run": 30, "tavily_cost_per_call": 0.01, "seed_topics": [],
}


class GrowthConfig(BaseModel):
    enabled: bool | None = None
    interval_seconds: int | None = None
    daily_node_cap: int | None = None
    max_results: int | None = None
    max_nodes_per_run: int | None = None
    tavily_cost_per_call: float | None = None
    seed_topics: list[str] | None = None


@router.get("/admin/growth")
async def get_growth(_: Principal = Depends(require_admin)) -> dict:
    """Current auto-growth config (Start/Pause flag + knobs)."""
    cfg = await billing_mod.get_setting("growth", {})
    return {**_GROWTH_DEFAULTS, **(cfg or {})}


@router.post("/admin/growth")
async def set_growth(req: GrowthConfig, _: Principal = Depends(require_admin)) -> dict:
    """Admin: pause/resume + tune the crawler. Only provided fields change (the worker
    reads this every cycle, so changes take effect with no deploy)."""
    cur = {**_GROWTH_DEFAULTS, **(await billing_mod.get_setting("growth", {}) or {})}
    for k, v in req.model_dump().items():
        if v is not None:
            cur[k] = v
    await billing_mod.set_setting("growth", cur)
    return {"ok": True, "growth": cur}


# ---- Scheduled analytics rebuild (PageRank + clusters + LOD macro layer) ----
_ANALYTICS_DEFAULTS = {
    "enabled": False, "interval_seconds": 1800, "build_edges": True, "always_rebuild": False,
}


class AnalyticsConfig(BaseModel):
    enabled: bool | None = None
    interval_seconds: int | None = None
    build_edges: bool | None = None
    always_rebuild: bool | None = None


@router.get("/admin/analytics_rebuild")
async def get_analytics_rebuild(_: Principal = Depends(require_admin)) -> dict:
    """Current scheduled-analytics config + last-run status (Start/Pause + interval)."""
    cfg = {**_ANALYTICS_DEFAULTS, **(await billing_mod.get_setting("analytics", {}) or {})}
    try:
        import analytics_worker
        cfg["status"] = analytics_worker.status()
    except Exception:
        cfg["status"] = {}
    return cfg


@router.post("/admin/analytics_rebuild")
async def set_analytics_rebuild(req: AnalyticsConfig, _: Principal = Depends(require_admin)) -> dict:
    """Admin: pause/resume + tune the scheduled PageRank/cluster rebuild. Only provided fields
    change (the worker reads this every cycle, so changes take effect with no deploy)."""
    cur = {**_ANALYTICS_DEFAULTS, **(await billing_mod.get_setting("analytics", {}) or {})}
    for k, v in req.model_dump().items():
        if v is not None:
            cur[k] = v
    await billing_mod.set_setting("analytics", cur)
    return {"ok": True, "analytics": cur}


# ---- Keep-warm worker (defeats serverless cold starts) ----
_WARMUP_DEFAULTS = {
    "enabled": False, "interval_seconds": 180, "warm_extraction": True, "targets": [],
}


class WarmupConfig(BaseModel):
    enabled: bool | None = None
    interval_seconds: int | None = None
    warm_extraction: bool | None = None
    targets: list | None = None      # [{provider, model}] interactive/subscription models to keep warm


@router.get("/admin/warmup")
async def get_warmup(_: Principal = Depends(require_admin)) -> dict:
    """Current keep-warm config + last-ping status + cumulative cost audit (Start/Pause + interval
    + targets). Cost is summed from the audit log (trigger='warmup') — all-time + today."""
    cfg = {**_WARMUP_DEFAULTS, **(await billing_mod.get_setting("warmup", {}) or {})}
    try:
        import warmup_worker
        cfg["status"] = warmup_worker.status()
    except Exception:
        cfg["status"] = {}
    try:
        pool = await get_pool()
        agg = await pool.fetchrow(
            """SELECT COALESCE(SUM(total_cost),0) AS cost_all,
                      COALESCE(SUM(total_tokens),0) AS tokens_all,
                      COUNT(*) AS cycles_all,
                      COALESCE(SUM(total_cost)   FILTER (WHERE started_at::date=CURRENT_DATE),0) AS cost_today,
                      COALESCE(SUM(total_tokens) FILTER (WHERE started_at::date=CURRENT_DATE),0) AS tokens_today,
                      COUNT(*) FILTER (WHERE started_at::date=CURRENT_DATE) AS cycles_today,
                      MAX(started_at) AS last_at
               FROM sb_growth_log WHERE trigger='warmup'""")
        a = dict(agg) if agg else {}
        # Project the daily run-rate from the configured interval (audit may be young).
        per_day = (86400.0 / max(1, int(cfg.get("interval_seconds") or 180)))
        cost_today = float(a.get("cost_today") or 0)
        cycles_today = int(a.get("cycles_today") or 0)
        avg_cycle = (cost_today / cycles_today) if cycles_today else (
            (float(a.get("cost_all") or 0) / int(a.get("cycles_all") or 1)) if a.get("cycles_all") else 0.0)
        cfg["cost"] = {
            "cost_all": float(a.get("cost_all") or 0), "tokens_all": int(a.get("tokens_all") or 0),
            "cycles_all": int(a.get("cycles_all") or 0),
            "cost_today": cost_today, "tokens_today": int(a.get("tokens_today") or 0),
            "cycles_today": cycles_today,
            "last_at": a.get("last_at").isoformat() if a.get("last_at") else None,
            "projected_monthly": round(avg_cycle * per_day * 30, 4),
        }
    except Exception:
        cfg["cost"] = {}
    return cfg


@router.post("/admin/warmup")
async def set_warmup(req: WarmupConfig, _: Principal = Depends(require_admin)) -> dict:
    """Admin: pause/resume + tune the keep-warm pinger. Only provided fields change (the worker
    reads this every cycle, so changes take effect with no deploy)."""
    cur = {**_WARMUP_DEFAULTS, **(await billing_mod.get_setting("warmup", {}) or {})}
    for k, v in req.model_dump().items():
        if v is not None:
            cur[k] = v
    await billing_mod.set_setting("warmup", cur)
    return {"ok": True, "warmup": cur}


@router.get("/admin/growth/log")
async def growth_log(limit: int = 50, _: Principal = Depends(require_admin)) -> dict:
    """Recent crawl runs + spend totals (the separate cost-audit layer)."""
    limit = max(1, min(int(limit), 200))
    pool = await get_pool()
    # Crawler audit only — keep-warm pings (trigger='warmup') are audited separately under /admin/warmup
    # so they don't bury the crawl runs or inflate growth spend.
    rows = await pool.fetch(
        """SELECT log_id, trigger, source, query, provider, model, tavily_calls, tavily_cost,
                  llm_calls, input_tokens, output_tokens, total_tokens, llm_cost, total_cost,
                  sources_found, nodes_created, status, error, duration_ms, started_at
           FROM sb_growth_log WHERE trigger <> 'warmup' ORDER BY started_at DESC LIMIT $1""", limit)
    totals = await pool.fetchrow(
        """SELECT COALESCE(SUM(total_cost),0) AS cost_all, COALESCE(SUM(nodes_created),0) AS nodes_all,
                  COUNT(*) AS runs_all,
                  COALESCE(SUM(total_cost) FILTER (WHERE started_at::date=CURRENT_DATE),0) AS cost_today,
                  COALESCE(SUM(nodes_created) FILTER (WHERE started_at::date=CURRENT_DATE),0) AS nodes_today
           FROM sb_growth_log WHERE trigger <> 'warmup'""")

    def _row(r):
        d = dict(r)
        d["log_id"] = str(d["log_id"])
        for k in ("tavily_cost", "llm_cost", "total_cost"):
            d[k] = float(d[k]) if d.get(k) is not None else 0.0
        if d.get("started_at") is not None:
            d["started_at"] = d["started_at"].isoformat()
        return d

    t = dict(totals) if totals else {}
    return {
        "runs": [_row(r) for r in rows],
        "totals": {
            "cost_all": float(t.get("cost_all") or 0), "nodes_all": int(t.get("nodes_all") or 0),
            "runs_all": int(t.get("runs_all") or 0),
            "cost_today": float(t.get("cost_today") or 0), "nodes_today": int(t.get("nodes_today") or 0),
        },
    }
