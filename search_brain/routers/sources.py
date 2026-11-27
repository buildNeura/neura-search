"""
Source snapshots (MH2) + link-health admin.

A citation always resolves: GET /brain/sources/{id}/snapshot serves the cached clean text
(MinIO, falling back to the stored chunks) even if the live URL 404s. Plus admin config/run for
the periodic link-health checker.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from database import get_knowledge_pool
from auth import current_principal, require_admin, Principal
import link_health
import refresh_worker
import feed_worker

router = APIRouter(prefix="/brain", tags=["sources"])


def _source_visible(row, viewer) -> bool:
    if row["visibility"] == "public":
        return True
    return bool(viewer.tenant_id) and str(row["tenant_id"]) == str(viewer.tenant_id)


@router.get("/sources/{source_id}/snapshot")
async def snapshot(source_id: str, principal: Principal = Depends(current_principal)) -> dict:
    """Cached clean-text snapshot of a source (resolves even if the live page is dead). MH2."""
    kpool = await get_knowledge_pool()
    row = await kpool.fetchrow(
        "SELECT source_id::text AS id, url, title, clean_text_ref, tenant_id::text AS tenant_id, "
        "visibility, index_status FROM sb_sources WHERE source_id=$1::uuid", source_id)
    if not row:
        raise HTTPException(status_code=404, detail="Source not found or not visible.")
    # A source's raw page is only as private as the tightest node that cites it. A company-scope
    # source can back a node restricted to specific roles/users, so a plain tenant check (M6) would
    # leak that page to any same-tenant member. Public sources stay freely citable; for anything
    # else, require that the viewer can actually SEE a node citing this source under FULL node-level
    # visibility (tenant + role + account), reusing the same sql_clause the graph uses.
    if row["visibility"] != "public":
        from permissions.visibility import sql_clause
        clause, params = sql_clause(principal.viewer, next_param_idx=2)
        visible = await kpool.fetchval(
            f"SELECT 1 FROM sb_qa_nodes WHERE source_id=$1::uuid AND {clause} LIMIT 1",
            source_id, *params)
        if not visible:
            raise HTTPException(status_code=404, detail="Source not found or not visible.")
    text = ""
    if row["clean_text_ref"]:
        try:
            from clients import minio_client
            text = minio_client.get_text(row["clean_text_ref"])
        except Exception:
            text = ""
    if not text:                                   # fallback: reconstruct from stored chunks
        chunks = await kpool.fetch(
            "SELECT text FROM sb_source_chunks WHERE source_id=$1::uuid ORDER BY ordinal", source_id)
        text = "".join(c["text"] for c in chunks)
    return {"source_id": row["id"], "url": row["url"], "title": row["title"],
            "live_status": row["index_status"], "snapshot": text}


# ---- link-health admin (MH2) ----
class LinkCheckConfig(BaseModel):
    enabled: bool | None = None
    interval_seconds: int | None = None
    batch: int | None = None
    stale_hours: int | None = None


@router.get("/admin/linkcheck")
async def get_linkcheck(_: Principal = Depends(require_admin)) -> dict:
    import billing as billing_mod
    cfg = {**link_health.DEFAULTS, **(await billing_mod.get_setting("linkcheck", {}) or {})}
    return {"config": cfg, "status": link_health.status()}


@router.post("/admin/linkcheck")
async def set_linkcheck(req: LinkCheckConfig, _: Principal = Depends(require_admin)) -> dict:
    import billing as billing_mod
    cur = {**link_health.DEFAULTS, **(await billing_mod.get_setting("linkcheck", {}) or {})}
    for k, v in req.model_dump().items():
        if v is not None:
            cur[k] = v
    await billing_mod.set_setting("linkcheck", cur)
    return {"ok": True, "linkcheck": cur}


@router.post("/admin/linkcheck/run")
async def run_linkcheck(limit: int = 50, _: Principal = Depends(require_admin)) -> dict:
    """Run one link-health batch now (manual)."""
    return await link_health.check_batch(limit=max(1, min(int(limit), 500)))


# ---- freshness / re-extract admin (adaptive re-crawl) ----
class RefreshConfig(BaseModel):
    enabled: bool | None = None
    interval_seconds: int | None = None      # max wake-up gap; loop wakes sooner when a source is due
    batch_size: int | None = None            # sources re-checked per wake-up
    min_hours: float | None = None           # hottest pages converge here (set < 1.0 for near-real-time)
    max_hours: float | None = None           # stable pages back off to this
    base_hours: float | None = None          # starting cadence for a first-seen source
    demand_gate: bool | None = None          # F5: only demand-live sources stay on the schedule
    demand_days: int | None = None           # how long a serve keeps a source demand-live
    conditional_get: bool | None = None      # probe with HTTP validators before a full re-download
    blob_reextract_on_tiled: bool | None = None  # True restores the pre-2026-07-25 double extract


@router.get("/admin/refresh")
async def get_refresh(_: Principal = Depends(require_admin)) -> dict:
    import billing as billing_mod
    cfg = {**refresh_worker.REFRESH_DEFAULTS, **(await billing_mod.get_setting("refresh", {}) or {})}
    return {"config": cfg, "status": refresh_worker.status()}


@router.post("/admin/refresh")
async def set_refresh(req: RefreshConfig, _: Principal = Depends(require_admin)) -> dict:
    import billing as billing_mod
    cur = {**refresh_worker.REFRESH_DEFAULTS, **(await billing_mod.get_setting("refresh", {}) or {})}
    for k, v in req.model_dump().items():
        if v is not None:
            cur[k] = v
    await billing_mod.set_setting("refresh", cur)
    return {"ok": True, "refresh": cur}


@router.post("/admin/refresh/run")
async def run_refresh(limit: int = 8, _: Principal = Depends(require_admin)) -> dict:
    """Run one adaptive freshness/re-extract batch now (manual): re-checks the most-due sources."""
    cfg = {**refresh_worker.REFRESH_DEFAULTS, **(await __import__("billing").get_setting("refresh", {}) or {})}
    return await refresh_worker.refresh_batch(limit=max(1, min(int(limit), 50)), cfg=cfg)


@router.get("/admin/fetch-stats")
async def get_fetch_stats(days: int = 30, _: Principal = Depends(require_admin)) -> dict:
    """Per-day fetch meter (sb_fetch_stats): fetches/bytes/renders by via. `fc_render` rows ride
    the residential proxy (price by renders × ~0.5-1.5 MB wire); `probe_304` rows are conditional-
    GET saves — full re-downloads that did NOT happen. Empty until the first metered fetch."""
    import fetch_meter
    return {"days": max(1, min(int(days), 365)), "rows": await fetch_meter.summary(days)}


# ---- push-signal feeds admin (RSS / Atom / news-sitemap → near-real-time freshness) ----
class FeedsConfig(BaseModel):
    enabled: bool | None = None
    interval_seconds: int | None = None      # how often to poll feeds (cheap; 304 when nothing's new)
    max_items_per_feed: int | None = None
    max_new_per_cycle: int | None = None     # cap brand-new article ingests per cycle (LLM-cost guard)
    fresh_only_hours: float | None = None    # ignore feed items older than this
    autodiscover: bool | None = None
    autodiscover_every: int | None = None
    max_discover_domains: int | None = None


class AddFeed(BaseModel):
    url: str
    kind: str | None = None                  # rss | atom | sitemap (auto-defaults to rss)


@router.get("/admin/feeds")
async def get_feeds(_: Principal = Depends(require_admin)) -> dict:
    import billing as billing_mod
    cfg = {**feed_worker.FEED_DEFAULTS, **(await billing_mod.get_setting("feeds", {}) or {})}
    kpool = await get_knowledge_pool()
    rows = await kpool.fetch(
        "SELECT feed_id::text AS id, url, kind, source_domain, enabled, last_status, "
        "last_polled_at, items_seen, new_urls, added_by, error FROM sb_feeds "
        "ORDER BY last_polled_at DESC NULLS LAST LIMIT 500")
    total = await kpool.fetchval("SELECT COUNT(*) FROM sb_feeds")
    return {"config": cfg, "status": feed_worker.status(), "total": int(total or 0),
            "feeds": [dict(r) for r in rows]}


@router.post("/admin/feeds")
async def set_feeds(req: FeedsConfig, _: Principal = Depends(require_admin)) -> dict:
    import billing as billing_mod
    cur = {**feed_worker.FEED_DEFAULTS, **(await billing_mod.get_setting("feeds", {}) or {})}
    for k, v in req.model_dump().items():
        if v is not None:
            cur[k] = v
    await billing_mod.set_setting("feeds", cur)
    return {"ok": True, "feeds": cur}


@router.post("/admin/feeds/add")
async def add_feed(req: AddFeed, _: Principal = Depends(require_admin)) -> dict:
    """Manually register a feed/sitemap URL."""
    kpool = await get_knowledge_pool()
    ok = await feed_worker._add_feed(kpool, req.url.strip(), (req.kind or "rss"), added_by="admin")
    return {"ok": True, "added": ok}


@router.post("/admin/feeds/discover")
async def discover_feeds(max_domains: int = 20, _: Principal = Depends(require_admin)) -> dict:
    """Auto-discover feeds for the domains we already hold sources for (robots.txt + homepage)."""
    return {"added": await feed_worker.discover_feeds(max_domains=max(1, min(int(max_domains), 200)))}


@router.post("/admin/feeds/run")
async def run_feeds(_: Principal = Depends(require_admin)) -> dict:
    """Poll all enabled feeds once now (manual)."""
    return await feed_worker.poll_once()


# ---- query understanding (temporal intent + freshness routing) admin ----
class QueryIntentConfig(BaseModel):
    enabled: bool | None = None
    llm_fallback: bool | None = None            # use the server-funded model for ambiguous queries
    model_provider: str | None = None           # deepinfra | atlascloud (None → deepinfra)
    model: str | None = None                    # e.g. Qwen/Qwen3-235B-A22B-Instruct-2507
    qdf_grow_threshold: float | None = None
    llm_fallback_daily_cap_per_ip: int | None = None
    cache_ttl_seconds: int | None = None
    tolerance_days: dict | None = None          # {time_sensitive,informational,navigational,evergreen}


@router.get("/admin/query_intent")
async def get_query_intent(_: Principal = Depends(require_admin)) -> dict:
    import billing as billing_mod
    from retrieval import query_intent as qi
    cfg = {**qi.QUERY_INTENT_DEFAULTS, **(await billing_mod.get_setting("query_intent", {}) or {})}
    return {"config": cfg}


@router.post("/admin/query_intent")
async def set_query_intent(req: QueryIntentConfig, _: Principal = Depends(require_admin)) -> dict:
    import billing as billing_mod
    from retrieval import query_intent as qi
    cur = {**qi.QUERY_INTENT_DEFAULTS, **(await billing_mod.get_setting("query_intent", {}) or {})}
    for k, v in req.model_dump().items():
        if v is not None:
            cur[k] = v
    await billing_mod.set_setting("query_intent", cur)
    return {"ok": True, "query_intent": cur}


# ---- image handling admin ----
class ImagesConfig(BaseModel):
    capture: bool | None = None
    max_per_node: int | None = None
    caption: bool | None = None                 # vision-caption the lead image (costs vision tokens)


@router.get("/admin/images")
async def get_images(_: Principal = Depends(require_admin)) -> dict:
    import billing as billing_mod
    from graphs import web_growth_graph as wg
    cfg = {**wg.IMAGES_DEFAULTS, **(await billing_mod.get_setting("images", {}) or {})}
    return {"config": cfg}


@router.post("/admin/images")
async def set_images(req: ImagesConfig, _: Principal = Depends(require_admin)) -> dict:
    import billing as billing_mod
    from graphs import web_growth_graph as wg
    cur = {**wg.IMAGES_DEFAULTS, **(await billing_mod.get_setting("images", {}) or {})}
    for k, v in req.model_dump().items():
        if v is not None:
            cur[k] = v
    await billing_mod.set_setting("images", cur)
    return {"ok": True, "images": cur}


# ---- domain-authority tiers: classify web nodes by source-domain reputation ----
# Admins extend/override the curated defaults per-domain; tier1 is a downgrade list. The classifier
# (graph.authority) is applied at node creation for origin="system" web nodes; this just tunes it.
class AuthorityDomainsConfig(BaseModel):
    tier3: list[str] | None = None   # authoritative: gov/edu/standards/journals
    tier2: list[str] | None = None   # reputable: major reference/press/vendor docs
    tier1: list[str] | None = None   # force-downgrade to general web (wins over tier2/tier3)


@router.get("/admin/authority_domains")
async def get_authority_domains(_: Principal = Depends(require_admin)) -> dict:
    import billing as billing_mod
    from graph import authority
    cfg = {"tier3": [], "tier2": [], "tier1": [], **(await billing_mod.get_setting("authority_domains", {}) or {})}
    return {"config": cfg, "curated": {"tier3": sorted(authority._T3_DOMAINS), "tier2": sorted(authority._T2_DOMAINS),
            "tier3_tld": list(authority._T3_SUFFIX) + list(authority._T3_PART)}}


@router.post("/admin/authority_domains")
async def set_authority_domains(req: AuthorityDomainsConfig, _: Principal = Depends(require_admin)) -> dict:
    import billing as billing_mod
    from graph import authority
    cur = {"tier3": [], "tier2": [], "tier1": [], **(await billing_mod.get_setting("authority_domains", {}) or {})}
    for k, v in req.model_dump().items():
        if v is not None:
            cur[k] = [str(d).strip().lower() for d in v if str(d).strip()]
    await billing_mod.set_setting("authority_domains", cur)
    authority.invalidate_cache()
    return {"ok": True, "authority_domains": cur}


@router.post("/admin/authority_domains/reclassify")
async def reclassify_authority(_: Principal = Depends(require_admin)) -> dict:
    """One-off: re-derive authority_tier from each web node's source domain + recompute authority_score."""
    from graph import authority
    return await authority.reclassify_tiers()


# ---- zero-LLM insight segmenter (eager page→insight nodes) ----
class InsightConfig(BaseModel):
    enabled: bool | None = None
    interval_seconds: int | None = None
    batch_size: int | None = None
    min_answer_chars: int | None = None
    max_insights_per_page: int | None = None
    min_passage_chars: int | None = None
    max_passage_chars: int | None = None


@router.get("/admin/insights")
async def get_insights(_: Principal = Depends(require_admin)) -> dict:
    import billing as billing_mod
    import insight_worker
    cfg = {**insight_worker.INSIGHT_DEFAULTS, **(await billing_mod.get_setting("insights", {}) or {})}
    return {"config": cfg, "status": insight_worker.status()}


@router.post("/admin/insights")
async def set_insights(req: InsightConfig, _: Principal = Depends(require_admin)) -> dict:
    import billing as billing_mod
    import insight_worker
    cur = {**insight_worker.INSIGHT_DEFAULTS, **(await billing_mod.get_setting("insights", {}) or {})}
    for k, v in req.model_dump().items():
        if v is not None:
            cur[k] = v
    await billing_mod.set_setting("insights", cur)
    return {"ok": True, "insights": cur}


@router.post("/admin/insights/run")
async def run_insights(limit: int = 5, _: Principal = Depends(require_admin)) -> dict:
    import insight_worker
    return await insight_worker.segment_batch(limit=limit)
