"""
Adaptive (change-rate-aware) freshness / re-extract worker (background loop).

This is Neura's version of Google's adaptive crawl: we don't re-crawl every source on the same
flat cadence — each source carries its OWN re-crawl interval that we tune to its observed change
rate. On each due re-check we detect change cheaply via a content-hash diff, and:
  • UNCHANGED → bump freshness (sb_sources.last_seen_at + citing nodes' last_verified_at) AND
    DOUBLE the interval (back off — this page is stable, check it less often). Costs ~one scrape,
    zero LLM tokens.
  • CHANGED  → re-extract Q&A, create fresh nodes, SUPERSEDE the old nodes from that URL
    (bi-temporal valid_to + superseded_by → retrieval updates without duplicating, NH2 "as of"
    history preserved) AND HALVE the interval (crawl sooner — this page is hot).
So a news/prices page that changes on every visit converges to `min_hours` (set this below 1.0,
e.g. 0.1 = 6 min, for near-real-time), while an "About" page drifts out to `max_hours`. The loop
also sleeps only until the next source is actually due, so sub-hour intervals are honored without
busy-looping.

Selection is by `next_crawl_at` (due-first), NOT a global staleness window. New/never-scheduled
sources (next_crawl_at IS NULL) are treated as due-now and get seeded from `base_hours` on first
check. Gated + paused-by-default via sb_settings("refresh") (admin Start/Pause) and cost-metered
through the admin extraction model. (Freshness DECAY in ranking lives in
retrieval/hybrid._curation_boosts.)
"""
from __future__ import annotations

import asyncio
import uuid
from typing import Optional

from loguru import logger

from database import get_knowledge_pool
import billing as billing_mod
import growth_audit
from clients import firecrawl
from generation.extract import extract_qa
from graph.nodes import create_node, set_node_status
from graph import edges as edges_mod
from graph import analytics as analytics_mod
from models import CreateNodeRequest

REFRESH_DEFAULTS = {
    "enabled": False,          # admin Start/Pause
    "interval_seconds": 3600,  # MAX time between wake-ups; the loop wakes sooner if a source is due
    "batch_size": 8,           # sources re-checked per wake-up
    "min_hours": 1.0,          # hottest pages converge here — set < 1.0 (e.g. 0.1 = 6 min) for news
    "max_hours": 720.0,        # stable pages back off to this (30 days)
    "base_hours": 24.0,        # starting cadence for a source seen for the first time
    # F5 DEMAND-EVICTION GATE (cost-floor finding F5): without it, the 720h AIMD cap means EVERY
    # corpus page re-fetches at least monthly once this worker is on — a corpus-sized fetch floor
    # (~$100k+/mo at 10B pages). With the gate, only sources with DEMAND stay on the schedule:
    # a node SERVED in the last `demand_days` (last_served_at, stamped by graph.nodes.bump_usage)
    # or a node CREATED in that window (grow-on-miss creation IS demand — the page was fetched
    # because a query needed it). Cold sources simply stop being selected — nothing is deleted;
    # snapshots + nodes stay, and a future serve re-arms the source automatically because the
    # selection also picks up past-due sources the moment they become demand-live again.
    "demand_gate": True,       # master switch — False restores the old refresh-everything behavior
    "demand_days": 30,         # how long a serve keeps a source on the recrawl schedule
    # CONDITIONAL GET (cost audit 2026-07-25 §9.2 item 1): before this, EVERY due re-check was a
    # full re-download (sometimes a rendered one) even when the page hadn't changed. The probe
    # asks the origin "changed since last time?" with the stored HTTP validators (ETag /
    # Last-Modified) — a 304 answer costs a few hundred bytes instead of a full scrape. Validators
    # are harvested opportunistically (many origins don't send them; those keep the old path —
    # the content-hash gate below still catches unchanged bodies after download).
    "conditional_get": True,
    # DOUBLE-PAY FIX (cost audit 2026-07-25 §9.2 item 4): a CHANGED tiled source used to run the
    # delta retile AND the full blob extract_qa + re-embed of every pair. For sources that have
    # para nodes, the in-place retile IS the content update (unchanged paras keep their qa_id and
    # embeddings; new paras mint; disappeared ones retire) — the blob re-extract on top re-created
    # and re-embedded everything a second time. True restores the old double behavior.
    "blob_reextract_on_tiled": False,
}

_task: Optional[asyncio.Task] = None
_stop = asyncio.Event()
_last_status = {"running": False, "last_at": None, "checked": 0, "changed": 0,
                "superseded": 0, "created": 0, "next_due_at": None}

_FILLED_FIELDS = ["question", "answer", "label", "hover_sentence", "topic", "entities"]


_SCHEMA_DDL = """
ALTER TABLE sb_sources ADD COLUMN IF NOT EXISTS recrawl_interval_hours DOUBLE PRECISION;
ALTER TABLE sb_sources ADD COLUMN IF NOT EXISTS next_crawl_at TIMESTAMPTZ;
ALTER TABLE sb_sources ADD COLUMN IF NOT EXISTS check_count INT DEFAULT 0;
ALTER TABLE sb_sources ADD COLUMN IF NOT EXISTS change_count INT DEFAULT 0;
CREATE INDEX IF NOT EXISTS idx_sb_sources_next_crawl ON sb_sources(next_crawl_at);
ALTER TABLE sb_qa_nodes ADD COLUMN IF NOT EXISTS last_served_at TIMESTAMPTZ;
CREATE INDEX IF NOT EXISTS idx_sb_qa_nodes_src_served ON sb_qa_nodes(source_id, last_served_at DESC);
ALTER TABLE sb_sources ADD COLUMN IF NOT EXISTS http_etag TEXT;
ALTER TABLE sb_sources ADD COLUMN IF NOT EXISTS http_last_modified TEXT;
"""


def _demand_clause(cfg: dict, param_idx: int) -> tuple[str, list]:
    """SQL fragment gating a source on recent DEMAND (F5) + its params. Empty when the gate is off.
    A source is demand-live iff one of its ACTIVE nodes was SERVED (last_served_at) or CREATED
    within the window — creation counts because grow-on-miss only fetches pages a query needed."""
    if not cfg.get("demand_gate", True):
        return "", []
    days = max(1, min(3650, int(cfg.get("demand_days", 30) or 30)))
    frag = (f" AND EXISTS (SELECT 1 FROM sb_qa_nodes n WHERE n.source_id = sb_sources.source_id "
            f"AND n.status='active' AND (n.last_served_at > NOW() - make_interval(days => ${param_idx}) "
            f"OR n.created_at > NOW() - make_interval(days => ${param_idx})))")
    return frag, [days]


async def ensure_schema() -> None:
    """Idempotently add the adaptive re-crawl columns (covers existing prod DBs, where brain_init
    only runs on a fresh volume). Called at startup; safe to call repeatedly."""
    kpool = await get_knowledge_pool()
    async with kpool.acquire() as conn:
        await conn.execute(_SCHEMA_DDL)


async def _cfg() -> dict:
    c = await billing_mod.get_setting("refresh", {})
    return {**REFRESH_DEFAULTS, **(c or {})}


def next_interval(prev_hours: Optional[float], changed: bool,
                  min_hours: float, max_hours: float, base_hours: float) -> float:
    """AIMD-style adaptive cadence. First check (prev is NULL/<=0) starts from base_hours;
    thereafter HALVE on change (crawl sooner), DOUBLE when unchanged (back off), clamped to
    [min_hours, max_hours]."""
    prev = prev_hours if (prev_hours and prev_hours > 0) else base_hours
    nxt = prev * 0.5 if changed else prev * 2.0
    return max(min_hours, min(max_hours, nxt))


async def _reschedule(kpool, source_id: str, prev_interval: Optional[float], changed: bool,
                      cfg: dict) -> None:
    """Set the source's next adaptive interval + next_crawl_at and bump change-rate counters."""
    nxt = next_interval(prev_interval, changed,
                        float(cfg.get("min_hours", 1.0)), float(cfg.get("max_hours", 720.0)),
                        float(cfg.get("base_hours", 24.0)))
    await kpool.execute(
        "UPDATE sb_sources SET recrawl_interval_hours=$2, "
        "next_crawl_at = NOW() + make_interval(secs => $3), "
        "check_count = COALESCE(check_count,0) + 1, "
        "change_count = COALESCE(change_count,0) + $4 "
        "WHERE source_id=$1::uuid",
        source_id, nxt, int(nxt * 3600), 1 if changed else 0)


async def _conditional_probe(url: str, etag: Optional[str],
                             last_modified: Optional[str]) -> tuple[str, Optional[str], Optional[str]]:
    """Cheap "did it change?" check before the full re-download (conditional GET).
    Returns (verdict, new_etag, new_last_modified); verdict is 'unchanged' or 'maybe_changed'.
    With stored validators: a conditional GET whose body is never read — 304 (or an identical
    ETag on 200) proves unchanged for a few hundred bytes. Without validators: a HEAD to harvest
    them for next time. Fail-open: any error/timeout → 'maybe_changed' (the full scrape +
    content-hash gate remain the source of truth). Polite like every fetch (crawl_policy): a
    page robots.txt now disallows is not probed, and its scrape is refused the same way."""
    import crawl_policy
    cond = {}
    if etag:
        cond["If-None-Match"] = etag
    if last_modified:
        cond["If-Modified-Since"] = last_modified
    try:
        if cond:
            resp = await crawl_policy.fetch(url, extra_headers=cond, timeout=10.0, max_bytes=0)
            ne = resp.headers.get("etag")
            nl = resp.headers.get("last-modified")
            if resp.status == 304:
                return "unchanged", etag, last_modified
            if resp.status == 200 and etag and ne and ne == etag:
                return "unchanged", ne, nl or last_modified   # origin ignored the validator but the ETag matches
            return "maybe_changed", ne, nl
        resp = await crawl_policy.fetch(url, method="HEAD", timeout=10.0)
        return "maybe_changed", resp.headers.get("etag"), resp.headers.get("last-modified")
    except Exception:
        return "maybe_changed", None, None


async def _refresh_one(kpool, r, eplan, cfg: dict) -> dict:
    """Re-check one due source: conditional probe → scrape → hash-diff → (delta retile, or
    re-extract + supersede for legacy blob sources, on change) → adaptive reschedule. Returns
    per-source counters. Always reschedules so the source can't get stuck due-forever."""
    url = r["url"]
    sid = r["id"]
    prev_interval = r.get("interval_hours")
    out = {"changed": 0, "superseded": 0, "created": 0}

    # Conditional GET first: a 304 (or matching ETag) settles "unchanged" for ~bytes instead of a
    # full (possibly rendered) re-download.
    new_etag = new_lm = None
    if cfg.get("conditional_get", True):
        verdict, new_etag, new_lm = await _conditional_probe(
            url, r.get("http_etag"), r.get("http_last_modified"))
        if verdict == "unchanged":
            try:
                import fetch_meter
                fetch_meter.record("probe_304", 500)   # the savings line: a re-download that didn't happen
            except Exception:
                pass
            await kpool.execute("UPDATE sb_sources SET last_seen_at=NOW() WHERE source_id=$1::uuid", sid)
            await kpool.execute(
                "UPDATE sb_qa_nodes SET last_verified_at=NOW() WHERE source_url=$1 AND status='active'", url)
            await _reschedule(kpool, sid, prev_interval, False, cfg)
            return out

    # A scrape/parse failure is treated as "unchanged" → back off (avoid hammering a flaky page).
    report: dict = {}
    try:
        page = await firecrawl.scrape(url, report=report)
    except Exception as e:
        logger.warning(f"refresh: scrape failed {url}: {e}")
        await _reschedule(kpool, sid, prev_interval, False, cfg)
        return out
    if page is None and report.get("why") == "noindex":     # it now asks not to be kept
        from graph.nodes import withdraw_source
        await withdraw_source(url)
        await _reschedule(kpool, sid, prev_interval, False, cfg)
        return out
    md = (page.get("markdown") or page.get("content") or "").strip() if page else ""
    if not md:
        await _reschedule(kpool, sid, prev_interval, False, cfg)
        return out

    # Persist any freshly-harvested HTTP validators so the NEXT re-check can 304 instead of
    # re-downloading (COALESCE: never blank out a stored validator with a missing one).
    if new_etag or new_lm:
        try:
            await kpool.execute(
                "UPDATE sb_sources SET http_etag=COALESCE($2,http_etag), "
                "http_last_modified=COALESCE($3,http_last_modified) WHERE source_id=$1::uuid",
                sid, new_etag, new_lm)
        except Exception:
            pass

    newhash = growth_audit.content_hash(md)
    if newhash == r["content_hash"]:
        # Unchanged → refresh freshness signals and back off the cadence.
        await kpool.execute("UPDATE sb_sources SET last_seen_at=NOW() WHERE source_id=$1::uuid", sid)
        await kpool.execute(
            "UPDATE sb_qa_nodes SET last_verified_at=NOW() WHERE source_url=$1 AND status='active'", url)
        # Backfill the original publish date from the re-scrape's HTML metadata for nodes that never got
        # one (the workbench needs a date on every source) — only fills NULLs, never overwrites.
        _pub = (page or {}).get("published_date")
        if _pub:
            try:
                import datetime as _dtb
                _pd = _dtb.date.fromisoformat(str(_pub)[:10])
                await kpool.execute(
                    "UPDATE sb_qa_nodes SET content_date=$2::date, content_date_p='day' "
                    "WHERE source_url=$1 AND status='active' AND content_date IS NULL", url, _pd)
            except (ValueError, TypeError):
                pass
        await _reschedule(kpool, sid, prev_interval, False, cfg)
        return out

    # Changed → tighten the cadence (changed=True throughout).
    out["changed"] = 1
    # DOUBLE-PAY FIX: a TILED source's content update IS the in-place delta retile — paras matched
    # by para_hash keep their qa_id and embeddings, new paragraphs mint, disappeared ones retire.
    # For those sources the legacy blob path below (full extract_qa + create_node re-embed of every
    # pair + supersede) is a second full payment for the same update, so it is skipped unless the
    # admin explicitly re-enables it (blob_reextract_on_tiled).
    tiled = False
    try:
        import tiling_ingest
        if await tiling_ingest.enabled():
            tiled = bool(await kpool.fetchval(
                "SELECT 1 FROM sb_qa_nodes WHERE source_id=$1::uuid AND node_kind='para' "
                "AND status='active' LIMIT 1", sid))
    except Exception:
        tiled = False
    if tiled and not cfg.get("blob_reextract_on_tiled", False):
        try:
            import tiling_ingest
            await tiling_ingest.maybe_retile(sid, md)   # awaited: it is the content update now
        except Exception as e:
            logger.warning(f"refresh: retile failed for {url}: {e}")
        await kpool.execute(
            "UPDATE sb_sources SET content_hash=$2, last_seen_at=NOW(), crawled_at=NOW() "
            "WHERE source_id=$1::uuid", sid, newhash)
        await _reschedule(kpool, sid, prev_interval, True, cfg)
        return out
    # Legacy (non-tiled) sources: re-extract + supersede as before; retile stays a background
    # no-op-while-dark hook so a mid-rollout source is never stranded.
    try:
        import tiling_ingest
        asyncio.create_task(tiling_ingest.maybe_retile(sid, md))
    except Exception:
        pass
    try:
        pairs, _trunc, usage = await extract_qa(md, page.get("title"), eplan)
    except Exception as e:
        logger.warning(f"refresh: extract failed {url}: {e}")
        await kpool.execute(
            "UPDATE sb_sources SET last_seen_at=NOW(), content_hash=$2 WHERE source_id=$1::uuid", sid, newhash)
        await _reschedule(kpool, sid, prev_interval, True, cfg)
        return out
    if not pairs:
        await kpool.execute(
            "UPDATE sb_sources SET last_seen_at=NOW(), content_hash=$2 WHERE source_id=$1::uuid", sid, newhash)
        await _reschedule(kpool, sid, prev_interval, True, cfg)
        return out

    new_ids: list[str] = []
    for p in pairs:
        creq = CreateNodeRequest(origin="system", visibility="public", source_url=url,
                                 theme=(p.get("topic") or None),
                                 gen_model=getattr(eplan, "model", None),
                                 gen_provider=getattr(eplan, "provider", None),
                                 published_date=(page or {}).get("published_date"))   # scrape publish meta
        filled = {**p, "context": p.get("answer"), "llm_completed_fields": _FILLED_FIELDS}
        try:
            node = await create_node(creq, filled)
            new_ids.append(node["qa_id"])
        except Exception as e:
            logger.error(f"refresh: create_node failed for {url}: {e}")
    if not new_ids:
        await kpool.execute(
            "UPDATE sb_sources SET last_seen_at=NOW(), content_hash=$2 WHERE source_id=$1::uuid", sid, newhash)
        await _reschedule(kpool, sid, prev_interval, True, cfg)
        return out
    out["created"] = len(new_ids)

    # Supersede the old (pre-refresh) active nodes from this URL → new survivor.
    old = await kpool.fetch(
        "SELECT qa_id::text FROM sb_qa_nodes WHERE source_url=$1 AND status='active' "
        "AND NOT (qa_id = ANY($2::uuid[]))", url, new_ids)
    survivor = new_ids[0]
    for o in old:
        try:
            if await set_node_status(o["qa_id"], "superseded", superseded_by=survivor):
                out["superseded"] += 1
        except Exception as e:
            logger.warning(f"refresh: supersede failed {o['qa_id']}: {e}")

    await kpool.execute(
        "UPDATE sb_sources SET content_hash=$2, last_seen_at=NOW(), crawled_at=NOW() WHERE source_id=$1::uuid",
        sid, newhash)
    await _reschedule(kpool, sid, prev_interval, True, cfg)
    if usage and getattr(eplan, "meter", False) and getattr(eplan, "tenant_id", None):
        try:
            await billing_mod.record_usage(eplan.tenant_id, (usage or {}).get("total", 0))
        except Exception:
            pass
    return out


async def refresh_batch(limit: int = 8, cfg: Optional[dict] = None) -> dict:
    """Re-check the sources that are DUE (next_crawl_at <= now, NULLs first); re-extract +
    supersede on change; adaptively reschedule each. Returns {checked, changed, superseded,
    created, next_due_at}."""
    if not firecrawl.available():
        return {"checked": 0, "changed": 0, "superseded": 0, "created": 0, "error": "no scraper configured"}
    cfg = cfg or await _cfg()
    kpool = await get_knowledge_pool()
    _dfrag, _dparams = _demand_clause(cfg, 2)
    rows = await kpool.fetch(
        "SELECT source_id::text AS id, url, content_hash, recrawl_interval_hours AS interval_hours, "
        "http_etag, http_last_modified "
        "FROM sb_sources "
        # web pages only: 'upload' originals and 'connector' items (emails — immutable, behind
        # auth walls) must never be re-scraped — a fetch would return a login page and
        # SUPERSEDE the real nodes with junk. Connector freshness = connector_worker's sync.
        "WHERE url IS NOT NULL AND COALESCE(source_kind,'web') = 'web' "
        "  AND COALESCE(index_status,'') <> 'dead' "
        "  AND (next_crawl_at IS NULL OR next_crawl_at <= NOW()) "
        + _dfrag +
        " ORDER BY next_crawl_at ASC NULLS FIRST, last_seen_at ASC NULLS FIRST LIMIT $1",
        int(limit), *_dparams)
    checked = changed = superseded = created = 0
    eplan = await billing_mod.extraction_plan(None)   # admin extraction model; system (no tenant meter)

    for r in rows:
        checked += 1
        try:
            res = await _refresh_one(kpool, r, eplan, cfg)
        except Exception as e:
            logger.error(f"refresh: source {r['url']} failed: {e}")
            # Even on an unexpected error, back off so it can't pin the queue.
            try:
                await _reschedule(kpool, r["id"], r.get("interval_hours"), False, cfg)
            except Exception:
                pass
            continue
        changed += res["changed"]; superseded += res["superseded"]; created += res["created"]

    if changed:
        try:
            await edges_mod.build_edges()
            await analytics_mod.rebuild_analytics()
        except Exception as e:
            logger.warning(f"refresh: graph rebuild failed: {e}")

    _nfrag, _nparams = _demand_clause(cfg, 1)
    next_due = await kpool.fetchval(
        "SELECT MIN(next_crawl_at) FROM sb_sources "
        "WHERE COALESCE(index_status,'') <> 'dead' AND next_crawl_at IS NOT NULL" + _nfrag,
        *_nparams)
    next_due_iso = next_due.isoformat() if next_due else None
    _last_status.update(checked=checked, changed=changed, superseded=superseded,
                        created=created, next_due_at=next_due_iso)
    logger.info(f"refresh batch: checked={checked} changed={changed} superseded={superseded} "
                f"created={created} next_due={next_due_iso}")
    return {"checked": checked, "changed": changed, "superseded": superseded,
            "created": created, "next_due_at": next_due_iso}


async def _seconds_until_next_due(default_max: int, cfg: Optional[dict] = None) -> int:
    """Seconds until the soonest DEMAND-LIVE due source, clamped to [30, default_max]. Lets the
    loop honor sub-hour adaptive intervals without busy-looping — and without waking early for
    cold (demand-evicted) sources the selection would skip anyway."""
    try:
        cfg = cfg or await _cfg()
        _dfrag, _dparams = _demand_clause(cfg, 1)
        kpool = await get_knowledge_pool()
        secs = await kpool.fetchval(
            "SELECT EXTRACT(EPOCH FROM (MIN(next_crawl_at) - NOW())) FROM sb_sources "
            "WHERE COALESCE(index_status,'') <> 'dead' AND next_crawl_at IS NOT NULL" + _dfrag,
            *_dparams)
        if secs is None:
            return default_max
        return max(30, min(int(default_max), int(secs)))
    except Exception:
        return default_max


async def _loop() -> None:
    logger.info("🔄 adaptive freshness/refresh loop started (paused until admin enables)")
    _last_status["running"] = True
    while not _stop.is_set():
        try:
            cfg = await _cfg()
            if not cfg.get("enabled"):
                await asyncio.sleep(15)            # paused → poll the flag cheaply
                continue
            res = await refresh_batch(limit=int(cfg.get("batch_size", 8)), cfg=cfg)
            import datetime as _dt
            _last_status["last_at"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
            logger.info(f"refresh: {res}")
            # Sleep until the next source is actually due (honors sub-hour hot-page cadences),
            # capped at interval_seconds so we still poll the enabled flag periodically.
            await asyncio.sleep(await _seconds_until_next_due(int(cfg.get("interval_seconds", 3600)), cfg))
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error(f"refresh loop error: {e}")
            await asyncio.sleep(60)
    _last_status["running"] = False


def start() -> None:
    global _task
    if _task is not None and not _task.done():
        return
    _stop.clear()
    _task = asyncio.create_task(_loop())


async def stop() -> None:
    global _task
    _stop.set()
    if _task is not None:
        _task.cancel()
        try:
            await _task
        except (asyncio.CancelledError, Exception):
            pass
        _task = None


def status() -> dict:
    return dict(_last_status)
