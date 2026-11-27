"""
Automatic web-growth crawler (background loop).

Continuously grows the public brain: pick a topic (search-misses → admin seed topics →
graph frontier) → DISCOVER candidate URLs (Tavily) → SCRAPE the full raw page (Firecrawl) →
content-hash DEDUP → ARCHIVE raw (sb_sources/sb_source_chunks) → EXTRACT Q&A (LLM) → INDEX →
COST-LOG (sb_growth_log). Runs only while the admin flag growth.enabled is true (Start/Pause),
respects a daily node cap + interval, and is fully cost-audited.

The manual 🌱 Grow button (web_growth_graph) is unchanged. Multimodal pages route through
media_handlers when a discovered URL is an image/audio/video.
"""
from __future__ import annotations

import asyncio
import time
from typing import Optional

from loguru import logger

from database import get_pool, get_knowledge_pool
import billing as billing_mod
import growth_audit
from graphs import crawl_graph

GROWTH_DEFAULTS = {
    "enabled": False, "interval_seconds": 20, "daily_node_cap": 1000,
    "max_results": 5, "max_nodes_per_run": 30, "tavily_cost_per_call": 0.01, "seed_topics": [],
}

_task: Optional[asyncio.Task] = None
_stop = asyncio.Event()
_seed_idx = 0
_last_status = {"running": False, "last_topic": None, "last_source": None, "last_at": None}


async def _cfg() -> dict:
    c = await billing_mod.get_setting("growth", {})
    return {**GROWTH_DEFAULTS, **(c or {})}


async def _nodes_today() -> int:
    pool = await get_pool()
    return int(await pool.fetchval(
        "SELECT COALESCE(SUM(nodes_created),0) FROM sb_growth_log "
        "WHERE trigger='auto' AND started_at::date=CURRENT_DATE") or 0)


async def _select_topic(cfg: dict) -> tuple[Optional[str], str]:
    """Demand-first: an unserved search-miss → next admin seed topic → a graph-frontier topic."""
    global _seed_idx
    pool = await get_pool()
    # 1) a frequent recent miss not grown in the last 24h
    miss = await pool.fetchval(
        """SELECT query FROM sb_events e
           WHERE event_type='miss' AND query IS NOT NULL AND length(trim(query))>3
             AND created_at > NOW() - INTERVAL '7 days'
             AND NOT EXISTS (SELECT 1 FROM sb_events g WHERE g.event_type='growth'
                             AND g.query = e.query AND g.created_at > NOW() - INTERVAL '24 hours')
           GROUP BY query ORDER BY count(*) DESC, max(created_at) DESC LIMIT 1""")
    if miss:
        return miss, "miss"
    # 2) admin seed topics (round-robin)
    seeds = [s for s in (cfg.get("seed_topics") or []) if str(s).strip()]
    if seeds:
        topic = str(seeds[_seed_idx % len(seeds)]).strip()
        _seed_idx += 1
        return topic, "seed"
    # 3) frontier: deepen a random existing topic
    kpool = await get_knowledge_pool()
    frontier = await kpool.fetchval(
        "SELECT topic FROM sb_qa_nodes WHERE topic IS NOT NULL AND length(trim(topic))>0 "
        "ORDER BY random() LIMIT 1")
    if frontier:
        return frontier, "frontier"
    return None, "none"


async def _mark_grown(topic: str) -> None:
    try:
        pool = await get_pool()
        await pool.execute("INSERT INTO sb_events (event_type, query) VALUES ('growth',$1)", topic)
    except Exception:
        pass


async def crawl_once(topic: str, source: str, cfg: dict, trigger: str = "auto") -> dict:
    """One crawl run for a topic via the LangGraph crawl pipeline, then write a cost-audit row."""
    t0 = time.monotonic()
    plan = await billing_mod.extraction_plan(None)        # routing for the admin extraction model
    provider, model = plan.provider, plan.model
    created: list = []
    usage: dict = {}
    status, err = "success", None
    try:
        res = await crawl_graph.run(topic, plan, int(cfg.get("max_results", 5)),
                                    int(cfg.get("max_nodes_per_run", 30)))
        created = res.get("created", []) or []
        usage = res.get("usage", {}) or {}
        if int(usage.get("sources_found", 0)) == 0:
            status = "skipped"
    except Exception as e:
        status, err = "error", str(e)
        logger.error(f"crawl_once({topic}) failed: {e}")

    in_tok = int(usage.get("input", 0)); out_tok = int(usage.get("output", 0))
    llm_usd = await growth_audit.llm_cost_usd(provider, model, in_tok, out_tok)
    await growth_audit.log_run(
        trigger=trigger, source=source, query=topic, provider=provider, model=model,
        tavily_calls=1, tavily_cost=float(cfg.get("tavily_cost_per_call", 0.01)),
        firecrawl_calls=int(usage.get("fc_calls", 0)), firecrawl_cost=0.0,
        llm_calls=int(usage.get("calls", 0)), input_tokens=in_tok, output_tokens=out_tok, llm_cost=llm_usd,
        sources_found=int(usage.get("sources_found", 0)), nodes_created=len(created),
        status=status, error=err, duration_ms=int((time.monotonic() - t0) * 1000))
    if status == "success" and trigger == "auto":
        await _mark_grown(topic)
    _last_status.update({"last_topic": topic, "last_source": source, "last_at": time.time()})
    return {"topic": topic, "source": source, "nodes": len(created), "status": status}


async def _loop() -> None:
    logger.info("🌱 auto-growth crawler loop started")
    _last_status["running"] = True
    while not _stop.is_set():
        try:
            cfg = await _cfg()
            if not cfg.get("enabled"):
                await asyncio.sleep(15)                    # paused → poll the flag
                continue
            if await _nodes_today() >= int(cfg.get("daily_node_cap", 1000)):
                logger.info("auto-growth: daily node cap reached; pausing until tomorrow")
                await asyncio.sleep(300)
                continue
            topic, source = await _select_topic(cfg)
            if not topic:
                await asyncio.sleep(int(cfg.get("interval_seconds", 20)))
                continue
            res = await crawl_once(topic, source, cfg)
            logger.info(f"auto-growth: {source} '{topic[:60]}' → {res['nodes']} nodes ({res['status']})")
            await asyncio.sleep(int(cfg.get("interval_seconds", 20)))
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error(f"auto-growth loop error: {e}")
            await asyncio.sleep(30)
    _last_status["running"] = False
    logger.info("🌱 auto-growth crawler loop stopped")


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
