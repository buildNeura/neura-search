"""
Scheduled analytics rebuild (PageRank + clusters + hierarchy + related_clusters).

`graph.analytics.rebuild_analytics()` is what populates the very fields the viewer's
LOD macro layer rides on — pagerank_score (bounded-graph ordering), cluster
membership, member_count, related_clusters and the LLM labels (it kicks the
debounced cluster_labeler at the end). On-demand it only ran via the admin
`/admin/build_edges` button, so as the auto-crawler grows the brain the macro layer
goes stale until someone clicks it. This worker runs it on a cadence instead.

Same shape as growth_worker / link_health / refresh_worker: a single asyncio task
started (paused) at app startup, gated on `sb_settings("analytics").enabled`, reading
its config every cycle so Start/Pause + interval changes take effect with no deploy.

Cheap dirty-check: a rebuild touches every node + re-labels drifted clusters, so we
skip the cycle entirely when no new nodes have arrived since the last successful run
(count + max(created_at) signature). Set always_rebuild to force every interval.
"""
from __future__ import annotations

import asyncio
from typing import Optional

from loguru import logger

from database import get_knowledge_pool
import billing as billing_mod
from graph import edges as edges_mod
from graph import analytics as analytics_mod

ANALYTICS_DEFAULTS = {
    "enabled": False,           # admin Start/Pause
    "interval_seconds": 1800,   # check every 30 min while enabled
    "repair_edges": True,       # localized rolling edge-repair (billion-safe) instead of O(N²) full rebuild
    "repair_batch": 200,        # nodes re-linked per cycle (cost is O(batch·logN), independent of total N)
    "full_rebuild": False,      # escape hatch: do the O(N²) full build_edges instead (small graphs / one-off)
    "always_rebuild": False,    # ignore the dirty-check and rebuild every interval
}

_task: Optional[asyncio.Task] = None
_stop = asyncio.Event()
_kick = asyncio.Event()   # set by kick() → wakes the loop to rebuild immediately (e.g. right after a grow)
_last_status = {"running": False, "last_at": None, "last_nodes": None,
                "last_communities": None, "last_skipped": False}
_last_sig: Optional[tuple] = None   # (node_count, max_created_at_iso) at the last rebuild


async def _cfg() -> dict:
    c = await billing_mod.get_setting("analytics", {})
    return {**ANALYTICS_DEFAULTS, **(c or {})}


def kick() -> None:
    """Wake the loop to rebuild NOW (coalesced) — e.g. right after a grow creates nodes, so the new
    nodes are connected + clustered immediately instead of waiting for the next interval. No-op if the
    worker is paused (it'll pick up the new nodes on resume via the dirty-check)."""
    _kick.set()


async def _wait(seconds: int) -> None:
    """Sleep up to `seconds`, but return early if kick() fires (then clear the signal)."""
    try:
        await asyncio.wait_for(_kick.wait(), timeout=max(1, int(seconds)))
    except asyncio.TimeoutError:
        pass
    _kick.clear()


async def _signature() -> tuple:
    """Cheap fingerprint of the knowledge graph: how many nodes and the newest one.
    New crawled/ingested nodes bump both — a clean 'is there new knowledge?' signal."""
    pool = await get_knowledge_pool()
    async with pool.acquire() as conn:
        cnt = await conn.fetchval("SELECT count(*) FROM sb_qa_nodes WHERE status='active'")
        mx = await conn.fetchval("SELECT max(created_at) FROM sb_qa_nodes WHERE status='active'")
    return (int(cnt or 0), mx.isoformat() if mx else None)


async def _rebuild_once(cfg: dict) -> dict:
    # DEFAULT PATH (billion-safe, NO LLM): edges stay current incrementally (build_edges_for at insert)
    # + a localized rolling repair sweep here; importance + cluster labels are refreshed with cheap
    # single-pass SQL (refresh_incremental). No O(N²), no PageRank power-iteration, no model calls.
    # full_rebuild is an opt-in escape hatch (small graphs / one-off) that runs the OLD global path
    # INCLUDING the LLM cluster-labeler.
    if cfg.get("full_rebuild"):
        await edges_mod.build_edges()
        return await analytics_mod.rebuild_analytics()
    if cfg.get("repair_edges", True):
        await edges_mod.repair_edges(limit=int(cfg.get("repair_batch", 200)))
    return await analytics_mod.refresh_incremental()


async def _loop() -> None:
    global _last_sig
    logger.info("📊 analytics-rebuild loop started (paused until admin enables)")
    _last_status["running"] = True
    while not _stop.is_set():
        try:
            cfg = await _cfg()
            if not cfg.get("enabled"):
                await asyncio.sleep(15)            # paused → poll the flag cheaply
                continue
            sig = await _signature()
            if (not cfg.get("always_rebuild")) and _last_sig is not None and sig == _last_sig:
                _last_status["last_skipped"] = True
                await _wait(int(cfg.get("interval_seconds", 1800)))
                continue
            res = await _rebuild_once(cfg)
            _last_sig = sig
            import datetime as _dt
            _last_status.update({
                "last_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
                "last_nodes": res.get("nodes"),
                "last_communities": res.get("communities"),
                "last_skipped": False,
            })
            logger.info(f"analytics-rebuild: {res}")
            await _wait(int(cfg.get("interval_seconds", 1800)))
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error(f"analytics-rebuild loop error: {e}")
            await asyncio.sleep(60)
    _last_status["running"] = False
    logger.info("📊 analytics-rebuild loop stopped")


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
