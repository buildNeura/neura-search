"""
Periodic link-health + source-change checks (MH2).

Re-checks archived source URLs: alive → refresh last_seen_at + the citing nodes' last_verified_at;
dead (4xx/5xx/unreachable) → mark the source index_status='dead' and flag the nodes that cite it
(so the feedback queue + analytics surface them). Gated by sb_settings('linkcheck'), PAUSED by
default (it makes outbound HTTP + spends nothing but should be admin-enabled). Reuses the
growth_worker scheduler shape.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Optional

from loguru import logger

import crawl_policy

from database import get_knowledge_pool
import billing as billing_mod

DEFAULTS = {"enabled": False, "interval_seconds": 3600, "batch": 20, "stale_hours": 168}

_task: Optional[asyncio.Task] = None
_stop = asyncio.Event()
_last = {"running": False, "checked": 0, "dead": 0, "last_at": None}
_DEADFLAG = json.dumps([{"reason": "deadlink"}])
_NO_VERDICT = frozenset({401, 403, 429, 503})   # the site said no or is busy, not that the page is gone


async def _cfg() -> dict:
    c = await billing_mod.get_setting("linkcheck", {})
    return {**DEFAULTS, **(c or {})}


async def check_batch(limit: int = 20, stale_hours: int = 168) -> dict:
    """Check the least-recently-seen live sources. Returns {checked, dead}."""
    kpool = await get_knowledge_pool()
    rows = await kpool.fetch(
        "SELECT source_id::text AS id, url FROM sb_sources "
        "WHERE url IS NOT NULL AND COALESCE(index_status,'') <> 'dead' "
        "  AND (last_seen_at IS NULL OR last_seen_at < NOW() - make_interval(hours => $1)) "
        "ORDER BY last_seen_at ASC NULLS FIRST LIMIT $2", int(stale_hours), int(limit))
    checked = dead = 0
    if not rows:
        return {"checked": 0, "dead": 0}
    # crawl_policy.fetch: public addresses only, robots.txt and the site's pace obeyed. No
    # redirect is followed (a 3xx counts as alive): a stored URL whose page now redirects to an
    # internal address must not be followed server-side (SSRF).
    for r in rows:
        checked += 1
        ok = False
        try:
            resp = await crawl_policy.fetch(r["url"], method="HEAD", timeout=15.0,
                                            follow_redirects=False)
            if resp.status >= 400 and resp.status not in _NO_VERDICT:   # some hosts reject HEAD
                resp = await crawl_policy.fetch(r["url"], timeout=15.0, max_bytes=0,
                                                follow_redirects=False)
            if resp.status in _NO_VERDICT:
                continue                       # refused or busy: says nothing about the page
            ok = resp.status < 400
        except crawl_policy.Refused:
            continue                           # robots.txt, not public, or pace: leave flags as-is
        except Exception:
            ok = False
        if ok:
            await kpool.execute("UPDATE sb_sources SET last_seen_at=NOW() WHERE source_id=$1::uuid", r["id"])
            await kpool.execute(
                "UPDATE sb_qa_nodes SET last_verified_at=NOW() WHERE source_id=$1::uuid AND status='active'", r["id"])
        else:
            dead += 1
            await kpool.execute("UPDATE sb_sources SET index_status='dead' WHERE source_id=$1::uuid", r["id"])
            await kpool.execute(
                "UPDATE sb_qa_nodes SET flags = COALESCE(flags,'[]'::jsonb) || $2::jsonb "
                "WHERE source_id=$1::uuid AND status='active' AND NOT (flags @> $2::jsonb)",
                r["id"], _DEADFLAG)
    _last.update({"checked": _last["checked"] + checked, "dead": _last["dead"] + dead, "last_at": time.time()})
    logger.info(f"link-health: checked {checked}, dead {dead}")
    return {"checked": checked, "dead": dead}


async def _loop() -> None:
    logger.info("🔗 link-health loop started (paused until admin enables)")
    _last["running"] = True
    while not _stop.is_set():
        try:
            cfg = await _cfg()
            if not cfg.get("enabled"):
                await asyncio.sleep(30)
                continue
            await check_batch(int(cfg.get("batch", 20)), int(cfg.get("stale_hours", 168)))
            await asyncio.sleep(int(cfg.get("interval_seconds", 3600)))
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error(f"link-health loop error: {e}")
            await asyncio.sleep(60)
    _last["running"] = False
    logger.info("🔗 link-health loop stopped")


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
    return dict(_last)
