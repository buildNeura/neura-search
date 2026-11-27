"""
sb_fetch_stats — the meter on fetch volume (how many pages the bots fetched, how many needed a
browser render, how many re-downloads a conditional GET saved).

One aggregate row per (day, via). `bytes` counts the TEXT PAYLOAD we kept (markdown+html after
caps), not wire bytes — a browser render's wire cost (the page's scripts and images) is larger,
≈0.5–1.5 MB each, so size bandwidth by `renders` and treat `bytes` as the corpus-side volume. `probe_304` rows are conditional-GET saves: each one is a
full re-download that did NOT happen — the savings line, made visible.

Fire-and-forget by design: metering must never slow down or fail a fetch.
"""
from __future__ import annotations

import asyncio

from loguru import logger

from database import get_knowledge_pool

_ready = False

_DDL = ("CREATE TABLE IF NOT EXISTS sb_fetch_stats ("
        " day DATE NOT NULL,"
        " via TEXT NOT NULL,"
        " fetches BIGINT NOT NULL DEFAULT 0,"
        " bytes BIGINT NOT NULL DEFAULT 0,"
        " renders BIGINT NOT NULL DEFAULT 0,"
        " PRIMARY KEY (day, via))")


async def _record(via: str, nbytes: int, render: bool) -> None:
    global _ready
    try:
        kpool = await get_knowledge_pool()
        if not _ready:
            await kpool.execute(_DDL)
            _ready = True
        await kpool.execute(
            "INSERT INTO sb_fetch_stats (day, via, fetches, bytes, renders) "
            "VALUES (CURRENT_DATE, $1, 1, $2, $3) "
            "ON CONFLICT (day, via) DO UPDATE SET "
            " fetches = sb_fetch_stats.fetches + 1, "
            " bytes = sb_fetch_stats.bytes + EXCLUDED.bytes, "
            " renders = sb_fetch_stats.renders + EXCLUDED.renders",
            via, max(0, int(nbytes or 0)), 1 if render else 0)
    except Exception as e:
        logger.debug(f"fetch_meter: record failed ({via}): {e}")


def record(via: str, nbytes: int = 0, *, render: bool = False) -> None:
    """Fire-and-forget increment; safe to call from any async context, no-op outside one."""
    try:
        asyncio.get_running_loop().create_task(_record(via, nbytes, render))
    except RuntimeError:
        pass


async def summary(days: int = 30) -> list[dict]:
    """Per-day, per-via rollup for the admin fetch-stats endpoint. Empty until the first fetch
    after deploy creates the table."""
    try:
        kpool = await get_knowledge_pool()
        rows = await kpool.fetch(
            "SELECT day::text AS day, via, fetches, bytes, renders FROM sb_fetch_stats "
            "WHERE day > CURRENT_DATE - $1::int ORDER BY day DESC, via", int(days))
        return [dict(r) for r in rows]
    except Exception:
        return []
