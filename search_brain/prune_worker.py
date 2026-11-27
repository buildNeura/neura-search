"""
TTL prune worker — hands-off graph hygiene.

Time-sensitive grows ("today's matches", "latest …") stamp each node with a `valid_to` expiry
(= the query's freshness tolerance). Once that passes, the node is stale ephemera that should not
linger: it bloats storage, slows ANN, and can mislead a later query. This worker periodically calls
nodes.prune_expired() to reclaim them (PG rows + sb_edges + Qdrant points) so the graph stays small,
fast and cheap — the read-side freshness gate already stops expired nodes being SERVED; this is the
GC that actually frees them.

Same shape as analytics_worker / warmup_worker: one asyncio task started at app startup, gated on
`sb_settings("prune").enabled`, re-reading its config every cycle so Start/Pause + interval changes
take effect with no deploy. Unlike the others it defaults ENABLED — pruning is safe (it only removes
nodes already past their own TTL) and wants to run unattended.
"""
from __future__ import annotations

import asyncio
import datetime as _dt
from typing import Optional

from loguru import logger

import billing as billing_mod
from graph import nodes as nodes_mod

PRUNE_DEFAULTS = {
    "enabled": True,            # admin Start/Pause — ON by default (safe, hands-off hygiene)
    "interval_seconds": 3600,   # sweep hourly (TTLs are day-grained; hourly is plenty + cheap)
    "hard": True,               # True = delete rows+edges+points (real shrink); False = soft status flip
    # Sentence-vector LRU (cost-floor storage lever — 46% of per-page footprint): drop the
    # PRECOMPUTED highlight vectors of nodes with no demand in the window. Purely a cache
    # eviction — the node/answer is untouched, highlight degrades gracefully to its no-vector
    # path, and a future serve re-indexes lazily (sentence_index.index_node / backfill
    # only_missing). OFF by default; enable from admin when storage matters.
    "sentence_lru_enabled": False,
    "sentence_lru_days": 90,        # no serve AND no creation within this window → vectors evict
    "sentence_lru_max_nodes": 2000,  # per-cycle cap — bounded IO, spreads a big purge over cycles
    # F3 EMBED-MIGRATION TRIPWIRE: past this corpus size, changing embedding model/provider is a
    # re-embed MIGRATION (cost scales with corpus), not a config swap. One warning per crossing,
    # persisted to sb_settings('embed_tripwire_fired') so the admin UI / next session sees it.
    "embed_tripwire_pages": 300000,
    # EMBED-CACHE CAP (cost audit 2026-07-25 §9.2 item 3b): sb_embed_cache had NO TTL and NO
    # eviction anywhere — unbounded fp32 growth (~38 KB/page of public paragraphs) in no cost
    # model. It is a pure cache (a miss just re-embeds), so oldest-first trimming is always safe.
    # The default cap is a scale guard, far above today's row count.
    "embed_cache_max_rows": 5_000_000,
    "embed_cache_evict_per_cycle": 20000,
    # SNAPSHOT-GENERATION GC (cost audit 2026-07-25 §9.2 item 3a): every re-grow of a URL archives
    # a NEW snapshots/{source_id}.txt and nothing ever deleted the prior generations — an unbounded
    # MinIO leak. GC deletes snapshots (and their sb_source_chunks) ONLY for superseded WEB
    # generations: a newer crawl of the same canonical_url exists AND the old generation has zero
    # active nodes citing it. Upload originals are never touched (Class A). OFF by default —
    # deleting data is an admin opt-in.
    "snapshot_gc_enabled": False,
    "snapshot_gc_days": 30,          # generation must be at least this old
    "snapshot_gc_per_cycle": 200,    # bounded IO per sweep
}

_task: Optional[asyncio.Task] = None
_stop = asyncio.Event()
_last_status: dict = {"running": False, "last_at": None, "last_expired": 0, "total_expired": 0}


async def _cfg() -> dict:
    c = await billing_mod.get_setting("prune", {})
    return {**PRUNE_DEFAULTS, **(c or {})}


async def _sentence_lru(cfg: dict) -> int:
    """Evict precomputed sentence vectors of DEMAND-COLD nodes (no serve, no creation within the
    window). Cache-eviction only — never touches node content; recovery is the lazy re-index on a
    future serve. Bounded per cycle. Returns nodes evicted."""
    if not cfg.get("sentence_lru_enabled", False):
        return 0
    days = max(7, min(3650, int(cfg.get("sentence_lru_days", 90) or 90)))
    cap = max(1, min(50000, int(cfg.get("sentence_lru_max_nodes", 2000) or 2000)))
    from database import get_knowledge_pool
    kpool = await get_knowledge_pool()
    res = await kpool.execute(
        "DELETE FROM sb_qa_sentences WHERE qa_id IN ("
        "  SELECT s.qa_id FROM sb_qa_sentences s JOIN sb_qa_nodes n ON n.qa_id = s.qa_id "
        "  WHERE (n.last_served_at IS NULL OR n.last_served_at < NOW() - make_interval(days => $1)) "
        "    AND n.created_at < NOW() - make_interval(days => $1) "
        "  GROUP BY s.qa_id LIMIT $2)",
        days, cap)
    # asyncpg execute returns e.g. "DELETE 3120" — ROWS deleted (nodes ≈ rows/25 sentences each).
    try:
        return int(res.split()[-1])
    except Exception:
        return 0


async def _embed_cache_cap(cfg: dict) -> int:
    """Trim sb_embed_cache oldest-first when it exceeds the row cap. Uses the planner's row
    estimate (pg_class.reltuples) so the check itself is free; the DELETE only runs when actually
    over cap. Safe by construction — it is a cache, a miss re-embeds."""
    cap = int(cfg.get("embed_cache_max_rows", 5_000_000) or 5_000_000)
    if cap <= 0:
        return 0
    step = max(1000, min(200_000, int(cfg.get("embed_cache_evict_per_cycle", 20000) or 20000)))
    from database import get_knowledge_pool
    kpool = await get_knowledge_pool()
    est = await kpool.fetchval(
        "SELECT reltuples::bigint FROM pg_class WHERE relname='sb_embed_cache'")
    if est is None or int(est) <= cap:
        return 0
    res = await kpool.execute(
        "DELETE FROM sb_embed_cache WHERE text_sha256 IN ("
        "  SELECT text_sha256 FROM sb_embed_cache ORDER BY created_at ASC NULLS FIRST LIMIT $1)",
        step)
    try:
        return int(res.split()[-1])
    except Exception:
        return 0


async def _snapshot_gc(cfg: dict) -> int:
    """Delete MinIO snapshots + PG chunks of SUPERSEDED web-source generations (a newer crawl of
    the same canonical_url exists, no active nodes cite the old one, and it is older than the
    window). The current generation and all upload originals are never touched. Returns
    generations reclaimed."""
    if not cfg.get("snapshot_gc_enabled", False):
        return 0
    days = max(7, min(3650, int(cfg.get("snapshot_gc_days", 30) or 30)))
    cap = max(1, min(2000, int(cfg.get("snapshot_gc_per_cycle", 200) or 200)))
    import asyncio as _aio
    from database import get_knowledge_pool
    from clients import minio_client
    kpool = await get_knowledge_pool()
    rows = await kpool.fetch(
        "SELECT s.source_id::text AS sid, s.clean_text_ref AS ref FROM sb_sources s "
        "WHERE s.clean_text_ref IS NOT NULL AND COALESCE(s.source_kind,'web')='web' "
        "  AND s.original_ref IS NULL "                    # paranoia: never a row holding an upload original
        "  AND s.crawled_at < NOW() - make_interval(days => $1) "
        "  AND EXISTS (SELECT 1 FROM sb_sources s2 WHERE s2.canonical_url = s.canonical_url "
        "              AND s2.crawled_at > s.crawled_at) "
        "  AND NOT EXISTS (SELECT 1 FROM sb_qa_nodes n WHERE n.source_id = s.source_id "
        "                  AND n.status='active') "
        "LIMIT $2", days, cap)
    done = 0
    for r in rows:
        try:
            await _aio.to_thread(minio_client.remove_object, r["ref"])   # sync client off the loop
            await kpool.execute(
                "UPDATE sb_sources SET clean_text_ref=NULL WHERE source_id=$1::uuid", r["sid"])
            await kpool.execute(
                "DELETE FROM sb_source_chunks WHERE source_id=$1::uuid", r["sid"])
            done += 1
        except Exception as e:
            logger.warning(f"prune: snapshot GC failed for {r['sid']}: {e}")
    return done


async def _embed_tripwire(cfg: dict) -> None:
    """F3: one-shot warning when the corpus crosses the embed-migration threshold. Past this size,
    swapping embedding model/provider means a corpus-sized re-embed — the decision doc
    (docs/embedding-self-host-decision-2026-07-20.md) must be executed, not re-litigated."""
    threshold = int(cfg.get("embed_tripwire_pages", 300000) or 300000)
    fired = await billing_mod.get_setting("embed_tripwire_fired", {})
    if fired and fired.get("at_pages"):
        return                                       # already fired — one warning per crossing
    from database import get_knowledge_pool
    kpool = await get_knowledge_pool()
    pages = await kpool.fetchval("SELECT count(*) FROM sb_sources")
    if pages is not None and int(pages) >= threshold:
        import datetime as _dtw
        await billing_mod.set_setting("embed_tripwire_fired", {
            "at_pages": int(pages), "threshold": threshold,
            "fired_at": _dtw.datetime.now(_dtw.timezone.utc).isoformat(),
            "action": "execute docs/embedding-self-host-decision-2026-07-20.md (F3) — "
                      "embedding change is now a corpus-sized migration"})
        logger.warning(f"⚠️ EMBED TRIPWIRE (F3): corpus {pages} ≥ {threshold} pages — the "
                       f"embedding model/provider choice is now a MIGRATION decision. See "
                       f"docs/embedding-self-host-decision-2026-07-20.md")


async def _loop() -> None:
    logger.info("🧹 TTL-prune loop started")
    _last_status["running"] = True
    while not _stop.is_set():
        try:
            cfg = await _cfg()
            if not cfg.get("enabled"):
                await asyncio.sleep(30)              # paused → poll the flag cheaply
                continue
            res = await nodes_mod.prune_expired(hard=bool(cfg.get("hard", True)))
            n = int(res.get("expired", 0) or 0)
            lru = 0
            try:
                lru = await _sentence_lru(cfg)
            except Exception as e:
                logger.warning(f"prune: sentence LRU failed: {e}")
            try:
                await _embed_tripwire(cfg)
            except Exception as e:
                logger.warning(f"prune: embed tripwire check failed: {e}")
            ec = sg = 0
            try:
                ec = await _embed_cache_cap(cfg)
            except Exception as e:
                logger.warning(f"prune: embed-cache cap failed: {e}")
            try:
                sg = await _snapshot_gc(cfg)
            except Exception as e:
                logger.warning(f"prune: snapshot GC failed: {e}")
            _last_status.update({
                "last_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
                "last_expired": n,
                "total_expired": int(_last_status.get("total_expired", 0)) + n,
                "last_sentence_lru": lru,
                "total_sentence_lru": int(_last_status.get("total_sentence_lru", 0)) + lru,
                "last_embed_cache_evicted": ec,
                "total_embed_cache_evicted": int(_last_status.get("total_embed_cache_evicted", 0)) + ec,
                "last_snapshot_gc": sg,
                "total_snapshot_gc": int(_last_status.get("total_snapshot_gc", 0)) + sg,
            })
            if n or lru or ec or sg:
                logger.info(f"🧹 prune: reclaimed {n} expired node(s), {lru} cold sentence-vector "
                            f"node(s), {ec} embed-cache row(s), {sg} superseded snapshot(s)")
            await asyncio.sleep(int(cfg.get("interval_seconds", 3600)))
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error(f"prune loop error: {e}")
            await asyncio.sleep(120)
    _last_status["running"] = False
    logger.info("🧹 TTL-prune loop stopped")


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
