"""
Zero-LLM insight segmenter (background loop).

The demand-driven path (search → spawn_passage_node) turns a page into focused nodes only for facets
that are actually queried. This worker does the EAGER complement: it walks large RAW page nodes and
splits each into its constituent insight PASSAGES (paragraphs), registering every substantial one as its
own focused, retrievable node — with NO LLM. Each insight node keeps the page's source_url, so it still
reaches the full raw page for deeper analysis; the page node itself is left intact.

Pure heuristics (paragraph split + the shared raw_node_fields key builder), so it costs only embeddings,
never model tokens. Bounded + admin-gated + paused-by-default via sb_settings("insights"); pages are
processed most-used-first and marked `insights_extracted` so none is segmented twice. Dedups each
passage against an existing same-question node.
"""
from __future__ import annotations

import asyncio
import re
from typing import Optional

from loguru import logger

_SENT = re.compile(r"(?<=[.!?])\s+")


def _passages(text: str, lo: int, hi: int, cap: int) -> list[str]:
    """Split page text into insight passages: paragraphs as-is when they fit, and long blocks (e.g.
    ~3200-char source chunks with no paragraph breaks) packed into <=hi-char sentence windows. Keeps
    only passages >= lo chars; stops at `cap`."""
    out: list[str] = []
    for para in _paragraphs(text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= hi:
            if len(para) >= lo:
                out.append(para)
        else:
            cur = ""
            for s in _SENT.split(para):
                if cur and len(cur) + len(s) + 1 > hi:
                    if len(cur) >= lo:
                        out.append(cur.strip())
                    cur = s
                else:
                    cur = (cur + " " + s).strip()
            if len(cur) >= lo:
                out.append(cur.strip())
        if len(out) >= cap:
            break
    return out[:cap]

from database import get_knowledge_pool
import billing as billing_mod
from generation.extract import _paragraphs, raw_node_fields
from graph.nodes import create_node
from graph import edges as edges_mod
from models import CreateNodeRequest

INSIGHT_DEFAULTS = {
    "enabled": False,            # admin Start/Pause
    "interval_seconds": 1800,    # wake cadence
    "batch_size": 5,             # pages segmented per wake-up
    "min_answer_chars": 1200,    # only segment pages bigger than this (real pages, not snippets)
    "max_insights_per_page": 12, # cap nodes spawned per page (avoid explosion)
    "min_passage_chars": 140,    # a passage must be at least this substantial to become a node
    "max_passage_chars": 1500,   # cap a single insight node's answer length
}

_task: Optional[asyncio.Task] = None
_stop = asyncio.Event()
_last_status = {"running": False, "last_at": None, "pages": 0, "insights": 0, "remaining": None}


async def ensure_schema() -> None:
    """Idempotently add the `insights_extracted` marker so a page is never segmented twice."""
    kpool = await get_knowledge_pool()
    async with kpool.acquire() as conn:
        await conn.execute(
            "ALTER TABLE sb_qa_nodes ADD COLUMN IF NOT EXISTS insights_extracted BOOLEAN DEFAULT FALSE;")


async def _cfg() -> dict:
    c = await billing_mod.get_setting("insights", {})
    return {**INSIGHT_DEFAULTS, **(c or {})}


async def _segment_page(kpool, page, cfg: dict) -> int:
    """Split ONE page node into insight nodes (zero-LLM). Returns the number created. Always marks the
    page processed so a degenerate page can't pin the queue."""
    pid = page["id"]
    created = 0
    try:
        # Segment the FULL archived page (sb_source_chunks), not just the node's capped ~4000-char answer,
        # so insights DEEP in a long page also become nodes. Falls back to the node answer if unarchived.
        full = page["answer"] or ""
        if page["source_url"]:
            try:
                chunks = await kpool.fetch(
                    "SELECT c.text FROM sb_source_chunks c JOIN sb_sources s ON s.source_id=c.source_id "
                    "WHERE s.url=$1 ORDER BY c.ordinal", page["source_url"])
                joined = "\n\n".join(r["text"] for r in chunks if r["text"])
                if len(joined) > len(full):
                    full = joined[:30000]               # bound a pathologically long page
            except Exception:
                pass
        hi = int(cfg["max_passage_chars"])
        passages = _passages(full, int(cfg["min_passage_chars"]), hi, int(cfg["max_insights_per_page"]))
        new_ids: list[str] = []
        for passage in passages:
            f = raw_node_fields(passage, page["label"] or "", node_chars=hi, embed_chars=400)
            q = f["question"]
            if not q or len(q) < 3:
                continue
            dup = await kpool.fetchval(
                "SELECT 1 FROM sb_qa_nodes WHERE status='active' AND lower(question)=lower($1) LIMIT 1", q)
            if dup:
                continue
            req = CreateNodeRequest(question=q, answer=f["answer"], origin="system",
                                    visibility=page["visibility"] or "public",
                                    source_url=page["source_url"], tenant_id=page["tid"],
                                    why_created="insight segmented from a source page (zero-LLM)")
            filled = {"question": q, "answer": f["answer"], "context": f["answer"],
                      "label": f["label"], "hover_sentence": f["hover_sentence"],
                      "topic": f["topic"], "entities": f["entities"], "llm_completed_fields": []}
            try:
                node = await create_node(req, filled)
                new_ids.append(node["qa_id"])
                created += 1
            except Exception as e:
                logger.warning(f"insight: create_node failed for page {pid}: {e}")
        if new_ids:
            try:
                await edges_mod.build_edges_for(new_ids)   # incremental, dirty-set bounded (kicks analytics)
            except Exception as e:
                logger.warning(f"insight: build_edges_for failed: {e}")
    finally:
        await kpool.execute(
            "UPDATE sb_qa_nodes SET insights_extracted=TRUE WHERE qa_id=$1::uuid", pid)
    return created


async def segment_source(source_id: str, *, visibility: str = "public", tenant_id: Optional[str] = None,
                         allowed_roles: Optional[list] = None, allowed_users: Optional[list] = None,
                         origin: str = "company", created_by: Optional[dict] = None,
                         source_url: Optional[str] = None, cap: int = 60,
                         modalities: Optional[list] = None, media_model: Optional[str] = None,
                         media_provider: Optional[str] = None, cfg: Optional[dict] = None) -> int:
    """Automated, ZERO-LLM excerpt→node creation for an ARCHIVED source (an uploaded doc/pdf or a crawled
    page). Reads the source's raw chunks from sb_source_chunks and promotes each substantial passage into
    its own focused node, scoped with the upload's visibility/tenant/roles/users + creator attribution and
    linked back to the source. This is the 'crawler gets the excerpt and creates nodes, automated' path —
    the raw doc stays in the separate store; nodes are DERIVED from it. Returns the count created."""
    cfg = cfg or await _cfg()
    kpool = await get_knowledge_pool()
    chunks = await kpool.fetch(
        "SELECT text FROM sb_source_chunks WHERE source_id=$1::uuid ORDER BY ordinal", source_id)
    full = "\n\n".join(r["text"] for r in chunks if r["text"])[:200000]
    if not full.strip():
        return 0
    hi = int(cfg["max_passage_chars"])
    passages = _passages(full, int(cfg["min_passage_chars"]), hi, cap)
    cb = None
    if created_by:
        from models import CreatedBy
        try:
            cb = CreatedBy(**created_by)
        except Exception:
            cb = None
    new_ids: list[str] = []
    for passage in passages:
        f = raw_node_fields(passage, "", node_chars=hi, embed_chars=400)
        q = f["question"]
        if not q or len(q) < 3:
            continue
        dup = await kpool.fetchval(
            "SELECT 1 FROM sb_qa_nodes WHERE status='active' AND lower(question)=lower($1) LIMIT 1", q)
        if dup:
            continue
        req = CreateNodeRequest(question=q, answer=f["answer"], origin=origin, visibility=visibility,
                                tenant_id=tenant_id, allowed_roles=allowed_roles or [],
                                allowed_users=allowed_users or [], source_id=source_id,
                                source_url=source_url, created_by=cb, modalities=modalities,
                                media_model=media_model, media_provider=media_provider,
                                why_created="excerpt segmented from an uploaded document (zero-LLM)")
        filled = {"question": q, "answer": f["answer"], "context": f["answer"], "label": f["label"],
                  "hover_sentence": f["hover_sentence"], "topic": f["topic"], "entities": f["entities"],
                  "llm_completed_fields": []}
        try:
            node = await create_node(req, filled)
            new_ids.append(node["qa_id"])
        except Exception as e:
            logger.warning(f"segment_source: create_node failed for {source_id}: {e}")
    if new_ids:
        try:
            await kpool.execute("UPDATE sb_sources SET nodes_extracted=$2 WHERE source_id=$1::uuid",
                                source_id, len(new_ids))
            await edges_mod.build_edges_for(new_ids)
        except Exception as e:
            logger.warning(f"segment_source: post-process failed for {source_id}: {e}")
    logger.info(f"segment_source: {len(new_ids)} excerpt node(s) from source {source_id}")
    return len(new_ids)


async def segment_batch(limit: int = 5, cfg: Optional[dict] = None) -> dict:
    """Segment the next batch of un-processed large RAW page nodes, most-used first. Returns counts."""
    cfg = cfg or await _cfg()
    kpool = await get_knowledge_pool()
    rows = await kpool.fetch(
        """SELECT qa_id::text AS id, answer, label, source_url, visibility, tenant_id::text AS tid
           FROM sb_qa_nodes
           WHERE status='active' AND COALESCE(insights_extracted, FALSE) = FALSE
             AND (llm_completed_fields IS NULL OR cardinality(llm_completed_fields) = 0)
             AND char_length(COALESCE(answer,'')) >= $1
           ORDER BY COALESCE(usage_count,0) DESC, created_at ASC
           LIMIT $2""",
        int(cfg["min_answer_chars"]), int(limit))
    pages = insights = 0
    for r in rows:
        pages += 1
        try:
            insights += await _segment_page(kpool, r, cfg)
        except Exception as e:
            logger.error(f"insight: page {r['id']} failed: {e}")
    remaining = await kpool.fetchval(
        """SELECT count(*) FROM sb_qa_nodes
           WHERE status='active' AND COALESCE(insights_extracted, FALSE) = FALSE
             AND (llm_completed_fields IS NULL OR cardinality(llm_completed_fields) = 0)
             AND char_length(COALESCE(answer,'')) >= $1""", int(cfg["min_answer_chars"]))
    _last_status.update(pages=pages, insights=insights, remaining=int(remaining or 0))
    logger.info(f"insight batch: pages={pages} insights={insights} remaining={remaining}")
    return {"pages": pages, "insights": insights, "remaining": int(remaining or 0)}


async def _loop() -> None:
    logger.info("🧩 zero-LLM insight segmenter started (paused until admin enables)")
    _last_status["running"] = True
    while not _stop.is_set():
        try:
            cfg = await _cfg()
            if not cfg.get("enabled"):
                await asyncio.sleep(15)
                continue
            res = await segment_batch(limit=int(cfg.get("batch_size", 5)), cfg=cfg)
            import datetime as _dt
            _last_status["last_at"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
            await asyncio.sleep(int(cfg.get("interval_seconds", 1800)))
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error(f"insight loop error: {e}")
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
