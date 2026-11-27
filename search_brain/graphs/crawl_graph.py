"""
Auto-crawl per-run pipeline as a LangGraph StateGraph (consistent with reason/ingest/
web_growth). The outer scheduler (growth_worker) is plain async; ONE crawl run is this graph:

    discover (Tavily URLs) → harvest (Firecrawl scrape → dedup → archive raw → extract Q&A)
                           → index (create nodes → rebuild edges/analytics)

Returns the created nodes + a usage dict for the cost-audit log. Compiled with a durable
AsyncPostgresSaver when available (each run gets a unique thread_id so its state is persisted
step by step and survives a restart); falls back to a checkpointer-less compile otherwise.
"""
from __future__ import annotations

import asyncio
import hashlib
import time
from typing import Any, TypedDict

from loguru import logger
from langgraph.graph import StateGraph, START, END

from clients import web_search, firecrawl
from generation.extract import extract_qa, raw_extract
from graph.nodes import create_node
from graph import edges as edges_mod
from graph import analytics as analytics_mod
from graphs import checkpointer as cp_mod
from models import CreateNodeRequest
import billing as billing_mod
import growth_audit
import media_handlers

# RAW vs LLM crawl mode — shares the single sb_settings("grow") toggle with the on-search grow path,
# so flipping extract_mode flips BOTH ingesters. RAW = store cleaned text directly (no extraction LLM).
_GROW_DEFAULTS = {"extract_mode": "raw", "node_chars": 4000, "embed_chars": 1000}


async def _grow_cfg() -> dict:
    try:
        return {**_GROW_DEFAULTS, **(await billing_mod.get_setting("grow", {}) or {})}
    except Exception:
        return dict(_GROW_DEFAULTS)


class CrawlState(TypedDict, total=False):
    topic: str
    plan: Any
    max_results: int
    max_nodes: int
    sources: list
    pairs: list
    created: list
    usage: dict        # {input, output, calls, fc_calls, sources_found}


def _clean(text: str) -> str:
    return "".join(ch for ch in (text or "") if ch == "\n" or ch == "\t" or ord(ch) >= 32).strip()


async def _discover(state: CrawlState) -> dict:
    sources = await web_search.discover(state["topic"], max_results=int(state.get("max_results", 5)))
    return {"sources": sources}


async def _harvest_one(s: dict, plan, cfg: dict | None = None, page: dict | None = None) -> tuple[list, dict]:
    """Scrape one source (Firecrawl or media handler), dedup, archive raw, then extract. The extract
    STEP honours the grow mode: RAW stores the cleaned text directly (no LLM); LLM mines Q&A pairs.
    Page scraping + media intake (vision/STT, its own toggle) are unaffected — only Q&A mining is gated.
    `page`: a page the caller already read (the bots, crawler.py), so it is not fetched twice."""
    u = {"input": 0, "output": 0, "calls": 0, "fc_calls": 0}
    url = s.get("url")
    if not url:
        return [], u
    if cfg is None:
        cfg = await _grow_cfg()
    media = media_handlers.detect(url)
    mmodel = mprov = None
    pubdate = None                                          # original publish date (from scrape meta)
    if media and page is None:
        raw, title, mu, mmodel, mprov = await media_handlers.extract(media, url, plan)
        u["input"] += mu.get("input", 0); u["output"] += mu.get("output", 0); u["calls"] += mu.get("calls", 0)
    else:
        media = None
        if page is None:
            report: dict = {}
            page = await firecrawl.scrape(url, report=report); u["fc_calls"] += 1
            if report.get("why") == "noindex":
                return [], u                               # the page asks not to be kept
        if (page or {}).get("noindex"):
            return [], u
        raw = (page or {}).get("markdown") or _clean(s.get("content", ""))
        title = (page or {}).get("title") or s.get("title") or ""
        pubdate = (page or {}).get("published_date")
    if not raw or not raw.strip():
        return [], u
    chash = growth_audit.content_hash(raw)
    if await growth_audit.find_unchanged_source(url, chash):
        return [], u                                       # already crawled, unchanged → skip
    if (cfg.get("extract_mode") or "raw").lower() != "llm":   # RAW (default): no extraction LLM
        nodes, _trunc, usage = await raw_extract(
            raw, title, plan,
            node_chars=max(400, int(cfg.get("node_chars", 4000))),
            embed_chars=max(0, int(cfg.get("embed_chars", 1000))))
    else:
        nodes, _trunc, usage = await extract_qa(raw, title, plan)
    u["input"] += usage.get("input", 0); u["output"] += usage.get("output", 0); u["calls"] += usage.get("calls", 0)
    _sid = await growth_audit.archive_source(url, title, raw, visibility="public", nodes_extracted=len(nodes),
                                             published_date=pubdate)
    # Page Partitioning (Phase 3): archive-first → tile the crawled page into ordered para nodes in the
    # background (flag-gated no-op when off; never blocks the crawl).
    try:
        import asyncio as _asyncio, tiling_ingest
        _asyncio.create_task(tiling_ingest.maybe_tile(_sid))
    except Exception:
        pass
    for n in nodes:
        n["_source_url"] = url
        n["_published_date"] = pubdate
        if media:                                          # carry the media model + modality to indexing
            n["_media_model"] = mmodel; n["_media_provider"] = mprov; n["_modality"] = media
    return nodes, u


async def _harvest(state: CrawlState) -> dict:
    sources = state.get("sources", [])
    plan = state.get("plan")
    cfg = await _grow_cfg()                                # read the mode ONCE for the whole batch
    u = {"input": 0, "output": 0, "calls": 0, "fc_calls": 0, "sources_found": len(sources)}
    results = await asyncio.gather(*[_harvest_one(s, plan, cfg) for s in sources], return_exceptions=True)
    pairs = []
    for r in results:
        if isinstance(r, Exception):
            logger.error(f"crawl harvest source failed: {r}")
            continue
        nodes, used = r
        for k in ("input", "output", "calls", "fc_calls"):
            u[k] += used.get(k, 0)
        pairs.extend(nodes)
    return {"pairs": pairs[:int(state.get("max_nodes", 30))], "usage": u}


async def _index(state: CrawlState) -> dict:
    created = []
    _plan = state.get("plan")
    _gm = getattr(_plan, "model", None); _gp = getattr(_plan, "provider", None)
    for p in state.get("pairs", []):
        src = p.pop("_source_url", None)
        _pub = p.pop("_published_date", None)
        _mm = p.pop("_media_model", None); _mp = p.pop("_media_provider", None)
        _mod = p.pop("_modality", None)
        creq = CreateNodeRequest(origin="system", visibility="public", source_url=src,
                                 theme=(p.get("topic") or None), gen_model=_gm, gen_provider=_gp,
                                 media_model=_mm, media_provider=_mp,
                                 modalities=([_mod] if _mod else None),
                                 published_date=_pub)
        # Respect a RAW pair's own llm_completed_fields ([] → shallow-but-complete); LLM-extracted
        # pairs carry no such key, so default them to the full set.
        filled = {**p, "context": p["answer"]}
        filled.setdefault("llm_completed_fields",
                          ["question", "answer", "label", "hover_sentence", "topic", "entities"])
        try:
            created.append(await create_node(creq, filled))
        except Exception as e:
            logger.error(f"crawl index: create_node failed: {e}")
    if created:
        # Link just the new crawled nodes (incremental ANN) — NOT an O(N²) whole-graph rebuild. The
        # heavy PageRank/cluster refresh runs on the analytics worker's cadence (+ its rolling repair).
        await edges_mod.build_edges_for([n["qa_id"] for n in created if n.get("qa_id")])
    return {"created": created}


async def harvest_page(url: str, page: dict, plan) -> tuple[list, dict]:
    """Keep a page the caller already read (dedup → archive → extract), without fetching it again.
    Used by the bots (crawler.py). Returns (nodes, usage); index them with index_pairs."""
    return await _harvest_one({"url": url, "title": (page or {}).get("title") or ""}, plan, page=page)


async def harvest_url(url: str, title: str, plan) -> tuple[list, dict]:
    """Harvest ONE known URL (scrape → dedup → archive → extract Q&A) without the discover step.
    Reused by the push-signal feed worker to ingest a brand-new article. Returns (nodes, usage)."""
    return await _harvest_one({"url": url, "title": title or ""}, plan)


async def index_pairs(pairs: list, plan) -> list:
    """Index an already-harvested batch of Q&A pairs (create nodes → rebuild edges/analytics once).
    Reused by the feed worker so many feed-discovered articles share a single graph rebuild."""
    if not pairs:
        return []
    out = await _index({"plan": plan, "pairs": pairs})
    return out.get("created", [])


def _graph_def() -> StateGraph:
    g = StateGraph(CrawlState)
    g.add_node("discover", _discover)
    g.add_node("harvest", _harvest)
    g.add_node("index", _index)
    g.add_edge(START, "discover")
    g.add_edge("discover", "harvest")
    g.add_edge("harvest", "index")
    g.add_edge("index", END)
    return g


_GRAPH = _graph_def().compile()        # checkpointer-less fallback (always available)
_CP_GRAPH = None                       # durable-checkpointer compile (lazy, once)


async def _get_graph() -> tuple[Any, bool]:
    """Return (compiled_graph, durable). Prefers the durable-checkpointer compile."""
    global _CP_GRAPH
    if _CP_GRAPH is not None:
        return _CP_GRAPH, True
    saver = await cp_mod.get_checkpointer()
    if saver is None:
        return _GRAPH, False
    _CP_GRAPH = _graph_def().compile(checkpointer=saver)
    return _CP_GRAPH, True


async def run(topic: str, plan, max_results: int = 5, max_nodes: int = 30) -> dict:
    """Run one crawl pipeline. Returns {created: [...], usage: {...}}.

    With a durable checkpointer each run gets a unique thread_id, so its state is persisted
    step by step (discover → harvest → index) and survives a process restart.
    """
    graph, durable = await _get_graph()
    config = None
    if durable:
        tid = "crawl:" + hashlib.sha1(f"{topic}:{time.time_ns()}".encode()).hexdigest()[:20]
        config = {"configurable": {"thread_id": tid}}
    final = await graph.ainvoke({"topic": topic, "plan": plan,
                                 "max_results": max_results, "max_nodes": max_nodes}, config=config)
    return {"created": final.get("created", []), "usage": final.get("usage", {})}
