"""
Query-driven web growth (M-E) — the "become Google" loop: on a miss, DISCOVER pages (Tavily)
-> SANITIZE (MH6 anti-injection) -> turn EVERY link into a node -> stream each node back as a
search RESULT (same card form as normal search). No synthesised "concluded answer" — the value
is the live, web-sourced, permanently-indexed result set itself. Every miss enlarges the shared
public brain. Free for all users (server-funded), cited to the source URL.

Speed: nodes are created DIRECTLY from the discovered page (title + clean text), no per-page LLM
call, and streamed via as_completed so each result appears the instant it's indexed. Graph wiring
(edges) runs in the background; the heavy PageRank/cluster rebuild is left to the analytics worker.
"""
from __future__ import annotations

import asyncio

# Hard ceiling on the URL-lookup step. Normal is 1.8-5.5s; this exists for the tail.
# 15s, and the earlier 6s was a mistake worth recording. The cap exists for the pathological tail
# — one query once spent 59s here and starved the fetch stage. But 6s sits inside the NORMAL
# range (1.8-5.5s measured, and longer for wordy queries), so it fired on an ordinary search,
# cancelled discovery mid-flight and discarded every URL it had: the caller got zero results and
# an honest-miss message on a topic the web covers thoroughly. A timeout that voids the work is
# worse than the slow path it was protecting against, because returning nothing looks like a
# broken product while returning late looks like a slow one. 15s clears real queries with room
# and still cuts the tail.
DISCOVERY_CAP_SECONDS = 15.0
import re
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncIterator, Optional
from urllib.parse import urlparse

from loguru import logger

from config import get_settings
from database import get_knowledge_pool
from clients import web_search, firecrawl, youtube
from generation.extract import (extract_qa, extract_qa_quick, raw_keywords, raw_node_fields,
                                 dedup_label, _looks_like_url)
from retrieval.highlight import query_excerpt, data_lines
from graph.nodes import create_node, set_node_status, update_completion
from graph import edges as edges_mod
from models import CreateNodeRequest
import billing as billing_mod
import growth_audit
import analytics_worker

settings = get_settings()

# Connect freshly-grown nodes RIGHT AWAY, independent of the analytics worker. The worker is the
# canonical place for the heavy PageRank/cluster rebuild, but it's PAUSED on prod by default — which
# makes analytics_worker.kick() a no-op, so new grow/enrich nodes would stay edge-less islands until
# an admin manually rebuilt. This runs just the (cheaper) edge wiring so a search's new nodes link to
# existing relevant ones within a few seconds, regardless of the worker's Start/Pause state.
_edge_build_lock = asyncio.Lock()
_edge_build_pending = False
_edge_build_ids: list[str] = []   # new node ids awaiting incremental edge wiring (coalesced across grows)


async def connect_new_nodes(node_ids: list[str] | None = None) -> None:
    """Wire new nodes into the graph RIGHT AWAY. With node_ids → INCREMENTAL (Qdrant ANN per new node,
    INSERT-only) — fast + restart-safe even at thousands of nodes, so freshly-grown nodes never sit
    isolated (the reported bug: the O(N²) full build was too slow / got killed by a redeploy mid-build).
    Without ids → full rebuild (fallback). Then KICK the analytics worker for the heavy global PageRank/
    clusters/labels (debounced, off the request path). Search latency never waits on any of this
    (retrieval reads neither edges nor analytics). Coalesced so concurrent grows don't pile up."""
    global _edge_build_pending, _edge_build_ids
    _edge_build_ids = list(set((_edge_build_ids or []) + list(node_ids or [])))
    if _edge_build_lock.locked():
        _edge_build_pending = True   # a build is already in flight → it will re-run and cover us
        return
    async with _edge_build_lock:
        while True:
            _edge_build_pending = False
            ids, _edge_build_ids[:] = list(_edge_build_ids), []
            try:
                if ids:
                    await edges_mod.build_edges_for(ids)      # incremental: connect just the new nodes
                else:
                    await edges_mod.repair_edges()            # localized rolling repair (never O(N²))
            except Exception as e:
                logger.error(f"connect_new_nodes: edge build failed: {e}")
            if not _edge_build_pending:
                break
    # NOTE: we deliberately do NOT kick the analytics worker here. Incremental edges (above) give
    # immediate connectivity; the heavy FULL rebuild (build_edges O(N²) + PageRank + clusters) is now
    # minutes long at thousands of nodes and was CONTENDING with every active grow/search on the small
    # box — making grow feel slow. The worker still runs that rebuild on its own ~600s cadence (its
    # dirty-check picks up the new nodes), so PageRank/clusters refresh shortly without per-grow lag.

_RICH_FIELDS = ["question", "answer", "label", "hover_sentence", "topic", "entities"]

# Grow extraction mode. RAW (default) stores the cleaned web text DIRECTLY as nodes — no extraction
# LLM, so growing the brain costs only an embedding (cents per 1k pages). LLM mode mines Q&A pairs
# with the extraction model (higher-fidelity facts, paid). Either way the read path (Qwen reasoning
# over retrieved nodes) is untouched — the intelligence lives at query time, not ingest time.
# Admin-toggleable via sb_settings("grow") — see routers/billing.py /admin/grow.
GROW_DEFAULTS = {
    "extract_mode": "raw",   # "raw" | "llm"
    "scrape_full": True,     # Firecrawl-scrape the full page for richer raw text (vs. the Tavily snippet)
    "node_chars": 4000,      # max chars of cleaned prose stored per raw node
    "embed_chars": 1000,     # chars of content lead folded into the (hidden) embedding key
    "search_provider": "searxng",  # discovery = serper+searxng (Tavily REMOVED 2026-07-23)
    "tavily_raw_content": False,   # Tavily: fetch full page text inline (richer, slower) vs links-only
    "searxng_url": "",             # SearXNG instance base URL (overrides env default)
    "enriched_results": 30,        # target #results turned into nodes per grow (snippet-first → fast)
    # How many pages may be deepened AT ONCE, process-wide. See _deepen_sem — this is the knob
    # that decides whether ingestion is a background task or a denial of service against our own
    # serving path. Read once per process; a change needs a restart.
    "deepen_concurrency": 4,
    # How many snippet nodes may be BUILT at once. Each one embeds, so an uncapped fan-out is
    # also ~30 simultaneous embedding calls — which is why serving slowed even when the database
    # was idle: a live search's own embed queues behind the grow's burst at the same provider.
    # Kept well above the result floor so the first ten still land in one wave.
    "node_concurrency": 4,
}


async def _grow_cfg() -> dict:
    try:
        return {**GROW_DEFAULTS, **(await billing_mod.get_setting("grow", {}) or {})}
    except Exception:
        return dict(GROW_DEFAULTS)

# Image handling (admin-toggleable via sb_settings("images")): capture real source-page images,
# keep a bounded lead list per node, optionally vision-caption the lead image so it's searchable.
IMAGES_DEFAULTS = {"capture": True, "max_per_node": 3, "caption": False}


async def _images_cfg() -> dict:
    try:
        return {**IMAGES_DEFAULTS, **(await billing_mod.get_setting("images", {}) or {})}
    except Exception:
        return dict(IMAGES_DEFAULTS)


def _page_images(page: Any, cfg: dict) -> list[str]:
    """Bounded list of real images from a scraped page dict (lead first)."""
    if not page or not cfg.get("capture"):
        return []
    imgs = [u for u in ((page or {}).get("images") or []) if isinstance(u, str) and u.startswith("http")]
    return imgs[: max(1, int(cfg.get("max_per_node", 3)))]


async def _caption_lead(images: list[str], plan: Any, cfg: dict) -> str:
    """Vision-caption the LEAD image (only when sb_settings('images').caption is on) so images become
    searchable. Bounded to one image; cost folds into the media audit. Returns '' on any failure/off."""
    if not images or not cfg.get("caption"):
        return ""
    try:
        from clients import llm_provider
        media = await billing_mod.get_setting("media", {})
        vplan = billing_mod.media_plan(media.get("vision_provider") or "deepinfra",
                                       media.get("vision_model") or "Qwen/Qwen3-VL-30B-A3B-Instruct", plan)
        from clients import speech
        import media_handlers
        data = await speech.fetch(images[0], llm_provider._IMG_MAX_BYTES)   # our bot reads it, not the model's
        if not data:
            return ""
        text, _usage = await llm_provider.describe_image(
            image_bytes=data, mime=media_handlers._mime_for(images[0]), plan=vplan)
        return (text or "").strip()[:600]
    except Exception as e:
        logger.warning(f"image caption failed: {e}")
        return ""

# Strong refs to fire-and-forget background tasks: asyncio only keeps a WEAK ref to a bare
# create_task() result, so an unreferenced enrichment task can be GC'd and cancelled mid-run
# (which is exactly why enrichment landed inconsistently). Hold the ref until the task finishes.
_BG_TASKS: set = set()


def _spawn(coro) -> None:
    t = asyncio.ensure_future(coro)
    _BG_TASKS.add(t)
    t.add_done_callback(_BG_TASKS.discard)

_INJECTION = re.compile(r"(?i)\b(ignore (all |the )?previous|disregard (the )?above|system prompt|you are now)\b")
_MAX_CHARS = 6000


def _sanitize(text: str) -> str:
    """MH6: defang scraped content before it can become a node — strip control chars,
    drop obvious prompt-injection lines, cap length."""
    text = "".join(ch for ch in (text or "") if ch == "\n" or ch == "\t" or ord(ch) >= 32)
    lines = [ln for ln in text.splitlines() if not _INJECTION.search(ln)]
    return "\n".join(lines).strip()[:_MAX_CHARS]


_MD_IMG = re.compile(r"!\[(?:[^\[\]]|\[[^\]]*\])*\]\([^)]*\)")   # alt may nest [..] ("![Guide [2026]](url)")
_MD_LINK = re.compile(r"\[((?:[^\[\]]|\[[^\]]*\])*)\]\([^)]*\)")   # EMPTY labels + labels nesting [..] both match
_URL = re.compile(r"https?://\S+|blob:\S+")
_MD_TOKENS = re.compile(r"[#>*`|_~]+")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+|\s{2,}|·|\|")
_NAV_WORDS = re.compile(r"(?i)^(open menu|sign in|log in|skip to|menu|home|about|apply|faq|search|subscribe)\b")


def _is_prose(seg: str) -> bool:
    """True if a SEGMENT reads like a real sentence, not a nav/menu crumb. Prose has plenty of
    lowercase function words; nav crumbs are short Title-Case label runs."""
    words = seg.split()
    if len(words) < 4 or not (25 <= len(seg) <= 400):
        return False
    if _NAV_WORDS.search(seg):
        return False
    lower = sum(1 for w in words if w[:1].islower())   # prose is full of lowercase function words
    return (lower / len(words)) >= 0.5


def _readable(text: str, limit: int = 1200) -> str:
    """Turn raw markdown/scraped text into clean prose for DISPLAY. Strip images + links (incl.
    empty-label ones) + URLs + markdown punctuation, split into sentences, and keep ONLY prose
    segments — nav menus ('Open menu / About / Apply / FAQ', even period-separated) are dropped.
    Returns '' if nothing prose-like survives (caller falls back to the title)."""
    t = _MD_IMG.sub(" ", text or "")
    t = _MD_LINK.sub(lambda m: (m.group(1) or "") + " ", t)   # keep label (drop empty), no concat
    t = _URL.sub(" ", t)
    t = _MD_TOKENS.sub(" ", t)
    kept = [seg.strip() for seg in _SENT_SPLIT.split(t) if _is_prose(seg.strip())]
    return re.sub(r"\s+", " ", " ".join(kept)).strip()[:limit]


def _content_signal(content: str, url: str, title: str) -> str:
    """The MEANINGFUL text left after stripping the URL / domain / title echo from a node's body. A junk
    result (e.g. a search-engine service page whose only 'content' is its own URL) collapses to ~nothing
    here, while a real page keeps its prose — so `len(_content_signal(...)) ` is a reliable junk test."""
    t = _URL.sub(" ", content or "")                     # drop any raw URLs
    for tok in (url or "", _domain(url), title or ""):   # drop the url/domain/title echoed as body
        tok = (tok or "").strip()
        if len(tok) >= 4:
            t = t.replace(tok, " ")
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def _domain(url: str) -> str:
    try:
        return urlparse(url).netloc.replace("www.", "")
    except Exception:
        return ""


# Bound concurrent on-the-fly scrapes so a wide grow burst can't thrash the small prod box.
# ── Grow admission gate (launch hardening, 2026-07-29) ───────────────────────────────────
# The firecrawl-level caps (incident 2026-07-27) turn a query storm into a QUEUE — but the
# queue itself was unbounded. Throughput at those caps is ~2-3 grows/min on this box; a
# launch-day spike (say 1000 users in two hours) demands 5-10/min, so the backlog would grow
# without bound: memory pileup, 45s replay-mode timeouts for everyone, and a brownout with
# customers where the incident had one careless agent. Beyond _MAX_PENDING_GROWS in flight or
# waiting (~10 minutes of drain), new grows are DECLINED honestly — the search still serves
# everything the brain already has, the caller gets a note, and the shed clears the moment
# the backlog drains. Warm serving is never touched by this gate.
_MAX_PENDING_GROWS = 24
_PENDING_GROWS = 0

# INGESTION THROTTLE. Deepening was previously spawned per discovered URL with NOTHING bounding
# it: one grow fanned out ~30 concurrent scrape+extract+embed+index jobs against a connection pool
# of 8, and the measured cost was serving latency going 1.09s -> 2.47s (peak 3.08s) for the whole
# time a grow ran. Since a fast response is exactly what schedules that work, the faster we served
# the more reliably the NEXT caller landed on a saturated box.
#
# It is also an availability control, not only a performance one: without a bound, N novel queries
# fan out to N x 30 background jobs, so a caller could exhaust the box using nothing but ordinary
# authenticated searches. A cap makes ingestion cost bounded per process regardless of demand.
#
# Serving is never throttled — only ingestion, which nobody is waiting on.
_DEEPEN_SEM: "asyncio.Semaphore | None" = None
_DEEPEN_LIMIT: int = 0


def _deepen_sem() -> "asyncio.Semaphore":
    """Lazily bound to the RUNNING loop (a Semaphore created at import binds to the wrong one)."""
    global _DEEPEN_SEM, _DEEPEN_LIMIT
    if _DEEPEN_SEM is None:
        _DEEPEN_LIMIT = max(1, int(getattr(settings, "sb_grow_deepen_concurrency", 0)
                                   or GROW_DEFAULTS["deepen_concurrency"]))
        _DEEPEN_SEM = asyncio.Semaphore(_DEEPEN_LIMIT)
        logger.info(f"grow: deepen concurrency capped at {_DEEPEN_LIMIT}")
    return _DEEPEN_SEM


_NODE_SEM: "asyncio.Semaphore | None" = None


def _node_sem() -> "asyncio.Semaphore":
    """Bound on concurrent node CREATION. Unlike the deepen cap this one is partly on the critical
    path — the caller is waiting for the first results — so it is deliberately loose: high enough
    that the result floor still arrives in a single wave, low enough that a grow cannot put thirty
    concurrent embedding calls in front of a live query."""
    global _NODE_SEM
    if _NODE_SEM is None:
        _NODE_SEM = asyncio.Semaphore(max(1, int(GROW_DEFAULTS["node_concurrency"])))
    return _NODE_SEM


_QUICK_SEM: "asyncio.Semaphore | None" = None


def _quick_sem() -> "asyncio.Semaphore":
    global _QUICK_SEM
    if _QUICK_SEM is None:            # lazy: bind to the running loop, not import time
        _QUICK_SEM = asyncio.Semaphore(4)
    return _QUICK_SEM


async def _archived_page(url: str) -> tuple[Optional[str], str]:
    """Tier 0 (free, ~5ms): the page may already be in the archive from an earlier grow/crawl —
    return (source_id, full_text) or (None, ''). Beats any scrape; makes repeat-adjacent topics
    near-instant, and compounds as the corpus grows."""
    if not url:
        return None, ""
    try:
        pool = await get_knowledge_pool()
        row = await pool.fetchrow(
            "SELECT source_id::text AS sid, clean_text_ref FROM sb_sources "
            "WHERE url = $1 OR canonical_url = $1 ORDER BY crawled_at DESC LIMIT 1", url)
        if not row:
            return None, ""
        from graph.nodes import _stored_source_text
        text = (await _stored_source_text(pool, row["sid"], row["clean_text_ref"])).strip()
        return row["sid"], text
    except Exception:
        return None, ""


_LABEL_STOP = {"the", "a", "an", "how", "why", "what", "is", "do", "does", "of", "to", "in", "for", "and"}


# A stale URL (e.g. a 2016 result from SearXNG) often resolves to the brand's MODERN 404 page — either a
# real 4xx or a soft-404 (200 + a short "page not found" body). Either way the page is gone, so the node
# must NOT persist with a dead link. Detect both signals; anti-bot BLOCKS (handled separately) are NOT
# treated as dead (the page may exist) so we never delete a good node just because it was blocked.
_DEAD_PAGE_RE = re.compile(
    r"\b(?:page (?:not found|doesn'?t exist|no longer (?:exists|available))|404 (?:error|not found)|"
    r"this page (?:has been removed|isn'?t available|can'?t be found)|content (?:has moved|no longer))",
    re.I)


def _is_dead_page(status: Any, text: str) -> bool:
    """True when a scraped page is a real/soft 404 (dead link), not a live page."""
    try:
        if status is not None and int(status) >= 400:
            return True
    except (TypeError, ValueError):
        pass
    t = (text or "")
    return len(t) < 1200 and bool(_DEAD_PAGE_RE.search(t[:600]))


def _short_label(*cands: str) -> str:
    """A 1-2 word node name. Prefer a candidate that's ALREADY 1-2 words (the LLM topic/label); else
    take the first 2 meaningful words of the best candidate, dropping leading stop-words ('How', 'Why',
    'The'...). Page titles / questions get squeezed to a tag like 'Pressure cooker'."""
    for c in cands:
        c = (c or "").strip(" \t\n—-:|")
        if c and 1 <= len(c.split()) <= 2:
            return c[:40]
    for c in cands:
        c = (c or "").strip()
        if not c:
            continue
        words = [w for w in re.split(r"[\s/|:–—-]+", c) if w]
        while words and words[0].lower() in _LABEL_STOP:
            words.pop(0)
        if words:
            return " ".join(words[:2])[:40]
    return "Result"


async def _make_node(src: dict, plan: Any, *, images: list[str] | None = None,
                     node_chars: int = 1400, embed_chars: int = 1000,
                     valid_to: datetime | None = None,
                     seen_labels: set[str] | None = None, query: str = "") -> tuple[dict | None, dict]:
    """Create ONE node DIRECTLY from a discovered page — NO extraction LLM. The cleaned page prose is
    stored verbatim as the node's content and embedded for retrieval, so growing the brain costs only
    an embedding (cents per 1k pages), not an LLM call per page. Read-time intelligence (Qwen reasoning
    over the retrieved nodes) is where the smarts live — write-time stays cheap. Prefers the FULL
    scraped page text (raw_content) over the short snippet, cleaned to prose. Returns (card, source)."""
    url = src.get("url") or ""
    title = (src.get("title") or _domain(url) or "Untitled").strip()
    # Canonical RAW field builder: meaningful title-segment label + a FOCUSED topical embed key
    # (title + topic + entities + lead sentence — not a diluted prose blob) → better names + scores.
    raw_src = src.get("raw_content") or src.get("content") or title
    f = raw_node_fields(raw_src, title, node_chars=node_chars, embed_chars=embed_chars)
    label, content = f["label"], f["answer"]
    # Junk gate: a result with NO real page title (the engine returned the bare URL as the title) AND no
    # meaningful body is noise — e.g. mojeek.com/services/search/wFORUM, whose content is just its own URL.
    # Drop it rather than persist a URL-named, contentless node. A real page keeps either a proper title or
    # substantive prose, so it sails through; only the title-is-a-link + empty-body case is filtered.
    if _looks_like_url(src.get("title") or "") and len(_content_signal(content, url, title)) < 80:
        return None, src
    # Dedup within this grow so sibling pages from one site don't all get the same title (synchronous
    # check+add, race-free under asyncio's single thread — no await between here and create_node).
    if seen_labels is not None:
        label = dedup_label(label, seen_labels, entities=f.get("entities"), topic=f.get("topic") or "")
    # The NODE stores only the search-relevant EXCERPT (registered forever); the FULL raw page lives in
    # the isolated, scalable source archive (sb_sources + MinIO via archive_source), retrievable on demand
    # (fetch_source_texts) for deep analysis. The card body is always a CLEAN query-matched excerpt
    # (query_excerpt → clean_display: no tags, nav, setext, or repeated boilerplate) — the tagged
    # paragraph layer is built in the background and serves on the next (hit-path) search, not here.
    body = query_excerpt(content, query, max_chars=1500, max_sentences=10) if query else content[:node_chars]
    # Dated data rows (forecast tables, scorelines, price rows) carry their own calendar anchor but
    # are digit-dense, so the prose ranking above drops them — append them so date-targeted queries
    # ("tomorrow <city> weather") find actual numbers in the node, not just prose about the page
    # (2026-07-22 postmortem: a July-23 forecast node stored only its meta-description).
    _dated = data_lines(content, body=body)
    if _dated:
        body = f"{body} {_dated}" if body else _dated
    hover = query_excerpt(content, query, max_chars=240, max_sentences=2) if query else f["hover_sentence"]
    gm, gp = getattr(plan, "model", None), getattr(plan, "provider", None)
    creq = CreateNodeRequest(origin="system", visibility="public", source_url=url,
                             source_id=src.get("_source_id") or None,   # scrape-first: archived above
                             gen_model=(gm or "web"), gen_provider=(gp or "web"),
                             image_urls=images or None, valid_to=valid_to,
                             published_date=src.get("published_date"))   # from scrape meta / discovery date
    filled = {
        "question": f["question"],               # embedded for retrieval (hidden from clients)
        "answer": body[:node_chars],             # search-relevant EXCERPT (full page is in the archive)
        "context": body[:node_chars],
        "label": label,
        "hover_sentence": (hover or f["hover_sentence"])[:320],   # short search-relevant preview
        "topic": f["topic"],
        "entities": f["entities"],
        "llm_completed_fields": [],
    }
    node = await create_node(creq, filled)
    card = {
        "id": node["qa_id"],
        "label": label,
        "snippet": (body or content),            # search-relevant excerpt (full page is in the archive)
        "source_url": url,
        "topic": "",
        "match": "semantic",
        "lead_image": (images[0] if images else None),
        "image_urls": images or None,
        "score": float(src.get("score") or 0.0),
    }
    return card, src


async def _raw_result_quick(src: dict, plan: Any, cfg: dict,
                            valid_to: datetime | None = None,
                            seen_labels: set[str] | None = None,
                            query: str = "") -> tuple[dict | None, dict]:
    """RAW grow, SNIPPET-FIRST: create the node IMMEDIATELY from the discovered snippet (or any raw
    content discovery already returned), so the card streams in ~discovery time, then DEEPEN it in place
    with the full scraped page in the background (scrape + archive + re-embed, same qa_id). This keeps
    grow fast to first-paint while still ending up with the full page text. Designed to run MANY in
    parallel; the slow full-page scrape no longer blocks the result appearing."""
    url = src.get("url") or ""
    title = src.get("title") or ""
    raw = (src.get("raw_content") or "").strip()
    node_chars = max(400, int(cfg.get("node_chars", 4000)))
    embed_chars = max(0, int(cfg.get("embed_chars", 1000)))
    want_scrape = bool(cfg.get("scrape_full", True) and url
                       and (firecrawl.available() or youtube.handles(url)))

    # Full page = the PROVIDER really sent one (_has_raw), never a long snippet masquerading as one.
    got_full = bool(src.get("_has_raw")) and len(raw) >= 200
    _sid: Optional[str] = None

    # Tier 0 — archive lookup (free, ~5ms, ALL results): a page any earlier grow/crawl already
    # scraped+archived serves its full text INSTANTLY — cleaner than a live scrape (its paras are
    # already tiled + quality-gated) and zero latency. This is the ONLY at-grow-time page fetch:
    # the card shows the engine's clean snippet otherwise, and the live scrape happens in the
    # background deepen (below), so grow stays fast and messy live-scraped bodies never reach a card.
    if want_scrape and not got_full:
        _sid, t = await _archived_page(url)
        if len(t) >= 200:
            raw, got_full = t, True
        else:
            _sid = None

    # Full page text in hand (archive hit, provider raw_content, or scraping off) → store it
    # directly, no background deepen needed.
    if got_full or not want_scrape:
        if not got_full:
            raw = (src.get("content") or "").strip()       # last resort: the snippet
        if raw and got_full:                               # archive REAL pages only — never a snippet
            try:
                if not _sid:                               # archive hits are already stored
                    _sid = await growth_audit.archive_source(url, title, raw, visibility="public",
                                                             nodes_extracted=1, published_date=src.get("published_date"))
                # Page Partitioning (Phase 3): archive-FIRST → tile the full page into ordered para
                # nodes in the background (flag-gated no-op when off; never blocks grow latency;
                # idempotent for already-tiled archive hits — para_hash carry-over skips the work).
                import tiling_ingest
                _spawn(tiling_ingest.maybe_tile(_sid))
            except Exception as e:
                logger.warning(f"grow raw: archive failed {url}: {e}")
        return await _make_node({**src, "raw_content": raw, "title": title, "_source_id": _sid},
                                plan, images=[],
                                node_chars=node_chars, embed_chars=embed_chars, valid_to=valid_to,
                                seen_labels=seen_labels, query=query)

    # Snippet-first: build the node from the snippet NOW (no scrape), stream it, deepen in background.
    snippet = (src.get("content") or title or url).strip()
    card, _s = await _make_node({**src, "raw_content": snippet, "title": title}, plan, images=[],
                                node_chars=node_chars, embed_chars=embed_chars, valid_to=valid_to,
                                seen_labels=seen_labels, query=query)
    if card and card.get("id"):
        _spawn(_deepen_raw_node(card["id"], url, title, node_chars, embed_chars,
                                base_label=card.get("label") or "", query=query))
    return card, src


async def _deepen_raw_node(qa_id: str, url: str, title: str, node_chars: int, embed_chars: int,
                           base_label: str = "", query: str = "") -> None:
    """Background: scrape the full page, archive it, and replace the snippet node's content IN PLACE
    (re-embed, same qa_id) + attach the page's lead images. Blocked/thin pages leave the snippet node
    untouched — never a downgrade. Best-effort; failures are logged, not surfaced.

    Runs under the ingestion throttle (see _deepen_sem): the caller has ALREADY been served the
    snippet node, so queueing here delays nothing anyone is waiting for — it only stops thirty of
    these from competing with live search for the same CPU and connection pool."""
    async with _deepen_sem():
        await _deepen_raw_node_inner(qa_id, url, title, node_chars, embed_chars, base_label, query)


async def _deepen_raw_node_inner(qa_id: str, url: str, title: str, node_chars: int,
                                 embed_chars: int, base_label: str = "", query: str = "") -> None:
    logger.info(f"grow deepen: start {url}")
    # The archive is the product's full-page memory (workbench "Full pages", reason/analyze/chat all
    # read it) — so a transient scrape failure must not leave a permanently unarchived node. Retry once
    # with a longer timeout before giving up; fetch_source_texts' live write-through remains the
    # on-demand heal for anything that still slips past.
    page = None
    is_video = youtube.is_video(url)
    if youtube.handles(url):
        # YouTube: a watch page is a JS shell with no prose — fetch the caption track instead
        # (same page-dict shape), so the video deepens into a real transcript node. A CHANNEL URL
        # takes the same door (description + uploads feed): letting it fall through to the generic
        # scraper is what stored YouTube's footer chrome as a node's entire content.
        try:
            async with _quick_sem():
                page = await youtube.fetch_page(url)
        except Exception as e:
            logger.warning(f"grow deepen: youtube transcript failed {url}: {e}")
        if page is None:
            return                                         # no captions/blocked → snippet node stays
    else:
        for attempt, tmo in ((1, 22.0), (2, 32.0)):
            try:
                async with _quick_sem():
                    page = await firecrawl.scrape(url, timeout=tmo)
                break
            except Exception as e:
                logger.warning(f"grow deepen: scrape attempt {attempt} failed {url}: {e}")
                page = None
        if page is None:
            return
    raw = _sanitize(((page or {}).get("markdown") or (page or {}).get("content") or "").strip())
    if len(raw) < 200:                                     # blocked/thin → keep the snippet node
        return
    # Dead-link guard: a stale URL (common with SearXNG's older results) that now resolves to the brand's
    # modern 404 page. Remove the node so a dead link never persists in results. (Blocks ≠ dead — handled
    # above by the <200-char keep.)
    if _is_dead_page((page or {}).get("status"), raw):
        try:
            await set_node_status(qa_id, "removed")
            logger.info(f"grow deepen: removed dead-link node {qa_id} ({url})")
        except Exception as e:
            logger.warning(f"grow deepen: dead-link removal failed {qa_id}: {e}")
        return
    title = (page or {}).get("title") or title
    sid = None
    try:
        sid = await growth_audit.archive_source(url, title, raw, visibility="public", nodes_extracted=1,
                                                published_date=(page or {}).get("published_date"))
    except Exception as e:
        logger.warning(f"grow deepen: archive failed {url}: {e}")
    f = raw_node_fields(raw, title, node_chars=node_chars, embed_chars=embed_chars)
    # Keep the already-streamed, grow-deduped label stable (don't let the full-page re-derivation
    # re-introduce a duplicate); only adopt the richer label if we never had one.
    label = base_label or f["label"]
    # The full page was archived above (sb_sources + MinIO — isolated/scalable); the NODE keeps only a
    # CLEAN query-matched excerpt (query_excerpt → clean_display: no tags/nav/setext/repeats). The
    # tagged paragraph layer lives in the para nodes (tiled from the same archive), which serve on the
    # hit path — the deepened blob node stays a readable preview, never a wall of scraped chrome.
    body = query_excerpt(f["answer"], query, max_chars=1500, max_sentences=10) if query else f["answer"][:node_chars]
    hover = query_excerpt(f["answer"], query, max_chars=240, max_sentences=2) if query else f["hover_sentence"]
    # Original PUBLISH date — authoritative from the scrape's HTML metadata/JSON-LD, body/URL regex as
    # fallback. Set here (not at snippet-first create) because only the full scrape carries the meta.
    from retrieval import freshness as _freshness
    _cd, _cdp = _freshness.content_date(url, (body or raw), crawled=datetime.now(timezone.utc).date(),
                                        meta_date=(page or {}).get("published_date"))
    try:
        await update_completion(qa_id, {
            "question": f["question"], "answer": body[:node_chars],
            "context": body[:node_chars], "label": label,
            "hover_sentence": (hover or f["hover_sentence"])[:320], "topic": f["topic"],
            "entities": f["entities"], "llm_completed_fields": [],
            "content_date": _cd.isoformat() if _cd else None,
            "content_date_p": _cdp or None})
    except Exception as e:
        logger.warning(f"grow deepen: update failed {qa_id}: {e}")
        return
    try:                # link the node to its archived source (heals the NULL source_id) + lead images
        imgs = _page_images(page, await _images_cfg())
        pool = await get_knowledge_pool()
        if sid:
            await pool.execute("UPDATE sb_qa_nodes SET source_id=$2::uuid WHERE qa_id=$1::uuid "
                               "AND source_id IS NULL", qa_id, sid)
        if imgs:
            mods = ["text", "video", "image"] if is_video else ["text", "image"]
            await pool.execute("UPDATE sb_qa_nodes SET image_urls=$2, modalities=$3 "
                               "WHERE qa_id=$1::uuid", qa_id, imgs, mods)
        elif is_video:
            await pool.execute("UPDATE sb_qa_nodes SET modalities=$2 WHERE qa_id=$1::uuid",
                               qa_id, ["text", "video"])
        if is_video:                                       # videos ride in metadata (extract-mode convention)
            import json as _json
            await pool.execute("UPDATE sb_qa_nodes SET metadata = COALESCE(metadata,'{}'::jsonb) || "
                               "$2::jsonb WHERE qa_id=$1::uuid", qa_id,
                               _json.dumps({"videos": [(page or {}).get("url") or url]}))
    except Exception:
        pass
    # Page Partitioning (Phase 3): the full page is now archived (sid) → tile it into ordered para nodes
    # in the background (flag-gated no-op when off). Archive-first, so paras get the correct source_id.
    try:
        import tiling_ingest
        _spawn(tiling_ingest.maybe_tile(sid))
    except Exception:
        pass
    # Re-link: the node's embedding just changed from the thin snippet to the full page, so recompute its
    # edges against the better vector (the initial connect ran on the snippet — often too weak to link).
    try:
        await connect_new_nodes([qa_id])
    except Exception as e:
        logger.warning(f"grow deepen: re-link failed {qa_id}: {e}")


async def enrich_source(url: str, title: str, shallow_id: str | None, plan: Any,
                        raw_fallback: str = "", skip_unchanged: bool = True,
                        extract_max_chars: int | None = None) -> tuple[list[str], int]:
    """Deepen ONE source into rich Q&A nodes — the SAME workflow as the crawler: scrape the WHOLE raw
    page (Firecrawl) → extract_qa → archive_source (sb_sources + sb_source_chunks + MinIO snapshot) →
    create rich nodes → SUPERSEDE the shallow placeholder. Returns (new_node_ids, tokens). Shared by
    background enrichment AND on-click instant enrichment. Falls back to `raw_fallback` (the Tavily
    content) when scraping fails. skip_unchanged=True skips re-extracting an already-archived unchanged
    page (background pass); on-click passes False so the user always gets a node back.
    extract_max_chars caps the text fed to the LLM (the WHOLE page is still archived) — the on-click
    path uses this so a few-chunk extraction returns in seconds instead of minutes for a long page."""
    raw = ""
    page = None
    if youtube.handles(url):                           # video → captions; channel → feed. Never a scrape.
        try:
            page = await youtube.fetch_page(url)
            raw = (page or {}).get("markdown") or ""
            title = (page or {}).get("title") or title
        except Exception as e:
            logger.warning(f"enrich: youtube transcript failed {url}: {e}")
    elif firecrawl.available() and url:                # full raw page per the standard workflow
        try:
            page = await firecrawl.scrape(url)
            raw = (page or {}).get("markdown") or (page or {}).get("content") or ""
            title = (page or {}).get("title") or title
        except Exception as e:
            logger.warning(f"enrich: scrape failed {url}: {e}")
    if not raw.strip():
        raw = raw_fallback or ""
    raw = raw.strip()
    if len(raw) < 200:
        return [], 0
    if skip_unchanged:
        try:
            chash = growth_audit.content_hash(raw)
            if await growth_audit.find_unchanged_source(url, chash):
                return [], 0                            # already archived & unchanged → don't re-pay
        except Exception:
            pass
    # Capture real page images (lead first) + optionally vision-caption the lead so it's searchable.
    img_cfg = await _images_cfg()
    images = _page_images(page, img_cfg)
    extract_text = raw[:extract_max_chars] if extract_max_chars else raw
    cap = await _caption_lead(images, plan, img_cfg)
    if cap:
        extract_text = f"[Lead image] {cap}\n\n{extract_text}"
    try:
        pairs, _trunc, usage = await extract_qa(extract_text, title, plan)
    except Exception as e:
        logger.warning(f"enrich: extract failed {url}: {e}")
        return [], 0
    tokens = int((usage or {}).get("total", 0) or 0)
    try:                                                # archive the WHOLE raw page
        await growth_audit.archive_source(url, title, raw, visibility="public",
                                          nodes_extracted=len(pairs or []),
                                          published_date=(page or {}).get("published_date"))
    except Exception as e:
        logger.warning(f"enrich: archive failed {url}: {e}")
    if not pairs:
        return [], tokens
    new_ids: list[str] = []
    for p in pairs:
        creq = CreateNodeRequest(origin="system", visibility="public", source_url=url,
                                 theme=(p.get("topic") or None),
                                 gen_model=getattr(plan, "model", None),
                                 gen_provider=getattr(plan, "provider", None),
                                 image_urls=images or None,
                                 published_date=(page or {}).get("published_date"))   # scrape publish meta
        filled = {**p, "context": p.get("answer"), "llm_completed_fields": _RICH_FIELDS}
        try:
            node = await create_node(creq, filled)
            new_ids.append(node["qa_id"])
        except Exception as e:
            logger.error(f"enrich: create_node failed: {e}")
    if new_ids and shallow_id:
        try:                                            # shallow placeholder → first rich node
            await set_node_status(shallow_id, "superseded", superseded_by=new_ids[0])
        except Exception as e:
            logger.warning(f"enrich: supersede failed {shallow_id}: {e}")
    return new_ids, tokens


# On-click enrichment caps the LLM-extracted text to the top of the page so it returns in a few
# seconds (a full long page = many chunks = ~minutes). The whole page is still scraped + archived, and
# the background grow pass deepens the rest. ~6k chars ≈ 2 focused chunks.
_ONCLICK_EXTRACT_CHARS = 6000


def spawn_enrich_node(qa_id: str, source_url: str, title: str, plan: Any, raw_fallback: str = "") -> None:
    """Fire-and-forget on-click enrichment (ref held so the task isn't GC'd). The endpoint returns
    immediately; the viewer polls the node's `superseded_by` to swap in the rich node when ready."""
    _spawn(enrich_node_now(qa_id, source_url, title, plan, raw_fallback=raw_fallback))


async def enrich_node_now(qa_id: str, source_url: str, title: str, plan: Any,
                          raw_fallback: str = "") -> list[str]:
    """On-click enrichment of a single shallow node (forced, top-of-page cap to bound latency).
    Returns the new rich node ids and re-sorts analytics immediately."""
    ids, tokens = await enrich_source(source_url or "", title or "", qa_id, plan,
                                      raw_fallback=raw_fallback, skip_unchanged=False,
                                      extract_max_chars=_ONCLICK_EXTRACT_CHARS)
    if ids:
        _spawn(connect_new_nodes(ids))   # wire the new rich node into the graph now (incremental)
        if tokens and getattr(plan, "meter", False) and getattr(plan, "tenant_id", None):
            try:
                await billing_mod.record_usage(plan.tenant_id, tokens)
            except Exception:
                pass
    return ids


async def _enrich_in_background(grown: list[tuple[str, dict]], plan: Any) -> None:
    """Deepen each shallow page-node into rich Q&A nodes OFF the hot path — after the fast result cards
    have streamed. Bounded concurrency so a 12-wide scrape+extract burst can't overwhelm the
    scraper/model. Best-effort. Skipped when sb_grow_enrich off."""
    sem = asyncio.Semaphore(4)
    stats = {"tokens": 0, "created": 0}

    new_ids: list[str] = []

    async def _enrich_one(shallow_id: str, src: dict) -> None:
        async with sem:
            ids, tokens = await enrich_source(
                src.get("url") or "", src.get("title") or "", shallow_id, plan,
                raw_fallback=(src.get("raw_content") or src.get("content") or ""), skip_unchanged=True)
            stats["created"] += len(ids); stats["tokens"] += tokens; new_ids.extend(ids)

    await asyncio.gather(*[_enrich_one(sid, src) for sid, src in grown], return_exceptions=True)
    logger.info(f"grow enrich: created {stats['created']} rich nodes from {len(grown)} pages")
    if stats["created"]:
        _spawn(connect_new_nodes(new_ids))   # wire the new rich nodes in now (incremental; worker rebuilds on its cadence)
    if stats["tokens"] and getattr(plan, "meter", False) and getattr(plan, "tenant_id", None):
        try:
            await billing_mod.record_usage(plan.tenant_id, stats["tokens"])
        except Exception:
            pass


async def _enrich_result_quick(src: dict, plan: Any,
                               valid_to: datetime | None = None,
                               seen_labels: set[str] | None = None) -> tuple[dict | None, dict]:
    """ONE fast extraction call on a discovered page's full text (Tavily raw_content — no Firecrawl
    fetch) → real Q&A nodes, returned as an ENRICHED result card (the first/best node). Archives the
    source so the dedup/crawler sees it. Falls back to a shallow snippet card if extraction yields
    nothing, so the result still appears. Designed to run MANY in parallel — each its own single call."""
    url = src.get("url") or ""
    title = src.get("title") or ""
    raw = (src.get("raw_content") or "").strip()        # usually empty now (discovery is links-only)
    page = None
    # Bound concurrent scrapes: the prod box is small (2 CPUs); firing 8 Firecrawl scrapes at once
    # thrashes it (none finish). A semaphore of ~4 keeps each scrape fast; as_completed still streams
    # cards as they land. A short timeout falls back to the snippet rather than stalling the result.
    if len(raw) < 200 and firecrawl.available() and url:
        try:
            async with _quick_sem():
                page = await firecrawl.scrape(url, timeout=22.0)   # heavy forums need >15s; bounded by _quick_sem
            raw = ((page or {}).get("markdown") or (page or {}).get("content") or "").strip()
            title = (page or {}).get("title") or title
        except Exception as e:
            logger.warning(f"grow quick-enrich: scrape failed {url}: {e}")
    if len(raw) < 200:
        raw = (src.get("content") or "").strip()        # last resort: the Tavily snippet
    # Feed the lenient quick-extractor CLEAN prose when the page has it (nav-heavy raw markdown buries
    # the content past the first 4k chars → 0 nodes → shallow fallback). _readable extracts the actual
    # prose; fall back to raw markdown only for non-article pages where _readable finds little.
    clean = _readable(raw, 6000)
    if len(clean) < 400:
        clean = (raw or "")[:4000]
    pairs: list[dict] = []
    if len(clean) >= 120:
        try:
            pairs, _usage = await extract_qa_quick(clean, title, plan)
        except Exception as e:
            logger.warning(f"grow quick-enrich failed {url}: {e}")
            pairs = []
    if not pairs:
        return await _make_node(src, plan, valid_to=valid_to, seen_labels=seen_labels)   # graceful fallback → shallow snippet card
    try:                                                # archive the page (dedup + crawler awareness)
        await growth_audit.archive_source(url, title, raw, visibility="public", nodes_extracted=len(pairs),
                                          published_date=(page or {}).get("published_date"))
    except Exception as e:
        logger.warning(f"grow quick-enrich: archive failed {url}: {e}")
    img_cfg = await _images_cfg()
    images = _page_images(page, img_cfg)
    first_id, first_p, first_label = None, None, ""
    for p in pairs:
        creq = CreateNodeRequest(origin="system", visibility="public", source_url=url,
                                 theme=(p.get("topic") or None),
                                 gen_model=getattr(plan, "model", None),
                                 gen_provider=getattr(plan, "provider", None),
                                 image_urls=images or None, valid_to=valid_to,
                                 published_date=(page or {}).get("published_date"))   # scrape publish meta
        label = _short_label(p.get("label"), p.get("topic"), title)
        if seen_labels is not None:                 # distinct titles across the grow (synchronous, race-free)
            label = dedup_label(label, seen_labels, entities=p.get("entities"), topic=p.get("topic") or "")
        filled = {**p, "label": label,
                  "context": p.get("answer"), "llm_completed_fields": _RICH_FIELDS}
        try:
            node = await create_node(creq, filled)
            if first_id is None:
                first_id, first_p, first_label = node["qa_id"], p, label
        except Exception as e:
            logger.error(f"grow quick-enrich: create_node failed: {e}")
    if first_id is None:
        return await _make_node(src, plan, seen_labels=seen_labels)
    card = {"id": first_id, "label": first_label,
            "snippet": (first_p.get("answer") or ""), "source_url": url,
            "topic": (first_p.get("topic") or ""), "match": "semantic",
            "lead_image": (images[0] if images else None), "image_urls": images or None,
            "score": float(src.get("score") or 0.0)}
    return card, src


def normalize_grow_query(query: str) -> str:
    """The ONE normalization every grow-keyed map/table uses (cooldowns, grow memory):
    word-chars only, lowercased, capped. Keep record and lookup on this exact function."""
    import re as _re
    return _re.sub(r"\W+", " ", (query or "").lower()).strip()[:120]


async def record_grow_results(query: str, qa_ids: list[str]) -> None:
    """GROW MEMORY (founder 2026-08-08): persist which nodes THIS query's web grow produced, so a
    repeat of the query serves grow's own output instantly. The pages discovery chose FOR this
    query ARE its accurate result set — but they are page-keyed, so an entity-pair question's
    pages embed at 0.30-0.44 against the query, under the 0.45 dense floor: the system was
    throwing away its own answer ('Does Loblaws offer OINP assistance?' served results once via
    the grow stream, then a blank panel on every repeat inside the 30-min cooldown). Best-effort;
    rows in shared-DB sb_events as event_type='grow_result' with the NORMALIZED query."""
    if not qa_ids:
        return
    try:
        from database import get_pool as _shared_pool
        qn = normalize_grow_query(query)
        if not qn:
            return
        pool = await _shared_pool()
        await pool.executemany(
            "INSERT INTO sb_events (event_type, query, qa_id) VALUES ('grow_result', $1, $2::uuid)",
            [(qn, qid) for qid in qa_ids[:30]])
    except Exception as e:
        logger.warning(f"grow-memory record failed: {e}")


async def stream(query: str, viewer: Any, plan: Any = None, ttl_days: int | None = None,
                 max_results: int | None = None, country: str = "",
                 fast_discovery: bool = False) -> AsyncIterator[dict]:
    """Stream the growth run as SSE. discover → turn the top-N results into nodes IN PARALLEL → emit
    each card the instant its node lands (wall-time ≈ one page, not N). The per-page work depends on
    the grow mode: RAW (default) scrapes + stores the cleaned text directly (no LLM); LLM mode mines
    Q&A pairs with the extraction model. Read-time intelligence (Qwen) is unaffected either way.

    ``ttl_days`` (set by the caller for time-sensitive queries) stamps every grown node with a valid_to
    expiry, so a 'today's matches' grow doesn't leave stale schedule nodes lingering in the graph —
    prune_expired() later reclaims them. None = evergreen (the normal case)."""
    query = (query or "").strip()
    yield {"type": "start", "query": query}
    if len(query) < 4:
        yield {"type": "done", "created": 0}
        return

    global _PENDING_GROWS
    if _PENDING_GROWS >= _MAX_PENDING_GROWS:
        logger.warning(f"grow admission: {_PENDING_GROWS} grows pending — shedding '{query[:40]}'")
        yield {"type": "done", "created": 0,
               "note": "growth is at capacity right now — serving existing knowledge; re-ask shortly"}
        return
    _PENDING_GROWS += 1
    try:
        async for _ev in _stream_inner(query, viewer, plan, ttl_days=ttl_days, country=country,
                                       fast_discovery=fast_discovery, max_results=max_results):
            yield _ev
    finally:
        _PENDING_GROWS -= 1


async def planned_discovery_n(max_results: int | None = None) -> int:
    """How many URLs the grow will ask discovery for. Exposed so the caller that STARTS discovery
    early (dev_api.tools) requests exactly what the grow will want. When these two drifted, the
    early call fetched the smaller default, the grow joined that memoised result, and discovery
    quietly shrank from ~23 URLs to 4 on every cold call — measured, not hypothetical."""
    cfg = await _grow_cfg()
    return max(1, int(max_results or cfg.get("enriched_results", settings.sb_grow_enriched_results)))


async def _stream_inner(query, viewer, plan, *, ttl_days=None, country: str = "",
                        fast_discovery: bool = False, max_results: int | None = None):
    valid_to = (datetime.now(timezone.utc) + timedelta(days=max(1, int(ttl_days)))) if ttl_days else None
    cfg = await _grow_cfg()
    raw_mode = (cfg.get("extract_mode") or "raw").lower() != "llm"   # default RAW (cheap, no extraction LLM)
    # result count: caller override (workbench web-grow engine asks the user "how many") else admin default
    n = await planned_discovery_n(max_results)
    import time as _t
    _t0 = _t.monotonic()
    # DISCOVERY GETS A SLICE, NOT THE WHOLE BUDGET. Finding the URLs is the cheap step — measured
    # at 1.8-5.5s normally — but it spiked to 59s of a 90s window once, and everything downstream
    # (fetch, extract, index) was left with no time at all. The caller got an empty set on a
    # thoroughly coverable topic, and the pages landed a minute after they had given up.
    # Whatever has arrived by the cap is what we work with: fifteen URLs we can actually read
    # beats twenty we cannot.
    try:
        results = await asyncio.wait_for(
            web_search.discover(query, max_results=n, country=country, fast=fast_discovery),
            timeout=DISCOVERY_CAP_SECONDS)
    except asyncio.TimeoutError:
        # Loud, because this now means something genuinely wrong upstream rather than an ordinary
        # slow query — and because the last time this fired silently it looked like an empty web.
        logger.error(f"grow: discovery exceeded {DISCOVERY_CAP_SECONDS}s for '{query[:60]}' — "
                     f"no URLs to work with; the caller will see an honest miss")
        results = []
    logger.info(f"grow timing: discovery {len(results)} results in {_t.monotonic()-_t0:.1f}s (fast={fast_discovery}) for '{query[:40]}'")
    sources = []
    for r in results:
        c = _sanitize(r.get("content", ""))                              # clean snippet (card display)
        provider_raw = _sanitize(r.get("raw_content", ""))               # FULL page only if the provider sent one
        raw = provider_raw or c
        if c or raw:
            # _has_raw marks a GENUINE provider full page (e.g. Tavily raw_content). A long snippet is
            # NOT a page — treating it as one archived snippets as sources and skipped the background
            # deepen (the bug behind grow nodes with no source_id). Cards stream from the clean
            # snippet (or an archive hit); the live scrape + tiling happens in the background deepen.
            sources.append({**r, "content": c or raw, "raw_content": raw,
                            "_has_raw": len(provider_raw) >= 200})
    # AUTHORITY-FIRST ordering (run-9 close-the-gap, 2026-07-22): government/intergovernmental
    # and wire/data sources lead the parallel node creation, so they land in the early-serve
    # window and survive any downstream caps. Stable sort — engine relevance order is preserved
    # within each authority tier; nothing is dropped and every gate still applies. Hostname-
    # anchored classification (retrieval.authority) — URL paths can't spoof it.
    # EXCEPT for a pasted link: the user named the source, so the source leads. Authority ordering
    # would put a .gov page ABOUT the site above the site itself — right for a topic, wrong here.
    try:
        from retrieval import site_lookup as _site
        _pasted = _site.parse_url_query(query)
    except Exception:
        _pasted = None
    if not _pasted:
        try:
            from retrieval.authority import authority_rank as _arank
            sources.sort(key=lambda s: -_arank(s.get("url") or ""))
        except Exception:
            pass
    # Carry the LINKS on the searching event, not just the count. Discovery already holds the
    # url/title/snippet a second before the first node finishes indexing, and a streaming caller
    # can paint them right then instead of waiting on the embed+insert (founder 2026-08-08:
    # "show the links as soon as it is getting streamed"). Existing consumers read only `count`,
    # so this is additive. Order is the authority-first order the nodes will be created in.
    yield {"type": "searching", "count": len(sources),
           "links": [{"url": s.get("url") or "", "title": (s.get("title") or "").strip(),
                      "snippet": (s.get("content") or "").strip()[:300],
                      "score": float(s.get("score") or 0.0)}
                     for s in sources if s.get("url")]}
    if not sources:
        yield {"type": "done", "created": 0}
        return

    # Turn each result into a node, ALL in parallel; stream each as it lands. RAW = no-LLM direct store.
    # One shared label set dedups titles across the grow so sibling pages from a single site don't all
    # come back with the identical name (e.g. four nodes named "Y Combinator").
    seen_labels: set[str] = set()
    async def _one(s):
        # Throttled at the task body, not the list: as_completed still streams each node the
        # instant it lands, so capping concurrency costs ordering nothing.
        async with _node_sem():
            if raw_mode:
                return await _raw_result_quick(s, plan, cfg, valid_to=valid_to,
                                               seen_labels=seen_labels, query=query)
            return await _enrich_result_quick(s, plan, valid_to=valid_to, seen_labels=seen_labels)

    tasks = [asyncio.create_task(_one(s)) for s in sources]
    created = 0
    new_ids: list[str] = []
    for fut in asyncio.as_completed(tasks):
        try:
            item, _src = await fut
        except Exception as e:
            logger.error(f"grow: result enrich failed: {e}")
            continue
        if item:
            created += 1
            if item.get("id"):
                new_ids.append(item["id"])
            yield {"type": "node", "item": item}

    if created:
        _spawn(connect_new_nodes(new_ids))   # connect the new nodes NOW (incremental — fast + restart-safe)
        _spawn(record_grow_results(query, new_ids))   # grow memory: this query's own result set
    yield {"type": "done", "created": created}
