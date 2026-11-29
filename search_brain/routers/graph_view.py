"""Graph endpoints: JSON (/brain/graph), edge rebuild, and a self-served
interactive HTML view (/brain/graph/view) so the knowledge graph is explorable
in a browser today — ahead of the full dashboard integration (M5)."""
from __future__ import annotations

import asyncio
import json
import re
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, StreamingResponse

from config import get_settings
from models import Viewer
from graph import edges as edges_mod
from graph import nodes as nodes_mod
from graph import analytics as analytics_mod
from retrieval import hybrid
from retrieval import authority as authority_mod
from retrieval import quality as quality_mod
from retrieval import entity as entity_mod
from retrieval import reranker as reranker_mod

settings = get_settings()
from retrieval import reason as reason_mod
from retrieval import highlight as highlight_mod
from retrieval import sentence_index
from retrieval import facets as facets_mod
from retrieval import query_intent as query_intent_mod
from retrieval import freshness as freshness_mod
from retrieval import term_coverage
from retrieval import content_type as content_type_mod
from retrieval import site_lookup as site_lookup_mod
from retrieval import synthesis as synthesis_mod
from auth import current_principal, require_login, require_admin, Principal
import billing as billing_mod

from config import get_settings
from clients import web_search
from clients import geo as _geo
import user_geo as user_geo_mod

_settings = get_settings()

# Reason runs through the LangGraph (M-D); fall back to the plain async flow if LangGraph
# is unavailable so a dependency hiccup never breaks the live endpoint.
try:
    from graphs import reason_graph as _reason_graph
    _reason_stream = _reason_graph.stream
except Exception as _e:  # pragma: no cover
    from loguru import logger as _lg
    _lg.warning(f"LangGraph reason unavailable, using plain flow: {_e}")
    _reason_stream = reason_mod.reason_stream

# Web-growth graph (M-E); None if LangGraph unavailable.
try:
    from graphs import web_growth_graph as _web_growth
    _grow_stream = _web_growth.stream
except Exception as _e:  # pragma: no cover
    from loguru import logger as _lg2
    _lg2.warning(f"LangGraph web-growth unavailable: {_e}")
    _grow_stream = None

from loguru import logger

router = APIRouter(prefix="/brain", tags=["graph"])

# Event-query background-refresh throttle: query-key → monotonic ts of the last spawned grow, so
# repeated searches of a hot query don't stack redundant background grows (30-min window).
_EVENT_REGROW: dict = {}


def _node_content_date(b: dict):
    """(date, precision) for a node body: the value STORED at write time (content_date column —
    the article's own date, never scrape time); computed on the fly only for rows from before the
    column existed (the backfill shrinks that path to zero)."""
    if b.get("content_date"):
        return b["content_date"], (b.get("content_date_p") or "month")
    return freshness_mod.content_date(
        b.get("item_url") or b.get("source_url") or "",
        (b.get("answer") or "") + " " + (b.get("context") or ""),
        crawled=(b.get("created_at").date() if b.get("created_at") else None))


def _node_content_recent(b: dict, days: int = 120) -> int:
    """0 when the content is undated or older than `days`; else the content date's ORDINAL, so a
    descending sort floats the newest content first. (The old binary 1/0 left every within-window
    node tied — a July-15 preview page kept the top card over the July-19 result page because
    within-group order fell back to phrase rank; verified live 2026-07-20.)"""
    import datetime as _dtm
    d, _p = _node_content_date(b)
    return d.toordinal() if d and (_dtm.date.today() - d).days <= days else 0

# Positional paragraph tags ([url8:pX.Y], optional .s{a}-{b} span) — stripped from DISPLAY
# snippets; they stay in the stored body as machine-readable provenance.
_PARA_TAG_RE = re.compile(r"\[[0-9a-f]{8}:p\d+\.\d+(?:\.s\d+-\d+)?\]\s*")


# Viewer-boot payload cache (ANONYMOUS ONLY). Every anonymous visitor sees the identical
# public graph, and computing it is the single slowest part of first paint (pagerank-ordered
# scan + 1.5k-id edge join; 2-3s when the small PG container's buffer cache is cold). One
# compute serves everyone for a short TTL. SECURITY: never used for signed-in viewers —
# their graph is tenant/role-scoped and must not be shared; they always compute fresh.
_BOOT_CACHE: dict = {"at": 0.0, "data": None}
_BOOT_TTL_S = 60.0

# Featured-answer cache: {scope::normalized_q: (monotonic_ts, response_dict)}. Scope-keyed
# (tenant or 'public') so tenant-scoped syntheses never cross tenants; time-sensitive queries
# bypass entirely. Bounded: cleared wholesale when it outgrows the cap (answers are cheap to
# recompute; simplicity beats LRU bookkeeping here).
import time as _tmod2
_ANSWER_CACHE: dict = {}
_ANSWER_TTL_S = 3600.0
_ANSWER_CACHE_MAX = 800

# /graph/grow per-query cooldown (see graph_grow) — {normalized_q: monotonic_ts}, bounded.
_GROW_COOLDOWN: dict = {}
_GROW_COOLDOWN_S = 300.0
# Last-resort dense bar for the recall guard's full-coverage rescue arm: a candidate below the
# 0.45 relevance floor may only be resurrected when it literally contains every informative query
# term AND isn't pure vector noise (EU permit tickers sat ~0.4; junk floods sit ~0.2-0.35 but
# never carry full coverage — the bar is a backstop, coverage is the evidence).
_RESCUE_DENSE_FLOOR = get_settings().rescue_dense_floor


@router.get("/graph")
async def graph(
    cluster_id: str = Query(None, description="LOD: scope to one cluster's members"),
    limit: int = Query(1500, le=5000, ge=1, description="hard cap on nodes returned"),
    principal: Principal = Depends(current_principal),
) -> dict:
    """Bounded {nodes,edges}. No params → top-`limit` by influence (safety-net /
    small-brain full view). `cluster_id` → that cluster's members (LOD meso expand)."""
    import time as _t
    cacheable = principal.is_anonymous and not cluster_id and limit == 1500
    if cacheable and _BOOT_CACHE["data"] is not None and _t.monotonic() - _BOOT_CACHE["at"] < _BOOT_TTL_S:
        return _BOOT_CACHE["data"]
    out = await edges_mod.get_graph(principal.viewer, cluster_id=cluster_id, limit=limit)
    if cacheable:
        _BOOT_CACHE["data"], _BOOT_CACHE["at"] = out, _t.monotonic()
    return out


@router.get("/viewer_config")
async def viewer_config(_: Principal = Depends(current_principal)) -> dict:
    """Public viewer policy flags. `grow_mode` tells the viewer whether nodes are stored RAW (cleaned
    web text — no per-node LLM, so the viewer must NOT auto-deepen on click) or via LLM Q&A extraction
    (where a freshly-grown shallow node is worth deepening). Cheap, anon-safe — no secrets."""
    try:
        grow = await billing_mod.get_setting("grow", {}) or {}
    except Exception:
        grow = {}
    return {"grow_mode": (grow.get("extract_mode") or "raw").lower()}


@router.get("/clusters")
async def clusters(principal: Principal = Depends(current_principal)) -> dict:
    """Clusters for the glass-box cluster view (NH9): LLM label/summary, hierarchy
    (level/parent), member counts and related clusters. Permission-scoped: only clusters that
    have at least one node VISIBLE to the viewer (plus their parent themes)."""
    from database import get_knowledge_pool
    from permissions.visibility import sql_clause
    clause, params = sql_clause(principal.viewer, next_param_idx=1)
    pool = await get_knowledge_pool()
    rows = await pool.fetch(
        f"""WITH visible AS (
                SELECT DISTINCT cluster_id FROM sb_qa_nodes WHERE {clause} AND cluster_id IS NOT NULL
            )
            SELECT c.cluster_id::text AS cluster_id, c.label, c.summary, c.level,
                   c.parent_cluster_id::text AS parent_cluster_id, p.label AS parent_label,
                   c.member_count, c.related_clusters
            FROM sb_clusters c
            LEFT JOIN sb_clusters p ON p.cluster_id = c.parent_cluster_id
            WHERE c.member_count > 0
              AND (c.cluster_id IN (SELECT cluster_id FROM visible)
                   OR c.cluster_id IN (SELECT parent_cluster_id FROM sb_clusters
                                       WHERE cluster_id IN (SELECT cluster_id FROM visible)))
            ORDER BY c.level DESC, c.member_count DESC""", *params)
    # Total visible node count drives the viewer's LOD threshold gate (reuse the same
    # clause+params so it's one extra cheap query, not a second round trip from the client).
    total_visible = await pool.fetchval(
        f"SELECT count(*) FROM sb_qa_nodes WHERE {clause}", *params)
    out = []
    for r in rows:
        d = dict(r)
        rc = d.get("related_clusters")
        d["related_clusters"] = json.loads(rc) if isinstance(rc, str) else (rc or [])
        # Renderable hierarchy for non-viewer API consumers (the bundled viewer builds this
        # client-side from parent_cluster_id; external callers get it precomputed here).
        pl = d.get("parent_label")
        d["cluster_path"] = f"{pl} / {d['label']}" if pl else d.get("label")
        out.append(d)
    return {"clusters": out, "total_visible": int(total_visible or 0)}


@router.get("/graph/expand")
async def graph_expand(
    id: str = Query(None, description="LOD micro: expand this node's neighbourhood"),
    ids: str = Query(None, description="comma-separated node ids to batch-expand (search overlay)"),
    principal: Principal = Depends(current_principal),
) -> dict:
    """Lazy-expand the permission-scoped neighbourhood of one or more nodes into the
    {nodes,edges} shape the viewer's addToGraph() already understands. Bounded to 12
    neighbours per anchor (mirrors retrieval/analysis.build's neighbour SQL) so each
    click pulls in a small, predictable subgraph — never the whole graph."""
    from database import get_knowledge_pool
    from permissions.visibility import sql_clause

    anchors = [a for a in ([id] if id else []) + ((ids or "").split(",") if ids else []) if a.strip()]
    if not anchors:
        return {"nodes": [], "edges": []}

    clause, vis = sql_clause(principal.viewer, next_param_idx=2)  # $1 = anchor id
    pool = await get_knowledge_pool()
    nodes_by_id: dict = {}
    edges: list = []
    async with pool.acquire() as conn:
        # 60 = the viewer's GLOBAL_RESULT_CAP: every listed search result must load onto the graph
        # (a 30-anchor cap silently dropped the tail — "60 results but 41 nodes highlighted").
        for anchor in anchors[:60]:
            # the anchor itself (so a standalone node renders even with no edges yet)
            arow = await conn.fetchrow(
                f"""SELECT qa_id::text AS id, label, question, hover_sentence, topic, origin,
                           graph_centrality, pagerank_score, cluster_id::text AS cluster_id, cluster_path, source_url,
                           node_kind, source_id::text AS source_id, seq, tag_id
                    FROM sb_qa_nodes WHERE qa_id=$1::uuid AND {clause}""", anchor, *vis)
            if not arow:
                continue
            nb = await conn.fetch(
                f"""SELECT n.qa_id::text AS id, n.label, n.question, n.hover_sentence, n.topic, n.origin,
                           n.graph_centrality, n.pagerank_score,
                           n.cluster_id::text AS cluster_id, n.cluster_path, n.source_url,
                           e.edge_type, e.score,
                           CASE WHEN e.from_node=$1::uuid THEN e.to_node::text ELSE e.from_node::text END AS other
                    FROM sb_edges e
                    JOIN sb_qa_nodes n
                      ON n.qa_id = CASE WHEN e.from_node=$1::uuid THEN e.to_node ELSE e.from_node END
                    WHERE (e.from_node=$1::uuid OR e.to_node=$1::uuid) AND {clause}
                    ORDER BY e.score DESC LIMIT 12""", anchor, *vis)
            # Page Partitioning (Phase 4) — STRUCTURAL branch: a para node's neighbourhood is its
            # page, not its (nonexistent) edges: nearest siblings by seq + the page anchor.
            # SECURITY: siblings are re-filtered through the viewer clause — carry-over can repoint
            # rows across generations, so "same source" is never trusted as "same visibility".
            srows = []
            if arow["node_kind"] == "para" and arow["source_id"]:
                sclause, svis = sql_clause(principal.viewer, next_param_idx=4)
                srows = await conn.fetch(
                    f"""SELECT qa_id::text AS id, label, question, hover_sentence, topic, origin,
                               graph_centrality, pagerank_score, cluster_id::text AS cluster_id,
                               cluster_path, source_url, node_kind, tag_id
                        FROM sb_qa_nodes
                        WHERE source_id=$1::uuid AND qa_id <> $2::uuid
                          AND (node_kind='page' OR (node_kind='para' AND seq IS NOT NULL))
                          AND {sclause}
                        ORDER BY (node_kind='page') DESC,
                                 ABS(COALESCE(seq, 0) - $3::int) ASC
                        LIMIT 8""",
                    arow["source_id"], anchor, int(arow["seq"] or 0), *svis)
            for row in [arow] + list(nb) + list(srows):
                if row["id"] not in nodes_by_id:
                    nodes_by_id[row["id"]] = {
                        "id": row["id"],
                        "label": (row["label"] or (row["topic"] or row["question"] or "")[:24]),
                        "hover_sentence": row["hover_sentence"],
                        "topic": row["topic"],
                        "origin": row["origin"],
                        "centrality": round(float(row["graph_centrality"] or 0.0), 4),
                        "pagerank": round(float(row["pagerank_score"] or 0.0), 5),
                        "cluster_id": row["cluster_id"],
                        "cluster": row["cluster_path"],
                        "source_url": row["source_url"] or "",
                        # positional citation tag for para/page rows (absent on edge-neighbour rows)
                        "tag": row.get("tag_id") if hasattr(row, "get") else None,
                    }
            for row in nb:
                edges.append({"source": anchor, "target": row["other"],
                              "score": float(row["score"]), "type": row["edge_type"] or "related"})
            for row in srows:               # synthetic structural links (page order, not sb_edges)
                edges.append({"source": anchor, "target": row["id"], "score": 0.5,
                              "type": ("anchor" if row["node_kind"] == "page" else "sequence")})
    # Collapse to ONE undirected edge per node-pair (keep the strongest). Edges are stored/queried
    # in both directions, so without this a pair can surface twice (A→B from anchor A, B→A from
    # anchor B) and render as a double line.
    undirected: dict = {}
    for e in edges:
        a, b = e["source"], e["target"]
        if not a or not b or a == b:
            continue
        key = (a, b) if a < b else (b, a)
        if key not in undirected or e["score"] > undirected[key]["score"]:
            undirected[key] = e
    return {"nodes": list(nodes_by_id.values()), "edges": list(undirected.values())}


# Navigational-intent detection for the query→result domain boost. Pure, sector-agnostic:
# a "brand token" is just a distinctive query word that can name a site (letters/digits, ≥3 chars,
# not a common function/qualifier word); at serve time we check whether it matches a result's own
# registrable domain — no brand list, no domain list.
_BRAND_STOP = frozenset((
    "the", "and", "for", "with", "near", "best", "top", "list", "from", "this", "that", "your",
    "our", "new", "all", "any", "buy", "shop", "store", "stores", "shopping", "online", "sale",
    "cheap", "deal", "deals", "price", "prices", "review", "reviews", "vs", "versus", "about",
    "how", "what", "where", "which", "who", "why", "when", "into", "over", "under", "out",
))
_BRAND_TOK_RE = re.compile(r"[a-z0-9]+")


def _brand_tokens(q: str) -> list[str]:
    """Distinctive query tokens that could name a site/store — possessive stripped ('mark's'→'marks')."""
    out: list[str] = []
    # `[a-z0-9]+` already splits on the apostrophe, so "mark's" → ["mark", "s"] and the "mark"
    # token substring-matches the "marks" domain label below — no explicit possessive handling needed.
    for t in _BRAND_TOK_RE.findall((q or "").lower()):
        if len(t) >= 3 and t not in _BRAND_STOP and not t.isdigit() and t not in out:
            out.append(t)
    return out


_DOORWAY_SEG = re.compile(r"/(?:landing|lp|whatsinstore|storefinder|find-?store|nearme|near-me)/")
_SEARCH_URL = re.compile(r"/search\b|[?&](?:q|find_desc|query|keyword)=")


def _is_doorway(url: str) -> bool:
    """True for auto-generated directory/doorway/SEO-landing URLs and on-site search-results
    pages — thin aggregator pages Google's Panda demotes (mall '/whatsinstore/landing/<query>',
    'yelp.ca/search?find_desc=…'). Sector-agnostic: pure URL structure, no domain list."""
    u = (url or "").lower()
    return bool(_DOORWAY_SEG.search(u) or _SEARCH_URL.search(u))


def _reg_label(url: str) -> str:
    """Registrable label of a URL's host — 'www.marks.com' → 'marks', 'yelp.ca' → 'yelp'. Empty on failure."""
    try:
        host = urlsplit(url).netloc.lower().split(":")[0]
    except Exception:
        return ""
    parts = [p for p in host.split(".") if p and p != "www"]
    if len(parts) >= 2:
        return parts[-2]        # label before the public suffix (good enough for .com/.ca/.org/…)
    return parts[0] if parts else ""


@router.get("/graph/search")
async def graph_search(
    request: Request,
    q: str = Query(..., description="query to score nodes against"),
    as_of: str = Query(None, description="NH2 time-travel: only nodes that existed by this ISO date"),
    filters: str = Query(None, description="System A facets as a JSON object string"),
    nl_filter: str = Query(None, description="System B natural-language filter (paid — translated to facets)"),
    min_score: float = Query(None, description="relevance floor override (default = confidence_threshold)"),
    gcity: str = Query("", description="caller's city (region-aware retrieval for local-intent queries)"),
    gcountry: str = Query("", description="caller's country"),
    gcc: str = Query("", description="caller's ISO country code"),
    gsub: str = Query("", description="caller's suburb/neighbourhood (precise GPS fix or set location) — top locality tier for local-intent queries"),
    limit: int = Query(None, description="cap the ranked list BEFORE bodies/snippets/highlights — the dev API passes its top_k so a 10-result call never pays for 100 bodies + 30 highlights"),
    pool: int = Query(None, description="retrieval pool size (default 100) — dialed dev-API calls pass a smaller pool so retrieval/coverage/dedup cost scales with what's returned"),
    hl_precomputed_only: bool = Query(False, description="skip query-time sentence embedding for nodes without precomputed vectors (dev-API latency path; snippet still serves)"),
    skip_regrow: bool = Query(False, description="suppress this call's background regrow triggers — for callers (t_search) that make their OWN grow decision, so one cold API query doesn't fire two competing grows (measured live 2026-07-23: duplicate discovery + contention)"),
    skip_rerank: bool = Query(False, description="skip the cross-encoder pass — the cold post-grow re-serve serves a tiny fresh pool where deterministic ordering suffices and the ~0.5-1s matters (t_search light re-serve only)"),
    principal: Principal = Depends(current_principal),
) -> dict:
    """Per-node relevance scores for a query, so the graph can size nodes by how
    much each contributes to the query. Reuses hybrid retrieval's dense cosines.
    Also returns, per ranked node, the matched question text and whether the hit
    was an exact (keyword) or semantic (embedding-only) match — so the UI can
    show *why* a node surfaced (e.g. "returns" surfacing the "refunds" node).
    Optional facet filters (System A), NL filter (System B), and as-of (NH2) narrow
    the result set server-side, AFTER the visibility-scoped retrieval (never widening it)."""
    # Query understanding — RULES-ONLY here (allow_llm=False) so interactive search is never blocked on
    # a ~1-3s model call. Explicit temporal queries ("today/latest/2024") are still caught by the rules;
    # the ambiguous-intent LLM judgement runs only on the grow path (graph_grow), where latency is fine.
    # Relative dates anchor to the USER's local day (IP timezone, offline lookup) — the server's UTC
    # date is a day ahead of any user west of Greenwich every evening ('tomorrow' skipped a day).
    try:
        _unow = await _geo.local_now(_client_ip(request))
        intent = await query_intent_mod.understand(q, tenant_id=principal.viewer.tenant_id,
                                                   now=_unow, allow_llm=False)
    except Exception:
        intent = None
    import time as _tmod
    _tt = {"t0": _tmod.monotonic()}
    res = await hybrid.search(q, principal.viewer, top_k=max(10, min(int(pool), 100)) if pool else 100,
                              qdf=float(getattr(intent, "qdf", 0.0) or 0.0))
    _tt["hybrid"] = _tmod.monotonic() - _tt["t0"]
    # Bodies are needed by several later stages (geo, dedup, snippets) and depend only on the raw
    # ranked list — fetch them CONCURRENTLY with the coverage SQL instead of sequentially after
    # every gate (Tier-1 latency: sum → max).
    _bodies_task = asyncio.create_task(nodes_mod.fetch_nodes_by_ids(list(res.get("ranked") or [])))
    dense = res.get("dense") or {}
    phrase = res.get("phrase") or set()   # candidates containing the query as a contiguous phrase
    # TERM COVERAGE (precision): dense embeddings blur specific entities — "toronto to ottawa
    # flights" scores ~0.72 against a stored "hyderabad to ottawa flights" node because the route
    # shape dominates the vector. Rank by how many of the query's own words a result literally
    # contains FIRST, so a full-coverage match (has 'toronto') always beats a partial one (missing
    # it). Sector-agnostic + self-neutralizing: a pure-semantic query ('returns'→'refunds') has
    # uniform 0 coverage, so cosine still decides. Only computed for multi-term queries.
    cover: dict = {}
    try:
        cover = await term_coverage.per_result_coverage(q, res["ranked"])
    except Exception:
        cover = {}
    _tt["coverage"] = _tmod.monotonic() - _tt["t0"]
    # Order the VIEWER list: COVERAGE first (full-term matches on top), then PHRASE matches (precision
    # — 'assistant manager' beats 'grocery assistant department manager'), then the dense cosine we
    # display (so position matches the score badge). Lexical-only hits (no dense) sink last (stable).
    ranked = sorted(res["ranked"],
                    key=lambda qid: (cover.get(qid, 0), qid in phrase, dense.get(qid, -1.0)), reverse=True)
    # Coverage PRECISION gate: when the query's terms are FULLY covered by enough results, drop the
    # partial-coverage ones — a "toronto to ottawa flights" search shouldn't serve a high-cosine
    # "hyderabad to ottawa flights" node that's missing 'toronto'. Guarded: only fires when a healthy
    # full-coverage set remains (≥8), so a query the brain only partially knows keeps its best hits
    # instead of emptying. Overridable via min_score (power/debug). Sector-agnostic (pure coverage).
    if cover and min_score is None and len(ranked) > 8:
        nterms = len(term_coverage.informative_terms(q))
        maxcov = max(cover.values())
        if maxcov >= 2 and maxcov == nterms:
            full = [qid for qid in ranked if cover.get(qid, 0) >= maxcov]
            if len(full) >= 8:
                # DIVERSITY GUARD (harness catch 2026-07-22, "…price in EU" → 2 results): the
                # "full-coverage" set was 17 paragraph tiles of TWO pages — the gate kept them,
                # discarded 83 candidates, and URL-dedup later collapsed the survivors to 2.
                # Only narrow to the full-coverage set when it spans ≥5 DISTINCT sources.
                _lbg = await _bodies_task
                _srcs_full = {re.sub(r"^https?://(www\.|m\.|mobile\.)?", "",
                                     ((_lbg.get(i) or {}).get("source_url") or "").strip().lower()).rstrip("/")
                              for i in full}
                _srcs_full.discard("")
                if len(_srcs_full) >= 5:
                    ranked = full
    # Filters (System A) + NL filter (System B) + as-of (NH2). Filtering only ever removes nodes.
    fdict: dict = {}
    if filters:
        try:
            fdict = json.loads(filters) or {}
        except Exception:
            fdict = {}
    if as_of:
        fdict["as_of"] = as_of
    if nl_filter and not principal.is_anonymous:
        try:
            plan = await billing_mod.resolve_llm_access(principal.user_id, principal.viewer.tenant_id)
            if plan is not None:
                fdict.update(await facets_mod.translate_nl(nl_filter, plan))
        except Exception:
            pass
    if fdict:
        kept = set(await facets_mod.apply(ranked, fdict))
        ranked = [qid for qid in ranked if qid in kept]
    # Relevance floor (viewer honesty): drop nodes that don't clear the semantic-match line, so an
    # out-of-domain query ("y combinator application" against a water-treatment brain) surfaces
    # NOTHING — the viewer then routes to its grow-from-web path — instead of presenting the nearest
    # unrelated nodes at a meaningless ~0.2 cosine. Mirrors the /brain/search confidence gate
    # (dense/semantic-based; lexical-only hits on a common word like "application" are exactly the
    # noise we're removing). Override via min_score for power/debug use.
    floor = settings.viewer_relevance_threshold if min_score is None else max(0.0, float(min_score))
    # Time-sensitive queries deserve a real answer: raise the bar so a weak/nav-scrap cached match
    # (~0.49) doesn't satisfy "yesterday's winners" — it drops out and the viewer auto-grows fresh.
    if min_score is None and getattr(intent, "is_time_sensitive", False):
        floor = max(floor, freshness_mod.TS_MIN_CONFIDENCE)
    # Phrase-precision gate: when the query phrase EXISTS in the brain (some node contains it
    # contiguously), a node that DOESN'T contain the phrase must clear a higher bar to show — so a
    # near-neighbour like 'grocery assistant department manager' (~0.46) drops out of an 'assistant
    # manager' search while true matches stay. No effect on long/unique queries (phrase set empty).
    strict = bool(phrase) and min_score is None
    hi = max(floor, settings.viewer_phrase_strict_floor)
    def _keep(qid: str) -> bool:
        s = dense.get(qid, 0.0)
        if s < floor:
            return False
        return (qid in phrase) or (s >= hi) if strict else True
    _pre_strict = list(ranked)
    ranked = [qid for qid in ranked if _keep(qid)]
    # RECALL GUARD (harness catch 2026-07-22): a grow-seed node whose stored question IS the
    # query phrase-matches it and flips strict mode, flooring a healthy 22-result pool to 2.
    # Precision gating must never destroy the pool — same only-fire-with-a-healthy-remainder
    # guard every other gate here has. Under 5 survivors → fall back to the plain floor.
    if strict and len(ranked) < 5:
        ranked = [qid for qid in _pre_strict if dense.get(qid, 0.0) >= floor]
    # Missing-facet gate: the query names something NO candidate contains at all while other terms
    # ARE covered ("hyderabad to ottawa flights" retrieving stored ottawa→sri-lanka nodes at ~0.60 on
    # the strength of "ottawa cheap flights"). Wrong-specific overlap sits ~0.45-0.60 cosine; a true
    # paraphrase scores higher — so candidates keep their place only above missing_term_floor.
    # Emptying the list is intended: the viewer's no-result path then auto-grows the real query fresh.
    _mt_killed: set = set()
    if ranked and min_score is None:
        try:
            if await term_coverage.missing_terms(q, ranked):
                _mt_pre = set(ranked)
                ranked = [qid for qid in ranked if dense.get(qid, 0.0) >= settings.missing_term_floor]
                _mt_killed = _mt_pre - set(ranked)
        except Exception:
            pass
    # Honesty snapshot: everything still here cleared the relevance floor, strict-phrase bar AND the
    # missing-facet gate. The recall guard below may only ever resurrect FROM this set (plus literal
    # full-coverage matches) — resurrecting raw _pre_strict re-served the sub-floor junk the floors
    # exist to kill (cold "tajmahal in india" flood, 2026-07-29: 0.32-0.43 India-adjacent noise
    # shown on first call because the guard un-did an intended honest miss).
    _honest = list(ranked)
    # Freshness routing (QDF): for a time-sensitive query, drop nodes that are stale for the resolved
    # date window. If this empties the list, the viewer's no-result path auto-grows from the web —
    # so "today's X" fetches fresh instead of serving yesterday's cached node.
    try:
        ranked = await freshness_mod.filter_fresh(ranked, intent)
    except Exception:
        pass
    # RECALL GUARD over the ts-floor + freshness pair (harness catch 2026-07-22): "…price in EU"
    # classified time-sensitive → TS floor + staleness filter cut a healthy 22-node pool to 2
    # (fresh-but-undated EU permit pages read as stale). Degrade to ORDERING, never to an empty
    # pool — but ONLY with evidence the candidate belongs (2026-07-29 rework): it passed every
    # honesty gate (_honest, cut later by freshness), or it literally contains EVERY informative
    # query term at a sane cosine (the EU tickers: dense ~0.4, below the 0.45 floor, yet lexically
    # matching every term). A candidate the missing-facet gate killed stays dead. A cold query
    # where nothing covers the entity ("tajmahal…", "hetzner…") now yields an honest miss →
    # the viewer auto-grows fresh instead of flooding with same-country/same-topic noise.
    # Every qid that re-enters below (rescue rule 2 or the refill) WITHOUT having cleared the
    # honesty gates is tracked and reported to callers as "subfloor". Serving them is a
    # degraded-ordering fallback; COUNTING them as a healthy pool is how the API's grow-on-miss
    # got suppressed on a cold query (2026-07-29 "anuradhapura sri lanka": 10 mango pages that
    # name-drop the district passed BOTH miss detectors — count and term-coverage — so grew=false
    # and the caller got pure junk with matched=true; the workspace only looked right because its
    # auto-grow buried the same junk under fresh on-topic results).
    _subfloor: set = set()
    if min_score is None and len(ranked) < 5:
        _nterms = len(term_coverage.informative_terms(q))
        _hset = set(_honest)
        # Single-term rescue (founder verification 2026-08-08): a bare acronym/name query embeds
        # far from every stored full-question embed ('oinp' → 33 OINP-labeled pages all at
        # 0.35-0.44, under the floor → 0 results), and the coverage rescue below needs ≥2 terms.
        # For a one-word query the LABEL carriers are by definition the on-topic set — rescue
        # those, still held to the sane dense floor. Fail-closed helper: empty set on any doubt.
        _lbl1: set = set()
        if _nterms == 1:
            try:
                _lbl1 = await term_coverage.single_term_label_carriers(q, list(_pre_strict))
            except Exception:
                _lbl1 = set()
        _resc = [qid for qid in _pre_strict
                 if qid in _hset
                 or (qid not in _mt_killed and _nterms >= 2
                     and cover.get(qid, 0) >= _nterms
                     and dense.get(qid, 0.0) >= _RESCUE_DENSE_FLOOR)
                 or (qid in _lbl1 and dense.get(qid, 0.0) >= _RESCUE_DENSE_FLOOR)]
        if len(_resc) > len(ranked):
            ranked = _resc[:max(25, int(limit or 25))]
            _subfloor.update(qid for qid in ranked if qid not in _hset)
    # GROW MEMORY (founder 2026-08-08): what a previous web grow fetched FOR THIS QUERY is its
    # accurate, already-vetted result set (discovery semantic-ranked + authority-filtered those
    # pages against this exact query) — serve it on a repeat even when the page-keyed embeddings
    # sit under the dense floor. Entity-pair questions ("Does Loblaws offer OINP assistance?")
    # had every on-topic page at 0.30-0.44 vs the 0.45 floor: the first search streamed results,
    # every repeat inside the grow cooldown went blank, and the query re-grew (re-billed) forever.
    # Visibility-safe by construction: only ids already present in THIS viewer's permission-
    # filtered retrieval pool are admitted. Ordered by dense among themselves, after the honest
    # survivors; the outer coverage/quality sorts then place them like any other candidate.
    # Freshness unchanged: background regrows still refresh the set once the cooldown allows.
    if min_score is None and len(ranked) < 10:
        try:
            from database import get_pool as _shared_pool_gm
            from graphs.web_growth_graph import normalize_grow_query as _gm_norm
            _gm_pool = await _shared_pool_gm()
            _gm_rows = await _gm_pool.fetch(
                "SELECT DISTINCT qa_id::text AS id FROM sb_events "
                "WHERE event_type='grow_result' AND query=$1 AND qa_id IS NOT NULL "
                "AND created_at > NOW() - INTERVAL '30 days' LIMIT 60", _gm_norm(q))
            _gm_set = {r["id"] for r in _gm_rows} - set(ranked)
            if _gm_set:
                _gm_add = sorted((qid for qid in _pre_strict if qid in _gm_set),
                                 key=lambda qid: -dense.get(qid, 0.0))
                if _gm_add:
                    ranked = list(ranked) + _gm_add
                    logger.info(f"grow-memory served {len(_gm_add)} for '{q[:40]}'")
        except Exception as e:
            logger.warning(f"grow-memory lookup failed: {e}")
    # LOCATION-AWARE RETRIEVAL (Google-style): for a query that's about the user's PLACE (transit, weather,
    # local services — geo.wants_local) and a known caller location, keep only stored nodes whose CONTENT
    # location matches the caller (city/country name in the text, or the source domain's ccTLD). A wrong-
    # region node (another country's "route 93") drops out → ranked goes thin → the viewer's <10-results
    # path auto-grows fresh, localized data. No-op when the query isn't local or we have no caller location.
    _loc_tiers: dict = {}
    if ranked and (gcity or gcountry or gcc or gsub) and _geo.wants_local(q):
        _lb = await _bodies_task   # superset fetch already in flight (ranked only ever shrinks)
        _qterms = _geo.query_place_terms(q)
        def _tier(qid: str) -> int:
            b = _lb.get(qid) or {}
            txt = " ".join([b.get("label") or "", b.get("answer") or "", b.get("context") or ""])
            url = b.get("source_url") or ""
            if _qterms:
                # The query names its OWN subject/place ("ottawa weather") — the query's terms
                # outrank the caller's IP city (2026-07-22: caller-city filtering starved the
                # answer composer on a fully-answerable query). Same-country evidence still
                # beats other-country pages within the non-matching remainder.
                _t, _u = txt.lower(), url.lower()
                if any(t in _t or t in _u for t in _qterms):
                    # WITHIN the query-place matches, the caller's country disambiguates a
                    # NAME COLLISION: "play schools in Findlay Creek" matches Ottawa's Findlay
                    # Creek and the US ones equally on the name — an Ottawa caller's Canadian
                    # pages must lead (founder 2026-08-16, 20+ US results). Tie-break only:
                    # other-country matches still serve, one tier down.
                    return 2 + min(1, _geo.place_rank(txt, url, "", gcountry, gcc))
                return min(1, _geo.place_rank(txt, url, "", gcountry, gcc))
            # Implicit-local ("daycare near me"): FULL precision — the caller's suburb (GPS fix
            # or set neighbourhood) is the top tier, above city, above same-country.
            return _geo.place_rank(txt, url, gcity, gcountry, gcc, suburb=gsub)
        _loc_tiers = {qid: _tier(qid) for qid in ranked}
        if not any(v > 0 for v in _loc_tiers.values()) and not _qterms:
            # Implicit-local query with ZERO local evidence anywhere → empty out so the viewer's
            # auto-grow fetches fresh, localized pages (the original contract). When local
            # evidence EXISTS, the tier sort is applied LAST (below, after the date/recency
            # re-ranks) so no later stage can push foreign pages back above local ones.
            ranked = []
    lexical = set(res.get("lexical") or [])
    bodies = await _bodies_task
    _tt["bodies"] = _tmod.monotonic() - _tt["t0"]
    # CONTENT-FLOOR gate: a node whose entire servable body is a nav-menu word ("Bottoms.", "Tops.",
    # "Womens") is chrome that a page-record extractor mistook for a product — never a real search
    # result, whatever its cosine or brand boost. Drop nodes with fewer than 3 content words. Guarded
    # to fire only when a healthy remainder survives (≥5, or all if the query itself is tiny), so a
    # brain that genuinely holds only terse nodes for a query still answers. Sector-agnostic: pure
    # word-count of the displayable body, no vocabulary list. (Bug: "toddler shoes ottawa mark's"
    # served two 1-word "Bottoms." nav nodes at rank 0-1 via the brand boost.)
    if ranked:
        def _thin(qid: str) -> bool:
            b = bodies.get(qid) or {}
            body = _PARA_TAG_RE.sub("", (b.get("answer") or b.get("context") or "").strip())
            return len(re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]{1,}", body)) < 3
        _kept = [qid for qid in ranked if not _thin(qid)]
        if len(_kept) >= min(5, len(ranked)):
            ranked = _kept
    # EVENT-query card ranking (mirrors the answer path): for "what happened to X / X's downfall"
    # (qdf ≥ 0.5), float results whose CONTENT is dated within ~120 days above undated/older ones —
    # coverage/phrase sorting alone hands the top card to whichever old analysis piece phrase-
    # matches the wording ("what happened"), and node-age freshness can't help because re-tiling
    # an old article makes its paras node-fresh. Stable: coverage/phrase/cosine order kept within
    # each group. Zero extra IO (bodies already fetched). Google-style QDF for the result list.
    # Also applies to TIME-SENSITIVE queries whose window is WIDE or absent — a bare-year query
    # ("fifa 2026 final") is ts with a Jan-1..Dec-31 window, so the old not-ts gate skipped this
    # re-rank and pre-event July-15 pages outranked the result page (verified live 2026-07-20;
    # "the results are too old").
    # NARROW windows (≤31 days: today/yesterday/this-week) get their own treatment below: cards
    # re-rank by CONTENT-DATE match against the window, and when NOTHING in the pool covers the
    # window the background refresh fires — node-age filtering alone let a monthly-forecast page
    # crawled today satisfy "today ottawa weather" while today's actual weather was never grown
    # (verified live 2026-07-20: node-fresh ≠ content-fresh).
    _wide_or_no_window = True
    _win_dates = None                      # narrow-window date set (≤31 days) for content matching
    if getattr(intent, "is_time_sensitive", False) and getattr(intent, "window_start", None):
        try:
            import datetime as _dtm
            _ws_d = _dtm.date.fromisoformat(intent.window_start)
            _we_d = _dtm.date.fromisoformat(getattr(intent, "window_end", None) or intent.window_start)
            _wide_or_no_window = (_we_d - _ws_d).days > 31
            if not _wide_or_no_window and _we_d >= _ws_d:
                _win_dates = {_ws_d + _dtm.timedelta(days=_i) for _i in range((_we_d - _ws_d).days + 1)}
        except Exception:
            pass
    _window_uncovered = False
    if ranked and _win_dates:
        # Content-date match against the asked window (zero-LLM, bodies already fetched): nodes whose
        # TEXT mentions a window date lead; stable within groups. Mirrors the answer path's re-rank.
        _dy = min(_win_dates).year
        _drel = {qid: highlight_mod._date_relevance(
                     ((bodies.get(qid) or {}).get("answer") or (bodies.get(qid) or {}).get("context") or ""),
                     _win_dates, _dy) for qid in ranked}
        if any(_drel.values()):
            ranked = sorted(ranked, key=lambda qid: -_drel[qid])
        else:
            _window_uncovered = True       # nothing serves the asked day(s) → refresh below
    if ranked and _wide_or_no_window \
            and float(getattr(intent, "qdf", 0.0) or 0.0) >= 0.5:
        _crec = {qid: _node_content_recent(bodies.get(qid) or {}) for qid in ranked}
        if any(_crec.values()):
            ranked = sorted(ranked, key=lambda qid: _crec[qid], reverse=True)
    # BACKGROUND refresh (Google-crawler equivalent, zero added latency): a running story's
    # newest chapter may simply not be in the corpus yet, and no cache-side signal can prove
    # it is (verified live: July-2026 Ireland coverage looked "fresh" while the England 3-0
    # wrap was missing entirely). So EVERY event query serves the cache NOW and grows itself
    # in the background — the next ask has the current chapter. ALSO fires when a NARROW-window
    # query's pool has no content covering the asked day(s) (_window_uncovered — "today ottawa
    # weather" served monthly-forecast pages while today's weather was never fetched). Guards:
    # same daily caps as /graph/grow (cost), 30-min per-query throttle (dedup), and grow's own
    # URL/archive dedup keeps re-grows cheap. _spawn holds a strong ref (bare create_task gets GC'd).
    _event_regrow = bool(ranked) and _wide_or_no_window \
        and float(getattr(intent, "qdf", 0.0) or 0.0) >= 0.5
    # COVERAGE-UNCOVERED regrow (founder 2026-07-22, "carbon credits per tonne price in India"):
    # 19 stored results ≥ the grow threshold, but only 3 contained "india" — count-based
    # grow-on-miss never fired and the caller got other regions' pages. When fewer than 3 of the
    # top-10 literally cover EVERY informative query term, the brain only partially knows this
    # query → fetch it fresh in the background (same cooldown/caps as the event refresh below).
    _cov_uncovered = False
    if cover and ranked:
        try:
            _nterms = await term_coverage.effective_term_count(q)
        except Exception:
            _nterms = 0
        if _nterms >= 2:
            _nfull = sum(1 for qid in ranked[:10] if cover.get(qid, 0) >= _nterms)
            _cov_uncovered = _nfull < 3
        # ABOUT-ness for geo-qualified queries ("… in EU"): body coverage is spoofable by
        # passing mentions (Indian pages citing 'EU ETS', euro-priced pages matching eu
        # expansions) — if fewer than 2 of the top-10 carry the geo term in their LABEL, the
        # brain holds no page ABOUT that region → miss (founder 2026-07-22, third geo variant).
        if not _cov_uncovered:
            try:
                _ghits = await term_coverage.geo_label_hits(q, list(ranked[:10]))
                if _ghits is not None and _ghits < 2:
                    _cov_uncovered = True
            except Exception:
                pass
    if (_event_regrow or _window_uncovered or _cov_uncovered) and not skip_regrow:
        if _grow_stream is not None and web_search.available():
            import time as _time
            _qkey = re.sub(r"\W+", " ", q.lower()).strip()[:120]
            _tnow = _time.monotonic()
            if _tnow - _EVENT_REGROW.get(_qkey, float("-inf")) > 1800:
                if len(_EVENT_REGROW) > 500:
                    _EVENT_REGROW.clear()
                _EVENT_REGROW[_qkey] = _tnow
                _ip = _client_ip(request)
                _rtid = principal.viewer.tenant_id
                _rviewer = principal.viewer
                _ranon = principal.is_anonymous
                _rcc = (gcc or "").strip().lower()
                async def _event_refresh() -> None:
                    try:
                        # Yield to the VISIBLE grow stream: the viewer decides its own grow right
                        # after this search response lands (typically <1s). Wait a beat and stand
                        # down if /graph/grow has since started for this query — running a second
                        # discovery here is pure duplicate spend (2026-08-08 'loblaws OINP' logs:
                        # up to 3 concurrent discoveries per search). This task is background by
                        # definition, so the 3s costs nothing user-visible.
                        await asyncio.sleep(3.0)
                        if _time.monotonic() - _GROW_COOLDOWN.get(_qkey, float("-inf")) < 60:
                            return
                        if not _ranon and _rtid:
                            if await billing_mod.growth_count_today(_rtid) >= _settings.sb_growth_daily_cap:
                                return
                            await billing_mod.log_growth(_rtid, q)
                        elif not await billing_mod.anon_grow_allow(_ip):
                            return
                        eplan = await billing_mod.extraction_plan(_rtid or "")
                        async for _ in _grow_stream(q, _rviewer, eplan, country=_rcc):
                            pass
                        logger.info(f"event-query background refresh grew: {q[:60]!r}")
                    except Exception as _e:
                        logger.warning(f"event-query background refresh failed: {_e}")
                _web_growth._spawn(_event_refresh())
    # URL DEDUP: repeated grows of the same query mint separate nodes for the SAME page (four
    # 'yelp.ca/search?...Children's Shoes...Ottawa' rows + its m./case variants), which the para
    # flood-cap misses (it collapses by source_id, not URL). Keep the highest-RANKED node per
    # normalized URL (scheme + www/m/mobile prefix + trailing slash + case folded). Distinct records
    # keep their own item_url, so different products/listings are never merged. Nodes with no URL
    # can't collide → always kept.
    if ranked:
        def _url_key(qid: str):
            b = bodies.get(qid) or {}
            u = (b.get("item_url") or b.get("source_url") or "").strip().lower()
            if not u:
                return None
            u = re.sub(r"^https?://", "", u)
            u = re.sub(r"^(www|m|mobile)\.", "", u)
            return u.rstrip("/") or None
        _seen_url: set = set()
        _deduped: list = []
        for qid in ranked:                       # ranked is already in final display order
            k = _url_key(qid)
            if k is not None:
                if k in _seen_url:
                    continue
                _seen_url.add(k)
            _deduped.append(qid)
        ranked = _deduped
        # SOURCE-STARVATION REFILL (harness catch 2026-07-22, "…price in EU" served 2 results):
        # the dense floor kept 15 nodes that were paragraph tiles of just TWO pages, dedup
        # rightly collapsed them to 2 — while the actually-relevant EU-ETS pages rode the
        # lexical channel below the dense floor and never entered. Under 5 distinct sources,
        # refill from hybrid's own RRF order (dense+lexical blended) with unseen URLs; the
        # bodies fetch below and the outermost coverage/geo sorts handle the newcomers.
        # EVIDENCE BAR (founder catch 2026-08-06, "nebius alternatives" pre-grow: 15 unrelated
        # 'alternatives' pages at 0.25-0.43 served as the whole panel): raw _pre_strict is the
        # un-floored lexical OR-net, so an unfiltered refill turns ANY thin pool into a flood of
        # pages sharing one common query word. A refill entry must now carry the same evidence
        # the recall guard demands — it passed every honesty gate (_honest, cut later by
        # freshness/dedup), or it literally covers EVERY informative query term at a sane cosine
        # (the EU tickers this refill exists for: full coverage at dense ~0.4). A candidate the
        # missing-facet gate killed stays dead. A query the brain doesn't know now stays an
        # honest thin/empty pool → the viewer's grow path fetches the real answer.
        if min_score is None and len(ranked) < 5 and _pre_strict:
            _rf_nterms = len(term_coverage.informative_terms(q))
            _rf_honest = set(_honest)
            for qid in _pre_strict:
                if len(ranked) >= max(15, int(limit or 15)):
                    break
                if qid in ranked:
                    continue
                if qid not in _rf_honest and not (
                        qid not in _mt_killed and _rf_nterms >= 2
                        and cover.get(qid, 0) >= _rf_nterms
                        and dense.get(qid, 0.0) >= _RESCUE_DENSE_FLOOR):
                    continue
                # Entries admitted on coverage evidence alone never faced the floors — same
                # subfloor treatment as the recall guard (reported to callers, never counted
                # as a healthy pool by grow-on-miss).
                if qid not in _rf_honest:
                    _subfloor.add(qid)
                b = bodies.get(qid)
                if b is None:
                    b = (await nodes_mod.fetch_nodes_by_ids([qid])).get(qid)
                    if b:
                        bodies[qid] = b
                k = _url_key(qid) if b else None
                if k is not None and k in _seen_url:
                    continue
                if k is not None:
                    _seen_url.add(k)
                ranked.append(qid)
        # DOMAIN DIVERSITY: URL dedup can't catch an aggregator that mints a SUBDOMAIN per listing
        # (mark-s-41.wheree.com … — many rows of one site). Cap results per registrable domain;
        # best-ranked 2 keep their spots (founder 2026-07-23: was 3 → too many same-site rows),
        # the rest drop. Nodes with no URL are never capped. Pure string ops on fetched bodies.
        _dom_n: dict = {}
        _capped: list = []
        for qid in ranked:
            b = bodies.get(qid) or {}
            dom = _reg_label(b.get("item_url") or b.get("source_url") or "")
            if dom:
                _dom_n[dom] = _dom_n.get(dom, 0) + 1
                if _dom_n[dom] > 2:
                    continue
            _capped.append(qid)
        ranked = _capped
    # NAVIGATIONAL BOOST: when the query NAMES a site/store, lift results from that site to the top.
    # Sector-agnostic — the signal is a query token matching a result's own registrable domain
    # ("mark's" → marks.com), never a hardcoded brand list. Scores stay bunched on a broad query
    # ("toddler shoes in Ottawa"), so a yelp listicle can tie the store the user actually asked for;
    # this groups the named store's nodes first while preserving cosine order within each group.
    btoks = _brand_tokens(q)
    if btoks and ranked:
        # The boost must be CONTENT-AWARE: lifting every marks.com node to the top for "toddler
        # shoes ottawa mark's" floated the store's "Bottoms"/"Tops" nav chrome above the real
        # toddler-shoe results. A result only earns the brand lift if it ALSO covers a non-brand
        # query term (toddler/shoes/…) — i.e. it's the named store's page ABOUT what was asked, not
        # just any page on that domain. `cover` (per-result term coverage, computed above) already
        # has this signal for free. Sector-agnostic: coverage of the query's own non-brand words.
        _nonbrand_terms = [t for t in term_coverage.informative_terms(q)
                           if not any(t.startswith(bt) or bt.startswith(t) for bt in btoks)]
        _relevant = (lambda qid: cover.get(qid, 0) > 0) if (_nonbrand_terms and cover) else (lambda qid: True)

        def _brandhit(qid: str) -> int:
            if not _relevant(qid):
                return 0                                   # on-domain but off-topic (nav chrome) → no lift
            b = bodies.get(qid) or {}
            dom = _reg_label(b.get("item_url") or b.get("source_url") or "")
            # prefix match, not substring — 'mark' lifts marks.com but 'art' never matches walmart.
            # Bounded ≤3 residual chars so a LONGER different name never inherits the boost:
            # 'mark'→marks ✓ (possessive/plural), but 'mark'→markadrianshoes / marksdancewear ✗
            # (verified live: both outranked every real result for "Mark's shoe store good?").
            if dom and any(t == dom
                           or (dom.startswith(t) and len(dom) - len(t) <= 3)
                           or (t.startswith(dom) and len(t) - len(dom) <= 3) for t in btoks):
                return 2                                   # domain match = the store itself
            words = (b.get("label") or "").lower().split()
            if words and any(w.startswith(t) for t in btoks for w in words):
                return 1                                   # brand named in the title/label
            return 0
        ranked = sorted(ranked, key=_brandhit, reverse=True)   # stable → cosine order kept within tiers
    # OPINION-INTENT × CONTENT-TYPE (fixes "Mark's shoe store good?" serving nine catalog pages
    # above every review): for a review-seeking query, reviews/forums/articles read first; catalog
    # (shop) pages and engine search-container pages sink. Applied LAST and stable, so it becomes
    # the primary key and the navigational brand boost still orders WITHIN each tier — the brand's
    # own pages stay grouped, just below the reviews the query actually asked for. Sector-agnostic
    # (URL structure + query shape); demotion only — never drops a result. Zero IO.
    if ranked and content_type_mod.is_opinion_query(q):
        def _otier(qid: str) -> int:
            b = bodies.get(qid) or {}
            return content_type_mod.opinion_tier(content_type_mod.classify(
                b.get("item_url") or b.get("source_url") or "", b.get("label") or ""))
        ranked = sorted(ranked, key=_otier)                    # stable → prior order kept within tiers
    # Cross-encoder rerank (Voyage rerank-2.5) — LAST quality pass over the final top-N, so it sees
    # the same list every prior tier shaped. ALL TIERS incl. anonymous (founder decision 2026-07-15;
    # server-funded like grow) and flag-gated by sb_settings('reranker'); the module hard-timeouts
    # and FAILS OPEN to this order, so any Voyage hiccup costs zero latency and never fails closed.
    if len(ranked) >= 3 and not skip_rerank and await reranker_mod.enabled():
        try:
            ranked = await reranker_mod.rerank(q, ranked)
        except Exception:
            pass
    _gtier_final: dict = {}
    _qual: dict = {}          # per-result quality assessment (retrieval.quality) → sort + API
    _entity_variants: dict = {}   # rep_id → folded same-site near-dups (retrieval.entity)
    _loc_on = _loc_tiers and any(_loc_tiers.get(i, 0) > 0 for i in ranked)
    _cov_on = cover and len({cover.get(i, 0) for i in ranked}) > 1
    if ranked and (_loc_on or _cov_on):
        # LOCALITY + TERM-COVERAGE are the OUTERMOST ordering keys, re-asserted AFTER every other
        # ranking stage (founder 2026-07-22, twice in one day: "10 route bus times" from Ottawa
        # ranked foreign routes first; "carbon credits per tonne price in India" ranked pages
        # missing 'india' first). Both signals are computed early in this pipeline — coverage is
        # literally its FIRST sort — but the brand/opinion/cross-encoder stages ran later and
        # erased them: the reranker scores pure text relevance and can't see the caller's place
        # or know that 'india' is non-negotiable. LABEL-WEIGHTED coverage (body + 2× label) so a
        # page ABOUT the qualifier outranks one that merely mentions it (the EU-vs-euros trap).
        # Stable sort: reranker order is preserved WITHIN each (locality, coverage) group.
        _fcov = cover
        _gtier: dict = {}
        _nt_eff = 0
        try:
            _w = await term_coverage.per_result_coverage_weighted(q, list(ranked))
            if _w:
                _fcov = _w
            # HIERARCHICAL geo key: summed coverage treats the qualifier as one term among many
            # — a keyword-rich UK label beat the EU-ETS pages (ranks 8-10) on 'in EU' (founder
            # 2026-07-22). A page carrying the geo term (label > body) beats any page without it.
            _gtier = await term_coverage.per_result_geo_tier(q, list(ranked))
            _nt_eff = await term_coverage.effective_term_count(q)
        except Exception:
            pass
        # FULL-COVERAGE boolean above everything (except locality): covers the kenya-class —
        # place words with no alias entry — a node containing EVERY query term beats any node
        # missing one, then geo tier, then AUTHORITY (run-9: our ECB/ICAP pages sat below
        # rank 10 while Parallel led with Reuters/Statista — hostname-anchored, spoof-hardened,
        # tie-break only), then weighted coverage.
        _full = {i: (1 if _nt_eff >= 2 and cover.get(i, 0) >= _nt_eff else 0) for i in ranked}
        # UNIFIED QUALITY SCORE (founder 2026-07-24): one transparent per-result assessment
        # (authority + doorway + thin-content + freshness) replaces the scattered auth/real sort
        # keys, adds thin+freshness, and is EXPOSED on the API. Computed from trusted node fields
        # (host/url/body/date) plus ONE query-derived signal, first_party — whether the query
        # named the entity that publishes the page. See the threat note in retrieval.quality:
        # it can only lift the host the caller themselves named, in their own result list.
        _today = _unow.date() if _unow else None
        for i in ranked:
            b = bodies.get(i) or {}
            _src = b.get("source_url") or ""
            _qual[i] = quality_mod.assess(source_url=_src,
                                          body=b.get("answer") or b.get("context") or "",
                                          content_date=b.get("content_date"),
                                          item_url=b.get("item_url") or "", today=_today,
                                          first_party=authority_mod.is_first_party(q, _src),
                                          superseded=bool(b.get("superseded_by")))
        # _real: a real content page (1) outranks an auto-generated doorway (0) — kept as its own
        # HIGH key (just under locality) because SEO doorways stuff the place+query terms into
        # their title and would otherwise win geo_tier AND coverage (founder 2026-07-23:
        # gold-art.com the real jeweller sat below shopstlaurent.com/buy/landing/… doorways).
        _real = {i: (0 if _qual[i]["doorway"] else 1) for i in ranked}
        # _qbucket: the soft quality tie-break (authority/thin/freshness folded in), UNDER the
        # hard constraints (locality/full-coverage/geo) so it can never pull an off-topic or
        # wrong-place page up — only orders WITHIN an equally-qualified group.
        _qbucket = {i: quality_mod.score_bucket(_qual[i]["score"]) for i in ranked}
        # Guarded: only apply the real-vs-doorway reorder when BOTH exist (an all-real or
        # all-directory pool is untouched); quality bucket always refines within-tier.
        _mix = any(_real.get(i, 1) == 0 for i in ranked) and any(_real.get(i, 1) == 1 for i in ranked)
        _rk = (lambda i: (-_loc_tiers.get(i, 0), -_real.get(i, 1), -_full.get(i, 0),
                          -_gtier.get(i, 0), -_qbucket.get(i, 2), -_fcov.get(i, 0))) if _mix else \
              (lambda i: (-_loc_tiers.get(i, 0), -_full.get(i, 0),
                          -_gtier.get(i, 0), -_qbucket.get(i, 2), -_fcov.get(i, 0)))
        ranked = sorted(ranked, key=_rk)
        _gtier_final = _gtier   # kept for the results-panel split below (after the limit cut)
    elif ranked:
        # THE OTHER HALF OF EVERY QUERY. The block above only runs for locality/coverage queries,
        # so on a plain informational question quality was computed, attached to each card, and
        # then never consulted for ORDER — the exact shape of the freshness bug, one level up.
        # It is why the subject's own site could score 0.75 against content farms at 0.35 and
        # still sit at rank 8: nothing re-sorted.
        #
        # Bucket only, and a STABLE sort, so relevance order is preserved inside a bucket and the
        # single question asked is "is this a materially better source than that one". No hard
        # constraint exists on this path to undercut, which is why applying it here is safe.
        _today_b = _unow.date() if _unow else None
        _qb: dict = {}
        for i in ranked:
            b = bodies.get(i) or {}
            _src_b = b.get("source_url") or ""
            _qual[i] = _qual.get(i) or quality_mod.assess(
                source_url=_src_b, body=b.get("answer") or b.get("context") or "",
                content_date=b.get("content_date"), item_url=b.get("item_url") or "",
                today=_today_b, first_party=authority_mod.is_first_party(q, _src_b),
                superseded=bool(b.get("superseded_by")))
            _qb[i] = quality_mod.score_bucket(_qual[i]["score"])
        ranked = sorted(ranked, key=lambda i: -_qb.get(i, 2))
    # Dev-API result cap (applied AFTER dedup/diversity/boosts so a capped call sees the same
    # TOP-of-list the workspace would show — capping earlier let same-URL dupes eat the whole
    # slice and then collapse to a handful). Bodies above are pool-wide (dedup needs them);
    # the per-result cost that matters — snippets, highlights, info — is built on the capped list.
    if limit:
        ranked = ranked[:max(1, min(int(limit), 100))]
    # QUALIFIED RESULTS LIST (founder 2026-07-23): "never hide neighbours in the SEARCH GRAPH —
    # but in the RESULTS panel, only the results." `ranked` stays COMPLETE (the graph paints
    # every neighbor); `results_ranked` is what the results panel and /v1/search serve: for a
    # qualifier-carrying query with ≥5 genuine matches (gtier ≥ 1), the tier-0 tail (Tahoe
    # paddleboards under a Lake Simcoe ask) is excluded from the LIST only — retrievable via
    # include_neighbors on the API or /v1/graph. Neighbors-are-all-we-have still serves them.
    # The panel must enforce BOTH the place AND the subject: geo-tier alone kept "Mark's" (a
    # shoe shop) for "gold nose stud shops in ottawa" because it carries 'ottawa' (founder
    # 2026-07-23). Require a panel result to carry the geo qualifier (gtier ≥ 1) AND cover the
    # query's NON-GEO subject terms as well as the pool's best does — a geo-only match
    # (ottawa+shops, missing gold/nose/stud) drops; a real match (gold/nose/stud + ottawa)
    # stays. `cover` = per-term coverage already computed above; the ≥5 guard preserves the
    # never-hide-neighbours-when-that's-all-we-have rule.
    _results_ranked = ranked
    if _gtier_final and cover:
        _geo_ok = [i for i in ranked if _gtier_final.get(i, 0) >= 1]
        _maxcov = max((cover.get(i, 0) for i in _geo_ok), default=0)
        if _maxcov >= 2:
            _on_r = [i for i in _geo_ok if cover.get(i, 0) >= _maxcov - 1]
            if len(_on_r) >= 5:
                _results_ranked = _on_r
        if _results_ranked is ranked and len(_geo_ok) >= 5:
            _results_ranked = _geo_ok   # coverage undiscriminating → geo filter alone
    elif _gtier_final:
        _on_r = [i for i in ranked if _gtier_final.get(i, 0) >= 1]
        if len(_on_r) >= 5:
            _results_ranked = _on_r
    # ENTITY RESOLUTION (founder 2026-07-24): collapse a site's OWN near-duplicate pages in the
    # RESULTS PANEL into one representative + `variants`, so the panel shows distinct entities
    # not near-dup rows. SAME-HOST only (retrieval.entity) — cross-host is never merged, so no
    # lookalike can hide a competitor. The GRAPH (`ranked`) is untouched — neighbours never
    # hidden. Representative = highest quality_score. Best-effort; never breaks serving.
    try:
        _eitems = [{"id": i, "label": (bodies.get(i) or {}).get("label"),
                    "url": (bodies.get(i) or {}).get("item_url") or (bodies.get(i) or {}).get("source_url") or "",
                    "quality": (_qual.get(i) or {}).get("score", 0.5)}
                   for i in _results_ranked]
        _reps, _entity_variants = entity_mod.cluster(_eitems)
        if _reps:
            _results_ranked = _reps
    except Exception:
        _entity_variants = {}
    def _snippet(b: dict) -> str:
        # Google-style preview matched to the CURRENT query: positional tags stripped, whole
        # sentences only (query_excerpt never cuts mid-sentence). A stored body of 2-3 tagged
        # paragraphs (scrape-first grow) shows just the sentence(s) that answer THIS search;
        # the full tagged body stays behind the card for provenance/agents.
        body = _PARA_TAG_RE.sub("", (b.get("answer") or b.get("context") or "").strip())
        try:
            ex = highlight_mod.query_excerpt(body, q, max_chars=240, max_sentences=2)
            if ex:
                # Drop a trailing unterminated fragment (bodies stored before the sentence-clip
                # fix end mid-sentence; the splitter sees that tail as a "sentence").
                if ex[-1] not in ".!?…\"”)]":
                    m = max(ex.rfind(". "), ex.rfind("! "), ex.rfind("? "))
                    if m >= len(ex) // 3:
                        ex = ex[: m + 1]
                return ex
        except Exception:
            pass
        return body[:220]

    # Extractive featured-snippet for every result the viewer can show (it lists up to 30,
    # paginated). Cheap now that step-2 precomputed the sentence vectors (Python cosine, no embed).
    qvec = res.get("qvec")
    top_ids = ranked[:30]
    # Tier-1 latency: the sentence-vector fetch and the badge SQL are independent — run them
    # concurrently instead of back-to-back.
    async def _badges(ids: list[str]) -> list:
        if not ids:
            return []
        from database import get_knowledge_pool as _gkp
        _p = await _gkp()
        return await _p.fetch(
            "SELECT qa_id::text AS id, canonical, "
            "COALESCE(array_length(endorsed_by,1),0) AS endorsed, last_verified_at "
            "FROM sb_qa_nodes WHERE qa_id = ANY($1::uuid[])", ids)
    presplit, _brows_pre = await asyncio.gather(
        sentence_index.get_sentences_bulk(top_ids), _badges(top_ids))
    _tt["sentences_badges"] = _tmod.monotonic() - _tt["t0"]
    highlights: dict[str, dict] = {}
    for qid in top_ids:
        # Tags out of the DISPLAY text (they stay in the stored body for provenance/agents).
        full = _PARA_TAG_RE.sub("", ((bodies.get(qid) or {}).get("answer")
                                     or (bodies.get(qid) or {}).get("context") or "").strip())
        if full:
            if hl_precomputed_only and not presplit.get(qid):
                continue   # fresh node, vectors not precomputed yet — snippet serves; no per-query embed
            try:
                # allow_embed=False: NEVER a query-time embed on the viewer hot path. Precomputed
                # vectors (presplit) → cosine; nodes not yet sentence-indexed → instant lexical pick.
                # (Previously up to 30 SERIAL embed calls per search — the '2s to results', with 60s+
                # tails under the embed provider's RPM cap. Verified via graph_search timings log.)
                highlights[qid] = await highlight_mod.highlight(
                    q, full, qvec=qvec, sentence_vectors=presplit.get(qid) or None,
                    allow_embed=False)
            except Exception:
                pass

    # Badge metadata (NH4 canonical/endorsed, MH2 staleness) for the rows the viewer shows.
    badge: dict[str, dict] = {}
    if top_ids:
        import datetime as _dt
        _brows = _brows_pre
        _now = _dt.datetime.now(_dt.timezone.utc)
        for r in _brows:
            lv = r["last_verified_at"]; stale = False
            if lv:
                if lv.tzinfo is None:
                    lv = lv.replace(tzinfo=_dt.timezone.utc)
                stale = (_now - lv).days > 90
            badge[r["id"]] = {"canonical": bool(r["canonical"]),
                              "endorsed": int(r["endorsed"] or 0) > 0, "stale": stale}

    # NOTE: the matched question is the brain's secret-sauce match key — NOT returned to clients.
    info = {}
    for qid in ranked:
        b = bodies.get(qid) or {}
        hl = highlights.get(qid)
        _imgs = [u for u in (b.get("image_urls") or []) if isinstance(u, str)]
        # CONTENT date (Google-style "Jul 8, 2026 —" on the card): the article's own date, stored
        # at write time — never node timestamps (re-tiling an old article makes its paras
        # node-fresh; the card must state the ARTICLE's date). Shown only when detected.
        _cd, _cdp = _node_content_date(b)
        info[qid] = {
            "label": b.get("label"),
            "snippet": _snippet(b),
            "content_date": _cd.isoformat() if _cd else None,
            "content_date_p": _cdp or None,
            "source_url": b.get("source_url") or "",
            # extracted items: the record's OWN page (product/post) — clicks should land
            # there, not on the listing page the record was pulled from
            "item_url": b.get("item_url") or None,
            "match": "exact" if qid in lexical else "semantic",
            "lead_image": (_imgs[0] if _imgs else None),
            "image_urls": (_imgs or None),
            # Page Partitioning (Phase 4): positional citation tag + how many further paras from
            # the same page were collapsed out of this ranking (viewer-scoped by construction).
            "tag": (b.get("tag_id") or None) if b.get("node_kind") == "para" else None,
            "more_from_source": (res.get("more_from_source") or {}).get(qid),
            # Transparent quality assessment (retrieval.quality) — computed in the sort block for
            # qualified queries; computed here for the rest so EVERY served result carries it.
            # first_party HERE TOO. The loop above only runs under locality/coverage, so on every
            # other query this fallback is the ONLY place quality is computed — which is why the
            # signal appeared to do nothing in production while passing its unit tests: half the
            # queries never reached the code that set it.
            "quality": _qual.get(qid) or quality_mod.assess(
                source_url=b.get("source_url") or "",
                body=b.get("answer") or b.get("context") or "",
                content_date=b.get("content_date"), item_url=b.get("item_url") or "",
                today=(_unow.date() if _unow else None),
                first_party=authority_mod.is_first_party(q, b.get("source_url") or ""),
                superseded=bool(b.get("superseded_by"))),
            # Same-site near-dup pages this result represents (entity resolution); panel/API only.
            **({"variants": _entity_variants[qid]} if _entity_variants.get(qid) else {}),
        }
        if qid in badge:
            info[qid].update(badge[qid])
        # "show full answer" — tags/setext/nav out, joined as clean readable prose. OUTSIDE the
        # `if hl` below on purpose: `full` is just the node's own cleaned body and owes nothing
        # to the highlighter, but it used to be nested under it, so any node without a highlight
        # served answer:null. That is not a rare path — the post-grow light re-serve passes
        # hl_precomputed_only=True, and a freshly grown node has no precomputed sentence vectors
        # yet, so EVERY new node came back with a populated snippet and a null answer. Measured
        # on a live connector call: the rank-2 result carried "California and Quebec allowances
        # at $28.81 per metric…" in its snippet while its answer field was null.
        _body = highlight_mod.clean_display(b.get("answer") or b.get("context") or "")[:1400]
        if _body:
            info[qid]["full"] = _body
        if hl:
            # featured-snippet headline. Strip tags here too: highlight sentences can come from
            # PRECOMPUTED sb_qa_sentences rows (split from the tagged stored body), so cleaning
            # `full` alone doesn't cover it.
            info[qid]["highlight"] = _PARA_TAG_RE.sub("", hl["snippet"])
            # verbatim source quote backing the answer (trust receipt, from stored provenance)
            prov = b.get("provenance")
            if isinstance(prov, str):
                try:
                    prov = json.loads(prov)
                except Exception:
                    prov = None
            ev = highlight_mod.clean_quote(prov.get("evidence") or "") if isinstance(prov, dict) else ""
            if ev:
                info[qid]["evidence"] = ev[:400]
    scores = {k: round(float(v), 4) for k, v in res["dense"].items()}

    ad_banner = None      # no sponsored results on a self-hosted install

    # OVER-SPECIFIC COVERAGE (narrowness) — a GENERIC query answered almost entirely by nodes about
    # one specific context the user never asked for means the brain's coverage is narrower than the
    # question (e.g. "flight tickets cheap" served ONLY Canada→Sri Lanka pages grown for an earlier,
    # more specific search). Sector-agnostic detection, pure term statistics: meaningful terms that
    # appear across ≥60% of the top results' label/topic/entities but NOT in the query. Two or more
    # such dominant foreign terms → flag `narrow` so the viewer runs a supplemental seeded grow to
    # broaden coverage (results still shown — this adds, never hides). Self-converging: once broad
    # nodes exist, no single foreign term dominates and the flag stops firing.
    narrow = False
    try:
        if len(ranked) >= 8:
            import re as _re
            from collections import Counter as _Ctr
            _gstop = {"from", "with", "what", "when", "where", "which", "this", "that", "your",
                      "their", "have", "does", "been", "will", "would", "should", "could", "about",
                      "into", "over", "near", "some", "much", "many", "best", "guide", "tips",
                      "2024", "2025", "2026", "2027"}
            _qt = {w for w in _re.findall(r"[a-z0-9]{4,}", q.lower())}
            # A term is a QUERY VARIANT (not foreign) when it shares a stem with a query term —
            # "flights"/"cheapest" for a "flight tickets cheap" query must not mask real entities.
            def _variant(t: str) -> bool:
                return any(t.startswith(w) or w.startswith(t) for w in _qt)
            _tops = [bodies.get(i) or {} for i in ranked[:15] if bodies.get(i)]
            _cnt = _Ctr()
            _tcnt = _Ctr()   # whole TOPIC values — "what is this node about"
            for _b in _tops:
                _txt = " ".join([_b.get("label") or "", _b.get("topic") or "",
                                 " ".join(_b.get("entities") or [])]).lower()
                for _t in {w for w in _re.findall(r"[a-z]{4,}", _txt)} - _gstop:
                    if not _variant(_t):
                        _cnt[_t] += 1
                _tp = (_b.get("topic") or "").strip().lower()
                # a topic counts as FOREIGN only when none of its words is a query variant
                if _tp and not any(_variant(w) for w in _re.findall(r"[a-z]{4,}", _tp)):
                    _tcnt[_tp] += 1
            if len(_tops) >= 8:
                _dom = [t for t, c in _cnt.items() if c >= max(4, int(0.5 * len(_tops)))]
                # Trigger A: two+ foreign terms each dominating half the results.
                # Trigger B: ONE foreign SUBJECT (topic value) covering 60%+ — "flight tickets cheap"
                # answered by 10/15 nodes whose topic is "Sri Lanka" is narrow even though no second
                # term dominates (short labels dilute the companion terms).
                _tdom = [t for t, c in _tcnt.items() if c >= max(5, int(0.6 * len(_tops)))]
                narrow = len(_dom) >= 2 or bool(_tdom)
                if narrow:
                    from loguru import logger as _lgn
                    _lgn.info(f"graph_search narrow coverage for '{q}': terms {_dom[:6]} topics {_tdom[:3]}")
    except Exception:
        narrow = False

    _tt["total"] = _tmod.monotonic() - _tt["t0"]
    # Per-stage serving telemetry (Tier-1): deltas between stamps, ms. DEBUG normally; INFO when a
    # call is slow so prod logs explain tail latency without a debug redeploy.
    # Cumulative-from-start stamps, ms. The threshold is 800ms, not 3000: "enter → results" is a
    # ~1-2s budget now, so a 2.2s serve is the thing to explain and a 3s bar never fired on it.
    _stages = {k: round(v * 1000) for k, v in _tt.items() if k != "t0"}
    (logger.info if _stages["total"] > 800 else logger.debug)(
        f"graph_search timings q='{q[:40]}' {_stages}")

    # DEMAND SIGNAL. Every surface — workspace, playground, REST and the connector — serves
    # through this function, and none of them recorded that a node had been served: bump_usage
    # was wired only into the legacy single-match path in routers/search.py, so last_served_at
    # was set on ONE node out of ~90,000. Two things quietly depended on it. The refresh worker's
    # demand gate keeps a source on the recrawl schedule only while it is being served, so once
    # the "recently created" window aged out it would have selected almost nothing. And
    # prune_worker's sentence LRU deletes vectors for anything not served recently — currently
    # disabled, but with this column empty, enabling it would have stripped nearly the whole
    # corpus. Fire-and-forget: a serve must never wait on an analytics write.
    try:
        _served_ids = [str(x) for x in (_results_ranked or ranked or [])[:50]]
        if _served_ids:
            asyncio.create_task(nodes_mod.bump_usage(_served_ids))
    except Exception:
        pass
    return {
        "scores": scores,
        "ranked": ranked,
        # qids served only via rescue/refill, below the honesty gates. Callers deciding
        # "is this pool healthy?" (grow-on-miss) must not count these.
        "subfloor": [str(x) for x in _subfloor],
        # The RESULTS-PANEL list: qualifier-filtered when warranted; identical to `ranked`
        # otherwise. The graph always paints from `ranked` — neighbors never hidden there.
        "results_ranked": _results_ranked,
        "info": info,
        "narrow": narrow,
        "banner": ad_banner,
        # Coverage-miss signal for callers with their own grow semantics (t_search): True when
        # fewer than 3 of the top-10 literally covered every informative query term — "we have
        # results" is not "we know this" (founder 2026-07-22: results-not-matching = a MISS).
        "cov_uncovered": _cov_uncovered,
    }


@router.get("/graph/filter")
async def graph_filter(
    filters: str = Query(None, description="System A facets as a JSON object string"),
    nl_filter: str = Query(None, description="System B natural-language filter (paid)"),
    as_of: str = Query(None, description="NH2 as-of date"),
    principal: Principal = Depends(current_principal),
) -> dict:
    """Visible node ids that pass the facets (no query needed) — lets the viewer dim the graph to the
    matching nodes the moment filters are applied, so filters are visibly 'on' without a search."""
    from database import get_knowledge_pool
    from permissions.visibility import sql_clause
    clause, params = sql_clause(principal.viewer, next_param_idx=1)
    pool = await get_knowledge_pool()
    rows = await pool.fetch(
        f"SELECT qa_id::text AS id FROM sb_qa_nodes WHERE {clause} AND status='active'", *params)
    ids = [r["id"] for r in rows]
    fdict: dict = {}
    if filters:
        try:
            fdict = json.loads(filters) or {}
        except Exception:
            fdict = {}
    if as_of:
        fdict["as_of"] = as_of
    if nl_filter and not principal.is_anonymous:
        try:
            plan = await billing_mod.resolve_llm_access(principal.user_id, principal.viewer.tenant_id)
            if plan is not None:
                fdict.update(await facets_mod.translate_nl(nl_filter, plan))
        except Exception:
            pass
    if fdict and ids:
        ids = await facets_mod.apply(ids, fdict)
    return {"ids": ids, "count": len(ids)}


@router.post("/admin/build_edges")
async def build_edges(principal: Principal = Depends(require_admin)) -> dict:
    """Rebuild the whole graph: edges, then PageRank centrality + communities. Admin only."""
    e = await edges_mod.build_edges()
    a = await analytics_mod.rebuild_analytics()
    return {**e, "communities": a.get("communities", 0)}


@router.post("/admin/rebuild_raw")
async def rebuild_raw(limit: int = Query(None, description="cap nodes processed (None = all)"),
                      principal: Principal = Depends(require_admin)) -> dict:
    """Backfill existing RAW nodes: recompute meaningful labels + focused embed keys and re-embed
    (fixes legacy meaningless names + raises topical scores). Admin only; idempotent."""
    return await nodes_mod.rebuild_raw_nodes(limit=limit)


@router.post("/admin/prune_expired")
async def prune_expired(hard: bool = Query(True, description="hard=delete rows+edges+points; false=soft status flip"),
                        principal: Principal = Depends(require_admin)) -> dict:
    """Reclaim time-sensitive nodes past their valid_to TTL — keeps the graph small (less storage,
    faster ANN, cheaper retrieval). Admin only; idempotent. Runs automatically via the prune worker."""
    return await nodes_mod.prune_expired(hard=hard)


@router.get("/admin/prune")
async def get_prune(principal: Principal = Depends(require_admin)) -> dict:
    """Scheduled TTL-prune worker: current config + last-run status (Start/Pause, interval, hard)."""
    import prune_worker
    cfg = {**prune_worker.PRUNE_DEFAULTS, **(await billing_mod.get_setting("prune", {}) or {})}
    return {"config": cfg, "status": prune_worker.status()}


@router.post("/admin/prune")
async def set_prune(enabled: bool = Query(None), interval_seconds: int = Query(None),
                    hard: bool = Query(None), principal: Principal = Depends(require_admin)) -> dict:
    """Tune the scheduled prune worker (enable/pause, interval, hard-delete) — no deploy."""
    import prune_worker
    cur = {**prune_worker.PRUNE_DEFAULTS, **(await billing_mod.get_setting("prune", {}) or {})}
    if enabled is not None:
        cur["enabled"] = enabled
    if interval_seconds is not None:
        cur["interval_seconds"] = max(60, int(interval_seconds))
    if hard is not None:
        cur["hard"] = hard
    await billing_mod.set_setting("prune", cur)
    return {"ok": True, "prune": cur}


@router.post("/admin/backfill_sentences")
async def backfill_sentences(
    limit: int = Query(default=2000),
    only_missing: bool = Query(default=True),
    principal: Principal = Depends(require_admin),
) -> dict:
    """One-time backfill of answer-sentence vectors (answer-highlight step 2) for existing
    nodes, so the free-tier highlighter needs no per-query embed. Admin only; idempotent."""
    await sentence_index.ensure_schema()
    return await sentence_index.backfill(limit=limit, only_missing=only_missing)


@router.get("/graph/answer")
async def graph_answer(
    request: Request,
    q: str = Query(..., description="query to answer"),
    principal: Principal = Depends(current_principal),
) -> dict:
    """FREE server-funded 'featured snippet' — a direct, grounded, cited answer over the top retrieved
    nodes. Async companion to /graph/search: the viewer shows result cards instantly, then drops this
    answer in above them (so it never slows the cards). Gated by the synthesis toggle; uses the
    synthesis model (server-funded, can be a lighter model). Returns {} when off or nothing relevant.
    Anon-capable (the answer is the core value, like grow) — no plan required."""
    q = (q or "").strip()
    if len(q) < 3:
        return {}
    s_cfg = await billing_mod.get_setting("synthesis", {})
    if not (s_cfg or {}).get("enabled", True):
        return {}
    viewer = principal.viewer
    # PAID gets the LLM synthesis; FREE/anonymous gets a ZERO-LLM EXTRACTIVE synthesis (a composite of
    # the best on-topic sentence from each top source) — same "featured answer" box, never spends server
    # LLM budget. Both share the retrieval below.
    plan = await billing_mod.resolve_llm_access(principal.user_id, getattr(viewer, "tenant_id", None))
    # PAID-ONLY featured answer. Free/anonymous callers get result cards only — no server-composed
    # answer box. (Previously free/anon received a ZERO-LLM EXTRACTIVE composite here; removed per
    # product decision — the extractive box under-delivered vs. the paid LLM synthesis and is now a
    # paid perk.) `plan` is resolved SERVER-SIDE from the verified principal (never client-supplied)
    # and fails CLOSED: any None (no subscription / billing error) ⇒ no answer, never a leaked perk.
    # Returning here also skips the retrieval + sentence work below for anonymous callers.
    if plan is None:
        return {}
    # Time-sensitivity (FIX): resolve intent FIRST so a "today's …" query retrieves on the DATE-NORMALIZED
    # terms ("fifa matches 2026-06-26") — exactly like the grow path. Retrieving the RAW query ("today's
    # fifa matches") dilutes the embedding below the raised freshness floor, which wrongly empties the
    # candidates and suppresses synthesis even though fresh nodes exist (you'd get cards but no answer).
    # Then raise the floor, DROP nodes confirmed before the resolved date window, and suppress only when
    # nothing fresh truly survives. Applies to BOTH free (extractive) and paid (LLM) below.
    intent = None
    _unow = None
    _caller_loc = ""
    try:
        _cip = _client_ip(request)
        _unow = await _geo.local_now(_cip)
        # Caller location for the answer LLM (founder 2026-07-22): the model gets the caller's
        # date but had no idea WHERE they are — it needs both to resolve place-relative
        # language and pick locally-relevant units/currency. IP-derived, marked approximate in
        # the prompt; the prompt rule forbids it overriding a place the query names.
        try:
            _gl = await _geo.from_ip(_cip)
            _caller_loc = ", ".join(x for x in (_gl.get("city"), _gl.get("region"),
                                                _gl.get("country")) if x)
        except Exception:
            _caller_loc = ""
        intent = await query_intent_mod.understand(q, tenant_id=getattr(viewer, "tenant_id", None),
                                                   now=_unow, allow_llm=False)
    except Exception:
        intent = None
    ts = bool(intent and getattr(intent, "is_time_sensitive", False))
    search_q = (getattr(intent, "normalized_terms", None) or q) if ts else q
    # ANSWER CACHE (Google-style: featured answers are precomputed/looked-up, not generated per ask).
    # The LLM synthesis costs 3-6s; the FIRST asker pays it, repeats are instant. Keyed by the viewer's
    # SCOPE + normalized query — tenant-scoped retrieval must never leak a cached answer across tenants
    # (anonymous/public callers share one scope). Non-time-sensitive answers serve straight from TTL
    # cache (pre-retrieval, fastest). Time-sensitive answers are NEVER served blind from a clock-TTL —
    # instead they cache with the SOURCE-POOL SIGNATURE (the ranked node ids the synthesis read) and
    # serve only when this ask's freshly-retrieved pool is IDENTICAL: same sources ⇒ same answer, so
    # repeats skip the 3-6s LLM while any grow/repair that changes the pool regenerates immediately.
    # The signature check sits AFTER retrieval (~0.3s) — freshness is never traded for speed.
    _nq = re.sub(r"\W+", " ", q.lower()).strip()[:160]
    # Coarse caller location rides in the cache key: answers are now location-aware, and a
    # Toronto caller's cached phrasing must never serve a Sydney caller in the same scope.
    _akey = f"{getattr(viewer, 'tenant_id', None) or 'public'}::{_nq}::{_caller_loc.lower()}"
    if not ts:
        _hit = _ANSWER_CACHE.get(_akey)
        if _hit and _tmod2.monotonic() - _hit[0] < _ANSWER_TTL_S:
            return _hit[1]
    # qdf rides into retrieval so the freshness decay (incl. the corpus-spike promotion for event
    # queries) shapes the candidate ORDER the synthesis reads — the viewer's search path already
    # does this; the answer path didn't, which is how "what happened to X downfall" synthesized
    # from months-old articles while fresh ones sat in the cards.
    # top_k 40 (was 20): event queries re-rank by CONTENT date below, and the freshest coverage —
    # the current chapter of a running story — often sits at cosine rank 20-35 for a phrasing that
    # older analysis pieces match verbatim. Same single ANN query; only the candidate cut widens.
    async def _retrieve() -> tuple[list, dict, dict]:
        """The answer path's retrieval: hybrid → floors → freshness → bodies → source diversity
        → coverage-first sort. Factored out so a coverage-miss can grow and RE-RETRIEVE within
        the same call (2026-07-22). Returns (ranked, bodies, coverage)."""
        res = await hybrid.search(search_q, viewer, top_k=40,
                                  qdf=float(getattr(intent, "qdf", 0.0) or 0.0))
        dense = res.get("dense") or {}
        phrase = res.get("phrase") or set()
        # Keep hybrid's ranked order (RRF + curation/freshness boosts). The old sort here put phrase
        # matches FIRST, which handed the answer to whichever stale headline happened to phrase-match
        # the query ("What's happened to India?", Nov 2025) over fresher coverage. Phrase precision is
        # still enforced below: a non-phrase candidate must clear the higher `hi` floor to be read.
        cand = list(res.get("ranked") or [])
        hi = max(settings.viewer_relevance_threshold, settings.viewer_phrase_strict_floor)
        floor = max(settings.viewer_relevance_threshold, freshness_mod.TS_MIN_CONFIDENCE) if ts \
            else settings.viewer_relevance_threshold
        # An exact QUESTION-term hit (full lexical AND) keeps the BASE floor even on time-sensitive
        # queries (verified live 2026-07-19; see git history). Lexical hits carry phrase-grade
        # precision, so they bypass `hi` like phrase does.
        lex = set(res.get("lexical") or [])
        base = settings.viewer_relevance_threshold
        ranked = [i for i in cand
                  if (dense.get(i, 0.0) >= floor or (i in lex and dense.get(i, 0.0) >= base))
                  and (not phrase or i in phrase or i in lex or dense.get(i, 0.0) >= hi)]
        if ts and intent and ranked:
            try:
                ranked = await freshness_mod.filter_fresh(ranked, intent)
            except Exception:
                pass
        if not ranked:
            return [], {}, {}
        # graph_answer has its own retrieval scope — it fetches its own bodies (a stale
        # graph_search local here once raised NameError and silently killed every answer).
        bodies = await nodes_mod.fetch_nodes_by_ids(list(ranked))
        # SOURCE DIVERSITY BEFORE any cut: keep the best-ranked node per normalized URL.
        _seen_src: set = set()
        _div: list = []
        for i in ranked:
            u = ((bodies.get(i) or {}).get("source_url") or "").strip().lower()
            u = re.sub(r"^https?://(www\.|m\.|mobile\.)?", "", u).rstrip("/")
            if u and u in _seen_src:
                continue
            if u:
                _seen_src.add(u)
            _div.append(i)
        ranked = _div
        # COVERAGE-FIRST source selection (founder 2026-07-22): the composer must read sources
        # covering EVERY informative query term ("… in India") before partial matches. Stable;
        # the date re-ranks below stay OUTERMOST for time-sensitive queries.
        acov: dict = {}
        try:
            acov = await term_coverage.per_result_coverage(search_q, ranked)
            # LABEL-WEIGHTED sort (body + 2× label) under a HIERARCHICAL geo key: a source
            # carrying the geo qualifier (label > body) beats any source without it, THEN
            # about-ness/coverage decide. Flat acov still feeds the miss trigger (full-coverage
            # counting needs the unweighted scale).
            _wsort = await term_coverage.per_result_coverage_weighted(search_q, ranked) or acov
            _gt = await term_coverage.per_result_geo_tier(search_q, ranked)
            _au = {i: authority_mod.authority_rank((bodies.get(i) or {}).get("source_url") or "")
                   for i in ranked}
            if (_wsort and len({_wsort.get(i, 0) for i in ranked}) > 1) or _gt or any(_au.values()):
                ranked = sorted(ranked, key=lambda i: (-_gt.get(i, 0), -_au.get(i, 0),
                                                       -_wsort.get(i, 0)))
        except Exception:
            acov = {}
        return ranked, bodies, acov

    ranked, bodies, _acov = await _retrieve()
    if not ranked:
        return {}
    # COVERAGE-MISS → GROW-AND-RECOMPOSE (founder 2026-07-22, "carbon credits price per tonne in
    # the UK": zero UK nodes existed; the answer honestly declined, citing India/DACH — correct
    # honesty, wrong outcome. The background regrow only fixes the NEXT ask, but the featured
    # answer is delivered async in the viewer, so THIS call can afford a bounded grow and compose
    # from the right pool on the FIRST ask). Shares _EVENT_REGROW's cooldown with the cards path:
    # whoever fires first wins; the other just waits for nodes to land and re-retrieves.
    try:
        _a_nterms = await term_coverage.effective_term_count(search_q)
    except Exception:
        _a_nterms = 0
    # Time-sensitive queries are EXCLUDED: their search_q is date-normalized ("ottawa weather
    # 2026-07-23") whose date tokens can't lexically match bodies, so coverage always reads as
    # missing and the wait loop burns ~16s for nothing (measured 24.9s vs 7s) — and the ts path
    # already has its own window-uncovered grow + content-date re-rank.
    if _a_nterms >= 2 and _acov and not ts and _grow_stream is not None and web_search.available():
        _a_nfull = sum(1 for i in ranked[:10] if _acov.get(i, 0) >= _a_nterms)
        if _a_nfull >= 3:
            # Full body coverage can still be passing mentions for geo-qualified queries (the
            # EU-vs-euros trap) — require ≥2 top sources ABOUT the region (label carries it).
            try:
                _aghits = await term_coverage.geo_label_hits(search_q, list(ranked[:10]))
                if _aghits is not None and _aghits < 2:
                    _a_nfull = 0
            except Exception:
                pass
        if _a_nfull < 3:
            _qkey2 = re.sub(r"\W+", " ", q.lower()).strip()[:120]
            _tnow2 = _tmod2.monotonic()
            _i_fire = _tnow2 - _EVENT_REGROW.get(_qkey2, float("-inf")) > 1800
            _grew_ok = False
            if _i_fire:
                _EVENT_REGROW[_qkey2] = _tnow2
                try:
                    if not principal.is_anonymous and viewer.tenant_id:
                        _grew_ok = await billing_mod.growth_count_today(viewer.tenant_id) < _settings.sb_growth_daily_cap
                        if _grew_ok:
                            await billing_mod.log_growth(viewer.tenant_id, q)
                    else:
                        _grew_ok = await billing_mod.anon_grow_allow(_client_ip(request))
                    if _grew_ok:
                        _aeplan = await billing_mod.extraction_plan(viewer.tenant_id or "")
                        _agen = _grow_stream(q, viewer, _aeplan)
                        _acreated = 0

                        async def _a_consume() -> None:
                            nonlocal _acreated
                            async for _ev in _agen:
                                if isinstance(_ev, dict) and _ev.get("type") == "node":
                                    _acreated += 1
                                    if _acreated >= 5:
                                        return

                        async def _a_drain(g) -> None:
                            async for _ in g:
                                pass
                        try:
                            await asyncio.wait_for(_a_consume(), timeout=20.0)
                        except asyncio.TimeoutError:
                            pass
                        _web_growth._spawn(_a_drain(_agen))
                except Exception as _e:
                    logger.warning(f"answer coverage-grow failed for '{q[:50]}': {_e}")
            # Re-retrieve (grow fired here, or the cards path fired it moments ago) — bounded
            # wait for the fresh nodes to become retrievable, then compose from the new pool.
            for _wait_i in range(4):
                _r2, _b2, _c2 = await _retrieve()
                if _r2 and sum(1 for i in _r2[:10] if _c2.get(i, 0) >= _a_nterms) >= 1:
                    ranked, bodies, _acov = _r2, _b2, _c2
                    break
                if _wait_i < 3:
                    await asyncio.sleep(4)
    # Content-date awareness: a time-sensitive query resolves to a date window. Rank nodes whose CONTENT
    # mentions that date FIRST (a fresh crawl can still list the wrong day), so 'matches tomorrow' floats
    # tomorrow's nodes above today's instead of the answer composer finding only today's. No LLM.
    target_dates = None
    if ts and intent and getattr(intent, "window_start", None):
        try:
            import datetime as _dtm
            _s = _dtm.date.fromisoformat(intent.window_start)
            _e = _dtm.date.fromisoformat(getattr(intent, "window_end", None) or intent.window_start)
            if _e >= _s and (_e - _s).days <= 31:
                target_dates = {_s + _dtm.timedelta(days=_i) for _i in range((_e - _s).days + 1)}
        except Exception:
            target_dates = None
    _fresh_sorted = False
    if target_dates:
        _dy = min(target_dates).year
        ranked = sorted(ranked, key=lambda i: -highlight_mod._date_relevance(
            ((bodies.get(i) or {}).get("answer") or (bodies.get(i) or {}).get("context") or ""),
            target_dates, _dy))                  # date-match nodes first; stable on dense order within
    # CONTENT-DATE recency for EVENT queries ("what happened to X", "X's downfall" — qdf 0.55, no
    # explicit window): node-age freshness can't help here, because tiling a months-old article
    # yesterday makes its paras NODE-fresh (last_verified_at ≈ now) while the CONTENT is stale —
    # verified live: a Dec-2024 piece tiled overnight kept beating July-2026 coverage. Read the
    # dates the text itself mentions (regex over the ≤12 bodies already fetched — zero IO, no LLM)
    # and float candidates whose content references the last ~120 days; undated/older candidates
    # keep their relative order below. Skipped when an explicit window already re-ranked above.
    if not target_dates and float(getattr(intent, "qdf", 0.0) or 0.0) >= 0.5 and ranked:
        _rec = {i: _node_content_recent(bodies.get(i) or {}) for i in ranked}
        if any(_rec.values()):
            ranked = sorted(ranked, key=lambda i: _rec[i], reverse=True)   # stable within groups
            _fresh_sorted = True
    ranked = ranked[:6]   # six distinct sources, freshest-first for event queries
    # Paid-only from here (free/anon returned {} above): LLM synthesis over the top distinct sources.
    srcs = [{"qa_id": i, "label": (bodies.get(i) or {}).get("label"),
             "answer": _PARA_TAG_RE.sub("", (bodies.get(i) or {}).get("answer") or (bodies.get(i) or {}).get("context") or ""),
             "source_link": (bodies.get(i) or {}).get("source_url")}
            for i in ranked if bodies.get(i)]
    if not srcs:
        return {}
    # Time-sensitive repeat with an UNCHANGED source pool → the answer cannot differ; serve the cached
    # one and skip the LLM (see the cache contract at the top of this function). updated_at rides in
    # the signature so an in-place node repair regenerates even when the id set is stable.
    _sig = "|".join(f"{s['qa_id']}:{(bodies.get(s['qa_id']) or {}).get('updated_at') or ''}" for s in srcs)
    if ts:
        _hit = _ANSWER_CACHE.get(_akey)
        if _hit and _tmod2.monotonic() - _hit[0] < _ANSWER_TTL_S \
                and len(_hit) > 2 and _hit[2] == _sig:
            return _hit[1]
    try:
        splan = await billing_mod.synthesis_plan(getattr(viewer, "tenant_id", None) or "", s_cfg)
        out = await synthesis_mod.answer_query(
            q, srcs, splan,
            today=(_unow.date().isoformat() if _unow else None),
            target=(f"{intent.window_start} to {intent.window_end}"
                    if getattr(intent, "window_start", None)
                    and getattr(intent, "window_end", None)
                    and intent.window_end != intent.window_start
                    else getattr(intent, "window_start", None)) if intent else None,
            location=_caller_loc or None)
    except Exception:
        out = None
    if not out or not out.get("answer"):
        return {}
    resp = {"answer": out["answer"], "citations": out.get("sources", [])}
    if len(_ANSWER_CACHE) > _ANSWER_CACHE_MAX:
        _ANSWER_CACHE.clear()
    _ANSWER_CACHE[_akey] = (_tmod2.monotonic(), resp, _sig)
    return resp


@router.get("/graph/reason")
async def graph_reason(
    q: str = Query(..., description="question to reason over"),
    anchor: str = Query(None, description="optional node id: reason scoped to that node + its connected nodes"),
    anchors: str = Query(None, description="optional comma-separated node ids: reason over an explicit selection"),
    principal: Principal = Depends(require_login),
) -> StreamingResponse:
    """Glass-box decision-tree query: streams the reasoning trace as SSE so the
    viewer can light the graph up step by step. Paced server-side for legibility.
    Login-required (LLM); token via Authorization header or ?token= for EventSource.
    With `anchor`, reasoning is scoped to that node's connected ecosystem (mirrors scoped search)."""
    # AI features need the install's model (billing.resolve_llm_access).
    plan = await billing_mod.resolve_llm_access(principal.user_id, principal.viewer.tenant_id)
    if plan is None:
        raise HTTPException(status_code=402, detail="AI is not set up on this install. An admin connects a model (see docs/models.md).")
    viewer = principal.viewer

    # Glass-box walk pacing: spread the trace steps over a fixed time BUDGET (not a flat per-step
    # delay) so the walk stays snappy — a long 7-step trace no longer drags ~2x a short one.
    _WALK_BUDGET, _STEP_MAX = 1.8, 0.40   # total walk ≤ ~1.8s; each step ≤ 0.40s

    sel_ids = [s for s in (anchors or "").split(",") if s.strip()]

    async def gen():
        try:
            # Multi-select: reason over the explicit selection; else the normal hybrid path.
            stream = (reason_mod.reason_over_nodes(q, viewer, sel_ids, plan) if sel_ids
                      else _reason_stream(q, viewer, plan, anchor=anchor))
            async for ev in stream:
                yield "data: " + json.dumps(ev) + "\n\n"
                if ev.get("type") == "step":
                    await asyncio.sleep(min(_STEP_MAX, _WALK_BUDGET / max(1, ev.get("n") or 1)))
                else:
                    await asyncio.sleep(0.05)
        except Exception as e:  # never hang the stream open on an error
            yield "data: " + json.dumps({"type": "answer", "text": f"Reasoning failed: {e}", "citations": []}) + "\n\n"
            yield "data: " + json.dumps({"type": "done"}) + "\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"})


# Client IP: only a proxy header the operator trusts counts (TRUSTED_PROXY_HEADER).
from netutil import client_ip as _client_ip  # noqa: E402

@router.get("/graph/site")
async def graph_site(
    request: Request,
    url: str = Query(..., description="a pasted link or bare domain — returns that site's own card"),
    refresh: bool = Query(False, description="bypass the 6h cache (signed-in, tightly rate-limited)"),
    principal: Principal = Depends(current_principal),
) -> dict:
    """The site card for a PASTED LINK: title · description · lead image · its own pages · its
    social profiles — or an honest 'this domain has no live site' when the name doesn't resolve.

    Free for everyone (same posture as grow). Costs one cached fetch, so it is rate-limited per IP
    rather than charged against the daily grow cap. Every URL passes the shared SSRF guard inside
    site_lookup; nothing here is fetched before the hostname resolves to a public address."""
    target = site_lookup_mod.parse_url_query(url)
    if not target:
        raise HTTPException(status_code=400, detail="That isn't a link — paste a URL or a domain.")
    ip = _client_ip(request)
    if not await billing_mod.fetch_rate_allow("site", ip, 60, 3600):
        raise HTTPException(status_code=429, detail="Too many site lookups — try again shortly.")
    # `refresh` bypasses the cache, so it is the one lever that could turn N requests into N fetches:
    # signed-in only, and a much tighter budget than the cached path.
    force = bool(refresh) and not principal.is_anonymous
    if force and not await billing_mod.fetch_rate_allow("siteref", ip, 5, 3600):
        force = False
    prof = await site_lookup_mod.profile(target, refresh=force)
    if prof is None:
        raise HTTPException(status_code=400, detail="That isn't a link — paste a URL or a domain.")
    return prof


@router.get("/graph/grow")
async def graph_grow(
    request: Request,
    q: str = Query(..., description="question that missed — grow the brain from the web"),
    near: str = Query("", description="caller's region (city/country) — biases grow toward local results when the query has local intent"),
    gcc: str = Query("", description="caller's ISO country code (browser-set location) — engine region bias when the account has no profile location; profile > gcc > IP"),
    principal: Principal = Depends(current_principal),
) -> StreamingResponse:
    """Query-driven web growth (M-E): discover → scrape → extract → index → answer, streamed as SSE.
    FREE for ALL users (anonymous included) — this is the core asset, so there's no sign-in or paid
    gate. Server-funded on the admin extraction model. Cost guard (Tavily ~$0.01/grow): per-tenant
    daily cap for logged-in callers, per-IP daily cap for anonymous ones — invisible to real users."""
    if _grow_stream is None or not web_search.available():
        raise HTTPException(status_code=503, detail="Web growth isn't configured (no search provider key).")
    # PER-QUERY COOLDOWN (cost + churn guard): the viewer auto-grows ANY search that settles under its
    # result minimum, so a query that stabilizes at 6-9 results re-grew on EVERY retry (verified live:
    # one query grown 5× in a day → ~200 near-duplicate nodes, and each grow's snippet-first cards
    # transiently displace settled tiled results — the "my fix didn't take" illusion). Within the
    # window, stream an immediate clean 'done' (the viewer already seeds existing results); a genuinely
    # new query is never throttled. Checked BEFORE the daily-cap accounting so throttled calls consume
    # no budget. Bounded map, same pattern as _EVENT_REGROW.
    import time as _gtime
    _gq = re.sub(r"\W+", " ", (q or "").lower()).strip()[:120]
    _gnow = _gtime.monotonic()
    if _gnow - _GROW_COOLDOWN.get(_gq, float("-inf")) < _GROW_COOLDOWN_S:
        async def _cooled():
            yield "data: " + json.dumps({"type": "start", "query": q}) + "\n\n"
            yield "data: " + json.dumps({"type": "done", "created": 0, "cooldown": True}) + "\n\n"
        return StreamingResponse(_cooled(), media_type="text/event-stream")
    if len(_GROW_COOLDOWN) > 500:
        _GROW_COOLDOWN.clear()
    _GROW_COOLDOWN[_gq] = _gnow
    # Stamp the background-regrow map too: one user search used to run DISCOVERY 2-3× for the same
    # query (this visible stream + graph_search's event refresh + the answer path's grow-and-
    # recompose — all live in the 2026-08-08 18:49 'loblaws OINP' logs). The visible stream is the
    # authoritative grow; stamping here makes the two background paths skip their duplicate
    # discovery and just wait for the nodes this one lands.
    _EVENT_REGROW[_gq] = _gnow
    tid = principal.viewer.tenant_id
    if not principal.is_anonymous and tid:
        if await billing_mod.growth_count_today(tid) >= _settings.sb_growth_daily_cap:
            raise HTTPException(status_code=429, detail="Daily web-growth limit reached for this account.")
        await billing_mod.log_growth(tid, q)
    else:
        ip = _client_ip(request)
        if not await billing_mod.anon_grow_allow(ip):
            raise HTTPException(status_code=429, detail="Too many web-growth requests today — please try again tomorrow.")
    viewer = principal.viewer
    eplan = await billing_mod.extraction_plan(tid or "")  # server-funded for everyone (admin extraction model)
    # Discover with the date-resolved query so "today's X" fetches sources for the concrete date.
    # Anchored to the USER's local day (IP timezone, never raises) — "tomorrow" must be THEIR tomorrow;
    # hoisted out of the try so the dated-answer closure below can reuse the same anchor on any path.
    _unow = await _geo.local_now(_client_ip(request))
    grow_ttl: int | None = None
    try:
        # RULES-ONLY (allow_llm=False): the LLM intent fallback adds 6-8s on every uncached query and
        # blocks the ENTIRE grow stream from starting (it runs before StreamingResponse). The regex
        # rules already detect explicit temporal queries ("today's…"/dates/"latest") instantly; the
        # LLM's marginal gain on implicit-temporal phrasing isn't worth stalling first paint by ~7s.
        intent = await query_intent_mod.understand(q, tenant_id=tid, now=_unow, allow_llm=False)
        if getattr(intent, "is_time_sensitive", False):
            grow_q = getattr(intent, "normalized_terms", None) or q
            # Stamp grown nodes with a TTL = the query's own freshness tolerance, so time-sensitive
            # ephemera (today's schedule/scores) expire instead of lingering to mislead a later query.
            grow_ttl = max(1, int(getattr(intent, "freshness_tolerance_days", 1) or 1))
        else:
            grow_q = q
    except Exception:
        grow_q = q
    # Effective caller location: a manually set profile location (users.loc_*) beats the request
    # IP — the IP locates a VPN exit or an agent's server, and a user who SET their place asked us
    # to serve for it (Google-style). Fail-open: no profile row / no migration → IP behaviour.
    _uloc: dict = {}
    try:
        _uloc = await user_geo_mod.effective(principal.user_id, _client_ip(request))
    except Exception:
        _uloc = {}
    if not near and _uloc.get("source") == "profile":
        near = _geo.region_terms(_uloc)
    # Region-aware grow: only when the question has explicit local intent ("near me", "nearby", …) do we
    # append the caller's region, so general queries aren't over-constrained by their location.
    # A query that names its own place ("ottawa weather") is already localized — appending the
    # caller's region would pull the WRONG city's pages into the grow.
    if near and _geo.wants_local(q) and not _geo.query_place_terms(q):
        grow_q = f"{grow_q} {near}".strip()
    # Country of the SEARCHING user: profile location > browser-set location (gcc — an anonymous
    # user's "Set location" has no account to live on) > IP. Region bias only — it re-weights
    # engine results, it can neither spend more nor widen visibility, so honoring the client's
    # gcc is safe where honoring a client IP for CAPS would not be.
    user_cc = (_uloc.get("country_code") or "").strip()
    _gcc_q = (gcc or "").strip()
    if _uloc.get("source") != "profile" and len(_gcc_q) == 2 and _gcc_q.isalpha():
        user_cc = _gcc_q.upper()

    async def gen():
        items: list = []
        done_ev = {"type": "done"}
        try:
            async for ev in _grow_stream(grow_q, viewer, eplan, ttl_days=grow_ttl, country=user_cc):
                if ev.get("type") == "done":
                    done_ev = ev
                    break
                if ev.get("type") == "node" and ev.get("item"):
                    items.append(ev["item"])
                yield "data: " + json.dumps(ev) + "\n\n"
                # 0.01 (was 0.05): still yields to flush each card, but a 30-node grow no longer
                # spends ~1.5s of its wall time on pacing alone.
                await asyncio.sleep(0.01)
            # Dated synthesized answer for time-sensitive queries — "As of <date>, …" above the cards.
            # PAID-ONLY (never spend server LLM budget on free/anonymous public users) + gated on the
            # synthesis toggle. Free users keep retrieval + extractive. Best-effort; cards always show.
            try:
                s_cfg = await billing_mod.get_setting("synthesis", {})
                _paid = await billing_mod.resolve_llm_access(principal.user_id, tid)
                if _paid is not None and getattr(intent, "is_time_sensitive", False) and (s_cfg or {}).get("enabled", True) and items:
                    srcs = [{"label": it.get("label"), "answer": it.get("snippet"),
                             "source_link": it.get("source_url")}
                            for it in items[:6] if (it.get("snippet") or "").strip()]
                    if srcs:
                        splan = await billing_mod.synthesis_plan(tid or "", s_cfg)
                        # "As of <date>" = the USER's local date (same anchor the intent resolved with).
                        da = await synthesis_mod.concise_dated(
                            q, srcs, _unow.date().isoformat(), splan,
                            target=getattr(intent, "window_start", None) or getattr(intent, "normalized_terms", None))
                        if da and da.get("answer"):
                            yield "data: " + json.dumps({"type": "answer", "text": da["answer"]}) + "\n\n"
            except Exception:
                pass
            yield "data: " + json.dumps(done_ev) + "\n\n"
        except Exception as e:
            yield "data: " + json.dumps({"type": "answer", "text": f"Growth failed: {e}", "citations": []}) + "\n\n"
            yield "data: " + json.dumps({"type": "done"}) + "\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"})


@router.get("/graph/deep_research")
async def graph_deep_research(
    request: Request,
    q: str = Query(..., description="a specific question to research across the web"),
    near: str = Query("", description="caller's region — biases sub-queries toward local results when relevant"),
    gcc: str = Query("", description="caller's ISO country code (browser-set location) — engine region bias when the account has no profile location"),
    principal: Principal = Depends(current_principal),
) -> StreamingResponse:
    """Iterative targeted web research on ONE question, streamed as SSE. Available to EVERYONE — the
    engine runs its ZERO-LLM extractive variant for anon/free callers (rule-based sub-queries → multi-
    pass grow → verbatim featured answer) and the LLM variant for callers with a paid plan. Same daily
    web-growth cost guard as /graph/grow (it runs several grows), per-tenant then per-IP."""
    if not web_search.available():
        raise HTTPException(status_code=503, detail="Web research isn't configured (no search provider key).")
    tid = principal.viewer.tenant_id
    if not principal.is_anonymous and tid:
        if await billing_mod.growth_count_today(tid) >= _settings.sb_growth_daily_cap:
            raise HTTPException(status_code=429, detail="Daily research limit reached for this account.")
        await billing_mod.log_growth(tid, f"deep:{q}")
    else:
        ip = _client_ip(request)
        if not await billing_mod.anon_grow_allow(ip):
            raise HTTPException(status_code=429, detail="Too many research requests today — please try again tomorrow.")
    viewer = principal.viewer
    # Paid callers get the LLM variant; anon/free get the zero-LLM extractive variant.
    plan = None
    try:
        plan = await billing_mod.resolve_llm_access(principal.user_id, tid) if not principal.is_anonymous else None
    except Exception:
        plan = None
    # User's country (manual profile location else IP) → engine region bias + country-matched
    # google pool in every sub-grow (same as /graph/grow).
    user_cc = ""
    try:
        _drloc = await user_geo_mod.effective(principal.user_id, _client_ip(request))
        user_cc = (_drloc.get("country_code") or "").strip()
        if not near and _drloc.get("source") == "profile":
            near = _geo.region_terms(_drloc)
        _gcc_q = (gcc or "").strip()
        if _drloc.get("source") != "profile" and len(_gcc_q) == 2 and _gcc_q.isalpha():
            user_cc = _gcc_q.upper()
    except Exception:
        user_cc = ""

    async def gen():
        try:
            from analysis import deep_research as dr
            async for ev in dr.deep_research(q, viewer, plan, near=near, country=user_cc):
                yield "data: " + json.dumps(ev) + "\n\n"
            if plan is None:
                # soft upsell rides alongside the free extractive answer (never blocks it)
                yield "data: " + json.dumps({"type": "upsell",
                    "text": "Want it explained and cross-checked? Deep research writes a synthesised, cited answer and digs again if the first pass falls short. It needs the AI model, which an admin of this install connects."}) + "\n\n"
            yield "data: " + json.dumps({"type": "done"}) + "\n\n"
        except Exception as e:
            yield "data: " + json.dumps({"type": "token", "text": f"Research failed: {e}"}) + "\n\n"
            yield "data: " + json.dumps({"type": "done"}) + "\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"})


@router.get("/graph/view", response_class=HTMLResponse)
async def graph_view() -> HTMLResponse:
    # no-store so a redeploy of the viewer always reaches the browser (the HTML is the whole app;
    # browsers don't reliably revalidate an IFRAME's cached document on a parent hard-refresh, so
    # a stale copy hides new features — reasoning spinner / dynamic candidate count / clean evidence).
    html = _HTML
    if not settings.file_uploads_enabled:
        # Kill switch (config.file_uploads_enabled): hide the Tools "Upload file" button.
        # display:none (not removal) keeps the id-based JS wiring below harmless.
        html = html.replace('<button id="uploadbtn" ', '<button id="uploadbtn" style="display:none" ')
    return HTMLResponse(html, headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                                       "Pragma": "no-cache", "Expires": "0"})




_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>Neura — Knowledge Graph</title>
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, viewport-fit=cover, interactive-widget=resizes-content">
<!-- Brand favicons — served by the frontend at /brand (outside the /brain basic-auth gate) -->
<link rel="icon" type="image/svg+xml" href="/brand/favicon/neura-favicon.svg?v=4">
<link rel="icon" href="/favicon.ico?v=3" sizes="any">
<link rel="icon" type="image/png" sizes="32x32" href="/brand/favicon/neura-favicon-32.png?v=4">
<link rel="icon" type="image/png" sizes="16x16" href="/brand/favicon/neura-favicon-16.png?v=4">
<link rel="apple-touch-icon" href="/brand/favicon/neura-favicon-180.png?v=4">
<script src="https://unpkg.com/cytoscape@3.30.2/dist/cytoscape.min.js"></script>
<!-- fcose: force-directed organic layout (proper knowledge-graph look, not rigid cose lines) + deps -->
<script src="https://unpkg.com/layout-base@2.0.1/layout-base.js"></script>
<script src="https://unpkg.com/cose-base@2.2.0/cose-base.js"></script>
<script src="https://unpkg.com/cytoscape-fcose@2.2.0/cytoscape-fcose.js"></script>
<!-- Apache ECharts: Analysis Workbench charts (distributions, embedding map, etc.) -->
<script src="https://cdn.jsdelivr.net/npm/echarts@5.5.1/dist/echarts.min.js"></script>
<style>
  :root{
    --bg1:#eef2f9; --bg2:#f8fafc; --card:#ffffff; --ink:#1b2030; --muted:#6b7686;
    --line:#e6eaf2; --accent:#3b6cf6; --accent2:#7aa0ff; --shadow:0 12px 40px rgba(20,30,60,.12);
    --glass:rgba(255,255,255,.82); --glass-line:rgba(255,255,255,.7);
    --ctl:54px;                 /* floating control diameter (desktop) */
    --sat:env(safe-area-inset-top); --sab:env(safe-area-inset-bottom);
    --sal:env(safe-area-inset-left); --sar:env(safe-area-inset-right);
  }
  *{box-sizing:border-box} html,body{margin:0;height:100%}
  body{background:radial-gradient(1200px 800px at 70% -10%, #eaf0ff 0%, var(--bg1) 45%, var(--bg2) 100%);
    color:var(--ink);font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,sans-serif;
    -webkit-font-smoothing:antialiased;overflow:hidden;overscroll-behavior:none}
  #cy{position:fixed;inset:0;touch-action:none}
  /* custom marquee lasso (select-mode) */
  #marquee{position:fixed;z-index:8;display:none;pointer-events:none;border:1.5px solid var(--accent);
    background:rgba(59,108,246,.12);border-radius:5px}

  /* ---- shared glass control surface (rail buttons, menu trigger) ---- */
  .glass{background:var(--glass);backdrop-filter:blur(16px) saturate(1.4);-webkit-backdrop-filter:blur(16px) saturate(1.4);
    border:1px solid var(--glass-line);box-shadow:0 10px 30px rgba(30,45,90,.14)}

  /* ---- top app bar: brand (left) + auth/menu (right) ---- */
  #topbar{position:fixed;top:0;left:0;right:0;z-index:12;display:flex;align-items:center;justify-content:space-between;
    gap:12px;pointer-events:none;
    padding:max(16px,var(--sat)) max(16px,var(--sar)) 0 max(20px,var(--sal))}
  #topbar>*{pointer-events:auto}
  #brand{font-weight:700;font-size:16px;letter-spacing:.2px;line-height:1.15;display:flex;align-items:center;gap:9px}
  #brand #brandlogo{width:38px;height:38px;display:block}
  #brand small{display:block;font-weight:500;color:var(--muted);font-size:12px;letter-spacing:0}
  #topright{display:flex;align-items:center;gap:8px}
  #menubtn{display:none;width:42px;height:42px;border-radius:14px;align-items:center;justify-content:center;
    cursor:pointer;color:#46506a;background:var(--glass);border:1px solid var(--glass-line);
    box-shadow:0 10px 30px rgba(30,45,90,.14);transition:.15s}
  #menubtn:hover{color:var(--accent);border-color:var(--accent2)}
  #menubtn.active{color:var(--accent);background:#eef3ff;border-color:var(--accent2)}
  /* mobile selection actions under the nav button — desktop never shows these (see media query) */
  #selmobile{position:fixed;z-index:9;top:calc(max(16px,var(--sat)) + 52px);right:max(16px,var(--sar));
    display:none;flex-direction:column;gap:9px;align-items:center}
  #selmobile button{width:44px;height:44px;border-radius:50%;display:flex;align-items:center;justify-content:center;
    cursor:pointer;color:#fff;border:0;background:linear-gradient(135deg,#3b6cf6,#7a4dff);
    box-shadow:0 8px 22px rgba(59,108,246,.34);transition:.15s}
  #selmobile button:active{transform:translateY(1px)}

  /* legend */
  #legend{position:fixed;top:calc(max(16px,var(--sat)) + 52px);left:max(20px,var(--sal));z-index:6;background:rgba(255,255,255,.7);
    backdrop-filter:blur(8px);border:1px solid var(--line);border-radius:12px;padding:10px 12px;
    box-shadow:var(--shadow);font-size:12px;color:var(--muted);max-width:200px}
  #legend .row{display:flex;align-items:center;gap:8px;margin:3px 0}
  .dot{width:10px;height:10px;border-radius:50%;flex:none}

  /* side panel (slides in) — modern frosted-glass card */
  /* starts BELOW the top-bar row so the profile badge and the panel chrome (Save/Min/Close) never
     overlap — both stay clickable. (Mobile overrides this into a bottom sheet.) */
  #panel{position:fixed;top:calc(max(16px,var(--sat)) + 56px);right:max(18px,var(--sar));width:380px;max-height:calc(100% - 190px);z-index:6;
    background:rgba(255,255,255,.86);backdrop-filter:blur(26px) saturate(1.4);-webkit-backdrop-filter:blur(26px) saturate(1.4);
    border:1px solid rgba(255,255,255,.75);border-radius:22px;
    box-shadow:0 1px 0 rgba(255,255,255,.7) inset, 0 24px 64px rgba(20,30,60,.20), 0 2px 8px rgba(20,30,60,.06);
    padding:22px;overflow:auto;-webkit-overflow-scrolling:touch;transform:translateX(420px);opacity:0;transition:transform .4s cubic-bezier(.2,.85,.25,1),opacity .3s}
  #panel.show{transform:translateX(0);opacity:1}
  #panel::-webkit-scrollbar{width:10px} #panel::-webkit-scrollbar-track{background:transparent}
  #panel::-webkit-scrollbar-thumb{background:#cfd8e8;border-radius:9px;border:3px solid transparent;background-clip:padding-box}
  #panel::-webkit-scrollbar-thumb:hover{background:#b7c2d6;background-clip:padding-box}
  #panel h3{margin:.1em 0 .55em;font-size:17.5px;line-height:1.32;font-weight:650;color:#0c111c;letter-spacing:-.01em;padding-right:84px}
  /* persistent "search again" bar pinned to the bottom of the results list pane */
  /* "Search again" bar flows at the VERY END of the results pane (after results + related content) —
     static, not sticky, so it never floats over the cards. */
  .psearch{position:static;margin:16px -22px -8px;padding:12px 18px;display:flex;gap:8px;align-items:center;z-index:2;
    background:linear-gradient(to top,rgba(255,255,255,.98) 62%,rgba(255,255,255,0));border-top:1px solid var(--line)}
  .psearch input{flex:1;min-width:0;border:1px solid var(--line);border-radius:999px;padding:9px 15px;font:inherit;font-size:13.5px;outline:0;background:#fff}
  .psearch input:focus{border-color:var(--accent2);box-shadow:0 0 0 3px rgba(59,108,246,.12)}
  .psearch button{flex:none;width:38px;height:38px;border-radius:50%;border:0;background:var(--accent);color:#fff;display:flex;align-items:center;justify-content:center;cursor:pointer;transition:.15s}
  .psearch button:hover{background:#2f56b0}
  .pill{display:inline-flex;align-items:center;gap:6px;padding:4px 11px;border-radius:999px;
    background:rgba(120,140,180,.12);color:#3f4960;font-size:11.5px;font-weight:600;margin:0 6px 6px 0}
  .pill .dot{width:8px;height:8px}
  .ans{margin-top:10px;padding:15px 16px;background:rgba(247,249,253,.75);border:1px solid var(--line);
    border-radius:14px;white-space:pre-wrap;color:#1b2233;line-height:1.62}
  .src{display:inline-flex;align-items:center;gap:6px;margin-top:12px;color:var(--accent);text-decoration:none;font-weight:600}
  .src:hover{text-decoration:underline}
  .muted{color:var(--muted)}
  .ents{margin-top:12px;font-size:12px;color:var(--muted)}

  /* bottom-center emphasized search / command bar — wide input, magnifier submit, chips ABOVE */
  #search{position:fixed;left:50%;bottom:max(30px,var(--sab));transform:translateX(-50%);z-index:7;width:min(760px,94vw)}
  #ctxbar{display:none;flex-wrap:wrap;gap:6px;padding:0 8px 8px;justify-content:flex-start}
  #search .wrap{display:flex;align-items:center;gap:8px;background:var(--card);border:1px solid var(--line);
    border-radius:999px;padding:7px 9px 7px 18px;box-shadow:0 16px 50px rgba(30,45,90,.18);transition:box-shadow .25s,border-color .25s}
  #search .wrap:focus-within{border-color:var(--accent2);box-shadow:0 18px 60px rgba(59,108,246,.28)}
  #q{flex:1;min-width:0;border:0;outline:0;background:transparent;font-size:16.5px;color:var(--ink);padding:12px 2px}
  #q::placeholder{color:#9aa3b5}
  /* primary Search button — magnifier ICON (right) */
  #go{flex:none;display:inline-flex;align-items:center;justify-content:center;border:0;cursor:pointer;
    width:44px;height:44px;border-radius:50%;background:linear-gradient(135deg,var(--accent),#5a7dff);color:#fff;
    box-shadow:0 6px 16px rgba(59,108,246,.35)}
  #go:hover{filter:brightness(1.04)} #go:active{transform:translateY(1px)}
  /* one-tap AI (Reason/Chat) round button — sits between actions and search */
  #aiquick{flex:none;display:inline-flex;align-items:center;justify-content:center;border:0;cursor:pointer;
    width:44px;height:44px;border-radius:50%;background:#efe9ff;color:#7a4dff;transition:.15s}
  #aiquick:hover{background:#e6dcff} #aiquick.active{background:#e6dcff} #aiquick:disabled{opacity:.45;cursor:default}
  #aiquickpop{position:fixed;z-index:9;display:none;flex-direction:column;min-width:190px;max-width:calc(100vw - 24px);
    padding:8px;border-radius:14px;gap:1px;background:rgba(255,255,255,.97);backdrop-filter:blur(20px) saturate(1.4);
    -webkit-backdrop-filter:blur(20px) saturate(1.4);border:1px solid var(--glass-line);box-shadow:0 18px 50px rgba(20,30,60,.24)}
  #aiquickpop.show{display:flex;animation:popin .16s ease-out both}
  #aiquickpop button{display:flex;align-items:center;gap:10px;width:100%;border:0;background:transparent;cursor:pointer;
    font:inherit;font-size:14.5px;font-weight:600;color:#39414f;padding:11px 12px;border-radius:11px;text-align:left;white-space:nowrap}
  #aiquickpop button:hover{background:#eef3ff;color:var(--accent)}
  /* inline selection actions (desktop) — prominent filled pills beside the selection chip so the
     Analyze / Compare actions are obvious the moment node(s) are selected */
  #selanalyze2,#selcompare2,#selfocus2{display:none;align-items:center;gap:6px;border:0;cursor:pointer;white-space:nowrap;
    color:#fff;font-size:12.5px;font-weight:700;padding:6px 14px;border-radius:999px;transition:.15s}
  #selanalyze2{background:linear-gradient(135deg,#7a4dff,#9a6bff);box-shadow:0 5px 14px rgba(122,77,255,.36)}
  #selcompare2{background:linear-gradient(135deg,#0ea5e9,#3b82f6);box-shadow:0 5px 14px rgba(14,165,233,.34)}
  #selfocus2{background:linear-gradient(135deg,#16a06d,#22c084);box-shadow:0 5px 14px rgba(22,160,109,.34)}
  #selfocus2.on{background:linear-gradient(135deg,#0c7a52,#16a06d);box-shadow:0 0 0 2px rgba(22,160,109,.4) inset,0 5px 14px rgba(22,160,109,.4)}
  #selanalyze2 svg,#selcompare2 svg,#selfocus2 svg{flex:none;width:15px;height:15px}
  #selanalyze2.show,#selcompare2.show,#selfocus2.show{display:inline-flex}
  #selanalyze2:hover,#selcompare2:hover,#selfocus2:hover{filter:brightness(1.07);transform:translateY(-1px)}
  #selanalyze2:active,#selcompare2:active,#selfocus2:active{transform:translateY(1px)}
  #selfocusM.on{background:linear-gradient(135deg,#0c7a52,#16a06d);box-shadow:0 0 0 3px rgba(22,160,109,.4)}
  /* "send to a workspace" tools — same pill shape as the action verbs above, but their OWN colours +
     a divider so they read as a different KIND of task (Collect = teal · Analytics/Workbench = orange) */
  #selcollect2,#selworkbench2{display:none;align-items:center;gap:6px;border:0;cursor:pointer;white-space:nowrap;
    color:#fff;font-size:12.5px;font-weight:700;padding:6px 14px;border-radius:999px;transition:.15s}
  #selcollect2{background:linear-gradient(135deg,#0d9488,#14b8a6);box-shadow:0 5px 14px rgba(13,148,136,.34);margin-left:9px;position:relative}
  #selcollect2::before{content:"";position:absolute;left:-5px;top:50%;transform:translateY(-50%);width:1px;height:19px;background:var(--line)}
  #selworkbench2{background:linear-gradient(135deg,#ea7317,#f7951d);box-shadow:0 5px 14px rgba(234,115,23,.36)}
  #selcollect2 svg,#selworkbench2 svg{flex:none;width:15px;height:15px}
  #selcollect2.show,#selworkbench2.show{display:inline-flex}
  #selcollect2:hover,#selworkbench2:hover{filter:brightness(1.07);transform:translateY(-1px)}
  #selcollect2:active,#selworkbench2:active{transform:translateY(1px)}
  /* mobile round buttons: keep ALL five uniform + sleek (same base gradient as analyze/compare/focus);
     the task type reads from the icon, not a loud fill. Just a subtle accent ring on send-to-workspace. */
  #selcollectM,#selworkbenchM{box-shadow:0 8px 22px rgba(59,108,246,.28),inset 0 0 0 1.5px rgba(255,255,255,.22)}
  /* AI features locked (no plan): keep visible but de-emphasised; click → upgrade prompt */
  .locked{opacity:.55}
  /* clear (✕) appears only when there's text */
  #qclear{flex:none;align-items:center;justify-content:center;width:30px;height:30px;border:0;cursor:pointer;
    background:transparent;color:#aab2c2;border-radius:50%;transition:.15s}
  #qclear:hover{background:#f1f3f8;color:#6b7686} #qclear.show{display:inline-flex}
  /* one round "actions" button → opens the #actmenu popover on ALL widths */
  #actbtn{flex:none;display:inline-flex;align-items:center;justify-content:center;border:0;cursor:pointer;
    width:44px;height:44px;border-radius:50%;background:#eef2fb;color:#46506a;transition:.15s}
  #actbtn:hover{background:#e3e9f6;color:var(--accent)} #actbtn.active{background:#eef3ff;color:var(--accent)}
  #actbtn svg{width:21px;height:21px}
  #actmenu{position:fixed;z-index:9;display:none;flex-direction:column;min-width:240px;max-width:calc(100vw - 24px);
    padding:8px;border-radius:16px;gap:1px;background:rgba(255,255,255,.97);backdrop-filter:blur(20px) saturate(1.4);
    -webkit-backdrop-filter:blur(20px) saturate(1.4);border:1px solid var(--glass-line);box-shadow:0 18px 50px rgba(20,30,60,.24)}
  #actmenu.show{display:flex;animation:popin .16s ease-out both}
  #actmenu .amsec{font-size:10.5px;font-weight:700;letter-spacing:.05em;text-transform:uppercase;color:#9aa3b5;padding:9px 11px 4px}
  #actmenu button{display:flex!important;align-items:center;gap:12px;width:100%;border:0!important;background:transparent!important;
    cursor:pointer;font:inherit;font-size:14.5px;font-weight:600;color:#39414f!important;padding:11px 12px;border-radius:11px;
    text-align:left;box-shadow:none!important;white-space:nowrap;transform:none!important}
  #actmenu button:hover:not(:disabled){background:#eef3ff!important;color:var(--accent)!important}
  #actmenu button:disabled{opacity:.45;cursor:default}
  #actmenu button svg{flex:none;width:18px;height:18px}
  #reason{flex:none;display:inline-flex;align-items:center;gap:7px;border:0;cursor:pointer;background:linear-gradient(135deg,#7a4dff,#9a6bff);color:#fff;
    font-weight:600;font-size:14px;padding:10px 15px;border-radius:999px;box-shadow:0 6px 16px rgba(122,77,255,.35);white-space:nowrap}
  #reason:active{transform:translateY(1px)} #reason:disabled{opacity:.55;cursor:default}
  #grow{flex:none;display:inline-flex;align-items:center;gap:7px;border:0;cursor:pointer;background:linear-gradient(135deg,#16a06d,#22c084);color:#fff;
    font-weight:600;font-size:14px;padding:10px 14px;border-radius:999px;box-shadow:0 6px 16px rgba(22,160,109,.32);white-space:nowrap}
  #grow:active{transform:translateY(1px)} #grow:disabled{opacity:.55;cursor:default}
  /* Save / As-of / Add base styling (now live inside the #actmenu popover; overridden there) */
  #savesearch,#asofbtn,#addbtn{flex:none;display:inline-flex;align-items:center;gap:7px;border:0;cursor:pointer;background:#eef2fb;color:#46506a;font-weight:600;
    font-size:14px;padding:10px 15px;border-radius:999px;white-space:nowrap;transition:.15s}
  #savesearch:hover,#asofbtn:hover,#addbtn:hover{background:#e3e9f6;color:var(--accent)}
  #savesearch:active,#asofbtn:active,#addbtn:active{transform:translateY(1px)}
  #asofbtn.active{background:#e3f0ff;color:#1f5fd0}
  /* command-bar button glyphs render at a consistent small size */
  #reason svg,#grow svg,#savesearch svg,#asofbtn svg,#addbtn svg,#chatbtn svg{flex:none;width:16px;height:16px}
  #menupop button svg{flex:none;width:19px;height:19px;color:#5a6478}
  #menupop button.active svg{color:var(--accent)}
  #chatbtn{flex:none;display:inline-flex;align-items:center;gap:7px;border:0;cursor:pointer;
    background:linear-gradient(135deg,#0ea5e9,#3b82f6);color:#fff;font-weight:600;font-size:14px;
    padding:10px 15px;border-radius:999px;box-shadow:0 6px 16px rgba(14,165,233,.32);white-space:nowrap}
  #chatbtn:active{transform:translateY(1px)} #chatbtn:disabled{opacity:.55;cursor:default}
  /* selection chip (lives in the search bar; replaces the old floating selection box) */
  #selchip{display:none;align-items:center;gap:6px;background:linear-gradient(135deg,#3b6cf6,#7a4dff);color:#fff;
    border-radius:999px;padding:4px 11px;font-size:12px;font-weight:700;white-space:nowrap}
  #selchip.show{display:inline-flex}
  #selchip .x{cursor:pointer;color:#e3d9ff;font-weight:800;margin-left:1px} #selchip .x:hover{color:#fff}
  /* miss-state CTA: turn a "no data" dead end into a one-tap grow-from-web action */
  .growcta{margin-top:14px;display:inline-flex;align-items:center;gap:7px;border:0;cursor:pointer;
    background:linear-gradient(135deg,#16a06d,#22c084);color:#fff;font-weight:600;font-size:14px;
    padding:11px 18px;border-radius:999px;box-shadow:0 6px 16px rgba(22,160,109,.32)}
  .growcta:hover{filter:brightness(1.04)} .growcta:active{transform:translateY(1px)}
  /* ====== brain-chat — full-width thread (modern, not bubbles) ====== */
  .chatlog{margin-top:14px;display:flex;flex-direction:column;gap:20px;padding-bottom:6px}
  .cturn{animation:cin .26s cubic-bezier(.2,.8,.25,1) both}
  @keyframes cin{from{opacity:0;transform:translateY(7px)}to{opacity:1;transform:none}}
  .cturn .crole{font-size:10.5px;font-weight:800;letter-spacing:.07em;text-transform:uppercase;color:#9aa3b5;margin-bottom:5px}
  .cturn.user{padding-left:12px;border-left:2.5px solid #cfe0ff}
  .cturn.user .crole{color:#3b6cf6}
  .cturn.user .cmsg{color:#1b2233;font-weight:500}
  .cturn.bot .cbrow{display:flex;align-items:center;gap:8px;margin-bottom:7px}
  .cturn.bot .cav{width:25px;height:25px;border-radius:8px;display:flex;align-items:center;justify-content:center;flex:none;
    background:linear-gradient(135deg,#3b6cf6,#7a4dff);color:#fff;box-shadow:0 3px 8px rgba(59,108,246,.32)}
  .cturn.bot .cav svg{width:15px;height:15px}
  .cturn.bot .crole{margin:0;color:#5a6478}
  .cmsg{font-size:14.5px;line-height:1.66;color:#222a3d;word-wrap:break-word;letter-spacing:.002em}
  .cmsg .cp{margin:0 0 11px} .cmsg .cp:last-child{margin-bottom:0}
  .cmsg strong{color:#0b1020;font-weight:700} .cmsg em{font-style:italic;color:#2a3350}
  .cmsg .ch1{font-size:17px;font-weight:750;color:#0b1020;letter-spacing:-.015em;margin:8px 0 6px}
  .cmsg .ch2{font-size:15px;font-weight:700;color:#0c111c;margin:13px 0 4px}
  .cmsg .ch3{font-size:13px;font-weight:700;color:#3b4663;letter-spacing:.02em;margin:11px 0 3px}
  .cmsg .cul,.cmsg .col{margin:6px 0 12px;padding-left:20px;display:flex;flex-direction:column;gap:5px}
  .cmsg .cul{list-style:none;padding-left:6px} .cmsg .cul li{position:relative;padding-left:16px}
  .cmsg .cul li::before{content:"";position:absolute;left:2px;top:9px;width:5px;height:5px;border-radius:50%;
    background:linear-gradient(135deg,var(--accent),#7a4dff)}
  .cmsg .col{list-style:decimal} .cmsg .col li{padding-left:3px} .cmsg .col li::marker{color:#7a4dff;font-weight:700}
  .cmsg code{background:rgba(120,140,180,.15);padding:1px 6px;border-radius:6px;font-size:12.5px;
    font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;color:#5b3aa6}
  .cmsg pre.cpre{background:#0f1320;color:#e6ebf5;padding:13px 15px;border-radius:13px;overflow-x:auto;margin:9px 0;
    font-size:12.5px;line-height:1.55;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
  .cmsg pre.cpre code{background:none;padding:0;color:inherit}
  .ccaret{display:inline-block;width:7px;height:15px;margin-left:2px;border-radius:2px;background:var(--accent);
    vertical-align:-2px;animation:cblink 1s steps(1) infinite}
  @keyframes cblink{0%,49%{opacity:1}50%,100%{opacity:0}}
  .ccite{display:inline-block;min-width:17px;text-align:center;padding:0 5px;margin:0 1px;border-radius:6px;
    background:rgba(59,108,246,.12);color:#2a4ad0;font-size:11px;font-weight:700;cursor:pointer;vertical-align:1px}
  .ccite:hover{background:rgba(59,108,246,.26)}
  .cgrow{display:inline-flex;align-items:center;gap:7px;color:#6b7686;font-size:13px;font-style:italic}
  .cgrow svg{width:15px;height:15px;color:#16a06d;animation:cgrowpulse 1.2s ease-in-out infinite}
  @keyframes cgrowpulse{0%,100%{opacity:.45}50%{opacity:1}}
  /* sources — one collapsed pill that expands to the full reference list */
  .csrcrow{margin-top:11px}
  .csrctog{display:inline-flex;align-items:center;gap:7px;padding:5px 11px;border-radius:999px;cursor:pointer;
    background:rgba(59,108,246,.07);border:1px solid rgba(59,108,246,.18);color:#2a4ad0;font-size:11.5px;font-weight:700}
  .csrctog:hover{background:rgba(59,108,246,.14)}
  .csrctog svg{width:13px;height:13px}
  .csrctog .csrccar{transition:transform .18s;font-size:10px;opacity:.8}
  .csrcrow.open .csrctog .csrccar{transform:rotate(180deg)}
  .csrclist{display:none;flex-wrap:wrap;gap:6px;margin-top:9px}
  .csrcrow.open .csrclist{display:flex}
  .csrc{display:inline-flex;align-items:center;gap:5px;max-width:230px;padding:4px 10px;border-radius:999px;cursor:pointer;
    background:rgba(59,108,246,.07);border:1px solid rgba(59,108,246,.18);color:#2a4ad0;font-size:11.5px;font-weight:600;
    overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .csrc:hover{background:rgba(59,108,246,.16)}
  .cact{margin-top:11px;display:flex;gap:7px;flex-wrap:wrap}
  .cact .nbtn{font-size:11.5px;padding:6px 11px}
  /* deep-research CTA on the search surface + the soft upsell + the after-turn auto-offer */
  /* ◎ per-panel node focus chip — highlight & select only THIS panel's nodes on the graph */
  .sessbtn{display:inline-flex;align-items:center;gap:6px;margin:6px 0 4px;padding:6px 13px;border:1px solid var(--accent2);
    border-radius:999px;background:#eef3ff;color:var(--accent);font-size:12.5px;font-weight:700;cursor:pointer;transition:.15s}
  .sessbtn:hover{background:var(--accent);color:#fff}
  .sessbtn svg{width:13px;height:13px}
  .drcta{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:8px 0 12px}
  .drupsell{display:flex;align-items:center;gap:7px;margin:10px 0;padding:9px 11px;border:1px solid #f0d9bd;border-radius:12px;
    background:#fff8f0;color:#8a5a1e;font-size:12.5px;line-height:1.45}
  .drupsell svg{flex:none;color:#e08127}
  .cdroffer{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin-top:12px}
  .cdrhint{font-size:12px;color:#8a93a5}
  .cdrbtn{display:inline-flex;align-items:center;gap:6px;padding:6px 11px;border:1px solid #f0a35a;border-radius:999px;
    background:linear-gradient(180deg,#fff7ef,#ffeede);color:#b5641a;font-size:12.5px;font-weight:700;cursor:pointer}
  .cdrbtn:hover{background:#ffe7cf}
  .cdrbtn svg{color:#e08127}
  /* follow-up suggestions — rendered INSIDE the turn (after sources), never a fixed outer box */
  .cfollow{display:flex;flex-wrap:wrap;gap:6px;margin-top:12px}
  .cfollow.cstart{margin-top:6px}
  .cfhint{flex-basis:100%;font-size:10.5px;font-weight:800;letter-spacing:.06em;text-transform:uppercase;color:#9aa3b5;margin-bottom:1px}
  .cfchip{padding:7px 12px;border-radius:999px;background:rgba(120,140,180,.08);color:#3f4960;font-size:12.5px;cursor:pointer;
    border:1px solid var(--line);transition:.14s}
  .cfchip:hover{background:#eef3ff;color:var(--accent);border-color:#cfe0ff}
  .cscope{display:inline-flex;align-items:center;gap:6px;font-size:11.5px;color:var(--muted);margin:-2px 0 4px;
    padding:4px 10px;border-radius:999px;background:rgba(120,140,180,.1)}
  .cscope svg{width:13px;height:13px;flex:none;color:#7a4dff}
  .cinrow{margin-top:14px;position:sticky;bottom:-6px;
    background:linear-gradient(180deg,rgba(255,255,255,0),var(--card) 40%);padding:10px 0 4px}
  .cinmain{display:flex;gap:9px;align-items:flex-end}
  #chatinput{flex:1;min-height:46px;max-height:140px;border:1px solid var(--line);border-radius:16px;padding:13px 15px;
    font:inherit;font-size:14.5px;outline:0;resize:none;background:#fff;transition:border-color .15s,box-shadow .15s}
  #chatinput:focus{border-color:var(--accent2);box-shadow:0 0 0 3px rgba(59,108,246,.12)}
  .csend{flex:none;width:46px;height:46px;border:0;cursor:pointer;border-radius:15px;display:flex;align-items:center;justify-content:center;
    background:linear-gradient(135deg,var(--accent),#7a4dff);color:#fff;box-shadow:0 6px 16px rgba(59,108,246,.32);transition:.15s}
  .csend:hover{filter:brightness(1.05)} .csend:active{transform:translateY(1px)} .csend:disabled{opacity:.45;cursor:default}
  .csend svg{width:19px;height:19px}
  /* "Deep analysis" toggle — a compact switch tucked under the composer */
  .cext{display:inline-flex;align-items:center;gap:8px;margin:9px 2px 0;cursor:pointer;user-select:none;
    font-size:12px;font-weight:650;color:#5a6478;width:fit-content}
  .cext:hover .cextlbl{color:var(--accent)}
  .cextsw{flex:none;width:32px;height:18px;border-radius:999px;background:#cfd6e4;position:relative;transition:background .18s}
  .cextsw::after{content:'';position:absolute;top:2px;left:2px;width:14px;height:14px;border-radius:50%;background:#fff;
    box-shadow:0 1px 3px rgba(20,30,60,.35);transition:transform .18s}
  .cextsw.on{background:var(--accent)}
  .cextsw.on::after{transform:translateX(14px)}
  /* suggested-questions autocomplete (NH6) — floats above the command bar */
  #suggest{position:absolute;left:0;right:0;bottom:calc(100% + 8px);z-index:8;display:none;
    background:var(--card);border:1px solid var(--line);border-radius:14px;overflow:hidden;max-height:46vh;overflow-y:auto;
    box-shadow:0 16px 50px rgba(30,45,90,.18)}
  #suggest.show{display:block}
  #suggest .sgrow{display:flex;align-items:center;gap:9px;padding:10px 16px;cursor:pointer;font-size:14px;color:#1b2233;border-bottom:1px solid var(--line)}
  #suggest .sgrow:last-child{border-bottom:0}
  #suggest .sgrow:hover,#suggest .sgrow.active{background:#f1f5ff}
  #suggest .sgrow svg{flex:none;color:var(--muted)}
  /* as-of (time-travel, NH2) date popover */
  #asofpop{position:fixed;left:50%;bottom:92px;transform:translateX(-50%);z-index:9;display:none;width:min(300px,92vw);
    background:rgba(255,255,255,.96);backdrop-filter:blur(20px);border:1px solid var(--glass-line);border-radius:16px;
    padding:16px;box-shadow:0 20px 60px rgba(20,30,60,.22)}
  #asofpop.show{display:block}
  #asofpop h4{margin:0 0 10px;font-size:13.5px;color:#0c111c}
  #asofpop input[type=date]{width:100%;border:1px solid var(--line);border-radius:10px;padding:9px 11px;font:inherit;outline:0}
  #asofpop .frow{display:flex;gap:8px;margin-top:10px}
  #asofpop .frow .nbtn{flex:1;justify-content:center}
  /* sleek dropdowns — custom chevron, no native arrow (applies to every select in the viewer) */
  select{appearance:none;-webkit-appearance:none;-moz-appearance:none;cursor:pointer;color:var(--ink);background-color:#fff;
    border:1px solid var(--line);border-radius:10px;padding-right:34px!important;font:inherit;
    background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='16' height='16' viewBox='0 0 24 24' fill='none' stroke='%236b7686' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M6 9l6 6 6-6'/%3E%3C/svg%3E");
    background-repeat:no-repeat;background-position:right 11px center;background-size:15px}
  select:hover{border-color:#cfd8e8}
  select:focus{border-color:var(--accent2);box-shadow:0 0 0 3px rgba(59,108,246,.12);outline:0}
  /* reasoning trace (glass-box) — vertical timeline / stepper */
  .rq{font-size:13.5px;color:#5a6478;font-style:italic;margin:-4px 0 2px;line-height:1.45}
  .rtrace{margin-top:16px;display:flex;flex-direction:column}
  .rstep{position:relative;display:flex;gap:13px;padding-bottom:17px;animation:rin .3s cubic-bezier(.2,.8,.25,1) both}
  .rstep::before{content:'';position:absolute;left:13px;top:9px;height:100%;width:2px;background:linear-gradient(#e1e8f3,#eef2f8)}
  .rstep:last-child::before{display:none}
  @keyframes rin{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
  .rstep .ricon{position:relative;z-index:1;flex:none;width:28px;height:28px;border-radius:50%;
    display:flex;align-items:center;justify-content:center;font-size:13px;font-weight:800;line-height:1;
    background:#eef2fb;color:#5a6478;box-shadow:0 0 0 4px var(--card),0 3px 7px rgba(20,30,60,.14)}
  .rstep .rtext{flex:1;min-width:0;padding-top:4px;font-size:13.5px;line-height:1.5;color:#39414f}
  .rstep b{color:#0c111c;font-weight:650}
  .rstep.kept .ricon{background:linear-gradient(135deg,#16a06d,#22c084);color:#fff}
  .rstep.walked .ricon{background:linear-gradient(135deg,#3b6cf6,#5e8bff);color:#fff}
  .rstep.searched .ricon,.rstep.search .ricon{background:linear-gradient(135deg,#7a4dff,#9a6bff);color:#fff}
  .rstep.rejected .ricon{background:linear-gradient(135deg,#ef5350,#f6736f);color:#fff}
  .rstep.rejected .rtext{color:#9aa3b5;text-decoration:line-through;text-decoration-color:#e0c2c2}
  .rstep.pending .ricon{background:#eef2fb} .rstep.pending .rtext{color:#3b6cf6;font-style:italic;font-weight:600;padding-top:5px}
  .ringspin{width:15px;height:15px;border-radius:50%;border:2.5px solid #cfe0ff;border-top-color:#3b6cf6;
    display:inline-block;animation:rspin .7s linear infinite}
  @keyframes rspin{to{transform:rotate(360deg)}}
  .rstep[data-id]{cursor:pointer} .rstep[data-id]:hover b{color:#3b6cf6}
  .ranswerbox{margin-top:18px;padding:16px 17px;border-radius:16px;font-size:14px;line-height:1.66;color:#0f1320;
    background:linear-gradient(180deg,rgba(245,247,253,.92),rgba(237,242,251,.7));border:1px solid var(--line);
    box-shadow:0 2px 12px rgba(20,30,60,.05)}
  .ranswerbox .muted{font-size:11px;font-weight:700;letter-spacing:.04em;text-transform:uppercase;color:#8a93a6}
  .rcites{margin-top:12px;display:flex;flex-wrap:wrap;gap:6px;align-items:center;font-size:12px;color:#6b7686}
  .rcite{display:inline-flex;align-items:center;padding:3px 11px;border-radius:999px;background:rgba(59,108,246,.1);
    color:#3b6cf6;font-weight:600;cursor:pointer;font-size:12px;transition:.15s}
  .rcite:hover{background:rgba(59,108,246,.2)}
  #stat{position:fixed;left:50%;bottom:84px;transform:translateX(-50%);z-index:7;font-size:12px;color:var(--muted);
    background:rgba(255,255,255,.7);padding:3px 10px;border-radius:999px;backdrop-filter:blur(6px);opacity:0;transition:opacity .25s}
  #stat.show{opacity:1}
  /* search-first landing: animated graph backdrop + hero messaging (search bar stays in place) */
  #landing{position:fixed;inset:0;z-index:5;overflow:hidden;transition:opacity .5s}
  #landing.hide{opacity:0;pointer-events:none}
  #landing #lcanvas{position:absolute;inset:0;width:100%;height:100%;display:block}
  #landing .lwrap{position:absolute;left:50%;top:42%;transform:translate(-50%,-50%);text-align:center;
    max-width:720px;padding:0 24px;pointer-events:none}
  #landing .llogo{width:clamp(52px,7vw,68px);height:auto;display:block;margin:0 auto 16px;
    filter:drop-shadow(0 6px 18px rgba(60,80,180,.18))}
  #landing .ltitle{font-size:clamp(26px,4.2vw,40px);font-weight:760;color:var(--ink);letter-spacing:-.02em;line-height:1.12}
  #landing .lsub{margin-top:14px;font-size:15px;line-height:1.6;color:var(--muted)}
  .espin{width:12px;height:12px;border:2px solid var(--line);border-top-color:var(--accent);
    border-radius:50%;display:inline-block;animation:espin .7s linear infinite;vertical-align:middle}
  @keyframes espin{to{transform:rotate(360deg)}}
  /* in-bar scope chip (within-cluster search uses the same central bar) */
  #scope{display:inline-flex;align-items:center;gap:6px;background:#3b6cf6;color:#fff;border-radius:999px;
    padding:4px 11px;font-size:12px;font-weight:700;white-space:nowrap;max-width:220px;overflow:hidden;text-overflow:ellipsis}
  #scope .x{cursor:pointer;color:#d4e4ff;font-weight:800;margin-left:2px} #scope .x:hover{color:#fff}
  /* back button (returns to the previous view / layout) */
  .backbtn{display:inline-flex;align-items:center;gap:5px;margin:-4px 0 12px;padding:5px 12px;border:1px solid var(--line);
    border-radius:999px;background:#f6f8fc;color:#46506a;font-size:12px;font-weight:700;cursor:pointer;transition:.15s}
  .backbtn:hover{background:#eef2fb;border-color:#cfe0ff;color:#2f56b0}
  /* google-style context snippet, shared by results + related (clamped to 3 lines) */
  .rsnippet{margin-top:4px;font-size:14px;line-height:1.58;color:#111316;
    white-space:pre-wrap;word-break:break-word}
  /* featured-snippet: the precise answer sentence(s) surfaced up front + "show full answer" */
  .rdate{color:#6c7280;font-size:13px;white-space:nowrap}
  .rdsep{color:#9aa0ab}
  .rhl{margin-top:5px;font-size:14px;line-height:1.6}
  .rhl .rhlt{color:#0b1020;font-weight:500}
  .rhl .rfull{color:#111316}
  .rhl .rmore{display:inline-block;margin-left:6px;color:var(--accent);font-size:13px;font-weight:600;cursor:pointer}
  .rhl .rmore:hover{text-decoration:underline}
  /* real source-page image thumbnail on a result row */
  .rthumb{width:54px;height:54px;flex:none;border-radius:9px;object-fit:cover;background:#eef2fb;
    border:1px solid var(--line);margin-left:8px}
  /* synthesized date-anchored answer above the result cards */
  .datedans{margin:2px 0 12px;padding:12px 14px;border-radius:11px;line-height:1.55;font-size:14px;
    color:#13203a;background:linear-gradient(180deg,#f1f6ff,#eef4ff);border:1px solid #d7e3ff}
  .datedans .cp{margin:0 0 8px} .datedans .cp:last-child{margin-bottom:0}
  .datedans .cul,.datedans .col{margin:4px 0 6px;padding-left:20px}
  .datedans .rcites{margin-top:10px}
  /* ===== Site card — a PASTED LINK gets the site itself, not a keyword result set ===== */
  .sitecard{margin:2px 0 12px;padding:14px;border-radius:12px;border:1px solid #d7e3ff;background:#fff;
    box-shadow:0 1px 10px rgba(21,44,92,.05)}
  .sitehead{display:flex;align-items:flex-start;gap:11px}
  .siteico{width:38px;height:38px;flex:none;border-radius:9px;object-fit:cover;background:#eef2fb;border:1px solid var(--line)}
  .sitename{font-weight:700;font-size:15px;color:#13203a;line-height:1.3;word-break:break-word}
  .sitehost{font-size:12.5px;color:#5b6683;margin-top:2px;word-break:break-all}
  .sitehost a{color:var(--accent);text-decoration:none} .sitehost a:hover{text-decoration:underline}
  .sitedesc{margin-top:9px;font-size:13.5px;line-height:1.55;color:#46506a}
  .sitehero{width:100%;max-height:150px;object-fit:cover;border-radius:9px;margin-top:10px;border:1px solid var(--line)}
  .sitesec{margin-top:11px}
  .sitesec h4{margin:0 0 6px;font-size:11.5px;letter-spacing:.05em;text-transform:uppercase;color:#7b86a3;font-weight:700}
  .sitelinks{display:flex;flex-wrap:wrap;gap:6px}
  .sitelink{display:inline-flex;align-items:center;gap:5px;max-width:100%;padding:5px 10px;border-radius:999px;
    border:1px solid var(--line);background:#f7f9ff;color:#26324d;font-size:12.5px;text-decoration:none;
    white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  .sitelink:hover{border-color:#cfe0ff;background:#eef4ff;color:var(--accent)}
  .sitedead{margin-top:9px;padding:9px 11px;border-radius:9px;background:#fff6f2;border:1px solid #ffd9c9;
    color:#8a3d1b;font-size:13px;line-height:1.5}
  /* verbatim source quote (trust receipt) beneath the snippet */
  .rev{margin-top:6px;padding:5px 10px;border-left:3px solid #cfe0ff;background:#f7faff;border-radius:0 7px 7px 0;
    color:#46506a;font-size:12.5px;font-style:italic;line-height:1.5}
  /* ===== Extract mode (zero-LLM structured page extraction) — item grid + media carousel ===== */
  .extgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px;margin-top:12px}
  .extcard{border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#fff;cursor:pointer;
    display:flex;flex-direction:column;position:relative;transition:border-color .12s,box-shadow .12s}
  .extcard:hover{border-color:#cfe0ff;box-shadow:0 2px 12px rgba(59,108,246,.10)}
  .extcard.extpending{cursor:default}
  .extcard.extpending .extname::after{content:'';display:inline-block;width:8px;height:8px;margin-left:6px;
    border:2px solid #c7d2e8;border-top-color:#3b6cf6;border-radius:50%;vertical-align:middle;animation:extspin .7s linear infinite}
  .extcard.extunsaved{opacity:.6}
  @keyframes extspin{to{transform:rotate(360deg)}}
  .extskel{border:1px solid var(--line);border-radius:12px;overflow:hidden;background:#fff;display:flex;flex-direction:column}
  .extskel .extskelimg{aspect-ratio:1/1;background:linear-gradient(90deg,#eef2fb 25%,#e2e8f5 37%,#eef2fb 63%);background-size:400% 100%;animation:extshim 1.3s ease infinite}
  .extskel .extskelline{height:10px;margin:8px 10px 0;border-radius:5px;background:linear-gradient(90deg,#eef2fb 25%,#e2e8f5 37%,#eef2fb 63%);background-size:400% 100%;animation:extshim 1.3s ease infinite}
  .extskel .extskelline.short{width:55%;margin-bottom:12px}
  @keyframes extshim{0%{background-position:100% 0}100%{background-position:0 0}}
  .extmedia{position:relative;aspect-ratio:1/1;background:#eef2fb;overflow:hidden;flex:none}
  .extstrip{display:flex;height:100%;overflow-x:auto;scroll-snap-type:x mandatory;scrollbar-width:none}
  .extstrip::-webkit-scrollbar{display:none}
  .extstrip img{width:100%;height:100%;flex:none;object-fit:cover;scroll-snap-align:start}
  .extdots{position:absolute;bottom:6px;left:0;right:0;display:flex;justify-content:center;gap:4px;pointer-events:none}
  .extdots span{width:5px;height:5px;border-radius:50%;background:rgba(255,255,255,.65);box-shadow:0 0 3px rgba(0,0,0,.35)}
  .extdots span.on{background:#fff}
  .extnav{position:absolute;top:50%;transform:translateY(-50%);width:24px;height:24px;border-radius:50%;border:none;
    background:rgba(17,24,39,.45);color:#fff;display:none;align-items:center;justify-content:center;cursor:pointer;padding:0}
  .extmedia:hover .extnav{display:flex}
  .extnav.prev{left:6px} .extnav.next{right:6px}
  .extplay{position:absolute;right:6px;top:6px;width:28px;height:28px;border-radius:50%;border:none;cursor:pointer;
    background:rgba(17,24,39,.55);color:#fff;display:flex;align-items:center;justify-content:center;padding:0}
  .extplay:hover{background:rgba(17,24,39,.8)}
  .extbody{padding:8px 10px 10px;display:flex;flex-direction:column;gap:4px;flex:1}
  .extname{font-weight:600;font-size:13.5px;line-height:1.3;color:#000;display:-webkit-box;-webkit-line-clamp:2;
    -webkit-box-orient:vertical;overflow:hidden}
  .extrow{display:flex;align-items:center;gap:7px;flex-wrap:wrap;min-width:0}
  .extchip{font-weight:700;font-size:13px;color:#0e6d38;background:#e9f9ef;border:1px solid #c9ecd6;
    border-radius:8px;padding:1px 7px}
  .extmeta{font-size:12px;color:#6b7686;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .extgo{font-size:12px;color:var(--accent);text-decoration:none;font-weight:600;overflow:hidden;
    text-overflow:ellipsis;white-space:nowrap;max-width:100%}
  .extgo:hover{text-decoration:underline}
  .extpageb{position:absolute;top:6px;left:6px;font-size:10.5px;font-weight:700;color:#fff;
    background:rgba(17,24,39,.5);border-radius:7px;padding:1px 6px;pointer-events:none}
  .extcard.nomedia .extpageb{position:static;align-self:flex-start;color:#6b7686;background:#eef2fb}
  .extmini{display:inline-flex;align-items:center;gap:5px;margin-left:10px;padding:2px 9px;border-radius:9px;
    border:1px solid #d7e3ff;background:#f1f6ff;color:#2b57d6;font-size:12px;font-weight:600;cursor:pointer}
  .extmini:hover{background:#e4edff}
  .nodemedia{aspect-ratio:16/10;border-radius:11px;margin:10px 0 2px;border:1px solid var(--line)}
  /* related list */
  .rel{margin-top:6px}
  .relrow{display:flex;align-items:flex-start;justify-content:space-between;gap:10px;padding:11px 8px;border-top:1px solid var(--line);
    cursor:pointer;border-radius:8px;transition:background .12s}
  .relrow:hover{background:#f1f5ff}
  .relrow .rmain{flex:1;min-width:0}
  .relrow .rlabel{display:block;color:#000;font-weight:600;font-size:16px;line-height:1.35;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .relrow b{color:#3b6cf6;flex:none;font-size:14px}
  /* results list (search) */
  .typefilter{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0 2px}
  .tfchip{font-size:12px;font-weight:600;padding:4px 10px;border-radius:999px;border:1px solid var(--line);
    background:#f4f6fb;color:#8a93a6;cursor:pointer;transition:all .12s;line-height:1.4}
  .tfchip b{font-weight:800}
  .tfchip.on{background:#eaf1ff;border-color:#bcd3ff;color:#2456c8}
  .tfchip:hover{border-color:#9dbcf5}
  .ctbadge{display:inline-block;font-size:10px;font-weight:800;letter-spacing:.02em;text-transform:uppercase;
    padding:1px 6px;border-radius:5px;margin-left:6px;vertical-align:middle;background:#eef1f6;color:#8a93a6}
  .ctbadge.directory{background:#fff2e0;color:#b4690e}
  .ctbadge.forum{background:#ece6ff;color:#6b46d6}
  .reslist{margin-top:10px}
  .resrow{display:flex;align-items:flex-start;gap:10px;padding:12px 11px;border-radius:12px;cursor:pointer;border:1px solid transparent;margin-bottom:2px}
  .resrow:hover{background:#f1f5ff;border-color:#dce6fb}
  .resrow.top{background:#eaf1ff;border-color:#cfe0ff}
  .resrow .dot{width:11px;height:11px;border-radius:50%;flex:none;margin-top:5px}
  .resrow .rmain{flex:1;min-width:0}
  .resrow .rlabel{display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;
    color:#000;font-weight:600;font-size:18px;line-height:1.3}
  .resrow .rsub{margin-top:4px;font-size:13px;color:#3a3f47;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .resrow b{color:#3b6cf6;font-size:14px;margin-top:3px;flex:none}
  /* source link + favicon */
  .rlink.rint{color:#5f6b85} .rlink.rint svg{flex:none;margin-right:6px;color:#6c4aea}
  .rlink{display:inline-flex;align-items:center;gap:7px;margin-top:7px;font-size:14px;max-width:100%}
  .rlink img{width:17px;height:17px;border-radius:3px;flex:none;background:#eef2fb}
  .rlink a{color:var(--accent);text-decoration:none;font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .rlink a:hover{text-decoration:underline}
  /* pagination */
  .pager{display:flex;align-items:center;justify-content:center;gap:12px;margin-top:14px;font-size:13px;color:#3a3f47}
  .pager button{border:1px solid var(--line);background:#fff;border-radius:8px;padding:6px 13px;cursor:pointer;font-weight:600;color:#222a3d}
  .pager button:disabled{opacity:.38;cursor:default}
  .pager button:hover:not(:disabled){background:#f1f5ff;border-color:#cfe0ff}
  /* slidable / resizable side pane (drag the left edge) */
  #resizer{position:fixed;width:12px;z-index:7;cursor:ew-resize;display:none}
  #resizer::after{content:"";position:absolute;left:4px;top:50%;transform:translateY(-50%);width:4px;height:54px;border-radius:3px;background:#cdd6e6;transition:background .15s}
  #resizer:hover::after{background:var(--accent2);height:80px}
  /* match-type tag: why a node surfaced */
  .mtag{display:inline-block;padding:1px 7px;border-radius:999px;font-size:10px;font-weight:700;letter-spacing:.2px;vertical-align:1px}
  .mtag.semantic{background:#ede7ff;color:#7a4dff} .mtag.exact{background:#e3f3ec;color:#1f9d6b}
  /* trust badges on the node-detail panel (NH4 canonical/endorsed, MH2 staleness) */
  .nbadge{display:inline-flex;align-items:center;gap:5px;padding:3px 10px;border-radius:999px;font-size:11.5px;font-weight:700;margin:0 6px 6px 0}
  .nbadge.canonical{background:#e3f0ff;color:#1f5fd0} .nbadge.endorsed{background:#fff2d9;color:#a9701a}
  .nbadge.stale{background:#fdecec;color:#c0392b} .nbadge.verified{background:#e7f6ee;color:#1f9d6b}
  .nbadge.accredited{background:#efe9ff;color:#6d3fd1} .nbadge.linkedin{background:#e8f1fb;color:#0a66c2}
  .nbyline{font-size:12.5px;color:#5b6572;margin:2px 0 4px} .nbyline a{color:#0a66c2;text-decoration:none;font-weight:600}
  .nbyline a:hover{text-decoration:underline}
  /* modality chips (NH7) */
  .modchip{display:inline-flex;align-items:center;gap:4px;padding:2px 9px;border-radius:8px;background:#eef2fb;color:#5a6478;font-size:11px;font-weight:600;margin:0 5px 6px 0}
  /* small inline badges on search-result rows (NH4/MH2) */
  .rbadge{display:inline-block;padding:1px 7px;border-radius:999px;font-size:10px;font-weight:700;margin-left:5px;vertical-align:1px}
  .rbadge.canonical{background:#e3f0ff;color:#1f5fd0} .rbadge.endorsed{background:#fff2d9;color:#a9701a} .rbadge.stale{background:#fdecec;color:#c0392b}
  /* conflict block (MH4) — contradicting nodes surfaced, never silently picked */
  .conflicts{margin-top:14px;padding:11px 12px;border:1px solid #f3d2cf;background:#fdf4f3;border-radius:12px}
  .conflicts .chead{font-weight:700;color:#c0392b;font-size:12.5px;margin-bottom:4px}
  /* node action row + mini-forms (MH3 feedback, MH1 visibility, NH4 admin) */
  .nactions{display:flex;flex-wrap:wrap;gap:8px;margin-top:16px;padding-top:14px;border-top:1px solid var(--line)}
  .nbtn{display:inline-flex;align-items:center;gap:6px;border:1px solid var(--line);background:#f6f8fc;color:#39414f;
    font:inherit;font-size:12.5px;font-weight:600;padding:8px 13px;border-radius:10px;cursor:pointer;transition:.14s}
  .nbtn:hover{background:#eef3ff;border-color:#cfe0ff;color:var(--accent)}
  .nbtn.danger{color:#c0392b} .nbtn.danger:hover{background:#fdecec;border-color:#f3d2cf;color:#c0392b}
  .nbtn.primary{background:linear-gradient(135deg,var(--accent),#5a7dff);color:#fff;border:0}
  .nbtn:disabled{opacity:.5;cursor:default}
  .nform{margin-top:12px;padding:12px;border:1px solid var(--line);border-radius:12px;background:rgba(247,249,253,.7);display:none}
  .nform.show{display:block}
  .nform label{display:block;font-size:11.5px;font-weight:700;color:#6b7686;margin:8px 0 4px}
  .nform select,.nform input,.nform textarea{width:100%;border:1px solid var(--line);border-radius:9px;padding:9px 11px;font:inherit;outline:0;background:#fff}
  .nform select:focus,.nform input:focus,.nform textarea:focus{border-color:var(--accent2);box-shadow:0 0 0 3px rgba(59,108,246,.12)}
  .nform textarea{min-height:64px;resize:vertical}
  .nform .frow{display:flex;align-items:center;gap:8px;margin-top:10px}
  .nform .chk{display:flex;align-items:center;gap:7px;margin-top:10px;font-size:12.5px;color:#46506a}
  .nform .chk input{width:auto}
  /* floating control rail (bottom-right): clusters + auto-arrange + fit + legend toggle */
  #rail{position:fixed;right:max(24px,var(--sar));bottom:max(30px,var(--sab));z-index:7;
    display:flex;flex-direction:column;gap:12px;align-items:center}
  /* collapsed by default → only #navbtn shows; expands the panel toggles above it on click */
  #railitems{display:flex;flex-direction:column;gap:12px;align-items:center;transform-origin:bottom center;
    max-height:0;overflow:hidden;opacity:0;transform:translateY(12px) scale(.95);pointer-events:none;
    transition:max-height .26s ease,opacity .2s,transform .26s cubic-bezier(.2,.8,.25,1)}
  #rail.expanded #railitems{max-height:440px;opacity:1;transform:none;pointer-events:auto;overflow:visible}
  #navbtn{background:#eef3ff !important;color:var(--accent) !important;border-color:rgba(59,108,246,.32) !important}
  #navbtn.active{background:linear-gradient(135deg,var(--accent),#5a7dff) !important;color:#fff !important;border-color:transparent !important;box-shadow:0 8px 22px rgba(59,108,246,.4) !important}
  /* "Reopen" pill — restores a closed chat/search/reasoning panel (recover from accidental close) */
  #reopen{position:fixed;top:calc(max(16px,var(--sat)) + 58px);right:max(20px,var(--sar));z-index:9;display:none;
    align-items:center;gap:6px;padding:8px 13px;border-radius:999px;cursor:pointer;border:1px solid var(--glass-line);
    background:rgba(255,255,255,.95);backdrop-filter:blur(14px);box-shadow:0 8px 24px rgba(20,30,60,.2);
    font-size:12.5px;font-weight:700;color:var(--accent)}
  #reopen.show{display:inline-flex} #reopen svg{flex:none}
  #reopen:hover{background:#eef3ff;border-color:var(--accent2)}
  /* ---- instant custom tooltips (no native title delay) ---- */
  [data-tip]{position:relative}
  [data-tip]::after{content:attr(data-tip);position:absolute;z-index:30;white-space:nowrap;pointer-events:none;opacity:0;
    background:#0f1320;color:#fff;font-size:11.5px;font-weight:600;letter-spacing:.01em;padding:5px 9px;border-radius:8px;
    box-shadow:0 8px 22px rgba(15,19,32,.32);transition:opacity .12s ease;
    bottom:100%;left:50%;transform:translateX(-50%) translateY(-7px)}      /* default: above */
  [data-tip]:hover::after{opacity:1}
  #rail [data-tip]::after{bottom:auto;left:auto;right:100%;top:50%;transform:translateY(-50%) translateX(-9px)}   /* rail → left */
  #tools [data-tip]::after{bottom:auto;left:100%;right:auto;top:50%;transform:translateY(-50%) translateX(9px)}   /* tools → right */
  /* left dock — drawing/selection tools, grouped in a visible backplate so it reads as a toolbar */
  #tools{position:fixed;left:max(20px,var(--sal));bottom:max(30px,var(--sab));z-index:7;
    display:flex;flex-direction:column-reverse;gap:10px;align-items:center;
    padding:11px 9px 9px;border-radius:20px;background:rgba(238,243,255,.72);backdrop-filter:blur(12px) saturate(1.3);
    -webkit-backdrop-filter:blur(12px) saturate(1.3);border:1px solid rgba(59,108,246,.22);box-shadow:0 12px 34px rgba(30,45,90,.16)}
  #tools::before{content:"TOOLS";position:absolute;bottom:100%;left:50%;transform:translateX(-50%);margin-bottom:7px;
    font-size:9.5px;font-weight:800;letter-spacing:.12em;color:var(--accent);
    background:rgba(238,243,255,.9);padding:2px 8px;border-radius:999px;border:1px solid rgba(59,108,246,.2)}
  #gear,#arrange,#clbtn,#fit,#flbtn,#savedbtn,#mysavedbtn,#covbtn,#histbtn,#selmode,#navbtn{width:46px;height:46px;border-radius:50%;
    display:flex;align-items:center;justify-content:center;cursor:pointer;color:#6b7686;
    background:var(--card);border:1px solid var(--line);box-shadow:0 10px 30px rgba(30,45,90,.16);transition:.18s}
  #clbtn,#flbtn,#savedbtn,#mysavedbtn,#covbtn,#histbtn{font-size:18px}
  #gear:hover,#arrange:hover,#clbtn:hover,#fit:hover,#flbtn:hover,#savedbtn:hover,#mysavedbtn:hover,#covbtn:hover,#selmode:hover,#navbtn:hover{color:var(--accent);border-color:var(--accent2);transform:translateY(-1px)}
  #clbtn.active,#flbtn.active,#savedbtn.active,#mysavedbtn.active,#histbtn.active,#selmode.active{color:var(--accent);border-color:var(--accent2);background:#eef3ff}
  #covbtn.active{color:#ef5350;border-color:#f3b0ad;background:#fdf1f0}
  #arrange:active,#fit:active{transform:scale(.95)}
  /* Select tool — made prominent: it's the primary way to multi-select → Analyze/Compare */
  #selmode{width:54px;height:54px;color:var(--accent);background:#eaf1ff;
    border:1.6px solid var(--accent2);box-shadow:0 10px 26px rgba(59,108,246,.30)}
  #selmode svg{width:24px;height:24px}
  #selmode:hover{color:var(--accent);background:#dce8ff;border-color:var(--accent);transform:translateY(-1px)}
  #selmode.active{color:#fff;background:linear-gradient(135deg,var(--accent),#5a7dff);
    border-color:transparent;box-shadow:0 12px 30px rgba(59,108,246,.45)}
  /* clusters panel (NH9) — left side, hierarchical */
  #clusters{position:fixed;top:calc(max(16px,var(--sat)) + 56px);bottom:100px;left:max(20px,var(--sal));z-index:8;width:300px;overflow:auto;
    background:rgba(255,255,255,.94);backdrop-filter:blur(22px) saturate(1.3);border:1px solid var(--line);border-radius:18px;
    box-shadow:var(--shadow);padding:16px 14px;display:none}
  #clusters h4{margin:0 0 8px;font-size:13px;color:#46506a;letter-spacing:.02em;text-transform:uppercase}
  .clpar{margin:8px 0 2px;font-weight:700;color:#2a3350;font-size:12.5px;cursor:pointer;display:flex;gap:6px;align-items:center}
  .clpar .cc{margin-left:auto;color:#9aa3b5;font-weight:600}
  .clrow{display:flex;align-items:center;gap:7px;padding:4px 6px;margin:1px 0 1px 8px;border-radius:8px;cursor:pointer;font-size:12.5px;color:#3f4960}
  .clrow:hover{background:rgba(120,140,180,.10)} .clrow.active{background:#e9f0ff;color:#1b2233;font-weight:600}
  .clrow .cc{margin-left:auto;color:#9aa3b5;font-size:11px}
  .cldetail{margin-top:10px;padding:10px 11px;background:rgba(247,249,253,.85);border:1px solid var(--line);border-radius:12px;font-size:12px;color:#3a4252;display:none}
  .cldetail.show{display:block} .cldetail b{color:#1b2233}
  .clchip{display:inline-block;padding:3px 9px;margin:4px 5px 0 0;border-radius:999px;background:rgba(59,108,246,.10);color:#2a4ad0;font-size:11px;cursor:pointer}
  .clchip:hover{background:rgba(59,108,246,.20)}
  .clrow .srm{margin-left:6px;color:#c2cad8;font-weight:800;cursor:pointer} .clrow .srm:hover{color:#ef5350}
  /* Filters (System A facets + System B NL) + Saved-searches side panels — share the clusters box */
  #filters,#saved,#mysaved,#history,#collection,#minimized{position:fixed;top:calc(max(16px,var(--sat)) + 56px);bottom:100px;left:max(20px,var(--sal));z-index:8;width:300px;overflow:auto;
    background:rgba(255,255,255,.92);backdrop-filter:blur(18px);border:1px solid var(--line);border-radius:16px;
    box-shadow:var(--shadow);padding:14px 14px 16px;display:none}
  #filters h4,#saved h4,#mysaved h4,#history h4,#collection h4,#minimized h4{margin:0 0 8px;font-size:13px;color:#46506a;letter-spacing:.02em;text-transform:uppercase}
  /* rail count badge (collection size / minimized count) */
  .railbadge{position:absolute;top:-4px;right:-4px;min-width:17px;height:17px;padding:0 4px;border-radius:9px;display:none;
    align-items:center;justify-content:center;font-size:10.5px;font-weight:800;color:#fff;background:var(--accent);box-shadow:0 1px 4px rgba(20,30,60,.3)}
  .railbadge.show{display:flex}
  #collbtn,#minbtn{position:relative;width:46px;height:46px;border-radius:50%;display:flex;align-items:center;justify-content:center;cursor:pointer;
    font-size:18px;color:#6b7686;background:var(--card);border:1px solid var(--line);box-shadow:0 10px 30px rgba(30,45,90,.16);transition:.18s}
  #collbtn:hover,#minbtn:hover{color:var(--accent);border-color:var(--accent2);transform:translateY(-1px)}
  #collbtn.active,#minbtn.active{color:var(--accent);border-color:var(--accent2);background:#eef3ff}
  /* research-collection panel: action buttons + collected-node rows */
  .collacts{display:grid;grid-template-columns:1fr 1fr;gap:7px;margin:10px 0 12px}
  .collacts button{display:flex;align-items:center;justify-content:center;gap:6px;padding:8px 6px;border:1px solid var(--line);border-radius:11px;
    background:#fff;color:#2a3350;font-size:12px;font-weight:650;cursor:pointer;transition:.14s}
  .collacts button:hover{border-color:var(--accent2);color:var(--accent);background:#f4f8ff}
  .collacts button svg{width:15px;height:15px}
  .collacts button.wide{grid-column:1 / -1}
  .collacts button.danger:hover{border-color:#f3b0ad;color:#ef5350;background:#fdf1f0}
  .collrow{display:flex;align-items:flex-start;gap:8px;padding:8px 7px;border-radius:11px;cursor:pointer;border:1px solid transparent;transition:.12s}
  .collrow:hover{background:rgba(120,140,180,.10);border-color:var(--line)}
  .collrow .dot{width:9px;height:9px;border-radius:50%;flex:none;margin-top:4px}
  .collrow .cmain{flex:1;min-width:0}
  .collrow .clbl{font-size:13px;font-weight:650;color:#1b2233;line-height:1.3;overflow:hidden;text-overflow:ellipsis;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical}
  .collrow .csnip{font-size:11.5px;color:#6b7686;line-height:1.45;margin-top:2px;overflow:hidden;text-overflow:ellipsis;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical}
  .collrow .crm{flex:none;color:#c2cad8;font-weight:800;cursor:pointer;padding:0 2px} .collrow .crm:hover{color:#ef5350}
  .collgate{font-size:12.5px;color:#6b7686;line-height:1.55} .collgate button{margin-top:10px}
  /* named-collection switcher tabs */
  .collbar{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0 4px}
  .collcap{display:inline-flex;align-items:center;gap:5px;padding:5px 10px;border:1px solid var(--line);border-radius:999px;
    background:#fff;color:#46506a;font-size:12px;font-weight:600;cursor:pointer;transition:.12s}
  .collcap:hover{border-color:var(--accent2);color:var(--accent)}
  .collcap.on{background:linear-gradient(135deg,var(--accent),#7a4dff);color:#fff;border-color:transparent}
  .collcap i{font-style:normal;opacity:.8;font-size:11px}
  .collcap.on i{opacity:.9}
  .collcap .ccedit{opacity:.85;padding:0 1px;font-size:11px} .collcap .ccedit:hover{opacity:1}
  .collcap.add{border-style:dashed;color:var(--accent);font-weight:700}
  .collacts button.primary{background:linear-gradient(135deg,var(--accent),#7a4dff);color:#fff;border-color:transparent}
  .collacts button.primary:hover{filter:brightness(1.06);color:#fff}
  /* dual (two-collection) Workbench A/B bar */
  .wbdualbar{display:flex;align-items:center;gap:8px;flex-wrap:wrap;padding:8px 16px;border-bottom:1px solid var(--line);
    background:linear-gradient(180deg,#f7f9ff,#eef3ff)}
  /* full-pages mode banner: what loaded, which widgets change vs stay */
  .wbsrcnote{padding:9px 16px;border-bottom:1px solid #f0e2c8;background:linear-gradient(180deg,#fffaf0,#fdf4e3);
    font-size:12.5px;line-height:1.55;color:#5a4a28}
  .wbsrcnote b{color:#403213}
  /* expandable sentiment buckets in the selection panel */
  .wbsentsec{border:1px solid var(--line);border-radius:11px;margin:6px 0;background:#fff;overflow:hidden}
  .wbsenthd{display:flex;align-items:center;gap:8px;padding:9px 12px;cursor:pointer;font-size:13px;font-weight:700}
  .wbsenthd:hover{background:#f6f9ff}
  .wbsenthd .chev{color:#9aa3b5;font-size:11px} .wbsenthd .nm{flex:1;text-transform:capitalize} .wbsenthd .ct{color:#6b7686}
  .wbsentbody{border-top:1px solid #eef1f7;padding:4px 8px 8px;max-height:38vh;overflow:auto}
  /* floating restore pill while the workbench is minimized (state preserved) */
  #wbrestore{position:fixed;left:50%;transform:translateX(-50%);bottom:calc(18px + var(--sab,0px));z-index:55;
    display:inline-flex;align-items:center;gap:8px;padding:10px 18px;border:0;border-radius:999px;cursor:pointer;
    background:linear-gradient(135deg,var(--accent),#7a4dff);color:#fff;font-size:13.5px;font-weight:700;
    box-shadow:0 12px 34px rgba(59,108,246,.42);transition:.15s}
  #wbrestore:hover{filter:brightness(1.07)}
  #wbrestore .wbr-x{display:inline-flex;align-items:center;justify-content:center;width:20px;height:20px;
    border-radius:50%;background:rgba(255,255,255,.22);font-size:11px;font-weight:800}
  /* floating restore pill for the LATEST minimized panel (search/results/deep) — same idea as the
     workbench pill, sitting one row above it so both can show at once */
  #panrestore{position:fixed;left:50%;transform:translateX(-50%);bottom:calc(64px + var(--sab,0px));z-index:55;
    display:inline-flex;align-items:center;gap:8px;padding:10px 18px;border:0;border-radius:999px;cursor:pointer;
    background:linear-gradient(135deg,#1f9d6b,#12b886);color:#fff;font-size:13.5px;font-weight:700;
    box-shadow:0 12px 34px rgba(31,157,107,.4);transition:.15s;max-width:min(86vw,560px)}
  #panrestore:hover{filter:brightness(1.07)}
  #panrestore .prlbl{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  #panrestore .prmore{font-size:11px;font-weight:800;background:rgba(255,255,255,.22);border-radius:999px;padding:2px 7px}
  /* Ads Phase 3: banner unit — a FIXED chrome region (bottom-left), never over the canvas centre or
     the featured answer. Unmistakably badged; dismissible for the session. */
  #adbanner{position:fixed;left:14px;bottom:calc(64px + var(--sab,0px));z-index:54;max-width:300px;
    display:flex;gap:10px;align-items:flex-start;padding:11px 12px;border-radius:14px;cursor:pointer;
    background:rgba(17,24,39,.92);border:1px solid rgba(245,158,11,.45);box-shadow:0 8px 28px rgba(0,0,0,.45);
    backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px)}
  #adbanner img.abimg{width:44px;height:44px;border-radius:9px;object-fit:cover;flex:0 0 44px}
  #adbanner .abmain{min-width:0}
  #adbanner .abbadge{display:inline-block;font-size:9.5px;font-weight:800;letter-spacing:.4px;
    background:#f59e0b;color:#111;border-radius:5px;padding:1px 6px;margin-bottom:3px}
  #adbanner .abhead{font-size:12.5px;font-weight:700;color:#f3f4f6;line-height:1.25;
    display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
  #adbanner .absnip{font-size:11px;color:#9ca3af;line-height:1.3;margin-top:2px;
    display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
  #adbanner .abx{display:inline-flex;align-items:center;justify-content:center;width:20px;height:20px;
    flex:0 0 20px;border-radius:50%;background:rgba(255,255,255,.14);color:#d1d5db;border:none;cursor:pointer}
  #adbanner .abx:hover{background:rgba(255,255,255,.26)}
  #panrestore .wbr-x{display:inline-flex;align-items:center;justify-content:center;width:20px;height:20px;flex:0 0 20px;
    border-radius:50%;background:rgba(255,255,255,.22);font-size:11px;font-weight:800}
  .wbdualbar .wbduallbl{font-size:12px;font-weight:700;color:#46506a}
  .wbdualbar .sp{flex:1}
  /* minimized-panels tray rows */
  .minrow{display:flex;align-items:center;gap:9px;padding:9px 8px;border-radius:11px;cursor:pointer;border:1px solid transparent;transition:.12s}
  .minrow:hover{background:rgba(120,140,180,.10);border-color:var(--line)}
  .minrow svg{flex:none;width:15px;height:15px;color:#7a8398} .minrow:hover svg{color:var(--accent)}
  .minrow .mlbl{flex:1;min-width:0;font-size:13px;color:#2a3350;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .minrow .crm{flex:none;color:#c2cad8;font-weight:800;cursor:pointer;padding:0 2px} .minrow .crm:hover{color:#ef5350}
  /* panel chrome — Save / Minimize / Close pinned to the panel's top-right */
  #pchrome{position:fixed;z-index:8;display:none;gap:5px;align-items:center}
  #pchrome.show{display:inline-flex}
  #pchrome button{width:28px;height:28px;border-radius:50%;border:1px solid var(--line);background:rgba(255,255,255,.9);
    color:#8a93a6;display:flex;align-items:center;justify-content:center;cursor:pointer;transition:.14s;padding:0}
  #pchrome button:hover{color:var(--accent);border-color:var(--accent2);background:#fff}
  #pcsave.on{color:#e0a000;border-color:#f0d28a;background:#fffaf0}
  #pcclose:hover{color:#ef5350;border-color:#f3b0ad}
  #pchrome button svg{width:15px;height:15px}
  /* every side pane shows a close ✕ in its header */
  .paneclose{float:right;cursor:pointer;color:#aab2c2;font-weight:800;font-size:13px;line-height:1;margin-left:8px;transition:.14s} .paneclose:hover{color:#ef5350}
  /* Saved (to-brain) rows: title + snippet + meta, with a remove ✕ */
  .svrow{display:flex;align-items:flex-start;gap:8px;padding:9px 7px;border-radius:11px;cursor:pointer;border:1px solid transparent;transition:.12s}
  .svrow:hover{background:rgba(120,140,180,.10);border-color:var(--line)}
  .svrow .dot{width:9px;height:9px;border-radius:50%;flex:none;margin-top:4px}
  .svmain{flex:1;min-width:0}
  .svlbl{font-size:13px;font-weight:650;color:#1b2233;line-height:1.3;overflow:hidden;text-overflow:ellipsis;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical}
  .svsnip{font-size:11.5px;color:#6b7686;line-height:1.45;margin-top:2px;overflow:hidden;text-overflow:ellipsis;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical}
  .svmeta{font-size:10.5px;color:#9aa3b5;margin-top:3px;text-transform:capitalize}
  .svrm{flex:none;color:#c2cad8;font-weight:800;cursor:pointer;padding:0 2px} .svrm:hover{color:#ef5350}
  #history .histrow{gap:9px} #history .histrow svg{flex:none;width:14px;height:14px;color:#7a8398}
  #history .histrow:hover svg{color:var(--accent)}
  #history .hlbl{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  #histclear{float:right;font-size:10px;font-weight:700;color:#9aa3b5;cursor:pointer;text-transform:none;letter-spacing:0} #histclear:hover{color:#ef5350}
  /* history type filter chips (All / Saved / Chats / Analyses / …) — single-select segmented row */
  .hfilters{display:flex;flex-wrap:wrap;gap:6px;margin:2px 0 11px}
  .hfchip{display:inline-flex;align-items:center;gap:5px;padding:4px 11px;border-radius:999px;background:#f1f4fa;
    color:#5a6478;font-size:11.5px;font-weight:700;cursor:pointer;transition:.14s}
  .hfchip i{font-style:normal;font-weight:600;opacity:.55}
  .hfchip:hover{background:#e6ecf7}
  .hfchip.on{background:linear-gradient(135deg,#3b6cf6,#7a4dff);color:#fff} .hfchip.on i{opacity:.85}
  #filters .fsec{font-size:11px;font-weight:700;color:#8a93a6;text-transform:uppercase;letter-spacing:.04em;margin:13px 0 5px}
  #filters label.fck{display:flex;align-items:center;gap:8px;padding:4px 4px;font-size:13px;color:#3f4960;cursor:pointer}
  #filters label.fck input{width:auto;margin:0}
  #filters select,#filters input[type=text]{width:100%;border:1px solid var(--line);border-radius:9px;padding:8px 10px;font:inherit;outline:0;background:#fff;margin-top:3px}
  #filters select:focus,#filters input[type=text]:focus{border-color:var(--accent2);box-shadow:0 0 0 3px rgba(59,108,246,.12)}
  #filters .frow{display:flex;gap:8px;margin-top:14px}
  #filters .frow .nbtn{flex:1;justify-content:center}
  #arrange.busy{color:var(--accent);border-color:var(--accent2)} #arrange.busy svg{animation:spin .8s linear infinite}
  @keyframes spin{to{transform:rotate(360deg)}}
  #gear.active{color:var(--accent);border-color:var(--accent2);background:#eef3ff}
  #gear svg{transition:transform .3s} #gear.active svg{transform:rotate(60deg)}
  /* sign-in (top bar, right) — gates AI features */
  /* account = a round avatar button (initials when signed in, person icon when anonymous) */
  #authbtn{display:inline-flex;align-items:center;justify-content:center;width:42px;height:42px;
    padding:0;border-radius:50%;cursor:pointer;color:#46506a;
    background:var(--glass);border:1px solid var(--glass-line);box-shadow:0 10px 30px rgba(30,45,90,.14);transition:.15s}
  #authbtn:hover{border-color:var(--accent2);color:var(--accent)}
  .ava{display:inline-flex;align-items:center;justify-content:center;width:30px;height:30px;border-radius:50%;
    font-size:12.5px;font-weight:800;letter-spacing:.02em;color:#6b7686;background:transparent}
  #authbtn.in .ava{color:#fff;background:linear-gradient(135deg,var(--accent),#7a4dff)}
  .ava.lg{width:42px;height:42px;font-size:16px}
  #authpop,#profilepop,#upsellpop{position:fixed;right:max(16px,var(--sar));top:calc(max(16px,var(--sat)) + 56px);z-index:13;width:272px;max-width:calc(100vw - 32px);display:none;
    background:rgba(255,255,255,.94);backdrop-filter:blur(22px) saturate(1.4);-webkit-backdrop-filter:blur(22px) saturate(1.4);border:1px solid rgba(255,255,255,.75);
    border-radius:16px;padding:16px;box-shadow:0 20px 60px rgba(20,30,60,.22)}
  #authpop.show,#profilepop.show,#upsellpop.show{display:block}
  #authpop h4,#upsellpop h4{margin:0 0 10px;font-size:14px;color:#0c111c}
  #authpop input{width:100%;border:1px solid var(--line);border-radius:10px;padding:9px 11px;font:inherit;margin-bottom:8px;outline:0}
  #authpop input:focus{border-color:var(--accent2);box-shadow:0 0 0 3px rgba(59,108,246,.12)}
  #authpop>button,#upsellpop>button{width:100%;border:0;cursor:pointer;background:linear-gradient(135deg,var(--accent),#5a7dff);
    color:#fff;font-weight:600;padding:10px;border-radius:10px}
  #authpop .err{color:#ef5350;font-size:12px;margin-top:6px;min-height:14px}
  #authpop .muted,#profilepop .muted{font-size:11.5px;color:var(--muted)}
  #authpop .muted{margin-top:8px}
  /* sign-in / create-account tabs */
  .authtabs{display:flex;gap:4px;background:#eef2fb;border-radius:11px;padding:3px;margin-bottom:11px}
  .authtabs button{flex:1;border:0;cursor:pointer;background:transparent;color:#6b7686;font:inherit;font-size:12.5px;font-weight:700;padding:7px;border-radius:8px;width:auto}
  .authtabs button.active{background:#fff;color:var(--accent);box-shadow:0 2px 6px rgba(30,45,90,.1)}
  /* profile dropdown */
  .pfhead{display:flex;align-items:center;gap:11px;margin-bottom:12px}
  .pfid{min-width:0}
  #pfname{font-weight:700;font-size:14px;color:#11151f;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  #pfemail{font-size:11.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  .pfrow{display:flex;align-items:center;gap:7px;font-size:12.5px;color:#3f4960;padding:8px 10px;background:#f5f7fc;border-radius:10px;margin-bottom:8px}
  .pfrow svg{flex:none;width:15px;height:15px;color:var(--accent)}
  .pfrow .role{margin-left:auto;font-size:10px;font-weight:800;letter-spacing:.05em;text-transform:uppercase;color:#8a93a6}
  /* location row — label + source note, flipping to an inline editor (Google-style "update
     location"). Two homes: #pfloc (signed-in avatar menu) and #anonloc (sign-in popover, for
     anonymous visitors — browser-local). */
  #pfloc,#anonloc{flex-wrap:wrap}
  #anonloc{margin-top:10px;margin-bottom:0}
  #pfloc .loctxt,#anonloc .loctxt{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1}
  #pfloc .locsrc,#anonloc .locsrc{color:#8a93a6;font-size:11px}
  #pfloc .locbtn,#anonloc .locbtn{margin-left:auto;flex:none;border:0;cursor:pointer;background:transparent;font:inherit;
    font-size:11.5px;font-weight:700;color:var(--accent);padding:2px 6px;border-radius:7px;width:auto}
  #pfloc .locbtn:hover,#anonloc .locbtn:hover{background:#e7edfd}
  #pfloc input,#anonloc input{flex:1;min-width:0;width:auto;margin:0;border:1px solid var(--line);border-radius:8px;
    padding:6px 9px;font:inherit;font-size:12.5px;outline:0;background:#fff}
  #pfloc input:focus,#anonloc input:focus{border-color:var(--accent2);box-shadow:0 0 0 3px rgba(59,108,246,.12)}
  #pfloc .locerr,#anonloc .locerr{width:100%;color:#d2483f;font-size:11px}
  .pfplan{padding:10px 11px;border:1px solid var(--line);border-radius:12px;margin-bottom:12px}
  .pfplan .pl1{display:flex;align-items:center;justify-content:space-between;font-size:12.5px;font-weight:700;color:#11151f}
  .pfplan .badge{font-size:10px;font-weight:800;letter-spacing:.04em;text-transform:uppercase;padding:3px 8px;border-radius:999px}
  .pfplan .badge.paid{color:#0c6b4f;background:#dff5ec} .pfplan .badge.free{color:#8a5a00;background:#fdeccd}
  .pfplan .bar{height:6px;border-radius:99px;background:#eef2fb;overflow:hidden;margin-top:8px}
  .pfplan .bar>i{display:block;height:100%;border-radius:99px;background:linear-gradient(90deg,var(--accent),#7a4dff)}
  .pfplan .sub{font-size:11px;color:var(--muted);margin-top:6px}
  .pfacts{display:flex;flex-direction:column;gap:2px}
  .pfacts button{display:flex;align-items:center;gap:10px;width:100%;border:0;background:transparent;cursor:pointer;font:inherit;font-size:13.5px;font-weight:600;color:#39414f;padding:10px 10px;border-radius:10px;text-align:left}
  .pfacts button:hover{background:#eef3ff;color:var(--accent)}
  .pfacts button svg{flex:none;width:17px;height:17px}
  #pfsignout{color:#d2483f!important} #pfsignout:hover{background:#fdecea!important;color:#d2483f!important}
  #reason:disabled{opacity:.5;cursor:not-allowed}

  /* ---- mobile overflow menu (replaces the rail on small screens) ---- */
  #menupop{position:fixed;top:calc(max(16px,var(--sat)) + 52px);right:max(16px,var(--sar));z-index:13;
    display:none;flex-direction:column;min-width:196px;max-width:calc(100vw - 32px);padding:8px;border-radius:16px;gap:2px;
    /* Cap to the viewport so a long list scrolls instead of getting cut off below the fold
       (leave room for the top offset + the bottom command bar). */
    max-height:calc(100vh - max(16px,var(--sat)) - 52px - 104px);
    max-height:calc(100dvh - max(16px,var(--sat)) - 52px - 104px);
    overflow-y:auto;overscroll-behavior:contain;-webkit-overflow-scrolling:touch;
    background:rgba(255,255,255,.94);backdrop-filter:blur(20px) saturate(1.4);-webkit-backdrop-filter:blur(20px) saturate(1.4);
    border:1px solid var(--glass-line);box-shadow:0 18px 50px rgba(20,30,60,.22)}
  #menupop::-webkit-scrollbar{width:8px} #menupop::-webkit-scrollbar-track{background:transparent}
  #menupop::-webkit-scrollbar-thumb{background:rgba(120,132,160,.35);border-radius:8px;border:2px solid transparent;background-clip:content-box}
  #menupop{scrollbar-width:thin;scrollbar-color:rgba(120,132,160,.4) transparent}
  #menupop.show{display:flex;animation:popin .16s ease-out both}
  @keyframes popin{from{opacity:0;transform:translateY(-6px)}to{opacity:1;transform:none}}
  #menupop button{display:flex;align-items:center;gap:12px;width:100%;border:0;background:transparent;cursor:pointer;
    font:inherit;font-size:14.5px;font-weight:600;color:#39414f;padding:12px;border-radius:11px;text-align:left}
  #menupop button:hover,#menupop button:active{background:#eef3ff;color:var(--accent)}
  #menupop button.active{background:#e9f0ff;color:var(--accent)}
  #menupop .msec{font-size:10px;font-weight:800;letter-spacing:.07em;text-transform:uppercase;color:#9aa3b5;padding:9px 12px 3px}
  #menupop .msec:first-child{padding-top:4px}

  /* =====================================================================
     RESPONSIVE — tablet (<1024) collapses the rail into the overflow menu;
     phone (<768) turns the side panel into a draggable bottom sheet, makes
     the command bar full-width, and tucks Reason/Grow behind an actions pop.
     ===================================================================== */
  @media (max-width:1023px){
    #rail,#tools{display:none}
    #menubtn{display:flex}
    #selmobile.show{display:flex}                 /* selection actions live under the nav button on mobile */
    #selanalyze2,#selcompare2,#selfocus2,#selcollect2,#selworkbench2{display:none!important}  /* desktop inline copies hidden on mobile */
    #panel{width:min(380px,calc(100vw - 32px))}
  }
  /* Stop iOS from auto-zooming the page when a text field is tapped — it does this whenever the focused
     input is < 16px. Applies to ALL touch devices (phones AND iPads ≥768px), so the chat textarea, the
     search box and every similar field never trigger the zoom. (maximum-scale=1 in the viewport covers
     Android/older iOS too.) */
  @media (pointer:coarse){
    input,textarea,select,#q,#chatinput,.psearch input{font-size:16px!important}
    button,a,.nbtn,.cfchip,.csrc,.wbtab,.amitem,.cfprow,label{touch-action:manipulation}
  }
  @media (max-width:767px){
    #brand small{display:none}
    #brand{font-size:15px}

    /* side panel -> draggable bottom sheet. Its HEIGHT is the detent (not a fixed tall sheet that
       slides under the fold) so the scroll viewport always equals the visible area — content
       scrolls all the way to the bottom at every detent, peek/half/full alike. */
    #panel{top:auto;left:0;right:0;bottom:0;width:auto!important;max-width:none;height:var(--detent,54dvh);max-height:92dvh;
      border-radius:26px 26px 0 0;padding:6px 18px calc(38px + var(--sab));
      /* slide on a single, GPU-composited VERTICAL axis. translate3d + a fixed bottom origin + a stable
         backface keep the motion dead-straight up/down — translateY alone sub-pixel-drifts the rounded,
         shadowed layer left/right on mobile webkit. will-change only the transform (height isn't
         compositable; hinting it caused the per-frame repaint wobble). */
      transform:translate3d(0,100%,0);opacity:1;will-change:transform;
      transform-origin:50% 100%;backface-visibility:hidden;-webkit-backface-visibility:hidden;
      /* touch-action:pan-y → the browser may ONLY pan this sheet vertically; it can never start a
         horizontal pan/overscroll on a diagonal finger drag (the real "vague left-right" movement).
         overscroll-behavior:contain stops the drag from chaining into a page scroll. */
      touch-action:pan-y;overscroll-behavior:contain;
      transition:transform .34s cubic-bezier(.2,.85,.25,1),height .34s cubic-bezier(.2,.85,.25,1);
      box-shadow:0 -10px 44px rgba(20,30,60,.22)}
    #panel.show{transform:translate3d(0,0,0)}
    #panel.dragging{transition:none}
    #panel::before{content:'';position:sticky;top:0;z-index:3;display:block;width:42px;height:5px;
      border-radius:99px;background:#cdd6e6;margin:2px auto 12px}
    /* chat sheet: pin the composer to the bottom; only the message log scrolls */
    #panel:has(.cinrow){display:flex;flex-direction:column}
    #panel:has(.cinrow)>*{flex:none}
    #panel:has(.cinrow) .chatlog{flex:1 1 0;min-height:0;overflow:auto}
    #panel:has(.cinrow) .cinrow{position:static;margin-top:8px;background:var(--card)}
    #resizer{display:none!important}
    /* when the sheet is up, get the bottom chrome out of the way */
    body.sheet-open #search,body.sheet-open #stat{opacity:0;pointer-events:none}

    /* command bar -> full width on phones (actions live in the #actmenu popover) */
    #search{left:0;right:0;width:auto;transform:none;bottom:0;z-index:7;transition:opacity .2s;
      padding:0 max(10px,var(--sal)) max(8px,var(--sab)) max(10px,var(--sar))}
    #search .wrap{border-radius:16px;gap:7px;padding:6px 7px 6px 16px}
    #q{padding:11px 2px}
    #aiquick{display:none}   /* Reason/Chat already reachable via the actions menu on phones */
    #stat{bottom:calc(74px + var(--sab))}
    /* selection / scope chips → a card sitting ON TOP of the bottom search bar (mobile) */
    #ctxbar{margin:0 max(8px,var(--sar)) 8px max(8px,var(--sal));padding:8px 10px;border-radius:14px;
      background:rgba(255,255,255,.97);backdrop-filter:blur(14px);border:1px solid var(--glass-line);
      box-shadow:0 -2px 18px rgba(20,30,60,.14)}

    /* legend + clusters become compact overlays under the top bar */
    #legend{top:calc(max(16px,var(--sat)) + 50px);max-width:62vw}
    /* side panes: anchor BOTH top and bottom so a tall list (e.g. Saved-to-brain) is a fixed-height
       scroll container and never gets clipped — the slider works at any list length. */
    #clusters,#filters,#saved,#mysaved,#history,#collection,#minimized{top:calc(max(16px,var(--sat)) + 50px);bottom:calc(78px + var(--sab));
      left:max(12px,var(--sal));right:max(12px,var(--sar));width:auto;max-height:none;
      overflow:auto;-webkit-overflow-scrolling:touch;overscroll-behavior:contain}
    /* Reopen pill: on phones the top-right is taken by the nav + selection (Analyze/Compare)
       buttons, so move it to the bottom-left, just above the command bar. */
    #reopen{top:auto;right:auto;bottom:calc(82px + var(--sab));left:max(12px,var(--sal))}
    /* when the scope/selection chips are showing, lift the Reopen pill ABOVE them so it never
       covers the chips row. */
    body.chips-open #reopen{bottom:calc(140px + var(--sab))}
  }
  /* coarse pointers (touch): enlarge tap targets regardless of width */
  @media (pointer:coarse){
    .resrow,.relrow{padding-top:14px;padding-bottom:14px}
    #menupop button{padding:14px 12px}
    .nbtn{padding-top:12px;padding-bottom:12px}
    .sgrow{padding-top:13px;padding-bottom:13px}
  }
  /* ===================== Analysis Workbench (Phase 2) ===================== */
  #workbench{position:fixed;inset:0;z-index:60;display:none;background:rgba(244,247,252,.97);
    backdrop-filter:blur(8px);flex-direction:column;font-size:13px;color:#1b2233}
  #workbench.show{display:flex}
  #wbhead{display:flex;align-items:center;gap:12px;padding:13px 18px;border-bottom:1px solid var(--line);background:linear-gradient(180deg,#ffffff,#f8faff)}
  #wbhead h3{margin:0;font-size:16.5px;font-weight:800;letter-spacing:-.01em}
  #wbhead .wbsub{color:#57627a;font-size:12.5px;font-weight:600}
  #wbhead .sp{flex:1}
  #wbclose{width:30px;height:30px;border-radius:50%;border:1px solid var(--line);background:#fff;color:#8a93a6;cursor:pointer;font-size:15px}
  #wbclose:hover{color:#ef5350;border-color:#f3b0ad}
  /* Workbench augmentation engines popover */
  #wbaugwrap{position:relative}
  #wbaugpop{display:none;position:absolute;right:0;top:38px;z-index:70;width:288px;background:#fff;border:1px solid var(--line);border-radius:14px;box-shadow:0 14px 36px rgba(20,30,60,.20);padding:13px 14px}
  #wbaugpop.show{display:block}
  #wbaugpop .wbaugh{font-weight:750;font-size:13px;margin-bottom:9px;color:#11151f}
  #wbaugpop .wbaugrow{display:flex;align-items:center;gap:9px;font-size:12.5px;color:#46506a;margin-bottom:6px}
  #wbaugpop .wbaugrow input[type=number]{border:1px solid var(--line);border-radius:8px;padding:5px 8px;font:inherit;font-size:12.5px}
  #wbaugpop .wbaugauto{display:flex;align-items:center;gap:5px;cursor:pointer}
  .wbaugbtn{display:block;width:100%;text-align:left;border:1px solid var(--line);background:#fff;border-radius:10px;padding:9px 11px;cursor:pointer;font-size:12.5px;color:#1b2233;margin-top:9px}
  .wbaugbtn:hover{border-color:var(--accent2);background:#f6f9ff} .wbaugbtn:disabled{opacity:.5;cursor:default}
  .wbaugbtn b{color:var(--accent)}
  .wbaugnote{font-size:11px;color:#9aa3b5;margin:3px 2px 0;line-height:1.45}
  .wbaugstat{font-size:12px;color:#46506a;margin-top:11px;min-height:14px;line-height:1.45}
  #wbbody{flex:1;display:flex;min-height:0}
  #wbside{width:248px;flex:none;border-right:1px solid var(--line);background:#fff;display:flex;flex-direction:column;overflow:auto}
  #wbpipe{padding:12px 14px;border-bottom:1px solid var(--line)}
  #wbpipe h4,#wbtabs h4{margin:0 0 8px;font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:#9aa3b5}
  .wbstage{display:flex;align-items:center;gap:8px;padding:5px 0;font-size:13px;color:#46506a}
  .wbstage .ic{width:16px;height:16px;flex:none;display:flex;align-items:center;justify-content:center}
  .wbstage .sp2{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .wbstage .ms{color:#9aa3b5;font-size:11px}
  .wbstage.run .ic{color:var(--accent)} .wbstage.ok .ic{color:#1f9d6b} .wbstage.run .lbl{color:#1b2233}
  .wbspin{width:13px;height:13px;border:2px solid #cfd8ea;border-top-color:var(--accent);border-radius:50%;animation:wbsp .7s linear infinite}
  @keyframes wbsp{to{transform:rotate(360deg)}}
  #wbtabs{padding:12px 10px}
  .wbtab{display:flex;align-items:center;gap:9px;padding:10px 12px;border-radius:11px;cursor:pointer;color:#46506a;font-weight:600;font-size:13.5px;transition:.12s}
  .wbtab:hover{background:#eef3ff} .wbtab.on{background:linear-gradient(135deg,#e9f0ff,#efe9ff);color:var(--accent);box-shadow:inset 0 0 0 1px #d8e3ff}
  .wbtab .cc{margin-left:auto;color:#9aa3b5;font-weight:700;font-size:11px}
  .wbtab.disabled{opacity:.45;pointer-events:none}
  .wbsec{padding:9px 12px 3px;color:#9aa3b5;font-weight:700;font-size:10.5px;letter-spacing:.06em;text-transform:uppercase;user-select:none;pointer-events:none}
  .wbinf{padding:4px 2px}
  .wbinfctl{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin-bottom:12px}
  .wbinfctl label{font-size:12px;color:#46506a;font-weight:600;display:flex;gap:6px;align-items:center}
  .wbinfctl select,.wbinfctl input{font-size:12.5px;padding:5px 8px;border:1px solid var(--line);border-radius:8px;background:#fff;color:#2b3242}
  .wbinfstatus{font-size:11px;color:#9aa3b5}
  .wbchips{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:12px;font-size:12px;color:#46506a;align-items:center}
  .wbchip{font-size:11.5px;padding:4px 9px;border:1px solid var(--line);border-radius:999px;background:#fff;color:#46506a;cursor:pointer;transition:.12s}
  .wbchip.on{background:linear-gradient(135deg,#e9f0ff,#efe9ff);color:var(--accent);border-color:#d8e3ff;font-weight:700}
  .wbinfchart{width:100%;height:300px;margin:6px 0}
  .wbinftab{width:100%;border-collapse:collapse;font-size:12px;margin:8px 0}
  .wbinftab th,.wbinftab td{text-align:left;padding:5px 8px;border-bottom:1px solid #eef1f7}
  .wbinftab th{color:#9aa3b5;font-weight:700}
  .wbwarn{font-size:12px;color:#b25b00;background:#fff7ec;border:1px solid #ffe2bd;border-radius:8px;padding:7px 10px;margin:8px 0}
  .wbinfinterp{font-size:12.5px;color:#2b3242;background:#f6f8fd;border-left:3px solid #3b6cf6;padding:8px 12px;border-radius:6px;margin-top:8px;line-height:1.5}
  .wbinflabel{font-size:11.5px;color:#6a7690;margin:-2px 0 6px}
  .wbinfmuted{font-size:11px;color:#9aa3b5;margin-top:4px}
  .wbtdot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:7px;vertical-align:middle}
  .wbimpov{position:fixed;inset:0;background:rgba(15,20,35,.55);display:none;align-items:center;justify-content:center;z-index:9999;padding:20px}
  .wbimpbox{background:#fff;border-radius:16px;max-width:520px;width:100%;max-height:88vh;overflow:auto;box-shadow:0 20px 60px rgba(20,30,60,.3)}
  .wbimphd{display:flex;align-items:center;justify-content:space-between;padding:16px 20px;border-bottom:1px solid var(--line);font-weight:700;font-size:16px}
  .wbimphd button{background:none;border:none;font-size:18px;cursor:pointer;color:#9aa3b5}
  .wbimpbd{padding:18px 20px}
  .wbimpp{font-size:13px;color:#5a6478;line-height:1.5;margin:0 0 14px}
  .wbimpf{display:flex;align-items:center;gap:10px;border:1.5px dashed var(--line);border-radius:10px;padding:14px;cursor:pointer;font-size:13px;color:#46506a}
  .wbimpor{text-align:center;font-size:11px;color:#9aa3b5;margin:12px 0}
  .wbimpbd textarea{width:100%;min-height:110px;border:1px solid var(--line);border-radius:10px;padding:10px;font-family:monospace;font-size:12px;resize:vertical;box-sizing:border-box}
  .wbimprow{display:flex;gap:10px;margin-top:12px}
  .wbimprow input{flex:1;border:1px solid var(--line);border-radius:10px;padding:9px 12px;font-size:13px}
  .wbimpgo{background:linear-gradient(135deg,#3b6cf6,#7a4dff);color:#fff;border:none;border-radius:10px;padding:9px 18px;font-weight:700;cursor:pointer;font-size:13px;white-space:nowrap}
  .wbimpstat{font-size:12px;color:#6a7690;margin-top:10px;min-height:16px}
  .wbimplist{margin-top:14px}
  .wbimplh{font-size:11px;color:#9aa3b5;text-transform:uppercase;letter-spacing:.05em;margin-bottom:6px}
  .wbimpitem{display:block;width:100%;text-align:left;background:#f6f8fd;border:1px solid var(--line);border-radius:8px;padding:8px 11px;margin-bottom:6px;cursor:pointer;font-size:13px;color:#2b3242}
  .wbimpitem small{color:#9aa3b5;margin-left:6px}
  #wbmain{flex:1;min-width:0;overflow:auto;padding:16px 18px;position:relative}
  .wbpane{display:none} .wbpane.on{display:block}
  /* overview stat cards */
  .wbcards{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:12px;margin-bottom:16px}
  .wbcard{background:#fff;border:1px solid var(--line);border-radius:16px;padding:15px 17px;box-shadow:0 1px 3px rgba(20,30,60,.04);transition:.15s}
  .wbcard:hover{box-shadow:0 6px 20px rgba(20,30,60,.08);transform:translateY(-1px)}
  .wbcard .v{font-size:27px;font-weight:800;color:#11151f;letter-spacing:-.02em} .wbcard .k{font-size:12px;color:#6b7686;text-transform:uppercase;letter-spacing:.04em;margin-top:3px}
  .wbtwo{display:grid;grid-template-columns:1fr 1fr;gap:14px}
  .wbbox{background:#fff;border:1px solid var(--line);border-radius:16px;padding:13px 15px;box-shadow:0 1px 3px rgba(20,30,60,.04)}
  .wbbox h5{margin:0 0 8px;font-size:12.5px;color:#46506a;text-transform:uppercase;letter-spacing:.04em}
  .wbrow{display:flex;align-items:center;gap:8px;padding:4px 0;font-size:13px}
  .wbrow .nm{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap} .wbrow .ct{color:#6b7686;font-weight:700}
  .wbbar{height:6px;border-radius:9px;background:linear-gradient(90deg,var(--accent),#7a4dff)}
  /* ===== Workbench redesign v1 — sleeker skin: sectioned tabs, calmer cards, cleaner states ===== */
  #wbside{width:242px}
  #wbtabs{padding:8px 10px 34px}
  .wbsec{padding:15px 12px 5px;font-size:10px;letter-spacing:.085em;color:#aeb5c4}
  .wbsec:first-child{padding-top:4px}
  .wbsec.wbsec-empty{display:none}
  .wbtab{padding:7px 11px;border-radius:9px;font-size:13px;font-weight:550;color:#4a5165;gap:9px}
  .wbtab:hover{background:#f2f5fb}
  .wbtab.on{background:#eef0fe;color:#463cd0;box-shadow:none;font-weight:650}
  .wbtab .cc{margin-left:auto;font-size:10.5px;font-weight:700;color:#aeb5c4}
  .wbtab.on .cc{color:#463cd0}
  .wbcard{border-radius:13px;padding:14px 16px;box-shadow:0 1px 2px rgba(24,34,64,.04),0 8px 22px -16px rgba(24,34,64,.16)}
  .wbcard:hover{box-shadow:0 1px 2px rgba(24,34,64,.05),0 14px 30px -18px rgba(24,34,64,.22);transform:none}
  .wbcard .v{font-size:25px;font-weight:750;font-variant-numeric:tabular-nums;color:#181c27}
  .wbcard .k{font-size:11px;color:#7b8496}
  .wbbox{border-radius:13px}
  .wbchip.on{background:#eef0fe;border-color:transparent;color:#463cd0;font-weight:650}
  .wbchip.on::before{content:"";display:inline-block;width:6px;height:6px;border-radius:50%;background:var(--accent);margin-right:6px;vertical-align:middle}
  .wbinfctl{gap:14px;background:#fff;border:1px solid var(--line);border-radius:12px;padding:11px 14px;box-shadow:0 1px 2px rgba(24,34,64,.04)}
  .wbinfctl select,.wbinfctl input{background:#f6f8fc;border-radius:9px;padding:6px 10px}
  .wbinfchart{border-radius:12px}
  .wbinfinterp{background:linear-gradient(180deg,#fbfaff,#f6f5ff);border:1px solid #e7e4fb;border-left:3px solid var(--accent);border-radius:11px;padding:11px 14px;font-size:13px;line-height:1.55}
  .wbwarn{border-radius:10px}
  .wbinftab th,.wbinftab td{padding:8px 12px}
  /* mockup parity: workbench-scoped indigo accent + icon-driven nav */
  #workbench{--accent:#4f46e5;--accent2:#7c3aed;--accent-soft:#eeecfe;--accent-ink:#463cd0;--sunken:#f6f8fc;--faint:#9aa2b4}
  .wbtab .tbico{width:15px;height:15px;flex:0 0 auto;opacity:.72;color:currentColor}
  .wbtab:hover .tbico{opacity:.9}
  .wbtab.on .tbico{opacity:1}
  .wbtab .lbl{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  /* ===== mockup parity: header · pane-head · chart cards · maximize ===== */
  #wbhead h3{font-size:15.5px;font-weight:680;letter-spacing:-.01em;display:flex;align-items:center;gap:11px}
  #wbhead h3::before{content:"";width:26px;height:26px;background:url(/brand/icon/neura-icon-light.svg) center/contain no-repeat;flex:0 0 auto}
  .wbsub{font-size:12px;color:var(--faint);font-weight:500}
  #wbsrc{background:var(--sunken);border:1px solid var(--line);border-radius:10px;padding:3px;gap:2px}
  #wbsrc .wbseg{border:0;background:transparent;color:var(--muted);font-weight:600;font-size:12.5px;padding:5px 11px;border-radius:7px;box-shadow:none}
  #wbsrc .wbseg.on{background:#fff;color:var(--accent-ink);box-shadow:0 1px 2px rgba(24,34,64,.1)}
  #wbhead .nbtn,#wbaug,#wbclose{border:1px solid var(--line);background:#fff;color:var(--muted);height:34px;border-radius:9px;font-weight:600;font-size:12.5px}
  #wbhead .nbtn:hover,#wbaug:hover{color:var(--ink);border-color:#d7dbe6}
  #wbmain{padding:22px 24px 60px}
  #wbpanehead{align-items:flex-start;gap:14px}
  .wbph-title{font-size:19px;font-weight:680;letter-spacing:-.015em}
  .wbph-help{color:var(--muted);font-size:13px;max-width:66ch}
  #wbinterp{border:1px solid var(--accent-soft);background:var(--accent-soft);color:var(--accent-ink);border-radius:9px;font-weight:650}
  .wbinfchart{background:#fff;border:1px solid var(--line);border-radius:12px;box-shadow:0 1px 2px rgba(24,34,64,.04);position:relative}
  .wbinftab{background:#fff;border:1px solid var(--line);border-radius:12px;overflow:hidden}
  .wbinfinterp::before{content:"✦";color:var(--accent);font-weight:800;margin-right:9px;flex:0 0 auto}
  .wbbox,.wbchart{border-radius:13px;position:relative}
  .wbtwoc{display:grid;grid-template-columns:1.15fr .85fr;gap:16px}
  /* per-chart maximize */
  .wbmaxbtn{position:absolute;top:8px;right:8px;z-index:6;width:26px;height:26px;border-radius:8px;border:1px solid var(--line);background:rgba(255,255,255,.92);color:#636b7e;cursor:pointer;display:none;align-items:center;justify-content:center;box-shadow:0 1px 3px rgba(20,30,60,.12)}
  .wbmaxbtn:hover{color:var(--accent);border-color:var(--accent-soft)}
  .wbhaschart:hover>.wbmaxbtn{display:flex}
  .wbchartmaxov{position:fixed;inset:0;background:rgba(15,20,35,.62);z-index:100000;display:none;align-items:center;justify-content:center;padding:30px}
  #wbchartmaxbody{background:#fff;border-radius:16px;width:100%;height:100%;max-width:1500px;padding:22px;box-shadow:0 24px 70px rgba(0,0,0,.45)}
  .wbmaxclose{position:absolute;top:18px;right:24px;width:38px;height:38px;border-radius:10px;border:1px solid rgba(255,255,255,.25);background:rgba(255,255,255,.14);color:#fff;font-size:17px;cursor:pointer}
  /* table */
  .wbtablewrap{overflow:auto;background:#fff;border:1px solid var(--line);border-radius:12px}
  /* dual-mode tick column — the explicit picker for ⇄ Move */
  table.wbtbl .ckcol{width:32px;min-width:32px;text-align:center}
  table.wbtbl .ckcol input{cursor:pointer;width:15px;height:15px;accent-color:var(--accent)}
  table.wbtbl{border-collapse:collapse;width:100%;font-size:13.5px}
  table.wbtbl th,table.wbtbl td{padding:9px 12px;border-bottom:1px solid #eef1f7;text-align:left;white-space:nowrap;max-width:280px;overflow:hidden;text-overflow:ellipsis}
  table.wbtbl th{position:sticky;top:0;background:#f7f9fd;cursor:pointer;font-weight:700;color:#46506a;z-index:1}
  table.wbtbl th:hover{color:var(--accent)} table.wbtbl tr:hover td{background:#f6f9ff}
  table.wbtbl td.num{text-align:right;font-variant-numeric:tabular-nums}
  table.wbtbl td.ents{white-space:normal;overflow:visible;text-overflow:clip;max-width:420px;min-width:180px;line-height:1.5;color:#46506a}
  /* charts */
  :root{--wb-chart-h:calc(100dvh - 250px)}
  .wbgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:14px}
  .wbchart{background:#fff;border:1px solid var(--line);border-radius:16px;padding:11px;box-shadow:0 1px 3px rgba(20,30,60,.04)}
  .wbchart h5{margin:2px 4px 7px;font-size:13px;color:#3a4256;font-weight:700}
  .wbchart .ec{width:100%;height:260px}
  #wbmapchart{width:100%;height:var(--wb-chart-h);min-height:300px;background:#fff;border:1px solid var(--line);border-radius:14px}
  .wbmapnote{font-size:12.5px;color:#57627a;margin:6px 2px;line-height:1.55}
  .wbmapctl{display:flex;align-items:center;gap:8px;margin-bottom:9px;font-size:13px;color:#57627a;flex-wrap:wrap}
  .wbseg{display:inline-flex;align-items:center;justify-content:center;gap:6px;padding:6px 13px;border:1px solid var(--line);background:#fff;border-radius:999px;cursor:pointer;font-size:12.5px;color:#46506a;font-weight:600;transition:.12s}
  .wbseg svg{flex:none}
  .wbseg.on{background:#e9f0ff;border-color:var(--accent2);color:var(--accent);font-weight:650}
  .wbmaptoolbar{display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin:0 0 8px}
  #wbsrc{margin:0}   /* the source toggle lives inline in the header, no bottom margin */
  #wbclsizechart,#wbgcsizechart{width:100%;height:340px;background:#fff;border:1px solid var(--line);border-radius:14px}
  #wbrelchart,#wbdistchart,#wbcorrchart,#wbdendrochart,#wbboxchart,#wbpivotchart,#wbradvizchart,#wbmosaicchart,
  #wbscatterchart,#wbsilchart,#wbviochart,#wbsievechart,#wbfrchart,#wbsomchart,#wbcachart{width:100%;height:var(--wb-chart-h);min-height:320px;background:#fff;border:1px solid var(--line);border-radius:14px}
  .wbstat{display:inline-flex;flex-direction:column;background:#fff;border:1px solid var(--line);border-radius:12px;padding:10px 16px;margin:0 12px 12px 0}
  .wbstat .v{font-size:22px;font-weight:800} .wbstat .k{font-size:11.5px;color:#6b7686;text-transform:uppercase}
  .wbseg.disabled{opacity:.4;pointer-events:none}
  .wbmapsel{margin-left:auto;font-size:13px;color:#46506a}
  .wbmapsel a{color:var(--accent);cursor:pointer;margin-left:8px;font-weight:650}
  .wbgran{display:flex;align-items:center;gap:8px;margin:0 0 12px;font-size:13px;color:#57627a;flex-wrap:wrap}
  .wbgbtn{border:1px solid var(--line);background:#fff;border-radius:999px;padding:4px 11px;font-size:12px;font-weight:600;color:#3b5bdb;cursor:pointer;transition:.15s}
  .wbgbtn:hover:not([disabled]){background:#eef3ff;border-color:#c7d6ff}
  .wbgbtn[disabled]{opacity:.4;cursor:default}
  .wbgn{font-weight:700;color:#1b2233}
  .wbgspin{color:#e08127;font-weight:800;animation:cgrowpulse 1s ease-in-out infinite}
  .wbtopic{background:#fff;border:1px solid var(--line);border-radius:12px;padding:11px 14px;margin-bottom:10px}
  .wbtopic .th{font-weight:700;margin-bottom:6px} .wbtopic .tc{color:#9aa3b5;font-weight:700;float:right}
  .wbtopic .tchip{display:inline-block;background:#eef3ff;color:#3b5bdb;border-radius:999px;padding:2px 9px;margin:2px 4px 2px 0;font-size:11.5px}
  .wbfilterbar{display:flex;align-items:center;gap:10px;margin-bottom:10px;font-size:12.5px;color:#46506a}
  .wbfilterbar button{padding:4px 10px;border:1px solid var(--line);border-radius:999px;background:#fff;cursor:pointer}
  /* Insights (AI) report */
  .wbinsbar{display:flex;gap:8px;align-items:center;margin-bottom:10px;flex-wrap:wrap}
  .wbinsbar input{flex:1;min-width:200px;border:1px solid var(--line);border-radius:10px;padding:9px 13px;font:inherit;font-size:13px;outline:0}
  .wbinsbar input:focus{border-color:var(--accent2);box-shadow:0 0 0 3px rgba(59,108,246,.12)}
  .wbinsbar .nbtn.primary{background:var(--accent);color:#fff;border-color:var(--accent)} .wbinsbar .nbtn.primary:hover{background:#2f56b0}
  .wbinspipe{font-size:12px;color:#6b7686;margin-bottom:10px;min-height:16px}
  .wbinspipe:empty{display:none;min-height:0;margin:0}
  .wbinsreport{background:#fff;border:1px solid var(--line);border-radius:14px;padding:18px 22px;line-height:1.62;font-size:14px;max-width:880px;color:#1b2233}
  /* an empty report/answer box is just a hollow outline — collapse it until there's actual content */
  .wbinsreport:empty{display:none}
  .wbinsreport h2{font-size:16px;margin:18px 0 8px;color:#11151f} .wbinsreport h2:first-child{margin-top:0}
  .wbinsreport h3{font-size:14px;margin:12px 0 6px} .wbinsreport ul,.wbinsreport ol{margin:6px 0;padding-left:20px}
  .wbinsreport li{margin:3px 0} .wbinsreport p{margin:7px 0} .wbinsreport strong{color:#11151f}
  .wbempty{color:#6b7686;font-size:13px;padding:20px;line-height:1.55}
  /* ===== LLM research layer: per-widget Interpret + AI Research tab ===== */
  #wbinterp{width:auto;padding:0 11px;white-space:nowrap;font-weight:650;color:var(--accent)}
  #wbinterp:hover{background:var(--accent);color:#fff;border-color:var(--accent)}
  .wbinterpbox{background:#fff;border:1px solid var(--accent2);border-radius:12px;margin:0 0 14px;
    box-shadow:0 6px 22px rgba(59,108,246,.10);max-width:880px}
  .wbinterphd{display:flex;align-items:center;justify-content:space-between;padding:8px 14px;border-bottom:1px solid var(--line);
    font-size:12.5px;font-weight:700;color:var(--accent)}
  .wbinterphd button{border:0;background:0;cursor:pointer;color:#9aa3b5;font-size:14px}
  .wbinterpbody{padding:12px 16px;font-size:13.5px;line-height:1.6;color:#1b2233}
  /* interpret follow-up chat + free Adjust bar */
  .wbinterpturn{padding:2px 0}
  .wbinterp-u{margin:10px 0 4px;padding:8px 12px;border-radius:12px;background:#eef3ff;color:#1b2233;font-weight:600;font-size:13px}
  .wbinterp-sys{margin:8px 0;padding:7px 11px;border-radius:10px;background:#effaf3;color:#166b45;font-size:12.5px;font-weight:600}
  .wbinterprow{display:flex;gap:8px;padding:10px 14px;border-top:1px solid var(--line);background:#fbfcff}
  .wbinterprow input{flex:1;min-width:0;border:1px solid var(--line);border-radius:999px;padding:9px 15px;font:inherit;font-size:13px;outline:0}
  .wbinterprow input:focus{border-color:var(--accent2)}
  .wbinterprow button{width:36px;height:36px;border-radius:50%;border:0;background:linear-gradient(135deg,var(--accent),#7a4dff);color:#fff;font-size:15px;cursor:pointer;flex:none}
  #wbadjbar{display:flex;align-items:center;gap:8px;margin:0 0 12px;padding:8px 12px;background:#fff;border:1px solid var(--line);border-radius:12px;max-width:640px}
  #wbadjbar .adjic{color:#6b7686}
  #wbadjbar input{flex:1;min-width:0;border:0;outline:0;font:inherit;font-size:13px;color:#1b2233;background:transparent}
  #wbadjbar button{border:1px solid var(--accent2);background:#eef3ff;color:var(--accent);border-radius:999px;padding:6px 14px;font-size:12.5px;font-weight:700;cursor:pointer}
  #wbadjbar button:hover{background:var(--accent);color:#fff}
  /* secondary "interpret just the lassoed points" box, inside a selection panel */
  .wbselxai{color:var(--accent)!important;font-weight:700}
  .wbselinterp{display:none;margin:10px 2px 2px;background:linear-gradient(180deg,#f7f9ff,#eef3ff);
    border:1px solid var(--accent2);border-radius:12px;overflow:hidden}
  .wbselinterphd{padding:7px 12px;border-bottom:1px solid rgba(59,108,246,.18);font-size:12px;font-weight:700;color:var(--accent)}
  .wbselinterpbody{padding:10px 13px;font-size:13px;line-height:1.58;color:#1b2233}
  /* always-on AI "informer" — hover a scatter/map point for a live LLM note (paid) */
  #wbinformer.on{background:var(--accent);color:#fff;border-color:var(--accent)}
  .wbinformerbox{position:fixed;right:20px;bottom:20px;z-index:95;width:300px;max-width:calc(100vw - 40px);
    background:rgba(255,255,255,.97);backdrop-filter:blur(10px);border:1px solid var(--accent2);border-radius:14px;
    box-shadow:0 14px 40px rgba(20,30,60,.20);overflow:hidden;pointer-events:none}
  .wbinfhd{padding:8px 12px;border-bottom:1px solid var(--line);font-size:12px;font-weight:700;color:var(--accent)}
  .wbinfbody{padding:10px 13px;font-size:12.5px;line-height:1.55;color:#1b2233;max-height:200px;overflow:auto}
  .wbailead{font-size:13px;color:#46506a;line-height:1.55;max-width:860px;margin-bottom:14px}
  .wbaipaid{color:#8a5a00;font-weight:600}
  .wbaigrid{display:grid;grid-template-columns:1fr 1fr;gap:16px;max-width:1100px}
  @media(max-width:900px){ .wbaigrid{grid-template-columns:1fr} }
  .wbaibox{background:#fff;border:1px solid var(--line);border-radius:14px;padding:14px 16px}
  .wbaibox h5{margin:0 0 4px;font-size:13.5px;color:#11151f}
  .wbaisub{font-size:12px;color:#6b7686;line-height:1.5;margin-bottom:10px}
  .wbaidr{display:inline-flex;align-items:center;gap:6px;margin-top:8px;font-size:12px;color:#6b7686;cursor:pointer;user-select:none}
  .wbaidr input{accent-color:#e08127;cursor:pointer}
  .wbairow{display:flex;gap:8px;align-items:center;margin-bottom:10px}
  .wbairow input{flex:1;min-width:0;border:1px solid var(--line);border-radius:10px;padding:9px 13px;font:inherit;font-size:13px;outline:0}
  .wbairow input:focus{border-color:var(--accent2);box-shadow:0 0 0 3px rgba(59,108,246,.12)}
  .wbairow .nbtn.primary{background:var(--accent);color:#fff;border-color:var(--accent);white-space:nowrap} .wbairow .nbtn.primary:hover{background:#2f56b0}
  .wbdercols{display:flex;flex-direction:column;gap:8px}
  .wbdercol{border:1px solid var(--line);border-radius:10px;padding:9px 12px;font-size:12.5px}
  .wbdercol .nm{font-weight:700;color:#11151f} .wbdercol .ds{color:#6b7686;margin:2px 0 5px}
  .wbdercol .vals{display:flex;flex-wrap:wrap;gap:5px}
  .wbdercol .vals span{background:#eef2fb;color:#3a4a73;border-radius:20px;padding:2px 9px;font-size:11px}
  .wbaigate{background:#fff;border:1px dashed var(--accent2);border-radius:14px;padding:22px;text-align:center;color:#46506a;font-size:13px;max-width:560px;margin:8px auto}
  .wbaigate b{color:#11151f}
  /* sticky per-widget help header (shared by every widget; key for free/anon self-serve) */
  #wbpanehead{position:sticky;top:-16px;margin:-16px -18px 12px;padding:10px 18px;background:rgba(247,249,253,.96);
    backdrop-filter:blur(6px);border-bottom:1px solid var(--line);z-index:3}
  #wbpanehead .wbph-title{font-size:13.5px;font-weight:750;color:#11151f}
  #wbpanehead .wbph-help{font-size:12.5px;color:#4c576e;margin-top:3px;line-height:1.55;max-width:900px}
  /* inline similarity / z-score bars (Neighbors, Outliers) */
  .wbsimwrap{display:flex;align-items:center;gap:8px;justify-content:flex-end}
  .wbsimbar{width:64px;height:6px;border-radius:6px;background:#eef1f7;overflow:hidden;flex:none}
  .wbsimbar span{display:block;height:100%;background:#3b6cf6;border-radius:6px}
  /* word cloud */
  .wbcloud{background:#fff;border:1px solid var(--line);border-radius:14px;padding:22px 26px;line-height:1.7;text-align:center}
  .wbcloud span{display:inline-block;margin:4px 9px;font-weight:700;vertical-align:middle;cursor:default}
  .wbcloud span.click{cursor:pointer} .wbcloud span.click:hover{text-decoration:underline}
  /* full-screen toggle for any widget pane */
  #wbpanehead{display:flex;align-items:flex-start;gap:10px}
  #wbpanehead .wbph-main{flex:1;min-width:0}
  .wbfsbtn{flex:none;display:inline-flex;align-items:center;justify-content:center;gap:5px;border:1px solid var(--line);background:#fff;color:#46506a;border-radius:8px;width:32px;height:28px;cursor:pointer;font-size:14px}
  .wbfsbtn:hover{color:var(--accent);border-color:var(--accent2)}
  #wbmain.wb-fs{position:fixed;inset:0;z-index:90;background:#f4f7fc;padding:18px 22px}
  #wbmain.wb-fs #wbpanehead{top:-18px;margin:-18px -22px 12px}
  /* full-content table cell (click to expand) */
  table.wbtbl td.contentcell{white-space:normal;min-width:380px;max-width:640px;overflow:visible;text-overflow:clip;line-height:1.5;color:#46506a}
  .wbexpand{color:var(--accent);cursor:pointer;font-weight:650;margin-left:5px;white-space:nowrap}
  .wbcontent-full{display:block;white-space:normal;line-height:1.55;max-height:280px;overflow:auto;margin-top:2px}
  /* referenced-nodes drill-down list (word cloud / sentiment / selection panel) */
  .wbreflist{margin-top:14px;background:#fff;border:1px solid var(--line);border-radius:14px;overflow:hidden}
  .wbrefhead{display:flex;align-items:center;gap:10px;padding:10px 12px;border-bottom:1px solid var(--line);font-size:12.5px;color:#46506a;background:#fafbfe}
  .wbrefhead b{color:#11151f} .wbrefhead a{color:var(--accent);cursor:pointer;margin-left:auto;font-weight:650}
  .wbrefitem{padding:9px 12px;border-bottom:1px solid #eef1f7;cursor:pointer}
  .wbrefitem:last-child{border-bottom:none} .wbrefitem:hover{background:#f6f9ff}
  .wbrefitem .rl{font-weight:700;color:#11151f;font-size:12.5px}
  .wbrefitem .rs{color:#46506a;font-size:12px;margin-top:2px;line-height:1.5}
  .wbrefitem .rs mark{background:#fff3bf;padding:0 1px;border-radius:2px}
  /* inline map/scatter selection panel — analyze the lasso'd nodes WITHOUT leaving the chart */
  .wbselpanel{margin-top:12px;background:#fff;border:1px solid var(--line);border-radius:14px;overflow:hidden}
  .wbselpanel.wbselflash{animation:wbselflash 1.4s ease-out}
  @keyframes wbselflash{0%{box-shadow:0 0 0 3px rgba(224,129,39,.55)}100%{box-shadow:0 0 0 3px rgba(224,129,39,0)}}
  /* keep the view-tabs visible while the (scrollable) selection body scrolls under the tall map */
  .wbseltabs{display:flex;gap:5px;flex-wrap:wrap;padding:8px 10px;border-bottom:1px solid var(--line);background:#fafbfe;align-items:center;position:sticky;top:0;z-index:2}
  .wbseltabs .sphead{font-size:12px;color:#46506a;font-weight:650;margin-right:4px}
  .wbseltabs .sp{flex:1}
  .wbseltab{padding:5px 11px;border:1px solid var(--line);border-radius:999px;background:#fff;cursor:pointer;font-size:12px;color:#46506a}
  .wbseltab.on{background:#e9f0ff;border-color:var(--accent2);color:var(--accent);font-weight:650}
  .wbseltabs a.selx{color:var(--accent);cursor:pointer;font-weight:650;font-size:12px}
  .wbselbody{padding:10px 12px;max-height:46vh;overflow:auto}
  .wbselbody .wbcloud{padding:14px 16px} .wbselbody .wbcloud span{margin:3px 7px}
  @media (max-width:767px){
    #wbhead{padding:10px 12px;gap:8px;flex-wrap:wrap;row-gap:8px} #wbhead h3{font-size:14px}
    #wbhead .sp{display:none}
    #wbhead h3,#wbcount{order:1} #wbclose{order:2;margin-left:auto}
    #wbaugwrap{order:4} #wbinformer{order:5} #wbpng{order:6} #wbcsv{order:7}
    #wbaug,#wbinformer,#wbpng,#wbcsv{font-size:11.5px;padding:6px 9px}
    #wbaugpop{position:fixed;left:12px;right:12px;bottom:12px;top:auto;width:auto;max-height:70vh;overflow:auto;z-index:80}
    #wbbody{flex-direction:column}
    #wbside{width:auto;flex:none;border-right:none;border-bottom:1px solid var(--line);overflow:visible;display:flex;flex-direction:column}
    #wbpipe{padding:8px 12px} #wbpipe h4{cursor:pointer;display:flex;align-items:center;gap:6px}
    #wbpipe h4:after{content:'▾';margin-left:auto;font-size:10px} #wbpipe.collapsed h4:after{content:'▸'}
    #wbpipe.collapsed #wbstages{display:none}
    #wbtabs{padding:7px 8px;display:flex;gap:7px;overflow-x:auto;-webkit-overflow-scrolling:touch;scroll-snap-type:x proximity}
    #wbtabs h4{display:none}
    .wbtab{flex:0 0 auto;scroll-snap-align:start;padding:9px 14px;min-height:40px;border:1px solid var(--line);border-radius:999px}
    .wbtab span.lbl{display:inline} .wbtab .cc{margin-left:6px}
    /* Sleek compact widget header on phones: one tidy row — title ellipsized, help clamped to two
       lines (tap it to expand), slim 28px buttons, and ✦ Interpret collapses to its icon so the
       buttons stop eating the title's space. */
    #wbmain{padding:14px 12px 22px} #wbpanehead{top:-14px;margin:-14px -12px 10px;padding:8px 10px;align-items:center;gap:6px}
    #wbpanehead .wbph-title{font-size:13.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
    #wbpanehead .wbph-help{font-size:12px;line-height:1.5;color:#5d6880;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
    #wbpanehead .wbph-help.open{display:block;-webkit-line-clamp:unset;max-height:none}
    #wbpanehead .wbfsbtn{width:28px;height:28px;font-size:13px;border-radius:8px}
    #wbpanehead #wbinterp{width:28px;padding:0;font-size:0}
    #wbpanehead #wbinterp::before{content:"✦";font-size:14px}
    /* AI Research pane: stack each tool card's input above a full-width button (the side-by-side
       row squeezed the input to a sliver next to "✦ Ask" / "✦ Code columns" on phones). */
    .wbaigrid{grid-template-columns:1fr;gap:12px}
    .wbaibox{padding:12px 12px 14px}
    .wbailead{font-size:12.5px;line-height:1.5;margin-bottom:10px}
    .wbairow{flex-wrap:wrap;gap:8px}
    .wbairow input{flex:1 1 100%}
    .wbairow .nbtn.primary{flex:1 1 auto;text-align:center;padding:9px 12px}
    #wbsrc{order:3;width:100%} #wbsrc .wbseg{flex:1;text-align:center;padding:8px 10px;font-size:12.5px}
    .wbsrcnote{font-size:12.5px;line-height:1.6;padding:9px 12px}
    .wbmapnote{font-size:12.5px;line-height:1.6}
    .wbdualbar{padding:8px 12px} .wbdualbar .wbseg{padding:8px 12px}
    .wbgrid,.wbtwo{grid-template-columns:1fr}
    :root{--wb-chart-h:calc(100svh - 210px)} .wbchart .ec{height:300px}
    .wbcards{grid-template-columns:repeat(auto-fill,minmax(130px,1fr));gap:10px}
    .wbcard{border-radius:14px;padding:13px 14px} .wbcard .v{font-size:24px}
    .wbfilterbar{flex-wrap:wrap;font-size:13px}
    .wbtab{font-size:13.5px}
    table.wbtbl{font-size:13.5px} table.wbtbl th,table.wbtbl td{padding:10px 12px}
    .wbrow{font-size:13.5px;padding:5px 0}
    .wbstage{font-size:13px}
    .wbseg{padding:8px 14px;font-size:13px}
    .wbselbody{max-height:52vh}
    .wbseltabs{gap:6px} .wbseltab{padding:7px 12px;font-size:12.5px}
    #wbrestore{bottom:calc(14px + var(--sab,0px));padding:11px 20px;font-size:14px}
    /* keep the minimized-panel pill clear of the bottom search bar on phones */
    /* green minimized-search chip sits at the very bottom, aligned with the search bar */
    #panrestore{bottom:calc(10px + var(--sab,0px));padding:10px 16px;font-size:13px}
    /* banner clears the bottom search bar too, and narrows on phones */
    #adbanner{bottom:calc(118px + var(--sab,0px));max-width:min(300px,calc(100vw - 28px))}
  }
</style></head>
<body>
  <header id="topbar">
    <div id="brand"><img id="brandlogo" src="/brand/icon/neura-icon-light.svg" alt=""><span>Neura <small>Search Brain · knowledge graph</small></span></div>
    <div id="topright">
      <button id="databtn" class="nbtn" title="Analyze your own data — upload a CSV and run the workbench (clusters, regression, significance, forecast, A/B) over your rows" onclick="openDataImport()"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/></svg><span>Data</span></button>
      <button id="authbtn" title="Sign in" aria-label="Account"><span id="authava" class="ava"></span></button>
      <button id="menubtn" title="Menu" aria-label="Menu">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round"><path d="M3 6h18M3 12h18M3 18h18"/></svg>
      </button>
    </div>
  </header>
  <!-- mobile: selection actions tucked under the nav button, shown only when node(s) selected -->
  <div id="selmobile">
    <button id="selanalyzeM" title="Analyze selection" aria-label="Analyze selection">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 3 21 12 12 21 3 12"/></svg>
    </button>
    <button id="selcompareM" title="Compare selection" aria-label="Compare selection" style="display:none">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M7 7h11l-3-3M18 17H7l3 3"/></svg>
    </button>
    <button id="selfocusM" title="Focus selection" aria-label="Focus selection">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M1 12s4-7 11-7 11 7 11 7-4 7-11 7S1 12 1 12z"/><circle cx="12" cy="12" r="3"/></svg>
    </button>
    <button id="selcollectM" title="Add to research collection" aria-label="Add to collection">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 7a2 2 0 0 1 2-2h3l2 2h7a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><line x1="12" y1="11" x2="12" y2="16"/><line x1="9.5" y1="13.5" x2="14.5" y2="13.5"/></svg>
    </button>
    <button id="selworkbenchM" title="Analysis Workbench" aria-label="Analysis Workbench">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"/><rect x="7" y="11" width="3" height="6"/><rect x="12" y="7" width="3" height="10"/><rect x="17" y="13" width="3" height="4"/></svg>
    </button>
  </div>
  <div id="legend"></div>
  <div id="clusters"></div>
  <div id="filters">
    <h4>Filters</h4>
    <div class="fsec">Origin</div>
    <label class="fck"><input type="checkbox" class="forigin" value="system"> System</label>
    <label class="fck"><input type="checkbox" class="forigin" value="scholarly"> Scholarly</label>
    <label class="fck"><input type="checkbox" class="forigin" value="user_accredited"> Accredited users</label>
    <label class="fck"><input type="checkbox" class="forigin" value="user_public"> Public users</label>
    <label class="fck"><input type="checkbox" class="forigin" value="company"> Company</label>
    <div class="fsec">Authority &amp; quality</div>
    <select id="fminauth"><option value="">Any authority</option><option value="2">Min: system/company</option><option value="3">Min: scholarly/accredited</option></select>
    <label class="fck"><input type="checkbox" id="fcanon"> Canonical only</label>
    <label class="fck"><input type="checkbox" id="fendorsed"> Endorsed only</label>
    <label class="fck"><input type="checkbox" id="fflag"> Exclude flagged</label>
    <div class="fsec">Freshness</div>
    <select id="ffresh"><option value="">Any time</option><option value="30">Verified ≤ 30 days</option><option value="90">Verified ≤ 90 days</option><option value="365">Verified ≤ 1 year</option></select>
    <div class="fsec">Natural-language filter</div>
    <input type="text" id="fnl" placeholder="e.g. verified professors, last year">
    <div class="frow"><button class="nbtn primary" id="fapply">Apply</button><button class="nbtn" id="fclear">Clear</button></div>
  </div>
  <div id="saved"></div>
  <div id="mysaved"></div>
  <div id="history"></div>
  <div id="collection"></div>
  <div id="minimized"></div>
  <div id="cy"></div>
  <!-- Search-first landing: animated knowledge-graph backdrop + messaging over an empty canvas.
       The search bar (#search) stays in its usual place. Fades out on the first search. -->
  <div id="landing">
    <canvas id="lcanvas"></canvas>
    <div class="lwrap">
      <img class="llogo" src="/brand/icon/neura-icon-light.svg" alt="Neura">
      <div class="ltitle">Ask a living brain.</div>
      <div class="lsub">Connected knowledge, alive and growing.</div>
    </div>
  </div>
  <div id="panel"></div>
  <!-- Analysis Workbench overlay (Phase 2): live pipeline + Overview / Table / Distributions / Map -->
  <div id="workbench">
    <div id="wbhead">
      <h3>Analysis Workbench</h3><span class="wbsub" id="wbcount"></span>
      <div id="wbsrc" class="wbmaptoolbar" title="Analyse the node summaries, or the FULL raw source pages/materials behind each node (like Orange over scholarly articles)">
        <button type="button" class="wbseg on" data-src="nodes"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/></svg><span>Nodes</span></button>
        <button type="button" class="wbseg" data-src="full"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg><span>Full pages</span></button>
      </div>
      <span class="sp"></span>
      <div id="wbaugwrap">
        <button id="wbaug" class="nbtn" title="Bring more nodes into this analysis">✦ Add nodes ▾</button>
        <div id="wbaugpop">
          <div class="wbaugh">Add nodes to the analysis</div>
          <div class="wbaugrow"><span>How many?</span>
            <input id="wbaugn" type="number" min="1" max="200" value="20" style="width:64px">
            <label class="wbaugauto"><input type="checkbox" id="wbaugauto"> Auto</label>
          </div>
          <button id="wbaugrel" class="wbaugbtn"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/></svg> Gather related <b>existing</b> nodes</button>
          <div class="wbaugnote">Pulls the brain’s most-similar existing nodes into the analysis.</div>
          <button id="wbauggrow" class="wbaugbtn"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M7 20h10"/><path d="M10 20c5.5-2.5.8-6.4 3-10"/><path d="M9.5 9.4c1.1.8 1.8 2.2 2.3 3.7-2 .4-3.5.4-4.8-.3-1.2-.6-2.3-1.9-3-4.2 2.8-.5 4.4 0 5.5.8z"/><path d="M14.1 6a7 7 0 0 0-1.1 4c1.9-.1 3.3-.6 4.3-1.4 1-1 1.6-2.3 1.7-4.6-2.7.1-4 1-4.9 2z"/></svg> Web-grow <b>new</b> nodes</button>
          <div class="wbaugnote">Searches the web on this selection’s theme, creates nodes, adds them.</div>
          <div id="wbaugstat" class="wbaugstat"></div>
        </div>
      </div>
      <button id="wbinformer" class="nbtn" title="AI Informer — hover any point on a scatter/embedding map for a live note, or lasso/box-select a group and it explains, analyses and evaluates that selection (paid)">✦ Informer</button>
      <button id="wbasdata" class="nbtn" title="Analyse this selection as DATA — profile, regression, significance, forecast and A/B over the node metadata (and full pages)"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14a8 3 0 0 0 16 0V5"/><path d="M4 12a8 3 0 0 0 16 0"/></svg><span>As data</span></button>
      <button id="wbpng" class="nbtn" title="Export the current chart as PNG"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg><span>PNG</span></button>
      <button id="wbcsv" class="nbtn" title="Export the data table as CSV"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg><span>CSV</span></button>
      <button id="wbclose" title="Close">✕</button>
    </div>
    <div id="wbdualbar" class="wbdualbar" style="display:none"></div>
    <div id="wbsrcnote" class="wbsrcnote" style="display:none"></div>
    <div id="wbbody">
      <div id="wbside">
        <div id="wbpipe"><h4>Pipeline</h4><div id="wbstages"></div></div>
        <div id="wbtabs">
          <div class="wbsec" data-sec="overview">Overview</div>
          <div class="wbtab disabled" data-tab="overview"><span class="lbl">Overview</span></div>
          <div class="wbtab disabled" data-tab="table"><span class="lbl">Data Table</span><span class="cc" id="wbtc"></span></div>
          <div class="wbtab disabled" data-tab="dist"><span class="lbl">Distributions</span></div>
          <div class="wbsec" data-sec="explore">Explore</div>
          <div class="wbtab disabled" data-tab="map"><span class="lbl">Embedding Map</span></div>
          <div class="wbtab disabled" data-tab="scatter"><span class="lbl">Scatter Plot</span></div>
          <div class="wbtab disabled" data-tab="clusters"><span class="lbl">Clusters</span></div>
          <div class="wbtab disabled" data-tab="silhouette"><span class="lbl">Silhouette</span></div>
          <div class="wbtab disabled" data-tab="dendro"><span class="lbl">Dendrogram</span></div>
          <div class="wbtab disabled" data-tab="distances"><span class="lbl">Distances</span></div>
          <div class="wbtab disabled" data-tab="outliers"><span class="lbl">Outliers</span></div>
          <div class="wbtab disabled" data-tab="neighbors"><span class="lbl">Neighbors</span></div>
          <div class="wbtab disabled" data-tab="som"><span class="lbl">SOM</span></div>
          <div class="wbtab disabled" data-tab="radviz"><span class="lbl">Radviz</span></div>
          <div class="wbsec" data-sec="text">Text</div>
          <div class="wbtab disabled" data-tab="keywords"><span class="lbl">Keywords</span></div>
          <div class="wbtab disabled" data-tab="wordcloud"><span class="lbl">Word Cloud</span></div>
          <div class="wbtab disabled" data-tab="topics"><span class="lbl">Topics</span></div>
          <div class="wbtab disabled" data-tab="sentiment"><span class="lbl">Sentiment</span></div>
          <div class="wbtab disabled" data-tab="concord"><span class="lbl">Concordance</span></div>
          <div class="wbsec" data-sec="relationships">Relationships</div>
          <div class="wbtab disabled" data-tab="rel"><span class="lbl">Relationships</span></div>
          <div class="wbtab disabled" data-tab="corr"><span class="lbl">Correlations</span></div>
          <div class="wbtab disabled" data-tab="corresp"><span class="lbl">Corr. Analysis</span></div>
          <div class="wbtab disabled" data-tab="pivot"><span class="lbl">Pivot</span></div>
          <div class="wbtab disabled" data-tab="mosaic"><span class="lbl">Mosaic</span></div>
          <div class="wbtab disabled" data-tab="sieve"><span class="lbl">Sieve</span></div>
          <div class="wbtab disabled" data-tab="venn"><span class="lbl">Venn</span></div>
          <div class="wbsec" data-sec="inference">Inference</div>
          <div class="wbtab disabled" data-tab="regression"><span class="lbl">Regression</span></div>
          <div class="wbtab disabled" data-tab="signif"><span class="lbl">Significance</span></div>
          <div class="wbtab disabled" data-tab="causal"><span class="lbl">Causal Effect</span></div>
          <div class="wbtab disabled" data-tab="forecast"><span class="lbl">Trend &amp; Forecast</span></div>
          <div class="wbtab disabled" data-tab="abtest"><span class="lbl">A/B Compare</span></div>
          <div class="wbtab disabled" data-tab="featrank"><span class="lbl">Feature Rank</span></div>
          <div class="wbtab disabled" data-tab="box"><span class="lbl">Box Plot</span></div>
          <div class="wbtab disabled" data-tab="violin"><span class="lbl">Violin</span></div>
          <div class="wbtab disabled" data-tab="predict"><span class="lbl">Predict / Tag</span></div>
          <div class="wbsec" data-sec="ai">AI · paid</div>
          <div class="wbtab disabled" data-tab="ai"><span class="lbl">✦ AI Research</span></div>
          <div class="wbtab disabled" data-tab="present"><span class="lbl">✦ Present</span></div>
          <div class="wbtab disabled" data-tab="insights"><span class="lbl">✦ Insights (AI)</span></div>
        </div>
      </div>
      <div id="wbmain">
        <div id="wbpanehead"><div class="wbph-main"><div class="wbph-title" id="wbphtitle"></div><div class="wbph-help" id="wbphhelp"></div></div><button id="wbinterp" class="wbfsbtn" title="✦ Interpret this widget with AI — then keep chatting about it (paid)" style="display:none">✦ Interpret</button><button id="wbfs" class="wbfsbtn" title="Full screen (Esc to exit)"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M8 3H5a2 2 0 0 0-2 2v3M16 3h3a2 2 0 0 1 2 2v3M21 16v3a2 2 0 0 1-2 2h-3M3 16v3a2 2 0 0 0 2 2h3"/></svg></button></div>
        <div id="wbadjbar" style="display:none"><span class="adjic">⚙</span><input id="wbadjq" autocomplete="off"><button id="wbadjgo">Apply</button></div>
        <div id="wbinterpbox" class="wbinterpbox" style="display:none"><div class="wbinterphd"><span id="wbinterptitle">✦ AI interpretation</span><button id="wbinterpx" title="Close">✕</button></div><div id="wbinterpbody" class="wbinterpbody"></div></div>
        <div class="wbpane" id="wb-overview"></div>
        <div class="wbpane" id="wb-table"></div>
        <div class="wbpane" id="wb-dist"></div>
        <div class="wbpane" id="wb-map">
          <div class="wbmapctl"><span>Colour by:</span>
            <button class="wbseg on" data-color="cluster">Graph cluster</button>
            <button class="wbseg disabled" data-color="km">K-means</button>
            <button class="wbseg disabled" data-color="comm">Communities</button>
            <button class="wbseg disabled" data-color="topic">Topics</button>
            <button class="wbseg disabled" data-color="dbscan">DBSCAN</button>
            <button class="wbseg disabled" data-color="gmm">GMM</button>
            <button class="wbseg disabled" data-color="sent">Sentiment</button>
            <span id="wbmapsel" class="wbmapsel"></span>
          </div>
          <div class="wbmapctl"><span>Projection:</span>
            <button class="wbseg on" data-proj="pca">PCA</button>
            <button class="wbseg disabled" data-proj="mds">MDS</button>
            <button class="wbseg disabled" data-proj="tsne">t-SNE</button>
            <button class="wbseg disabled" data-proj="isomap">Isomap</button>
            <button class="wbseg disabled" data-proj="lle">LLE</button>
            <button class="wbseg disabled" data-proj="spectral">Spectral</button>
            <button class="wbseg" id="wbmaptap" title="Tap dots to add them to the table filter (touch-friendly alternative to lasso)"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 11V6a2 2 0 0 1 4 0v5"/><path d="M13 11V4a2 2 0 0 1 4 0v9"/><path d="M17 11a2 2 0 0 1 4 0v3a7 7 0 0 1-7 7h-1a8 8 0 0 1-6-3l-3-4a2 2 0 0 1 3-2.5l1.6 1.4"/></svg><span>Tap-select</span></button>
          </div>
          <div id="wbmapchart"></div><div class="wbmapnote" id="wbmapnote"></div>
          <div id="wbmapselpanel"></div>
        </div>
        <div class="wbpane" id="wb-scatter"></div>
        <div class="wbpane" id="wb-clusters"></div>
        <div class="wbpane" id="wb-silhouette"></div>
        <div class="wbpane" id="wb-keywords"></div>
        <div class="wbpane" id="wb-wordcloud"></div>
        <div class="wbpane" id="wb-rel"></div>
        <div class="wbpane" id="wb-topics"></div>
        <div class="wbpane" id="wb-dendro"><div class="wbmaptoolbar"><button type="button" class="wbseg" id="wbdendrospread" title="Spread the tree so every leaf label has room">⤢ Spread</button></div><div id="wbdendrochart"></div><div class="wbmapnote" id="wbdendronote"></div></div>
        <div class="wbpane" id="wb-distances"><div id="wbdistchart"></div><div class="wbmapnote" id="wbdistnote"></div></div>
        <div class="wbpane" id="wb-corr"><div id="wbcorrchart"></div><div class="wbmapnote">Pearson correlation across numeric node features (−1…1).</div></div>
        <div class="wbpane" id="wb-box"></div>
        <div class="wbpane" id="wb-violin"></div>
        <div class="wbpane" id="wb-pivot"></div>
        <div class="wbpane" id="wb-mosaic"></div>
        <div class="wbpane" id="wb-sieve"></div>
        <div class="wbpane" id="wb-venn"></div>
        <div class="wbpane" id="wb-outliers"></div>
        <div class="wbpane" id="wb-neighbors"></div>
        <div class="wbpane" id="wb-featrank"><div id="wbfrchart"></div><div class="wbmapnote" id="wbfrnote"></div></div>
        <div class="wbpane" id="wb-som"><div id="wbsomchart"></div><div class="wbmapnote" id="wbsomnote"></div></div>
        <div class="wbpane" id="wb-corresp"><div id="wbcachart"></div><div class="wbmapnote">Correspondence analysis: domains and clusters that sit near each other co-occur more than chance.</div></div>
        <div class="wbpane" id="wb-sentiment"></div>
        <div class="wbpane" id="wb-radviz"><div id="wbradvizchart"></div><div class="wbmapnote">Radviz: feature anchors on a circle; each node is pulled toward anchors by its normalised feature values.</div></div>
        <div class="wbpane" id="wb-concord"></div>
        <div class="wbpane" id="wb-forecast"></div>
        <div class="wbpane" id="wb-regression"></div>
        <div class="wbpane" id="wb-signif"></div>
        <div class="wbpane" id="wb-causal"></div>
        <div class="wbpane" id="wb-abtest"></div>
        <div class="wbpane" id="wb-predict"></div>
        <div class="wbpane" id="wb-present"></div>
        <div class="wbpane" id="wb-insights">
          <div class="wbinsbar">
            <input id="wbinsfocus" placeholder="Optional focus (e.g. compliance risks, vendor comparison)…">
            <label id="wbinssrc" title="Read each node's COMPLETE referenced page (archived snapshot; deeper but slower) instead of just its summary" style="display:flex;align-items:center;gap:6px;font-size:12.5px;color:#46506a;white-space:nowrap;cursor:pointer"><input type="checkbox" id="wbinssrcck" style="margin:0"> Full referenced pages</label>
            <button id="wbinsgo" class="nbtn primary">✦ Generate report</button>
            <span id="wbinsexport" style="display:none">
              <button id="wbinsmd" class="nbtn"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg><span>.md</span></button>
              <button id="wbinscopy" class="nbtn">Copy</button>
              <button id="wbinsprint" class="nbtn">Print / PDF</button>
            </span>
          </div>
          <div id="wbinspipe" class="wbinspipe"></div>
          <div id="wbinsreport" class="wbinsreport"></div>
        </div>
        <div class="wbpane" id="wb-ai">
          <div class="wbailead">Put an LLM to work on this set — ask questions answered over the data with citations, or have it <b>code new columns</b> from the documents that re-enter the charts below. <span class="wbaipaid">Paid · uses LLM tokens.</span></div>
          <div class="wbaigrid">
            <div class="wbaibox">
              <h5>Ask the data</h5>
              <div class="wbaisub">A research question over all selected nodes. The AI picks which analyses answer it, runs them, reads the sources, and writes a cited answer.</div>
              <div class="wbairow"><input id="wbaskq" placeholder="e.g. Where do these sources disagree, and is it methodological?"><button id="wbaskgo" class="nbtn primary">✦ Ask</button></div>
              <label class="wbaidr" title="Also search the live web across targeted sub-questions and fold the fresh pages into the set before answering — for questions the selected nodes don't already cover."><input type="checkbox" id="wbaskdeep"> Deep research (also search the web)</label>
              <div id="wbaskpipe" class="wbinspipe"></div>
              <div id="wbaskans" class="wbinsreport"></div>
            </div>
            <div class="wbaibox">
              <h5>Derive columns (code the set)</h5>
              <div class="wbaisub">Describe fields to tag each document with. The AI reads every node and codes them; the new columns flow into the Table, Pivot and Mosaic so you can analyse <i>by</i> them.</div>
              <div class="wbairow"><input id="wbderq" placeholder="e.g. study_type, stance (supports/opposes), region"><button id="wbdergo" class="nbtn primary">✦ Code columns</button></div>
              <div id="wbderpipe" class="wbinspipe"></div>
              <div id="wbdercols" class="wbdercols"></div>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
  <!-- panel chrome: Save · Minimize · Close — tracks the panel's top-right corner (desktop + sheet) -->
  <div id="pchrome">
    <button id="pcsave" title="Save this search" aria-label="Save search"></button>
    <button id="pcmin" title="Minimize this panel" aria-label="Minimize"></button>
    <button id="pcclose" title="Close this panel" aria-label="Close"></button>
  </div>
  <button id="reopen" title="Reopen the last panel">
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M9 14 4 9l5-5"/><path d="M4 9h11a5 5 0 0 1 5 5v0a5 5 0 0 1-5 5H7"/></svg>
    <span>Reopen</span>
  </button>
  <div id="stat"></div>
  <div id="search">
    <div id="suggest"></div>
    <div id="ctxbar">
      <span id="scope" style="display:none"></span>
      <span id="selchip"></span>
      <!-- selection actions sit right beside the chip; shown only when node(s) selected -->
      <button id="selanalyze2" class="selinline" title="Analyze the selected nodes (glass-box)" aria-label="Analyze selection">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 3 21 12 12 21 3 12"/></svg><span>Analyze</span>
      </button>
      <button id="selcompare2" class="selinline" title="Compare the selected nodes" aria-label="Compare selection">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M7 7h11l-3-3M18 17H7l3 3"/></svg><span>Compare</span>
      </button>
      <button id="selfocus2" class="selinline" title="Focus — dim everything else; click the canvas to exit and restore positions" aria-label="Focus selection">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M1 12s4-7 11-7 11 7 11 7-4 7-11 7S1 12 1 12z"/><circle cx="12" cy="12" r="3"/></svg><span>Focus</span>
      </button>
      <button id="selcollect2" class="selinline" title="Add the selected nodes to your research collection (plan)" aria-label="Add to collection">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 7a2 2 0 0 1 2-2h3l2 2h7a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><line x1="12" y1="11" x2="12" y2="16"/><line x1="9.5" y1="13.5" x2="14.5" y2="13.5"/></svg><span>Collect</span>
      </button>
      <button id="selworkbench2" class="selinline" title="Open the Analysis Workbench over the selected nodes (charts, distributions, embedding map) — plan" aria-label="Analysis Workbench">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"/><rect x="7" y="11" width="3" height="6"/><rect x="12" y="7" width="3" height="10"/><rect x="17" y="13" width="3" height="4"/></svg><span>Workbench</span>
      </button>
    </div>
    <div class="wrap">
    <input id="q" autocomplete="off" placeholder="Curious? Ask.">
    <button id="qclear" title="Clear" aria-label="Clear" style="display:none">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="M18 6 6 18M6 6l12 12"/></svg>
    </button>
    <button id="actbtn" title="Actions" aria-label="Actions">
      <svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><circle cx="5" cy="12" r="1.6"/><circle cx="12" cy="12" r="1.6"/><circle cx="19" cy="12" r="1.6"/></svg>
    </button>
    <!-- one-tap AI: Reason / Chat (collapsed popover) -->
    <button id="aiquick" title="AI — Reason or Chat" aria-label="AI">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>
    </button>
    <button id="go" title="Search" aria-label="Search">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/></svg>
    </button>
  </div></div>
  <nav id="aiquickpop">
    <button id="aqreason" title="Reason over the graph — watch it think (glass-box)">⚡ Reason</button>
    <button id="aqchat" title="Chat with the brain (grounded in your knowledge)">💬 Chat</button>
  </nav>
  <nav id="actmenu">
    <div class="amsec" id="amsel" style="display:none">Selection</div>
    <button id="selanalyze" style="display:none" title="Analyze the selected nodes (glass-box)">◇ Analyze selection</button>
    <button id="selcompare" style="display:none" title="Compare the selected nodes">⇄ Compare selection</button>
    <div class="amsec">AI</div>
    <button id="chatbtn" title="Chat with the brain (grounded in your knowledge)">💬 Chat</button>
    <button id="reason" title="Reason over the graph — watch it think (glass-box)">⚡ Reason</button>
    <button id="grow" title="Grow the brain from the web (scrape-on-miss)">🌱 Grow</button>
    <div class="amsec">Tools</div>
    <button id="addbtn" title="Add a Q&amp;A node to the brain">＋ Add knowledge</button>
    <button id="uploadbtn" title="Upload a document, image, audio or video">⬆ Upload file</button>
    <button id="savesearch" title="Save this search — get notified of new matches">⭑ Save search</button>
    <button id="asofbtn" title="Time-travel — view the brain as of a past date">📅 As-of date</button>
  </nav>
  <!-- LEFT dock: graph drawing/selection tools (easy to find + start drawing) -->
  <div id="tools">
    <button id="selmode" title="Select mode — drag to lasso nodes, tap to add">▣</button>
    <button id="arrange" title="Auto-arrange layout">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M16 3h5v5"/><path d="M4 20 21 3"/><path d="M21 16v5h-5"/><path d="M15 15l6 6"/><path d="M4 4l5 5"/></svg>
    </button>
    <button id="fit" title="Fit graph to screen">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M8 3H5a2 2 0 0 0-2 2v3M16 3h3a2 2 0 0 1 2 2v3M21 16v3a2 2 0 0 1-2 2h-3M3 16v3a2 2 0 0 0 2 2h3"/></svg>
    </button>
  </div>
  <!-- RIGHT rail: collapses to a single button that expands the knowledge-panel toggles -->
  <div id="rail">
    <div id="railitems">
      <button id="collbtn" title="Research collection — gather nodes across searches, then study them together (plan)">🧪<span id="collbadge" class="railbadge"></span></button>
      <button id="minbtn" title="Minimized panels">🗗<span id="minbadge" class="railbadge"></span></button>
      <button id="histbtn" title="History — your past searches, reasoning, analyses, comparisons &amp; chats (plan)">🕓</button>
      <button id="clbtn" title="Clusters (themes)">🗂</button>
      <button id="flbtn" title="Filters — origin, authority, freshness…">🎚</button>
      <button id="savedbtn" title="Saved searches &amp; alerts">⭑</button>
      <button id="mysavedbtn" title="Saved — answers you saved to the brain">🔖</button>
      <button id="covbtn" title="Coverage gap heatmap — find thin areas">🔥</button>
      <button id="gear" title="Toggle legend">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/></svg>
      </button>
    </div>
    <button id="navbtn" title="Panels &amp; view" aria-label="Panels">
      <svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m12 2 9 5-9 5-9-5 9-5z"/><path d="m3 12 9 5 9-5"/><path d="m3 17 9 5 9-5"/></svg>
    </button>
  </div>
  <nav id="menupop">
    <div class="msec">Tools</div>
    <button data-act="selmode">▣ <span>Select mode</span></button>
    <button data-act="arrange">⤢ <span>Auto-arrange</span></button>
    <button data-act="fit">⊡ <span>Fit to screen</span></button>
    <div class="msec">Analyze selection</div>
    <button data-act="workbench">📊 <span>Analysis Workbench</span></button>
    <button data-act="collection">🧪 <span>Research collection</span></button>
    <div class="msec">Panels</div>
    <button data-act="minimized">🗗 <span>Minimized panels</span></button>
    <button data-act="history">🕓 <span>History</span></button>
    <button data-act="clusters">🗂 <span>Clusters</span></button>
    <button data-act="filters">🎚 <span>Filters</span></button>
    <button data-act="saved">⭑ <span>Saved searches</span></button>
    <button data-act="mysaved">🔖 <span>Saved (to brain)</span></button>
    <button data-act="coverage">🔥 <span>Coverage heatmap</span></button>
    <button data-act="legend">▦ <span>Legend</span></button>
  </nav>
  <div id="asofpop">
    <h4>📅 As of date — time-travel (NH2)</h4>
    <input id="asofdate" type="date">
    <div class="frow"><button class="nbtn primary" id="asofapply">Apply</button><button class="nbtn" id="asofclear">Clear</button></div>
  </div>
  <div id="authpop">
    <div class="authtabs"><button id="tabsignin" class="active" type="button">Sign in</button></div>
    <input id="authname" type="text" placeholder="full name" autocomplete="name" style="display:none">
    <input id="authemail" type="email" placeholder="email" autocomplete="username">
    <input id="authpw" type="password" placeholder="password" autocomplete="current-password">
    <button id="authgo">Sign in</button>
    <div class="err" id="autherr"></div>
    <div id="anonloc" class="pfrow"></div>
    <div class="muted">Standard search &amp; browsing stay free without an account.</div>
  </div>
  <div id="profilepop">
    <div class="pfhead"><span id="pfava" class="ava lg"></span><div class="pfid"><div id="pfname"></div><div id="pfemail" class="muted"></div></div></div>
    <div id="pfcompany" class="pfrow"></div>
    <div id="pfloc" class="pfrow"></div>
    <div id="pfplan" class="pfplan"></div>
    <div class="pfacts">
      <button id="pfaccount" type="button">Account</button>
      <button id="pfbilling" type="button" style="display:none">People</button>
      <button id="pfteam" type="button">Team / Company</button>
      <button id="pfskills" type="button">Skills</button>
      <button id="pffeed" type="button">Team feed</button>
      <button id="pfforum" type="button">Forum</button>
      <button id="pfsources" type="button">Data sources</button>
      <button id="pfadmin" type="button" style="display:none">Admin</button>
      <button id="pfsignout" type="button">Sign out</button>
    </div>
  </div>
  <div id="upsellpop">
    <h4>AI is not set up yet</h4>
    <div class="muted" style="margin-bottom:11px">Reason, Chat, Analyze &amp; Compare need an AI model, which an admin of this install connects. Search &amp; browsing work without it.</div>
    <button id="upsellbilling" type="button">OK</button>
  </div>
<script>
const PALETTE=['#4f6bed','#1f9e79','#c26a1c','#c0508f','#7c5cd0','#2c8ca0','#b3672a','#8393d9'];
const colorOf={}; let cy, locked=null;
let asOf=null, activeFilters={}, nlFilter='';   // search modifiers: NH2 as-of + System A/B filters
let selMode=false;                              // select-mode: drag-lasso / tap-to-pick nodes
let focusMode=false, _focusOrig=null;           // focus/spotlight mode: dim others, restore positions on exit
const HAS_TOUCH=('ontouchstart' in window)||navigator.maxTouchPoints>0;
let _mq=null,_mqStart=null,_mqMoved=false,_mqRect=null,_mqPrev=[];   // custom marquee state (client coords) + pre-drag selection
let _tp=null;                                                // two-finger gesture state (select-mode pan+zoom)
function _twoFinger(e){ const r=cy.container().getBoundingClientRect(), a=e.touches[0], b=e.touches[1];
  return {mx:(a.clientX+b.clientX)/2-r.left, my:(a.clientY+b.clientY)/2-r.top,
          dist:Math.hypot(a.clientX-b.clientX, a.clientY-b.clientY)||1}; }
function _twoFingerMove(e){ if(!cy) return; if(!_tp){ _tp=_twoFinger(e); return; }
  const t=_twoFinger(e);
  // zoom around the pinch midpoint, then pan by the midpoint's travel — recomputed from real
  // finger positions every frame, so the two never drift out of sync.
  cy.zoom({level:cy.zoom()*(t.dist/_tp.dist), renderedPosition:{x:t.mx, y:t.my}});
  cy.panBy({x:t.mx-_tp.mx, y:t.my-_tp.my});
  _tp=t; }
function _placeMarquee(x1,y1,x2,y2){ if(!_mq) return;
  _mq.style.left=Math.min(x1,x2)+'px'; _mq.style.top=Math.min(y1,y2)+'px';
  _mq.style.width=Math.abs(x2-x1)+'px'; _mq.style.height=Math.abs(y2-y1)+'px'; }
function _mqBegin(cx,cyy){ _mqStart={x:cx,y:cyy}; _mqMoved=false; _mqRect=cy.container().getBoundingClientRect();
  _mqPrev=cy.nodes(':selected').map(n=>n.id());   // snapshot NOW — cytoscape clears the selection on bg mouseup, before _mqFinish runs
  let m=document.getElementById('marquee'); if(!m){ m=document.createElement('div'); m.id='marquee'; document.body.appendChild(m); }
  _mq=m; m.style.display='block'; _placeMarquee(cx,cyy,cx,cyy); }
function _mqTo(cx,cyy){ if(!_mq||!_mqStart) return;
  if(Math.abs(cx-_mqStart.x)>4||Math.abs(cyy-_mqStart.y)>4) _mqMoved=true; _placeMarquee(_mqStart.x,_mqStart.y,cx,cyy); }
function _mqCancel(){ if(_mq) _mq.style.display='none'; _mq=null; _mqStart=null; _mqMoved=false; }
function _mqFinish(cx,cyy){ if(!_mq||!_mqStart){ _mqCancel(); return; }
  const r=_mqRect||cy.container().getBoundingClientRect();
  const x1=Math.min(_mqStart.x,cx)-r.left, x2=Math.max(_mqStart.x,cx)-r.left,
        y1=Math.min(_mqStart.y,cyy)-r.top, y2=Math.max(_mqStart.y,cyy)-r.top;
  _mq.style.display='none';
  // Lassos ACCUMULATE: cytoscape's own bg-mouseup handler unselects everything right before this
  // listener fires (its window listener was bound first), so re-select the pre-drag set too —
  // a second lasso ADDS to the first instead of replacing it. (Tap the empty canvas to clear.)
  if(_mqMoved){ cy.batch(()=>{
      _mqPrev.forEach(id=>{ const n=cy.getElementById(id); if(n&&n.length) n.select(); });
      cy.nodes().forEach(n=>{ const p=n.renderedPosition(); if(p.x>=x1&&p.x<=x2&&p.y>=y1&&p.y<=y2) n.select(); }); });
    updateSelChip(); setStat(selectedIds().length+' selected'); }
  _mq=null; _mqStart=null; setTimeout(()=>{ _mqMoved=false; },0); }
function _onMMove(e){ _mqTo(e.clientX, e.clientY); }
function _onMUp(e){ window.removeEventListener('mousemove',_onMMove); window.removeEventListener('mouseup',_onMUp); _mqFinish(e.clientX, e.clientY); }
const GLOBAL_PH='Curious? Ask.';
// Rotating typewriter placeholder — the empty bar itself demos what you can ask. Interleaves
// analytical / scientific / mining / everyday / company-brain ("we/our") phrasing so any 2-3
// examples a visitor sees convey range, depth, and private-knowledge use. All ≤ ~44 chars for
// phone-width bars. Skipped under prefers-reduced-motion; paused while cluster-scoped.
const PH_EXAMPLES=[
  'What connects inflation and housing prices?',
  'What did we decide on Q3 pricing?',
  'Best time to book cheap flights?',
  'How does CRISPR gene editing work?',
  'Which clients flagged churn risk?',
  'Trace the supply chain of cobalt',
  'How do refunds work for late delivery?',
  'Where do studies disagree on fasting?',
  'Who owns the vendor onboarding process?',
  'Why are coffee prices going up?',
  'Find the pattern behind chip shortages',
  'Summarize our refund policy changes',
  'Why do mRNA vaccines need cold storage?',
  'Compare lithium vs sodium batteries'];
let _phIdx=0,_phPos=0,_phDel=false,_phTimer=null,_phLive=false;
function _phTick(){
  if(!_phLive) return;
  const q=document.getElementById('q'); if(!q) return;
  const ex=PH_EXAMPLES[_phIdx];
  if(!_phDel){
    _phPos++; q.placeholder=ex.slice(0,_phPos);
    if(_phPos>=ex.length){ _phDel=true; _phTimer=setTimeout(_phTick,2600); return; }
    _phTimer=setTimeout(_phTick,36);
  }else{
    _phPos-=3;
    if(_phPos<=0){ _phPos=0; _phDel=false; _phIdx=(_phIdx+1)%PH_EXAMPLES.length;
      q.placeholder=GLOBAL_PH; _phTimer=setTimeout(_phTick,900); return; }
    q.placeholder=ex.slice(0,_phPos); _phTimer=setTimeout(_phTick,16);
  }
}
function phStop(){ _phLive=false; if(_phTimer){ clearTimeout(_phTimer); _phTimer=null; } }
function phStart(){
  if(_phLive) return;
  const q=document.getElementById('q'); if(q) q.placeholder=GLOBAL_PH;
  if(window.matchMedia&&window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  _phLive=true; _phPos=0; _phDel=false; _phTimer=setTimeout(_phTick,900);
}
phStart();
let navStack=[];            // previously-visited views, so Back can restore layout + selection
let view={t:'home'};        // current view descriptor
let lastResultsView=null;   // the most recent SEARCH-RESULTS view — Reopen returns here
function colorFor(t){ if(!(t in colorOf)) colorOf[t]=PALETTE[Object.keys(colorOf).length%PALETTE.length]; return colorOf[t]; }
// Positional paragraph tags ([url8:pX.Y], optional .s{a}-{b}) are MACHINE-only citations — never
// shown to humans. Stripped in every display string here as a final guarantee, on top of the
// server-side strip, so no render path can ever leak one. The pattern can't occur in real prose.
const _TAG_RE=/\\[[0-9a-f]{8}:p\\d+\\.\\d+(?:\\.s\\d+-\\d+)?\\]\\s*/g;
function esc(s){ return (s||'').replace(_TAG_RE,'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c])); }
// Href guard (defense-in-depth vs stored XSS): esc() stops attribute-breakout but NOT a
// javascript:/data: scheme — only allow real web links into href. Empty string neutralises a link.
function safeUrl(u){ const s=(u||'').trim(), l=s.toLowerCase(); return (l.startsWith('http://')||l.startsWith('https://')) ? s : ''; }
function clip(s,n){ s=(s||'').trim(); return s.length>n?s.slice(0,n).trim()+'…':s; }
function domainOf(u){ try{ return new URL(u).hostname.replace(/^www\\./,''); }catch(e){ return ''; } }
function favicon(d){ return d?'https://www.google.com/s2/favicons?domain='+encodeURIComponent(d)+'&sz=64':''; }
function strengthColor(s){ const l=78-Math.round(s*46); return 'hsl(222,90%,'+l+'%)'; }

// ---- LOD (level-of-detail) state ----------------------------------------------------------
// The viewer NEVER loads the whole brain. At/under LOD_THRESHOLD visible nodes we still show
// everything (small-brain mode → zero UX change). Above it we boot to a CLUSTER overview and
// lazy-load nodes on demand (expand a cluster, expand a node's neighbourhood, search overlay).
// loadedNodeIds de-dupes injected nodes; expandedNodes is a hop-once guard.
// Threshold = the node count above which the in-browser cose force-layout starts to feel sluggish.
// 1500 was too high: at ~1200 nodes + ~3500 edges the full animated layout janks, while the macro
// view (~120 cluster bubbles) stays instant — so engage clusters-first at 600.
const LOD_THRESHOLD=600, FULL_LIMIT=1500;
let lodMode=false, loadedNodeIds=new Set(), expandedNodes=new Set();
// Register fcose if it loaded; gives an ORGANIC force-directed graph (clusters bloom, hubs centre,
// disconnected bits pack neatly) — the brain/network look — vs base cose's rigid lines. Falls back to
// cose if the CDN scripts didn't load, so the viewer never breaks.
const _HAS_FCOSE=(()=>{ try{ if(window.cytoscapeFcose){ cytoscape.use(window.cytoscapeFcose); return true; } }catch(e){} return false; })();
function netLayout(o){ o=o||{};
  // Spacious, ORGANIC spread (the user wants a roomy "graph feeling", not a crowded blob).
  // CRITICAL: packComponents must be FALSE. With it true, fcose lays out each connected component
  // separately then TILES them tightly together — and repulsion only acts WITHIN a component, so a
  // fresh result set (mostly disconnected nodes, before edges build) gets packed into a dense blob no
  // matter how high repulsion is. With it false, every node lives in one space, repulsion pushes them
  // ALL apart, and a moderate gravity reins the cloud back so it doesn't drift to infinity → the
  // classic force-directed graph look: hubs centre, related pairs short-edged, the rest fanned out.
  if(_HAS_FCOSE) return Object.assign({name:'fcose', quality:'default', animate:true,
    animationDuration:o.animationDuration||900, randomize:o.randomize!==false, fit:o.fit!==false,
    padding:o.padding||80, nodeRepulsion:55000, idealEdgeLength:150, edgeElasticity:0.45, gravity:0.32,
    gravityRange:4.2, numIter:3000, packComponents:false, nodeSeparation:260, samplingType:true}, o);
  return Object.assign({name:'cose', animate:true, animationDuration:o.animationDuration||900,
    randomize:o.randomize!==false, fit:o.fit!==false, padding:o.padding||80, nodeRepulsion:90000,
    idealEdgeLength:170, gravity:0.3, componentSpacing:340, numIter:1800}, o);
}
const COSE_LAYOUT=netLayout({animationDuration:900});
// Order-independent edge id: A↔B and B↔A are the SAME undirected relation, so they must collapse
// to one element id (else the graph draws a double line between the pair).
function epair(a,b){ return a<b ? a+'__'+b : b+'__'+a; }
// Build cytoscape elements from a {nodes,edges} payload; tracks loadedNodeIds for de-dupe.
function graphEls(data){
  const deg={}; (data.edges||[]).forEach(e=>{deg[e.source]=(deg[e.source]||0)+1;deg[e.target]=(deg[e.target]||0)+1;});
  const els=[];
  for(const n of (data.nodes||[])){ loadedNodeIds.add(n.id); els.push({data:{id:n.id,label:n.label||'',topic:n.topic||'general',
    cluster:n.cluster||n.topic||'unclustered', cluster_id:n.cluster_id||'', cen:+n.centrality||0, pr:+n.pagerank||0,
    origin:n.origin||'', snippet:n.hover_sentence||'', source_url:n.source_url||'',
    // size = graph centrality (PageRank) when available; degree as a pre-build fallback
    base:(+n.centrality>0)?(16+34*(+n.centrality)):(18+Math.min(16,(deg[n.id]||0)*3))}}); }
  const eseen=new Set();
  for(const e of (data.edges||[])){ const eid=epair(e.source,e.target); if(eseen.has(eid)) continue; eseen.add(eid);
    els.push({data:{id:eid,source:e.source,target:e.target,w:e.score,type:e.type||'related'}}); }
  return els;
}
// Golden-angle (phyllotaxis / "sunflower") spiral positions: n points spiralling out from (cx,cy),
// each at angle i·137.5° and radius step·√i. Adjacent points sit ~`step` apart, so the spread is
// even with no clumping or square-grid feel — the organic look the graph wants. `jit` adds a touch
// of scatter so perfectly co-radial points don't line up.
const _GOLDEN=Math.PI*(3-Math.sqrt(5));   // ≈137.5° — the phyllotaxis angle
function spiralPositions(n, cx, cy, step, jit){
  step=step||150; jit=jit==null?40:jit; const out=[];
  for(let i=0;i<n;i++){ const r=step*Math.sqrt(i+0.5), a=i*_GOLDEN;
    out.push({x:cx+r*Math.cos(a)+(Math.random()-.5)*jit, y:cy+r*Math.sin(a)+(Math.random()-.5)*jit}); }
  return out;
}
// Drop a node collection onto a spiral centred at (cx,cy). Bigger nodes → wider step so labels clear.
function spiralPlace(coll, cx, cy, step){
  const ns=coll.nodes?coll.nodes():coll, N=ns.length; if(!N) return;
  if(!step){ let mx=0; ns.forEach(n=>{ mx=Math.max(mx, n.width()||0); }); step=Math.max(120, 150+mx*1.4); }
  const pts=spiralPositions(N, cx, cy, step);
  ns.forEach((n,i)=>n.position(pts[i]));
}
// Append a fetched subgraph to the LIVE cy without rebuilding it (lazy expansion). Skips nodes/
// edges already present so repeated expansions never duplicate. Returns the newly-added nodes.
function addToGraph(data){
  if(!cy) return cy?cy.collection():null;
  const add=[]; const fresh=[];
  const deg={}; (data.edges||[]).forEach(e=>{deg[e.source]=(deg[e.source]||0)+1;deg[e.target]=(deg[e.target]||0)+1;});
  for(const n of (data.nodes||[])){ if(cy.getElementById(n.id).length){ loadedNodeIds.add(n.id); continue; } loadedNodeIds.add(n.id); fresh.push(n.id);
    add.push({group:'nodes',data:{id:n.id,label:n.label||'',topic:n.topic||'general',
      cluster:n.cluster||n.topic||'unclustered', cluster_id:n.cluster_id||'', cen:+n.centrality||0, pr:+n.pagerank||0,
      origin:n.origin||'', snippet:n.hover_sentence||'', source_url:n.source_url||'',
      base:(+n.centrality>0)?(16+34*(+n.centrality)):(18+Math.min(16,(deg[n.id]||0)*3))}}); }
  for(const e of (data.edges||[])){ const eid=epair(e.source,e.target);
    if(cy.getElementById(eid).length || !loadedNodeIds.has(e.source) || !loadedNodeIds.has(e.target)) continue;
    add.push({group:'edges',data:{id:eid,source:e.source,target:e.target,w:e.score,type:e.type||'related'}}); }
  const added=cy.add(add); normEdges();
  // Spread fresh nodes in a phyllotaxis (golden-angle) SPIRAL around the current view centre so they
  // NEVER pile at (0,0) — cytoscape places position-less nodes all at the same point, which is why a
  // search looked like ONE node with every label stacked behind it. A spiral (vs the old square grid)
  // reads as an organic graph, packs evenly with no overlaps, and gives instant structure; a cose
  // layout (when a caller runs one) then refines connected nodes using the edges. Pure positioning.
  const fn=added.nodes(), N=fn.length;
  if(N){ const ex=cy.extent(); const fin=isFinite(ex.x1);
    const cx=fin?(ex.x1+ex.x2)/2:0, cyy=fin?(ex.y1+ex.y2)/2:0;
    spiralPlace(fn, cx, cyy); }
  return cy.nodes().filter(n=>fresh.indexOf(n.id())>=0);
}
// Run cose only on a freshly-added subset (never re-layout the whole graph — too costly at scale).
// onstop (optional) fires once the layout settles — used to fit/centre the result set.
function runLayoutOn(coll, onstop){ if(!coll||!coll.length){ if(onstop) onstop(); return null; }
  // Lay out the nodes TOGETHER WITH the edges among them — otherwise fcose sees an edge-less set and
  // just packs the nodes into a blob (the "crowded, not a graph" look). With the interconnecting edges
  // included, related nodes pull together and the rest repel apart → real graph structure.
  const nodes=coll.nodes(); const eles=nodes.union(nodes.edgesWith(nodes));
  // No edges among them → fcose would scatter them randomly. Keep an organic phyllotaxis SPIRAL
  // centred on the set instead (animated), so a disconnected result set reads as a tidy spiral, not
  // a random scatter or square grid.
  if(eles.edges().length===0){
    const bb=nodes.boundingBox(), cx=(bb.x1+bb.x2)/2, cyc=(bb.y1+bb.y2)/2;
    const pts=spiralPositions(nodes.length, cx, cyc); const pos={};
    nodes.forEach((nd,i)=>{ pos[nd.id()]=pts[i]; });
    const l=nodes.layout({name:'preset', animate:true, animationDuration:650, fit:false, positions:pos});
    if(onstop) l.one('layoutstop',onstop); l.run(); return l; }
  const l=eles.layout(netLayout({animationDuration:700, fit:false, randomize:true}));
  if(onstop) l.one('layoutstop',onstop); l.run(); return l; }
async function load(){
  const data = await (await fetch('/brain/graph?limit='+FULL_LIMIT)).json();
  loadedNodeIds=new Set(); expandedNodes=new Set();
  buildCy(graphEls(data), COSE_LAYOUT);
  setStat(data.nodes.length+' nodes · '+data.edges.length+' relationships'); buildLegend();
}
// Boot = a search-first LANDING: an animated knowledge-graph backdrop + messaging over an empty
// canvas. We load NO graph here (O(1), billion-safe — the canvas fills only with what a search pulls
// in). Clusters load in the background for the 🗂 panel / path labels.
// Viewer policy flags from the server (grow_mode etc). In RAW mode a node already holds the full
// cleaned page text, so we must NOT auto-deepen it on click (no per-node LLM — that's the point).
let GROW_MODE='raw';
async function boot(){
  lodMode=true; loadedNodeIds=new Set(); expandedNodes=new Set();
  buildCy([], COSE_LAYOUT);
  fetch('/brain/viewer_config').then(r=>r.json()).then(d=>{ GROW_MODE=(d&&d.grow_mode)||'raw'; }).catch(()=>{});
  fetch('/brain/clusters').then(r=>r.json()).then(d=>{ CL=d.clusters||[]; clById={}; CL.forEach(c=>clById[c.cluster_id]=c); }).catch(()=>{});
  const l=document.getElementById('landing'); if(l) l.classList.remove('hide');
  startLandingAnim();
}
function hideLanding(){ const l=document.getElementById('landing'); if(l && !l.classList.contains('hide')){ l.classList.add('hide'); stopLandingAnim(); } }
// Lightweight self-contained network animation behind the landing messaging (drifting nodes + edges
// between near ones). Pauses when the landing hides. No deps; O(N²) with N≤64 ≈ trivial per frame.
let _lanim=null, _lonresize=null;
function startLandingAnim(){
  const cv=document.getElementById('lcanvas'); if(!cv || _lanim) return;
  const ctx=cv.getContext('2d'); const DPR=Math.min(2,window.devicePixelRatio||1); let W=0,H=0,P=[];
  const pal=['#4f6bed','#1f9e79','#c26a1c','#c0508f','#7c5cd0'];
  function size(){ W=cv.clientWidth||window.innerWidth; H=cv.clientHeight||window.innerHeight;
    cv.width=W*DPR; cv.height=H*DPR; ctx.setTransform(DPR,0,0,DPR,0,0);
    const N=Math.max(28,Math.min(64,Math.round(W*H/26000)));
    P=[]; for(let i=0;i<N;i++) P.push({x:Math.random()*W,y:Math.random()*H,
      vx:(Math.random()-.5)*.28,vy:(Math.random()-.5)*.28,r:2+Math.random()*3,c:pal[i%pal.length]}); }
  size(); _lonresize=size; window.addEventListener('resize',_lonresize);
  function frame(){
    ctx.clearRect(0,0,W,H);
    for(const p of P){ p.x+=p.vx; p.y+=p.vy; if(p.x<0||p.x>W)p.vx*=-1; if(p.y<0||p.y>H)p.vy*=-1; }
    for(let i=0;i<P.length;i++) for(let j=i+1;j<P.length;j++){ const a=P[i],b=P[j],dx=a.x-b.x,dy=a.y-b.y,d=Math.hypot(dx,dy);
      if(d<140){ ctx.globalAlpha=(1-d/140)*.22; ctx.strokeStyle='#6b86c8'; ctx.lineWidth=1; ctx.beginPath(); ctx.moveTo(a.x,a.y); ctx.lineTo(b.x,b.y); ctx.stroke(); } }
    for(const p of P){ ctx.globalAlpha=.85; ctx.fillStyle=p.c; ctx.beginPath(); ctx.arc(p.x,p.y,p.r,0,6.2832); ctx.fill(); }
    ctx.globalAlpha=1; _lanim=requestAnimationFrame(frame);
  }
  frame();
}
function stopLandingAnim(){ if(_lanim){ cancelAnimationFrame(_lanim); _lanim=null; } if(_lonresize){ window.removeEventListener('resize',_lonresize); _lonresize=null; } }
// MACRO layer: render leaf clusters as bubbles (size = member_count), edges from related_clusters.
async function loadMacro(){
  loadedNodeIds=new Set(); expandedNodes=new Set();
  const leaves=CL.filter(c=>(c.level||0)===0);
  const vis={}; leaves.forEach(c=>vis[c.cluster_id]=1);
  const els=[]; const seen={};
  for(const c of leaves){ const path=clPathKey(c);
    els.push({data:{id:'cl:'+c.cluster_id, kind:'cluster', cluster_id:c.cluster_id,
      label:c.label||'Cluster', topic:path, cluster:path, snippet:c.summary||'',
      base:22+46*Math.min(1, Math.log10((c.member_count||1)+1)/3)}}); }
  for(const c of leaves) (c.related_clusters||[]).forEach(r=>{ if(!vis[r.cluster_id]) return;
    const key=[c.cluster_id,r.cluster_id].sort().join('_'); if(seen[key]) return; seen[key]=1;
    els.push({data:{id:'cle:'+key, source:'cl:'+c.cluster_id, target:'cl:'+r.cluster_id, w:(r.link_strength||r.weight||0.5), type:'related'}}); });
  buildCy(els, COSE_LAYOUT);
  setStat(leaves.length+' themes · click a theme to expand'); buildLegend();
}
// MESO: clicking a cluster lazy-loads only its members and drops them in place of the bubble.
async function expandCluster(cid){
  setStat('loading theme…');
  const data=await (await fetch('/brain/graph?cluster_id='+encodeURIComponent(cid)+'&limit=500')).json();
  const added=addToGraph(data);
  const bubble=cy.getElementById('cl:'+cid); if(bubble.length) cy.remove(bubble);
  runLayoutOn(added); if(added&&added.length) fitInView(added);
  setStat((data.nodes||[]).length+' nodes in theme');
}
// MICRO: expand one node's neighbourhood (hop-once). Used on focus and to back search overlays.
async function expandNeighbors(id){
  if(expandedNodes.has(id)) return; expandedNodes.add(id);
  try{ const data=await (await fetch('/brain/graph/expand?id='+encodeURIComponent(id))).json(); runLayoutOn(addToGraph(data)); }catch(e){}
}
// Batch-expand a set of ids in one round trip (search overlay), so result nodes exist before render.
async function ensureLoaded(ids){
  // Gate on ACTUAL graph presence, not loadedNodeIds: a node can be in loadedNodeIds yet absent
  // from cy (the initial /graph load records ids it didn't render), and those were silently skipped
  // here → the result card showed but its graph node never loaded → "22 results, 19 highlighted".
  const miss=ids.filter(id=>!cy.getElementById(id).length);
  // Chunk the batch (server caps anchors per request) so EVERY listed result loads onto the graph,
  // however long the list — chunks fetch in parallel, addToGraph de-dupes.
  if(miss.length){
    const chunks=[]; for(let i=0;i<miss.length;i+=30) chunks.push(miss.slice(i,i+30));
    try{
      const results=await Promise.all(chunks.map(ch=>fetch('/brain/graph/expand?ids='+encodeURIComponent(ch.join(','))).then(r=>r.json()).catch(()=>null)));
      results.forEach(data=>{ if(data) addToGraph(data); });
    }catch(e){}
  }
  ids.forEach(id=>{ if(cy.getElementById(id).length) expandedNodes.add(id); });
}
// Re-pull neighbourhoods for already-loaded nodes to PULL IN newly-built edges (so freshly-grown
// nodes connect to existing relevant nodes once build_edges has run). addToGraph de-dupes, so this
// only adds the new edges + any neighbour nodes not yet present.
async function connectNodes(ids){
  ids=(ids||[]).filter(Boolean); if(!ids.length) return;
  try{ const data=await (await fetch('/brain/graph/expand?ids='+encodeURIComponent(ids.join(',')))).json();
       runLayoutOn(addToGraph(data)); }catch(e){}
}
function buildCy(els, layout){
  if(cy){ try{ cy.destroy(); }catch(e){} }
  cy = cytoscape({ container:document.getElementById('cy'), elements:els, wheelSensitivity:.25,
    boxSelectionEnabled:false, selectionType:'additive',
    style:[
      {selector:'node',style:{'background-color':ele=>colorFor(ele.data('cluster')),'label':'data(label)',
        'color':'#3a4256','font-size':11,'font-weight':600,'text-valign':'bottom','text-margin-y':5,
        'width':'data(base)','height':'data(base)','border-width':2,'border-color':'#ffffff',
        'transition-property':'width height border-color background-color','transition-duration':'250ms'}},
      {selector:'edge',style:{'width':1.2,'line-color':'#2f56b0','opacity':.5,
        'curve-style':'bezier','transition-property':'opacity','transition-duration':'250ms'}},
      {selector:'edge.lbl',style:{'opacity':1,'label':ele=>ele.data('w').toFixed(2),'font-size':9,'color':'#6b7686',
        'text-background-color':'#fff','text-background-opacity':.9,'text-background-padding':2}},
      // Ads: sponsored nodes (takeovers + ad nodes) are UNMISTAKABLE on the canvas — amber ring
      // (trust rule §2.9: distinct colour in the graph, not just the card).
      {selector:'node[origin = "sponsored"]',style:{'border-color':'#f59e0b','border-width':4}},
      {selector:'node.focus',style:{'border-color':ele=>colorFor(ele.data('topic')),'border-width':4}},
      // Sharpen focus: push off-topic nodes back, but KEEP the relationship lines
      // faintly visible so the graph structure still reads during a search.
      {selector:'node.dim',style:{'opacity':.12,'text-opacity':0}},
      {selector:'edge.dim',style:{'opacity':.18,'events':'no'}},
      // glass-box reasoning: kept nodes get a green ring, the walked path glows green
      {selector:'node.rkeep',style:{'border-color':'#1f9d6b','border-width':5,'border-opacity':1}},
      {selector:'edge.rpath',style:{'line-color':'#1f9d6b','opacity':1}},
      // MH4 conflict: contradicting nodes are linked by a red dashed edge (always visible)
      {selector:'edge[type="contradicts"]',style:{'line-color':'#ef5350','line-style':'dashed','opacity':.75}},
      // multi-select (shift-drag box / ctrl-click): selected nodes get a blue ring
      {selector:'node:selected',style:{'border-color':'#3b6cf6','border-width':5,'border-opacity':1}}
    ],
    layout:layout});
  cy.on('tap','node',ev=>{
    const oe=ev.originalEvent||{};
    if(ev.target.data('kind')==='cluster'){ expandCluster(ev.target.data('cluster_id')); return; }  // LOD: tap a theme bubble → load its members
    if(selMode || oe.ctrlKey||oe.metaKey||oe.shiftKey){ updateSelChip(); return; }  // select-mode/modifier = multi-select (cytoscape handles it)
    if(typeof closeSide==='function' && sidePanel) closeSide();         // tapping a node closes any open side pane
    cy.nodes(':selected').unselect();                                   // plain click = navigation; drop any selection
    setScope(ev.target);
  });
  if(selMode){ cy.userPanningEnabled(false); cy.userZoomingEnabled(false); cy.autoungrabify(true); cy.container().style.cursor='crosshair'; }  // preserve mode across reloads (pan/zoom handled manually — wheel on desktop, two-finger on touch; ungrabify so a finger on a node can't steal the gesture)
  cy.on('mouseover','node',ev=>{ cy.container().style.cursor='pointer'; });
  cy.on('mouseout','node',()=>{ cy.container().style.cursor=selMode?'crosshair':'default'; });
  cy.on('tap',ev=>{ if(ev.target===cy && !_mqMoved){ cy.nodes(':selected').unselect(); updateSelChip();
    if(typeof closeSide==='function' && sidePanel) closeSide();   // tapping the canvas closes any open side pane
    clearScope(); } });
  cy.on('select unselect','node', updateSelChip);
  // ---- Custom marquee lasso (select-mode) ----
  // DESKTOP: tapstart (background) bootstraps; window mouse events drive it (Cytoscape's tapdrag
  //   doesn't fire for a bg mouse-drag when panning is off, so we use raw mouse move/up).
  // MOBILE: raw touch listeners — 1 finger = lasso, 2+ fingers = native pan + pinch-zoom.
  cy.on('tapstart', ev=>{
    if(!selMode || ev.target!==cy) return;
    const oe=ev.originalEvent; if(oe && oe.touches) return;     // touch handled by the raw listeners below
    _mqBegin(oe.clientX, oe.clientY);
    window.addEventListener('mousemove', _onMMove); window.addEventListener('mouseup', _onMUp);
  });
  const cyEl=cy.container();
  // MOBILE select-mode gestures: 1 finger = lasso, 2 fingers = pan + pinch-zoom. We drive the
  // two-finger gesture MANUALLY (native panning stays off so it never fights the lasso, and toggling
  // it mid-gesture was unreliable on iOS — Cytoscape locks its touch mode at the first finger-down).
  cyEl.addEventListener('touchstart', e=>{
    if(!selMode) return;
    if(e.touches.length>=2){ _mqCancel(); _tp=_twoFinger(e); }   // two fingers → start manual pan/zoom
    else { _tp=null; _mqBegin(e.touches[0].clientX, e.touches[0].clientY); }
  }, {passive:false, capture:true});
  cyEl.addEventListener('touchmove', e=>{
    if(!selMode) return;
    if(e.touches.length>=2){ _twoFingerMove(e); e.preventDefault(); return; }   // pan + pinch
    if(_mq && e.touches.length===1){ _mqTo(e.touches[0].clientX, e.touches[0].clientY); e.preventDefault(); }
  }, {passive:false, capture:true});
  cyEl.addEventListener('touchend', e=>{
    if(!selMode) return;
    if(e.touches.length<2) _tp=null;                            // two-finger gesture ended
    if(_mq && e.touches.length===0){ const t=(e.changedTouches&&e.changedTouches[0])||{}; _mqFinish(t.clientX, t.clientY); }
  }, {passive:false, capture:true});
  // DESKTOP select-mode: drag = lasso, two-finger trackpad scroll = pan, pinch / ctrl+wheel = zoom.
  // (Native wheel-zoom is disabled in select-mode on desktop so this handler owns the wheel.)
  cyEl.addEventListener('wheel', e=>{
    if(!selMode || HAS_TOUCH) return;
    e.preventDefault();
    const r=cy.container().getBoundingClientRect();
    if(e.ctrlKey||e.metaKey){ cy.zoom({level:cy.zoom()*Math.pow(1.0015,-e.deltaY), renderedPosition:{x:e.clientX-r.left,y:e.clientY-r.top}}); }
    else { cy.panBy({x:-e.deltaX, y:-e.deltaY}); }
  }, {passive:false});
  // Edge width is in GRAPH units, so it magnifies with zoom — that's why lines looked
  // thick after a search zoomed into a cluster. Counter-scale it so on-screen thickness
  // stays constant (~1.1px) at every zoom level.
  cy.on('zoom', normEdges); normEdges();
  cy.one('layoutstop', storePositions);   // remember the resting layout for restore
}
const EDGE_PX=1.1;   // constant on-screen edge thickness, independent of zoom
function normEdges(){ if(cy) cy.edges().style('width', EDGE_PX/Math.max(cy.zoom(),1e-4)); }
function buildLegend(){ document.getElementById('legend').innerHTML=
  '<div class="row" style="font-weight:700;color:#46506a;margin-bottom:4px">Communities · size = influence<span class="paneclose" title="Close" onclick="closeLegend()">✕</span></div>'
  +Object.entries(colorOf).map(([t,c])=>'<div class="row"><span class="dot" style="background:'+c+'"></span>'+esc(t)+'</div>').join(''); }

let moved=false;
function storePositions(){ cy.nodes().forEach(n=>n.scratch('_p',{x:n.position('x'),y:n.position('y')})); }

// Continuous pulse on the currently-referred node; stays until another node is referred.
let pulseNode=null, pulseOn=false;
function startPulse(node){
  stopPulse();
  if(!node||!node.length) return;
  pulseNode=node; pulseOn=true;
  node.style({'border-color':colorFor(node.data('topic')),'border-opacity':1});
  (function loop(){
    if(!pulseOn||!pulseNode) return;
    // animate the OVAL itself: glow inside (background-blacken) + a breathing ring (border)
    pulseNode.animate({style:{'background-blacken':-0.5,'border-width':9}},{duration:680,easing:'ease-in-out',queue:false,
      complete:()=>{ if(!pulseOn||!pulseNode) return;
        pulseNode.animate({style:{'background-blacken':0.08,'border-width':3}},{duration:680,easing:'ease-in-out',queue:false,complete:loop}); }});
  })();
}
function stopPulse(){
  pulseOn=false;
  if(pulseNode){ try{ pulseNode.stop(); pulseNode.removeStyle('background-blacken'); pulseNode.removeStyle('border-width'); pulseNode.removeStyle('border-opacity'); }catch(e){} pulseNode=null; }
}
function reset(){
  cy.nodes().stop(); cy.edges().stop();
  cy.elements().removeClass('dim lbl focus');
  cy.nodes().forEach(n=>n.animate({style:{'width':n.data('base'),'height':n.data('base')}},{duration:220}));
}
function spreadOut(focusNode){
  // Keep the layout STABLE — do NOT reposition nodes (that lost context on every click).
  // On a PHONE, do NOT re-fit the neighbourhood (that read as an unwanted zoom-out on every tap):
  // just pan to center the tapped node and keep the current zoom. On desktop, frame the cluster.
  if(isMobile()){ if(focusNode&&focusNode.length) cy.animate({center:{eles:focusNode}},{duration:300,easing:'ease-out',queue:false}); return; }
  fitCluster(focusNode);
}
function fitCluster(focusNode){ fitInView(focusNode.neighborhood().add(focusNode)); }
// Fit `eles` into the area NOT covered by the side panel (right) or search bar (bottom).
// When matches are scattered far apart, fitting their full bounding box zooms everything
// down to specks. If `anchor` (the top result) is given, we instead keep a legible zoom
// and center on the anchor — the other scattered results stay reachable via the panel.
const MIN_LEGIBLE_Z=0.42;
function fitInView(eles, anchor){
  if(!eles||eles.length===0) return;
  const bb=eles.boundingBox();
  const pnl=document.getElementById('panel'), panelShown=pnl.classList.contains('show');
  const top=40, left=40, right=cy.width()-(panelShown?(pnl.offsetWidth+34):24), bottom=cy.height()-110;
  const availW=Math.max(140,right-left), availH=Math.max(140,bottom-top);
  const cxS=(left+right)/2, cyS=(top+bottom)/2;
  let z=Math.min(availW/Math.max(bb.w,1), availH/Math.max(bb.h,1), 1.7);
  if(z<MIN_LEGIBLE_Z && anchor && anchor.length){
    // The spread is bigger than the floor lets us fit whole — show as much of the STRUCTURE as we can
    // at the legible floor, centred on the bounding box (NOT zoomed-in on the anchor, which read as a
    // cramped single-node view). The user sees a roomy graph; pan/zoom to explore the rest.
    z=MIN_LEGIBLE_Z;
    cy.animate({zoom:z, pan:{x:cxS-z*(bb.x1+bb.w/2), y:cyS-z*(bb.y1+bb.h/2)}},{duration:340,easing:'ease-out'});
    return;
  }
  cy.animate({zoom:z, pan:{x:cxS-z*(bb.x1+bb.w/2), y:cyS-z*(bb.y1+bb.h/2)}},{duration:340,easing:'ease-out'});
}

// Flowing "moving lines" on the active connections (marching dashes).
let flowEdges=null, flowRAF=null, dashOff=0;
function startFlow(edges){
  stopFlow(); if(!edges||edges.length===0) return; flowEdges=edges;
  edges.style({'line-style':'dashed','line-dash-pattern':[7,5]});
  (function tick(){ if(!flowEdges) return; dashOff-=0.7; flowEdges.style('line-dash-offset',dashOff); flowRAF=requestAnimationFrame(tick); })();
}
function stopFlow(){
  if(flowRAF){ cancelAnimationFrame(flowRAF); flowRAF=null; }
  if(flowEdges){ try{ flowEdges.style('line-style','solid'); flowEdges.removeStyle('line-dash-offset'); flowEdges.removeStyle('line-dash-pattern'); }catch(e){} flowEdges=null; }
}
function restoreLayout(){
  if(!moved) return; moved=false;
  cy.nodes().forEach(n=>{ const p=n.scratch('_p'); if(p) n.animate({position:{x:p.x,y:p.y}},{duration:480,easing:'ease-out'}); });
}
// Size a collection by a value function, normalised min->max so the spread is clearly visible.
function applySizes(coll, valOf){
  const vals=coll.map(valOf).filter(v=>v>0);
  const mn=vals.length?Math.min(...vals):0, mx=vals.length?Math.max(...vals):1, span=(mx-mn)||1;
  coll.forEach(n=>{ const v=valOf(n); const z = v>0 ? 18+40*((v-mn)/span) : 12;
    n.animate({style:{'width':z,'height':z}},{duration:300,queue:false}); });
}
function relationshipSizer(node){
  const w={}; node.connectedEdges().forEach(e=>{ const o=e.source().id()===node.id()?e.target():e.source(); w[o.id()]=e.data('w'); });
  applySizes(node.neighborhood('node'), n=>w[n.id()]||0);
}
function querySizer(scores){ return node=>applySizes(node.neighborhood('node'), n=>scores[n.id()]||0); }
function focusCluster(node, sizer){
  cy.nodes().stop(true); cy.edges().stop(true);      // stop AND clear queue -> no replay / pop
  cy.elements().removeClass('dim lbl focus');
  const nbrs=node.neighborhood().add(node);
  cy.elements().difference(nbrs).addClass('dim');
  cy.nodes().difference(nbrs).forEach(n=>n.style({'width':n.data('base'),'height':n.data('base')}));  // others -> base instantly
  node.addClass('focus'); node.connectedEdges().addClass('lbl');
  sizer(node);                                       // size the cluster ONCE (normalised)
  node.animate({style:{'width':64,'height':64}},{duration:300,queue:false});  // anchor stays biggest
  spreadOut(node);
  showScope(node);
}
// ---------- navigation history ----------
// Every view (a focused node, a global result set, a within-cluster result set, or
// home) is captured as a re-appliable descriptor. Navigating forward pushes the
// current view; Back pops and re-applies it, restoring the exact layout + selection.
function navTo(next){ if(focusMode) setFocus(false); navStack.push(view); view=next; applyView(view); }
// Back ALWAYS returns to the FIRST search list in the history (the original results), not just one
// step — so you never have to click Back repeatedly to escape a chain of node hops. If there's no
// earlier search in the stack, fall back to the most recent meaningful (non-home) view. When nothing
// is behind the current view, backBtn() returns '' so the button never shows as a dead end.
function _isSearchView(v){ return v && (v.t==='global'||v.t==='scoped'||v.t==='results'||v.t==='deep'||v.t==='extract'); }
function _backTargetIdx(){
  for(let i=0;i<navStack.length;i++){ if(_isSearchView(navStack[i])) return i; }   // first search list = all the way back
  for(let i=navStack.length-1;i>=0;i--){ if(navStack[i] && navStack[i].t!=='home') return i; }  // else nearest real view
  return -1;
}
function goBack(){ const i=_backTargetIdx(); if(i<0) return; const target=navStack[i]; navStack=navStack.slice(0,i); view=target; applyView(view); }
function backBtn(){ return _backTargetIdx()>=0 ? '<button class="backbtn" onclick="goBack()">‹ Back</button>' : ''; }
function applyView(v){
  if(_isSearchView(v)) lastResultsView=v;   // remember it so Reopen can return to the last results
  if(v.t==='node') applyNode(v.id);
  else if(v.t==='global') applyGlobal(v);
  else if(v.t==='scoped') applyScoped(v);
  else if(v.t==='results') applyResults(v);
  else if(v.t==='deep') applyDeepView(v);
  else if(v.t==='extract') applyExtractView(v);
  else applyHome();
}
// Restore a GROW results view (Back from a clicked result returns here). Grow results aren't a
// re-runnable query, so we replay the stored cards + re-highlight the grown nodes on the graph.
function applyResults(v){
  RES={items:(v.items||[]).slice(), title:v.title||'Results', page:0, per:RES_PER_PAGE, dated:v.dated||null};
  renderResults();
  const ids=(v.ids||[]).filter(id=>cy.getElementById(id).length);
  if(ids.length){ cy.elements().removeClass('focus lbl dim'); const set=applyGrowHighlight(ids);
    fitInView((set&&set.length)?set:cy.collection().union(cy.getElementById(ids[0])), cy.getElementById(ids[0])); }
  if(v.q) loadAnswer(v.q);   // re-show the featured-snippet answer (embed is cached → fast)
}
async function applyNode(id){ locked=id; if(lodMode) await expandNeighbors(id); const n=cy.getElementById(id); focusCluster(n, relationshipSizer); showNode(id); }
function setScope(node){
  if(view.t==='node' && view.id===node.id()){ applyNode(node.id()); return; }  // re-tap, no dupe history
  navTo({t:'node', id:node.id()});
}
function applyHome(){
  const wasMoved=moved;
  locked=null; stopPulse(); stopFlow(); reset(); hidePanel(); hideScope(); restoreLayout();
  setTimeout(()=>cy.animate({fit:{eles:cy.nodes(),padding:50}},{duration:450,easing:'ease-out'}), wasMoved?440:0);
  document.getElementById('q').value=''; document.getElementById('qclear').classList.remove('show');
}
function clearScope(){ stopReason(); cy.elements().removeClass('rkeep rpath'); navStack=[]; view={t:'home'}; applyHome(); }   // background tap / chip ✕ = fresh start
// Context row above the bar shows scope + selection chips, so they never shrink the input.
function syncCtx(){
  const sc=document.getElementById('scope'), se=document.getElementById('selchip'), cb=document.getElementById('ctxbar');
  if(!cb) return;
  const on=(sc&&sc.style.display!=='none')||(se&&se.classList.contains('show'));
  cb.style.display=on?'flex':'none';
  document.body.classList.toggle('chips-open', !!on);   // lift the Reopen pill above the chips (mobile)
}
function showScope(node){
  const c=document.getElementById('scope'); c.style.display='inline-flex';
  c.innerHTML='<span style="width:8px;height:8px;border-radius:50%;display:inline-block;background:'+colorFor(node.data('topic'))+'"></span> '
    +esc(node.data('label')||node.data('topic')||'cluster')+' <span class="x" title="New search">✕</span>';
  c.querySelector('.x').onclick=e=>{ e.stopPropagation(); clearScope(); };
  phStop(); document.getElementById('q').placeholder='Search within this cluster…'; syncCtx();
}
function hideScope(){ document.getElementById('scope').style.display='none';
  phStart(); syncCtx(); }
async function showNode(id){
  const node0=cy.getElementById(id);
  startPulse(node0);   // continuous pulse on the referred node until the next one
  const p=document.getElementById('panel'); p.classList.add('show');
  // Instant preview from data ALREADY in the graph (label + snippet) — no blank "loading" flash
  // while we fetch the full node. For a freshly-grown shallow node this snippet IS its answer, so
  // the user sees meaningful content immediately even while background enrichment is still running.
  const _pl=(node0&&node0.length)?(node0.data('label')||node0.data('topic')||'Node'):'Node';
  const _ps=(node0&&node0.length)?(node0.data('snippet')||''):'';
  // Source link shown IMMEDIATELY from graph data — so a freshly-grown node (enrichment still running)
  // always has its clickable source, not just after the detail fetch resolves.
  const _psrc=(node0&&node0.length)?(node0.data('source_url')||''):'';
  const _pdom=_psrc?domainOf(_psrc):'';
  const _plink=_pdom?('<div class="rlink" style="margin-top:12px"><img src="'+esc(favicon(_pdom))+'" onerror="this.style.display=\\'none\\'">'
    +'<a href="'+esc(safeUrl(_psrc))+'" target="_blank" rel="noopener">'+esc(_pdom)+' ↗</a></div>'):'';
  p.innerHTML=backBtn()+'<h3>'+esc(_pl)+'</h3>'+(_ps?'<div class="ans">'+esc(_ps)+'</div>':'')+_plink
    +'<p class="muted" style="font-size:12px;margin-top:8px">loading details…</p>';
  try{ const _r=await fetch('/brain/nodes/'+id,{credentials:'same-origin'});
    if(!_r.ok){
      // HONEST failure copy — a 404 here means the node was refreshed/removed AFTER its card was shown
      // (snippet-first grow + background dead-link/dedup removal), or it is out of this viewer's scope.
      // Previously the error body parsed as a node and rendered the misleading "Internal node" line.
      p.innerHTML=backBtn()+'<h3>'+esc(_pl)+'</h3>'+(_ps?'<div class="ans">'+esc(_ps)+'</div>':'')+_plink
        +'<div class="muted" style="margin-top:12px">'+(_r.status===404
          ?'This result was just refreshed or removed — re-run the search for the latest version.'
          :'Could not load details ('+_r.status+') — try again.')+'</div>';
      return; }
    const n=await _r.json();
    // Source shown like a search result: favicon + page name (domain), as an open link.
    // Extracted items link to the RECORD's own page (the product/post), not the listing
    // page it was pulled from — "click the shoe, land on the shoe".
    const _iu=(n.extract&&n.extract.item_url)||'';
    const _lurl=_iu||n.source_url;
    const _dom = _lurl ? domainOf(_lurl) : '';
    const link = _lurl
      ? '<div class="rlink" style="margin-top:14px"><img src="'+esc(favicon(_dom))+'" onerror="this.style.display=\\'none\\'">'
        +'<a href="'+esc(safeUrl(_lurl))+'" target="_blank" rel="noopener">'+esc(_dom||_lurl)+' ↗</a>'
        +((_iu&&n.source_url&&_iu!==n.source_url)?(' <a href="'+esc(safeUrl(n.source_url))+'" target="_blank" rel="noopener" class="extgo" style="margin-left:8px">from listing ↗</a>'):'')
        +'</div>'
      : '<div class="muted" style="margin-top:12px">Internal node — no external source.</div>';
    const node=cy.getElementById(id); let rel='';
    if(node && node.length){
      const items=node.connectedEdges().map(e=>{ const o=e.source().id()===id?e.target():e.source();
        return {id:o.id(),label:(o.data('label')||o.data('topic')||''),snippet:o.data('snippet')||'',score:e.data('w')}; })
        .sort((a,b)=>b.score-a.score).slice(0,6);
      if(items.length) rel='<div class="rel"><div class="muted" style="margin:14px 0 4px">Related (contribution) — hover to locate, click to open</div>'
        +items.map(it=>'<div class="relrow" data-id="'+it.id+'"><div class="rmain"><span class="rlabel">'+esc(it.label)+'</span>'
          +(it.snippet?'<div class="rsnippet">'+esc(clip(it.snippet,140))+'</div>':'')+'</div>'
          +'<b>'+it.score.toFixed(2)+'</b></div>').join('')+'</div>';
    }
    const cl=(node&&node.length)?node.data('cluster'):'', cen=(node&&node.length)?(+node.data('cen')||0):0;
    // The question is the brain's match key — secret sauce, never shown. Title = label/topic; body = answer.
    const evq = n.evidence ? '<div class="rev" title="Verbatim quote from the source">“'+esc(n.evidence)+'”</div>' : '';
    // Trust badges (NH4 canonical/endorsed, MH2 staleness / last-verified).
    let badges='';
    if(n.canonical) badges+='<span class="nbadge canonical">◆ Canonical</span>';
    if(n.endorsed) badges+='<span class="nbadge endorsed">★ Endorsed</span>';
    if(n.stale) badges+='<span class="nbadge stale">⏳ Stale'+(n.last_verified_at?(' · '+fmtDate(n.last_verified_at)):'')+'</span>';
    else if(n.last_verified_at) badges+='<span class="nbadge verified">✓ Verified '+fmtDate(n.last_verified_at)+'</span>';
    const badgeRow = badges?('<div style="margin:2px 0">'+badges+'</div>'):'';
    // Author byline (attribution: contributed knowledge carries who published it).
    let byline='';
    if(n.author && n.author.name){
      const a=n.author;
      const who=a.profile_url?('<a href="'+esc(safeUrl(a.profile_url))+'" target="_blank" rel="noopener">'+esc(a.name)+'</a>'):esc(a.name);
      let abadges='';
      if(a.verified) abadges+=' <span class="nbadge linkedin" title="Identity verified via LinkedIn sign-in">in Verified</span>';
      if(a.accredited) abadges+=' <span class="nbadge accredited" title="Accredited author — highest authority tier">Accredited</span>';
      byline='<div class="nbyline">By '+who+(a.credentials?(' · '+esc(a.credentials)):'')+abadges+'</div>';
    }
    // Modality chips (NH7) — non-text modalities present on the node.
    const mods=(n.modalities||[]).filter(m=>m&&m!=='text');
    const modRow = mods.length?('<div style="margin:2px 0">'+mods.map(m=>'<span class="modchip">◧ '+esc(m)+'</span>').join('')+'</div>'):'';
    // Conflicts (MH4) — nodes linked by a 'contradicts' edge, derived from the graph.
    let confl='';
    if(node && node.length){
      const cf=node.connectedEdges().filter(e=>e.data('type')==='contradicts').map(e=>{ const o=e.source().id()===id?e.target():e.source();
        return {id:o.id(),label:(o.data('label')||o.data('topic')||''),snippet:o.data('snippet')||''}; });
      if(cf.length) confl='<div class="conflicts"><div class="chead">⚠ Conflicts ('+cf.length+') — resolve by authority &amp; recency</div>'
        +cf.map(c=>'<div class="relrow" data-id="'+c.id+'"><div class="rmain"><span class="rlabel">'+esc(c.label)+'</span>'
          +(c.snippet?'<div class="rsnippet">'+esc(clip(c.snippet,120))+'</div>':'')+'</div></div>').join('')+'</div>';
    }
    // Action surface (MH3 feedback, MH1 visibility, NH4 endorse/canonical). Auth-gated.
    let actions='';
    if(authed()){
      let row='<button class="nbtn" id="act-flag">⚑ Flag</button>';
      if(n.can_edit){
        row+='<button class="nbtn" id="act-fix">↻ Fix</button>'
          +'<button class="nbtn" id="act-vis">👁 Visibility</button>'
          +'<button class="nbtn danger" id="act-del">🗑 Remove</button>';
      }
      row+='<button class="nbtn" id="act-endorse">★ Endorse</button>'
        +'<button class="nbtn" id="act-canon">'+(n.canonical?'◆ Unpin':'◆ Pin canonical')+'</button>';
      actions='<div class="nactions">'+row+'</div>'
        +'<div class="nform" id="flagform"><label>Reason</label>'
        +'<select id="flagreason"><option value="wrong">Wrong / inaccurate</option><option value="stale">Out of date</option>'
        +'<option value="duplicate">Duplicate</option><option value="offensive">Offensive</option></select>'
        +'<label>Detail (optional)</label><textarea id="flagdetail" placeholder="What is wrong?"></textarea>'
        +'<div class="frow"><button class="nbtn primary" id="flagsubmit">Submit flag</button></div></div>';
      if(n.can_edit){
        actions+='<div class="nform" id="visform"><label>Visibility</label>'
          +'<select id="visval"><option value="public"'+(n.visibility==='public'?' selected':'')+'>Public — shared web brain</option>'
          +'<option value="company"'+(n.visibility==='company'?' selected':'')+'>Company only</option>'
          +'<option value="role"'+(n.visibility==='role'?' selected':'')+'>Role-scoped</option></select>'
          +'<label class="chk"><input type="checkbox" id="visanon"> Anonymize (strip company/author provenance)</label>'
          +'<div class="frow"><button class="nbtn primary" id="vissubmit">Apply</button></div></div>';
      }
    } else {
      actions='<div class="nactions"><span class="muted" style="font-size:12px">Sign in to flag, edit or endorse this node.</span></div>';
    }
    // Extract-mode surfaces on the node pane: media carousel (source-page images + inline video),
    // structured chips on extracted items (price/rating/author — field presence decides), and the
    // extract button with the page's own taught verb ("Start shopping" / "Extract reviews" / …).
    const _x=n.extract||{};
    const media=(typeof extMediaHtml==='function')?extMediaHtml(n.image_urls, _x.videos, 'nodemedia'):'';
    let extChips='';
    if(_x.price!=null) extChips+='<span class="extchip">'+esc(ccyPrice(_x.currency, _x.price))+'</span>';
    if(_x.rating!=null) extChips+='<span class="extmeta">★ '+(+_x.rating).toFixed(1)+(_x.review_count?(' ('+_x.review_count+')'):'')+'</span>';
    if(_x.author||_x.date) extChips+='<span class="extmeta">'+esc([_x.author?clip(_x.author,30):'',_x.date?String(_x.date).slice(0,10):''].filter(Boolean).join(' · '))+'</span>';
    // (item_url is the pane's MAIN source link now — no duplicate chip here)
    const extChipRow=extChips?('<div class="extrow" style="margin:6px 0 2px">'+extChips+'</div>'):'';
    const extBtn=n.source_url?('<div class="drcta" style="margin:12px 0 2px"><button type="button" class="cdrbtn" id="extgonode">'
      +_svg(_P.extract,14)+'<span>'+esc(_x.page_verb||'Extract page data')+'</span></button>'
      +'<span class="cdrhint">pull every record on this page — free</span></div>'):'';
    p.innerHTML=backBtn()+'<h3>'+esc(n.label||n.topic||'Node')+'</h3>'
      +'<div><span class="pill"><span class="dot" style="background:'+colorFor(cl||n.topic||'')+'"></span>'+esc(cl||n.topic||'')+'</span>'
      +(n.origin==='sponsored'
          ?'<span class="pill" style="background:#f59e0b;color:#111;font-weight:800">Sponsored</span>'
          :'<span class="pill">'+esc(n.origin)+'</span>')
      +(cen>0?'<span class="pill" title="Graph centrality (PageRank) — how central this node is to the brain">◆ influence '+cen.toFixed(2)+'</span>':'')+'</div>'
      + byline + badgeRow + modRow + extChipRow + media
      +'<div class="ans">'+esc(n.answer)+'</div>'
      + evq
      + link
      + extBtn
      +((n.entities&&n.entities.length)?'<div class="ents">entities: '+n.entities.map(esc).join(' · ')+'</div>':'')
      + confl
      + rel
      + actions;
    if(typeof extWireMedia==='function') extWireMedia(p);
    const _xb=document.getElementById('extgonode');
    if(_xb) _xb.addEventListener('click',()=>extractPage(n.source_url, id));
    // Related/conflict rows: hover highlights that node in the graph, click opens it (with Back).
    p.querySelectorAll('.relrow').forEach(el=>{ const rid=el.getAttribute('data-id');
      el.addEventListener('mouseenter',()=>relHiOn(rid));
      el.addEventListener('mouseleave',()=>relHiOff(rid));
      el.addEventListener('click',()=>{ relHiOff(rid); pickNode(rid); }); });
    wireNodeActions(id, n);
    // On-click INSTANT enrichment: a freshly-grown SHALLOW node (no LLM-completed fields yet, but has
    // a source) is deepened on the spot — scrape its page + extract — and swapped for the rich node.
    // Skipped in RAW mode: raw nodes ALREADY hold the full cleaned page text, so there's nothing to
    // deepen and we never pay a per-node LLM (the whole point of raw mode — intelligence is read-time).
    if(GROW_MODE!=='raw' && !(n.llm_completed_fields&&n.llm_completed_fields.length) && n.source_url) maybeEnrich(id);
  }catch(e){ p.innerHTML=backBtn()+'<p class="muted">Could not load node.</p>'; }
}
const enriching=new Set();
function _openRich(rid){ ensureLoaded([rid]).then(()=>{ const nn=cy.getElementById(rid);
  if(nn&&nn.length) setScope(nn); else showNode(rid); }); }
// On-click enrichment is async: the endpoint fires the (slow) scrape+extract in the background and
// returns immediately; we show a spinner and POLL the node's superseded_by, swapping in the rich node
// when it's ready. The full snippet + source link already show instantly, so this only upgrades depth.
async function maybeEnrich(id){
  if(enriching.has(id)) return; enriching.add(id);
  const p=document.getElementById('panel');
  const note=document.createElement('div'); note.className='muted enrich-note';
  note.style.cssText='font-size:12px;margin-top:10px;display:flex;align-items:center;gap:8px';
  note.innerHTML='<span class="espin"></span> Deepening this node from its source…';
  const ans=p.querySelector('.ans'); if(ans&&ans.parentNode) ans.parentNode.insertBefore(note, ans.nextSibling); else p.appendChild(note);
  try{
    const r=await apiSend('POST','/brain/nodes/'+id+'/enrich',{});
    if(r && r.status==='ready'){
      if(r.qa_id && r.qa_id!==id) _openRich(r.qa_id);          // already deepened → open the rich node
      else { const nt=p.querySelector('.enrich-note'); if(nt) nt.remove(); }   // nothing to deepen
      return;
    }
    for(let i=0;i<30;i++){                                     // poll up to ~2min while it deepens
      await new Promise(res=>setTimeout(res,4000));
      if(view.t!=='node' || view.id!==id) return;             // user moved on → stop polling
      let n; try{ n=await (await fetch(withToken('/brain/nodes/'+id))).json(); }catch(e){ continue; }
      if(n && n.superseded_by){ _openRich(n.superseded_by); return; }
    }
    const nt=p.querySelector('.enrich-note'); if(nt) nt.innerHTML='Still deepening in the background — reopen shortly for the full node.';
  }catch(e){ const nt=p.querySelector('.enrich-note'); if(nt) nt.textContent='Could not deepen this node right now.'; }
  finally{ enriching.delete(id); }
}
// ---- node-detail actions: feedback (MH3), visibility (MH1), endorse/canonical (NH4) ----
function fmtDate(s){ try{ return new Date(s).toLocaleDateString(); }catch(e){ return ''; } }
// IMPORTANT: the brain sits behind nginx HTTP Basic Auth (the access gate). The browser sends
// those gate credentials in the `Authorization` header automatically. So we must NOT put our JWT
// in `Authorization` (it would overwrite the Basic creds → nginx 401 → endless native sign-in
// prompt). The JWT rides as a ?token= query param instead (the backend reads both).
function authHeaders(json){ return json?{'Content-Type':'application/json'}:{}; }
// Standalone: auth rides the HttpOnly cookie (all fetches use credentials:'same-origin'), so the
// URL stays clean — no token in the querystring/logs. Embed: append the parent token as before.
function withToken(url){ const t=authToken(); if(!t) return url; return url+(url.indexOf('?')>=0?'&':'?')+'token='+encodeURIComponent(t); }
async function apiSend(method,url,body){
  const opt={method, headers:authHeaders(body!=null), credentials:'same-origin'};
  if(body!=null) opt.body=JSON.stringify(body);
  const r=await fetch(withToken(url),opt);
  if(!r.ok){ let d=''; try{ d=(await r.json()).detail; }catch(e){} const er=new Error(d||('HTTP '+r.status)); er.status=r.status; throw er; }
  try{ return await r.json(); }catch(e){ return {}; }
}
function actErr(e){
  if(e.status===401){ if(typeof clearSession==='function') clearSession(); ME=null; if(typeof updateAuthUI==='function') updateAuthUI();
    if(typeof openAuth==='function') openAuth('signin'); setStat('session expired — please sign in again'); return; }
  if(e.status===402){ if(typeof openUpsell==='function') openUpsell(); setStat('AI is not set up on this install'); return; }
  setStat(e.status===403?'not permitted (admin only)':(e.message||'action failed'));
}
function wireNodeActions(id,n){
  const $=s=>document.getElementById(s), tog=el=>{ if(el) el.classList.toggle('show'); };
  const on=(eid,fn)=>{ const el=$(eid); if(el) el.addEventListener('click',fn); };
  on('act-flag',()=>tog($('flagform')));
  on('act-vis',()=>tog($('visform')));
  on('flagsubmit',async()=>{ try{ await apiSend('POST','/brain/nodes/'+id+'/flag',{reason:$('flagreason').value,detail:$('flagdetail').value||null});
    setStat('flag submitted — thanks'); tog($('flagform')); }catch(e){ actErr(e); } });
  on('act-fix',async()=>{ setStat('regenerating…'); try{ await apiSend('POST','/brain/nodes/'+id+'/regenerate'); setStat('node regenerated'); showNode(id); }catch(e){ actErr(e); } });
  on('act-del',async()=>{ if(!confirm('Remove this node from the brain?')) return;
    try{ await apiSend('DELETE','/brain/nodes/'+id); setStat('node removed'); hidePanel(); boot(); }catch(e){ actErr(e); } });
  on('vissubmit',async()=>{ try{ await apiSend('PATCH','/brain/nodes/'+id+'/visibility',{visibility:$('visval').value,anonymize:$('visanon').checked});
    setStat('visibility updated'); tog($('visform')); showNode(id); }catch(e){ actErr(e); } });
  on('act-endorse',async()=>{ try{ await apiSend('POST','/brain/nodes/'+id+'/endorse'); setStat('endorsed'); showNode(id); }catch(e){ actErr(e); } });
  on('act-canon',async()=>{ try{ await apiSend('POST','/brain/nodes/'+id+'/canonical',{value:!n.canonical}); setStat(n.canonical?'unpinned':'pinned canonical'); showNode(id); }catch(e){ actErr(e); } });
}
// Transient highlight of a related node on hover (ring + gentle grow), restored on leave.
// Contrast-aware highlight color. A fixed blue ring is invisible on the (very common) blue/
// purple/sky cluster fills, so we pick whichever accent — warm amber or cool blue — sits
// farthest from the node's own fill, then back it with a translucent halo (overlay) that pops
// against the BACKGROUND regardless of fill. Halo + contrasting border = visible on any node.
const HI_WARM='#ff8f00', HI_COOL='#3b6cf6';
function _rgb(c){ c=(c||'').trim();
  if(c[0]==='#'){ if(c.length===4) c='#'+c[1]+c[1]+c[2]+c[2]+c[3]+c[3];
    return [parseInt(c.slice(1,3),16),parseInt(c.slice(3,5),16),parseInt(c.slice(5,7),16)]; }
  const m=c.match(/\\d+/g); return m?m.slice(0,3).map(Number):[136,136,136]; }
function _dist(a,b){ return Math.hypot(a[0]-b[0],a[1]-b[1],a[2]-b[2]); }
function hiColorFor(n){ let f; try{ f=_rgb(n.style('background-color')); }catch(e){ f=[136,136,136]; }
  return _dist(f,_rgb(HI_WARM))>=_dist(f,_rgb(HI_COOL)) ? HI_WARM : HI_COOL; }
function _hiOn(n){ const c=hiColorFor(n);
  n.style({'border-color':c,'border-width':6,'border-opacity':1,
    'overlay-color':c,'overlay-opacity':.26,'overlay-padding':8}); }
function _hiOff(n){ n.removeStyle('overlay-color'); n.removeStyle('overlay-opacity'); n.removeStyle('overlay-padding');
  if(!n.hasClass('focus')) n.style({'border-color':'#ffffff','border-width':2,'border-opacity':1}); }
function relHiOn(id){ const n=cy.getElementById(id); if(!n||!n.length) return; _hiOn(n); }
function relHiOff(id){ const n=cy.getElementById(id); if(!n||!n.length) return; _hiOff(n); }
// Hover a node REFERENCE (search result / citation / chat source) → spotlight that node on the
// graph. Un-dims it so it pops even over a dimmed field, then restores on mouse-leave.
function refHiOn(id){ if(!cy) return; const n=cy.getElementById(id); if(!n||!n.length) return;
  n.scratch('_refdim', n.hasClass('dim')); n.removeClass('dim'); _hiOn(n); }
function refHiOff(id){ if(!cy) return; const n=cy.getElementById(id); if(!n||!n.length) return;
  if(n.scratch('_refdim')) n.addClass('dim'); _hiOff(n); }
function wireRefHover(scope, sel){ (scope||document).querySelectorAll(sel).forEach(el=>{ const id=el.getAttribute('data-id');
  if(!id) return; el.addEventListener('mouseenter',()=>refHiOn(id)); el.addEventListener('mouseleave',()=>refHiOff(id)); }); }
function hidePanel(){ document.getElementById('panel').classList.remove('show'); }
function setStat(t){ const s=document.getElementById('stat'); s.textContent=t; s.classList.add('show'); }

// Side-panel list of search results; click a row to open that node. Paginated.
const RES_PER_PAGE=20;   // results per page in the list panel
let RES={items:[],title:'',page:0,per:RES_PER_PAGE,dated:null,datedCites:[],site:null};
function showResults(items, title, dated){ RES={items,title,page:0,per:RES_PER_PAGE,dated:dated||RES.dated||null,datedCites:RES.datedCites||[],site:RES.site||null}; renderResults(); }
// ---- Content-type classification (sector-agnostic, client-side from url+label+kind) so results can
// be filtered: directories (Yelp/aggregator listicles) and forums (Reddit/Q&A) are the noise users
// most want to tick off, distinct from shops/articles/reviews. No hardcoded SECTORS — only universal
// web-structure signals (domain class, URL path shape, title patterns, schema kind). ----
const CT_LABEL={shop:'Stores',product:'Stores',directory:'Directories',forum:'Forums',review:'Reviews',
  article:'Articles',video:'Videos',profile:'Profiles',event:'Events',job:'Jobs',recipe:'Recipes',page:'Other'};
const CT_ORDER=['shop','product','review','article','profile','video','event','job','recipe','directory','forum','page'];
const _CT_AGG=new Set(['yelp','yellowpages','tripadvisor','tiendeo','openinghours','foursquare','bbb','angi',
  'thumbtack','houzz','zomato','opentable','trustpilot','glassdoor','indeed','cylex','n49','goldbook','canpages','yola']);
const _CT_FORUM=new Set(['reddit','quora','stackexchange','stackoverflow','discourse','ycombinator','producthunt','substack']);
function _regHost(url){ try{ const u=new URL(url); const p=u.hostname.toLowerCase().replace(/^www\\./,'').split('.').filter(Boolean);
  return {reg:(p.length>=2?p[p.length-2]:p[0])||'', path:u.pathname||''}; }catch(e){ return {reg:'',path:''}; } }
// "2026-07-08" (+precision 'day'|'month') → "Jul 8, 2026" / "Jul 2026". Manual split — never
// new Date('yyyy-mm-dd') (UTC parse shifts the day in western timezones).
function fmtContentDate(iso, prec){
  const p=(iso||'').split('-'); if(p.length<3) return '';
  const M=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
  const mo=M[(+p[1])-1]||''; if(!mo) return '';
  return prec==='day' ? (mo+' '+(+p[2])+', '+p[0]) : (mo+' '+p[0]);
}
function nodeContentType(url, label, ekind){
  ekind=(ekind||'').toLowerCase(); const rh=_regHost(url||''); const reg=rh.reg, path=rh.path, lab=label||'';
  // 1) FORUM — a discussion/Q&A site or thread.
  if(ekind==='discussion'||_CT_FORUM.has(reg)||/\\/(r|comments|thread|threads|forum|forums|questions?|topic|discussion|posts?)\\//i.test(path)||/:\\s*r\\//i.test(lab)) return 'forum';
  // 2) STORE — a place to buy: a single BUSINESS profile (/biz//place//profile/, e.g. a Yelp
  //    business) OR a retailer PRODUCT / CATEGORY page. Checked BEFORE directory, so a Yelp /biz/
  //    page is a store, not the directory it lives on.
  if(ekind==='product'||/\\/(biz|place|profile|pdp|product|products|dp|item|sku|buy|shop|cat|category|collections?)(\\/|\\.|-|\\?|=|$)/i.test(path)) return 'shop';
  // 3) DIRECTORY — a search/listing page or a ranked listicle that ENUMERATES businesses.
  if(ekind==='listing'||_CT_AGG.has(reg)||/\\/(search|find|directory|browse|listing|maps)s?(\\/|\\?|$)/i.test(path)||/\\b(top\\s*\\d+|best\\b.*\\b(in|near)\\b|directory|listings?|stores?\\s+(in|near)|locations?|near\\s+(you|me)|store\\s+lo(cator)?|find a)\\b/i.test(lab)) return 'directory';
  // 4) schema.org kinds, then question-shaped labels, then the catch-all.
  if(['review','article','video','profile','event','job','recipe'].indexOf(ekind)>=0) return ekind;
  if(/^(how|what|why|when|where|which|who|is|are|do|does|can|should)\\b.*\\?|\\?\\s*$/i.test(lab)) return 'forum';
  return 'page';
}
// Where a result without a web page came from, with an icon in place of a favicon.
function internalSource(it){
  let o = it.origin || '';
  try { if(!o && cy && it.id){ const n = cy.getElementById(it.id); if(n && n.length) o = n.data('origin') || ''; } } catch(e){}
  const SRC = {
    company: ['Company document', '<path d="M4 2.5h6l3 3v8a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1v-10a1 1 0 0 1 1-1z"/><path d="M9.5 2.5v3h3M5.5 9h5M5.5 11.5h3.5"/>'],
    user_accredited: ["A colleague's research", '<circle cx="8" cy="5.5" r="2.5"/><path d="M3 14c.6-2.6 2.6-4 5-4s4.4 1.4 5 4"/>'],
    user_public: ['Shared by a member', '<circle cx="8" cy="5.5" r="2.5"/><path d="M3 14c.6-2.6 2.6-4 5-4s4.4 1.4 5 4"/>'],
  };
  const s = SRC[o]; if(!s) return '';
  return '<div class="rlink rint"><svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'+s[1]+'</svg><span>'+s[0]+'</span></div>';
}
function resultRow(it, gi){
  const tag = it.match ? '<span class="mtag '+esc(it.match)+'">'+(it.match==='semantic'?'semantic':'exact')+'</span>' : '';
  // Trust badges on the row (NH4 canonical/endorsed, MH2 staleness).
  let rb='';
  // Sponsored ad result — unmistakably badged (trust: never disguised as organic, ads Phase 1).
  if(it.sponsored) rb+='<span class="rbadge sponsored" style="background:#f59e0b;color:#111;font-weight:700">Sponsored</span>';
  if(it.canonical) rb+='<span class="rbadge canonical">canonical</span>';
  if(it.endorsed) rb+='<span class="rbadge endorsed">endorsed</span>';
  if(it.stale) rb+='<span class="rbadge stale">stale</span>';
  // The matched question + why it matched — makes semantic hits (e.g. "returns"→"refunds") legible.
  // Question is the secret-sauce match key — never displayed. Show only the match tag + badges.
  const q = (tag||rb) ? '<div class="rsub">'+tag+rb+'</div>' : '';
  // Featured-snippet: the precise answer sentence(s) up front, full answer behind "show full
  // answer" (extractive, zero-LLM). Falls back to the Google-style context preview when no
  // highlight was computed (results beyond the top page).
  // Google-style CONTENT date prefix ("Jul 8, 2026 — …") when the server confidently detected
  // the article's own date (body/URL/relative byline — never node timestamps). Omitted if unknown.
  const dchip = it.content_date ? '<span class="rdate">'+esc(fmtContentDate(it.content_date, it.content_date_p))+'</span><span class="rdsep"> — </span>' : '';
  let snip;
  if(it.highlight){
    const hasFull = it.full && it.full.length > it.highlight.length + 4;
    snip = '<div class="rhl">'+dchip+'<span class="rhlt">'+esc(it.highlight)+'</span>'
      +(hasFull?'<span class="rfull" style="display:none">'+esc(it.full)+'</span>'
        +'<span class="rmore" onclick="toggleFull(event,this)">Show full answer</span>':'')+'</div>';
  } else {
    snip = it.snippet ? '<div class="rsnippet">'+dchip+esc(it.snippet)+'</div>' : (dchip?'<div class="rsnippet">'+dchip.replace('<span class="rdsep"> — </span>','')+'</div>':'');
  }
  // Verbatim source quote backing the answer (trust receipt) — shown beneath the snippet.
  const ev = it.evidence ? '<div class="rev" title="Verbatim quote from the source">“'+esc(clip(it.evidence,200))+'”</div>' : '';
  snip = snip + ev;
  // Source link with its favicon, like a search result. Extracted records (products/posts)
  // link to their OWN page (item_url); the listing they came from stays on the Extract button.
  const rurl = it.item_url || it.source_url;
  const dom = rurl ? domainOf(rurl) : '';
  // Sponsored links log a clickthrough (the charged event in later phases) before navigating.
  const lonclick = it.sponsored
    ? "event.stopPropagation();logAdClick("+JSON.stringify(it.adNodeId||null)+","+JSON.stringify(it.campaignId||null)+","+JSON.stringify(it.advertiserId||null)+")"
    : "event.stopPropagation()";
  // Extract-mode entry: pull every record (products/reviews/posts…) off this result's source page.
  // Wired by the list renderers (renderResults/drRenderCards) — no inline handler (URL quoting).
  const extb = it.source_url ? '<button type="button" class="extmini" data-url="'+esc(safeUrl(it.source_url))+'" '
    +'title="Extract every record on this page — zero-AI, free">'+_svg(_P.extract,12)+'<span>Extract</span></button>' : '';
  const link = dom ? '<div class="rlink"><img src="'+esc(favicon(dom))+'" onerror="this.style.display=\\'none\\'">'
    +'<a href="'+esc(safeUrl(rurl))+'" target="_blank" rel="noopener" onclick="'+lonclick+'">'+esc(dom)+' ↗</a>'+extb+'</div>' : '';
  // No web page behind it (an uploaded document, a team post, a colleague's note): still say where it came from.
  const srcline = link || internalSource(it);
  // Real source-page image as a thumbnail (degrades to nothing if the URL is dead).
  const thumb = it.lead_image ? '<img class="rthumb" src="'+esc(it.lead_image)+'" loading="lazy" onerror="this.style.display=\\'none\\'">' : '';
  // Flag the "noise" types inline (directory listicles, forum threads) so it's clear why they surfaced.
  const _ct=it._ct||nodeContentType(it.item_url||it.source_url,it.label,it.kind);
  const ctb=(_ct==='directory'||_ct==='forum')?('<span class="ctbadge '+_ct+'">'+(_ct==='directory'?'Directory':'Forum')+'</span>'):'';
  // Page Partitioning (Phase 4): the paragraph's positional citation tag + "N more from this
  // page" (suppressed same-page siblings; click pulls them onto the graph via structural expand).
  // Positional citation tag ([url8:pX.Y]) is MACHINE-only — never a visible badge. The
  // human-readable "N more from this page" chip stays (it's a feature, not a code).
  const ptag = '';
  const pmore = it.moreFrom ? '<span class="rbadge" style="background:#0f2536;color:#93c5fd;cursor:pointer" onclick="expandFromChip(event,this)" title="Show the other matching paragraphs from this page">+'+Number(it.moreFrom)+' more from this page</span>' : '';
  return '<div class="resrow'+(gi===0?' top':'')+'" data-id="'+it.id+'">'
    +'<span class="dot" style="background:'+colorFor(it.topic||'')+'"></span>'
    +'<div class="rmain"><span class="rlabel">'+esc(it.label||it.topic||'node')+ctb+ptag+pmore+'</span>'+q+snip+srcline+'</div>'
    +thumb+'<b>'+(it.score!=null?Number(it.score).toFixed(2):'')+'</b></div>';
}
// Kept as a no-op so older result markup that calls it stays harmless.
function logAdClick(){ }   // no sponsored results on a self-hosted install
// Ads Phase 3: the banner unit — renders the search response's `banner` winner into the fixed
// chrome region (#adbanner). Dismiss hides banners for the rest of this page session. The
// impression is metered SERVER-side at auction time; this only renders + logs the click.
let _adBannerClosed=false;
function renderAdBanner(b){
  const old=document.getElementById('adbanner'); if(old) old.remove();
  if(!b || !b.headline || _adBannerClosed) return;
  const el=document.createElement('div'); el.id='adbanner';
  el.innerHTML=(b.image_url?'<img class="abimg" src="'+esc(b.image_url)+'" onerror="this.remove()">':'')
    +'<div class="abmain"><span class="abbadge">SPONSORED</span>'
    +'<div class="abhead">'+esc(b.headline)+'</div>'
    +(b.snippet?'<div class="absnip">'+esc(b.snippet)+'</div>':'')+'</div>'
    +'<button type="button" class="abx" title="Hide ads this session" aria-label="Close">'
    +'<svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round"><path d="M18 6 6 18M6 6l12 12"/></svg></button>';
  el.querySelector('.abx').onclick=function(ev){ ev.stopPropagation(); _adBannerClosed=true; el.remove(); };
  el.onclick=function(){
    logAdClick(b.ad_node_id, b.campaign_id, b.advertiser_id, 'banner');
    var _u=safeUrl(b.product_url);   // advertiser-controlled — only http(s), never javascript:/data:
    if(_u){ try{ window.open(_u, '_blank', 'noopener'); }catch(e){} }
  };
  document.body.appendChild(el);
}
// Page Partitioning (Phase 4): "+N more from this page" chip → structural expand of that para
// (siblings by seq + page anchor). Reads the row's data-id — no inline id quoting.
function expandFromChip(ev, el){
  ev.stopPropagation();
  const row = el.closest('.resrow');
  if(row && row.getAttribute('data-id')) expandNeighbors(row.getAttribute('data-id'));
}
// "Show full answer" expander: swap the featured-snippet sentence for the full paragraph.
// stopPropagation so toggling doesn't open the node.
function toggleFull(ev, el){
  ev.stopPropagation();
  const box=el.parentElement, hl=box.querySelector('.rhlt'), full=box.querySelector('.rfull');
  if(!full) return;
  const open=full.style.display!=='none';
  full.style.display=open?'none':'inline'; hl.style.display=open?'inline':'none';
  el.textContent=open?'Show full answer':'Show less';
}
// ===== Site card: a PASTED LINK is answered with the site itself =====
// SECURITY: every field below comes from a page we do not control. Text goes through esc(); every
// URL goes through safeHref() (http(s) ONLY — a site can put `javascript:` in its own href and the
// server already drops those, so this is the second gate); images carry referrerpolicy=no-referrer
// so viewing a card never leaks the viewer's search to the site being looked up.
function safeHref(u){ u=String(u||'').trim();
  // http(s) only, and no character that could end the attribute or start a tag if any escaping
  // upstream of us ever regressed. A real URL percent-encodes all of these anyway.
  return /^https?:\\/\\//i.test(u)&&u.length<2048&&!/[\\s"'<>`\\\\]/.test(u) ? u : ''; }
function siteLink(url,label){ const h=safeHref(url); if(!h) return '';
  const t=String(label||h); return '<a class="sitelink" href="'+esc(h)+'" target="_blank" '
    +'rel="noopener noreferrer nofollow" title="'+esc(h)+'">'+esc(t.length>44?t.slice(0,42)+'…':t)+'</a>'; }
function siteImg(url,cls){ const h=safeHref(url); return h
  ? '<img class="'+cls+'" src="'+esc(h)+'" alt="" loading="lazy" referrerpolicy="no-referrer" '
    +'onerror="this.remove()">' : ''; }
function siteHostLink(url,label){ const h=safeHref(url); if(!h) return esc(label||'');
  return '<a href="'+esc(h)+'" target="_blank" rel="noopener noreferrer nofollow">'+esc(label||h)+'</a>'; }
function siteCardHtml(s){
  if(!s||!s.host) return '';
  const home=safeHref(s.url)||safeHref('https://'+s.host);
  const head='<div class="sitehead">'+siteImg(s.favicon||s.image,'siteico')
    +'<div style="min-width:0"><div class="sitename">'+esc(s.title||s.host)+'</div>'
    +'<div class="sitehost">'+siteHostLink(home,s.host)+'</div></div></div>';
  if(!s.reachable){
    return '<div class="sitecard">'+head+'<div class="sitedead">'+esc(s.message||'This site could not be reached.')
      +'</div><div class="sitedesc">Showing what the rest of the web has about this name instead.</div></div>';
  }
  const desc=s.description?'<div class="sitedesc">'+esc(s.description)+'</div>':'';
  const hero=(s.image&&s.image!==s.favicon)?siteImg(s.image,'sitehero'):'';
  const pages=(s.pages||[]).map(p=>siteLink(p.url,p.title)).filter(Boolean).join('');
  const socials=(s.socials||[]).map(x=>siteLink(x.url,x.network)).filter(Boolean).join('');
  return '<div class="sitecard">'+head+desc+hero
    +(pages?'<div class="sitesec"><h4>Pages on this site</h4><div class="sitelinks">'+pages+'</div></div>':'')
    +(socials?'<div class="sitesec"><h4>Social profiles</h4><div class="sitelinks">'+socials+'</div></div>':'')
    +'</div>';
}
// A query that IS a link gets the site card fetched alongside the search — cached server-side, so a
// repeat costs nothing. Loose client-side shape test only; the server re-validates and SSRF-guards.
const _URLQ=/^(?:https?:\\/\\/)?[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?(?:\\.[a-z0-9-]{1,63}){1,7}(?:[\\/?#]\\S*)?$/i;
// Filenames a user might paste into search are not sites (the server applies the full list).
const _NOTLD=/\\.(py|js|ts|tsx|md|txt|json|html?|xml|ya?ml|csv|pdf|png|jpe?g|gif|svg|mp4|zip|sh|css|sql|log|env|docx?|xlsx?|pptx?|toml|lock)$/i;
function looksLikeLink(q){ const s=String(q||'').trim();
  return s.length>3&&s.length<2048&&!/\\s/.test(s)&&_URLQ.test(s)&&!_NOTLD.test(s); }
let _siteSeq=0;
function loadSiteCard(q){
  if(!looksLikeLink(q)) return;
  const seq=++_siteSeq;
  fetch(withToken('/brain/graph/site?url='+encodeURIComponent(q.trim())))
    .then(r=>r.ok?r.json():null)
    .then(d=>{ if(seq===_siteSeq&&d&&d.host){ RES.site=d; renderResults(); } })
    .catch(()=>{});
}
function renderResults(){
  const p=document.getElementById('panel'); p.classList.add('show');
  const {items,title,page,per}=RES;
  const sitehtml=(page===0&&RES.site)?siteCardHtml(RES.site):'';
  if(!items.length){ p.innerHTML=backBtn()+'<h3>'+esc(title)+'</h3>'+sitehtml
    +(sitehtml?'':'<p class="muted">No relevant nodes.</p>'); placeRez(); return; }
  // Classify every result + tally counts per content type; the user tick-toggles types to show/hide
  // (RES.hideTypes). Hidden types drop out of the LIST and dim on the GRAPH.
  const counts={}; items.forEach(it=>{ if(!it._ct) it._ct=nodeContentType(it.item_url||it.source_url,it.label,it.kind); counts[it._ct]=(counts[it._ct]||0)+1; });
  const hide=RES.hideTypes||(RES.hideTypes=new Set());
  const distinct=CT_ORDER.filter(t=>counts[t]);
  const typebar = distinct.length>1 ? '<div class="typefilter">'+distinct.map(t=>
    '<button type="button" class="tfchip'+(hide.has(t)?'':' on')+'" data-t="'+t+'">'+esc(CT_LABEL[t]||t)+' <b>'+counts[t]+'</b></button>').join('')+'</div>' : '';
  const shown=items.filter(it=>!hide.has(it._ct));
  applyTypeDim(items, hide);   // dim hidden-type nodes on the graph
  const pages=Math.max(1,Math.ceil(shown.length/per)), pg=Math.min(page,pages-1), start=pg*per;
  const rows=shown.length? shown.slice(start,start+per).map((it,i)=>resultRow(it,start+i)).join('')
    : '<p class="muted" style="padding:8px 2px">All types are hidden — tap a chip above to show them.</p>';
  const pager = pages>1 ? '<div class="pager"><button '+(pg<=0?'disabled':'')+' onclick="gotoPage('+(pg-1)+')">‹ Prev</button>'
    +'<span>'+(pg+1)+' / '+pages+'</span>'
    +'<button '+(pg>=pages-1?'disabled':'')+' onclick="gotoPage('+(pg+1)+')">Next ›</button></div>' : '';
  // Synthesized "featured answer" (free extractive / paid LLM) above the cards. Rendered as markdown so
  // inline [n] citations become clickable, with a reference-chip row beneath — hover spotlights the node
  // on the graph, click opens it.
  const dated = (page===0 && RES.dated) ? '<div class="datedans">'+mdLite(RES.dated)+drCiteChips(RES.datedCites)+'</div>' : '';
  // "Search again" bar pinned to the bottom of the list — run another query without leaving the pane.
  const foot='<div class="psearch"><input id="presq" placeholder="Search again…" autocomplete="off">'
    +'<button id="presgo" title="Search" aria-label="Search">'+_svg(_P.search,17)+'</button></div>';
  // Deep-research CTA — dig the live web across sub-questions for THIS query (free = verbatim answer).
  const drq=_lastSearchQ||title;
  const drcta='<div class="drcta"><button type="button" id="drgo" class="cdrbtn">'+_svg(_P.grow,14)+'<span>Deep research this question</span></button>'
    +'<span class="cdrhint">searches the web across sub-questions</span></div>';
  p.innerHTML=backBtn()+'<h3>'+esc(title)+' ('+items.length+')</h3>'
    +sessBtn(()=>RES.items.map(it=>it.id), 'Highlight these results on the graph')
    +typebar+sitehtml+dated+drcta+'<div class="reslist">'+rows+'</div>'+pager+foot;
  p.querySelectorAll('.tfchip').forEach(b=>b.addEventListener('click',()=>{ const t=b.getAttribute('data-t');
    if(hide.has(t)) hide.delete(t); else hide.add(t); RES.page=0; renderResults(); }));
  const _drb=document.getElementById('drgo'); if(_drb) _drb.addEventListener('click',()=>deepResearch(drq));
  p.querySelectorAll('.resrow').forEach(el=>el.addEventListener('click',()=>pickNode(el.getAttribute('data-id'))));
  wireRefHover(p,'.resrow');   // hover a result → spotlight its node on the graph
  wireExtractMini(p);          // per-result "Extract" buttons → extract mode
  const _da=p.querySelector('.datedans'); if(_da){ wireCiteMap(_da, RES.datedCites, true); wireCiteChips(_da); }  // featured-answer references → node
  const _pi=document.getElementById('presq'), _pg=document.getElementById('presgo');
  if(_pi&&_pg){ const _run=()=>{ const v=_pi.value.trim(); if(!v) return; document.getElementById('q').value=v; runSearch(v); };
    _pg.onclick=_run; _pi.addEventListener('keydown',e=>{ if(e.key==='Enter'){ e.preventDefault(); _run(); } }); }
  placeRez();
}
function gotoPage(n){
  const shown=(RES.items||[]).filter(it=>!(RES.hideTypes&&RES.hideTypes.has(it._ct)));
  const pages=Math.max(1,Math.ceil(shown.length/RES.per));
  RES.page=Math.max(0,Math.min(pages-1,n)); document.getElementById('panel').scrollTop=0; renderResults();
}
// Content-type filter → graph: hide the nodes whose type the user ticked off (edges follow). Tracks
// what it hid so the next call (or a new search) restores them first — no stale hidden nodes linger.
let _typeHiddenIds=new Set();
function applyTypeDim(items, hide){
  if(typeof cy==='undefined'||!cy) return;
  try{ cy.batch(()=>{
    _typeHiddenIds.forEach(id=>{ const n=cy.getElementById(id); if(n&&n.length) n.style('display','element'); });
    _typeHiddenIds=new Set();
    (items||[]).forEach(it=>{ if(hide&&hide.has(it._ct)){ const n=cy.getElementById(it.id);
      if(n&&n.length){ n.style('display','none'); _typeHiddenIds.add(it.id); } } });
  }); }catch(e){}
}
function pickNode(id){ const n=cy.getElementById(id); if(n&&n.length) setScope(n); }

// ---- per-panel node focus: "show me only THIS session's nodes" ----
// One tap dims everything else, SELECTS the panel's nodes (blue rings — the Analyze/Compare/Collect
// selection bar lights up) and fits the view. The antidote to late-arriving neighbours cluttering an
// arranged result: re-isolate exactly what this search / deep research / reasoning / chat produced.
function focusSessionNodes(ids){
  ids=(ids||[]).filter(Boolean);
  if(!ids.length){ setStat('no graph nodes tied to this panel yet'); return; }
  setStat('highlighting '+ids.length+' node'+(ids.length===1?'':'s')+'…');
  ensureLoaded(ids).then(()=>{
    const present=ids.filter(id=>cy.getElementById(id).length);
    if(!present.length){ setStat('nodes still loading — try again in a moment'); return; }
    if(focusMode) setFocus(false);
    cy.nodes(':selected').unselect();
    let set=cy.collection(); present.forEach(id=>set=set.union(cy.getElementById(id)));
    const eset=set.union(set.edgesWith(set));
    cy.nodes().stop(true); cy.edges().stop(true);
    cy.elements().removeClass('focus lbl');
    cy.elements().difference(eset).addClass('dim'); eset.removeClass('dim');
    set.select(); updateSelChip();
    fitInView(eset, set.first());
    setStat(present.length+' node'+(present.length===1?'':'s')+' from this panel highlighted + selected');
  }).catch(()=>setStat('could not load these nodes'));
}
// The ◎ chip every results-bearing panel carries. Takes a FUNCTION so live panels (deep research,
// reasoning, chat) resolve their node set at CLICK time — the set keeps growing while they stream.
let _sessSeq=0; const _sessFns={};
function sessBtn(fnOrIds, label){
  const id='sessb'+(++_sessSeq); _sessFns[id]=(typeof fnOrIds==='function')?fnOrIds:()=>fnOrIds;
  return '<button type="button" class="sessbtn" id="'+id+'" onclick="focusSessionNodes(_sessFns[this.id]())" '
    +'title="Highlight & select ONLY the nodes this panel produced — dims everything else on the graph">'
    +_svg(_P.selmode,13)+'<span>'+esc(label||'Highlight these nodes')+'</span></button>';
}

// Build the graph-search URL with the active modifiers: NH2 as-of + System A facet filters + System B NL filter.
function searchUrl(q){
  let u='/brain/graph/search?q='+encodeURIComponent(q);
  if(asOf) u+='&as_of='+encodeURIComponent(asOf);
  if(activeFilters && Object.keys(activeFilters).length) u+='&filters='+encodeURIComponent(JSON.stringify(activeFilters));
  if(nlFilter) u+='&nl_filter='+encodeURIComponent(nlFilter);
  // caller location → location-aware retrieval for local-intent queries (server filters by content
  // place). FULL precision: the suburb from a GPS fix or a set neighbourhood rides along, so
  // "daycare near me" prefers the caller's own suburb above city-level matches.
  if(typeof GEO!=='undefined' && GEO && GEO.source!=='none'){
    if(GEO.city) u+='&gcity='+encodeURIComponent(GEO.city);
    if(GEO.country) u+='&gcountry='+encodeURIComponent(GEO.country);
    if(GEO.country_code) u+='&gcc='+encodeURIComponent(GEO.country_code);
    if(GEO.suburb) u+='&gsub='+encodeURIComponent(GEO.suburb);
  }
  return u;
}
// One central bar: global when nothing is focused, within-cluster when a node is focused.
let _lastRunTs=0;
function runSearch(q){ if(!q.trim())return;
  // Debounce identical back-to-back fires (landing Enter + button click both land the same query
  // within the same second — server logs 2026-08-08 18:54:11 show full duplicate search+grow pairs,
  // doubling load AND the billed grow discovery). A repeat of the SAME query after 1.5s still runs.
  if(q.trim()===_lastSearchQ && nowMs()-_lastRunTs<1500) return;
  _lastRunTs=nowMs();
  _lastSearchQ=q.trim(); hideLanding(); histAdd('search',{q:q},q); stopReason(); hideSuggest(); RES.dated=null; RES.datedCites=[]; RES.site=null; loadSiteCard(q); if(locked) doScoped(q); else doGlobal(q); }

// ===== Deep research (search surface) — iterative targeted web dig on one question =====
// Available to EVERYONE: the server runs a ZERO-LLM extractive answer for free/anon callers (verbatim
// sentence from freshly-grown pages) and the LLM-synthesised answer for paid callers. Streams progress,
// renders the featured answer + source cards, loads the new nodes into the graph, and (free) shows a
// soft upsell alongside — so a free user gets the actual figure, not just a paywall.
let _drES=null, _lastSearchQ='', _deepSeq=0, curDeep=null;
// Deep-research source list: render the grown web nodes as FULL search-result cards (title + snippet +
// favicon link + score), identical to a standard search list — not the old bare title/URL rows.
function drBuildItems(sources){
  return (sources||[]).map(s=>{ const id=s.qa_id, n=cy&&cy.getElementById(id), has=n&&n.length;
    return {id:id, label:(has&&n.data('label'))||s.label||'source',
      topic:has?(n.data('topic')||''):'', snippet:has?(n.data('snippet')||''):'',
      source_url:(has&&n.data('source_url'))||s.source_link||''}; });
}
function drRenderCards(sources){
  const host=document.getElementById('drsrc'); if(!host) return;
  const items=drBuildItems(sources);
  host.innerHTML = items.length ? items.map((it,i)=>resultRow(it,i)).join('') : '';
  host.querySelectorAll('.resrow').forEach(el=>el.addEventListener('click',()=>pickNode(el.getAttribute('data-id'))));
  wireRefHover(host,'.resrow');   // hover a source card → spotlight its node on the graph
  wireExtractMini(host);          // per-source "Extract" buttons → extract mode
}
// Wire inline [n] citations (or .rcite chips) to an ORDERED source list: hover spotlights the node,
// click either opens it (open=true → node detail pane) or centers it. Generic — reused by the
// featured search answer, deep research, and chat.
function wireCiteMap(el, srcs, open){ if(!el) return;
  const findId=n=>{ const s=(srcs||[]).find(x=>(x.n||0)===n) || (srcs||[])[n-1]; return s?(s.qa_id||s.id):null; };
  el.querySelectorAll('.ccite').forEach(c=>{ const idOf=()=>findId(+c.getAttribute('data-n'));
    c.onclick=()=>{ const id=idOf(); if(!id) return; const node=cy.getElementById(id); if(!node||!node.length) return;
      if(open){ pickNode(id); } else { startPulse(node); cy.animate({center:{eles:node}},{duration:300,easing:'ease-out',queue:false}); } };
    c.addEventListener('mouseenter',()=>{ const id=idOf(); if(id) refHiOn(id); });
    c.addEventListener('mouseleave',()=>{ const id=idOf(); if(id) refHiOff(id); }); });
}
// A pill row of source references beneath an answer — click opens the node, hover spotlights it.
function drCiteChips(cites){
  const cs=(cites||[]).filter(c=>c&&(c.qa_id||c.id));
  if(!cs.length) return '';
  return '<div class="rcites">'+cs.map((c,i)=>'<span class="rcite" data-id="'+(c.qa_id||c.id)+'">'+esc(clip(c.label||('source '+(i+1)),40))+'</span>').join('')+'</div>';
}
function wireCiteChips(scope){ if(!scope) return;
  scope.querySelectorAll('.rcite').forEach(el=>el.onclick=()=>pickNode(el.getAttribute('data-id')));
  wireRefHover(scope,'.rcite'); }
function deepResearch(q){
  q=(q||'').trim(); if(!q) return;
  if(_drES){ try{_drES.close();}catch(e){} }
  if(typeof hideLanding==='function') hideLanding();
  // Don't destroy the search this was launched from: MINIMIZE it (state intact) into the 🗗 tray,
  // so the results can be maximised again at any time while/after the deep research runs.
  let _keptSearch=false;
  if(view && _isSearchView(view) && view.t!=='deep'){
    let snap; try{ snap=JSON.parse(JSON.stringify(view)); }catch(e){ snap=view; }
    minimized.unshift({view:snap, label:_viewLabel(view), ts:nowMs()});
    updateMinBadge(); if(sidePanel==='minimized') renderMinimized(); _keptSearch=true;
  }
  const p=document.getElementById('panel'); p.classList.add('show');
  p.innerHTML=backBtn()+'<h3>Deep research</h3><div class="rq">“'+esc(q)+'”</div>'
    +sessBtn(()=>newIds.slice(), 'Highlight this research’s nodes')
    +'<div id="drprog" class="cgrow">'+_svg(_P.grow,15)+'Planning sub-questions…</div>'
    +'<div id="drans" class="datedans" style="display:none"></div>'
    +'<div id="drupsell" class="drupsell" style="display:none"></div>'
    +'<div id="drsrc" class="reslist"></div>';
  const prog=()=>document.getElementById('drprog');
  const newIds=[]; let answered=false, ltxt='';
  // Capture buffer: the full result (answer + ordered sources + grown node ids) so a PAID user can
  // REOPEN the exact deep research from History (replayDeep) instead of re-running / seeing an empty set.
  curDeep={ sid:'d'+(++_deepSeq)+'_'+nowMs(), t:'deep', q:q, label:'Deep research: '+q,
            answer:'', sources:[], ids:[], done:false };
  const setAns=html=>{ const a=document.getElementById('drans'); if(a){ a.style.display=''; a.innerHTML=html;
      wireCiteMap(a, curDeep.sources, true); } const pr=prog(); if(pr) pr.style.display='none'; };
  const url='/brain/graph/deep_research?q='+encodeURIComponent(q)+geoNearParam()+esAuth();
  setStat(_keptSearch?'deep research… — your search is minimized (pill below · 🗗 tray)':'deep research…');
  _drES=new EventSource(url);
  _drES.onmessage=ev=>{ let d; try{ d=JSON.parse(ev.data); }catch(e){ return; } const t=d.type;
    if(t==='subqueries'){ const pr=prog(); if(pr&&!answered) pr.innerHTML=_svg(_P.grow,15)+'Researching: '+esc((d.items||[]).slice(0,4).join(' · ')); }
    else if(t==='stage_start'){ const pr=prog(); if(pr&&!answered) pr.innerHTML=_svg(_P.grow,15)+esc(d.label||'Working')+'…'; }
    else if(t==='searching'){ const pr=prog(); if(pr&&!answered) pr.innerHTML=_svg(_P.grow,15)+'Reading '+(d.count||'')+' web pages…'; }
    else if(t==='node'&&d.item&&d.item.id){ if(newIds.indexOf(d.item.id)<0){ newIds.push(d.item.id); ensureLoaded([d.item.id]).then(()=>applyGrowHighlight(newIds)).catch(()=>{}); } }
    else if(t==='sources'){ curDeep.sources=d.items||[]; drRenderCards(curDeep.sources); }
    else if(t==='answer'){ answered=true; curDeep.answer=d.text||''; setAns(mdLite(curDeep.answer)); }   // free zero-LLM verbatim answer
    else if(t==='token'){ answered=true; ltxt+=d.text; curDeep.answer=ltxt; setAns(mdLite(ltxt)); }      // paid LLM streamed answer
    else if(t==='upsell'){ const u=document.getElementById('drupsell'); if(u){ u.style.display=''; u.innerHTML=_svg(_P.grow,14)+'<span>'+esc(d.text)+'</span>'; } }
    else if(t==='done'){ try{_drES.close();}catch(e){} _drES=null; const pr=prog(); if(pr&&!answered){ pr.style.display='none'; }
      curDeep.ids=newIds.slice(); curDeep.done=true;
      if(newIds.length){
        // Store the FULL result (answer + ordered sources + ids) on the view so Back/Reopen re-render
        // the exact deep-research panel — not an empty results list ("No relevant nodes").
        const v={t:'deep',q:q,title:'Deep research: '+q,ids:newIds.slice(),answer:curDeep.answer,sources:curDeep.sources.slice()};
        navStack=[{t:'home'}]; view=v; lastResultsView=v;
        ensureLoaded(newIds).then(()=>{ applyGrowHighlight(newIds); drRenderCards(curDeep.sources); setTimeout(()=>autoArrange(),380); }).catch(()=>{});
        // Re-arrange after the late edge/neighbour pull too (same reasoning as grow) — otherwise the
        // nodes that connect in at +8s sit outside the arranged set.
        setTimeout(async()=>{ await connectNodes(newIds);
          if(view===v && cy.nodes(':selected').length<2) setTimeout(()=>{ if(view===v && !arranging) autoArrange(); }, 900); }, 8000); }
      histUpsertDeep(curDeep);    // persist for paid reopen (canSaveHistory gate inside)
      setStat(answered?'deep research done':'deep research — see the source cards'); }
  };
  _drES.onerror=()=>{ try{_drES.close();}catch(e){} _drES=null; const pr=prog(); if(pr&&!answered) pr.textContent='Research unavailable.'; };
}
// Rebuild the deep-research panel from stored data (no re-run): answer with clickable citations + the
// full source cards + graph highlight. Shared by Back/Reopen navigation and History replay.
function renderDeepPanel(q, answer, sources, ids){
  sources=(sources||[]).slice(); ids=(ids||[]).slice();
  curDeep={ sid:(curDeep&&curDeep.q===q&&curDeep.sid)||null, t:'deep', q:q, answer:answer||'', sources:sources, ids:ids, done:true };
  const p=document.getElementById('panel'); p.classList.add('show'); if(isMobile()&&typeof snapTo==='function') snapTo('half');
  p.innerHTML=backBtn()+'<h3>Deep research</h3><div class="rq">“'+esc(q||'')+'”</div>'
    +sessBtn(()=>ids.slice(), 'Highlight this research’s nodes')
    +'<div id="drans" class="datedans"'+(answer?'':' style="display:none"')+'>'+(answer?mdLite(answer):'')+'</div>'
    +'<div id="drsrc" class="reslist"></div>';
  const a=document.getElementById('drans'); if(a&&answer) wireCiteMap(a, sources, true);
  ensureLoaded(ids).then(()=>{ const set=applyGrowHighlight(ids); drRenderCards(sources);
    if(set&&set.length) fitInView(set, cy.getElementById(ids[0])); }).catch(()=>{ drRenderCards(sources); });
}
function applyDeepView(v){ renderDeepPanel(v.q, v.answer, v.sources, v.ids); }
// Persist a deep-research run in History (paid token plans only, like reason/analyze). Stores the
// answer + ordered sources + grown node ids so reopen re-renders the exact panel with NO re-run.
function histUpsertDeep(cap){
  if(!cap) return;
  const h=histLoad(); let e=h.find(x=>x._sid===cap.sid);
  if(!e){ e={t:'deep', _sid:cap.sid, params:{}, label:cap.label, ts:nowMs()}; h.unshift(e); }
  e.label=cap.label; e.ts=nowMs(); e.params={q:cap.q, ids:(cap.ids||[]).slice()};
  if(cap.done && canSaveHistory()) e.params.trace={answer:cap.answer, sources:(cap.sources||[]).slice()};
  const idx=h.indexOf(e); if(idx>0){ h.splice(idx,1); h.unshift(e); }
  histSave(h); if(sidePanel==='history') renderHistory();
}
function replayDeep(e){
  const tr=(e.params&&e.params.trace)||{}, q=(e.params&&e.params.q)||'', ids=(e.params&&e.params.ids)||[];
  const v={t:'deep',q:q,title:'Deep research: '+q,ids:ids.slice(),answer:tr.answer||'',sources:(tr.sources||[]).slice()};
  navStack=[{t:'home'}]; view=v; lastResultsView=v; applyDeepView(v);
  setStat('restored');
}

// ===== Extract mode — zero-LLM structured page extraction ("Start shopping" / "Extract reviews" /
// "Mine the thread"…). One click on a result/node's source page streams EVERY record on that page
// (and its paginated siblings, followed automatically) as item cards with image carousels, inline
// video, price/rating chips and purchase links — each persisted as a public graph node. FREE (no
// LLM anywhere); the workflow verb is data-driven from the page's own schema.org types. =====
let extES=null, _extSeq=0, curExt=null;
// Wire the per-result "Extract" mini-buttons in a rendered list (URL passed via data-url — no
// inline handler, so quoting in hrefs can never break the attribute).
function wireExtractMini(scope){
  if(!scope) return;
  scope.querySelectorAll('.extmini').forEach(b=>b.addEventListener('click',ev=>{ ev.stopPropagation();
    const row=b.closest('.resrow');
    extractPage(b.getAttribute('data-url'), row?row.getAttribute('data-id'):null); }));
}
function extractPage(url, nodeId){
  url=(url||'').trim(); if(!url) return;
  if(extES){ try{extES.close();}catch(e){} }
  if(typeof hideLanding==='function') hideLanding();
  // Don't destroy the search this was launched from — minimize it (state intact) into the tray.
  let _kept=false;
  if(view && _isSearchView(view) && view.t!=='extract'){
    let snap; try{ snap=JSON.parse(JSON.stringify(view)); }catch(e){ snap=view; }
    minimized.unshift({view:snap, label:_viewLabel(view), ts:nowMs()});
    updateMinBadge(); if(sidePanel==='minimized') renderMinimized(); _kept=true;
  }
  const p=document.getElementById('panel'); p.classList.add('show');
  p.innerHTML=extBackBtn()+'<h3 id="exttitle">Extracting page data</h3><div class="rq">'+esc(domainOf(url)||url)+'</div>'
    +sessBtn(()=>curExt?curExt.ids.slice():[], 'Highlight the extracted nodes')
    +'<div id="extprog" class="cgrow">'+_svg(_P.grow,15)+'Reading the page…</div>'
    +'<div id="extgrid" class="extgrid"></div>'
    +'<div id="extfoot" class="drcta" style="display:none;margin-top:12px"></div>';
  placeRez();   // the resize handle must track THIS panel from the start, not the previous one
  curExt={ sid:'x'+(++_extSeq)+'_'+nowMs(), t:'extract', url:url, verb:'', kind:'', title:'', items:[], ids:[], pages:1, done:false };
  const u='/brain/graph/extract_page?url='+encodeURIComponent(url)
    +(nodeId?('&node='+encodeURIComponent(nodeId)):'')+esAuth();
  setStat(_kept?'extracting — your search is minimized (pill below)':'extracting page records…');
  extES=new EventSource(u);
  extES.onmessage=ev=>{ let d; try{ d=JSON.parse(ev.data); }catch(e){ return; } const t=d.type;
    const prog=document.getElementById('extprog');
    if(t==='kind'){ curExt.verb=d.verb||''; curExt.kind=d.kind||''; curExt.title=d.title||'';
      const h=document.getElementById('exttitle'); if(h) h.textContent=d.verb||'Extract page data';
      if(prog) prog.innerHTML=_svg(_P.grow,15)+'Extracting from “'+esc(clip(d.title||domainOf(url),56))+'”…'; }
    else if(t==='item'&&d.item){ extClearSkeletons(); d.item._pg=d.page||1; curExt.items.push(d.item);
      extAppendCard(d.item, d.item._pg);   // preview card renders NOW (id binds later)
      if(prog) prog.innerHTML=_svg(_P.grow,15)+curExt.items.length+' record'+(curExt.items.length===1?'':'s')
        +((d.page||1)>1?(' · page '+d.page):'')+'…'; }
    else if(t==='item_bound'&&d.key){ // persistence finished → bind the node id onto the live card
      const it=curExt.items.find(x=>x&&x.key===d.key&&!x.id); if(it) it.id=d.id;
      if(d.id && curExt.ids.indexOf(d.id)<0) curExt.ids.push(d.id);
      extBindCard(d.key, d.id);
      if(curExt.ids.length<=40 && d.id) ensureLoaded([d.id]).then(()=>applyGrowHighlight(curExt.ids)).catch(()=>{}); }
    else if(t==='item_fail'&&d.key){ extBindCard(d.key, null, true); }
    else if(t==='page'){ curExt.pages=(d.page||1)+1;
      if(prog) prog.innerHTML=_svg(_P.grow,15)+curExt.items.length+' records · reading page '+((d.page||1)+1)
        +(d.of_estimate?(' of ~'+d.of_estimate):'')+'…'; }
    else if(t==='rendering'){ if(prog) prog.innerHTML=_svg(_P.grow,15)+esc(d.text||'Loading…'); extShowSkeletons(); }
    else if(t==='note'){ if(prog) prog.innerHTML=esc(d.text||''); extClearSkeletons(); }
    else if(t==='error'){ if(prog) prog.textContent=d.message||'Extraction failed.'; extClearSkeletons(); }
    else if(t==='done'){ try{extES.close();}catch(e){} extES=null; curExt.done=true; curExt.pages=d.pages||curExt.pages; extFinish(); }
  };
  extES.onerror=()=>{ try{extES.close();}catch(e){} extES=null;
    const prog=document.getElementById('extprog');
    if(!curExt.items.length){ if(prog) prog.textContent='Extraction unavailable.'; }
    else { curExt.done=true; extFinish(); } };
}
function extFinish(){
  extClearSkeletons();
  const prog=document.getElementById('extprog');
  if(prog) prog.innerHTML=_svg(_P.check,14)+' '+curExt.items.length+' record'+(curExt.items.length===1?'':'s')
    +' from '+curExt.pages+' page'+(curExt.pages===1?'':'s');
  const foot=document.getElementById('extfoot');
  if(foot&&curExt.items.length){ foot.style.display='flex'; foot.innerHTML=
    '<button type="button" class="cdrbtn" onclick="openWorkbench(curExt.ids.slice())">'+_svg(_P.analyze,14)+'<span>Open in Workbench</span></button>'
    +'<button type="button" class="cdrbtn" onclick="addToCollection(curExt.ids.slice())">'+_svg(_P.collect,14)+'<span>Add all to collection</span></button>'; }
  if(curExt.ids.length){
    const v=extViewOf(curExt);
    navStack=[{t:'home'}]; view=v; lastResultsView=v;
    ensureLoaded(curExt.ids).then(()=>{ applyGrowHighlight(curExt.ids); setTimeout(()=>autoArrange(),380); }).catch(()=>{});
  }
  histUpsertExtract(curExt);
  setStat(curExt.items.length?('extraction done — '+curExt.items.length+' records'):'extraction finished');
}
function extViewOf(c){ return {t:'extract', url:c.url, verb:c.verb, kind:c.kind, title:c.title,
  items:c.items.slice(), ids:c.ids.slice(), pages:c.pages}; }
function fmtPrice(v){ const n=+v; return Number.isFinite(n)?(n%1===0?n.toFixed(0):n.toFixed(2)):String(v); }
// Currency as a SYMBOL, never a bare "USD" (which was wrongly shown for Canadian stores). Non-US
// dollar currencies get a country prefix so CA$/AU$ are unmistakable; a null/unknown dollar shows "$".
const _CCYSYM={USD:'$',CAD:'CA$',AUD:'AU$',NZD:'NZ$',SGD:'S$',HKD:'HK$',MXN:'MX$',EUR:'€',GBP:'£',JPY:'¥',CNY:'¥',INR:'₹',CHF:'CHF ',SEK:'SEK ',NOK:'NOK ',DKK:'DKK ',BRL:'R$',ZAR:'R ',AED:'AED '};
function ccyPrice(cur, v){ const s=_CCYSYM[(cur||'').toUpperCase()]||(cur?cur+' ':'$'); return s+fmtPrice(v); }
// Media block: image carousel (CSS scroll-snap strip + dots + arrows) with an inline-video swap.
// Shared by the extract item cards and the node detail pane.
function extMediaHtml(images, videos, extraCls){
  const imgs=(images||[]).slice(0,8), vids=(videos||[]);
  if(!imgs.length && !vids.length) return '';
  const strip='<div class="extstrip">'+imgs.map(u=>'<img src="'+esc(u)+'" loading="lazy" onerror="this.remove()">').join('')+'</div>';
  const dots=imgs.length>1?'<div class="extdots">'+imgs.map((_,i)=>'<span'+(i===0?' class="on"':'')+'></span>').join('')+'</div>':'';
  const nav=imgs.length>1?('<button type="button" class="extnav prev" data-d="-1">'+_svg(_P.chevL,13)+'</button>'
    +'<button type="button" class="extnav next" data-d="1">'+_svg(_P.chevR,13)+'</button>'):'';
  const play=vids.length?('<button type="button" class="extplay" data-v="'+esc(vids[0])+'" title="Play video">'+_svg(_P.play,14)+'</button>'):'';
  return '<div class="extmedia'+(extraCls?(' '+extraCls):'')+'">'+strip+dots+nav+play+'</div>';
}
function extWireMedia(scope){
  (scope.querySelectorAll?scope.querySelectorAll('.extmedia'):[]).forEach(m=>{
    const strip=m.querySelector('.extstrip'), dots=m.querySelectorAll('.extdots span');
    if(strip&&dots.length) strip.addEventListener('scroll',()=>{ const i=Math.round(strip.scrollLeft/Math.max(1,strip.clientWidth));
      dots.forEach((d,k)=>d.classList.toggle('on',k===i)); },{passive:true});
    m.querySelectorAll('.extnav').forEach(b=>b.addEventListener('click',ev=>{ ev.stopPropagation();
      if(strip) strip.scrollBy({left:(+b.getAttribute('data-d')||1)*strip.clientWidth,behavior:'smooth'}); }));
    const play=m.querySelector('.extplay');
    if(play) play.addEventListener('click',ev=>{ ev.stopPropagation(); const vu=play.getAttribute('data-v'); if(!vu) return;
      m.innerHTML='<video controls autoplay playsinline preload="none" src="'+esc(vu)
        +'" style="width:100%;height:100%;object-fit:contain;background:#000"></video>'; });
  });
}
function extCardHtml(it, page){
  const media=extMediaHtml(it.image_urls, it.videos);
  // Field presence decides what the card emphasizes — same generic card for every kind.
  const price=(it.price!=null)?('<span class="extchip">'+esc(ccyPrice(it.currency, it.price))+'</span>'):'';
  const rating=(it.rating!=null)?('<span class="extmeta">★ '+(+it.rating).toFixed(1)
    +(it.review_count?(' ('+it.review_count+')'):'')+'</span>'):'';
  const by=(it.author||it.date)?('<span class="extmeta">'+esc([it.author?clip(it.author,26):'',
    it.date?String(it.date).slice(0,10):''].filter(Boolean).join(' · '))+'</span>'):'';
  const link=it.item_url?('<a class="extgo" href="'+esc(safeUrl(it.item_url))+'" target="_blank" rel="noopener" '
    +'onclick="event.stopPropagation()">'+esc(domainOf(it.item_url)||'open')+' ↗</a>'):'';
  const pageb=(page>1)?('<span class="extpageb">p'+page+'</span>'):'';
  const snippet=(!media&&it.snippet)?('<div class="extmeta" style="white-space:normal;font-size:12px;line-height:1.4;'
    +'display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden">'+esc(clip(it.snippet,160))+'</div>'):'';
  // Preview cards (no id yet) key on data-key so item_bound can find + upgrade them; a subtle
  // 'saving' class marks them not-yet-clickable until their node id binds.
  const idAttr=it.id?(' data-id="'+esc(it.id)+'"'):(' data-key="'+esc(it.key||'')+'"');
  return '<div class="extcard'+(media?'':' nomedia')+(it.id?'':' extpending')+'"'+idAttr+'>'+media+pageb
    +'<div class="extbody"><div class="extname">'+esc(it.label||'item')+'</div>'
    +((price||rating)?('<div class="extrow">'+price+rating+'</div>'):'')
    +(by?('<div class="extrow">'+by+'</div>'):'')+snippet
    +(link?('<div class="extrow">'+link+'</div>'):'')
    +'</div></div>';
}
// Bind a persisted node id onto a live preview card (or mark it failed) — makes it clickable.
function extBindCard(key, id, failed){
  const g=document.getElementById('extgrid'); if(!g) return;
  const el=g.querySelector('.extcard[data-key="'+(window.CSS&&CSS.escape?CSS.escape(key):key)+'"]');
  if(!el) return;
  el.classList.remove('extpending');
  if(failed || !id){ el.classList.add('extunsaved'); return; }
  el.setAttribute('data-id', id); el.removeAttribute('data-key');
  el.addEventListener('click',()=>pickNode(el.getAttribute('data-id')));
}
// Placeholder cards while a slow client-rendered catalog loads — so the user sees the grid filling
// in, not a blank screen, during the 3-10s browser render.
function extShowSkeletons(n){ const g=document.getElementById('extgrid'); if(!g||g.querySelector('.extcard')||g.querySelector('.extskel')) return;
  let h=''; for(let i=0;i<(n||8);i++) h+='<div class="extskel"><div class="extskelimg"></div><div class="extskelline"></div><div class="extskelline short"></div></div>';
  g.insertAdjacentHTML('beforeend', h); }
function extClearSkeletons(){ const g=document.getElementById('extgrid'); if(!g) return; g.querySelectorAll('.extskel').forEach(el=>el.remove()); }
// Back from an extract results panel: reopen the search it was launched from (minimized on launch),
// else return home. (The generic goBack() can't help — extract resets navStack to [home].)
function extBack(){ if(typeof minimized!=='undefined' && minimized && minimized.length){ restoreMin(0); return; }
  navStack=[]; view={t:'home'}; applyHome(); }
// Extract panels always get a working Back (goes to the minimized search or home) — never the
// generic backBtn(), whose target is gone once extract resets the nav stack.
function extBackBtn(){ return '<button class="backbtn" onclick="extBack()">‹ Back</button>'; }
function extAppendCard(it, page){
  const g=document.getElementById('extgrid'); if(!g) return;
  g.insertAdjacentHTML('beforeend', extCardHtml(it, page));
  const el=g.lastElementChild; if(!el) return;
  if(it.id) el.addEventListener('click',()=>pickNode(el.getAttribute('data-id')));   // preview binds click on item_bound
  extWireMedia(el);
}
// Rebuild the extract panel from stored data (no re-run) — Back/Reopen navigation + History replay.
function renderExtractPanel(v){
  curExt={ sid:(curExt&&curExt.url===v.url&&curExt.sid)||null, t:'extract', url:v.url, verb:v.verb||'',
    kind:v.kind||'', title:v.title||'', items:(v.items||[]).slice(), ids:(v.ids||[]).slice(),
    pages:v.pages||1, done:true };
  const p=document.getElementById('panel'); p.classList.add('show'); if(isMobile()&&typeof snapTo==='function') snapTo('half');
  p.innerHTML=extBackBtn()+'<h3 id="exttitle">'+esc(v.verb||'Extracted records')+'</h3>'
    +'<div class="rq">'+esc(clip(v.title||domainOf(v.url||'')||'',70))+'</div>'
    +sessBtn(()=>curExt.ids.slice(), 'Highlight the extracted nodes')
    +'<div id="extprog" class="cgrow">'+_svg(_P.check,14)+' '+curExt.items.length+' record'
    +(curExt.items.length===1?'':'s')+'</div>'
    +'<div id="extgrid" class="extgrid"></div>'
    +'<div id="extfoot" class="drcta" style="margin-top:12px'+(curExt.items.length?'':';display:none')+'"></div>';
  curExt.items.forEach(it=>extAppendCard(it, it._pg||1));
  const foot=document.getElementById('extfoot');
  if(foot&&curExt.items.length) foot.innerHTML=
    '<button type="button" class="cdrbtn" onclick="openWorkbench(curExt.ids.slice())">'+_svg(_P.analyze,14)+'<span>Open in Workbench</span></button>'
    +'<button type="button" class="cdrbtn" onclick="addToCollection(curExt.ids.slice())">'+_svg(_P.collect,14)+'<span>Add all to collection</span></button>';
  ensureLoaded(curExt.ids).then(()=>{ const set=applyGrowHighlight(curExt.ids);
    if(set&&set.length&&curExt.ids.length) fitInView(set, cy.getElementById(curExt.ids[0])); }).catch(()=>{});
  placeRez();   // track this panel from the start (was left at the previous panel's position)
}
function applyExtractView(v){ renderExtractPanel(v); }
// Persist an extraction in History. The item cards (trace) are stored for token plans only, like
// deep research — everyone keeps the label + ids (reopen re-runs the free extraction otherwise).
function histUpsertExtract(cap){
  if(!cap||!cap.items.length) return;
  const h=histLoad(); let e=h.find(x=>x._sid===cap.sid);
  const label=(cap.verb||'Extracted')+': '+clip(cap.title||domainOf(cap.url)||cap.url,44);
  if(!e){ e={t:'extract', _sid:cap.sid, params:{}, label:label, ts:nowMs()}; h.unshift(e); }
  e.label=label; e.ts=nowMs(); e.params={url:cap.url, ids:cap.ids.slice()};
  if(cap.done && canSaveHistory()) e.params.trace={verb:cap.verb, kind:cap.kind, title:cap.title,
    pages:cap.pages, items:cap.items.slice(0,120)};   // cap: localStorage budget
  const idx=h.indexOf(e); if(idx>0){ h.splice(idx,1); h.unshift(e); }
  histSave(h); if(sidePanel==='history') renderHistory();
}
function replayExtract(e){
  const tr=(e.params&&e.params.trace)||{};
  const v={t:'extract', url:(e.params&&e.params.url)||'', verb:tr.verb||'', kind:tr.kind||'',
    title:tr.title||'', pages:tr.pages||1, items:(tr.items||[]).slice(),
    ids:((e.params&&e.params.ids)||[]).slice()};
  navStack=[{t:'home'}]; view=v; lastResultsView=v; applyExtractView(v);
  setStat('restored');
}

// ===== Glass-box reasoning: stream the decision-tree trace and light the graph up =====
let reasonES=null, reasonPath=[];
let curReason=null;   // capture buffer for the live reason/analyze run (trace + answer), for History
let _reasonSeq=0;
const RICON={search:'◎',searched:'◎',walked:'→',kept:'✓',rejected:'✕'};
function stopReason(){ if(reasonES){ try{reasonES.close();}catch(e){} reasonES=null; }
  const b=document.getElementById('reason'); if(b) b.disabled=false; }
function runReason(q, anchorsArr){
  const multi = anchorsArr && anchorsArr.length;
  q=(q||'').trim();
  if(!q && !multi) return;
  if(!gateLLM()) return;   // paid (any LLM plan) only — else opens sign-in or upgrade
  // Capture buffer: record the live trace + answer so paid ($10/$20) users can REOPEN the exact
  // run from History instead of re-running it. Also upserts the History entry up-front (no trace yet).
  curReason={ sid:'r'+(++_reasonSeq)+'_'+nowMs(), t:multi?'analyze':'reason', q:q,
    ids:multi?anchorsArr.slice():[], label:q||(multi?('Analyze '+anchorsArr.length+' nodes'):'Reasoning'),
    hits:[], steps:[], answer:null, done:false };
  histUpsertReason(curReason);
  // Scoped reasoning: a multi-selection reasons over those exact nodes; else if a node is locked,
  // reason within that node's ecosystem; otherwise reason globally.
  const anchor=multi?null:locked;
  stopReason(); stopPulse(); stopFlow(); navStack=[]; view={t:'home'}; reasonPath=[];
  if(!anchor && !multi){ locked=null; hideScope(); }
  document.getElementById('reason').disabled=true;
  cy.nodes().stop(true); cy.edges().stop(true);
  cy.elements().removeClass('focus lbl rkeep rpath'); cy.elements().addClass('dim');  // start from a dark field
  if(multi) anchorsArr.forEach(id=>{ const n=cy.getElementById(id); if(n&&n.length) n.removeClass('dim'); });
  const p=document.getElementById('panel'); p.classList.add('show');
  p.innerHTML='<h3>Reasoning</h3><div id="rq" class="rq"></div>'
    +sessBtn(()=>{ const s=new Set();
        document.querySelectorAll('#rtrace .rstep[data-id]:not(.rejected)').forEach(r=>s.add(r.getAttribute('data-id')));
        document.querySelectorAll('#ranswer .rcite[data-id]').forEach(c=>s.add(c.getAttribute('data-id')));
        return [...s]; }, 'Highlight this reasoning’s nodes')
    +'<div id="rtrace" class="rtrace"></div><div id="ranswer"></div>';
  document.getElementById('rq').textContent = q ? ('“'+q+'”') : (anchorsArr.length+' selected nodes');
  setStat(multi?'reasoning over selection…':(anchor?'reasoning within scope…':'reasoning…'));
  setPending('Retrieving candidates…');   // immediate feedback before the first event
  let url='/brain/graph/reason?q='+encodeURIComponent(q||'Summarize and connect these nodes.')+esAuth();
  if(multi) url+='&anchors='+encodeURIComponent(anchorsArr.join(','));
  else if(anchor) url+='&anchor='+encodeURIComponent(anchor);
  reasonES=new EventSource(url);
  reasonES.onmessage=ev=>{ let d; try{ d=JSON.parse(ev.data); }catch(e){ return; } onReason(d); };
  reasonES.onerror=()=>{ clearPending(); stopReason(); setStat('reasoning ended'); };
}
// Pending/“working” row in the reasoning trace — shown during the slow gaps (initial retrieval
// and the LLM reasoning call) so the panel never looks stalled. Cleared when real output arrives.
function setPending(text){
  const t=document.getElementById('rtrace'); if(!t) return;
  let r=document.getElementById('rpending');
  if(!r){ r=document.createElement('div'); r.className='rstep pending'; r.id='rpending'; t.appendChild(r); }
  r.innerHTML='<span class="ricon"><span class="ringspin"></span></span><span class="rtext">'+esc(text||'Working…')+'</span>';
  document.getElementById('panel').scrollTop=999999;
}
function clearPending(){ const r=document.getElementById('rpending'); if(r) r.remove(); }
function onReason(d){
  if(d.type==='search') onReasonSearch(d.hits||[]);
  else if(d.type==='thinking') setPending(d.note||'Reasoning…');
  else if(d.type==='step') onReasonStep(d);
  else if(d.type==='answer') onReasonAnswer(d);
  else if(d.type==='done'){ clearPending(); stopReason(); setStat('done');
    if(curReason){ curReason.done=true; histUpsertReason(curReason); } }   // persist the completed run
}
function onReasonSearch(hits){
  if(curReason) curReason.hits=(hits||[]).slice();   // capture retrieved candidates for replay
  let set=cy.collection();
  hits.forEach(h=>{ const n=cy.getElementById(h.id); if(n.length){ set=set.union(n); n.removeClass('dim'); } });
  if(set.length){ applySizes(set, n=>{ const h=hits.find(x=>x.id===n.id()); return h?h.score:0; });
    fitInView(set, cy.getElementById(hits[0].id)); }
  clearPending();
  addTrace('search', null, null, hits.length+' candidate'+(hits.length===1?'':'s')+' retrieved');
}
function onReasonStep(d){
  clearPending();
  if(curReason) curReason.steps.push({act:d.act, id:d.id, label:d.label, note:d.note});   // capture for replay
  const n=cy.getElementById(d.id);
  if(n && n.length){
    n.removeClass('dim');
    if(d.act==='rejected'){ flashReject(n); }
    else {
      n.addClass('rkeep');
      if(reasonPath.length && d.act!=='searched') highlightPathEdge(reasonPath[reasonPath.length-1], d.id);
      if(d.act==='searched') reasonPath=[d.id]; else reasonPath.push(d.id);
      // queue:false so a fast walk tracks the latest node instead of backing up a 320ms queue.
      startPulse(n); cy.animate({center:{eles:n}},{duration:260,easing:'ease-out',queue:false});
    }
  }
  addTrace(d.act, d.id, d.label, d.note);
}
function onReasonAnswer(d){
  clearPending();
  if(curReason) curReason.answer={text:d.text, citations:(d.citations||[]).slice(), engine:d.engine};   // capture for replay
  const a=document.getElementById('ranswer'); if(!a) return;
  const cites=(d.citations||[]).map(c=>'<span class="rcite" data-id="'+c.id+'">'+esc(c.label||'source')+'</span>').join('');
  a.innerHTML='<div class="ranswerbox"><div class="muted" style="margin-bottom:6px">Answer · '
    +(d.engine==='graph'?'graph walk':'reasoned')+'</div>'+esc(d.text||'')
    +(cites?'<div class="rcites">Sources: '+cites+'</div>':'')+'</div>';
  a.querySelectorAll('.rcite').forEach(el=>el.onclick=()=>{ const n=cy.getElementById(el.getAttribute('data-id')); if(n&&n.length) setScope(n); });
  wireRefHover(a,'.rcite');   // hover a citation → spotlight its node
  let set=cy.collection();
  (d.citations||[]).forEach(c=>{ const n=cy.getElementById(c.id); if(n&&n.length){ set=set.union(n); n.removeClass('dim').addClass('rkeep'); } });
  if(set.length){ startPulse(set.nodes().first()); fitInView(set, set.nodes().first()); }
  document.getElementById('panel').scrollTop=999999;
}
function addTrace(act, id, label, note){
  const t=document.getElementById('rtrace'); if(!t) return;
  const row=document.createElement('div'); row.className='rstep '+act;
  if(id) row.setAttribute('data-id', id);
  row.innerHTML='<span class="ricon">'+(RICON[act]||'•')+'</span><span class="rtext">'
    +(label?'<b>'+esc(label)+'</b> ':'')+esc(note||'')+'</span>';
  if(id) row.onclick=()=>{ const n=cy.getElementById(id); if(n&&n.length) setScope(n); };
  t.appendChild(row);
  document.getElementById('panel').scrollTop=999999;
}
function flashReject(n){
  n.style({'border-color':'#ef5350','border-width':6,'border-opacity':1});
  setTimeout(()=>{ if(n && n.length && !n.hasClass('rkeep')){ n.addClass('dim');
    n.style({'border-color':'#ffffff','border-width':2}); } }, 750);
}
function highlightPathEdge(a,b){
  const e=cy.edges().filter(ed=>{ const s=ed.source().id(), t=ed.target().id(); return (s===a&&t===b)||(s===b&&t===a); });
  if(e.length) e.removeClass('dim').addClass('rpath');
}

// GLOBAL: highlight EVERY matching node, list them all in the panel, glow + flow the top.
// How many stored-index matches the viewer shows per search. The server returns up to 100 ranked
// hits (top_k); we show this many (the rest stay reachable via the graph). Index data is ours, so
// this is generous — web-grow is capped separately (server: enriched_results).
const GLOBAL_RESULT_CAP = 60;
async function doGlobal(q){
  setStat('searching…');
  const r=await (await fetch(searchUrl(q))).json();
  renderAdBanner(r.banner);   // ads Phase 3: fill/clear the fixed banner region (impression already metered server-side)
  const scores=r.scores||{}, info=r.info||{}, ranked=(r.ranked||[]).filter(id=>(scores[id]||0)>0);
  // RESULTS PANEL = results_ranked (qualifier-filtered); the GRAPH keeps painting from the FULL
  // ranked set — neighbours are never hidden in the graph (founder 2026-07-23).
  const panel=((r.results_ranked&&r.results_ranked.length)?r.results_ranked:ranked).filter(id=>(scores[id]||0)>0);
  // FEW results from the index → grow from the web to supplement (keep the 0.45 quality floor; don't
  // present a thin set). We SEED the grow with our high-score index hits so they show as cards ALONGSIDE
  // the fresh web nodes — the user gets both. A rich query (≥ MIN_RESULTS index matches) shows the index
  // results directly (instant, no grow).
  const MIN_RESULTS = 10;
  // NARROW COVERAGE: the server flags a generic query whose hits all share a specific context the
  // user never asked for ("flight tickets cheap" → only Canada→Sri Lanka nodes grown for an earlier,
  // more specific search). Same treatment as a thin set: seed the index hits + grow broader results.
  if(panel.length < MIN_RESULTS || r.narrow){ stopFlow(); stopPulse();
    if(r.narrow) setStat('index coverage looks narrower than the question — growing broader results…');
    const idx=panel.slice(0,30);
    if(lodMode) await ensureLoaded(idx);   // load the index hits so they render as cards + are clickable
    const seed=idx.filter(id=>cy.getElementById(id).length).map(id=>{ const n=cy.getElementById(id);
      return {id, label:n.data('label'), topic:n.data('topic'), score:scores[id],
        snippet:(info[id]||{}).snippet, highlight:(info[id]||{}).highlight, full:(info[id]||{}).full,
        evidence:(info[id]||{}).evidence, source_url:(info[id]||{}).source_url, match:(info[id]||{}).match,
        tag:(info[id]||{}).tag, moreFrom:(info[id]||{}).more_from_source}; });
    runGrow(q, seed); return; }
  const top30=panel.slice(0,GLOBAL_RESULT_CAP);
  if(lodMode) await ensureLoaded(ranked.slice(0,GLOBAL_RESULT_CAP));   // GRAPH loads the full set incl. neighbours
  navTo({t:'global', q, scores, info, ids:top30});   // panel + cards show INSTANTLY (nodes already grid-spread)
  histAttachSearchView(q, view);                     // token plans: History reopens THESE results, no re-run
  // The whole result list is loaded → run the SAME auto-arrange the ▦ button does, automatically, so
  // the result nodes settle into a clean, visibly-structured layout (anchor-centred concentric / cose)
  // instead of a scatter. Deferred a beat so the initial render + sizing settle first.
  setTimeout(()=>autoArrange(), 360);
}
function applyGlobal(d){
  const {q,scores,info,ids}=d;
  locked=null; stopFlow();
  cy.nodes().stop(true); cy.edges().stop(true);
  cy.elements().removeClass('focus lbl dim');
  let set=cy.collection(); ids.forEach(id=>{ set=set.union(cy.getElementById(id)); });
  set=set.union(set.edgesWith(set));                 // keep lines BETWEEN results crisp
  cy.nodes().difference(set).forEach(n=>n.style({'width':n.data('base'),'height':n.data('base')}));
  cy.elements().difference(set).addClass('dim'); set.removeClass('dim');
  applySizes(set, n=>scores[n.id()]||0);            // every result sized by match score
  const top=ids[0], topNode=cy.getElementById(top); topNode.addClass('focus');
  startPulse(topNode);
  hideScope();                                       // global results view (no cluster lock)
  showResults(ids.map(id=>({id, label:cy.getElementById(id).data('label'),
    topic:cy.getElementById(id).data('topic'), score:scores[id],
    snippet:(info[id]||{}).snippet, highlight:(info[id]||{}).highlight, full:(info[id]||{}).full,
    evidence:(info[id]||{}).evidence,
    canonical:(info[id]||{}).canonical, endorsed:(info[id]||{}).endorsed, stale:(info[id]||{}).stale,
    sponsored:(info[id]||{}).sponsored, adNodeId:(info[id]||{}).ad_node_id,
    campaignId:(info[id]||{}).campaign_id, advertiserId:(info[id]||{}).advertiser_id,
    source_url:(info[id]||{}).source_url, item_url:(info[id]||{}).item_url,
    lead_image:(info[id]||{}).lead_image, match:(info[id]||{}).match,
    tag:(info[id]||{}).tag, moreFrom:(info[id]||{}).more_from_source})), 'Results for "'+q+'"');
  fitInView(set, topNode);
  setStat(ids.length+' results · top '+(scores[top]||0).toFixed(2));
  loadAnswer(q);                                     // featured-snippet answer above the cards (async)
}
// "Featured answer" above the cards: PAID users get an LLM synthesis, FREE/anonymous users get a
// zero-LLM EXTRACTIVE synthesis (server stitches the best on-topic sentence from each top source).
// Either way it's one async fetch that lands above the already-rendered cards — search stays instant.
let _answerSeq=0;
function loadAnswer(q){
  q=(q||'').trim(); if(q.length<3) return;
  const seq=++_answerSeq;                             // guard against a stale answer landing after a newer search
  fetch(withToken('/brain/graph/answer?q='+encodeURIComponent(q)))
    .then(r=>r.json())
    .then(d=>{ if(seq===_answerSeq && d && d.answer){ RES.dated=d.answer; RES.datedCites=(d.citations||[]); renderResults(); } })
    .catch(()=>{});
}
// WITHIN-CLUSTER: keep the focused node + its relatives; rank + list those relatives.
async function doScoped(q){
  setStat('searching within cluster…');
  const r=await (await fetch(searchUrl(q))).json();
  navTo({t:'scoped', q, lockedId:locked, scores:r.scores||{}, info:r.info||{}});
  histAttachSearchView(q, view);   // token plans: History reopens THESE results, no re-run
}
function applyScoped(d){
  const {q,scores,info,lockedId}=d; locked=lockedId;
  const node=cy.getElementById(lockedId);
  const cluster=node.neighborhood().add(node), rels=node.neighborhood('node');
  cy.nodes().stop(true); cy.edges().stop(true);
  cy.elements().removeClass('focus lbl dim');
  cy.elements().difference(cluster).addClass('dim');
  cy.nodes().difference(cluster).forEach(n=>n.style({'width':n.data('base'),'height':n.data('base')}));
  node.addClass('focus'); node.connectedEdges().addClass('lbl');
  applySizes(rels, n=>scores[n.id()]||0);
  node.animate({style:{'width':64,'height':64}},{duration:300,queue:false});
  showScope(node);
  const ordered=rels.toArray().sort((a,b)=>(scores[b.id()]||0)-(scores[a.id()]||0));
  const best=ordered[0];
  if(best && (scores[best.id()]||0)>0){ best.addClass('focus'); startPulse(best); }
  else { startPulse(node); }
  showResults(ordered.filter(n=>(scores[n.id()]||0)>0).map(n=>({id:n.id(), label:n.data('label'),
    topic:n.data('topic'), score:scores[n.id()],
    snippet:(info[n.id()]||{}).snippet, highlight:(info[n.id()]||{}).highlight, full:(info[n.id()]||{}).full,
    evidence:(info[n.id()]||{}).evidence,
    canonical:(info[n.id()]||{}).canonical, endorsed:(info[n.id()]||{}).endorsed, stale:(info[n.id()]||{}).stale,
    source_url:(info[n.id()]||{}).source_url, item_url:(info[n.id()]||{}).item_url,
    lead_image:(info[n.id()]||{}).lead_image, match:(info[n.id()]||{}).match})), 'In "'+(node.data('label')||'cluster')+'"');
  fitInView(cluster);
  setStat('within "'+(node.data('label')||'node')+'"');
}
// ---- slidable / resizable side pane: drag the left edge to widen or narrow ----
const _panelEl=document.getElementById('panel');
const _rez=document.createElement('div'); _rez.id='resizer'; document.body.appendChild(_rez);
function placeRez(){
  if(typeof isMobile==='function' && isMobile()){ _rez.style.display='none'; return; }
  if(!_panelEl.classList.contains('show')){ _rez.style.display='none'; return; }
  const r=_panelEl.getBoundingClientRect();
  _rez.style.display='block'; _rez.style.left=(r.left-6)+'px'; _rez.style.top=r.top+'px'; _rez.style.height=r.height+'px';
}
(function(){
  let drag=false,sx=0,sw=0;
  _rez.addEventListener('mousedown',e=>{ drag=true; sx=e.clientX; sw=_panelEl.offsetWidth; document.body.style.userSelect='none'; e.preventDefault(); });
  window.addEventListener('mousemove',e=>{ if(!drag)return; const w=Math.min(760,Math.max(300,sw+(sx-e.clientX))); _panelEl.style.width=w+'px'; placeRez(); });
  window.addEventListener('mouseup',()=>{ if(drag){ drag=false; document.body.style.userSelect=''; } });
  window.addEventListener('resize',placePanelUI);
  // The panel slides in via a transform transition; getBoundingClientRect() during the
  // slide reports the off-screen position, so re-place the bar once the slide settles.
  // Track the chrome WHILE the panel slides/animates, not just after it settles — so Save/Min/Close
  // move along with the pane. Bounded by time so the rAF loop can never run away.
  let _chromeAnim=0,_chromeAnimStop=0;
  function _trackChromeAnim(){
    placeChrome();
    if(performance.now()<_chromeAnimStop && _panelEl.classList.contains('show')){
      _chromeAnim=requestAnimationFrame(_trackChromeAnim);
    } else { _chromeAnim=0; }
  }
  function _panelChanged(){
    placePanelUI();
    if(_panelEl.classList.contains('show') && _panelEl.innerHTML.trim()){
      _chromeAnimStop=performance.now()+520;            // cover the .4s slide + a margin
      if(!_chromeAnim) _chromeAnim=requestAnimationFrame(_trackChromeAnim);
    }
  }
  _panelEl.addEventListener('transitionend',e=>{ if(e.propertyName==='transform') placePanelUI(); });
  new MutationObserver(_panelChanged).observe(_panelEl,{attributes:true,attributeFilter:['class'],childList:true});
})();
// Keep the panel chrome (Save/Minimize/Close) pinned to the panel's top-right corner on desktop AND
// the bottom-sheet on mobile; placeRez handles the desktop resize grip.
function placePanelUI(){ placeRez(); placeChrome(); }
// ---- auto-arrange: re-run a clean layout for whatever's in focus ----
// Layout is normally frozen (nodes don't move on search). This is the opt-in escape
// hatch: rearrange just the focused cluster, the current results, or the whole graph.
let arranging=false;
// Find a w×h area (graph coords) near (cx0,cy0) that doesn't overlap any node outside `exclude` —
// so a rearranged selection lands in CLEAR space, not on top of / under other nodes. Spirals out
// from the start point and returns the first clear centre (falls back to the start if none found).
function findEmptySpot(w, h, cx0, cy0, exclude){
  const others=cy.nodes().difference(exclude);
  const obs=others.map(n=>{ const p=n.position(); return {x:p.x, y:p.y, w:n.width()+26, h:n.height()+26}; });
  const pad=34;
  const clear=(cx,cy)=>{ for(const o of obs){
    if(Math.abs(cx-o.x) < (w/2+o.w/2+pad) && Math.abs(cy-o.y) < (h/2+o.h/2+pad)) return false; } return true; };
  if(clear(cx0,cy0)) return {x:cx0, y:cy0};
  const step=Math.max(70, Math.min(w,h)/2);
  for(let r=step; r<=step*80; r+=step){
    const pts=Math.max(10, Math.round(2*Math.PI*r/step));
    for(let i=0;i<pts;i++){ const a=2*Math.PI*i/pts, cx=cx0+r*Math.cos(a), cy=cy0+r*Math.sin(a);
      if(clear(cx,cy)) return {x:cx, y:cy}; }
  }
  return {x:cx0, y:cy0};
}
function autoArrange(){
  if(!cy || arranging) return;
  let eles, anchor=null, bbox=null;
  const sel=cy.nodes(':selected');
  if(sel.length>=2){                                                                              // arrange ONLY the selected nodes
    eles=sel.union(sel.edgesWith(sel));
    const bb=sel.boundingBox(), cx=(bb.x1+bb.x2)/2, cyc=(bb.y1+bb.y2)/2;
    // Compact area sized to the node COUNT (not their current spread); placed in the nearest CLEAR
    // region so the packed selection never lands under/over other nodes.
    const n=sel.length, radius=Math.max(95, Math.round(40*Math.sqrt(n)) + n*9);
    const spot=findEmptySpot(2*radius, 2*radius, cx, cyc, sel);
    bbox={x1:spot.x-radius, y1:spot.y-radius, w:2*radius, h:2*radius};
  }
  else if(locked){ anchor=cy.getElementById(locked); eles=anchor.neighborhood().add(anchor); }   // focused node + its cluster
  else if((view.t==='global'||view.t==='results'||view.t==='deep') && view.ids && view.ids.length){  // the search / grow / deep-research results
    let s=cy.collection(); view.ids.forEach(id=>{ const n=cy.getElementById(id); if(n.length) s=s.union(n); });
    eles=s.union(s.edgesWith(s)); anchor=s.nodes().first();
  } else { eles=cy.elements(); }                                                                  // home → whole graph
  if(!eles || eles.length===0) return;
  arranging=true; const btn=document.getElementById('arrange'); if(btn) btn.classList.add('busy'); setStat(bbox?'arranging selection…':'rearranging…');
  let opts;
  if(anchor && anchor.length){
    const p=anchor.position(), R=Math.max(260, eles.nodes().length*34);
    opts={name:'concentric', animate:true, animationDuration:650, fit:false, minNodeSpacing:44, avoidOverlap:true,
      boundingBox:{x1:p.x-R, y1:p.y-R, w:2*R, h:2*R},
      concentric:n=>n.same(anchor)?100:1, levelWidth:()=>1};   // anchor centred, rest in a ring
  } else if(bbox){
    // Selection-only rearrange: pick the layout from the selection's STRUCTURE.
    //  • connected nodes → force layout (cose) so related ones pull together, short edges
    //  • no edges among them → a phyllotaxis SPIRAL (organic, even, never a square grid or scatter)
    const n=eles.nodes().length, hasEdges=eles.edges().length>0;
    if(hasEdges){
      opts={name:'cose', animate:true, animationDuration:700, fit:false, randomize:false, boundingBox:bbox,
        nodeRepulsion:6500, idealEdgeLength:Math.max(58, 104-n*4), gravity:0.8, numIter:1200, avoidOverlap:true, padding:16};
    } else {
      const cx=(bbox.x1+bbox.w/2), cyc=(bbox.y1+bbox.h/2);
      const pts=spiralPositions(n, cx, cyc); const pos={};
      eles.nodes().forEach((nd,i)=>{ pos[nd.id()]=pts[i]; });
      opts={name:'preset', animate:true, animationDuration:650, fit:false, positions:pos};
    }
  } else {
    opts={name:'cose', animate:true, animationDuration:800, fit:false, randomize:false,
      nodeRepulsion:14000, idealEdgeLength:120, padding:60};
  }
  const lay=eles.layout(opts);
  lay.one('layoutstop',()=>{ storePositions();                 // arranged layout becomes the new resting state
    (anchor&&anchor.length)?fitInView(eles,anchor):fitInView(eles);
    normEdges(); if(btn) btn.classList.remove('busy'); arranging=false; setStat(bbox?'selection rearranged':'layout rearranged'); });
  lay.run();
}
document.getElementById('arrange').addEventListener('click', autoArrange);
// ---- grow from the web (scrape-on-miss) ----
let growES=null;
// Highlight the grow result set like a normal search: un-dim the results (which reveals their
// names — a dimmed node has text-opacity:0), dim everything else, focus the top. Returns the set.
function applyGrowHighlight(ids){
  if(!cy) return null; ids=(ids||[]).filter(id=>cy.getElementById(id).length); if(!ids.length) return null;
  let set=cy.collection(); ids.forEach(id=>{ set=set.union(cy.getElementById(id)); });
  set=set.union(set.edgesWith(set));
  cy.elements().removeClass('focus');
  cy.elements().difference(set).addClass('dim'); set.removeClass('dim');
  const top=cy.getElementById(ids[0]); if(top&&top.length) top.addClass('focus');
  return set;
}
function runGrow(q, seed){
  if(!q.trim()) return;
  // Grow-from-web is FREE for ALL users (anonymous included) — it's the core asset. Server-funded,
  // with an invisible per-IP abuse cap. No sign-in, no paid plan, no click required.
  stopReason(); if(growES){ try{growES.close();}catch(e){} }
  // Clear any leftover dim/focus from a prior search so freshly-grown nodes (and their names) are
  // not hidden — a node left with the .dim class renders faint AND with text-opacity:0 (no label).
  if(cy){ cy.nodes().stop(true); cy.edges().stop(true); cy.elements().removeClass('focus lbl dim'); }
  // Invisible to the user: this presents EXACTLY like a normal brain search (same title, stat,
  // cards). The web-grow source is never surfaced — results just appear, as if from the brain.
  const p=document.getElementById('panel'); p.classList.add('show');
  const gb=document.getElementById('grow'); if(gb) gb.disabled=true;
  // SEED with our high-score index hits (passed from doGlobal) so they show as cards immediately, then
  // append fresh web nodes (deduped). The user sees BOTH the index results AND the grown ones.
  const items=(seed||[]).slice(); const _seen=new Set(items.map(it=>it.id));
  const title='Results for “'+q+'”'; let growRelated=[];
  // Always present BY SCORE descending — so the high-relevance fresh web nodes (often 0.7-0.9) sit
  // ABOVE the weaker index seed (~0.45), instead of below it just because the index loaded first.
  const sortedItems=()=>items.slice().sort((a,b)=>(Number(b.score)||0)-(Number(a.score)||0));
  const showSorted=()=>showResults(sortedItems(), title);
  if(items.length){ showSorted(); setStat(items.length+' from index · finding more…');
    applyGrowHighlight(items.map(it=>it.id)); }
  else { p.innerHTML=backBtn()+'<h3>Searching…</h3><div id="rq" class="rq">“'+esc(q)+'”</div>'; setStat('searching…'); }
  // Surface EXISTING related brain nodes right away — they sit below the grow floor but are still
  // relevant, so load them into the graph so related knowledge appears around the new results.
  // Their card data is ALSO kept (growRelCards): when the index is empty AND grow lands nothing
  // (a 30-min cooldown repeat, or an entity-pair question no single page answers — founder catch
  // 2026-08-08 "Does Loblaws offer OINP assistance?": 34 on-topic OINP pages all at 0.30-0.44,
  // just under the 0.45 floor), the done-handler shows these as clearly-labeled closest knowledge
  // instead of a dead "No results".
  let growRelCards=[];
  fetch(withToken('/brain/graph/search?min_score=0.25&q='+encodeURIComponent(q))).then(r=>r.json()).then(d=>{
    const sc=d.scores||{}, rin=d.info||{}; const rel=(d.ranked||[]).filter(id=>(sc[id]||0)>0).slice(0,8);
    growRelated=rel.slice();
    growRelCards=rel.map(id=>{ const b=rin[id]||{}; return {id, label:b.label, score:sc[id],
      snippet:b.snippet, highlight:b.highlight, full:b.full, evidence:b.evidence,
      source_url:b.source_url, item_url:b.item_url, lead_image:b.lead_image, match:b.match,
      tag:b.tag, moreFrom:b.more_from_source}; }).filter(c=>c.label);
    if(rel.length) ensureLoaded(rel).then(()=>applyGrowHighlight(items.map(it=>it.id).concat(growRelated))).catch(()=>{});
  }).catch(()=>{});
  growES=new EventSource('/brain/graph/grow?q='+encodeURIComponent(q)+esAuth()+geoNearParam());
  growES.onmessage=ev=>{ let d; try{ d=JSON.parse(ev.data); }catch(e){ return; }
    if(d.type==='node'){ const it=d.item;
      if(it && it.id && !_seen.has(it.id)){ _seen.add(it.id); items.push(it);   // dedupe vs the index seed
        // load NOW so the card is clickable as it appears, then un-dim it so its name shows
        ensureLoaded([it.id]).then(()=>applyGrowHighlight(items.map(x=>x.id).concat(growRelated))).catch(()=>{}); }
      showSorted(); setStat(items.length+' result'+(items.length===1?'':'s')); }
    else if(d.type==='answer'){ RES.dated=d.text; renderResults(); }   // synthesized dated answer above the cards
    else if(d.type==='done'){ try{growES.close();}catch(e){} if(gb) gb.disabled=false;
      if(!items.length){
        // Never a dead end when the brain HAS nearby knowledge: an entity-pair question no single
        // page answers ("Does Loblaws offer OINP assistance?") or a cooldown repeat used to show
        // a bare "No results" while 30+ on-topic pages sat just under the relevance floor. Show
        // them, honestly labeled — the deep-research CTA renders above the cards as usual.
        if(growRelCards.length){
          showResults(growRelCards.slice(), 'Closest knowledge for “'+q+'” — no direct answer yet');
          applyGrowHighlight(growRelCards.map(c=>c.id));
          setStat(growRelCards.length+' related — no direct answer yet'); return; }
        const pp=document.getElementById('panel'); pp.innerHTML=backBtn()+'<h3>No results</h3><p class="muted">Nothing found for that query.</p>'
        +'<div class="drcta"><button type="button" id="drgo0" class="cdrbtn">'+_svg(_P.grow,14)+'<span>Deep research this question</span></button><span class="cdrhint">searches the web across sub-questions</span></div>';
        const _b=document.getElementById('drgo0'); if(_b) _b.addEventListener('click',()=>deepResearch(_lastSearchQ||q)); setStat('no results'); return; }
      setStat(items.length+' result'+(items.length===1?'':'s'));
      if(!RES.dated) loadAnswer(q);   // no dated answer (non-time-sensitive grow) → featured-snippet answer over the new nodes
      // Lazy-load just the grown nodes (+neighbourhoods) so their result cards are clickable —
      // search-first, never a full reload. Then LAY THEM OUT (cose) so they spread instead of
      // piling on one point, highlight the set (reveals names), and fit the view.
      const newIds=items.map(it=>it.id).filter(Boolean);
      // Register a navigable RESULTS view so Back from a clicked node returns to these grow results.
      // (Grow previously rendered results without a nav entry, so navTo(node) pushed a stale view and
      // Back fell through to home — the reported bug.) home ‹ results ‹ node.
      navStack=[{t:'home'}];
      view={t:'results', q, title, items:sortedItems(), dated:RES.dated, ids:newIds.concat(growRelated)};
      lastResultsView=view;   // Reopen returns to these grow results
      histAttachSearchView(q, view);   // token plans: History reopens THESE results, no re-run
      ensureLoaded(newIds).then(()=>{
        const allIds=newIds.concat(growRelated).filter(id=>cy.getElementById(id).length);
        applyGrowHighlight(allIds);
        showSorted();
        // Whole result block + nodes are in → run the SAME auto-arrange the ▦ button does, so the
        // grown results settle into a visibly-structured layout instead of a pile. (view.t==='results')
        setTimeout(()=>autoArrange(), 360);
      }).catch(()=>showSorted());
      // Connect the new nodes to EXISTING relevant nodes: edges are built (build_edges) just after
      // grow, so re-pull neighbourhoods once they're ready (two passes cover slower rebuilds).
      // Neighbours + edges land AFTER the first arrange (7s/16s passes) — re-run the arrange once each
      // pass settles, IF the user is still on these results, so the late arrivals join the layout
      // instead of leaving part of the result set unarranged.
      const vref=view;
      const reconnect=async()=>{ await connectNodes(newIds);
        if(view===vref && cy.nodes(':selected').length<2) setTimeout(()=>{ if(view===vref && !arranging) autoArrange(); }, 900); };
      setTimeout(reconnect, 7000);
      setTimeout(reconnect, 16000); }
  };
  growES.onerror=()=>{ try{growES.close();}catch(e){} if(gb) gb.disabled=false; setStat('search unavailable'); };
}
// ---- sign in (gates AI features); standard search/browse stays anonymous ----
// Embedded in the Next.js dashboard (?embed=1): same-origin, so inherit the dashboard's
// session token (localStorage 'access_token') and hide the standalone sign-in chrome.
const EMBED = new URLSearchParams(location.search).get('embed')==='1';
if(EMBED){ document.body.classList.add('embed');
  const _ab=document.getElementById('authbtn'); if(_ab) _ab.style.display='none';
  const _br=document.getElementById('brand'); if(_br) _br.style.display='none'; }
// SECURITY (2026-07-18): even embed no longer threads the JWT through ?token= (it leaks into
// server logs + the Referer header). The embed iframe is SAME-ORIGIN with /brain, so once we park
// the parent's token in the HttpOnly sb_session cookie it rides every fetch + EventSource
// automatically — nothing in a URL. EMBED_COOKIE_OK flips true after that one-time establish; until
// then (or if it fails) we fall back to the old ?token= so auth never hard-breaks.
let EMBED_COOKIE_OK=false;
const TKEY='sb_token';     // legacy localStorage JWT (migrated to the HttpOnly cookie on boot)
const SKEY='sb_sess';      // NON-sensitive presence hint ('1' = we have a session cookie); never the token
let ME=null;   // server-validated identity + plan (from /brain/me); null = not signed in
// STANDALONE viewer authenticates via the HttpOnly `sb_session` cookie (set by /brain/auth/login
// after login) — the JWT is no longer JS-readable, so an XSS can't steal it, and it rides every
// same-origin request (fetch + EventSource) automatically. authToken() therefore returns '' here.
// EMBED (dashboard iframe) keeps the parent's localStorage access_token via ?token= (unchanged).
// Standalone always uses the cookie (returns ''). Embed uses the cookie TOO once established;
// only until then (or on establish failure) does it fall back to the parent's localStorage token.
function authToken(){ return (EMBED && !EMBED_COOKIE_OK) ? (localStorage.getItem('access_token')||'') : ''; }
// Append the JWT to an EventSource/SSE URL only when we still lack a cookie (embed pre-establish or
// establish failure). Once EMBED_COOKIE_OK, the same-origin cookie authenticates SSE → no ?token=.
function esAuth(){ const t=authToken(); return t?('&token='+encodeURIComponent(t)):''; }
// Hand a JWT to the backend, which parks it in the HttpOnly sb_session cookie (same-origin, works in
// the embed iframe too). Embed also keeps the localStorage copy as a pre-cookie fallback. True on ok.
// Sessions are set only by this install's own sign-in (/brain/auth/login); a token handed over
// from elsewhere is never accepted.
async function establishSession(t){ return false; }
// Embed boot: establish the cookie from the parent's token BEFORE any authed fetch/SSE fires, so the
// token never has to ride a URL. Best-effort — a failure just leaves EMBED_COOKIE_OK=false (fallback).
async function embedEstablish(){
  if(!EMBED) return;
  const t=localStorage.getItem('access_token')||'';
  if(!t) return;
  EMBED_COOKIE_OK=false;
}
function clearSession(){ localStorage.removeItem(SKEY); localStorage.removeItem(TKEY); }
// One-time migration: an existing user still has the JWT in localStorage from before the cookie
// switch. Move it into the cookie, then PURGE the JS-readable copy.
async function migrateLegacyToken(){
  if(EMBED) return;
  const legacy=localStorage.getItem(TKEY);
  if(legacy && localStorage.getItem(SKEY)!=='1'){ try{ await establishSession(legacy); }catch(e){} }
  localStorage.removeItem(TKEY);
}
// authed() is now SERVER-TRUTH: a stale/expired token no longer reads as "signed in".
function authed(){ return !!(ME && !ME.anonymous); }
function canLLM(){ return authed() && !!ME.can_use_llm; }   // paid = any LLM plan ($20 sub or BYOM)
// EXACT history restore (saved chat/reason/analysis transcripts) is for the server-funded TOKEN plans
// only — $10/$20, which have a monthly token allowance (tokens_per_month>0). The $5 BYOM plan
// (tokens_per_month==0) and free tier do NOT persist transcripts; their History entries re-run.
function canSaveHistory(){ return canLLM() && !!(ME && ME.can_save_history); }
async function loadMe(){
  // Standalone can't read the HttpOnly cookie, so a NON-sensitive presence hint decides whether to
  // ask /brain/me (avoids a needless call for never-signed-in visitors). Embed uses its token.
  const hasSession = EMBED ? !!authToken() : (localStorage.getItem(SKEY)==='1');
  if(!hasSession){ ME=null; updateAuthUI(); return; }
  try{ ME=await apiSend('GET','/brain/me'); }
  catch(e){ ME=null; if(e.status===401) clearSession(); }                  // never clears the embed access_token
  if(ME && ME.anonymous){ ME=null; clearSession(); }                       // stale session → drop it, show Sign in
  // A saved profile location becomes THE serving location for this browser (beats gps/ip GEO).
  if(ME && ME.location){ GEO=ME.location; try{ localStorage.setItem('sb_geo',JSON.stringify(GEO)); }catch(e){} }
  else if(typeof GEO!=='undefined' && GEO && GEO.source==='profile'){ GEO=null; try{ localStorage.removeItem('sb_geo'); }catch(e){} }
  updateAuthUI();
  // Paid research state follows the account: pull server collections (additive merge) and warm the
  // saved-workbenches list, so nothing "resets" after sign-out or on a new device.
  if(canLLM()){
    if(typeof collSyncPull==='function') collSyncPull();
    if(typeof wbFetchList==='function') wbFetchList(true).then(()=>{ if(sidePanel==='collection') renderWorkbenches(); }).catch(()=>{});
  }
}
function updateAuthUI(){
  const inn=authed(); const b=document.getElementById('authbtn');
  if(b){ b.classList.toggle('in',inn); b.title=inn?((ME&&ME.full_name)||'Account'):'Sign in';
    const ava=document.getElementById('authava'); if(ava) ava.innerHTML = inn ? esc((ME&&ME.initials)||'·') : _svg(_P.user,18); }
  applyPlanUI();
}
// Show the AI features (Reason/Chat/Analyze/Compare/Grow) as LOCKED unless the user has a plan.
// We don't disable them — a click flows to gateLLM() which opens sign-in or the upgrade prompt,
// so the user learns *why* it's locked instead of a dead button.
function applyPlanUI(){
  const llm=canLLM(), why=authed()?'AI is not set up on this install':'Sign in to use AI features';
  [['reason','Reason over the graph (glass-box)'],['chatbtn','Chat with the brain'],
   ['aiquick','AI — Reason or Chat'],['grow','Grow the brain from the web'],
   ['histbtn','History — your past searches, reasoning, analyses, comparisons & chats'],
   ['selanalyze','Analyze selection'],['selcompare','Compare selection'],
   ['selanalyze2','Analyze selection'],['selcompare2','Compare selection'],
   ['selanalyzeM','Analyze selection'],['selcompareM','Compare selection']].forEach(([id,t])=>{
    const el=document.getElementById(id); if(el){ el.classList.toggle('locked',!llm); el.title=llm?t:why; } });
}
function openAuth(tab){ closeBarPopovers&&closeBarPopovers('authpop'); const p=document.getElementById('authpop'); if(!p) return;
  setAuthTab(tab||'signin'); renderLocRow('anonloc'); p.classList.add('show'); const e=document.getElementById('authemail'); if(e) e.focus(); }
function openUpsell(){ closeBarPopovers&&closeBarPopovers('upsellpop'); const p=document.getElementById('upsellpop'); if(p) p.classList.add('show'); }
// Gate an AI action: returns true if allowed; else opens sign-in or the upgrade prompt.
function gateLLM(){ if(!authed()){ openAuth('signin'); setStat('sign in to use AI features'); return false; }
  if(!canLLM()){ openUpsell(); setStat('AI is not set up on this install'); return false; } return true; }
// Sign-in goes to this install's own /brain/auth endpoints. The server sets the HttpOnly session
// cookie; the token is never readable here. SKEY is only a hint that a cookie exists.
async function _authPost(path, body){
  const r=await fetch(path,{method:'POST',credentials:'same-origin',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const d=await r.json().catch(()=>({}));
  if(!r.ok) throw new Error((d&&d.detail)||'That did not work — try again');
  localStorage.setItem(SKEY,'1');
}
async function doLogin(email, pw){ await _authPost('/brain/auth/login',{email:email,password:pw}); await loadMe(); }
// No open sign-up: people join through an invitation link from an owner or admin.
let authTab='signin';
function setAuthTab(t){ authTab=t;
  document.getElementById('tabsignin').classList.toggle('active',t==='signin');
  document.getElementById('authname').style.display = t==='register' ? '' : 'none';
  document.getElementById('authgo').textContent = t==='register' ? 'Create account' : 'Sign in';
  const err=document.getElementById('autherr'); if(err) err.textContent='';
}
function renderProfile(){
  if(!ME) return;
  document.getElementById('pfava').textContent = ME.initials||'·';
  document.getElementById('pfname').textContent = ME.full_name||'Your account';
  document.getElementById('pfemail').textContent = ME.email||'';
  const co=document.getElementById('pfcompany');
  co.innerHTML = _svg(_P.team,15)+'<span>'+esc(ME.tenant_name||'No company')+'</span>'+(ME.role?'<span class="role">'+esc(ME.role)+'</span>':'');
  const pb=document.getElementById('pfbilling'); if(pb) pb.style.display=ME.can_manage_people?'':'none';
  // Friendly plan badge — no token jargon: tier name + a "monthly limit" bar.
  const pl=document.getElementById('pfplan'), p=ME.plan;
  if(p){
    const tot=p.tokens_per_month||0, rem=Math.max(0,p.tokens_remaining||0);
    const pctLeft = tot>0 ? Math.round(rem/tot*100) : 100;
    const ai = ME.can_use_llm ? '<span class="badge paid">AI on</span>' : '<span class="badge free">AI not set up</span>';
    pl.innerHTML='<div class="pl1"><span>'+esc(p.display_name||'Self-hosted')+'</span>'+ai+'</div>'
      + (tot>0 ? '<div class="bar"><i style="width:'+pctLeft+'%"></i></div><div class="sub">'+pctLeft+'% of the monthly AI limit left for your company</div>'
               : '<div class="sub">'+(ME.can_use_llm?'No monthly limit':'An admin connects the AI model')+'</div>');
  } else {
    pl.innerHTML='<div class="pl1"><span>Not in a company</span><span class="badge free">Search only</span></div>'
      +'<div class="sub">Ask an admin to add you to your company.</div>';
  }
  renderProfileLoc();
}
// ---- location (Google-style): show where results are served for, editable in place ----
// Effective place = user-set location (account 'profile' or browser-local 'manual') else the
// device/IP GEO baseline. ONE row, two homes: #pfloc in the signed-in avatar menu (persists on
// the account, every plan incl. Free) and #anonloc in the sign-in popover (anonymous — geocoded
// via the open /brain/geo/resolve, persisted only in this browser's GEO). Saving immediately
// becomes the GEO every search/grow uses; "Auto" reverts to device/IP.
function locSourceNote(l){ if(!l||l.source==='none') return '';
  return (l.source==='profile'||l.source==='manual')?'set by you':(l.source==='gps'?'from your device':'from your network'); }
function locLabelOf(l){ if(!l||l.source==='none') return '';
  return l.label || [l.suburb,l.city,l.region,l.country].filter(function(b){return !!b;}).slice(0,3).join(', '); }
function renderLocRow(boxId, editing){
  const box=document.getElementById(boxId); if(!box) return;
  // Every render REPLACES the clicked button, so by the time the click bubbles to the document
  // close-on-outside handler its target is a DETACHED node — contains() fails and the whole
  // popover shuts (the "Set does nothing" bug, founder 2026-08-16). Swallow bubbling here.
  box.onclick=function(e){ e.stopPropagation(); };
  const onAccount = boxId==='pfloc' && authed();
  const cur=(onAccount&&ME&&ME.location)||((typeof GEO!=='undefined')?GEO:null);
  const isSet = onAccount ? !!(ME&&ME.location) : !!(cur&&(cur.source==='manual'||cur.source==='profile'));
  if(editing){
    box.innerHTML=_svg(_P.pin,15)+'<input id="'+boxId+'in" type="text" placeholder="Neighbourhood, City — or City, Country" maxlength="120">'
      +'<button class="locbtn" id="'+boxId+'save" type="button">Save</button>'
      +(isSet?'<button class="locbtn" id="'+boxId+'auto" type="button" title="Forget the set location — follow your device/network again">Auto</button>':'')
      +'<div class="locerr" id="'+boxId+'err"></div>';
    const inp=document.getElementById(boxId+'in');
    inp.value=(cur&&(cur.source==='manual'||cur.source==='profile')&&cur.label)||''; inp.focus();
    const err=document.getElementById(boxId+'err');
    async function save(){ const q=inp.value.trim(); if(!q){ err.textContent='Type a place first.'; return; }
      err.textContent='';
      try{ const d=await apiSend('POST', onAccount?'/brain/me/location':'/brain/geo/resolve', {q:q});
        if(onAccount) ME.location=d;
        GEO=d; try{ localStorage.setItem('sb_geo',JSON.stringify(d)); }catch(e){}
        renderLocRow(boxId); setStat('location updated — results now serve for '+(d.label||q)); }
      catch(e){ if(e.status===401&&onAccount){ actErr(e); return; } err.textContent=e.message||'Could not find that place.'; } }
    document.getElementById(boxId+'save').addEventListener('click',save);
    inp.addEventListener('keydown',function(e){ if(e.key==='Enter') save(); });
    const auto=document.getElementById(boxId+'auto');
    if(auto) auto.addEventListener('click',async function(){
      try{
        if(onAccount){ const d=await apiSend('DELETE','/brain/me/location',null);
          ME.location=null; GEO=(d&&d.source!=='none')?d:null; }
        else { let d=null; try{ d=await apiSend('GET','/brain/geo'); }catch(e){}
          GEO=(d&&d.source!=='none')?d:null; }
        try{ if(GEO) localStorage.setItem('sb_geo',JSON.stringify(GEO)); else localStorage.removeItem('sb_geo'); }catch(e){}
        renderLocRow(boxId); setStat('location follows your device again'); }
      catch(e){ err.textContent=e.message||'Could not update.'; } });
    return;
  }
  const lbl=locLabelOf(cur), src=locSourceNote(cur);
  box.innerHTML=_svg(_P.pin,15)
    +'<span class="loctxt">'+(lbl?esc(lbl):'Location not set')+(lbl&&src?' <span class="locsrc">· '+esc(src)+'</span>':'')+'</span>'
    +'<button class="locbtn" id="'+boxId+'edit" type="button">'+(isSet?'Change':'Set')+'</button>';
  document.getElementById(boxId+'edit').addEventListener('click',function(){ renderLocRow(boxId, true); });
}
function renderProfileLoc(editing){ renderLocRow('pfloc', editing); }
(function(){
  const btn=document.getElementById('authbtn'), pop=document.getElementById('authpop'),
        prof=document.getElementById('profilepop'), up=document.getElementById('upsellpop'), err=document.getElementById('autherr');
  if(!btn) return;
  btn.addEventListener('click',e=>{ e.stopPropagation();
    if(authed()){ const on=!prof.classList.contains('show'); closeBarPopovers('profilepop'); prof.classList.remove('show');
      if(on){ renderProfile(); prof.classList.add('show'); } return; }
    const on=!pop.classList.contains('show'); closeBarPopovers('authpop'); pop.classList.remove('show');
    if(on){ setAuthTab('signin'); renderLocRow('anonloc'); pop.classList.add('show'); document.getElementById('authemail').focus(); } });
  document.getElementById('tabsignin').addEventListener('click',()=>setAuthTab('signin'));
  async function submit(){ err.textContent='';
    const email=document.getElementById('authemail').value.trim(), pw=document.getElementById('authpw').value;
    try{
      await doLogin(email, pw); pop.classList.remove('show');
    }catch(e){ err.style.color=''; err.textContent=String(e.message||e); } }
  document.getElementById('authgo').addEventListener('click',submit);
  document.getElementById('authpw').addEventListener('keydown',e=>{ if(e.key==='Enter') submit(); });
  // profile actions
  document.getElementById('pfsignout').addEventListener('click',async()=>{
    try{ if(!EMBED) await fetch('/brain/auth/logout',{method:'POST',credentials:'same-origin'}); }catch(e){}
    clearSession(); ME=null; prof.classList.remove('show'); updateAuthUI();
    // the signed-out browser must not keep serving for the previous user's SET location
    if(typeof GEO!=='undefined' && GEO && GEO.source==='profile'){ GEO=null; try{ localStorage.removeItem('sb_geo'); }catch(e){} try{ track(false); }catch(e){} }
    setStat('signed out'); });
  document.getElementById('pfaccount').addEventListener('click',()=>window.open('/brain/people/manage','_blank'));
  document.getElementById('pfbilling').addEventListener('click',()=>window.open('/brain/people/manage','_blank'));
  document.getElementById('pfteam').addEventListener('click',()=>window.open('/brain/people/manage#admin','_blank'));
  document.getElementById('pfskills').addEventListener('click',()=>window.open('/brain/console/skills','_blank'));
  document.getElementById('pffeed').addEventListener('click',()=>window.open('/brain/console/feed','_blank'));
  document.getElementById('pfforum').addEventListener('click',()=>window.open('/brain/console/forum','_blank'));
  document.getElementById('pfsources').addEventListener('click',()=>window.open('/brain/console/sources','_blank'));
  document.getElementById('pfadmin').addEventListener('click',()=>window.open('/brain/console/admin','_blank'));
  // Admin is for the operator of this install only; shown each time the menu opens.
  btn.addEventListener('click',()=>{ const a=document.getElementById('pfadmin'); if(a) a.style.display=(ME&&ME.is_admin)?'':'none'; });
  document.getElementById('upsellbilling').addEventListener('click',()=>{ up.classList.remove('show'); });
  document.addEventListener('click',e=>{ [pop,prof,up].forEach(el=>{ if(el && !el.contains(e.target) && !btn.contains(e.target)) el.classList.remove('show'); }); });
})();
// ---- clusters (NH9): hierarchical theme panel, click → highlight + summary + related ----
let CL=[], clById={}, clActive=null;
async function loadClusters(){
  try{ const d=await (await fetch('/brain/clusters')).json(); CL=d.clusters||[]; }
  catch(e){ CL=[]; }
  clById={}; CL.forEach(c=>clById[c.cluster_id]=c);
  renderClusters();
}
function clPathKey(l){ const p=l.parent_cluster_id&&clById[l.parent_cluster_id]; return (p?(p.label+' / '):'')+(l.label||'—'); }
function clLeafIds(c){ return c.level>=1 ? CL.filter(x=>x.parent_cluster_id===c.cluster_id).map(x=>x.cluster_id) : [c.cluster_id]; }
function clRow(l){ return '<div class="clrow" data-cid="'+l.cluster_id+'"><span class="dot" style="background:'+colorFor(clPathKey(l))+'"></span>'+esc(l.label||'Cluster')+'<span class="cc">'+l.member_count+'</span></div>'; }
function renderClusters(){
  const box=document.getElementById('clusters');
  const parents=CL.filter(c=>c.level>=1), leaves=CL.filter(c=>(c.level||0)===0);
  if(!CL.length){ box.innerHTML='<h4>Clusters</h4><div class="muted" style="font-size:12px">No clusters yet — grow or ingest knowledge, then they appear here.</div>'; return; }
  let h='<h4>Clusters · '+leaves.length+'</h4>';
  parents.forEach(p=>{ h+='<div class="clpar" data-cid="'+p.cluster_id+'">▸ '+esc(p.label||'Theme')+'<span class="cc">'+p.member_count+'</span></div>';
    leaves.filter(l=>l.parent_cluster_id===p.cluster_id).forEach(l=>{ h+=clRow(l); }); });
  const orphans=leaves.filter(l=>!l.parent_cluster_id);
  if(orphans.length){ if(parents.length) h+='<div class="clpar" style="cursor:default;color:#9aa3b5">Ungrouped</div>'; orphans.forEach(l=>{ h+=clRow(l); }); }
  h+='<div class="cldetail" id="cldetail"></div>';
  box.innerHTML=h;
  box.querySelectorAll('.clrow,.clpar[data-cid]').forEach(el=>el.addEventListener('click',()=>selectCluster(el.getAttribute('data-cid'))));
}
async function selectCluster(cid){
  const c=clById[cid]; if(!c||!cy) return;
  clActive=cid;
  document.querySelectorAll('#clusters .clrow').forEach(el=>el.classList.toggle('active',el.getAttribute('data-cid')===cid));
  const leafIds=clLeafIds(c);
  const memberOf=n=>n.data('kind')!=='cluster' && leafIds.indexOf(n.data('cluster_id'))>=0;   // exclude macro bubbles
  let sel=cy.nodes().filter(memberOf);
  if(lodMode && !sel.length){ for(const lid of leafIds){ await expandCluster(lid); } sel=cy.nodes().filter(memberOf); }
  cy.batch(()=>{ cy.elements().addClass('dim'); sel.removeClass('dim');
    sel.connectedEdges().forEach(e=>{ if(sel.contains(e.source())&&sel.contains(e.target())) e.removeClass('dim'); }); });
  if(sel.length) fitInView(sel);
  const det=document.getElementById('cldetail');
  const rel=(c.related_clusters||[]).filter(r=>clById[r.cluster_id]);
  const relH=rel.length?('<div style="margin-top:7px"><b>Related</b><br>'+rel.map(r=>'<span class="clchip" data-cid="'+r.cluster_id+'">'+esc(clById[r.cluster_id].label||r.label||'')+'</span>').join('')+'</div>'):'';
  det.innerHTML='<b>'+esc(c.label||'Cluster')+'</b> · '+c.member_count+' items'
    +(c.summary?'<div style="margin-top:5px">'+esc(c.summary)+'</div>':'<div class="muted" style="margin-top:5px">No summary yet.</div>')+relH;
  det.classList.add('show');
  det.querySelectorAll('.clchip').forEach(el=>el.addEventListener('click',()=>selectCluster(el.getAttribute('data-cid'))));
}
// ---- left-side panels: clusters / filters / saved are mutually exclusive (one slot) ----
const SIDE={clusters:'clbtn',filters:'flbtn',saved:'savedbtn',mysaved:'mysavedbtn',history:'histbtn',collection:'collbtn',minimized:'minbtn'};
let sidePanel=null;
function toggleSide(name){
  sidePanel=(sidePanel===name)?null:name;
  for(const pan in SIDE){ const box=document.getElementById(pan), b=document.getElementById(SIDE[pan]);
    const on=sidePanel===pan; if(box) box.style.display=on?'block':'none'; if(b) b.classList.toggle('active',on); }
  if(sidePanel==='clusters') loadClusters();
  else if(sidePanel==='saved') loadSaved();
  else if(sidePanel==='mysaved') loadMySaved();
  else if(sidePanel==='history') renderHistory();
  else if(sidePanel==='collection') renderCollection();
  else if(sidePanel==='minimized') renderMinimized();
}
function closeSide(){ if(sidePanel) toggleSide(sidePanel); }   // close whatever side panel is open
document.getElementById('clbtn').addEventListener('click',()=>toggleSide('clusters'));
document.getElementById('flbtn').addEventListener('click',()=>toggleSide('filters'));
document.getElementById('savedbtn').addEventListener('click',()=>toggleSide('saved'));
document.getElementById('mysavedbtn').addEventListener('click',()=>toggleSide('mysaved'));
// History is a paid feature — a free/anon user gets the upgrade prompt instead of the panel.
document.getElementById('histbtn').addEventListener('click',()=>{ if(!canLLM()){ gateLLM(); return; } toggleSide('history'); });
// Research collection is a paid feature; the minimized tray is free.
document.getElementById('collbtn').addEventListener('click',()=>toggleSide('collection'));
document.getElementById('minbtn').addEventListener('click',()=>toggleSide('minimized'));
// Every side pane gets a close ✕ in its <h4>. Panes re-render their own innerHTML in several
// states, so an observer re-injects the button whenever content changes (idempotent).
function ensurePaneClose(id){ const box=document.getElementById(id); if(!box) return;
  const h=box.querySelector('h4'); if(!h || h.querySelector('.paneclose')) return;
  const x=document.createElement('span'); x.className='paneclose'; x.title='Close'; x.textContent='✕';
  x.addEventListener('click',e=>{ e.stopPropagation(); closeSide(); }); h.appendChild(x); }
['clusters','saved','mysaved','history','collection','minimized'].forEach(id=>{ const box=document.getElementById(id); if(!box) return;
  new MutationObserver(()=>ensurePaneClose(id)).observe(box,{childList:true}); });
ensurePaneClose('filters');   // filters has a static <h4> (never re-rendered)
// Click anywhere OUTSIDE the open side pane (and outside its toggle button + the nav rail/menu)
// closes it immediately. The search results / node-detail #panel is exempt — only the list panes
// (History / Clusters / Filters / Saved / Collection / Minimized) auto-close on an outside click.
document.addEventListener('click', e=>{
  if(!sidePanel) return;
  const box=document.getElementById(sidePanel);
  if(box && box.contains(e.target)) return;                       // click inside the pane
  // Buttons inside a pane (collection tabs, actions, history chips…) re-render the pane's innerHTML
  // in their own click handler, which runs BEFORE this one — so e.target is already detached and
  // contains() lies. The dispatch-time event path still holds the pane; a detached target is never
  // treated as an outside click. (This was closing the Collections pane on every button press.)
  const path=(e.composedPath && e.composedPath())||[];
  if(box && path.indexOf(box)>=0) return;
  if(e.target && e.target.nodeType===1 && !document.documentElement.contains(e.target)) return;
  const btn=document.getElementById(SIDE[sidePanel]);
  if(btn && btn.contains(e.target)) return;                       // its rail/toggle button
  if(e.target.closest && e.target.closest('#rail,#menupop,#menubtn,#navbtn,#tools,#selmobile')) return;
  closeSide();
});

// ===================== Research collection (paid) + minimized panels + panel chrome =====================
// A research workspace: gather nodes across MANY searches into one set, then view/relate/analyze/
// chat/compare across just those nodes. Persisted in localStorage so a research session survives a
// reload. Paid-only — the gather + AI actions all check canLLM().
// NAMED collections: multiple saved node-sets, one active at a time. `collection` always points at the
// active set's array so all the existing collection code keeps working; the whole store persists under
// COLLKEY2 (the legacy single collection under COLLKEY is migrated in as "Collection A").
const COLLKEY='sb_collection_v1', COLLKEY2='sb_collections_v2';
let collStore=null;
function _collLoadStore(){
  try{ const s=JSON.parse(localStorage.getItem(COLLKEY2)||'null'); if(s&&s.sets&&s.order&&s.order.length&&s.active&&s.sets[s.active]) return s; }catch(e){}
  let legacy=[]; try{ legacy=JSON.parse(localStorage.getItem(COLLKEY)||'[]')||[]; }catch(e){}
  return {order:['a'], names:{a:'Collection A'}, sets:{a:legacy}, active:'a'};
}
collStore=_collLoadStore();
let collection = collStore.sets[collStore.active] || (collStore.sets[collStore.active]=[]);
function _collPersist(){ try{ collStore.sets[collStore.active]=collection; localStorage.setItem(COLLKEY2, JSON.stringify(collStore)); }catch(e){}
  if(typeof collSyncPush==='function') collSyncPush(); }   // paid: write-through to the server store
function collSave(){ _collPersist(); try{ localStorage.setItem(COLLKEY, JSON.stringify(collection)); }catch(e){} updateCollBadge(); }

// ===== Collections server sync (paid) — write-through + additive merge, so collections survive
// sign-out and follow the user across devices. localStorage stays the anon/free/offline store. =====
let _collRev=0, _collSyncT=null;
function collSyncPush(){
  if(!canLLM()) return;
  clearTimeout(_collSyncT); _collSyncT=setTimeout(_collSyncPushNow, 2000);
}
async function _collSyncPushNow(){
  clearTimeout(_collSyncT);
  if(!canLLM()) return;
  try{
    const res=await fetch(withToken('/brain/collections'),{method:'PUT',headers:authHeaders(true),credentials:'same-origin',
      body:JSON.stringify({store:collStore, base_rev:_collRev})});
    if(res.ok){ const d=await res.json(); _collRev=d.rev||(_collRev+1); return; }
    if(res.status===409){   // another device wrote first: merge theirs in, retry once on the fresh rev
      let d=null; try{ d=await res.json(); }catch(e){}
      const det=(d&&d.detail)||{};
      if(det.store){ _collMergeServer(det.store); _collRev=det.rev||0;
        const r2=await fetch(withToken('/brain/collections'),{method:'PUT',headers:authHeaders(true),credentials:'same-origin',
          body:JSON.stringify({store:collStore, base_rev:_collRev})});
        if(r2.ok){ const d2=await r2.json(); _collRev=d2.rev||_collRev; } }
    }
  }catch(e){}
}
// Deterministic ADDITIVE merge of the server store into the local one: union of collections;
// per-collection union of node snapshots (dedup by id); names — server wins unless the local name
// was explicitly renamed (≠ the auto "Collection A" pattern); the locally-active collection stays
// active. Never deletes anything, so sign-in on a second device is additive, not destructive.
function _collMergeServer(sv){
  if(!sv||!sv.sets) return;
  collStore.order=collStore.order||[]; collStore.sets=collStore.sets||{}; collStore.names=collStore.names||{};
  (sv.order||Object.keys(sv.sets)).forEach(id=>{ if(collStore.order.indexOf(id)<0) collStore.order.push(id); });
  Object.keys(sv.sets).forEach(id=>{
    const seen={}, merged=[];
    (collStore.sets[id]||[]).concat(sv.sets[id]||[]).forEach(x=>{
      if(x&&x.id&&!seen[x.id]){ seen[x.id]=1; merged.push(x); } });
    collStore.sets[id]=merged;
    const localName=collStore.names[id], serverName=(sv.names||{})[id];
    const localCustom=localName && !/^Collection [A-Z]$/.test(localName);
    if(serverName && !localCustom) collStore.names[id]=serverName;
    else if(localName) collStore.names[id]=localName;
  });
  if(!collStore.active || !collStore.sets[collStore.active]) collStore.active=collStore.order[0];
  collection=collStore.sets[collStore.active]||[];
  try{ localStorage.setItem(COLLKEY2, JSON.stringify(collStore)); }catch(e){}
  updateCollBadge(); if(sidePanel==='collection') renderCollection();
}
async function collSyncPull(){
  if(!canLLM()) return;
  try{
    const r=await fetch(withToken('/brain/collections'),{headers:authHeaders(),credentials:'same-origin'});
    if(!r.ok) return;
    const d=await r.json(); _collRev=d.rev||0;
    if(d.store) _collMergeServer(d.store);
    _collSyncPushNow();   // push the merged union back (base = the rev we just read)
  }catch(e){}
}
function collIds(){ return collection.map(c=>c.id); }
function collName(id){ return (collStore.names[id]||id); }
function inColl(id){ return collection.some(c=>c.id===id); }
function collSwitch(id){ if(!collStore.sets[id]) return; collStore.sets[collStore.active]=collection; collStore.active=id;
  collection=collStore.sets[id]||(collStore.sets[id]=[]); _collPersist(); updateCollBadge(); renderCollection(); }
function collNew(){ const id='c'+nowMs().toString(36); const nm='Collection '+String.fromCharCode(65+collStore.order.length%26);
  collStore.order.push(id); collStore.names[id]=nm; collStore.sets[id]=[]; collSwitch(id); setStat('new '+nm); }
function collRename(id){ const nm=prompt('Rename collection', collStore.names[id]||''); if(nm==null) return;
  collStore.names[id]=(nm.trim()||collStore.names[id]); _collPersist(); renderCollection(); }
function collDelete(id){ if(collStore.order.length<=1){ setStat('keep at least one collection'); return; }
  collStore.order=collStore.order.filter(x=>x!==id); delete collStore.names[id]; delete collStore.sets[id];
  if(collStore.active===id){ collStore.active=collStore.order[0]; collection=collStore.sets[collStore.active]||[]; }
  _collPersist(); updateCollBadge(); renderCollection(); }
function updateCollBadge(){ const b=document.getElementById('collbadge'); if(!b) return;
  b.textContent=collection.length; b.classList.toggle('show', collection.length>0); }
// Whole feature is paid: prompt sign-in (anon) or upgrade (free) and refuse.
function gateResearch(){ if(canLLM()) return true;
  if(!authed()){ openAuth('signin'); setStat('sign in to use research collections'); }
  else { openUpsell(); setStat('research collections need the AI model to be set up'); }
  return false; }
// Snapshot a node's display fields (from cy when loaded) so the collection list renders even when
// the node isn't currently in the graph.
function _collSnap(id){ const n=cy&&cy.getElementById(id);
  if(n&&n.length) return {id, label:n.data('label')||'', topic:n.data('topic')||'', snippet:n.data('snippet')||'', source_url:n.data('source_url')||''};
  return {id, label:'', topic:'', snippet:'', source_url:''}; }
function addToCollection(ids){
  if(!gateResearch()) return;
  ids=(ids||[]).filter(Boolean); let added=0;
  ids.forEach(id=>{ if(!inColl(id)){ collection.push(_collSnap(id)); added++; } });
  collSave();
  // On mobile the 🧪 rail button is hidden, so guide to the menu (and open the panel so the collect
  // visibly DID something instead of feeling like nothing happened).
  const where = isMobile() ? 'open ☰ menu › Research collection' : 'open 🧪 to study them';
  setStat(added?(added+' added to collection · '+collection.length+' total — '+where):'already in your collection');
  if(added && isMobile() && sidePanel!=='collection') toggleSide('collection');
  else if(sidePanel==='collection') renderCollection();
}
function removeColl(id){ collection=collection.filter(c=>c.id!==id); collSave(); renderCollection(); }
function clearColl(){ collection=[]; collSave(); renderCollection(); setStat('collection cleared'); }
function _collActsHtml(){
  return '<div class="collacts">'
    +'<button data-ca="workbench" class="wide primary">'+_svg(_P.analyze,15)+'Analysis Workbench</button>'
    +'<button data-ca="dual" class="wide">⇄ Compare two collections</button>'
    +'<button data-ca="view">'+_svg(_P.eye,15)+'View only</button>'
    +'<button data-ca="rel">'+_svg(_P.relate,15)+'Relationships</button>'
    +'<button data-ca="analyze">'+_svg(_P.analyze,15)+'Analyze</button>'
    +'<button data-ca="chat">'+_svg(_P.chat,15)+'Chat</button>'
    +'<button data-ca="compare" class="wide">'+_svg(_P.compare,15)+'Compare all</button>'
    +'<button data-ca="clear" class="wide danger">'+_svg(_P.trash,15)+'Clear collection</button>'
    +'</div>';
}
// The collection switcher: tabs for every named collection + New. Click switches the active one.
function _collBarHtml(){
  const tabs=collStore.order.map(id=>'<button class="collcap'+(id===collStore.active?' on':'')+'" data-cc="'+id+'">'
    +esc(clip(collName(id),18))+' <i>'+((collStore.sets[id]||[]).length)+'</i>'
    +(id===collStore.active?'<span class="ccedit" data-ccact="rename" title="Rename">✎</span>'
      +(collStore.order.length>1?'<span class="ccedit" data-ccact="del" title="Delete">✕</span>':''):'')+'</button>').join('');
  return '<div class="collbar">'+tabs+'<button class="collcap add" data-cc="__new">＋ New</button></div>';
}
let _collDualPick=false;
function renderCollection(){
  const box=document.getElementById('collection'); if(!box) return;
  if(!canLLM()){
    box.innerHTML='<h4>Research collections</h4><div class="collgate">Gather nodes across many searches into one workspace, then <b>view them alone, map their relationships, analyze, chat, compare and open the Analysis Workbench</b> across the set — pure research. It needs the AI model, which an admin of this install connects.'
      +'<br><button class="nbtn primary" onclick="openUpsell()">How to turn it on</button></div>'; return;
  }
  const bar=_collBarHtml();
  // Second-collection picker for a dual Workbench comparison.
  if(_collDualPick){
    const others=collStore.order.filter(id=>id!==collStore.active && (collStore.sets[id]||[]).length);
    const opts=others.map(id=>'<button class="nbtn" data-dpick="'+id+'">'+esc(collName(id))+' ('+collStore.sets[id].length+')</button>').join('');
    box.innerHTML='<h4>Research collections</h4>'+bar+'<div class="collgate">Compare <b>'+esc(collName(collStore.active))+'</b> with which collection in the Workbench?<br>'
      +(opts||'<span class="muted">No other non-empty collection yet — hit ＋ New, switch to it and collect some nodes.</span>')
      +'<br><button class="nbtn" data-dpick="__cancel" style="margin-top:8px">Cancel</button></div>';
    _collBindBar(box);
    box.querySelectorAll('[data-dpick]').forEach(b=>b.addEventListener('click',()=>{ const v=b.getAttribute('data-dpick');
      _collDualPick=false; if(v==='__cancel'){ renderCollection(); return; } collLaunchDual(collStore.active, v); }));
    return;
  }
  if(!collection.length){
    box.innerHTML='<h4>Research collections</h4>'+bar+'<div class="collgate">This collection is empty. Turn on <b>Select mode</b> (▣), pick nodes from any search and hit <b>Collect</b> — search again, collect more, repeat. Then study the whole set together from here.</div>'
      +'<div id="wbsavedbox"></div>';
    _collBindBar(box); renderWorkbenches(); return;
  }
  const rows=collection.map(c=>'<div class="collrow" data-id="'+esc(c.id)+'">'
    +'<span class="dot" style="background:'+colorFor(c.topic||'')+'"></span>'
    +'<div class="cmain"><div class="clbl">'+esc(c.label||c.topic||'node')+'</div>'
    +(c.snippet?'<div class="csnip">'+esc(clip(c.snippet,140))+'</div>':'')+'</div>'
    +'<span class="crm" title="Remove">✕</span></div>').join('');
  box.innerHTML='<h4>'+esc(collName(collStore.active))+' ('+collection.length+')</h4>'+bar+_collActsHtml()+'<div>'+rows+'</div>'
    +'<div id="wbsavedbox"></div>';
  _collBindBar(box); renderWorkbenches();
  box.querySelectorAll('.collrow').forEach(el=>{ const id=el.getAttribute('data-id');
    el.addEventListener('click',e=>{ if(e.target.classList.contains('crm')){ e.stopPropagation(); removeColl(id); return; }
      const n=cy&&cy.getElementById(id); if(n&&n.length) pickNode(id); else ensureLoaded([id]).then(()=>pickNode(id)); }); });
  box.querySelectorAll('.collacts button').forEach(b=>b.addEventListener('click',()=>collAction(b.getAttribute('data-ca'))));
}
function _collBindBar(box){
  box.querySelectorAll('.collcap[data-cc]').forEach(b=>b.addEventListener('click',e=>{
    if(e.target.classList.contains('ccedit')){ e.stopPropagation(); const act=e.target.getAttribute('data-ccact');
      if(act==='rename') collRename(collStore.active); else if(act==='del') collDelete(collStore.active); return; }
    const id=b.getAttribute('data-cc'); if(id==='__new') collNew(); else collSwitch(id); }));
}
async function collAction(act){
  if(!gateResearch()) return;
  if(act==='clear'){ clearColl(); return; }
  if(act==='dual'){ _collDualPick=true; renderCollection(); return; }
  const ids=collIds(); if(!ids.length){ setStat('your collection is empty'); return; }
  if(act==='workbench'){ if(ids.length<2){ setStat('add ≥2 nodes to open the Workbench'); return; } setStat('loading collection…'); await ensureLoaded(ids); openWorkbench(ids); return; }
  setStat('loading collection…'); await ensureLoaded(ids);
  if(act==='analyze'){ runReason(document.getElementById('q').value||'', ids); }
  else if(act==='chat'){ openChat(ids,'chat'); }
  else if(act==='compare'){ if(ids.length<2){ setStat('add ≥2 nodes to compare'); return; } openChat(ids,'compare'); }
  else if(act==='view'){ collectionViewOnGraph(ids, false); }
  else if(act==='rel'){ setStat('mapping relationships…'); await connectNodes(ids); collectionViewOnGraph(ids, true); }
}
// Launch the dual (two-collection) Workbench from two named collections.
async function collLaunchDual(idA, idB){
  if(!gateResearch()) return;
  const A=(collStore.sets[idA]||[]).map(c=>c.id), B=(collStore.sets[idB]||[]).map(c=>c.id);
  if(!A.length || !B.length){ setStat('both collections need nodes'); return; }
  setStat('loading both collections…'); await ensureLoaded(A.concat(B));
  openWorkbenchDual({ids:A, name:collName(idA), collId:idA}, {ids:B, name:collName(idB), collId:idB});
}
// Isolate ONLY the collection on the graph (dim everything else) + lay it out. rel=true keeps the
// edges among them labelled so the relationships read clearly.
function collectionViewOnGraph(ids, rel){
  ids=(ids||[]).filter(id=>cy.getElementById(id).length); if(!ids.length){ setStat('nodes still loading…'); return; }
  if(focusMode) setFocus(false);
  let set=cy.collection(); ids.forEach(id=>set=set.union(cy.getElementById(id)));
  const eset=set.union(set.edgesWith(set));
  cy.nodes().stop(true); cy.edges().stop(true); cy.elements().removeClass('focus lbl');
  cy.elements().difference(eset).addClass('dim'); eset.removeClass('dim');
  if(rel) eset.edges().addClass('lbl');
  runLayoutOn(set.nodes(), ()=>{ fitInView(eset, set.nodes().first()); });
  setStat((rel?'relationships across ':'viewing ')+ids.length+' collected node'+(ids.length===1?'':'s'));
}

// ---- minimized panels: set a panel aside (state preserved) and reopen it from the 🗗 tray ----
let minimized=[];
function updateMinBadge(){ const b=document.getElementById('minbadge');
  if(b){ b.textContent=minimized.length; b.classList.toggle('show', minimized.length>0); }
  syncPanPill(); }
// Floating restore pill on the graph for the LATEST minimized panel — same pattern as the
// workbench's ▤ pill, so a minimized search is visibly parked on screen, not only in the 🗗 tray.
// Click restores it; ✕ discards it; extra minimized panels show as a "+n" count (they stay in 🗗).
function syncPanPill(){
  let p=document.getElementById('panrestore');
  if(!minimized.length){ if(p) p.remove(); return; }
  if(!p){ p=document.createElement('button'); p.id='panrestore'; p.type='button';
    document.body.appendChild(p);
    p.addEventListener('click',e=>{ if(e.target.classList.contains('wbr-x')){ e.stopPropagation(); removeMin(0); setStat('discarded'); return; }
      restoreMin(0); }); }
  const m=minimized[0];
  p.innerHTML=_svg(_P.restore,14)+'<span class="prlbl">'+esc(clip(m.label||'Panel',34))+'</span>'
    +(minimized.length>1?'<span class="prmore">+'+(minimized.length-1)+'</span>':'')
    +'<span class="wbr-x" title="Discard">✕</span>';
}
function _viewLabel(v){
  if(!v) return 'Panel';
  if(v.t==='global'||v.t==='scoped') return clip(v.q||'Search',46);
  if(v.t==='results') return clip(v.title||v.q||'Results',46);
  if(v.t==='deep') return clip(v.title||('Deep research: '+(v.q||'')),46);
  if(v.t==='extract') return clip((v.verb||'Extracted')+': '+(v.title||domainOf(v.url||'')||''),46);
  if(v.t==='node'){ const n=cy&&cy.getElementById(v.id); return clip((n&&n.length&&n.data('label'))||'Node',46); }
  return 'Panel';
}
function minimizePanel(){
  if(!view || view.t==='home'){ hidePanel(); if(typeof refreshReopen==='function') refreshReopen(); return; }
  let snap; try{ snap=JSON.parse(JSON.stringify(view)); }catch(e){ snap=view; }
  minimized.unshift({view:snap, label:_viewLabel(view), ts:nowMs()});
  updateMinBadge(); hidePanel(); if(typeof refreshReopen==='function') refreshReopen();
  if(sidePanel==='minimized') renderMinimized();
  setStat('minimized — tap the pill below or the 🗗 tray to reopen');
}
function restoreMin(i){ const m=minimized[i]; if(!m) return; minimized.splice(i,1); updateMinBadge();
  if(sidePanel==='minimized') renderMinimized();
  navStack=[]; view=m.view; applyView(view); }
function removeMin(i){ minimized.splice(i,1); updateMinBadge(); renderMinimized(); }
function renderMinimized(){
  const box=document.getElementById('minimized'); if(!box) return;
  if(!minimized.length){ box.innerHTML='<h4>Minimized panels</h4><div class="collgate">Nothing minimized. Use the – button on a panel to set it aside without losing it; it reopens from here.</div>'; return; }
  const rows=minimized.map((m,i)=>'<div class="minrow" data-i="'+i+'">'+_svg(_P.restore,15)
    +'<span class="mlbl">'+esc(m.label||'Panel')+'</span><span class="crm" title="Discard">✕</span></div>').join('');
  box.innerHTML='<h4>Minimized panels ('+minimized.length+')</h4><div>'+rows+'</div>';
  box.querySelectorAll('.minrow').forEach(el=>{ const i=+el.getAttribute('data-i');
    el.addEventListener('click',e=>{ if(e.target.classList.contains('crm')){ e.stopPropagation(); removeMin(i); return; } restoreMin(i); }); });
}

// ---- panel chrome: Save / Minimize / Close pinned to the panel's top-right corner ----
function placeChrome(){
  const pc=document.getElementById('pchrome'), p=document.getElementById('panel'); if(!pc||!p) return;
  if(!p.classList.contains('show') || !p.innerHTML.trim()){ pc.classList.remove('show'); return; }
  const sb=document.getElementById('pcsave'); if(sb) sb.style.display=_isSearchView(view)?'':'none';
  pc.classList.add('show');
  const r=p.getBoundingClientRect();
  pc.style.top=Math.round(r.top+10)+'px'; pc.style.left=Math.round(r.right-12-pc.offsetWidth)+'px';
}
function _chromeSave(){
  const sb=document.getElementById('pcsave');
  const q=(view&&view.q)||document.getElementById('q').value.trim();
  if(!_isSearchView(view) || !q){ setStat('nothing to save here'); return; }
  if(!authed()){ openAuth('signin'); setStat('sign in to save searches'); return; }
  apiSend('POST','/brain/saved_searches',{query:q}).then(()=>{ setStat('saved — see new matches under ⭑ Saved');
    if(sb) sb.classList.add('on'); if(typeof loadSaved==='function') loadSaved(); }).catch(actErr);
}
// (chrome button icons are set in applyIcons, after _P is defined — here we only wire behaviour)
(function(){
  const sv=document.getElementById('pcsave'), mn=document.getElementById('pcmin'), cl=document.getElementById('pcclose');
  if(sv) sv.addEventListener('click',_chromeSave);
  if(mn) mn.addEventListener('click',minimizePanel);
  if(cl) cl.addEventListener('click',()=>{ hidePanel(); if(typeof refreshReopen==='function') refreshReopen(); placeChrome(); });
})();

// selection "Collect" action — add the selected nodes to the research collection
function _selCollect(){ const ids=selectedIds(); if(ids.length) addToCollection(ids); }
['selcollect2','selcollectM'].forEach(id=>{ const el=document.getElementById(id); if(el) el.addEventListener('click',_selCollect); });
updateCollBadge(); updateMinBadge();
function closeLegend(){ const g=document.getElementById('gear'); if(g&&g.classList.contains('active')) g.click(); }

// ---- Activity history (client-side): every search / reason / analyze / compare / chat, reopenable ----
function histLoad(){ try{ return JSON.parse(localStorage.getItem('sb_hist')||'[]'); }catch(e){ return []; } }
function histSave(h){ try{ localStorage.setItem('sb_hist', JSON.stringify(h.slice(0,60))); }catch(e){} }
function histAdd(t, params, label){
  label=(label||'').trim(); if(!label && t!=='compare') return;
  const h=histLoad(), k=t+'|'+label+'|'+JSON.stringify(params||{});
  if(h.length && h[0]._k===k){ h[0].ts=nowMs(); histSave(h); if(sidePanel==='history') renderHistory(); return; }
  h.unshift({t, params:params||{}, label, ts:nowMs(), _k:k}); histSave(h);
  if(sidePanel==='history') renderHistory();
}
// ---- EXACT search reopen (token plans): store the COMPLETED results view on the History entry so
// reopening a search re-renders the saved cards + graph highlight instantly — NO fresh run. Only the
// heavy fields (full page text, evidence sentences) are stripped so 60 entries stay well inside the
// localStorage quota; a quota overflow just leaves the entry without a view → it falls back to re-run.
function _histSlim(x){ const c=Object.assign({}, x||{}); delete c.full; delete c.evidence; return c; }
function _histStripView(v){
  let c; try{ c=JSON.parse(JSON.stringify(v)); }catch(e){ return null; }
  if(c.info){ const inf={}; Object.keys(c.info).forEach(id=>{ inf[id]=_histSlim(c.info[id]); }); c.info=inf; }
  if(c.items) c.items=c.items.map(_histSlim);
  if(!c.ids || !c.ids.length){ c.ids=(c.lockedId?[c.lockedId]:[]).concat(Object.keys(c.info||{})); }
  return c;
}
function histAttachSearchView(q, v){
  if(!canSaveHistory() || !v) return;
  const h=histLoad(), e=h.find(x=>x.t==='search' && x.params && x.params.q===q);
  if(!e) return;
  const sv=_histStripView(v); if(!sv) return;
  e.params.view=sv; histSave(h);
}
// Reopen a saved search EXACTLY from its stored view — cards, answer, graph highlight — no re-run.
function replaySearch(e){
  let v=null; try{ v=JSON.parse(JSON.stringify(e.params.view)); }catch(err){}
  const q=(e.params&&e.params.q)||e.label||'';
  if(!v){ runSearch(q); return; }
  if(typeof hideLanding==='function') hideLanding();
  stopReason(); hideSuggest(); RES.dated=v.dated||null; RES.datedCites=[];
  setStat('reopening saved results…');
  const done=()=>{ navStack=[{t:'home'}]; view=v; lastResultsView=v; applyView(v); setStat('restored — saved results, no re-run'); };
  ensureLoaded((v.ids||[]).filter(Boolean)).then(done).catch(done);
}
function nowMs(){ return (new Date()).getTime(); }
function histAgo(ts){ const s=Math.floor((nowMs()-ts)/1000); if(s<60)return 'now'; const m=Math.floor(s/60); if(m<60)return m+'m'; const h=Math.floor(m/60); if(h<24)return h+'h'; return Math.floor(h/24)+'d'; }
const _HIC={search:'search',reason:'reason',analyze:'analyze',compare:'compare',chat:'chat',deep:'grow',extract:'extract',wb:'analyze'};
// Filter the History list by activity type. Order = how they read as tabs; only types that have
// entries get a chip (no empty filters). "All" is always first. (Saved-to-brain nodes are NOT
// here — they live in their own "Saved" pane.)
const _HLBL={chat:'Chats',analyze:'Analyses',compare:'Compare',reason:'Reasoning',deep:'Deep research',search:'Searches',extract:'Extractions',wb:'Workbenches'};
let histFilter='all';
function renderHistory(){
  const box=document.getElementById('history'); if(!box) return;
  if(!canLLM()){
    // The session cookie carries the 24h JWT and dies with it — mid-session expiry silently drops
    // the viewer to anonymous, and this pane used to swap to the generic paid-feature upsell,
    // reading as "my history vanished" (founder 2026-08-08) while the entries sat safe in
    // localStorage. Tell the truth per state: signed-out with saved entries → sign back in;
    // genuinely free plan → the upsell.
    const _hn=histLoad().length;
    if(!authed() && _hn){
      box.innerHTML='<h4>History · '+_hn+'</h4><div class="muted" style="font-size:12px">Your '+_hn+' saved item'+(_hn===1?'':'s')+' are safe on this device — your session expired. Sign in again to view and reopen them.</div>'
        +'<div class="drcta" style="margin-top:8px"><button type="button" id="histsignin" class="cdrbtn"><span>Sign in</span></button></div>';
      const _hb=document.getElementById('histsignin'); if(_hb) _hb.addEventListener('click',()=>openAuth('signin'));
      return; }
    box.innerHTML='<h4>History</h4><div class="muted" style="font-size:12px">History needs the AI model, which an admin of this install connects. Once it is on, your searches, reasoning, analyses, comparisons and chats are kept here.</div>'; return; }
  const h=histLoad();
  if(!h.length){ box.innerHTML='<h4>History</h4><div class="muted" style="font-size:12px">Your searches, reasoning, analyses, comparisons and chats show up here so you can reopen them anytime.</div>'; return; }
  const counts={}; h.forEach(e=>{ counts[e.t]=(counts[e.t]||0)+1; });
  if(histFilter!=='all' && !counts[histFilter]) histFilter='all';
  const chip=(key,label,cnt)=>'<span class="hfchip'+(histFilter===key?' on':'')+'" data-f="'+key+'">'+esc(label)+' <i>'+cnt+'</i></span>';
  const chips='<div class="hfilters">'+chip('all','All',h.length)
    + Object.keys(_HLBL).filter(t=>counts[t]).map(t=>chip(t,_HLBL[t],counts[t])).join('')+'</div>';
  // keep the original index so reopen works regardless of the active filter
  const rows=h.map((e,i)=>({e,i})).filter(x=>histFilter==='all'||x.e.t===histFilter)
    .map(({e,i})=>'<div class="clrow histrow" data-i="'+i+'" title="'+esc(e.label)+'">'+_svg(_P[_HIC[e.t]||'search'],14)
        +'<span class="hlbl">'+esc(clip(e.label,32))+'</span><span class="cc">'+histAgo(e.ts)+'</span></div>').join('');
  box.innerHTML='<h4>History · '+h.length+'<span id="histclear" title="Clear history">clear</span></h4>'+chips+rows;
  box.querySelectorAll('.hfchip').forEach(el=>el.addEventListener('click',()=>{ histFilter=el.getAttribute('data-f'); renderHistory(); }));
  box.querySelectorAll('.histrow').forEach(el=>el.addEventListener('click',()=>histReopen(h[+el.getAttribute('data-i')])));
  const cl=document.getElementById('histclear'); if(cl) cl.addEventListener('click',e=>{ e.stopPropagation(); localStorage.removeItem('sb_hist'); histFilter='all'; renderHistory(); });
}
function histReopen(e){
  if(!e) return; if(!canLLM()){ gateLLM(); return; }
  const q=(e.params&&e.params.q)||'', ids=(e.params&&e.params.ids)||[];
  if(q){ const qi=document.getElementById('q'); if(qi) qi.value=q; }
  // search: REPLAY the saved results view exactly (token plans stored it). No stored view → re-run.
  if(e.t==='search'){ if(e.params&&e.params.view) replaySearch(e); else runSearch(q); }
  // reason/analyze: REPLAY the saved trace+answer EXACTLY (paid $10/$20 stored it). Entries with no
  // stored trace ($5 BYOM / free / legacy) fall back to re-running so they still work.
  else if(e.t==='reason'){ if(e.params&&e.params.trace) replayReason(e); else runReason(q); }
  else if(e.t==='analyze'){ if(e.params&&e.params.trace) replayReason(e); else runReason(q, ids); }
  // deep research: REPLAY the saved answer + source cards exactly (paid). No stored trace → re-run.
  else if(e.t==='deep'){ if(e.params&&e.params.trace) replayDeep(e); else deepResearch(q); }
  // extraction: REPLAY the saved item cards exactly (paid); else re-run the free zero-LLM extraction.
  else if(e.t==='extract'){ if(e.params&&e.params.trace) replayExtract(e); else if(e.params&&e.params.url) extractPage(e.params.url); }
  // saved workbench: reopen from the server (exact restore — dataset recomputes free from the ids).
  else if(e.t==='wb'){ if(e.params&&e.params.wbid) wbOpenSaved(e.params.wbid); }
  // chat & compare: REOPEN the saved transcript (don't start a new conversation). Old entries with
  // no stored turns fall back to re-running so they still work.
  else if(e.t==='compare'){ const r={turns:(e.params&&e.params.turns)||[], conv:e.params&&e.params.conv, sid:e.params&&e.params.sid};
    openChat(ids,'compare', r.turns.length?r:null); }
  else if(e.t==='chat'){ const r={turns:(e.params&&e.params.turns)||[], conv:e.params&&e.params.conv, sid:e.params&&e.params.sid};
    if(r.turns.length) openChat(ids,'chat', r); else { openChat(ids,'chat'); if(q) setTimeout(()=>sendChat(q),60); } }
}
// Persist a reason/analyze run into History under a stable session id. The trace (retrieved hits +
// walk steps + answer) is only stored on `done` AND only for the token plans ($10/$20) — so reopen
// can replay it exactly. BYOM/free keep just the label (their reopen re-runs).
function histUpsertReason(cap){
  if(!cap) return;
  const h=histLoad(); let e=h.find(x=>x._sid===cap.sid);
  if(!e){ e={t:cap.t, _sid:cap.sid, params:{}, label:cap.label, ts:nowMs()}; h.unshift(e); }
  e.label=cap.label; e.ts=nowMs();
  e.params={q:cap.q, ids:(cap.ids||[]).slice()};
  if(cap.done && canSaveHistory()) e.params.trace={hits:cap.hits, steps:cap.steps, answer:cap.answer};
  const idx=h.indexOf(e); if(idx>0){ h.splice(idx,1); h.unshift(e); }   // bump to top
  histSave(h); if(sidePanel==='history') renderHistory();
}
// Replay a SAVED reason/analyze run into the panel — re-renders the trace + answer + graph
// highlights with NO EventSource (no re-run, no new tokens). Mirrors runReason's panel setup.
function replayReason(e){
  if(!gateLLM()) return;
  const tr=(e.params&&e.params.trace)||{}, q=(e.params&&e.params.q)||'', ids=(e.params&&e.params.ids)||[];
  const multi=ids.length;
  curReason=null;   // a replay must not be re-captured/overwritten
  stopReason(); stopPulse(); stopFlow(); navStack=[]; view={t:'home'}; reasonPath=[];
  if(!multi){ locked=null; hideScope(); }
  if(cy){ cy.nodes().stop(true); cy.edges().stop(true);
    cy.elements().removeClass('focus lbl rkeep rpath'); cy.elements().addClass('dim');
    if(multi) ids.forEach(id=>{ const n=cy.getElementById(id); if(n&&n.length) n.removeClass('dim'); }); }
  const p=document.getElementById('panel'); p.classList.add('show'); if(isMobile()) snapTo('half');
  p.innerHTML='<h3>Reasoning</h3><div id="rq" class="rq"></div>'
    +sessBtn(()=>{ const s=new Set();
        document.querySelectorAll('#rtrace .rstep[data-id]:not(.rejected)').forEach(r=>s.add(r.getAttribute('data-id')));
        document.querySelectorAll('#ranswer .rcite[data-id]').forEach(c=>s.add(c.getAttribute('data-id')));
        return [...s]; }, 'Highlight this reasoning’s nodes')
    +'<div id="rtrace" class="rtrace"></div><div id="ranswer"></div>';
  document.getElementById('rq').textContent = q ? ('“'+q+'”') : (ids.length+' selected nodes');
  if(tr.hits&&tr.hits.length) onReasonSearch(tr.hits);
  (tr.steps||[]).forEach(s=>{ addTrace(s.act, s.id, s.label, s.note);
    const n=cy&&cy.getElementById(s.id); if(n&&n.length){ n.removeClass('dim'); if(s.act!=='rejected') n.addClass('rkeep'); } });
  if(tr.answer) onReasonAnswer(tr.answer);
  setStat('restored');
}
// Right rail collapses to one #navbtn; click expands the panel toggles, click-away / pick collapses.
(function(){ const r=document.getElementById('rail'), b=document.getElementById('navbtn'); if(!r||!b) return;
  const set=on=>{ r.classList.toggle('expanded',on); b.classList.toggle('active',on); };
  b.addEventListener('click',e=>{ e.stopPropagation(); set(!r.classList.contains('expanded')); });
  document.addEventListener('click',e=>{ if(!r.contains(e.target)) set(false); });
  ['histbtn','clbtn','flbtn','savedbtn','covbtn','gear'].forEach(id=>{ const el=document.getElementById(id); if(el) el.addEventListener('click',()=>set(false)); });
})();

// ---- filters: System A facets + System B NL filter (applied to graph search) ----
function readFilters(){
  const f={};
  const orig=[].slice.call(document.querySelectorAll('#filters .forigin:checked')).map(c=>c.value);
  if(orig.length) f.origin=orig;
  const ma=document.getElementById('fminauth').value; if(ma) f.min_authority=+ma;
  if(document.getElementById('fcanon').checked) f.canonical=true;
  if(document.getElementById('fendorsed').checked) f.endorsed_only=true;
  if(document.getElementById('fflag').checked) f.exclude_flagged=true;
  const fd=document.getElementById('ffresh').value; if(fd) f.fresh_days=+fd;
  return f;
}
function filterCount(){ return Object.keys(activeFilters).length + (nlFilter?1:0); }
// Dim the graph to just the nodes that pass the active facets (visible feedback without a search).
async function applyFiltersToGraph(){
  if(!cy) return;
  if(!filterCount()){ cy.elements().removeClass('dim'); setStat('filters cleared'); return; }
  let u='/brain/graph/filter?';
  if(Object.keys(activeFilters).length) u+='filters='+encodeURIComponent(JSON.stringify(activeFilters))+'&';
  if(nlFilter) u+='nl_filter='+encodeURIComponent(nlFilter)+'&';
  if(asOf) u+='as_of='+encodeURIComponent(asOf);
  try{
    const d=await (await fetch(u)).json(); const keep=new Set(d.ids||[]);
    cy.batch(()=>{ cy.nodes().forEach(nd=>{ keep.has(nd.id())?nd.removeClass('dim'):nd.addClass('dim'); });
      cy.edges().forEach(e=>{ (keep.has(e.source().id())&&keep.has(e.target().id()))?e.removeClass('dim'):e.addClass('dim'); }); });
    const set=cy.nodes().filter(nd=>keep.has(nd.id()));
    if(set.length) fitInView(set);
    setStat((d.count||0)+' node'+((d.count||0)===1?'':'s')+' match the filters');
  }catch(e){ setStat('filter failed'); }
}
document.getElementById('fapply').addEventListener('click',()=>{
  activeFilters=readFilters(); nlFilter=document.getElementById('fnl').value.trim();
  document.getElementById('flbtn').classList.toggle('active', sidePanel==='filters');
  const q=document.getElementById('q').value;
  if(q.trim()) runSearch(q); else applyFiltersToGraph();   // no query → show matching nodes on the graph
});
document.getElementById('fclear').addEventListener('click',()=>{
  activeFilters={}; nlFilter='';
  document.querySelectorAll('#filters .forigin').forEach(c=>c.checked=false);
  ['fcanon','fendorsed','fflag'].forEach(id=>document.getElementById(id).checked=false);
  document.getElementById('fminauth').value=''; document.getElementById('ffresh').value=''; document.getElementById('fnl').value='';
  cy.elements().removeClass('dim'); setStat('filters cleared');
  const q=document.getElementById('q').value; if(q.trim()) runSearch(q);
});

// ---- saved searches / alerts (NH8) ----
async function loadSaved(){
  const box=document.getElementById('saved');
  if(!authed()){ box.innerHTML='<h4>Saved searches</h4><div class="muted" style="font-size:12px">Sign in to save searches and get alerted to new matches.</div>'; return; }
  box.innerHTML='<h4>Saved searches</h4><div class="muted" style="font-size:12px">loading…</div>';
  try{
    const d=await apiSend('GET','/brain/saved_searches'); const items=d.saved||[];
    let upd={}; try{ const u=await apiSend('GET','/brain/saved_searches/updates'); (u.updates||[]).forEach(x=>upd[x.saved_id]=(x.new||[]).length); }catch(e){}
    if(!items.length){ box.innerHTML='<h4>Saved searches</h4><div class="muted" style="font-size:12px">No saved searches yet. Type a query and press ⭑ Save.</div>'; return; }
    box.innerHTML='<h4>Saved · '+items.length+'</h4>'+items.map(s=>{ const n=upd[s.saved_id]||0;
      return '<div class="clrow" data-q="'+esc(s.query)+'"><span class="dot" style="background:'+colorFor(s.query)+'"></span>'+esc(clip(s.query,36))
        +(n?'<span class="cc" style="color:#1f9d6b;font-weight:700">'+n+' new</span>':'<span class="cc">·</span>')
        +'<span class="srm" data-id="'+s.saved_id+'" title="Delete">✕</span></div>'; }).join('');
    box.querySelectorAll('.clrow').forEach(el=>el.addEventListener('click',e=>{ if(e.target.classList.contains('srm')) return;
      const q=el.getAttribute('data-q'); document.getElementById('q').value=q; runSearch(q); }));
    box.querySelectorAll('.srm').forEach(el=>el.addEventListener('click',async e=>{ e.stopPropagation();
      try{ await apiSend('DELETE','/brain/saved_searches/'+el.getAttribute('data-id')); loadSaved(); }catch(err){ actErr(err); } }));
  }catch(e){ box.innerHTML='<h4>Saved searches</h4><div class="muted" style="font-size:12px">Could not load.</div>'; }
}

// ---- "Saved" pane: the answers/nodes this user saved to the brain (server-backed, GET /nodes/mine).
// Operations: open (view + locate on the graph), hover-spotlight, and remove from the brain. ----
function _svHead(extra){ return '<h4>Saved'+(extra||'')+'<span class="paneclose" title="Close" onclick="closeSide()">✕</span></h4>'; }
async function loadMySaved(){
  const box=document.getElementById('mysaved'); if(!box) return;
  if(!authed()){ box.innerHTML=_svHead()+'<div class="muted" style="font-size:12px">Sign in to see the answers you’ve saved to the brain.</div>'; return; }
  box.innerHTML=_svHead()+'<div class="muted" style="font-size:12px">Loading…</div>';
  try{
    const d=await apiSend('GET','/brain/nodes/mine'); const items=d.nodes||[];
    if(!items.length){ box.innerHTML=_svHead()+'<div class="muted" style="font-size:12px">Answers you save to the brain show up here. Use “Save to brain” on any chat answer, or “Add knowledge”.</div>'; return; }
    box.innerHTML=_svHead(' · '+items.length)
      + items.map(it=>'<div class="svrow" data-id="'+it.qa_id+'" title="'+esc(it.label||'')+'">'
          +'<span class="dot" style="background:'+colorFor(it.topic||'')+'"></span>'
          +'<div class="svmain"><div class="svlbl">'+esc(it.label||'Saved answer')+'</div>'
          +(it.snippet?'<div class="svsnip">'+esc(it.snippet)+'</div>':'')
          +'<div class="svmeta">'+(it.source_url?('<span>'+esc(domainOf(it.source_url))+'</span> · '):'')+'<span>'+esc(it.visibility||'')+'</span></div>'
          +'</div><span class="svrm" title="Remove from the brain">✕</span></div>').join('');
    box.querySelectorAll('.svrow').forEach(row=>{ const id=row.getAttribute('data-id');
      row.addEventListener('click',e=>{ if(e.target.classList.contains('svrm')) return;
        showNode(id); const n=cy&&cy.getElementById(id); if(n&&n.length) cy.animate({center:{eles:n}},{duration:300,easing:'ease-out',queue:false}); });
      row.querySelector('.svrm').addEventListener('click',async e=>{ e.stopPropagation();
        if(!confirm('Remove this saved answer from the brain? This deletes the node.')) return;
        try{ await apiSend('DELETE','/brain/nodes/'+id); setStat('removed from the brain');
          const n=cy&&cy.getElementById(id); if(n&&n.length) n.remove(); loadMySaved(); }catch(err){ actErr(err); } });
    });
    wireRefHover(box,'.svrow');   // hover a saved row → spotlight its node on the graph
  }catch(e){ box.innerHTML=_svHead()+'<div class="muted" style="font-size:12px">Could not load your saved answers.</div>'; }
}

// ---- coverage gap heatmap (NH3): tint nodes by cluster density; thin = hot/red ----
let heatOn=false;
function toggleHeat(){
  heatOn=!heatOn; const b=document.getElementById('covbtn'); if(b) b.classList.toggle('active',heatOn);
  if(!cy) return;
  if(!cy.nodes().length){ setStat('no nodes yet — grow or ingest knowledge first'); heatOn=false; if(b) b.classList.remove('active'); return; }
  if(heatOn){
    const cnt={}; cy.nodes().forEach(n=>{ const c=n.data('cluster_id')||n.data('cluster')||'_'; cnt[c]=(cnt[c]||0)+1; });
    const mx=Math.max(1,...Object.values(cnt));
    cy.nodes().forEach(n=>{ const c=n.data('cluster_id')||n.data('cluster')||'_'; const dens=(cnt[c]||0)/mx;
      n.style('background-color','hsl('+Math.round(120*dens)+',72%,55%)'); });   // 0=red(thin) → 120=green(dense)
    setStat('coverage heatmap — red = thin / under-covered areas');
  } else {
    cy.nodes().forEach(n=>n.style('background-color',colorFor(n.data('cluster'))));
    setStat('heatmap off');
  }
}
document.getElementById('covbtn').addEventListener('click',toggleHeat);

// ---- settings gear: toggle the legend on/off ----
(function(){ const g=document.getElementById('gear'), lg=document.getElementById('legend');
  let on=false; lg.style.display='none'; g.classList.remove('active');   // legend OFF by default
  g.addEventListener('click',()=>{ on=!on; lg.style.display=on?'block':'none'; g.classList.toggle('active',on); });
})();
// ---- suggested-questions autocomplete (NH6) ----
let sugT=null, sugItems=[], sugIdx=-1;
function hideSuggest(){ const s=document.getElementById('suggest'); s.classList.remove('show'); s.innerHTML=''; sugItems=[]; sugIdx=-1; }
async function loadSuggest(q){
  q=(q||'').trim();
  if(q.length<2){ hideSuggest(); return; }
  try{
    const d=await (await fetch('/brain/suggest?q='+encodeURIComponent(q)+'&limit=7')).json();
    sugItems=(d.suggestions||[]).filter(Boolean);
    if(!sugItems.length){ hideSuggest(); return; }
    const s=document.getElementById('suggest');
    s.innerHTML=sugItems.map((t,i)=>'<div class="sgrow" data-i="'+i+'"><svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/></svg>'+esc(t)+'</div>').join('');
    s.classList.add('show'); sugIdx=-1;
    s.querySelectorAll('.sgrow').forEach(el=>el.addEventListener('mousedown',e=>{ e.preventDefault(); chooseSuggest(+el.getAttribute('data-i')); }));
  }catch(e){ hideSuggest(); }
}
function chooseSuggest(i){ const t=sugItems[i]; if(t==null) return; document.getElementById('q').value=t;
  document.getElementById('qclear').classList.add('show'); hideSuggest(); runSearch(t); }
function moveSuggest(d){
  if(!sugItems.length) return;
  sugIdx=(sugIdx+d+sugItems.length)%sugItems.length;
  document.querySelectorAll('#suggest .sgrow').forEach((el,i)=>el.classList.toggle('active',i===sugIdx));
}
document.getElementById('q').addEventListener('input',e=>{ clearTimeout(sugT); const v=e.target.value;
  document.getElementById('qclear').classList.toggle('show', !!v);
  sugT=setTimeout(()=>loadSuggest(v),150); });
document.getElementById('qclear').addEventListener('click',()=>{ const q=document.getElementById('q');
  q.value=''; q.focus(); hideSuggest(); document.getElementById('qclear').classList.remove('show'); });
document.getElementById('q').addEventListener('blur',()=>setTimeout(hideSuggest,150));
document.getElementById('q').addEventListener('keydown',e=>{
  const open=document.getElementById('suggest').classList.contains('show');
  if(open && e.key==='ArrowDown'){ e.preventDefault(); moveSuggest(1); return; }
  if(open && e.key==='ArrowUp'){ e.preventDefault(); moveSuggest(-1); return; }
  if(e.key==='Escape'){ hideSuggest(); return; }
  if(e.key==='Enter'){ if(open && sugIdx>=0){ chooseSuggest(sugIdx); } else { runSearch(e.target.value); } }
});
document.getElementById('go').addEventListener('click',()=>runSearch(document.getElementById('q').value));
document.getElementById('reason').addEventListener('click',()=>{   // selection-aware reason
  const q=document.getElementById('q').value, ids=selectedIds();
  if(ids.length>=2) return runReason(q, ids);   // multi-select → reason over EXACTLY those nodes (no neighbours)
  if(ids.length===1) locked=ids[0];             // single selection → that node + its connected nodes (anchor)
  runReason(q);                                 // else: current scope (locked) or global over the query's nodes
});
document.getElementById('grow').addEventListener('click',()=>runGrow(document.getElementById('q').value));

// ---- save current search (NH8) — listed under the ⭑ Saved panel (Phase 3) ----
document.getElementById('savesearch').addEventListener('click',async()=>{
  const q=document.getElementById('q').value.trim();
  if(!q){ setStat('type a query to save'); return; }
  if(!authed()){ openAuth('signin'); setStat('sign in to save searches'); return; }
  try{ await apiSend('POST','/brain/saved_searches',{query:q}); setStat('saved — see new matches under ⭑ Saved');
    if(typeof loadSaved==='function') loadSaved(); }catch(e){ actErr(e); }
});

// ---- as-of (time-travel, NH2) ----
(function(){ const b=document.getElementById('asofbtn'), pop=document.getElementById('asofpop');
  b.addEventListener('click',e=>{ e.stopPropagation(); if(!pop.classList.contains('show')) closeBarPopovers('asofpop'); pop.classList.toggle('show'); if(asOf) document.getElementById('asofdate').value=asOf; });
  document.getElementById('asofapply').addEventListener('click',()=>{
    const v=document.getElementById('asofdate').value; asOf=v||null;
    b.classList.toggle('active',!!asOf); renderAsof(); pop.classList.remove('show');
    setStat(asOf?('time-travel: as of '+asOf):'as-of cleared');
    const q=document.getElementById('q').value; if(q.trim()) runSearch(q); });
  document.getElementById('asofclear').addEventListener('click',()=>{
    asOf=null; b.classList.remove('active'); renderAsof();
    document.getElementById('asofdate').value=''; pop.classList.remove('show'); setStat('as-of cleared'); });
  document.addEventListener('click',e=>{ if(!pop.contains(e.target)&&!b.contains(e.target)) pop.classList.remove('show'); });
})();

// ---- manual node authoring (NH5): add a Q&A node to the brain ----
function openAddForm(){
  if(!gateLLM()) return;   // creating nodes uses the extraction LLM — plan required
  stopReason();
  const p=document.getElementById('panel'); p.classList.add('show');
  p.innerHTML='<h3>Add knowledge</h3>'
    +'<div class="nform show" style="margin-top:6px">'
    +'<label>Question (optional — generated if blank)</label><textarea id="addq" placeholder="e.g. How do refunds work for late delivery?"></textarea>'
    +'<label>Answer</label><textarea id="adda" placeholder="The answer / knowledge to store"></textarea>'
    +'<label>Theme (optional)</label><input type="text" id="addtheme" placeholder="e.g. Refunds">'
    +'<label>Source URL (optional)</label><input type="text" id="addsrc" placeholder="https://…">'
    +'<label>Visibility</label><select id="addvis"><option value="public">Public — shared web brain</option>'
    +'<option value="company">Company only</option><option value="role">Role-scoped</option></select>'
    +'<div class="frow"><button class="nbtn primary" id="addsubmit">Add to brain</button></div>'
    +'<div class="muted" style="margin-top:8px;font-size:11.5px">Our fast model fills any missing pieces (question, label, theme).</div></div>';
  document.getElementById('addsubmit').addEventListener('click',submitAdd);
}
async function submitAdd(){
  const answer=document.getElementById('adda').value.trim(), question=document.getElementById('addq').value.trim();
  if(!answer && !question){ setStat('enter an answer (or a question)'); return; }
  const body={question:question||null, answer:answer||null, theme:document.getElementById('addtheme').value.trim()||null,
    source_url:document.getElementById('addsrc').value.trim()||null, visibility:document.getElementById('addvis').value};
  const btn=document.getElementById('addsubmit'); btn.disabled=true; setStat('adding…');
  try{ const n=await apiSend('POST','/brain/nodes',body); setStat('added to the brain'); hidePanel(); await boot();
    if(n&&n.qa_id){ const nn=cy.getElementById(n.qa_id); if(nn&&nn.length) setScope(nn); } }
  catch(e){ btn.disabled=false; actErr(e); }
}
document.getElementById('addbtn').addEventListener('click',openAddForm);
document.getElementById('uploadbtn').addEventListener('click',function(){ window.open('/brain/ingest/view','_blank'); });

// ===================== multi-select + brain-chat =====================
function selectedIds(){ return cy ? cy.nodes(':selected').map(n=>n.id()).filter(id=>!String(id).startsWith('cl:')) : []; }
// Selection lives as a chip IN the search bar (no floating box). The ⋯ actions menu becomes
// selection-aware: Analyze/Chat operate on the selection, and "Compare selection" appears (≥2).
function syncSelActions(n){
  // inline desktop buttons (in the search bar) + mobile buttons (under the nav button)
  const a2=document.getElementById('selanalyze2'), c2=document.getElementById('selcompare2'), f2=document.getElementById('selfocus2'), k2=document.getElementById('selcollect2'), w2=document.getElementById('selworkbench2');
  if(a2) a2.classList.toggle('show', n>=1);
  if(c2) c2.classList.toggle('show', n>=2);
  if(f2) f2.classList.toggle('show', n>=1);
  if(k2) k2.classList.toggle('show', n>=1);
  if(w2) w2.classList.toggle('show', n>=2);          // Workbench needs ≥2 nodes
  const sm=document.getElementById('selmobile');
  const aM=document.getElementById('selanalyzeM'), cM=document.getElementById('selcompareM'), fM=document.getElementById('selfocusM'), kM=document.getElementById('selcollectM'), wM=document.getElementById('selworkbenchM');
  if(sm) sm.classList.toggle('show', n>=1);
  if(aM) aM.style.display = n>=1 ? '' : 'none';
  if(cM) cM.style.display = n>=2 ? '' : 'none';
  if(fM) fM.style.display = n>=1 ? '' : 'none';
  if(kM) kM.style.display = n>=1 ? '' : 'none';
  if(wM) wM.style.display = n>=2 ? '' : 'none';       // Workbench needs ≥2 nodes (was never toggled → always shown)
  if(n<1 && focusMode) setFocus(false);   // selection cleared → leave focus & restore
}
function updateSelChip(){
  const ids=selectedIds(), c=document.getElementById('selchip'); if(!c) return;
  if(!ids.length){ c.classList.remove('show'); c.innerHTML=''; syncSelActions(0); syncCtx(); return; }
  c.innerHTML=ids.length+' selected <span class="x" title="Clear selection">✕</span>';
  c.classList.add('show'); syncSelActions(ids.length); syncCtx();
  c.querySelector('.x').onclick=e=>{ e.stopPropagation(); cy.nodes(':selected').unselect(); updateSelChip(); };
}
// Analyze ≥1 → glass-box reason over the selection; Compare ≥2 → grounded compare chat.
function _selAnalyze(){ const ids=selectedIds(); if(ids.length) runReason(document.getElementById('q').value, ids); }
function _selCompare(){ const ids=selectedIds(); if(ids.length>=2) openChat(ids,'compare'); }
// ---- Focus mode: spotlight the selected nodes (dim everything else) for a clear look, spread them
// into a tidy ring; clicking the canvas (or toggling off) un-dims AND restores their original spots.
// (focusMode / _focusOrig are declared with the top-level UI state.)
function _focusArrange(sel){
  const bb=sel.boundingBox(), cx=(bb.x1+bb.x2)/2, cyc=(bb.y1+bb.y2)/2, n=sel.length;
  if(n===1){ return; }
  const R=Math.max(95, 30*n);
  sel.forEach((nd,i)=>{ const a=-Math.PI/2 + 2*Math.PI*i/n;
    nd.animate({position:{x:cx+R*Math.cos(a), y:cyc+R*Math.sin(a)}},{duration:520,easing:'ease-out',queue:false}); });
}
function setFocus(on){
  if(!cy) return;
  if(on){
    const sel=cy.nodes(':selected'); if(!sel.length) return;
    _focusOrig={}; sel.forEach(n=>{ _focusOrig[n.id()]={x:n.position('x'),y:n.position('y')}; });
    cy.batch(()=>{ cy.elements().addClass('dim'); sel.removeClass('dim');
      sel.edgesWith(sel).removeClass('dim'); });
    _focusArrange(sel); focusMode=true; setTimeout(()=>fitInView(sel),140);
    setStat('focus on '+sel.length+' node'+(sel.length===1?'':'s')+' — tap the canvas to exit');
  } else {
    if(!focusMode) return; focusMode=false;
    cy.elements().removeClass('dim');
    if(_focusOrig){ cy.nodes().forEach(n=>{ const p=_focusOrig[n.id()]; if(p) n.animate({position:{x:p.x,y:p.y}},{duration:460,easing:'ease-out',queue:false}); }); _focusOrig=null; }
  }
  ['selfocus2','selfocusM'].forEach(id=>{ const el=document.getElementById(id); if(el) el.classList.toggle('on',focusMode); });
}
function _selFocus(){ setFocus(!focusMode); }
document.getElementById('selanalyze').addEventListener('click',_selAnalyze);
document.getElementById('selcompare').addEventListener('click',_selCompare);
['selanalyze2','selanalyzeM'].forEach(id=>{ const el=document.getElementById(id); if(el) el.addEventListener('click',_selAnalyze); });
['selcompare2','selcompareM'].forEach(id=>{ const el=document.getElementById(id); if(el) el.addEventListener('click',_selCompare); });
['selfocus2','selfocusM'].forEach(id=>{ const el=document.getElementById(id); if(el) el.addEventListener('click',_selFocus); });

// select mode: drag the empty canvas to lasso nodes (panning off), tap to add/remove. Works on
// desktop AND touch (no shift key needed). Box-select fires 'select' events → the selection bar.
function toggleSelMode(){
  selMode=!selMode;
  const b=document.getElementById('selmode'); if(b) b.classList.toggle('active',selMode);
  if(cy){ cy.userPanningEnabled(!selMode);
    cy.userZoomingEnabled(!selMode);   // select-mode pan/zoom is handled manually (desktop wheel + touch two-finger) so it never fights the lasso
    cy.autoungrabify(selMode);         // in select mode a finger on a node must NOT grab/drag it (that was stealing the two-finger pan)
    cy.container().style.cursor=selMode?'crosshair':'default';
    if(!selMode){ cy.nodes(':selected').unselect(); updateSelChip(); } }
  setStat(selMode?(HAS_TOUCH?'select mode ON — drag to lasso · two-finger pan/zoom':'select mode ON — drag to select · two-finger pan · pinch to zoom'):'select mode off');
}
document.getElementById('selmode').addEventListener('click',toggleSelMode);

// standard search restricted to the current selection (free, zero-LLM)
async function doSelectionSearch(ids){
  const q=document.getElementById('q').value.trim();
  if(!q){ setStat('type a query, then Search the selection'); return; }
  setStat('searching selection…');
  const r=await (await fetch(searchUrl(q))).json();
  const scores=r.scores||{}, info=r.info||{}, sel=new Set(ids);
  const ranked=(r.ranked||[]).filter(id=>sel.has(id)&&(scores[id]||0)>0);
  if(!ranked.length){ const p=document.getElementById('panel'); p.classList.add('show');
    p.innerHTML=backBtn()+'<h3>No match in selection</h3><p class="muted">No selected node matches that query — growing it from the web.</p>'
      +'<button id="growcta" class="growcta">Grow this from the web</button>';
    document.getElementById('growcta').onclick=()=>runGrow(q);
    runGrow(q);                                          // auto-grow for everyone, no click
    setStat('growing from the web…'); return; }
  navTo({t:'global', q, scores, info, ids:ranked.slice(0,GLOBAL_RESULT_CAP)});
}

// ---- brain-chat (grounded, streaming, multi-turn) ----
let chatES=null, chatConv=null, chatScope=[], chatMode='chat', chatBusy=false, chatSources=[], chatLastUser='', chatLogged=false, chatDeep=false, chatDeepResearch=false;
let chatTurns=[], chatSessionId=null;   // full transcript + stable id so a chat can be REOPENED from history (not re-run)
// Premium markdown renderer: headings, bullet/numbered lists, code, paragraphs, bold/italic,
// inline code, and [n] citations — block-level so answers read like a polished document.
function _mdInline(t){
  t=esc(t);
  t=t.replace(/`([^`]+)`/g,'<code>$1</code>');
  t=t.replace(/\\*\\*([^*]+)\\*\\*/g,'<strong>$1</strong>');
  t=t.replace(/(^|[^*])\\*([^*\\n]+)\\*/g,'$1<em>$2</em>');
  t=t.replace(/(^|[^_])_([^_\\n]+)_/g,'$1<em>$2</em>');
  t=t.replace(/\\[(\\d+)\\]/g,'<span class="ccite" data-n="$1">[$1]</span>');
  return t;
}
function mdLite(s){
  const lines=(s||'').replace(/\\r/g,'').split('\\n'); let html='', i=0;
  while(i<lines.length){
    const ln=lines[i];
    if(/^\\s*```/.test(ln)){ let code=''; i++;
      while(i<lines.length && !/^\\s*```/.test(lines[i])){ code+=lines[i]+'\\n'; i++; } i++;
      html+='<pre class="cpre"><code>'+esc(code.replace(/\\n$/,''))+'</code></pre>'; continue; }
    const h=ln.match(/^(#{1,3})\\s+(.*)$/);
    if(h){ html+='<div class="ch'+h[1].length+'">'+_mdInline(h[2])+'</div>'; i++; continue; }
    if(/^\\s*[-*•]\\s+/.test(ln)){ html+='<ul class="cul">';
      while(i<lines.length && /^\\s*[-*•]\\s+/.test(lines[i])){ html+='<li>'+_mdInline(lines[i].replace(/^\\s*[-*•]\\s+/,''))+'</li>'; i++; }
      html+='</ul>'; continue; }
    if(/^\\s*\\d+[.)]\\s+/.test(ln)){ html+='<ol class="col">';
      while(i<lines.length && /^\\s*\\d+[.)]\\s+/.test(lines[i])){ html+='<li>'+_mdInline(lines[i].replace(/^\\s*\\d+[.)]\\s+/,''))+'</li>'; i++; }
      html+='</ol>'; continue; }
    if(/^\\s*$/.test(ln)){ i++; continue; }
    let para=ln; i++;
    while(i<lines.length && !/^\\s*$/.test(lines[i]) && !/^\\s*[-*•]\\s+/.test(lines[i])
          && !/^\\s*\\d+[.)]\\s+/.test(lines[i]) && !/^#{1,3}\\s+/.test(lines[i]) && !/^\\s*```/.test(lines[i])){
      para+=' '+lines[i]; i++; }
    html+='<p class="cp">'+_mdInline(para)+'</p>';
  }
  return html;
}
// Inline [n] citations carry data-n (citation index), not data-id — resolve to the node id via
// chatSources so hover spotlights the node (matching the click behaviour) and click also centers.
function wireCites(el){ el.querySelectorAll('.ccite').forEach(c=>{
  const idOf=()=>{ const n=+c.getAttribute('data-n'), src=chatSources.find(s=>s.n===n); return src?src.qa_id:null; };
  c.onclick=()=>{ const id=idOf(); if(!id) return; const node=cy.getElementById(id);
    if(node&&node.length){ startPulse(node); cy.animate({center:{eles:node}},{duration:300,easing:'ease-out',queue:false}); } };
  c.addEventListener('mouseenter',()=>{ const id=idOf(); if(id) refHiOn(id); });
  c.addEventListener('mouseleave',()=>{ const id=idOf(); if(id) refHiOff(id); });
}); }
function highlightSources(items){
  if(!cy) return; cy.elements().removeClass('rkeep'); cy.elements().addClass('dim');
  let set=cy.collection();
  (items||[]).forEach(s=>{ const n=cy.getElementById(s.qa_id); if(n&&n.length){ set=set.union(n); n.removeClass('dim').addClass('rkeep'); } });
  if(set.length) fitInView(set, set.nodes().first());
}
const _BRAIN='<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="6" cy="7" r="2"/><circle cx="18" cy="7" r="2"/><circle cx="12" cy="17" r="2"/><path d="M7.8 8.4 10.6 15M16.2 8.4 13.4 15M8 7h8"/></svg>';
function newChatSid(){ return 'chat_'+nowMs()+'_'+Math.floor(Math.random()*1e6); }
function openChat(ids, mode, restore){
  if(!gateLLM()) return;   // paid (any LLM plan) only
  stopReason(); stopFlow();
  chatScope=ids||[]; chatMode=mode||'chat'; chatSources=[];
  chatConv=(restore&&restore.conv)||null;
  chatTurns=(restore&&restore.turns)?restore.turns.slice():[];
  chatSessionId=(restore&&restore.sid)||newChatSid();
  chatLogged=!!restore;
  const scopeTxt = chatScope.length ? (chatScope.length+' selected node'+(chatScope.length===1?'':'s')+' in scope') : 'grounded in the whole brain';
  const p=document.getElementById('panel'); p.classList.add('show');
  p.innerHTML='<h3>Chat</h3><div class="cscope">'+_BRAIN+esc(scopeTxt)+'</div>'
    +sessBtn(()=>{ const s=new Set(chatScope||[]);
        document.querySelectorAll('#chatlog .csrc[data-id]').forEach(c=>s.add(c.getAttribute('data-id')));
        return [...s]; }, 'Highlight this chat’s nodes')
    +'<div class="chatlog" id="chatlog"></div>'
    +'<div class="cinrow">'
    +  '<div class="cinmain"><textarea id="chatinput" placeholder="Ask the brain…"></textarea>'
    +  '<button class="csend" id="csend" title="Send">'+_svg(_P.send,19)+'</button></div>'
    +  '<label class="cext" id="cext" title="Deep analysis reads the full source pages stored behind these nodes — more thorough, but slower. Off = fast answers from the node excerpts.">'
    +    '<span class="cextsw'+(chatDeep?' on':'')+'" id="cextsw"></span><span class="cextlbl">Deep analysis</span></label>'
    +  '<label class="cext" id="cdr" title="Deep research searches the live web across several targeted sub-questions, checks whether the answer was found, and digs again if not — best for a specific factual question the brain has not covered yet. Slower.">'
    +    '<span class="cextsw'+(chatDeepResearch?' on':'')+'" id="cdrsw"></span><span class="cextlbl">Deep research</span></label>'
    +'</div>';
  const _cd=document.getElementById('cext'), _sw=document.getElementById('cextsw');
  if(_cd) _cd.addEventListener('click',e=>{ e.preventDefault(); chatDeep=!chatDeep; if(_sw) _sw.classList.toggle('on', chatDeep);
    setStat(chatDeep?'Deep analysis on — reading the full source pages (slower, deeper)':'Deep analysis off — fast answers from the node excerpts'); });
  const _dr=document.getElementById('cdr'), _drsw=document.getElementById('cdrsw');
  if(_dr) _dr.addEventListener('click',e=>{ e.preventDefault(); chatDeepResearch=!chatDeepResearch; if(_drsw) _drsw.classList.toggle('on', chatDeepResearch);
    setStat(chatDeepResearch?'Deep research on — will search the web across sub-questions to find the answer (slower)':'Deep research off'); });
  document.getElementById('csend').addEventListener('click',()=>{ const ci=document.getElementById('chatinput'); sendChat(ci.value); ci.value=''; });
  document.getElementById('chatinput').addEventListener('keydown',e=>{ if(e.key==='Enter'&&!e.shiftKey){ e.preventDefault(); const ci=e.target; sendChat(ci.value); ci.value=''; } });
  if(typeof isMobile==='function' && isMobile() && typeof snapTo==='function') setTimeout(()=>snapTo('full'),0);  // chat needs room
  if(restore && chatTurns.length){            // REOPEN from history: replay the saved transcript, don't re-run
    renderRestoredTurns(chatTurns);
    setTimeout(()=>{ const ci=document.getElementById('chatinput'); if(ci) ci.focus(); },50); return; }
  if(chatMode==='compare'){ sendChat(''); }   // compare auto-runs over the selection
  else { renderStarters(chatStarterSuggestions());   // pre-chat starters (clear themselves on first send)
    setTimeout(()=>{ const ci=document.getElementById('chatinput'); if(ci) ci.focus(); },50); }
}
// Replay a saved chat transcript into the (already-built) chat panel — no network calls.
function renderRestoredTurns(turns){
  let lastQ='';
  (turns||[]).forEach(tn=>{
    if(tn.role==='user'){ lastQ=tn.text||''; const ut=addTurn('user'); ut.querySelector('.cmsg').textContent=tn.text||''; }
    else { chatSources=tn.sources||[]; const bt=addTurn('bot'); renderBot(bt.querySelector('.cmsg'), tn.text||'', false);
      if(tn.sources&&tn.sources.length) renderSources(bt, tn.sources);
      finishChat(bt, tn.text||'', lastQ); }
  });
  const lastBot=(turns||[]).slice().reverse().find(t=>t.role==='bot');
  chatSources=lastBot?(lastBot.sources||[]):[]; if(chatSources.length) highlightSources(chatSources);
}
// Persist the current chat/compare transcript into History under a stable session id (upsert, so a
// growing conversation keeps ONE history row and can be reopened intact instead of starting over).
function histUpsertChat(){
  if(!chatSessionId || !chatTurns.length) return;
  const h=histLoad(); let e=h.find(x=>x._sid===chatSessionId);
  if(!e){ e={t:(chatMode==='compare'?'compare':'chat'), _sid:chatSessionId, params:{}, label:'', ts:nowMs()}; h.unshift(e); }
  const firstUser=chatTurns.find(t=>t.role==='user');
  e.label = (chatMode==='compare')
    ? ('Compare '+(chatScope.length||0)+' node'+((chatScope.length===1)?'':'s'))
    : clip((firstUser&&firstUser.text)||'Chat', 60);
  // Store the transcript only for the token plans ($10/$20) — reopen replays it exactly. BYOM/free
  // keep the row but no turns, so their reopen re-runs the conversation.
  e.params = {ids:chatScope.slice(), conv:chatConv, turns:canSaveHistory()?chatTurns.slice():[], sid:chatSessionId};
  e.ts = nowMs();
  const idx=h.indexOf(e); if(idx>0){ h.splice(idx,1); h.unshift(e); }   // bump to top
  histSave(h); if(sidePanel==='history') renderHistory();
}
// Placeholder starter prompts shown before the first message.
// TODO: source real starters (recent topics / cluster labels / NH6 /brain/suggest).
function chatStarterSuggestions(){
  return chatScope.length
    ? ['Summarize these nodes','How do they relate?','What’s missing here?']
    : ['Summarize the brain','What topics are covered?','Find gaps in coverage'];
}
// full-width turn (no bubbles): user = accent-bar block, bot = brain-avatar + answer
function addTurn(role){
  const log=document.getElementById('chatlog'); if(!log) return null;
  const t=document.createElement('div'); t.className='cturn '+role;
  t.innerHTML = role==='user'
    ? '<div class="crole">You</div><div class="cmsg"></div>'
    : '<div class="cbrow"><span class="cav">'+_BRAIN+'</span><span class="crole">Brain</span></div><div class="cmsg"></div>';
  log.appendChild(t); scrollChatBottom(); return t;
}
// On mobile the chatlog is the scroll container (composer is pinned); on desktop the panel scrolls.
function scrollChatBottom(){ const cl=document.getElementById('chatlog'); if(cl) cl.scrollTop=cl.scrollHeight;
  const p=document.getElementById('panel'); if(p) p.scrollTop=999999; }
function renderBot(msgEl, text, streaming){ if(!msgEl) return;
  msgEl.innerHTML = mdLite(text) + (streaming?'<span class="ccaret"></span>':''); wireCites(msgEl); }
// Sources collapse into ONE pill ("N sources ▾") that expands to the full reference list — keeps the
// answer area clean; click a reference to spotlight/center its node.
function renderSources(turn, items){
  if(!turn||!items||!items.length) return;
  let row=turn.querySelector('.csrcrow'); if(!row){ row=document.createElement('div'); row.className='csrcrow'; turn.appendChild(row); }
  const chips=items.map(s=>'<span class="csrc" data-id="'+s.qa_id+'">'+esc(clip(s.label||'source',26))+'</span>').join('');
  row.innerHTML='<button type="button" class="csrctog" aria-expanded="false">'+_svg(_P.link,13)
    +'<span>'+items.length+' source'+(items.length===1?'':'s')+'</span><span class="csrccar">▾</span></button>'
    +'<div class="csrclist">'+chips+'</div>';
  const tog=row.querySelector('.csrctog');
  tog.addEventListener('click',()=>{ const open=row.classList.toggle('open'); tog.setAttribute('aria-expanded',open?'true':'false'); });
  row.querySelectorAll('.csrc[data-id]').forEach(el=>el.addEventListener('click',()=>{
    const n=cy.getElementById(el.getAttribute('data-id')); if(n&&n.length){ startPulse(n); cy.animate({center:{eles:n}},{duration:300,easing:'ease-out',queue:false}); } }));
  wireRefHover(row,'.csrc[data-id]');   // hover a chat source → spotlight its node
}
// Follow-up suggestions render INSIDE the bot turn, right after its sources — same box, not a fixed
// outer strip — so the response/composer area keeps its full height.
function renderFollowups(items, turn){
  if(!items||!items.length||!turn) return;
  let host=turn.querySelector('.cfollow'); if(!host){ host=document.createElement('div'); host.className='cfollow'; turn.appendChild(host); }
  host.innerHTML='<div class="cfhint">Continue</div>'+items.map(t=>'<span class="cfchip">'+esc(t)+'</span>').join('');
  host.querySelectorAll('.cfchip').forEach((el,i)=>el.addEventListener('click',()=>sendChat(items[i])));
}
// Auto-offer: after a weak/miss turn, surface a one-click "run deep research" on the same question so
// the user discovers the capability exactly when it would help (they needn't know to flip the toggle).
function renderDeepOffer(turn, q){
  if(!turn||!q||turn.querySelector('.cdroffer')) return;
  const host=document.createElement('div'); host.className='cdroffer'; turn.appendChild(host);
  host.innerHTML='<span class="cdrhint">Not the specific answer you wanted?</span>'
    +'<button type="button" class="cdrbtn">'+_svg(_P.grow,14)+'<span>Dig deeper — run deep research</span></button>';
  host.querySelector('.cdrbtn').addEventListener('click',()=>{ if(chatBusy) return; host.remove();
    chatDeepResearch=true; const sw=document.getElementById('cdrsw'); if(sw) sw.classList.add('on');
    sendChat(q); });
}
// Pre-chat starter prompts — appended inside the scrolling chatlog (not a fixed box); removed on first send.
function renderStarters(items){
  const log=document.getElementById('chatlog'); if(!log) return;
  let host=document.getElementById('cstart');
  if(!host){ host=document.createElement('div'); host.id='cstart'; host.className='cfollow cstart'; log.appendChild(host); }
  host.innerHTML='<div class="cfhint">Try asking</div>'+(items||[]).map(t=>'<span class="cfchip">'+esc(t)+'</span>').join('');
  host.querySelectorAll('.cfchip').forEach((el,i)=>el.addEventListener('click',()=>sendChat(items[i])));
}
function sendChat(text){
  text=(text||'').trim();
  if(chatBusy) return;
  if(!text && chatMode!=='compare') return;
  if(chatES){ try{chatES.close();}catch(e){} }
  const _cs=document.getElementById('cstart'); if(_cs) _cs.remove();   // clear pre-chat starters on first send
  chatLastUser = text || 'Compare and contrast these items.';
  chatTurns.push({role:'user', text:chatLastUser});   // record question for the History transcript
  const ut=addTurn('user'); ut.querySelector('.cmsg').textContent = text || ('Compare '+chatScope.length+' selected nodes');
  const send=document.getElementById('csend'); if(send) send.disabled=true; chatBusy=true;
  const turn=addTurn('bot'); const msg=turn.querySelector('.cmsg'); renderBot(msg,'',true);
  let botText='';
  let url='/brain/chat?q='+encodeURIComponent(text)+'&mode='+chatMode+esAuth();
  if(chatConv) url+='&conversation_id='+encodeURIComponent(chatConv);
  if(chatScope.length) url+='&scope='+encodeURIComponent(chatScope.join(','));
  if(chatDeep) url+='&deep=true';                 // reason over the nodes' full stored source pages
  if(chatDeepResearch) url+='&deep_research=true';// iterative targeted web research on the question
  url+=geoNearParam();                            // region hint → local-aware web-grow fallback on a miss
  chatES=new EventSource(url);
  chatES.onmessage=ev=>{ let d; try{ d=JSON.parse(ev.data); }catch(e){ return; }
    if(d.type==='meta'){ chatConv=d.conversation_id; }
    // Live progress line (kept alive until the first token lands) so the bubble is never a bare caret.
    else if(d.type==='status'){ if(!botText) msg.innerHTML='<span class="cgrow">'+_svg(_P.grow,15)+esc(d.text||'Working…')+'</span>'; scrollChatBottom(); }
    else if(d.type==='stage_start'){ if(!botText&&d.label) msg.innerHTML='<span class="cgrow">'+_svg(_P.grow,15)+esc(d.label)+'…</span>'; scrollChatBottom(); }
    else if(d.type==='subqueries'){ if(!botText&&(d.items||[]).length) msg.innerHTML='<span class="cgrow">'+_svg(_P.grow,15)+'Researching: '+esc((d.items||[]).slice(0,4).join(' · '))+'</span>'; scrollChatBottom(); }
    else if(d.type==='growing'){ if(!botText) msg.innerHTML='<span class="cgrow">'+_svg(_P.grow,15)+'Searching the web'+(d.query?': '+esc(clip(d.query,48)):' to grow the brain')+'…</span>'; scrollChatBottom(); }
    else if(d.type==='searching'){ const g=msg.querySelector('.cgrow'); if(g) g.lastChild.textContent=' Reading '+(d.count||'')+' web pages…'; }
    else if(d.type==='offer_deep_research'){ renderDeepOffer(turn, d.q||chatLastUser); }
    else if(d.type==='sources'){ chatSources=d.items||[]; renderSources(turn, chatSources);
      // The grounding nodes — INCLUDING any the chat just grew from the web — must show in the graph,
      // not only in the reference list. highlightSources can only light up nodes already in cytoscape,
      // so load any that aren't (freshly-grown ones) first; addToGraph spiral-places them so they don't
      // pile. Then, for the fresh ones, re-pull once their edges finish building (connect_new_nodes runs
      // in the background) so they link into the existing graph instead of floating — same as search/grow.
      const sids=(chatSources||[]).map(s=>s.qa_id).filter(Boolean);
      const fresh=sids.filter(id=>!loadedNodeIds.has(id));
      ensureLoaded(sids).then(()=>{ highlightSources(chatSources);
        if(fresh.length){ setTimeout(()=>connectNodes(fresh), 7000); setTimeout(()=>connectNodes(fresh), 16000); }
      }).catch(()=>highlightSources(chatSources)); }
    else if(d.type==='token'){ botText+=d.text; renderBot(msg, botText, true); scrollChatBottom(); }
    else if(d.type==='followups'){ renderFollowups(d.items, turn); }
    else if(d.type==='done'){ renderBot(msg, botText, false);
      chatTurns.push({role:'bot', text:botText, sources:(chatSources||[]).slice()}); histUpsertChat();   // persist the completed turn
      finishChat(turn, botText, chatLastUser); }
  };
  chatES.onerror=()=>{ try{chatES.close();}catch(e){} if(!botText) msg.innerHTML='<span class="muted">chat unavailable — check your plan</span>'; finishChat(turn, botText, chatLastUser); };
}
// UI cleanup + the "Save to brain" action for a finished bot turn. Does NOT record history — that's
// done by the caller (live: the 'done' handler; reopen: renderRestoredTurns replays already-saved turns).
function finishChat(turn, botText, question){
  chatBusy=false; const send=document.getElementById('csend'); if(send) send.disabled=false;
  if(chatES){ try{chatES.close();}catch(e){} chatES=null; }
  if(turn && botText){
    const q=question||chatLastUser;
    const act=document.createElement('div'); act.className='cact';
    const save=document.createElement('button'); save.className='nbtn'; save.innerHTML=_svg(_P.add,15)+'<span>Save to brain</span>';
    save.addEventListener('click',async()=>{ save.disabled=true; setStat('saving…');
      try{ await apiSend('POST','/brain/nodes',{question:q, answer:botText, visibility:'company'});
        setStat('saved — see it under 🔖 Saved'); save.textContent='✓ Saved'; if(sidePanel==='mysaved') loadMySaved(); }catch(e){ save.disabled=false; actErr(e); } });
    act.appendChild(save); turn.appendChild(act);
  }
}
document.getElementById('chatbtn').addEventListener('click',()=>{
  const ids=selectedIds(); openChat(ids,'chat');
  const t=document.getElementById('q').value.trim(); if(t) sendChat(t);
});

// ===================== responsive / mobile chrome =====================
const mq=window.matchMedia('(max-width:767px)');
function isMobile(){ return mq.matches; }

// ---- fit graph to screen (rail button + overflow menu) ----
function fitAll(){ if(!cy) return; cy.animate({fit:{eles:cy.nodes(),padding:isMobile()?28:50}},{duration:420,easing:'ease-out'}); setTimeout(normEdges,60); }
document.getElementById('fit').addEventListener('click', fitAll);

// Only one bar popover open at a time — openers stopPropagation, so the others' outside-click
// closers never fire; each opener calls this first to dismiss the rest.
function closeBarPopovers(except){
  [['actmenu','actbtn'],['aiquickpop','aiquick'],['asofpop','asofbtn'],['menupop','menubtn'],
   ['authpop','authbtn'],['profilepop','authbtn'],['upsellpop','authbtn']].forEach(([mid,bid])=>{
    if(mid===except) return;
    const me=document.getElementById(mid), be=document.getElementById(bid);
    if(me) me.classList.remove('show'); if(be) be.classList.remove('active');
  });
}
// ---- actions menu (all widths): #actbtn opens the AI + Tools popover above the bar ----
(function(){
  const b=document.getElementById('actbtn'), m=document.getElementById('actmenu');
  if(!b||!m) return;
  const close=()=>{ m.classList.remove('show'); b.classList.remove('active'); };
  function place(){ const r=b.getBoundingClientRect(); const w=m.offsetWidth||240;
    m.style.left=Math.max(8,Math.min(window.innerWidth-w-8, r.right-w))+'px';
    m.style.bottom=(window.innerHeight-r.top+10)+'px'; }
  b.addEventListener('click',e=>{ e.stopPropagation();
    if(m.classList.contains('show')){ close(); return; }
    closeBarPopovers('actmenu');
    const nsel=selectedIds().length;                          // selection-aware rows
    document.getElementById('amsel').style.display=nsel?'':'none';
    document.getElementById('selanalyze').style.display=nsel?'':'none';     // Analyze ≥1
    document.getElementById('selcompare').style.display=nsel>=2?'':'none';  // Compare ≥2
    m.classList.add('show'); b.classList.add('active'); place(); });
  document.addEventListener('click',e=>{ if(!m.contains(e.target)&&!b.contains(e.target)) close(); });
  window.addEventListener('resize',()=>{ if(m.classList.contains('show')) place(); });
  ['reason','grow','chatbtn','savesearch','asofbtn','addbtn','uploadbtn','selanalyze','selcompare'].forEach(id=>{ const el=document.getElementById(id); if(el) el.addEventListener('click',close); });
})();

// ---- one-tap AI: #aiquick opens a tiny Reason/Chat popover above the bar ----
(function(){
  const b=document.getElementById('aiquick'), m=document.getElementById('aiquickpop');
  if(!b||!m) return;
  const close=()=>{ m.classList.remove('show'); b.classList.remove('active'); };
  function place(){ const r=b.getBoundingClientRect(); const w=m.offsetWidth||190;
    m.style.left=Math.max(8,Math.min(window.innerWidth-w-8, r.right-w))+'px';
    m.style.bottom=(window.innerHeight-r.top+10)+'px'; }
  b.addEventListener('click',e=>{ e.stopPropagation();
    if(b.disabled) return;
    if(!canLLM()){ gateLLM(); return; }   // locked → straight to sign-in / upgrade
    if(m.classList.contains('show')){ close(); return; }
    closeBarPopovers('aiquickpop');
    m.classList.add('show'); b.classList.add('active'); place(); });
  document.addEventListener('click',e=>{ if(!m.contains(e.target)&&!b.contains(e.target)) close(); });
  window.addEventListener('resize',()=>{ if(m.classList.contains('show')) place(); });
  const aqr=document.getElementById('aqreason'), aqc=document.getElementById('aqchat');
  if(aqr) aqr.addEventListener('click',()=>{ close(); runReason(document.getElementById('q').value); });
  if(aqc) aqc.addEventListener('click',()=>{ close(); openChat([], 'chat'); });
})();

// ---- overflow menu (tablet/phone): mirrors the desktop control rail ----
(function(){
  const b=document.getElementById('menubtn'), m=document.getElementById('menupop');
  if(!b||!m) return;
  function syncMenu(){
    const lg=document.getElementById('legend');
    const set=(act,on)=>{ const el=m.querySelector('button[data-act="'+act+'"]'); if(el) el.classList.toggle('active',!!on); };
    set('selmode', selMode);
    set('history', sidePanel==='history');
    set('clusters', sidePanel==='clusters');
    set('filters', sidePanel==='filters');
    set('saved', sidePanel==='saved');
    set('mysaved', sidePanel==='mysaved');
    set('coverage', heatOn);
    set('legend', lg && getComputedStyle(lg).display!=='none');
  }
  b.addEventListener('click',e=>{ e.stopPropagation(); if(!m.classList.contains('show')) closeBarPopovers('menupop'); const on=m.classList.toggle('show'); b.classList.toggle('active',on); if(on) syncMenu(); });
  document.addEventListener('click',e=>{ if(!m.contains(e.target)&&!b.contains(e.target)){ m.classList.remove('show'); b.classList.remove('active'); } });
  m.querySelectorAll('button[data-act]').forEach(btn=>btn.addEventListener('click',()=>{
    const a=btn.getAttribute('data-act');
    if(a==='selmode') toggleSelMode();
    else if(a==='workbench'){ m.classList.remove('show'); b.classList.remove('active'); openWorkbench(selectedIds()); return; }
    else if(a==='history'){ if(!canLLM()){ gateLLM(); return; } toggleSide('history'); }
    else if(a==='collection') toggleSide('collection');
    else if(a==='minimized') toggleSide('minimized');
    else if(a==='clusters') toggleSide('clusters');
    else if(a==='filters') toggleSide('filters');
    else if(a==='saved') toggleSide('saved');
    else if(a==='mysaved') toggleSide('mysaved');
    else if(a==='coverage') toggleHeat();
    else if(a==='legend') document.getElementById('gear').click();
    else if(a==='arrange') autoArrange();
    else if(a==='fit') fitAll();
    m.classList.remove('show'); b.classList.remove('active');
  }));
})();

// ---- node-detail panel -> draggable bottom sheet on phones ----
const SHEET=document.getElementById('panel');
function sheetDetents(){ const h=window.innerHeight; return {peek:Math.round(h*0.16), half:Math.round(h*0.54), full:Math.round(h*0.90)}; }
// --detent IS the sheet height (see CSS), so the visible area === the scroll viewport at every
// detent and content always scrolls to the bottom.
function snapTo(name){ const d=sheetDetents(); SHEET.style.setProperty('--detent',(d[name]||d.half)+'px'); SHEET.dataset.snap=name; if(typeof placeChrome==='function') requestAnimationFrame(placeChrome); }
function visNow(){ const v=parseFloat(SHEET.style.getPropertyValue('--detent')); if(v) return v; const d=sheetDetents(); return d[SHEET.dataset.snap]||d.half; }
// keep body chrome + detent in sync with whether the sheet is shown (mobile only)
function syncSheet(){
  if(!isMobile()){ document.body.classList.remove('sheet-open'); SHEET.style.removeProperty('--detent'); SHEET.style.transform=''; SHEET.style.height=''; SHEET.style.maxHeight=''; return; }
  const shown=SHEET.classList.contains('show');
  document.body.classList.toggle('sheet-open', shown);
  if(shown){ SHEET.style.transform=''; if(!SHEET.dataset.snap||SHEET.dataset.snap==='hidden') snapTo('half'); }
  else SHEET.dataset.snap='hidden';
}
// "Reopen" pill — recover a chat/search/reasoning panel that was closed (accidental background tap
// etc.). Panel content stays in the DOM when hidden, so one tap restores it.
function refreshReopen(){ const r=document.getElementById('reopen'), p=document.getElementById('panel'); if(!r) return;
  r.classList.toggle('show', !p.classList.contains('show') && p.innerHTML.trim().length>0); }
document.getElementById('reopen').addEventListener('click',()=>{ const p=document.getElementById('panel');
  // Reopen ALWAYS returns to the last search results (not whatever node detail was last shown).
  if(lastResultsView){ navStack=[{t:'home'}]; view=lastResultsView; applyView(view); }
  else p.classList.add('show');
  if(isMobile()) snapTo('half'); refreshReopen(); });
new MutationObserver(()=>{ syncSheet(); refreshReopen(); }).observe(SHEET,{attributes:true,attributeFilter:['class']});
(function(){
  let mode=null, startY=0, startVis=0, moved=false, scroller=null;
  SHEET.addEventListener('touchstart',e=>{
    if(!isMobile()||!SHEET.classList.contains('show')){ mode=null; return; }
    const t=e.touches[0], top=SHEET.getBoundingClientRect().top;
    startY=t.clientY; startVis=visNow(); moved=false;
    // The element that actually scrolls under this touch: in chat the message LOG scrolls (the
    // sheet itself doesn't), everywhere else the sheet scrolls. Checking the wrong one was why
    // the chat sheet only dragged from the tiny handle — now drag/scroll resolve correctly.
    scroller=(e.target.closest&&e.target.closest('.chatlog'))||SHEET;
    if((t.clientY-top)<54){ mode='drag'; SHEET.classList.add('dragging'); }   // grab handle / header zone
    else if(scroller.scrollTop<=0) mode='pending';   // at the top of its scroll → pull-down drags, pull-up scrolls
    else mode='scroll';
  },{passive:true});
  SHEET.addEventListener('touchmove',e=>{
    if(mode==='scroll'||mode==null) return;
    const dy=e.touches[0].clientY-startY;
    if(mode==='pending'){ if(dy>6){ mode='drag'; SHEET.classList.add('dragging'); } else if(dy<-6){ mode='scroll'; return; } else return; }
    // ROUND to whole pixels: a fractional --detent height on the GPU-composited (will-change:transform),
    // rounded + shadowed sheet rasterises its corners/content at sub-pixel positions each frame → the
    // "vague left-right" shimmer during the drag. Integer height keeps it dead-straight vertical.
    let nv=startVis-dy; const d=sheetDetents(); nv=Math.round(Math.max(56,Math.min(d.full,nv)));
    SHEET.style.setProperty('--detent', nv+'px'); moved=true; e.preventDefault();   // grow/shrink the sheet itself
    if(typeof placeChrome==='function') placeChrome();   // keep Save/Min/Close glued to the sheet's top-right WHILE dragging
  },{passive:false});
  SHEET.addEventListener('touchend',()=>{
    if(mode!=='drag'){ mode=null; return; } mode=null; SHEET.classList.remove('dragging');
    if(!moved) return;
    const cur=visNow(), d=sheetDetents();
    // dragging down MINIMIZES to a peek bar (never fully closes) — recover by tapping it; the ✕ /
    // background tap is the only full close, and the Reopen pill brings it back if that happens.
    if(cur < d.peek*0.7){ snapTo('peek'); return; }
    const cand=[['peek',d.peek],['half',d.half],['full',d.full]].sort((a,b)=>Math.abs(a[1]-cur)-Math.abs(b[1]-cur));
    snapTo(cand[0][0]);
  });
})();

// ---- keyboard avoidance (iOS): lift the command bar above the soft keyboard ----
(function(){
  const vv=window.visualViewport; if(!vv) return;
  const bar=document.getElementById('search');
  function onVV(){
    if(!isMobile()){ bar.style.transform=''; SHEET.style.bottom=''; return; }
    const lift=Math.max(0, window.innerHeight - vv.height - vv.offsetTop);
    bar.style.transform = lift>40 ? 'translateY(-'+lift+'px)' : '';
    // lift the bottom-sheet (chat composer) above the soft keyboard so it's never hidden
    SHEET.style.bottom = (lift>40 && SHEET.classList.contains('show')) ? lift+'px' : '';
  }
  vv.addEventListener('resize',onVV); vv.addEventListener('scroll',onVV);
})();

// ---- keep the canvas crisp + chrome consistent on resize / rotate ----
let _rzT=null;
window.addEventListener('resize',()=>{ clearTimeout(_rzT); _rzT=setTimeout(()=>{ if(cy){ cy.resize(); normEdges(); } syncSheet(); },150); });
if(mq.addEventListener) mq.addEventListener('change', syncSheet);

// ---- icon set: minimalist stroke SVGs (Lucide-style) replacing emoji glyphs ----
function _svg(inner,sz){ return '<svg width="'+(sz||20)+'" height="'+(sz||20)+'" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'+inner+'</svg>'; }
const _P={
  clusters:'<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/>',
  filters:'<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1.5" y1="14" x2="6.5" y2="14"/><line x1="9.5" y1="8" x2="14.5" y2="8"/><line x1="17.5" y1="16" x2="22.5" y2="16"/>',
  saved:'<path d="M19 21l-7-4.5L5 21V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z"/>',
  mysaved:'<path d="M19 21l-7-4.5L5 21V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2z"/><path d="M9 9.8l2 2 4-4"/>',
  coverage:'<path d="M8.5 14.5A2.5 2.5 0 0 0 11 12c0-1.38-.5-2-1-3-1.07-2.14-.22-4.05 2-6 .5 2.5 2 4.9 4 6.5 2 1.6 3 3.5 3 5.5a7 7 0 1 1-14 0c0-1.15.43-2.29 1-3a2.5 2.5 0 0 0 2.5 2.5z"/>',
  asof:'<rect x="3" y="4.5" width="18" height="17" rx="2.5"/><line x1="8" y1="2.5" x2="8" y2="6.5"/><line x1="16" y1="2.5" x2="16" y2="6.5"/><line x1="3" y1="9.5" x2="21" y2="9.5"/>',
  add:'<line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/>',
  upload:'<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/>',
  download:'<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/>',
  workbench:'<path d="M3 3v18h18"/><rect x="7" y="11" width="3" height="6"/><rect x="12" y="7" width="3" height="10"/><rect x="17" y="13" width="3" height="4"/>',
  grow:'<path d="M7 20h10"/><path d="M10 20c5.5-2.5.8-6.4 3-10"/><path d="M9.5 9.4c1.1.8 1.8 2.2 2.3 3.7-2 .4-3.5.4-4.8-.3-1.2-.6-2.3-1.9-3-4.2 2.8-.5 4.4 0 5.5.8z"/><path d="M14.1 6a7 7 0 0 0-1.1 4c1.9-.1 3.3-.6 4.3-1.4 1-1 1.6-2.3 1.7-4.6-2.7.1-4 1-4.9 2z"/>',
  reason:'<path d="M13 2 4 13h7l-1 9 9-12h-7z"/>',
  chat:'<path d="M21 11.5a8.38 8.38 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.38 8.38 0 0 1-3.8-.9L3 21l1.9-5.7a8.38 8.38 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.38 8.38 0 0 1 3.8-.9h.5a8.48 8.48 0 0 1 8 8z"/>',
  compare:'<path d="M3 7h13"/><path d="M7 3 3 7l4 4"/><path d="M21 17H8"/><path d="m17 13 4 4-4 4"/>',
  analyze:'<path d="M3 12h4l3 8 4-16 3 8h4"/>',
  send:'<path d="M22 2 11 13"/><path d="M22 2 15 22l-4-9-9-4z"/>',
  link:'<path d="M10 13a5 5 0 0 0 7 0l3-3a5 5 0 0 0-7-7l-1.5 1.5"/><path d="M14 11a5 5 0 0 0-7 0l-3 3a5 5 0 0 0 7 7l1.5-1.5"/>',
  legend:'<line x1="9" y1="6" x2="20" y2="6"/><line x1="9" y1="12" x2="20" y2="12"/><line x1="9" y1="18" x2="20" y2="18"/><circle cx="4.5" cy="6" r="1.3"/><circle cx="4.5" cy="12" r="1.3"/><circle cx="4.5" cy="18" r="1.3"/>',
  arrange:'<path d="M16 3h5v5"/><path d="M4 20 21 3"/><path d="M21 16v5h-5"/><path d="M15 15l6 6"/><path d="M4 4l5 5"/>',
  fit:'<path d="M8 3H5a2 2 0 0 0-2 2v3M16 3h3a2 2 0 0 1 2 2v3M21 16v3a2 2 0 0 1-2 2h-3M3 16v3a2 2 0 0 0 2 2h3"/>',
  selmode:'<path d="M4 8V6a2 2 0 0 1 2-2h2"/><path d="M16 4h2a2 2 0 0 1 2 2v2"/><path d="M20 16v2a2 2 0 0 1-2 2h-2"/><path d="M8 20H6a2 2 0 0 1-2-2v-2"/><path d="M9.5 12h5"/><path d="M12 9.5v5"/>',
  search:'<circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/>',
  bulb:'<path d="M9 18h6"/><path d="M10 22h4"/><path d="M15.1 14c.18-.98.65-1.74 1.4-2.5A4.65 4.65 0 0 0 18 8 6 6 0 0 0 6 8c0 1 .23 2.23 1.5 3.5.75.76 1.22 1.52 1.4 2.5"/>',
  user:'<circle cx="12" cy="8" r="4"/><path d="M4 21c0-4 3.6-6 8-6s8 2 8 6"/>',
  pin:'<path d="M20 10c0 6-8 12-8 12s-8-6-8-12a8 8 0 0 1 16 0z"/><circle cx="12" cy="10" r="3"/>',
  team:'<circle cx="9" cy="8" r="3.2"/><path d="M3.5 20c0-3.2 2.7-5 5.5-5s5.5 1.8 5.5 5"/><path d="M16 5.2a3.2 3.2 0 0 1 0 6"/><path d="M18 14.6c2.2.5 3.5 2 3.5 4.4"/>',
  hist:'<circle cx="12" cy="12" r="9"/><path d="M12 7.5V12l3 2"/>',
  collection:'<path d="M9 3v6.5L4.5 17a2 2 0 0 0 1.8 3h11.4a2 2 0 0 0 1.8-3L15 9.5V3"/><line x1="8" y1="3" x2="16" y2="3"/><line x1="7.2" y1="14" x2="16.8" y2="14"/>',
  collect:'<path d="M3 7a2 2 0 0 1 2-2h3l2 2h7a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><line x1="12" y1="11" x2="12" y2="16"/><line x1="9.5" y1="13.5" x2="14.5" y2="13.5"/>',
  relate:'<circle cx="6" cy="6" r="2.5"/><circle cx="18" cy="6" r="2.5"/><circle cx="12" cy="18" r="2.5"/><path d="M7.6 7.9 10.8 15.8M16.4 7.9 13.2 15.8M8 6h8"/>',
  eye:'<path d="M1 12s4-7 11-7 11 7 11 7-4 7-11 7S1 12 1 12z"/><circle cx="12" cy="12" r="3"/>',
  trash:'<path d="M3 6h18"/><path d="M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/>',
  minimize:'<line x1="5" y1="12" x2="19" y2="12"/>',
  close:'<line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/>',
  restore:'<rect x="4" y="9" width="11" height="11" rx="2"/><path d="M9 9V6a2 2 0 0 1 2-2h7a2 2 0 0 1 2 2v7a2 2 0 0 1-2 2h-3"/>',
  extract:'<path d="M21 8v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8"/><rect x="1" y="3" width="22" height="5" rx="1"/><line x1="10" y1="12" x2="14" y2="12"/>',
  check:'<path d="M20 6 9 17l-5-5"/>',
  play:'<polygon points="6 3 20 12 6 21 6 3"/>',
  chevL:'<polyline points="15 18 9 12 15 6"/>',
  chevR:'<polyline points="9 18 15 12 9 6"/>'
};
function renderAsof(){ const b=document.getElementById('asofbtn'); if(b) b.innerHTML=_svg(_P.asof,16)+'<span>'+(asOf||'As-of')+'</span>'; }
(function applyIcons(){
  const set=(id,key,sz)=>{ const el=document.getElementById(id); if(el) el.innerHTML=_svg(_P[key],sz||20); };
  // rail (icon-only) — match the existing line-icon style
  set('clbtn','clusters'); set('flbtn','filters'); set('savedbtn','saved'); set('mysavedbtn','mysaved'); set('covbtn','coverage'); set('selmode','selmode'); set('histbtn','hist');
  // rail buttons that carry a count badge — set the icon but keep the badge span
  const setBadged=(id,key,badgeId)=>{ const el=document.getElementById(id); if(el) el.innerHTML=_svg(_P[key],20)+'<span id="'+badgeId+'" class="railbadge"></span>'; };
  setBadged('collbtn','collection','collbadge'); setBadged('minbtn','restore','minbadge');
  updateCollBadge(); updateMinBadge();
  set('pcsave','saved',15); set('pcmin','minimize',15); set('pcclose','close',15);   // panel chrome
  // command bar (icon + label)
  const lbl=(id,key,text)=>{ const el=document.getElementById(id); if(el) el.innerHTML=_svg(_P[key],16)+'<span>'+text+'</span>'; };
  lbl('addbtn','add','Add knowledge'); lbl('uploadbtn','upload','Upload file'); lbl('savesearch','saved','Save search'); lbl('grow','grow','Grow');
  lbl('reason','reason','Reason'); lbl('chatbtn','chat','Chat');
  lbl('selanalyze','analyze','Analyze selection'); lbl('selcompare','compare','Compare selection');
  // search-bar icon controls + one-tap AI popover + inline/mobile selection actions — same icon set
  set('go','search',20); set('aiquick','bulb',20);
  lbl('selanalyze2','analyze','Analyze'); lbl('selcompare2','compare','Compare'); lbl('selcollect2','collect','Collect');   // chip-side pills (icon+label)
  set('selanalyzeM','analyze',20); set('selcompareM','compare',20); set('selcollectM','collect',20);   // mobile round icons
  lbl('aqreason','reason','Reason'); lbl('aqchat','chat','Chat');
  renderAsof();
  // mobile overflow menu — swap leading emoji for the same SVGs, keep the label span
  const M={selmode:'selmode',workbench:'workbench',history:'hist',collection:'collection',minimized:'restore',clusters:'clusters',filters:'filters',saved:'saved',mysaved:'mysaved',coverage:'coverage',legend:'legend',arrange:'arrange',fit:'fit'};
  document.querySelectorAll('#menupop button[data-act]').forEach(btn=>{
    const k=M[btn.getAttribute('data-act')]; if(!k) return;
    const sp=btn.querySelector('span'); btn.innerHTML=_svg(_P[k],19); if(sp) btn.appendChild(sp);
  });
})();

// Instant tooltips: move native title → data-tip on the icon controls (kills the slow native delay).
document.querySelectorAll('#rail button[title],#tools button[title],#search .wrap button[title]').forEach(b=>{
  const t=b.getAttribute('title'); if(t){ b.setAttribute('data-tip',t); b.removeAttribute('title'); }
});

// ===================== Analysis Workbench (Phase 2) =====================
// Streamed (R1, live pipeline) analytic dataset over a node selection, rendered with ECharts.
const WB={ids:[], data:{}, tab:null, charts:{}, mapColor:'cluster', mapProj:'pca', dual:null, side:null, mode:'corpus', datasetId:null};
// DATA mode: the workbench analyses an uploaded TABLE instead of a node selection. wbTarget() swaps the
// request body (dataset_id vs ids) for every /analyze call; corpus-only widgets are hidden.
function wbTarget(){
  if(WB.mode==='tabular'){
    if(WB.nodeTable) return {ids:WB.ids, as_table:true, source:(WB.nodeTable.source||'nodes')};
    return {dataset_id:WB.datasetId};
  }
  return {ids:WB.ids};
}
const WB_HIDE_TABULAR=['keywords','wordcloud','topics','rel','corresp','sentiment','concord','pivot','mosaic','sieve','venn','predict','ai','insights'];
function _wbApplyMode(){
  const tab=WB.mode==='tabular';
  const csv=tab && !WB.nodeTable;   // uploaded CSV → hide text/graph widgets; node-backed is a SUPERSET (real embeddings+text+edges) → show everything
  document.querySelectorAll('.wbtab').forEach(t=>{ const k=t.getAttribute('data-tab');
    if(k) t.style.display=(csv && WB_HIDE_TABULAR.indexOf(k)>=0)?'none':''; });
  const asd=wbEl('wbasdata'); if(asd) asd.style.display=tab?'none':'';   // "As data" only from corpus mode
  // Hide a section label when every tab under it is hidden (so Data mode never shows an empty section).
  document.querySelectorAll('#wbtabs .wbsec').forEach(sec=>{
    let el=sec.nextElementSibling, any=false;
    while(el && !el.classList.contains('wbsec')){ if(el.classList.contains('wbtab') && el.style.display!=='none'){ any=true; break; } el=el.nextElementSibling; }
    sec.classList.toggle('wbsec-empty', !any);
  });
  const ml=document.querySelector('.wbtab[data-tab="map"] .lbl'); if(ml) ml.textContent=csv?'PCA Map':'Embedding Map';
  // node-backed mode keeps the source (nodes/full pages) + add-nodes + informer — they're all meaningful
  ['wbsrc','wbaugwrap'].forEach(id=>{ const e=wbEl(id); if(e) e.style.display=csv?'none':''; });
  if(csv){ const inf=wbEl('wbinformer'); if(inf) inf.style.display='none'; }
}
// Monoline icon per widget — the mockup's icon-driven nav. Injected once into every sidebar tab.
const WB_TABICON={
  overview:'M3 3h7v7H3zM14 3h7v4h-7zM14 10h7v11h-7zM3 13h7v8H3z',table:'M3 5h18M3 12h18M3 19h18M9 5v14',
  dist:'M4 20V9M10 20V4M16 20v-7M3 20h18',map:'M9 4l6 2 6-2v14l-6 2-6-2-6 2V6zM9 4v14M15 6v14',
  scatter:'M4 20V5M4 20h16M9.5 15.5a1.8 1.8 0 100-3.6 1.8 1.8 0 000 3.6zM14.5 10.5a1.8 1.8 0 100-3.6 1.8 1.8 0 000 3.6zM17.5 16.5a1.8 1.8 0 100-3.6 1.8 1.8 0 000 3.6z',clusters:'M7 7a3 3 0 100-.01M18 11a3 3 0 100-.01M10 20a3 3 0 100-.01',
  silhouette:'M12 4v16M5 8h4M5 12h7M5 16h3M15 9h4M15 14h2',dendro:'M4 4v16M4 8h6M10 5v6M10 8h6M4 16h4M8 14v4M8 16h8',
  distances:'M4 4h16v16H4zM4 9h16M4 14h16M9 4v16M14 4v16',outliers:'M12 12m-8 0a8 8 0 1016 0 8 8 0 10-16 0M12 3l1 3',
  neighbors:'M12 12m-2 0a2 2 0 104 0 2 2 0 10-4 0M12 4v4M12 16v4M4 12h4M16 12h4',som:'M4 6h5v5H4zM10 6h5v5h-5zM16 6h4v5h-4zM7 12h5v5H7zM13 12h5v5h-5z',
  radviz:'M12 12m-9 0a9 9 0 1018 0 9 9 0 10-18 0M12 3v9l7 5',keywords:'M4 7h16M4 12h10M4 17h13',
  wordcloud:'M4 8h8M14 8h6M4 13h5M11 13h9M4 18h11',topics:'M4 5h6v6H4zM14 5h6v6h-6zM4 15h6v4H4zM14 15h6v4h-6z',
  sentiment:'M12 22a10 10 0 100-20 10 10 0 000 20M8 14s1.5 2 4 2 4-2 4-2M9 9h.01M15 9h.01',concord:'M4 6h16M4 10h16M4 14h10M4 18h16',
  rel:'M4 4h16v16H4zM4 12h16M12 4v16',corr:'M4 4h16v16H4zM4 12h16M12 4v16M4 20L20 4',
  corresp:'M12 12m-9 0a9 9 0 1018 0 9 9 0 10-18 0M12 3v18M3 12h18',pivot:'M3 3h18v18H3zM3 9h18M9 9v12',
  mosaic:'M4 4h16v16H4zM4 10h16M12 4v6M8 10v10M15 10v10',sieve:'M4 4h16v16H4zM10 4v16M4 10h16',
  venn:'M9 12m-5 0a5 5 0 1010 0 5 5 0 10-10 0M15 12m-5 0a5 5 0 1010 0 5 5 0 10-10 0',
  regression:'M4 20L20 6M4 20h16M6 15l4-3 3 2 5-6',signif:'M12 3v18M5 8l7-5 7 5M5 8v9l7 4 7-4V8',
  causal:'M5 6a2 2 0 100-.01M19 6a2 2 0 100-.01M12 20a2 2 0 100-.01M7 5h10M6 8l5 9M18 8l-5 9',
  forecast:'M3 17l5-5 4 3 8-9M15 6h5v5',abtest:'M9 4H5a1 1 0 00-1 1v14a1 1 0 001 1h4zM15 4h4a1 1 0 011 1v14a1 1 0 01-1 1h-4zM9 4v16M15 4v16',
  featrank:'M6 20V10M12 20V4M18 20v-7M3 20h18',box:'M4 12h3M17 12h3M7 8h10v8H7zM12 8v8',violin:'M8 4c4 2 4 6 0 8s-4 6 0 8M16 4c-4 2-4 6 0 8s4 6 0 8',
  predict:'M12 3l7 4v6c0 4-3 6-7 8-4-2-7-4-7-8V7zM9 12l2 2 4-4',ai:'M12 3l2 5 5 2-5 2-2 5-2-5-5-2 5-2z',
  present:'M4 20V4M4 20h16M7 16l3.5-4.5 3 2.5L18 8M17.5 4l.8 2 2 .8-2 .8-.8 2-.8-2-2-.8 2-.8z',
  insights:'M9 21h6M10 17h4a1 1 0 001-1c0-1.6 1-2.5 2-4a5 5 0 10-8 0c1 1.5 2 2.4 2 4a1 1 0 001 1z'};
function wbDecorateTabs(){
  document.querySelectorAll('#wbtabs .wbtab').forEach(t=>{
    if(t.querySelector('.tbico')) return;
    const k=t.getAttribute('data-tab'),p=WB_TABICON[k]; if(!p) return;
    const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');
    svg.setAttribute('class','tbico'); svg.setAttribute('viewBox','0 0 24 24'); svg.setAttribute('fill','none');
    svg.setAttribute('stroke','currentColor'); svg.setAttribute('stroke-width','1.8');
    svg.setAttribute('stroke-linecap','round'); svg.setAttribute('stroke-linejoin','round');
    const path=document.createElementNS('http://www.w3.org/2000/svg','path'); path.setAttribute('d',p);
    svg.appendChild(path); t.insertBefore(svg,t.firstChild);
  });
}
// Per-chart maximize — a ⤢ on every ECharts container opens it full-screen; Esc / ✕ restores it.
function wbAddMaxButtons(){
  for(const id in WB.charts){ const el=wbEl(id); if(!el||el._hasmax) continue; el._hasmax=1;
    el.classList.add('wbhaschart');
    try{ if(getComputedStyle(el).position==='static') el.style.position='relative'; }catch(e){}
    const b=document.createElement('button'); b.className='wbmaxbtn'; b.title='Maximize chart';
    b.innerHTML='<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M8 3H5a2 2 0 0 0-2 2v3M16 3h3a2 2 0 0 1 2 2v3M21 16v3a2 2 0 0 1-2 2h-3M3 16v3a2 2 0 0 0 2 2h3"/></svg>';
    b.addEventListener('click',(function(cid){return function(e){ e.stopPropagation(); wbMaximizeChart(cid); };})(id));
    el.appendChild(b);
  }
}
function wbMaximizeChart(id){
  const el=wbEl(id), c=WB.charts[id]; if(!el||!c) return;
  let ov=wbEl('wbchartmax');
  if(!ov){ ov=document.createElement('div'); ov.id='wbchartmax'; ov.className='wbchartmaxov';
    ov.innerHTML='<button class="wbmaxclose" title="Close (Esc)">✕</button><div id="wbchartmaxbody"></div>';
    document.body.appendChild(ov); ov.querySelector('.wbmaxclose').addEventListener('click', wbCloseMaxChart);
    ov.addEventListener('click',e=>{ if(e.target===ov) wbCloseMaxChart(); }); }
  el._maxparent=el.parentNode; el._maxnext=el.nextSibling; el._maxstyle=el.getAttribute('style')||'';
  wbEl('wbchartmaxbody').appendChild(el); el.style.width='100%'; el.style.height='100%';
  ov.style.display='flex'; WB._maxid=id; setTimeout(()=>{ try{c.resize();}catch(e){} },30);
}
function wbCloseMaxChart(){ const id=WB._maxid; const ov=wbEl('wbchartmax'); if(ov) ov.style.display='none';
  if(id){ const el=wbEl(id), c=WB.charts[id];
    if(el&&el._maxparent){ el.setAttribute('style', el._maxstyle||''); el._maxparent.insertBefore(el, el._maxnext); el._maxparent=null; }
    if(c) setTimeout(()=>{ try{c.resize();}catch(e){} },30); }
  WB._maxid=null; }
// EVERY widget pane (data-tab value === #wb-<id>). Used to show/hide panes; must list them ALL or a
// tab's pane never gets `.on` and the window looks empty when you click it.
const WB_PANES=['overview','table','dist','map','scatter','clusters','silhouette','keywords','wordcloud','rel','topics','dendro','distances','corr','box','violin','pivot','mosaic','sieve','venn','outliers','neighbors','featrank','som','corresp','sentiment','radviz','concord','forecast','regression','signif','causal','abtest','predict','ai','present','insights'];
// One-line "what this is / how to read it" per widget — shown in the sticky pane header so anon/public
// users can self-serve (every non-Insights widget is now free). Answers the smoke-test "explain X" asks.
const WB_HELP={
  overview:'Your selection at a glance: how many nodes (documents), where they come from, and the biggest groups. Start here.',
  table:'Every node as a spreadsheet row — its text, source site, group and scores. Tap a column header to sort; tap a row to open that node.',
  dist:'Simple bar charts: which websites, groups and dates your nodes come from, and how trustworthy they score. Tall bar = many nodes.',
  map:'Each dot is one node (document). Dots that sit close together talk about similar things; far apart = unrelated. The axes have no units — only closeness matters. Draw a box/lasso around dots to inspect just those.',
  scatter:'Compare any two numbers about your nodes (e.g. trust score vs text length). Pick what X and Y mean with the dropdowns; each dot is a node, colour = its group. Lasso dots to inspect them.',
  clusters:'The computer sorts your nodes into groups of similar content, automatically. The bars show how big each group is; the score under it says how cleanly the groups separate (closer to 1 = cleaner).',
  silhouette:'How well each node fits its group. Bars pointing right = fits well; bars left of zero = misfits that are actually closer to another group. Tap a bar to open that node.',
  keywords:'The words and names that best characterise this set — the vocabulary that makes it different from ordinary text. Bigger score = more distinctive.',
  wordcloud:'The same distinctive words, sized by importance — a 5-second visual gist of what this whole set is about. Tap a word to see which nodes mention it.',
  rel:'Which groups reference each other. Darker square = the two groups are more strongly linked; the diagonal is a group linking to itself.',
  topics:'Hidden themes the computer finds by reading all the text — each theme is a bundle of words that appear together. See which nodes belong to which theme.',
  dendro:'A family tree of your nodes: the earlier (further left) two branches merge, the more similar those nodes are. Use ⤢ Spread if labels overlap.',
  distances:'A similarity grid: every node compared with every other. Blue = nearly identical content, red = unrelated. Blue blocks along the diagonal are your groups.',
  corr:'Do two measurements rise and fall together? Blue = they move together (e.g. longer texts mention more names), red = opposites, pale = no relation.',
  box:'Compare one measurement across groups: the box shows the typical range, the line inside is the middle value. Switch the measurement with the dropdown.',
  pivot:'A cross-tab: pick a Row and Column field; each cell counts how many nodes fall in that pair. Spots concentration.',
  outliers:'The odd ones out — nodes least like the rest of their group. High score = more unusual. Great for spotting mistakes or hidden gems. Tap to open.',
  neighbors:'Pick any node and see its closest relatives in this set, ranked by similarity (1 = identical, 0 = unrelated).',
  sentiment:'Is each node\\'s text positive, negative or neutral in tone? −1 = very negative, +1 = very positive.',
  radviz:'Every measurement sits on the circle\\'s edge; each node (dot) is pulled toward the measurements it scores high on. Dots hugging "authority" are the high-authority nodes, etc.',
  mosaic:'For each category on the left, the bar shows what it is made of (shares add to 100%). E.g. for each website: how its nodes split across groups.',
  violin:'Like the box plot but with the full shape: wider = more nodes at that value. Compare the shape of one measurement across groups.',
  sieve:'Surprise detector for two categories: blue cell = this combination happens MORE often than chance, red = less. Finds hidden pairings (e.g. one site dominating one topic).',
  venn:'Classic overlap circles: how many nodes two or three groups share, and how many are unique to each.',
  featrank:'Which measurement best tells your groups apart? Tall bar = that number differs a lot between groups (useful); short bar = roughly the same everywhere (uninformative).',
  som:'A honeycomb map: similar nodes land in the same or neighbouring cells. Dark cells = crowded areas of similar content; empty cells = gaps.',
  corresp:'Websites (●) and groups (◆) placed on one map: when a website sits close to a group, that site writes about that group\\'s topic more than chance.',
  concord:'Type any word to see every sentence across the set that uses it, with the words around it — how is this concept actually discussed?',
  forecast:'How your nodes are trending over time, and a short forecast. The solid line is document volume per period; the dashed line + shaded band is the projection with its uncertainty. Uses each article\\'s own date where known.',
  regression:'Which factors move a number you care about. Pick an outcome (e.g. authority) and predictors; the chart shows each predictor\\'s effect with a confidence bar — bars clear of the zero line (starred) are statistically significant. Association, not proof of cause.',
  signif:'Is a difference real or just noise? Pick a test: compare two groups (t-test), many groups (ANOVA), two categories (chi-square), or two numbers (correlation). You get a p-value (small = unlikely to be chance) and an effect size (how big).',
  causal:'Estimate the effect of one thing on another, adjusting for confounders. Choose a treatment, an outcome and covariates; the estimate comes with a confidence interval, a balance check and overlap — and holds ONLY under its stated assumptions. Not proven causation from scraped text.',
  abtest:'Compare two groups (A vs B) across every measurement at once — mean differences with confidence bars, significance stars, all corrected for multiple comparisons. Open the dual (two-collection) Workbench to set A and B.',
  predict:'Teach by example: tag a few nodes yourself (e.g. "relevant" / "not"), and the computer tags all the rest by similarity. The accuracy % says how consistent your examples are.',
  ai:'Put an LLM to work on this set: ask research questions answered over the data with citations, or have it code new columns from the documents that feed the Table, Pivot and Mosaic. (Paid; uses LLM tokens.)',
  present:'Ask for any view in plain words — \u201crevenue by region\u201d, \u201chow is this trending\u201d, \u201cshare by source\u201d — and the AI picks the most meaningful chart and draws it from your data. (Paid; one small AI call per request.)',
  insights:'An AI report reading all selected nodes — themes, agreements, conflicts, gaps, timeline. (Paid; uses LLM tokens.)'};
function wbEl(id){ return document.getElementById(id); }
function wbDisposeCharts(){ for(const k in WB.charts){ try{WB.charts[k].dispose();}catch(e){} } WB.charts={}; }
// Debounced resize of every live chart — fixes mis-sized ECharts on window resize / phone rotation
// (orientationchange fires a resize on modern mobile). Also re-centres the active mobile tab.
function wbResizeCharts(){ clearTimeout(WB._rz); WB._rz=setTimeout(()=>{
  for(const k in WB.charts){ try{WB.charts[k].resize();}catch(e){} }
  const a=document.querySelector('.wbtab.on'); if(a&&a.scrollIntoView) a.scrollIntoView({inline:'center',block:'nearest'});
}, 140); }
function wbIsPhone(){ try{ return matchMedia('(max-width:767px)').matches; }catch(e){ return false; } }
function openWorkbench(ids){
  ids=(ids||[]).filter(Boolean);
  WB.mode='corpus'; WB.datasetId=null; WB.nodeTable=null;
  // FREE for everyone — every widget is pure numpy (zero-LLM); only the Insights (AI) report is paid
  // (gated separately below + server-side 402). Anon users get a public, permission-scoped dataset.
  if(ids.length<2){ setStat('select at least 2 nodes to open the Workbench'); return; }
  WB.dual=null; WB.side=null;
  WB.serverId=null; WB.name=''; if(typeof wbSyncName==='function') wbSyncName();   // new selection = new saved workbench
  _wbBoot(ids);
}
// Open the workbench in DATA mode over an uploaded table (dataset_id). No node selection; the tabular
// stream drives the same widgets. Called by the import flow.
function openDataWorkbench(datasetId, name){
  WB.dual=null; WB.side=null; WB.serverId=null; WB.mode='tabular'; WB.datasetId=datasetId; WB.nodeTable=null;
  WB.name=name||'Dataset'; if(typeof wbSyncName==='function') wbSyncName();
  _wbBoot([]);
}
// DATA lens over the brain's OWN content: analyse a node selection (optionally its full pages) as a
// table of metadata + text, with real embeddings powering the geometry widgets. A superset of corpus mode.
function openDataFromNodes(ids, source){
  ids=(ids||[]).filter(Boolean);
  if(ids.length<2){ setStat('select at least 2 nodes to analyse as data'); return; }
  WB.dual=null; WB.side=null; WB.serverId=null; WB.datasetId=null;
  WB.mode='tabular'; WB.nodeTable={ids:ids.slice(), source:(source==='full'?'full':'nodes')};
  WB.name=(source==='full'?'Nodes · full pages':'Nodes as data'); if(typeof wbSyncName==='function') wbSyncName();
  _wbBoot(ids);
}
// Open the DUAL (two-collection) Workbench. Both sets are loaded; you switch between them with the
// A/B bar and can move the lassoed/table-filtered nodes from one collection to the other.
function openWorkbenchDual(A, B){
  WB.mode='corpus'; WB.datasetId=null; WB.nodeTable=null;
  A=A||{}; B=B||{}; A.ids=(A.ids||[]).filter(Boolean); B.ids=(B.ids||[]).filter(Boolean);
  if(A.ids.length<1 || B.ids.length<1){ setStat('both collections need nodes'); return; }
  WB.dual={a:{ids:A.ids.slice(), name:A.name||'A', collId:A.collId||null},
           b:{ids:B.ids.slice(), name:B.name||'B', collId:B.collId||null}}; WB.side='a';
  WB.serverId=null; WB.name=''; if(typeof wbSyncName==='function') wbSyncName();   // new comparison = new saved workbench
  _wbBoot(WB.dual.a.ids);
}
function wbActiveName(){ return (WB.dual && WB.side) ? WB.dual[WB.side].name : ''; }
// (Re)boot the workbench on `ids`, keeping any active dual state. Extracted from openWorkbench so the
// dual A/B switch and node-move can re-run the pipeline without duplicating the reset.
function _wbBoot(ids){
  ids=(ids||[]).filter(Boolean);
  WB.ids=ids; WB.data={}; WB.tab=null; WB.mapColor='cluster'; WB.mapColorUserSet=false; WB.mapProj='pca'; WB.mapSize=null; WB.scX=null; WB.scY=null; WB.scSize=null; WB.queryHi=null; WB.queryHiText=''; WB.tableFilter=null; WB.checkSel=new Set(); WB._cidx=null; WB._cidxN=-1; WB.dendroSpread=false; WB.sourceMode='nodes'; WB._selInterp=null; WB._pointCache={}; WB.adjust={}; wbDisposeCharts();
  document.querySelectorAll('#wbsrc .wbseg').forEach(b=>b.classList.toggle('on', b.getAttribute('data-src')==='nodes'));
  { const infb=wbEl('wbinformerbox'); if(infb) infb.style.display='none'; } _wbInfCur=null;
  { const sn=wbEl('wbsrcnote'); if(sn){ sn.style.display='none'; sn.innerHTML=''; } }
  { const inf=wbEl('wbinformer'); if(inf){ inf.classList.toggle('on', !!WB.informer); inf.style.display=canLLM()?'':'none'; } }
  ['wbmapselpanel','wbscselpanel','wbwcrefs','wbsentrefs'].forEach(id=>{ const e=wbEl(id); if(e) e.innerHTML=''; });
  wbEl('wbstages').innerHTML=''; wbEl('wbcount').textContent=(WB.mode==='tabular')?(WB.name||'dataset'):(ids.length+' nodes'+(WB.dual?(' · '+wbActiveName()):''));
  const ms=wbEl('wbmapsel'); if(ms) ms.innerHTML='';
  document.querySelectorAll('.wbtab').forEach(t=>t.classList.add('disabled'));
  document.querySelectorAll('.wbseg[data-color]').forEach(b=>{ const cl=b.getAttribute('data-color'); b.classList.toggle('on', cl==='cluster'); b.classList.toggle('disabled', cl!=='cluster'); });
  document.querySelectorAll('.wbseg[data-proj]').forEach(b=>{ const pr=b.getAttribute('data-proj'); b.classList.toggle('on', pr==='pca'); b.classList.toggle('disabled', pr!=='pca'); });
  WB_PANES.forEach(t=>{ const p=wbEl('wb-'+t); if(p) p.classList.remove('on'); });
  WB.predLabels=[]; WB.predTags={}; WB.predResult=null;
  // Insights (AI) is on-demand (LLM cost) — enable its tab immediately for paid users; reset its state.
  WB.insReport=''; WB.insBusy=false;
  const _if=wbEl('wbinsfocus'); if(_if) _if.value='';
  const _ie=wbEl('wbinsexport'); if(_ie) _ie.style.display='none';
  const _ig=wbEl('wbinsgo'); if(_ig){ _ig.disabled=false; _ig.textContent='✦ Generate report'; }
  const _ip=wbEl('wbinspipe'); if(_ip) _ip.textContent='';
  const _ir=wbEl('wbinsreport'); if(_ir) _ir.innerHTML='';
  if(canLLM()){ const it=document.querySelector('.wbtab[data-tab="insights"]'); if(it) it.classList.remove('disabled'); }
  // AI Research tab is enabled for everyone (free users see a paid gate inside it — better discovery/upsell).
  WB.derived={}; WB.derivedMeta={}; WB.askBusy=false; WB.derBusy=false;
  ['wbaskpipe','wbaskans','wbderpipe','wbdercols'].forEach(id=>{ const e=wbEl(id); if(e) e.innerHTML=''; });
  ['wbaskq','wbderq'].forEach(id=>{ const e=wbEl(id); if(e) e.value=''; });
  const _ai=document.querySelector('.wbtab[data-tab="ai"]'); if(_ai) _ai.classList.remove('disabled');
  const _pr=document.querySelector('.wbtab[data-tab="present"]'); if(_pr) _pr.classList.remove('disabled');
  const _ib=wbEl('wbinterpbox'); if(_ib) _ib.style.display='none';
  const _ibt=wbEl('wbinterp'); if(_ibt) _ibt.style.display='none';
  const tc=wbEl('wbtc'); if(tc) tc.textContent='';
  const _pp=wbEl('wbpipe'); if(_pp){ _pp.classList.remove('collapsed'); const _h=_pp.querySelector('h4'); if(_h&&!_h._wb){ _h._wb=1; _h.addEventListener('click',()=>_pp.classList.toggle('collapsed')); } }
  wbEl('workbench').classList.add('show');
  if(typeof closeBarPopovers==='function') closeBarPopovers();
  wbDualBar();
  _wbApplyMode();
  wbStream(ids).catch(e=>wbErr(String((e&&e.message)||e)));
}
// The A/B comparison bar (only in dual mode): switch collections, move selected nodes between them.
function wbDualBar(){
  const bar=wbEl('wbdualbar'); if(!bar) return;
  if(!WB.dual){ bar.style.display='none'; bar.innerHTML=''; return; }
  const A=WB.dual.a, B=WB.dual.b, other=(WB.side==='a'?B:A);
  bar.style.display='';
  bar.innerHTML='<span class="wbduallbl">Compare collections:</span>'
    +'<button class="wbseg'+(WB.side==='a'?' on':'')+'" data-side="a">'+esc(A.name)+' ('+A.ids.length+')</button>'
    +'<button class="wbseg'+(WB.side==='b'?' on':'')+'" data-side="b">'+esc(B.name)+' ('+B.ids.length+')</button>'
    +'<span class="sp"></span>'
    +'<button class="wbseg" id="wbmoveto" title="First pick points — lasso on the Map, Tap-select, or filter the Data Table — then this moves them into the other collection">⇄ Move selected → '+esc(other.name)+'</button>';
  bar.querySelectorAll('.wbseg[data-side]').forEach(b=>b.addEventListener('click',()=>wbDualSwitch(b.getAttribute('data-side'))));
  const mv=wbEl('wbmoveto'); if(mv) mv.addEventListener('click', wbDualMove);
  wbMoveSync();
}
// The Move pick = map lasso/tap selection (tableFilter) ∪ the Data Table's ticked rows.
function wbMoveSel(){ const s=new Set(WB.tableFilter||[]); (WB.checkSel||new Set()).forEach(id=>s.add(id)); return [...s]; }
// Keep the Move button honest: show HOW MANY points are picked and dim it while nothing is —
// it acts on the lasso / tap-selected map points, ticked table rows, or the table filter.
function wbMoveSync(){
  const mv=wbEl('wbmoveto'); if(!mv || !WB.dual) return;
  const n=wbMoveSel().length, other=(WB.side==='a'?WB.dual.b:WB.dual.a);
  mv.innerHTML='⇄ Move '+(n?('<b>'+n+'</b> selected'):'selected')+' → '+esc(other.name);
  mv.style.opacity=n?'':'.55';
}
function wbDualSwitch(side){
  if(!WB.dual || WB.side===side) return;
  WB.dual[WB.side].ids=WB.ids.slice();   // persist any prior move on the current side
  WB.side=side; setStat('loading '+WB.dual[side].name+'…');
  _wbBoot(WB.dual[side].ids);
}
function wbDualMove(){
  if(!WB.dual) return;
  const sel=wbMoveSel();
  if(!sel.length){
    setStat('nothing selected yet — pick points first, then Move');
    // An easily-missed status line reads as "the button does nothing" — say it right AT the bar.
    const bar=wbEl('wbdualbar');
    if(bar && !wbEl('wbmovehint')){ const h=document.createElement('span'); h.id='wbmovehint';
      h.style.cssText='color:#b25b00;font-size:12px;margin-left:8px';
      h.textContent='Pick nodes first — tick rows in the Data Table, or lasso on the Map (◰ box / lasso in the chart toolbox) — then Move.';
      bar.appendChild(h); setTimeout(()=>{ try{h.remove();}catch(e){} }, 6000); }
    return; }
  const from=WB.side, to=(from==='a'?'b':'a'), s=new Set(sel);
  const cur=WB.ids.filter(id=>!s.has(id));
  const oth=WB.dual[to].ids.slice(); sel.forEach(id=>{ if(oth.indexOf(id)<0) oth.push(id); });
  WB.dual[from].ids=cur; WB.dual[to].ids=oth; WB.tableFilter=null; WB.checkSel=new Set();
  wbDualSyncCollections();
  setStat('moved '+sel.length+' node(s) → '+WB.dual[to].name);
  _wbBoot(cur);
}
// Persist a dual-mode node move back into the underlying named collections (if the sides came from them).
function wbDualSyncCollections(){
  if(!WB.dual || !collStore) return;
  ['a','b'].forEach(sd=>{ const cid=WB.dual[sd].collId; if(!cid || !collStore.sets[cid]) return;
    const ex={}; (collStore.sets[cid]||[]).forEach(x=>ex[x.id]=x);
    collStore.sets[cid]=WB.dual[sd].ids.map(id=>ex[id]||_collSnap(id)); });
  try{ localStorage.setItem(COLLKEY2, JSON.stringify(collStore)); }catch(e){}
  collection=collStore.sets[collStore.active]||collection; updateCollBadge();
  if(sidePanel==='collection') renderCollection();
}
function closeWorkbench(){ if(typeof _wbSaveNow==='function') _wbSaveNow(); wbEl('workbench').classList.remove('show'); const m=wbEl('wbmain'); if(m) m.classList.remove('wb-fs'); const b=wbEl('wbfs'); if(b) b.textContent='⛶'; const inf=wbEl('wbinformerbox'); if(inf) inf.style.display='none'; _wbInfCur=null; clearTimeout(_wbInfTimer); const rp=wbEl('wbrestore'); if(rp) rp.remove(); wbDisposeCharts(); }
// MINIMIZE (not close): hide the workbench with ALL state intact — data, tab, charts, filters — and
// drop a floating "Workbench" pill; tapping it restores the exact screen. Used when a chart point /
// table row is clicked to show that node on the graph.
function wbMinimize(){
  if(typeof _wbSaveNow==='function') _wbSaveNow();   // flush the pending auto-save
  wbEl('workbench').classList.remove('show');
  const inf=wbEl('wbinformerbox'); if(inf) inf.style.display='none';
  let p=wbEl('wbrestore');
  if(!p){ p=document.createElement('button'); p.id='wbrestore'; p.type='button';
    p.innerHTML='▤ Workbench <span class="wbr-x" title="Close the workbench">✕</span>';
    document.body.appendChild(p);
    p.addEventListener('click',e=>{ if(e.target.classList.contains('wbr-x')){ closeWorkbench(); } else wbRestore(); }); }
  p.style.display='';
}
function wbRestore(){
  const p=wbEl('wbrestore'); if(p) p.style.display='none';
  wbEl('workbench').classList.add('show');
  setTimeout(()=>{ for(const k in WB.charts){ try{WB.charts[k].resize();}catch(e){} } }, 40);
}
// Chart point / table row → node: minimize the workbench (state kept), open the node on the graph.
function wbOpenNode(id){
  if(!id) return; wbMinimize();
  const n=cy&&cy.getElementById(id);
  if(n&&n.length) setScope(n); else ensureLoaded([id]).then(()=>{ const m=cy&&cy.getElementById(id); if(m&&m.length) setScope(m); else showNode(id); }).catch(()=>showNode(id));
  setStat('workbench minimized — tap ▤ Workbench to return');
}
// Switch the analysed material: node summaries ↔ full raw source pages, IN PLACE — the screen does
// NOT reset. You stay on the same tab at the same scroll position; each widget repaints the moment its
// re-computed block streams in (wbOnResult re-renders the active tab). Only the text-grounded LLM
// caches (point/selection interpretations, derived columns) are dropped — the material changed.
function wbSetSource(mode){
  mode=(mode==='full')?'full':'nodes';
  if((WB.sourceMode||'nodes')===mode) return;
  WB.sourceMode=mode; WB.derived={}; WB.derivedMeta={}; WB._selInterp=null; WB._pointCache={};
  if(WB.nodeTable) WB.nodeTable.source=mode;   // node-as-data: full-pages toggle re-tables on the full text
  document.querySelectorAll('#wbsrc .wbseg').forEach(b=>b.classList.toggle('on', b.getAttribute('data-src')===mode));
  wbEl('wbstages').innerHTML='';   // the pipeline re-runs; results overwrite WB.data key by key
  const c=wbEl('wbcount'); if(c) c.textContent=WB.ids.length+' nodes'+(mode==='full'?' · loading full pages…':'');
  const sn=wbEl('wbsrcnote'); if(sn&&mode!=='full'){ sn.style.display='none'; sn.innerHTML=''; }
  setStat(mode==='full'?'switching to full source pages — charts update as they recompute…':'switching to node summaries — charts update as they recompute…');
  wbStream(WB.ids).catch(e=>wbErr(String((e&&e.message)||e)));
}
function wbErr(msg){ const el=wbEl('wb-overview'); if(el){ el.innerHTML='<div class="wbempty">'+esc(msg||'Analysis failed')+'</div>'; el.classList.add('on'); document.querySelectorAll('.wbtab').forEach(t=>t.classList.toggle('on', t.getAttribute('data-tab')==='overview')); } setStat(msg||'analysis failed'); }
// live pipeline stage rows
function wbStage(key,label,state,extra){
  let r=wbEl('wbst-'+key);
  if(!r){ r=document.createElement('div'); r.id='wbst-'+key; r.innerHTML='<span class="ic"></span><span class="sp2 lbl"></span><span class="ms"></span>'; wbEl('wbstages').appendChild(r); }
  r.className='wbstage '+(state||'');
  if(label!=null) r.querySelector('.lbl').textContent=label;
  r.querySelector('.ic').innerHTML = state==='ok' ? '✓' : (state==='run' ? '<span class="wbspin"></span>' : '');
  if(extra!=null) r.querySelector('.ms').textContent=extra;
}
async function wbStream(ids, extra){
  const res=await fetch(withToken('/brain/analyze/dataset'), {method:'POST', headers:authHeaders(true), credentials:'same-origin', body:JSON.stringify(Object.assign(wbTarget(), {source:WB.sourceMode||'nodes'}, extra||{}))});
  if(!res.ok||!res.body){ wbErr('Could not start analysis (HTTP '+res.status+')'); return; }
  const reader=res.body.getReader(), dec=new TextDecoder(); const NL=String.fromCharCode(10); let buf='';
  for(;;){
    const rd=await reader.read(); if(rd.done) break;
    buf+=dec.decode(rd.value,{stream:true});
    let i;
    while((i=buf.indexOf(NL+NL))>=0){
      const chunk=buf.slice(0,i); buf=buf.slice(i+2);
      const dl=chunk.split(NL).find(l=>l.indexOf('data:')===0); if(!dl) continue;
      let d; try{ d=JSON.parse(dl.slice(5).trim()); }catch(e){ continue; }
      wbOnEvent(d);
    }
  }
  // Dataset stream finished: consume a pending saved-workbench restore (staged — may re-stream),
  // else auto-save the fresh state (paid, debounced no-op otherwise).
  if(typeof _wbApplyRestore==='function' && WB._restore) _wbApplyRestore();
  else if(typeof wbAutoSave==='function') wbAutoSave();
}
function wbOnEvent(d){
  const t=d.type;
  if(t==='stage_start') wbStage(d.key, d.label||d.key, 'run', d.total?('0/'+d.total):'');
  else if(t==='stage_progress') wbStage(d.key, null, 'run', (d.done||0)+'/'+(d.total||0));
  else if(t==='stage_done'){ wbStage(d.key, null, 'ok', d.ms!=null?(d.ms+'ms'):'');
    // Full-pages mode: SAY what happened — how many nodes actually had their complete source page,
    // and which widgets change vs stay (the map/PCA never moves, by design). Without this banner the
    // toggle looks like it "did nothing" whenever you only look at the embedding views.
    if(d.key==='load' && d.source_mode==='full') wbSrcNote(d.full_pages||0); }
  else if(t==='result'){ WB.data[d.key]=d.payload; wbOnResult(d.key); }
  else if(t==='error') wbErr(d.message||'analysis error');
  else if(t==='done'){ setStat('Workbench ready · '+(d.count||0)+' nodes analysed');
    if(wbIsPhone()){ const pp=wbEl('wbpipe'); if(pp) pp.classList.add('collapsed'); } }
}
// Banner under the header while Full-pages mode is on: what loaded + what changes vs stays.
function wbSrcNote(got){
  const el=wbEl('wbsrcnote'); if(!el) return;
  if(WB.sourceMode!=='full'){ el.style.display='none'; el.innerHTML=''; return; }
  const total=(WB.ids||[]).length;
  el.style.display='';
  el.innerHTML='<b>📄 Full pages on:</b> '+got+' of '+total+' nodes have their complete source page loaded'
    +(got<total?' (the rest keep their node summary — their page was never archived)':'')+'. '
    +'<b>Changes:</b> Data Table content, Keywords, Word cloud, Topics, Concordance and all text-length based stats now read the full articles. '
    +'<b>Stays the same:</b> the Embedding Map / PCA / scatter positions, clusters and distances — those come from the stored node embeddings, not the text.';
  const c=wbEl('wbcount'); if(c) c.textContent=total+' nodes · '+got+' full pages';
}
function wbGraphClustersDegenerate(){ const pts=(WB.data.embedding&&WB.data.embedding.points)||[];
  const s=new Set(); for(const p of pts){ const c=(p.cluster||'').trim(); if(c && c!=='—') s.add(c); }
  return s.size<2; }   // <2 distinct real graph clusters → the "Graph cluster" colouring is useless
function wbEnableSeg(color){ const b=document.querySelector('.wbseg[data-color="'+color+'"]'); if(b) b.classList.remove('disabled'); }
function wbEnableProj(p){ const b=document.querySelector('.wbseg[data-proj="'+p+'"]'); if(b) b.classList.remove('disabled'); }
function wbOnResult(key){
  // map-recolor / re-project data sources (enable a toggle; some also have their own tab)
  if(key==='communities'){ if(WB.data.communities&&WB.data.communities.k) wbEnableSeg('comm'); if(WB.tab==='map'&&WB.mapColor==='comm') wbRenderMap(); return; }
  if(key==='dbscan'){ if(WB.data.dbscan&&WB.data.dbscan.available) wbEnableSeg('dbscan'); if(WB.tab==='map'&&WB.mapColor==='dbscan') wbRenderMap(); return; }
  if(key==='proj_mds'){ if(((WB.data.proj_mds&&WB.data.proj_mds.points)||[]).length) wbEnableProj('mds'); if(WB.tab==='map'&&WB.mapProj==='mds') wbRenderMap(); return; }
  if(key==='proj_tsne'){ if(((WB.data.proj_tsne&&WB.data.proj_tsne.points)||[]).length) wbEnableProj('tsne'); if(WB.tab==='map'&&WB.mapProj==='tsne') wbRenderMap(); return; }
  if(key==='proj_isomap'){ if(((WB.data.proj_isomap&&WB.data.proj_isomap.points)||[]).length) wbEnableProj('isomap'); if(WB.tab==='map'&&WB.mapProj==='isomap') wbRenderMap(); return; }
  if(key==='proj_lle'){ if(((WB.data.proj_lle&&WB.data.proj_lle.points)||[]).length) wbEnableProj('lle'); if(WB.tab==='map'&&WB.mapProj==='lle') wbRenderMap(); return; }
  if(key==='proj_spectral'){ if(((WB.data.proj_spectral&&WB.data.proj_spectral.points)||[]).length) wbEnableProj('spectral'); if(WB.tab==='map'&&WB.mapProj==='spectral') wbRenderMap(); return; }
  if(key==='gmm'){ if(WB.data.gmm&&WB.data.gmm.available) wbEnableSeg('gmm'); if(WB.tab==='map'&&WB.mapColor==='gmm') wbRenderMap(); return; }
  if(key==='sentiment'){ if(WB.data.sentiment) wbEnableSeg('sent'); if(WB.tab==='map'&&WB.mapColor==='sent') wbRenderMap(); }
  if(key==='radviz' && !(WB.data.radviz&&WB.data.radviz.available)) return;
  if(key==='clusters' && WB.data.clusters && WB.data.clusters.available){ wbEnableSeg('km');
    // If the selection has no real graph clusters (everything is "—" — e.g. freshly-grown nodes the
    // analytics worker hasn't labelled yet), the default "Graph cluster" colouring is meaningless.
    // Auto-switch the Embedding Map to the (keyword-named) K-means colouring unless the user picked one.
    if(!WB.mapColorUserSet && wbGraphClustersDegenerate()){ WB.mapColor='km';
      document.querySelectorAll('.wbseg[data-color]').forEach(x=>x.classList.toggle('on', x.getAttribute('data-color')==='km'));
      if(WB.tab==='map') wbRenderMap(); } }
  if(key==='topics' && ((WB.data.topics&&WB.data.topics.topics)||[]).length) wbEnableSeg('topic');
  // silhouette + word cloud ride on existing stages (clusters / keywords) — enable their tabs too
  if(key==='clusters' && WB.data.clusters && WB.data.clusters.available && ((WB.data.clusters.silhouette_samples||[]).length)){
    const sb=document.querySelector('.wbtab[data-tab="silhouette"]'); if(sb) sb.classList.remove('disabled'); if(WB.tab==='silhouette') wbRenderSilhouette(); }
  if(key==='keywords' && ((WB.data.keywords&&WB.data.keywords.terms)||[]).length){
    const wb=document.querySelector('.wbtab[data-tab="wordcloud"]'); if(wb) wb.classList.remove('disabled'); if(WB.tab==='wordcloud') wbRenderWordcloud(); }
  const tab={overview:'overview', table:'table', distributions:'dist', embedding:'map',
             clusters:'clusters', keywords:'keywords', relationships:'rel',
             topics:'topics', distances:'distances', correlations:'corr', hierarchical:'dendro', box:'box',
             violin:'violin', outliers:'outliers', neighbors:'neighbors', sentiment:'sentiment', radviz:'radviz',
             feature_rank:'featrank', som:'som', correspondence:'corresp', forecast:'forecast'}[key];
  if(!tab) return;
  // availability guards (leave the tab disabled if there's nothing to show)
  if(key==='clusters' && !(WB.data.clusters&&WB.data.clusters.available)) return;
  if(key==='relationships' && !(WB.data.relationships&&(WB.data.relationships.clusters||[]).length)) return;
  if(key==='distances' && !(WB.data.distances&&WB.data.distances.available)) return;
  if(key==='hierarchical' && !(WB.data.hierarchical&&WB.data.hierarchical.tree)) return;
  if(key==='topics' && !(((WB.data.topics&&WB.data.topics.topics)||[]).length)) return;
  if(key==='correlations' && !(WB.data.correlations&&(WB.data.correlations.matrix||[]).length)) return;
  if(key==='outliers' && !(WB.data.outliers&&WB.data.outliers.available)) return;
  if(key==='neighbors' && !(WB.data.neighbors&&WB.data.neighbors.available)) return;
  if(key==='violin' && !(WB.data.violin&&WB.data.violin.available)) return;
  if(key==='feature_rank' && !(WB.data.feature_rank&&WB.data.feature_rank.available)) return;
  if(key==='som' && !(WB.data.som&&WB.data.som.available)) return;
  if(key==='correspondence' && !(WB.data.correspondence&&WB.data.correspondence.available)) return;
  // forecast is picker-first: keep the tab openable even when the default timeline is too thin (the pane
  // shows the reason + a series/method picker), so don't gate it on availability.
  const tb=document.querySelector('.wbtab[data-tab="'+tab+'"]'); if(tb) tb.classList.remove('disabled');
  if(tab==='table'){ const c=wbEl('wbtc'); if(c) c.textContent=((WB.data.table&&WB.data.table.rows)||[]).length;
    ['scatter','pivot','mosaic','sieve','venn','concord','predict'].forEach(x=>{ const e=document.querySelector('.wbtab[data-tab="'+x+'"]'); if(e) e.classList.remove('disabled'); });   // client-side over the table
    // Inference tabs are picker-first — enable them all once the set is loaded (they render a variable
    // picker + honest "not enough data" states rather than staying dead-greyed). A/B splits the set on a
    // categorical in single mode, or compares the two collections in the dual Workbench.
    ['forecast','regression','signif','causal','abtest'].forEach(x=>{ const e=document.querySelector('.wbtab[data-tab="'+x+'"]'); if(e) e.classList.remove('disabled'); }); }
  if(!WB.tab) wbShowTab(tab);                       // activate the first widget that lands
  else if(WB.tab===tab) wbRender(tab);              // active widget paints incrementally
}
function wbShowTab(tab){
  WB.tab=tab;
  if(typeof wbAutoSave==='function') wbAutoSave();   // active widget is part of the saved state
  let onTab=null;
  document.querySelectorAll('.wbtab').forEach(el=>{ const on=el.getAttribute('data-tab')===tab; el.classList.toggle('on', on); if(on) onTab=el; });
  WB_PANES.forEach(t=>{ const p=wbEl('wb-'+t); if(p) p.classList.toggle('on', t===tab); });
  // sticky pane header: widget title + its one-line help (so every widget is self-explanatory)
  const th=wbEl('wbphtitle'), hp=wbEl('wbphhelp'), lbl=(onTab&&onTab.querySelector('.lbl'));
  if(th) th.textContent=(lbl?lbl.textContent:tab); if(hp) hp.textContent=(WB_HELP[tab]||'');
  if(onTab&&onTab.scrollIntoView) onTab.scrollIntoView({inline:'center',block:'nearest'});  // center the active tab in the mobile strip
  // per-widget Interpret button — shown only where there's a server widget to ground it, and only for paid
  const _ib=wbEl('wbinterp'); if(_ib){ _ib.style.display=(typeof WB_INTERP_KEY!=='undefined' && WB_INTERP_KEY[tab] && canLLM())?'':'none'; }
  const _ibx=wbEl('wbinterpbox'); if(_ibx) _ibx.style.display='none';   // collapse stale interpretation on tab switch
  WB.interpBase=null; WB.interpThread=[];                               // a new tab = a new conversation
  // free zero-LLM Adjust bar — visible to EVERYONE on widgets with tweakable params
  const _ab=wbEl('wbadjbar');
  if(_ab){ const cfg=(typeof WB_ADJUST!=='undefined')&&WB_ADJUST[tab];
    _ab.style.display=cfg?'flex':'none';
    if(cfg){ const ai=wbEl('wbadjq'); if(ai) ai.placeholder='Adjust this chart: '+cfg.hint+(canLLM()?' — or say it in your own words':''); } }
  wbRender(tab);
  setTimeout(()=>{ for(const k in WB.charts){ try{WB.charts[k].resize();}catch(e){} } wbAddMaxButtons(); }, 30);
}
function wbRender(tab){
  if(tab==='overview') wbRenderOverview();
  else if(tab==='table') wbRenderTable();
  else if(tab==='dist') wbRenderDist();
  else if(tab==='map') wbRenderMap();
  else if(tab==='scatter') wbRenderScatter();
  else if(tab==='clusters') wbRenderClusters();
  else if(tab==='silhouette') wbRenderSilhouette();
  else if(tab==='keywords') wbRenderKeywords();
  else if(tab==='wordcloud') wbRenderWordcloud();
  else if(tab==='rel') wbRenderRel();
  else if(tab==='topics') wbRenderTopics();
  else if(tab==='dendro') wbRenderDendro();
  else if(tab==='distances') wbRenderDistances();
  else if(tab==='corr') wbRenderCorr();
  else if(tab==='box') wbRenderBox();
  else if(tab==='violin') wbRenderViolin();
  else if(tab==='pivot') wbRenderPivot();
  else if(tab==='outliers') wbRenderOutliers();
  else if(tab==='neighbors') wbRenderNeighbors();
  else if(tab==='featrank') wbRenderFeatrank();
  else if(tab==='som') wbRenderSom();
  else if(tab==='corresp') wbRenderCorresp();
  else if(tab==='sentiment') wbRenderSentiment();
  else if(tab==='radviz') wbRenderRadviz();
  else if(tab==='mosaic') wbRenderMosaic();
  else if(tab==='sieve') wbRenderSieve();
  else if(tab==='venn') wbRenderVenn();
  else if(tab==='concord') wbRenderConcord();
  else if(tab==='forecast') wbRenderForecast();
  else if(tab==='regression') wbRenderRegression();
  else if(tab==='signif') wbRenderSignif();
  else if(tab==='causal') wbRenderCausal();
  else if(tab==='abtest') wbRenderAbtest();
  else if(tab==='predict') wbRenderPredict();
  else if(tab==='ai') wbRenderAI();
  else if(tab==='present') wbRenderPresent();
  else if(tab==='insights') wbRenderInsights();
}
function wbRenderOverview(){
  const d=WB.data.overview, el=wbEl('wb-overview'); if(!d||!el) return;
  const card=(v,k)=>'<div class="wbcard"><div class="v">'+v+'</div><div class="k">'+esc(k)+'</div></div>';
  if(d.tabular){
    const kb={numeric:'#4f6bed',categorical:'#e8590c',datetime:'#2b8a3e',text:'#9aa3b5'};
    const cols=(d.types||[]).map(function(c){ return '<div class="wbrow"><span class="nm"><span class="wbtdot" style="background:'+(kb[c.kind]||'#9aa3b5')+'"></span>'+esc(c.name)+'</span><span class="ct">'+esc(c.kind)+(c.missing?(' · '+Math.round(c.missing*100)+'% missing'):'')+'</span></div>'; }).join('');
    el.innerHTML='<div class="wbcards">'+card(d.count,'rows')+card(d.columns,'columns')+card(d.n_numeric,'numeric')+card(d.n_categorical,'categorical')+card(d.n_datetime,'date')+card(d.n_text,'text')+'</div>'
      +'<div class="wbbox" style="margin-top:6px"><h5>Columns</h5>'+(cols||'<div class="wbempty">—</div>')+'</div>';
    return;
  }
  const dr=(d.date_min||d.date_max)?(esc((d.date_min||'').slice(0,10))+' → '+esc((d.date_max||'').slice(0,10))):'—';
  const lst=arr=>{ const mx=Math.max(1,...(arr||[]).map(x=>x[1]));
    return (arr||[]).map(x=>'<div class="wbrow"><span class="nm">'+esc(x[0]||'—')+'</span><span class="ct">'+x[1]+'</span></div><div class="wbbar" style="width:'+Math.round(100*x[1]/mx)+'%"></div>').join(''); };
  // COUNT HONESTY: reconcile the header with the server's ledger — what was selected, what survived
  // permissions/status, what has a vector (geometry widgets), what has a real publish date.
  const req=d.requested||d.count, wv=(d.with_vectors!=null?d.with_vectors:d.count), awaiting=Math.max(0,d.count-wv);
  { const c=wbEl('wbcount'); if(c && WB.mode!=='tabular'){ let t=(req!==d.count?req+' selected · ':'')+d.count+' analysed';
      if(awaiting>0) t+=' · '+awaiting+' awaiting embeddings'; if(d.undated>0) t+=' · '+d.undated+' undated'; c.textContent=t;
      c.title=(req!==d.count?((req-d.count)+' of your selection could not be analysed (removed, no longer visible, or not a document node). '):'')
        +(awaiting>0?awaiting+' nodes have no embedding yet (freshly grown) — they are queued and will join the map/cluster widgets shortly. ':'')
        +(d.undated>0?d.undated+' nodes have no published date and are excluded from publish-date trends.':''); } }
  let covCards=card(d.count,'analysed');
  if(req!==d.count) covCards=card(req,'selected')+covCards;
  if(awaiting>0) covCards+=card(awaiting,'awaiting embeddings');
  if(d.undated>0) covCards+=card(d.undated,'undated');
  el.innerHTML='<div class="wbcards">'+covCards+card(d.edges,'edges')+card(d.domains,'domains')+card(d.clusters,'clusters')+'</div>'
    +'<div class="wbtwo"><div class="wbbox"><h5>Top source domains</h5>'+((d.top_domains&&d.top_domains.length)?lst(d.top_domains):'<div class="wbempty">—</div>')+'</div>'
    +'<div class="wbbox"><h5>Top clusters</h5>'+((d.top_clusters&&d.top_clusters.length)?lst(d.top_clusters):'<div class="wbempty">—</div>')+'</div></div>'
    +'<div class="wbbox" style="margin-top:14px"><h5>Range &amp; modalities</h5><div class="wbrow"><span class="nm">Date range</span><span class="ct">'+dr+'</span></div>'
    +(d.modalities||[]).map(m=>'<div class="wbrow"><span class="nm">'+esc(m[0])+'</span><span class="ct">'+m[1]+'</span></div>').join('')+'</div>';
}
function wbRenderTable(){
  wbMoveSync();   // table filter doubles as the dual-mode Move selection — keep the button's count fresh
  const d=WB.data.table, el=wbEl('wb-table'); if(!d||!el) return;
  const cols=d.columns||[]; let rows=(d.rows||[]).slice(); const num={degree:1,centrality:1,authority:1};
  // Dual (A/B) mode: the table grows a tick column — THE explicit place to pick nodes for ⇄ Move
  // (lasso on the Map still works too; the two picks combine).
  const dual=!!WB.dual; if(dual && !WB.checkSel) WB.checkSel=new Set();
  let fbar='';
  if(dual) fbar+='<div class="wbfilterbar">Tick rows to pick nodes (<b id="wbtckn">'+WB.checkSel.size+'</b> ticked), then hit <b>⇄ Move</b> in the bar above to send them to the other collection.</div>';
  if(WB.tableFilter){ rows=rows.filter(r=>WB.tableFilter.has(r.id));
    fbar+='<div class="wbfilterbar">Showing '+rows.length+' map-selected nodes <button id="wbtclear">Clear filter</button></div>'; }
  el._sort=el._sort||{c:null,dir:1};
  if(el._sort.c){ const c=el._sort.c, dir=el._sort.dir; rows.sort((a,b)=>{ let x=a[c],y=b[c];
    if(num[c]){ x=+x||0; y=+y||0; } else { x=(x==null?'':x).toString().toLowerCase(); y=(y==null?'':y).toString().toLowerCase(); }
    return x<y?-dir:x>y?dir:0; }); }
  const th=(dual?'<th class="ckcol" title="Tick rows to pick nodes for ⇄ Move"><input type="checkbox" id="wbtckall" title="Tick / untick all shown rows"></th>':'')
    +cols.map(c=>'<th data-c="'+esc(c)+'">'+esc(c)+(el._sort.c===c?(el._sort.dir>0?' ▲':' ▼'):'')+'</th>').join('');
  const tr=rows.map(r=>'<tr data-id="'+esc(r.id)+'">'
    +(dual?('<td class="ckcol"><input type="checkbox" class="wbtck"'+(WB.checkSel.has(r.id)?' checked':'')+'></td>'):'')
    +cols.map(c=>{ const v=(r[c]==null?'':String(r[c]));
    if(c==='content'){ const full=r.content_full||v; const short=clip(full,180);
      const more = full.length>short.length ? ' <span class="wbexpand">more</span>' : '';
      return '<td class="contentcell"><span class="ctext">'+esc(short)+'</span>'+more+'</td>'; }
    const cls=num[c]?'num':(c==='entities'?'ents':''); const disp=(c==='entities'&&!v)?'—':v;
    return '<td class="'+cls+'">'+esc(disp)+'</td>'; }).join('')+'</tr>').join('');
  el.innerHTML=fbar+'<div class="wbtablewrap"><table class="wbtbl"><thead><tr>'+th+'</tr></thead><tbody>'+tr+'</tbody></table></div>';
  // full readable content: click "more" to expand the cell to the node's complete text (and back).
  const fullById={}; rows.forEach(r=>fullById[r.id]=r.content_full||r.content||'');
  el.querySelectorAll('td.contentcell .wbexpand').forEach(sp=>sp.addEventListener('click',e=>{ e.stopPropagation();
    const row=sp.closest('tr'), id=row&&row.getAttribute('data-id'); const span=sp.parentElement.querySelector('.ctext');
    if(sp._open){ span.textContent=clip(fullById[id]||'',180); sp.textContent='more'; sp._open=false; }
    else { span.classList.add('wbcontent-full'); span.textContent=fullById[id]||''; sp.textContent='less'; sp._open=true; } }));
  const cb=wbEl('wbtclear'); if(cb) cb.addEventListener('click',()=>{ WB.tableFilter=null; const msl=wbEl('wbmapsel'); if(msl) msl.innerHTML=''; wbRenderTable(); });
  el.querySelectorAll('th[data-c]').forEach(h=>h.addEventListener('click',()=>{ const c=h.getAttribute('data-c'); el._sort=(el._sort.c===c)?{c:c,dir:-el._sort.dir}:{c:c,dir:1}; wbRenderTable(); }));
  el.querySelectorAll('tr[data-id]').forEach(row=>row.addEventListener('click',()=>wbOpenNode(row.getAttribute('data-id'))));
  // tick handling (dual mode): row ticks accumulate in WB.checkSel without re-rendering (scroll kept)
  const _ckN=()=>{ const n=wbEl('wbtckn'); if(n) n.textContent=WB.checkSel?WB.checkSel.size:0; wbMoveSync(); };
  el.querySelectorAll('.wbtck').forEach(ck=>ck.addEventListener('click',e=>{ e.stopPropagation();
    const id=ck.closest('tr').getAttribute('data-id');
    if(ck.checked) WB.checkSel.add(id); else WB.checkSel.delete(id); _ckN(); }));
  const ckall=wbEl('wbtckall'); if(ckall) ckall.addEventListener('click',e=>{ e.stopPropagation(); const on=ckall.checked;
    rows.forEach(r=>{ if(on) WB.checkSel.add(r.id); else WB.checkSel.delete(r.id); });
    el.querySelectorAll('.wbtck').forEach(x=>{ x.checked=on; }); _ckN(); });
}
// ---- shared selection/drill-down helpers (content tooltips, referenced lists, per-selection mini-analysis) ----
const WB_STOP={};'the a an and or of to in for on with is are was were be been being this that these those it its as at by from into over under about above below not no nor so than then once here there all any both each few more most other some such only own same too very can will just don should now your you their his her our we they them he she him i me my mine ours yours theirs what which who whom whose how why when where while if because but also however therefore thus per via etc vs com www http https html page site home back next prev menu search login signin'.split(' ').forEach(w=>WB_STOP[w]=1);
function wbContentIndex(){ const rows=(WB.data.table&&WB.data.table.rows)||[];
  if(WB._cidx && WB._cidxN===rows.length) return WB._cidx;
  const m={}; rows.forEach(r=>{ m[r.id]={label:r.label, content:(r.content_full||r.content||''), domain:r.domain||'', url:r.source_url||''}; });
  WB._cidx=m; WB._cidxN=rows.length; return m; }
function wbContentOf(id){ return wbContentIndex()[id]||null; }
function wbNodeTip(id, fallbackLabel){ const c=wbContentOf(id); const lbl=esc((c&&c.label)||fallbackLabel||'node');
  // FULL title, generous excerpt: the tip wraps and scrolls (tooltips are enterable) instead of
  // chopping the node's name/text off behind a "…".
  const sn=c&&c.content?('<div style="margin-top:3px;color:#46506a">'+esc(clip(c.content,1200))+'</div>'):'';
  const dm=c&&c.domain?('<div style="color:#9aa3b5;font-size:11px;margin-top:3px">'+esc(c.domain)+'</div>'):'';
  return '<div style="max-width:min(440px,72vw);max-height:300px;overflow:auto;white-space:normal;line-height:1.5;overflow-wrap:break-word"><b>'+lbl+'</b>'+sn+dm+'</div>'; }
function wbKwic(text, term, w){ const low=(text||'').toLowerCase(), t=(term||'').toLowerCase(); const i=low.indexOf(t);
  if(i<0) return esc(clip(text||'',200));
  const s=Math.max(0,i-w), e=Math.min(text.length,i+t.length+w);
  return (s>0?'…':'')+esc(text.slice(s,i))+'<mark>'+esc(text.slice(i,i+t.length))+'</mark>'+esc(text.slice(i+t.length,e))+(e<text.length?'…':''); }
function wbRefItemsHtml(ids, term){ const m=wbContentIndex();
  return ids.map(id=>{ const c=m[id]||{}; const txt=c.content||'';
    const sn=term?wbKwic(txt,term,60):esc(clip(txt,220));
    return '<div class="wbrefitem" data-id="'+esc(id)+'"><div class="rl">'+esc(c.label||'node')+(c.domain?(' <span style="color:#9aa3b5;font-weight:500">· '+esc(c.domain)+'</span>'):'')+'</div><div class="rs">'+sn+'</div></div>'; }).join(''); }
function wbBindRefs(el){ if(el) el.querySelectorAll('.wbrefitem[data-id]').forEach(r=>r.addEventListener('click',()=>wbOpenFromRow(r.getAttribute('data-id')))); }
function wbRefPanel(container, title, ids){ if(!container) return;
  if(!ids||!ids.length){ container.innerHTML='<div class="wbempty">No nodes here.</div>'; return; }
  container.innerHTML='<div class="wbreflist"><div class="wbrefhead"><b>'+esc(title)+'</b> — '+ids.length+' node'+(ids.length===1?'':'s')+'<a class="wbrefclose">Clear</a></div>'+wbRefItemsHtml(ids,'')+'</div>';
  wbBindRefs(container); const c=container.querySelector('.wbrefclose'); if(c) c.addEventListener('click',()=>{ container.innerHTML=''; }); }
function wbShowTermRefs(container, term, scopeIds){ if(!container) return; const m=wbContentIndex(); const t=(term||'').toLowerCase();
  const ids=(scopeIds||[]).filter(id=>((m[id]&&m[id].content)||'').toLowerCase().indexOf(t)>=0);
  if(!ids.length){ container.innerHTML='<div class="wbempty">No nodes mention “'+esc(term)+'”.</div>'; return; }
  container.innerHTML='<div class="wbreflist"><div class="wbrefhead"><b>'+esc(term)+'</b> — '+ids.length+' referenced node'+(ids.length===1?'':'s')+'<a class="wbrefclose">Clear</a></div>'+wbRefItemsHtml(ids,term)+'</div>';
  wbBindRefs(container); const c=container.querySelector('.wbrefclose'); if(c) c.addEventListener('click',()=>{ container.innerHTML=''; }); }
// per-selection keyword frequency (document-frequency over the selected nodes' content) — client-side
function wbLocalKeywords(ids, top){ const m=wbContentIndex(); const cnt={};
  (ids||[]).forEach(id=>{ const txt=((m[id]&&m[id].content)||'').toLowerCase(); const seen={};
    (txt.match(/[a-z][a-z0-9\\-]{2,}/g)||[]).forEach(w=>{ if(WB_STOP[w]||w.length>24||seen[w]) return; seen[w]=1; cnt[w]=(cnt[w]||0)+1; }); });
  return Object.keys(cnt).map(w=>({term:w,score:cnt[w]})).sort((a,b)=>b.score-a.score||(a.term<b.term?-1:1)).slice(0,top||40); }
// inline selection panel — analyze the lasso'd nodes (table / word cloud / keywords / sentiment / domains)
// WITHOUT leaving the embedding map or scatter plot.
// The embedding-map chart is calc(100dvh-250px) tall, so the lasso selection panel (Nodes / Word cloud /
// Keywords / Sentiment / Domains) renders BELOW the fold in the scrolling #wbmain — users didn't know it
// was there. On a lasso, scroll it into view and flash a cue so the extra views are discoverable.
function wbRevealSel(n, hostId){
  const panel=wbEl(hostId||'wbmapselpanel'); if(!panel) return;
  try{ panel.scrollIntoView({behavior:'smooth', block:'center'}); }catch(e){ const m=wbEl('wbmain'); if(m) m.scrollTop=m.scrollHeight; }
  setStat(n+' selected — Nodes · Word cloud · Keywords · Sentiment · Domains below ↓');
  const sp=panel.querySelector('.wbselpanel'); if(sp){ sp.classList.add('wbselflash'); setTimeout(()=>sp.classList.remove('wbselflash'),1400); }
}
function wbSelPanel(host, ids){ wbMoveSync(); if(!host) return; ids=(ids||[]).filter(Boolean);
  if(!ids.length){ host.innerHTML=''; return; }
  host._selTab = host._selTab || 'nodes';
  const tabs=[['nodes','Nodes'],['cloud','Word cloud'],['keywords','Keywords'],['sentiment','Sentiment'],['domains','Domains']];
  // Secondary AI interpretation of JUST the lassoed points (paid). Cached html re-injected across
  // sub-tab rebuilds so the interpretation persists.
  const interpAct = canLLM() ? ' <a class="selx wbselxai" data-act="interp">✦ Interpret these ›</a>' : '';
  const interpHtml = (WB._selInterp && WB._selInterp.host===host.id) ? WB._selInterp.html : '';
  host.innerHTML='<div class="wbselpanel"><div class="wbseltabs"><span class="sphead">'+ids.length+' selected</span>'
    +tabs.map(t=>'<button class="wbseltab'+(t[0]===host._selTab?' on':'')+'" data-st="'+t[0]+'">'+t[1]+'</button>').join('')
    +'<span class="sp"></span><a class="selx" data-act="table">View in full table ›</a> <a class="selx" data-act="scope">Analyze just these ›</a>'+interpAct+' <a class="selx" data-act="clear">Clear</a></div>'
    +'<div class="wbselbody" id="wbselbody"></div>'
    +'<div class="wbselinterp" id="'+host.id+'_i">'+interpHtml+'</div></div>';
  host.querySelectorAll('.wbseltab').forEach(b=>b.addEventListener('click',()=>{ host._selTab=b.getAttribute('data-st'); wbSelPanel(host, ids); }));
  host.querySelectorAll('.selx').forEach(a=>a.addEventListener('click',()=>{ const act=a.getAttribute('data-act');
    if(act==='table'){ WB.tableFilter=new Set(ids); wbShowTab('table'); }
    else if(act==='scope'){ if(ids.length>=2) openWorkbench(ids); else setStat('select at least 2 nodes'); }
    else if(act==='interp'){ wbInterpretSelection(host, ids); }
    else if(act==='clear'){ WB._selInterp=null; host.innerHTML=''; } }));
  wbSelBody(host, ids); }
// Stream an LLM interpretation of ONLY the lassoed points into the selection panel's secondary box.
async function wbInterpretSelection(host, ids){
  if(!gateLLM()) return; ids=(ids||[]).filter(Boolean); if(!ids.length) return;
  const box=wbEl(host.id+'_i'); if(!box) return;
  box.style.display='block'; box.innerHTML='<div class="wbselinterphd">✦ These '+ids.length+' points</div><div class="wbselinterpbody">Reading the selected points…</div>';
  const bodyEl=()=>box.querySelector('.wbselinterpbody');
  let txt='', started=false;
  const save=()=>{ WB._selInterp={host:host.id, html:box.innerHTML}; };
  try{
    await wbSSE('/brain/analyze/interpret', {ids:ids, key:'selection'}, d=>{ const t=d.type;
      if(t==='_http'){ if(d.status===402&&typeof openUpsell==='function') openUpsell(); const b=bodyEl(); if(b) b.innerHTML='Could not interpret (HTTP '+d.status+').'; save(); }
      else if(t==='token'){ if(!started){ started=true; const b=bodyEl(); if(b) b.innerHTML=''; } txt+=d.text; const b=bodyEl(); if(b) b.innerHTML=mdLite(txt); save(); }
      else if(t==='done'){ save(); } });
  }catch(e){}
  save();
}
function wbSelBody(host, ids){ const body=host.querySelector('#wbselbody'); if(!body) return; const tab=host._selTab; const pal=['#4f6bed','#1f9e79','#c26a1c','#c0508f','#7c5cd0','#2c8ca0','#b3672a'];
  if(tab==='nodes'){ body.innerHTML='<div class="wbreflist">'+wbRefItemsHtml(ids,'')+'</div>'; wbBindRefs(body); }
  else if(tab==='domains'){ const m=wbContentIndex(); const c={}; ids.forEach(id=>{ const d=(m[id]&&m[id].domain)||'(no source)'; c[d]=(c[d]||0)+1; });
    const rows=Object.keys(c).sort((a,b)=>c[b]-c[a]); const mx=Math.max(1,...rows.map(d=>c[d]));
    body.innerHTML=rows.map(d=>'<div class="wbrow"><span class="nm">'+esc(d)+'</span><span class="ct">'+c[d]+'</span></div><div class="wbbar" style="width:'+Math.round(100*c[d]/mx)+'%"></div>').join(''); }
  else if(tab==='sentiment'){ const asn=(WB.data.sentiment&&WB.data.sentiment.assign)||[]; const pm={}; asn.forEach(a=>pm[a.id]=a.p);
    // Three EXPANDABLE sections — tap positive / neutral / negative to unfold the actual nodes in
    // that bucket (was a bare count row + one flat list; users didn't know the buckets held nodes).
    const bk={positive:[], neutral:[], negative:[]};
    ids.forEach(id=>{ const v=pm[id]; if(v==null){bk.neutral.push(id);return;} if(v>0.05)bk.positive.push(id); else if(v<-0.05)bk.negative.push(id); else bk.neutral.push(id); });
    const ready=(WB.data.sentiment&&asn.length);
    const col={positive:'#1f9d6b', neutral:'#8a93a6', negative:'#ef5350'};
    body.innerHTML=(ready
      ? Object.keys(bk).map(k=>'<div class="wbsentsec" data-sk="'+k+'"><div class="wbsenthd"><span class="chev">▸</span><span class="nm" style="color:'+col[k]+'">'+k+'</span><span class="ct">'+bk[k].length+'</span></div><div class="wbsentbody" style="display:none"></div></div>').join('')
        +'<div class="wbmapnote">Tap a section to see its nodes; tap a node to open it.</div>'
      : '<div class="wbmapnote">Sentiment still computing…</div><div class="wbreflist">'+wbRefItemsHtml(ids,'')+'</div>');
    body.querySelectorAll('.wbsentsec').forEach(sec=>{ const hd=sec.querySelector('.wbsenthd'), bd=sec.querySelector('.wbsentbody'), ch=sec.querySelector('.chev');
      hd.addEventListener('click',()=>{ const open=bd.style.display!=='none';
        if(open){ bd.style.display='none'; ch.textContent='▸'; return; }
        if(!bd.innerHTML){ const list=bk[sec.getAttribute('data-sk')]||[];
          bd.innerHTML=list.length?('<div class="wbreflist">'+wbRefItemsHtml(list,'')+'</div>'):'<div class="wbempty" style="padding:8px 4px">No nodes in this bucket.</div>';
          wbBindRefs(bd); }
        bd.style.display=''; ch.textContent='▾'; }); });
    wbBindRefs(body); }
  else if(tab==='cloud'){ const kw=wbLocalKeywords(ids,50); if(!kw.length){ body.innerHTML='<div class="wbempty">Not enough text in this selection.</div>'; return; }
    const sc=kw.map(t=>t.score), mx=Math.max.apply(null,sc), mn=Math.min.apply(null,sc); const sz=s=>{const f=mx>mn?(s-mn)/(mx-mn):.5;return Math.round(13+f*34);};
    body.innerHTML='<div class="wbcloud">'+kw.map((t,i)=>'<span class="click" data-term="'+esc(t.term)+'" style="font-size:'+sz(t.score)+'px;color:'+pal[i%pal.length]+'" title="click to see the nodes mentioning it">'+esc(t.term)+'</span>').join('')+'</div><div id="wbselcloudrefs"></div>';
    body.querySelectorAll('.wbcloud span.click').forEach(s=>s.addEventListener('click',()=>wbShowTermRefs(body.querySelector('#wbselcloudrefs'), s.getAttribute('data-term'), ids))); }
  else if(tab==='keywords'){ const kw=wbLocalKeywords(ids,24); if(!kw.length){ body.innerHTML='<div class="wbempty">Not enough text.</div>'; return; } const mx=Math.max(1,...kw.map(t=>t.score));
    body.innerHTML=kw.map(t=>'<div class="wbrow"><span class="nm" style="cursor:pointer;color:var(--accent)" data-term="'+esc(t.term)+'">'+esc(t.term)+'</span><span class="ct">'+t.score+'</span></div><div class="wbbar" style="width:'+Math.round(100*t.score/mx)+'%"></div>').join('')+'<div id="wbselkwrefs"></div>';
    body.querySelectorAll('.nm[data-term]').forEach(s=>s.addEventListener('click',()=>wbShowTermRefs(body.querySelector('#wbselkwrefs'), s.getAttribute('data-term'), ids))); } }
function wbToggleFs(){ const m=wbEl('wbmain'); if(!m) return; m.classList.toggle('wb-fs'); const on=m.classList.contains('wb-fs');
  const b=wbEl('wbfs'); if(b){ b.textContent=on?'⤢':'⛶'; b.title=on?'Exit full screen (Esc)':'Full screen (Esc to exit)'; }
  setTimeout(()=>{ for(const k in WB.charts){ try{WB.charts[k].resize();}catch(e){} } }, 60); }
// ---- Workbench augmentation engines (add more nodes to the analysis) ----
function wbAugToggle(){ const p=wbEl('wbaugpop'); if(!p) return; p.classList.toggle('show'); const st=wbEl('wbaugstat'); if(p.classList.contains('show')&&st) st.textContent=''; }
function wbAugCount(){ const a=wbEl('wbaugauto'); if(a&&a.checked) return 0; const n=parseInt((wbEl('wbaugn')&&wbEl('wbaugn').value)||'0',10); return (n>0?Math.min(200,n):0); }
async function wbAugRelated(){
  if(!WB.ids||WB.ids.length<1) return;
  const st=wbEl('wbaugstat'), rel=wbEl('wbaugrel'); if(rel) rel.disabled=true; if(st) st.textContent='Finding related existing nodes…';
  try{
    const res=await fetch(withToken('/brain/analyze/expand'),{method:'POST',headers:authHeaders(true),credentials:'same-origin',body:JSON.stringify({ids:WB.ids,count:wbAugCount()})});
    const d=await res.json(); const cur=new Set(WB.ids); const add=(d.ids||[]).filter(id=>!cur.has(id));
    if(!add.length){ if(st) st.textContent='No new related nodes found.'; return; }
    if(st) st.textContent='Added '+add.length+' related node(s) — re-analysing…';
    const merged=WB.ids.concat(add); setTimeout(()=>{ const pp=wbEl('wbaugpop'); if(pp) pp.classList.remove('show'); openWorkbench(merged); }, 350);
  }catch(e){ if(st) st.textContent='Failed: '+((e&&e.message)||e); }
  finally{ if(rel) rel.disabled=false; }
}
async function wbAugGrow(){
  if(!authed()){ setStat('Sign in to web-grow new nodes'); if(typeof gateLLM==='function') gateLLM(); return; }
  if(!WB.ids||WB.ids.length<1) return;
  const st=wbEl('wbaugstat'), gb=wbEl('wbauggrow'); if(gb) gb.disabled=true;
  const base=WB.ids.slice(), got=[]; if(st) st.textContent='Searching the web & creating nodes…';
  try{
    const res=await fetch(withToken('/brain/analyze/grow_related'),{method:'POST',headers:authHeaders(true),credentials:'same-origin',body:JSON.stringify({ids:base,count:wbAugCount()})});
    if(!res.ok||!res.body){ if(st) st.textContent='Could not start (HTTP '+res.status+')'; return; }
    const reader=res.body.getReader(), dec=new TextDecoder(); const NL=String.fromCharCode(10); let buf='';
    for(;;){ const rd=await reader.read(); if(rd.done) break; buf+=dec.decode(rd.value,{stream:true}); let i;
      while((i=buf.indexOf(NL+NL))>=0){ const chunk=buf.slice(0,i); buf=buf.slice(i+2);
        const dl=chunk.split(NL).find(l=>l.indexOf('data:')===0); if(!dl) continue;
        let d; try{ d=JSON.parse(dl.slice(5).trim()); }catch(e){ continue; }
        if(d.type==='query'){ if(st) st.textContent='Searching: “'+esc(d.query)+'”…'; }
        else if(d.type==='node'&&d.item&&d.item.id){ got.push(d.item.id); if(st) st.textContent='Created '+got.length+' new node(s)…'; }
        else if(d.type==='error'){ if(st) st.textContent=esc(d.message||'grow failed'); }
        else if(d.type==='done'){ const cur=new Set(base); const add=((d.ids&&d.ids.length?d.ids:got)||[]).filter(id=>id&&!cur.has(id));
          if(!add.length){ if(st) st.textContent='No new nodes created.'; return; }
          if(st) st.textContent='Added '+add.length+' new node(s) — re-analysing…';
          const merged=base.concat(add); setTimeout(()=>{ const pp=wbEl('wbaugpop'); if(pp) pp.classList.remove('show'); openWorkbench(merged); }, 400); }
      } }
  }catch(e){ if(st) st.textContent='Failed: '+((e&&e.message)||e); }
  finally{ if(gb) gb.disabled=false; }
}
function wbChart(divId){ let c=WB.charts[divId]; const el=wbEl(divId); if(!el) return null; if(!c){ c=echarts.init(el); WB.charts[divId]=c; } return c; }
function wbBarH(divId, data){ const c=wbChart(divId); if(!c) return; const dd=(data||[]).slice().reverse();
  c.setOption({grid:{left:8,right:18,top:8,bottom:8,containLabel:true}, tooltip:{trigger:'axis',axisPointer:{type:'shadow'}},
    xAxis:{type:'value'}, yAxis:{type:'category', data:dd.map(d=>d.name||'—'), axisLabel:{width:110,overflow:'truncate',fontSize:11}},
    series:[{type:'bar', data:dd.map(d=>d.count), itemStyle:{color:'#3b6cf6',borderRadius:[0,4,4,0]}}]}); }
function wbHist(divId, bins){ const c=wbChart(divId); if(!c) return;
  c.setOption({grid:{left:8,right:14,top:10,bottom:22,containLabel:true}, tooltip:{trigger:'axis'},
    xAxis:{type:'category', data:(bins||[]).map(b=>(+b.x0).toFixed(2)), axisLabel:{fontSize:10}},
    yAxis:{type:'value'}, series:[{type:'bar', data:(bins||[]).map(b=>b.count), itemStyle:{color:'#7a4dff'}}]}); }
function wbLine(divId, pts){ const c=wbChart(divId); if(!c) return; pts=pts||[];
  const one=pts.length<=1;   // a single time-bucket → draw a bar (a 1-point line looks empty)
  c.setOption({grid:{left:8,right:14,top:10,bottom:22,containLabel:true}, tooltip:{trigger:'axis'},
    xAxis:{type:'category', data:pts.map(p=>p.period)}, yAxis:{type:'value'},
    series:[one
      ?{type:'bar', barMaxWidth:46, itemStyle:{color:'#1f9d6b',borderRadius:[4,4,0,0]}, label:{show:true,position:'top'}, data:pts.map(p=>p.count)}
      :{type:'line', smooth:true, showSymbol:true, symbolSize:6, areaStyle:{opacity:.12}, lineStyle:{color:'#1f9d6b'}, itemStyle:{color:'#1f9d6b'}, data:pts.map(p=>p.count)}]}); }
function wbRenderDist(){
  const d=WB.data.distributions, el=wbEl('wb-dist'); if(!d||!el) return;
  ['wbc-domain','wbc-cluster','wbc-score','wbc-cent','wbc-time','wbc-timepub'].forEach(id=>{ if(WB.charts[id]){ try{WB.charts[id].dispose();}catch(e){} delete WB.charts[id]; } });
  if(d.tabular){
    for(const k in WB.charts){ if(k.indexOf('wbtd-')===0){ try{WB.charts[k].dispose();}catch(e){} delete WB.charts[k]; } }
    const nums=(d.numeric||[]), cats=(d.categorical||[]);
    let html='<div class="wbgrid">';
    nums.forEach(function(n,i){ html+='<div class="wbchart"><h5>'+esc(n.name)+' (histogram)</h5><div class="ec" id="wbtd-n'+i+'"></div></div>'; });
    cats.forEach(function(cc,i){ html+='<div class="wbchart"><h5>'+esc(cc.name)+' (top values)</h5><div class="ec" id="wbtd-c'+i+'"></div></div>'; });
    if((d.timeline||[]).length) html+='<div class="wbchart"><h5>Rows over time ('+esc(d.time_field||'date')+')</h5><div class="ec" id="wbtd-time"></div></div>';
    html+='</div>'; el.innerHTML=html;
    nums.forEach(function(n,i){ wbHist('wbtd-n'+i, n.hist||[]); });
    cats.forEach(function(cc,i){ wbBarH('wbtd-c'+i, cc.top||[]); });
    if((d.timeline||[]).length) wbLine('wbtd-time', d.timeline||[]);
    return;
  }
  el.innerHTML='<div class="wbgrid">'
    +'<div class="wbchart"><h5>By source domain</h5><div class="ec" id="wbc-domain"></div></div>'
    +'<div class="wbchart"><h5>By cluster</h5><div class="ec" id="wbc-cluster"></div></div>'
    +'<div class="wbchart"><h5>Authority histogram (tier + centrality + recency)</h5><div class="ec" id="wbc-score"></div></div>'
    +'<div class="wbchart"><h5>Centrality histogram (log-degree)</h5><div class="ec" id="wbc-cent"></div></div>'
    +'<div class="wbchart"><h5>First seen (scrape date)</h5><div class="ec" id="wbc-time"></div></div>'
    +(((d.timeline_published||[]).length)?('<div class="wbchart"><h5>Published date'+((d.n_undated>0)?' <small style="color:#b25b00;font-weight:600">· '+d.n_undated+' undated not shown</small>':'')+'</h5><div class="ec" id="wbc-timepub"></div></div>'):'')
    +'</div>';
  wbBarH('wbc-domain', d.domain||[]); wbBarH('wbc-cluster', d.cluster||[]);
  wbHist('wbc-score', d.score_hist||[]); wbHist('wbc-cent', d.centrality_hist||[]); wbLine('wbc-time', d.timeline||[]);
  if((d.timeline_published||[]).length) wbLine('wbc-timepub', d.timeline_published||[]);
}
function wbRenderMap(){
  const d=WB.data.embedding, note=wbEl('wbmapnote');
  if(note) note.textContent = d ? (d.n+' nodes projected (PCA)'+((d.variance&&d.variance.length)?(' · variance '+Math.round(d.variance[0]*100)+'% / '+Math.round(d.variance[1]*100)+'%'):'')+(d.missing?(' · '+d.missing+' without vectors'):'')) : '';
  if(!d||!d.points||!d.points.length) return;
  const _projU=WB.mapProj.toUpperCase();
  const _projL=WB.mapProj==='pca'?'PCA'+((d.variance&&d.variance.length)?(' · captures '+Math.round(d.variance[0]*100)+'% + '+Math.round(d.variance[1]*100)+'% of the variation'):''):_projU;
  if(note) note.innerHTML = '<b>What this is:</b> each dot is one node (document); the closer two dots, the more similar their content (a 2-D '+_projU+' view of each node\\'s meaning — the axes have no units, only closeness matters). Colour = the legend below. '
    +d.n+' nodes · '+_projL+(d.missing?(' · '+d.missing+' without vectors'):'');
  const c=wbChart('wbmapchart'); if(!c) return;
  // colour by graph cluster (default) / k-means / communities / topics / DBSCAN
  const cl=WB.data.clusters, cm=WB.data.communities, tp=WB.data.topics, dbx=WB.data.dbscan; let keyOf;
  if(WB.mapColor==='km' && cl && cl.available){ const km={}; (cl.assign||[]).forEach(a=>km[a.id]=a.km);
    keyOf=p=>{ const j=km[p.id]; return j==null?'unassigned':((cl.names&&cl.names[j])||('cluster '+(j+1)))+' ('+(j+1)+')'; }; }
  else if(WB.mapColor==='comm' && cm){ const mm={}; (cm.assign||[]).forEach(a=>mm[a.id]=a.c);
    keyOf=p=>{ const j=mm[p.id]; return j==null?'unassigned':'community '+(j+1); }; }
  else if(WB.mapColor==='topic' && tp){ const tm={}; (tp.assign||[]).forEach(a=>tm[a.id]=a.topic); const tl=(tp.topics||[]);
    keyOf=p=>{ const j=tm[p.id]; return j==null?'unassigned':((tl[j]&&tl[j].label)||('topic '+(j+1))); }; }
  else if(WB.mapColor==='dbscan' && dbx && dbx.available){ const dm={}; (dbx.assign||[]).forEach(a=>dm[a.id]=a.c);
    keyOf=p=>{ const j=dm[p.id]; return (j==null)?'unassigned':(j<0?'noise':'cluster '+(j+1)); }; }
  else if(WB.mapColor==='gmm' && WB.data.gmm && WB.data.gmm.available){ const gm={}; (WB.data.gmm.assign||[]).forEach(a=>gm[a.id]=a.c);
    keyOf=p=>{ const j=gm[p.id]; return (j==null)?'unassigned':'mixture '+(j+1); }; }
  else if(WB.mapColor==='sent' && WB.data.sentiment){ const sm={}; (WB.data.sentiment.assign||[]).forEach(a=>sm[a.id]=a.p);
    keyOf=p=>{ const v=sm[p.id]; return (v==null)?'unassigned':(v>0.05?'positive':v<-0.05?'negative':'neutral'); }; }
  else keyOf=p=>p.cluster||'unclustered';
  // projection coords: PCA (default) / MDS / t-SNE / Isomap / LLE / Spectral (when computed)
  let coordsOf=p=>[p.x,p.y];
  const _projMap={mds:'proj_mds',tsne:'proj_tsne',isomap:'proj_isomap',lle:'proj_lle',spectral:'proj_spectral'}[WB.mapProj];
  if(_projMap && WB.data[_projMap]){ const mm={}; (WB.data[_projMap].points||[]).forEach(q=>mm[q.id]=[q.x,q.y]); coordsOf=p=>mm[p.id]||[p.x,p.y]; }
  const groups={}; d.points.forEach(p=>{ const g=keyOf(p); (groups[g]=groups[g]||[]).push(p); });
  const _sc=g=>(g==='noise'?'#c2cad8':g==='positive'?'#1f9d6b':g==='negative'?'#ef5350':g==='neutral'?'#9aa3b5':colorFor(g||'—'));
  const _msz=WB.mapSize||10;
  const series=Object.keys(groups).map(g=>({name:(g||'unclustered'), type:'scatter', symbolSize:_msz, itemStyle:{color:_sc(g)},
    data:groups[g].map(p=>{ const xy=coordsOf(p); return Object.assign({value:[xy[0],xy[1]], id:p.id, name:p.label}, _wbHiStyle(p.id,_msz)); })}));
  WB._mapSeries=series;
  // Axis titles so the chart isn't unlabelled. Coordinates are abstract projection units (not metrics),
  // so we name the axes (PC 1 / MDS 1 / t-SNE 1 …) but hide the numeric ticks.
  const _ax=WB.mapProj==='pca'?'PC':_projU, _vx=(WB.mapProj==='pca'&&d.variance&&d.variance.length);
  const _xn=_ax+' 1'+(_vx?(' ('+Math.round(d.variance[0]*100)+'%)'):''), _yn=_ax+' 2'+(_vx?(' ('+Math.round(d.variance[1]*100)+'%)'):'');
  const _axStyle={color:'#9aa3b5',fontSize:11,fontWeight:600};
  // legend at the BOTTOM (was top → it overlapped the lasso/select toolbox at the top-right)
  const _touch=matchMedia('(pointer:coarse)').matches;
  c.setOption({legend:{type:'scroll', bottom:2, left:'center'}, tooltip:{confine:true,enterable:true,formatter:o=>wbNodeTip(o.data&&o.data.id, o.data&&o.data.name)},
    toolbox:{right:8,top:4,itemSize:(_touch?22:15),itemGap:10,feature:{brush:{type:['rect','polygon','clear'],title:{rect:'Box select',polygon:'Lasso',clear:'Clear'}}}},
    brush:{xAxisIndex:0, yAxisIndex:0, throttleType:'debounce', throttleDelay:200},
    grid:{left:34,right:16,top:18,bottom:54},
    xAxis:{scale:true,name:_xn,nameLocation:'end',nameTextStyle:_axStyle,axisLabel:{show:false},splitLine:{show:false}},
    yAxis:{scale:true,name:_yn,nameLocation:'end',nameTextStyle:_axStyle,axisLabel:{show:false},splitLine:{show:false}}, series:series}, true);
  // Tap-select (touch-friendly): tap dots to toggle them into the table filter instead of navigating.
  c.off('click'); c.on('click',p=>{ if(!(p.data&&p.data.id)) return;
    if(WB.tapSelect){ const id=p.data.id; const s=WB.tableFilter||new Set(); s.has(id)?s.delete(id):s.add(id); WB.tableFilter=s.size?s:null;
      const msl=wbEl('wbmapsel'); if(msl){ msl.innerHTML=s.size?(s.size+' selected <a id="wbselview">View in table</a> <a id="wbselclear">Clear</a>'):'';
        const vv=wbEl('wbselview'); if(vv) vv.onclick=()=>wbShowTab('table');
        const cc=wbEl('wbselclear'); if(cc) cc.onclick=()=>{ WB.tableFilter=null; msl.innerHTML=''; wbSelPanel(wbEl('wbmapselpanel'), []); if(WB.tab==='table') wbRenderTable(); }; }
      wbSelPanel(wbEl('wbmapselpanel'), s.size?[...s]:[]); return; }
    wbOpenNode(p.data.id); });
  // lasso/brush → filter the Data Table to the selected points (Orange-style linked selection)
  c.off('brushSelected'); c.on('brushSelected',params=>{
    const sel=(params.batch&&params.batch[0]&&params.batch[0].selected)||[]; const ids=[];
    sel.forEach(s=>{ const ser=WB._mapSeries&&WB._mapSeries[s.seriesIndex]; if(ser)(s.dataIndex||[]).forEach(di=>{ const it=ser.data[di]; if(it&&it.id) ids.push(it.id); }); });
    WB.tableFilter = ids.length ? new Set(ids) : null;
    const msl=wbEl('wbmapsel');
    if(msl){ msl.innerHTML = ids.length ? (ids.length+' selected <a id="wbselview">View in table</a> <a id="wbselclear">Clear</a>') : '';
      const vv=wbEl('wbselview'); if(vv) vv.onclick=()=>wbShowTab('table');
      const cc=wbEl('wbselclear'); if(cc) cc.onclick=()=>{ WB.tableFilter=null; msl.innerHTML=''; wbSelPanel(wbEl('wbmapselpanel'), []); try{c.dispatchAction({type:'brush',command:'clear',areas:[]});}catch(e){} if(WB.tab==='table') wbRenderTable(); };
    }
    wbSelPanel(wbEl('wbmapselpanel'), ids);
    wbInformerSelection(ids);   // Informer on → explain/analyse/evaluate THIS selection
    if(ids.length) wbRevealSel(ids.length);   // the panel sits below the tall map — scroll it into view + cue
  });
  wbInformerHook(c);   // hover a point → live AI note (when Informer is on)
  wbHiStatus('wbmapsel');   // show/refresh the semantic-query highlight status + Clear
}
function wbRenderClusters(){
  const d=WB.data.clusters, el=wbEl('wb-clusters'); if(!el) return;
  if(!d||!d.available){ el.innerHTML='<div class="wbempty">Not enough nodes with embeddings to cluster (need ≥6).</div>'; return; }
  const sil=d.silhouette; const sq = sil==null?'—':(sil.toFixed(2)+(sil>0.5?' (strong)':sil>0.25?' (reasonable)':' (weak/overlapping)'));
  // graph clusters (the brain's SAVED clusters, shown in the Data Table) — distinct from the transient
  // k-means recomputed here. Surfacing both resolves "the table shows several but the section shows two".
  const gc=(WB.data.distributions&&WB.data.distributions.cluster)||[];
  const gcReal=gc.filter(x=>x.name&&x.name!=='—');
  el.innerHTML='<div style="margin-bottom:12px"><div class="wbstat"><div class="v">'+d.k+'</div><div class="k">k-means clusters</div></div>'
    +'<div class="wbstat"><div class="v">'+(gcReal.length||'—')+'</div><div class="k">graph clusters</div></div>'
    +'<div class="wbstat"><div class="v">'+(sil==null?'—':sil.toFixed(2))+'</div><div class="k">silhouette</div></div></div>'
    +'<div class="wbbox"><h5>Two kinds of cluster</h5><div class="wbmapnote"><b>K-means ('+d.k+')</b> groups these nodes by embedding similarity right now (transient). <b>Graph clusters ('+(gcReal.length||0)+')</b> are the brain’s saved communities shown in the Data Table’s “cluster” column. They need not match. Silhouette '+esc(sq)+' — −1…1, higher = better separated. Colour the Embedding Map by “K-means” to see them.</div></div>'
    +'<div class="wbtwo" style="margin-top:12px">'
    +'<div class="wbchart"><h5>K-means cluster sizes</h5><div class="ec" id="wbclsizechart"></div></div>'
    +'<div class="wbchart"><h5>Graph cluster sizes</h5><div class="ec" id="wbgcsizechart"></div></div></div>';
  ['wbclsizechart','wbgcsizechart'].forEach(id=>{ if(WB.charts[id]){ try{WB.charts[id].dispose();}catch(e){} delete WB.charts[id]; } });
  wbBarH('wbclsizechart', (d.sizes||[]).map(s=>({name:s.name,count:s.count})));
  wbBarH('wbgcsizechart', gc.map(s=>({name:s.name,count:s.count})));
}
function wbRenderKeywords(){
  const d=WB.data.keywords, el=wbEl('wb-keywords'); if(!d||!el) return;
  el.innerHTML='<div class="wbgrid">'
    +'<div class="wbchart"><h5>Top keywords (TF-IDF)</h5><div class="ec" id="wbkwchart"></div></div>'
    +'<div class="wbchart"><h5>Top entities</h5><div class="ec" id="wbentchart"></div></div></div>';
  ['wbkwchart','wbentchart'].forEach(id=>{ if(WB.charts[id]){ try{WB.charts[id].dispose();}catch(e){} delete WB.charts[id]; } });
  wbBarH('wbkwchart', (d.terms||[]).slice(0,16).map(t=>({name:t.term,count:Math.round(t.score)})));
  wbBarH('wbentchart', (d.entities||[]).slice(0,16).map(e=>({name:e.name,count:e.count})));
}
function wbScatterFields(){
  const f=[['authority','authority'],['centrality','centrality'],['degree','degree'],['text_len','text length'],
           ['ent_count','entities'],['recency','recency'],['age_days','age (days)']];
  if(WB.data.sentiment) f.push(['sentiment','sentiment']);
  return f;
}
function wbScatterVal(r,key){
  if(key==='sentiment'){ const m=WB._sentMap||(WB._sentMap=(()=>{ const o={}; ((WB.data.sentiment&&WB.data.sentiment.assign)||[]).forEach(a=>o[a.id]=a.p); return o; })()); return m[r.id]!=null?m[r.id]:0; }
  return +r[key]||0;
}
function wbRenderScatter(){
  const t=WB.data.table, el=wbEl('wb-scatter'); if(!t||!el) return;
  const F=wbScatterFields();
  el._x=el._x||WB.scX; el._y=el._y||WB.scY;   // Adjust-bar / restored settings seed the axes
  el._x=F.some(f=>f[0]===el._x)?el._x:'centrality'; el._y=F.some(f=>f[0]===el._y)?el._y:'authority';
  const opt=sel=>F.map(f=>'<option value="'+f[0]+'"'+(f[0]===sel?' selected':'')+'>'+esc(f[1])+'</option>').join('');
  el.innerHTML='<div class="wbfilterbar">X: <select id="wbscx">'+opt(el._x)+'</select> · Y: <select id="wbscy">'+opt(el._y)+'</select> · colour = cluster · lasso to filter the table <span id="wbscsel" class="wbmapsel"></span></div><div id="wbscatterchart"></div><div id="wbscselpanel"></div>';
  const xs=wbEl('wbscx'), ys=wbEl('wbscy');
  if(xs) xs.onchange=e=>{ el._x=e.target.value; wbScatterChart(); };
  if(ys) ys.onchange=e=>{ el._y=e.target.value; wbScatterChart(); };
  wbScatterChart();
}
function wbScatterChart(){
  const t=WB.data.table, el=wbEl('wb-scatter'); if(!t||!el) return; const rows=t.rows||[], xk=el._x, yk=el._y;
  WB._sentMap=null;
  const groups={}; rows.forEach(r=>{ const g=r.cluster||'—'; (groups[g]=groups[g]||[]).push(r); });
  const _ssz=WB.scSize||9;
  const series=Object.keys(groups).map(g=>({name:g,type:'scatter',symbolSize:_ssz,itemStyle:{color:colorFor(g)},
    data:groups[g].map(r=>Object.assign({value:[wbScatterVal(r,xk),wbScatterVal(r,yk)],id:r.id,name:r.label}, _wbHiStyle(r.id,_ssz)))}));
  WB._scSeries=series;
  if(WB.charts['wbscatterchart']){ try{WB.charts['wbscatterchart'].dispose();}catch(e){} delete WB.charts['wbscatterchart']; }
  const c=wbChart('wbscatterchart'); if(!c) return;
  const fl=wbScatterFields(), nm=k=>{ const f=fl.find(x=>x[0]===k); return f?f[1]:k; };
  const touch=matchMedia('(pointer:coarse)').matches;
  c.setOption({legend:{type:'scroll',bottom:2,left:'center'},tooltip:{confine:true,enterable:true,formatter:o=>wbNodeTip(o.data&&o.data.id,o.data&&o.data.name)+'<div style="color:#9aa3b5;font-size:11px;margin-top:3px">'+nm(xk)+': '+o.value[0]+' · '+nm(yk)+': '+o.value[1]+'</div>'},
    toolbox:{right:8,top:4,itemSize:(touch?22:14),feature:{brush:{type:['rect','polygon','clear'],title:{rect:'Box select',polygon:'Lasso',clear:'Clear'}}}},
    brush:{xAxisIndex:0,yAxisIndex:0,throttleType:'debounce',throttleDelay:200},
    grid:{left:48,right:18,top:18,bottom:54},
    xAxis:{scale:true,name:nm(xk),nameLocation:'middle',nameGap:26,nameTextStyle:{color:'#9aa3b5',fontWeight:600}},
    yAxis:{scale:true,name:nm(yk),nameLocation:'middle',nameGap:40,nameTextStyle:{color:'#9aa3b5',fontWeight:600}},series:series},true);
  c.off('click'); c.on('click',p=>{ if(p.data&&p.data.id) wbOpenNode(p.data.id); });
  c.off('brushSelected'); c.on('brushSelected',params=>{ const sel=(params.batch&&params.batch[0]&&params.batch[0].selected)||[]; const ids=[];
    sel.forEach(s=>{ const ser=WB._scSeries&&WB._scSeries[s.seriesIndex]; if(ser)(s.dataIndex||[]).forEach(di=>{ const it=ser.data[di]; if(it&&it.id) ids.push(it.id); }); });
    WB.tableFilter=ids.length?new Set(ids):null; const msl=wbEl('wbscsel');
    if(msl){ msl.innerHTML=ids.length?(ids.length+' selected <a id="wbscview">View in table</a> <a id="wbscclear">Clear</a>'):'';
      const vv=wbEl('wbscview'); if(vv) vv.onclick=()=>wbShowTab('table');
      const cc=wbEl('wbscclear'); if(cc) cc.onclick=()=>{ WB.tableFilter=null; msl.innerHTML=''; wbSelPanel(wbEl('wbscselpanel'), []); try{c.dispatchAction({type:'brush',command:'clear',areas:[]});}catch(e){} if(WB.tab==='table') wbRenderTable(); }; }
    wbSelPanel(wbEl('wbscselpanel'), ids);
    wbInformerSelection(ids);   // Informer on → explain/analyse/evaluate THIS selection (PCA/scatter group)
    if(ids.length) wbRevealSel(ids.length,'wbscselpanel');   // panel renders below the tall chart — scroll + flash cue
  });
  wbInformerHook(c);   // hover a point → live AI note (when Informer is on)
  wbHiStatus('wbscsel');   // show/refresh the semantic-query highlight status + Clear
}
function wbRenderSilhouette(){
  const d=WB.data.clusters, el=wbEl('wb-silhouette'); if(!el) return;
  const ss=(d&&d.silhouette_samples)||[];
  if(!ss.length){ el.innerHTML='<div class="wbempty">Need ≥6 nodes with embeddings to compute silhouettes.</div>'; return; }
  const avg=ss.reduce((s,x)=>s+x.s,0)/ss.length;
  el.innerHTML='<div class="wbmapnote" style="margin:0 0 8px">Per-node silhouette grouped by k-means cluster · average '+avg.toFixed(2)+'. Bars left of 0 are likely outliers. Click a bar to open the node.</div><div id="wbsilchart"></div>';
  const byc={}; ss.forEach(x=>{ (byc[x.name]=byc[x.name]||[]).push(x); });
  const cats=[], vals=[]; Object.keys(byc).sort().forEach(nm=>{ byc[nm].sort((a,b)=>b.s-a.s).forEach((x,i)=>{ cats.push(nm+' #'+(i+1)); vals.push({value:x.s,id:x.id,itemStyle:{color:colorFor(nm)}}); }); });
  if(WB.charts['wbsilchart']){ try{WB.charts['wbsilchart'].dispose();}catch(e){} delete WB.charts['wbsilchart']; }
  const c=wbChart('wbsilchart'); if(!c) return;
  c.setOption({tooltip:{trigger:'item',formatter:o=>esc(cats[o.dataIndex])+': '+(+o.value).toFixed(2)},
    grid:{left:8,right:18,top:10,bottom:34,containLabel:true},
    xAxis:{type:'value',min:-1,max:1,name:'silhouette (−1…1)',nameLocation:'middle',nameGap:24,nameTextStyle:{color:'#9aa3b5',fontWeight:600}},
    yAxis:{type:'category',data:cats,inverse:true,axisLabel:{show:false},axisTick:{show:false}},
    series:[{type:'bar',data:vals,markLine:{symbol:'none',silent:true,lineStyle:{color:'#9aa3b5',type:'dashed'},label:{formatter:'avg'},data:[{xAxis:+avg.toFixed(2)}]}}]},true);
  c.off('click'); c.on('click',o=>{ const it=vals[o.dataIndex]; if(it&&it.id) wbOpenFromRow(it.id); });
}
function wbRenderWordcloud(){
  const d=WB.data.keywords, el=wbEl('wb-wordcloud'); if(!d||!el) return; const terms=(d.terms||[]).slice(0,60);
  if(!terms.length){ el.innerHTML='<div class="wbempty">Not enough text for a word cloud.</div>'; return; }
  const sc=terms.map(t=>+t.score||0), mx=Math.max.apply(null,sc), mn=Math.min.apply(null,sc);
  const sz=s=>{ const f=(mx>mn)?(s-mn)/(mx-mn):0.5; return Math.round(14+f*42); };
  const pal=['#4f6bed','#1f9e79','#c26a1c','#c0508f','#7c5cd0','#2c8ca0','#b3672a'];
  el.innerHTML='<div class="wbcloud">'+terms.map((t,i)=>'<span class="click" data-term="'+esc(t.term)+'" style="font-size:'+sz(+t.score||0)+'px;color:'+pal[i%pal.length]+'" title="click to see the nodes that mention “'+esc(t.term)+'” (score '+(Math.round((+t.score||0)*100)/100)+')">'+esc(t.term)+'</span>').join('')+'</div><div id="wbwcrefs"></div>';
  const allIds=((WB.data.table&&WB.data.table.rows)||[]).map(r=>r.id);
  el.querySelectorAll('.wbcloud span.click').forEach(s=>s.addEventListener('click',()=>wbShowTermRefs(wbEl('wbwcrefs'), s.getAttribute('data-term'), allIds)));
}
function wbRenderRel(){
  const d=WB.data.relationships, el=wbEl('wb-rel'); if(!d||!el) return;
  const names=d.clusters||[], M=d.matrix||[];
  if(!names.length){ el.innerHTML='<div class="wbempty">No cluster relationships in this set.</div>'; return; }
  el.innerHTML='<div class="wbchart"><h5>Cluster × cluster connection strength (edge weight)</h5><div id="wbrelchart"></div></div>';
  if(WB.charts['wbrelchart']){ try{WB.charts['wbrelchart'].dispose();}catch(e){} delete WB.charts['wbrelchart']; }
  const c=wbChart('wbrelchart'); if(!c) return;
  const data=[]; const nz=[]; for(let i=0;i<M.length;i++){ for(let j=0;j<(M[i]||[]).length;j++){ const v=M[i][j]; data.push([j,i,v]); if(v>0)nz.push(v); } }
  // SOFT max: small/mid weights were mapping near-white and "not popping". Saturate the colour scale at
  // the ~80th percentile of non-zero weights so low values get real colour; a couple of huge cells don't
  // wash out the rest. (Tooltip still shows the true weight.)
  nz.sort((a,b)=>a-b); const soft = nz.length ? Math.max(nz[Math.floor(nz.length*0.8)], nz[0]) : 1;
  const lab=names.map(n=>clip(n||'—',16));
  c.setOption({tooltip:{position:'top',formatter:o=>esc(lab[o.value[1]]+' ↔ '+lab[o.value[0]])+': '+o.value[2]},
    grid:{left:8,right:14,top:10,bottom:74,containLabel:true},
    dataZoom:[{type:'inside',xAxisIndex:0,zoomOnMouseWheel:false},{type:'inside',yAxisIndex:0,zoomOnMouseWheel:false}],
    xAxis:{type:'category',data:lab,axisLabel:{rotate:40,fontSize:10}}, yAxis:{type:'category',data:lab,axisLabel:{fontSize:10}},
    visualMap:{min:0,max:soft||1,calculable:true,orient:'horizontal',left:'center',bottom:4,
      text:['stronger link','weaker'],textStyle:{fontSize:10},inRange:{color:['#eef3ff','#9bb0f0','#3b6cf6','#7a4dff']}},
    series:[{type:'heatmap',data:data,label:{show:names.length<=12,fontSize:9,formatter:o=>o.value[2]||''},
      itemStyle:{borderColor:'#fff',borderWidth:1}}]},true);
}
function wbCsv(){
  const d=WB.data.table; if(!d||!d.rows||!d.rows.length){ setStat('no table to export yet'); return; }
  const cols=d.columns||[]; const NL=String.fromCharCode(10);
  const esc2=v=>{ v=(v==null?'':String(v)); return (v.indexOf(',')>=0||v.indexOf('"')>=0||v.indexOf(NL)>=0)?'"'+v.replace(/"/g,'""')+'"':v; };
  const lines=[cols.join(',')].concat(d.rows.map(r=>cols.map(c=>esc2(r[c])).join(',')));
  const blob=new Blob([lines.join(NL)], {type:'text/csv'}); const url=URL.createObjectURL(blob);
  const a=document.createElement('a'); a.href=url; a.download='workbench-'+(WB.ids.length)+'-nodes.csv'; a.click();
  setTimeout(()=>URL.revokeObjectURL(url), 4000); setStat('exported '+d.rows.length+' rows to CSV');
}
function wbRenderTopics(){
  const d=WB.data.topics, el=wbEl('wb-topics'); if(!d||!el) return; const tp=d.topics||[];
  if(!tp.length){ el.innerHTML='<div class="wbempty">Not enough text to model topics.</div>'; return; }
  // Granularity control — the same NMF re-run with a bigger/smaller k splits themes finer or merges them
  // (free, pure-numpy /analyze/widget). Lets you drill from a few broad themes to many nuanced sub-topics.
  const ctl='<div class="wbgran">Granularity<button class="wbgbtn" data-g="-1" '+(tp.length<=2?'disabled':'')+'>− fewer</button>'
    +'<span class="wbgn">'+tp.length+' topics</span><button class="wbgbtn" data-g="1" '+(tp.length>=Math.min(24,(WB.ids||[]).length)?'disabled':'')+'>more granular +</button>'
    +(WB._topicsBusy?'<span class="wbgspin">…</span>':'')+'</div>';
  el.innerHTML='<div class="wbmapnote" style="margin:0 0 10px">NMF topic model · '+tp.length+' topics. Switch the Embedding Map’s colour to “Topics” to see them on the map.</div>'
    +ctl
    +tp.map(t=>'<div class="wbtopic"><span class="tc">'+t.count+' nodes</span><div class="th">Topic '+(t.topic+1)+' — '+esc(t.label)+'</div>'
      +(t.terms||[]).map(w=>'<span class="tchip">'+esc(w)+'</span>').join('')+'</div>').join('');
  el.querySelectorAll('.wbgbtn').forEach(b=>b.addEventListener('click',()=>wbTopicsGranularity(tp.length + (+b.getAttribute('data-g'))*Math.max(2,Math.round(tp.length*0.5)))));
}
async function wbTopicsGranularity(k){
  k=Math.max(2, Math.min(24, (WB.ids||[]).length||2, k|0)); if(WB._topicsBusy) return; WB._topicsBusy=true;
  const el=wbEl('wb-topics'); if(el){ const g=el.querySelector('.wbgran'); if(g) g.insertAdjacentHTML('beforeend','<span class="wbgspin">…</span>'); }
  try{
    const res=await fetch(withToken('/brain/analyze/widget'), {method:'POST', headers:authHeaders(true), credentials:'same-origin',
      body:JSON.stringify({ids:WB.ids, key:'topics', params:{k:k}})});
    const j=await res.json(); if(j&&j.payload&&(j.payload.topics||[]).length){ WB.data.topics=j.payload; }
  }catch(e){ setStat('could not recompute topics'); }
  WB._topicsBusy=false; wbRenderTopics();
}
function wbRenderDistances(){
  const d=WB.data.distances, note=wbEl('wbdistnote'); if(!d) return;
  if(note) note.textContent = d.available ? (d.n+' nodes · cosine distance (ordered by cluster)'+(d.capped?' · capped to 70':'')) : 'no embeddings to compare';
  if(!d.available) return;
  const c=wbChart('wbdistchart'); if(!c) return; const lab=d.labels||[], M=d.matrix||[]; const data=[]; let mx=0.001;
  for(let i=0;i<M.length;i++) for(let j=0;j<M[i].length;j++){ data.push([j,i,M[i][j]]); if(M[i][j]>mx)mx=M[i][j]; }
  const showLab = lab.length<=30;   // axis labels are legible only for small matrices; hidden otherwise (still in tooltip)
  c.setOption({tooltip:{position:'top',formatter:o=>esc((lab[o.value[1]]||'')+' ↔ '+(lab[o.value[0]]||''))+': '+o.value[2]},
    grid:{left:8,right:14,top:10,bottom:showLab?96:50,containLabel:true},
    xAxis:{type:'category',data:lab,axisLabel:{show:showLab,rotate:45,fontSize:9,overflow:'truncate',width:80}},
    yAxis:{type:'category',data:lab,axisLabel:{show:showLab,fontSize:9,overflow:'truncate',width:80}},
    visualMap:{min:0,max:mx,calculable:true,orient:'horizontal',left:'center',bottom:4,
      text:['unrelated','identical'],textStyle:{fontSize:10},inRange:{color:['#3b6cf6','#eef3ff','#ef5350']}},
    series:[{type:'heatmap',data:data,progressive:4000}]}, true);
}
// Map the raw feature keys the backend sends to readable axis labels (the heatmap axes were showing
// internal names like "text_len"/"degree"). Falls back to a Title-Cased key for anything unmapped.
const WB_FEAT_LABELS={authority:'Authority',centrality:'Centrality',recency:'Recency',text_len:'Text length',
  entities:'Entities',degree:'Degree',pagerank:'PageRank',in_degree:'In-degree',out_degree:'Out-degree'};
function wbFeatLabel(k){ return WB_FEAT_LABELS[k] || String(k||'').replace(/_/g,' ').replace(/\\b\\w/g,ch=>ch.toUpperCase()); }
function wbRenderCorr(){
  const d=WB.data.correlations; if(!d) return; const f=(d.fields||[]).map(wbFeatLabel), M=d.matrix||[]; if(!M.length) return;
  const c=wbChart('wbcorrchart'); if(!c) return; const data=[];
  for(let i=0;i<M.length;i++) for(let j=0;j<M[i].length;j++) data.push([j,i,M[i][j]]);
  c.setOption({tooltip:{position:'top',formatter:o=>esc((f[o.value[1]]||'')+' / '+(f[o.value[0]]||''))+': '+o.value[2]},
    grid:{left:8,right:14,top:10,bottom:70,containLabel:true},
    xAxis:{type:'category',data:f,axisLabel:{rotate:35,fontSize:11,interval:0,overflow:'truncate',width:78}},
    yAxis:{type:'category',data:f,axisLabel:{fontSize:11,interval:0}},
    visualMap:{min:-1,max:1,calculable:true,orient:'horizontal',left:'center',bottom:4,
      text:['+1 move together','−1 opposite'],textStyle:{fontSize:10},inRange:{color:['#ef5350','#f4f6fb','#3b6cf6']}},
    series:[{type:'heatmap',data:data,label:{show:true,fontSize:10,formatter:o=>o.value[2]}}]}, true);
}
function wbRenderDendro(){
  const d=WB.data.hierarchical, note=wbEl('wbdendronote'); if(!d) return;
  if(note) note.textContent = d.tree ? (d.n+' leaves · average-linkage') : (d.n>110 ? ('too many nodes for a dendrogram ('+d.n+' > 110)') : 'not enough nodes with embeddings');
  const spreadBtn=wbEl('wbdendrospread'); if(spreadBtn) spreadBtn.classList.toggle('on', !!WB.dendroSpread);
  if(!d.tree) return;
  // Compact by default but with BREATHING ROOM between leaves (~13px per leaf, capped at 720px) so
  // near-identical neighbours don't sit on top of each other; "Spread" grows to a full ~22px per leaf
  // so every label gets its own band. Adjacent identical labels = genuinely near-duplicate nodes
  // (they merge first BECAUSE they're near-identical) — that's the tree being honest, not a bug.
  const host=wbEl('wbdendrochart');
  if(host){ host.style.height = WB.dendroSpread ? (Math.max(360, (d.n||0)*22)+'px')
                                                : (Math.max(380, Math.min((d.n||0)*13, 720))+'px'); }
  const c=wbChart('wbdendrochart'); if(!c) return; try{ c.resize(); }catch(e){}
  c.setOption({tooltip:{trigger:'item',triggerOn:'mousemove'},
    series:[{type:'tree',data:[d.tree],top:'1.5%',left:'4%',bottom:'1.5%',right:'24%',symbolSize:6,orient:'LR',
      label:{position:'right',fontSize:11,overflow:'truncate',width:190,distance:6},
      leaves:{label:{position:'right'}},
      expandAndCollapse:false, initialTreeDepth:-1, lineStyle:{color:'#c2cad8',width:1}}]}, true);
}
function wbRenderBox(){
  const d=WB.data.box, el=wbEl('wb-box'); if(!d||!el) return; const feats=d.features||[];
  if(!feats.length){ el.innerHTML='<div class="wbempty">No numeric features.</div>'; return; }
  el._feat = (el._feat && feats.indexOf(el._feat)>=0) ? el._feat : feats[0];
  el.innerHTML='<div class="wbfilterbar">Feature: <select id="wbboxfeat">'+feats.map(f=>'<option'+(f===el._feat?' selected':'')+'>'+esc(f)+'</option>').join('')+'</select> · distribution by graph cluster</div><div id="wbboxchart"></div>';
  const sel=wbEl('wbboxfeat'); if(sel) sel.addEventListener('change',()=>{ el._feat=sel.value; wbBoxChart(); });
  wbBoxChart();
}
function wbBoxChart(){
  const d=WB.data.box, el=wbEl('wb-box'); if(!d||!el) return;
  const feat=el._feat||(d.features||[])[0]; const cats=d.clusters||[]; const rows=((d.data||{})[feat])||[];
  if(WB.charts['wbboxchart']){ try{WB.charts['wbboxchart'].dispose();}catch(e){} delete WB.charts['wbboxchart']; }
  const c=wbChart('wbboxchart'); if(!c) return;
  c.setOption({tooltip:{trigger:'item'}, grid:{left:8,right:14,top:14,bottom:74,containLabel:true},
    dataZoom:[{type:'inside',xAxisIndex:0,zoomOnMouseWheel:false}],
    xAxis:{type:'category',data:cats.map(n=>clip(n||'—',14)),axisLabel:{rotate:35,fontSize:10}},
    yAxis:{type:'value',name:feat},
    series:[{type:'boxplot',data:rows,itemStyle:{color:'#eef3ff',borderColor:'#3b6cf6'}}]});
}
function wbRenderPivot(){
  const t=WB.data.table, el=wbEl('wb-pivot'); if(!t||!el) return;
  const fields=['cluster','domain','origin','topic'].concat(Object.keys(WB.derived||{}));
  el._rf = fields.indexOf(el._rf)>=0 ? el._rf : 'cluster';
  el._cf = fields.indexOf(el._cf)>=0 ? el._cf : 'domain';
  el.innerHTML='<div class="wbfilterbar">Rows: <select id="wbpvr">'+fields.map(f=>'<option'+(f===el._rf?' selected':'')+'>'+f+'</option>').join('')+'</select>'
    +' · Columns: <select id="wbpvc">'+fields.map(f=>'<option'+(f===el._cf?' selected':'')+'>'+f+'</option>').join('')+'</select> · counts (top 15 each)</div><div id="wbpivotchart"></div>';
  const rr=wbEl('wbpvr'), cc=wbEl('wbpvc');
  if(rr) rr.addEventListener('change',e=>{ el._rf=e.target.value; wbPivotChart(); });
  if(cc) cc.addEventListener('change',e=>{ el._cf=e.target.value; wbPivotChart(); });
  wbPivotChart();
}
function wbPivotChart(){
  const t=WB.data.table, el=wbEl('wb-pivot'); if(!t||!el) return; const rows=t.rows||[]; const rf=el._rf, cf=el._cf;
  const topCats=f=>{ const c={}; rows.forEach(r=>{ const v=(r[f]==null||r[f]==='')?'—':r[f]; c[v]=(c[v]||0)+1; });
    return Object.keys(c).sort((a,b)=>c[b]-c[a]).slice(0,15); };
  const rcat=topCats(rf), ccat=topCats(cf), ri={}, ci={}; rcat.forEach((v,i)=>ri[v]=i); ccat.forEach((v,i)=>ci[v]=i);
  const cnt={}; rows.forEach(r=>{ const a=(r[rf]==null||r[rf]==='')?'—':r[rf], b=(r[cf]==null||r[cf]==='')?'—':r[cf];
    if(a in ri && b in ci){ const k=ri[a]+'|'+ci[b]; cnt[k]=(cnt[k]||0)+1; } });
  const data=[]; let mx=1; rcat.forEach((a,r)=>ccat.forEach((b,cc2)=>{ const v=cnt[r+'|'+cc2]||0; if(v){ data.push([cc2,r,v]); if(v>mx)mx=v; } }));
  if(WB.charts['wbpivotchart']){ try{WB.charts['wbpivotchart'].dispose();}catch(e){} delete WB.charts['wbpivotchart']; }
  const c=wbChart('wbpivotchart'); if(!c) return;
  c.setOption({tooltip:{position:'top',formatter:o=>esc(rcat[o.value[1]]+' × '+ccat[o.value[0]])+': '+o.value[2]},
    grid:{left:8,right:14,top:10,bottom:84,containLabel:true},
    dataZoom:[{type:'inside',xAxisIndex:0,zoomOnMouseWheel:false},{type:'inside',yAxisIndex:0,zoomOnMouseWheel:false}],
    xAxis:{type:'category',data:ccat.map(s=>clip(s,14)),axisLabel:{rotate:40,fontSize:10}},
    yAxis:{type:'category',data:rcat.map(s=>clip(s,16)),axisLabel:{fontSize:10}},
    visualMap:{min:0,max:mx,calculable:true,orient:'horizontal',left:'center',bottom:6,inRange:{color:['#eef3ff','#3b6cf6']}},
    series:[{type:'heatmap',data:data,label:{show:data.length<=140,fontSize:10,formatter:o=>o.value[2]}}]});
  // Informer on: hovering a cell analyses the GROUP of nodes behind it (rowCat × colCat).
  wbInformerCellHook(c, p=>{ const rv=rcat[p.value[1]], cv=ccat[p.value[0]]; if(rv==null||cv==null) return null;
    return {label:rv+' × '+cv+' — '+p.value[2]+' nodes', ids:wbCellIds(rf, rv, cf, cv)}; });
}
function wbOpenFromRow(id){ wbOpenNode(id); }
function wbRenderOutliers(){
  const d=WB.data.outliers, el=wbEl('wb-outliers'); if(!d||!el) return;
  if(!d.available||!(d.items||[]).length){ el.innerHTML='<div class="wbempty">No outliers (need ≥5 nodes with embeddings).</div>'; return; }
  const mxz=Math.max(1,...d.items.map(o=>+o.z||0)); const zbar=z=>{ const w=Math.max(0,Math.min(100,Math.round(100*(+z||0)/mxz))); return '<div class="wbsimbar"><span style="width:'+w+'%;background:#e8590c"></span></div>'; };
  el.innerHTML='<div class="wbmapnote" style="margin:0 0 10px">Nodes farthest from their cluster centre in embedding space (z-score; higher = more unusual). Click a row to open.</div>'
    +'<div class="wbtablewrap"><table class="wbtbl"><thead><tr><th>node</th><th>cluster</th><th>domain</th><th>z-score</th></tr></thead><tbody>'
    +d.items.map(o=>'<tr data-id="'+esc(o.id)+'"><td>'+esc(o.label)+'</td><td>'+esc(o.cluster)+'</td><td>'+esc(o.domain)+'</td><td class="num"><div class="wbsimwrap">'+zbar(o.z)+'<span>'+o.z+'</span></div></td></tr>').join('')+'</tbody></table></div>';
  el.querySelectorAll('tr[data-id]').forEach(r=>r.addEventListener('click',()=>wbOpenFromRow(r.getAttribute('data-id'))));
}
function wbRenderNeighbors(){
  const d=WB.data.neighbors, el=wbEl('wb-neighbors'); if(!d||!el) return;
  if(!d.available){ el.innerHTML='<div class="wbempty">Need 3–400 nodes with embeddings.</div>'; return; }
  const nodes=d.nodes||[]; el._sel = (el._sel && (d.neighbors||{})[el._sel]) ? el._sel : (nodes[0]&&nodes[0].id);
  el.innerHTML='<div class="wbfilterbar">Node: <select id="wbnbsel">'+nodes.map(n=>'<option value="'+esc(n.id)+'"'+(n.id===el._sel?' selected':'')+'>'+esc(clip(n.label,44))+'</option>').join('')+'</select> · '+d.k+' nearest in the set</div><div id="wbnblist"></div>';
  const s=wbEl('wbnbsel'); if(s) s.addEventListener('change',e=>{ el._sel=e.target.value; wbNbList(); });
  wbNbList();
}
function wbNbList(){
  const d=WB.data.neighbors, el=wbEl('wb-neighbors'), list=wbEl('wbnblist'); if(!d||!el||!list) return;
  const nb=(d.neighbors||{})[el._sel]||[];
  const bar=s=>{ const w=Math.max(0,Math.min(100,Math.round(s*100))); return '<div class="wbsimbar"><span style="width:'+w+'%"></span></div>'; };
  list.innerHTML='<div class="wbtablewrap"><table class="wbtbl"><thead><tr><th>neighbor</th><th>similarity</th></tr></thead><tbody>'
    +nb.map(x=>'<tr data-id="'+esc(x.id)+'"><td>'+esc(x.label)+'</td><td class="num"><div class="wbsimwrap">'+bar(x.sim)+'<span>'+x.sim+'</span></div></td></tr>').join('')+'</tbody></table></div>';
  list.querySelectorAll('tr[data-id]').forEach(r=>r.addEventListener('click',()=>wbOpenFromRow(r.getAttribute('data-id'))));
}
function wbRenderInsights(){
  const rep=wbEl('wbinsreport'); if(!rep) return;
  if(WB.insReport) rep.innerHTML=mdLite(WB.insReport);
  else if(!WB.insBusy) rep.innerHTML='<div class="wbempty">Generate an AI report that reads all '+WB.ids.length+' selected nodes — themes, agreements, conflicts, gaps, timeline and recommendations. (Uses the AI model of this install.)</div>';
}
async function wbInsights(){
  if(!canLLM()){ gateLLM(); return; }
  if(WB.insBusy) return; WB.insBusy=true;
  const focus=((wbEl('wbinsfocus')&&wbEl('wbinsfocus').value)||'').trim();
  const inclSrc=!!(wbEl('wbinssrcck')&&wbEl('wbinssrcck').checked);
  WB.insReport=''; const rep=wbEl('wbinsreport'), pipe=wbEl('wbinspipe'), go=wbEl('wbinsgo'), exp=wbEl('wbinsexport');
  if(exp) exp.style.display='none'; if(go){ go.disabled=true; go.textContent='Generating…'; }
  if(rep) rep.innerHTML='<div class="wbempty">Reading the nodes…</div>';
  let started=false;
  try{
    const res=await fetch(withToken('/brain/analyze/insights'), {method:'POST', headers:authHeaders(true), credentials:'same-origin', body:JSON.stringify({ids:WB.ids, focus:focus, include_sources:inclSrc})});
    if(!res.ok||!res.body){ if(rep) rep.innerHTML='<div class="wbempty">Could not start the report (HTTP '+res.status+').</div>'; throw new Error('http'); }
    const reader=res.body.getReader(), dec=new TextDecoder(); const NL=String.fromCharCode(10); let buf='';
    for(;;){ const rd=await reader.read(); if(rd.done) break; buf+=dec.decode(rd.value,{stream:true}); let i;
      while((i=buf.indexOf(NL+NL))>=0){ const chunk=buf.slice(0,i); buf=buf.slice(i+2);
        const dl=chunk.split(NL).find(l=>l.indexOf('data:')===0); if(!dl) continue;
        let d; try{ d=JSON.parse(dl.slice(5).trim()); }catch(e){ continue; }
        const t=d.type;
        if(t==='stage_start'){ if(pipe) pipe.textContent=d.label||d.key; }
        else if(t==='stage_progress'){ if(pipe) pipe.textContent='Summarised '+(d.done||0)+'/'+(d.total||0)+' batch(es)…'; }
        else if(t==='stage_done'){ if(d.key==='map'&&pipe) pipe.textContent='Synthesising the report…'; }
        else if(t==='token'){ if(!started){ started=true; if(rep) rep.innerHTML=''; } WB.insReport+=d.text; if(rep){ rep.innerHTML=mdLite(WB.insReport); rep.scrollTop=rep.scrollHeight; } }
        else if(t==='done'){ if(pipe) pipe.textContent='Report ready · '+(d.count||WB.ids.length)+' nodes analysed'; if(exp) exp.style.display=''; }
      }
    }
  }catch(e){ if(!started && rep && !rep.innerHTML) rep.innerHTML='<div class="wbempty">Report failed — try again.</div>'; }
  WB.insBusy=false; if(go){ go.disabled=false; go.textContent='✦ Regenerate'; }
  if(WB.insReport && typeof wbAutoSave==='function') wbAutoSave();   // the paid report is part of the saved state
}
function wbInsMd(){ if(!WB.insReport){ setStat('generate a report first'); return; }
  const NL=String.fromCharCode(10); let md=WB.insReport; const imgs=wbReportImages();
  if(imgs.length) md+=NL+NL+'## Charts'+NL+NL+imgs.map(im=>'!['+im.title+']('+im.url+')').join(NL+NL);
  const blob=new Blob([md],{type:'text/markdown'}); const url=URL.createObjectURL(blob);
  const a=document.createElement('a'); a.href=url; a.download='insights-'+WB.ids.length+'-nodes.md'; a.click(); setTimeout(()=>URL.revokeObjectURL(url),4000);
  setStat('downloaded report .md'+(imgs.length?(' (+'+imgs.length+' charts)'):'')); }
function wbInsCopy(){ if(!WB.insReport){ setStat('generate a report first'); return; }
  try{ navigator.clipboard.writeText(WB.insReport); setStat('report copied to clipboard'); }catch(e){ setStat('copy failed'); } }
function wbInsPrint(){ if(!WB.insReport){ setStat('generate a report first'); return; }
  const w=window.open('','_blank'); if(!w){ setStat('allow pop-ups to print/PDF'); return; }
  const imgs=wbReportImages();
  const imgHtml=imgs.length?('<h2>Charts</h2>'+imgs.map(im=>'<div style="margin:12px 0;break-inside:avoid"><div style="font-weight:600;font-size:13px;margin-bottom:4px">'+esc(im.title)+'</div><img src="'+im.url+'" style="max-width:100%;border:1px solid #e5e9f2;border-radius:8px"></div>').join('')):'';
  w.document.write('<html><head><title>Neura — Insights report</title><style>body{font:14px/1.62 -apple-system,system-ui,Segoe UI,sans-serif;max-width:760px;margin:42px auto;padding:0 22px;color:#1b2233}h2{font-size:17px;margin:20px 0 8px}ul{padding-left:20px}img{display:block}</style></head><body>'+mdLite(WB.insReport)+imgHtml+'</body></html>');
  w.document.close(); w.focus(); setTimeout(()=>{ try{w.print();}catch(e){} },400); }
function wbRenderSentiment(){
  const d=WB.data.sentiment, el=wbEl('wb-sentiment'); if(!d||!el) return;
  el.innerHTML='<div class="wbmapnote" style="margin:0 0 10px">Lexicon polarity per node. Colour the Embedding Map by “Sentiment” to see it spatially. <b>Click a bar</b> to see the referenced nodes.</div>'
    +'<div class="wbgrid"><div class="wbchart"><h5>Distribution</h5><div class="ec" id="wbsentdist"></div></div><div class="wbchart"><h5>Average polarity by cluster (−1…1)</h5><div class="ec" id="wbsentclu"></div></div></div><div id="wbsentrefs"></div>';
  ['wbsentdist','wbsentclu'].forEach(id=>{ if(WB.charts[id]){try{WB.charts[id].dispose();}catch(e){} delete WB.charts[id];} });
  const dist=d.dist||[], cd=wbChart('wbsentdist');
  if(cd){ cd.setOption({tooltip:{},grid:{left:8,right:14,top:10,bottom:24,containLabel:true},xAxis:{type:'category',data:dist.map(x=>x.name)},yAxis:{type:'value'},
    series:[{type:'bar',cursor:'pointer',data:dist.map((x,i)=>({value:x.count,itemStyle:{color:['#1f9d6b','#9aa3b5','#ef5350'][i]||'#3b6cf6'}}))}]});
    cd.off('click'); cd.on('click',p=>wbSentRefs(['positive','neutral','negative'][p.dataIndex])); }
  const bc=d.by_cluster||[], cc=wbChart('wbsentclu');
  if(cc){ cc.setOption({tooltip:{},grid:{left:8,right:14,top:10,bottom:50,containLabel:true},xAxis:{type:'category',data:bc.map(x=>clip(x.name,12)),axisLabel:{rotate:35,fontSize:10}},yAxis:{type:'value',min:-1,max:1},
    series:[{type:'bar',cursor:'pointer',data:bc.map(x=>({value:x.avg,itemStyle:{color:x.avg>=0?'#1f9d6b':'#ef5350'}}))}]});
    cc.off('click'); cc.on('click',p=>wbSentClusterRefs(bc[p.dataIndex]&&bc[p.dataIndex].name)); }
}
function wbSentRefs(bucket){ const refs=wbEl('wbsentrefs'); if(!refs||!bucket) return;
  const asn=(WB.data.sentiment&&WB.data.sentiment.assign)||[];
  const ids=asn.filter(a=>{ const v=a.p; return bucket==='positive'?v>0.05:bucket==='negative'?v<-0.05:(v>=-0.05&&v<=0.05); }).map(a=>a.id);
  wbRefPanel(refs, bucket+' sentiment', ids); }
function wbSentClusterRefs(name){ const refs=wbEl('wbsentrefs'); if(!refs||name==null) return;
  const ids=((WB.data.table&&WB.data.table.rows)||[]).filter(r=>(r.cluster||'—')===name).map(r=>r.id);
  wbRefPanel(refs, 'cluster “'+name+'”', ids); }
function wbRenderRadviz(){
  const d=WB.data.radviz; if(!d) return; const note='';
  if(!d.available){ const el=wbEl('wb-radviz'); return; }
  const c=wbChart('wbradvizchart'); if(!c) return;
  const groups={}; (d.points||[]).forEach(p=>{ (groups[p.cluster]=groups[p.cluster]||[]).push(p); });
  const series=Object.keys(groups).map(g=>({name:g,type:'scatter',symbolSize:8,itemStyle:{color:colorFor(g)},data:groups[g].map(p=>({value:[p.x,p.y],id:p.id,name:p.label}))}));
  series.push({name:'features',type:'scatter',symbol:'diamond',symbolSize:13,itemStyle:{color:'#11151f'},label:{show:true,position:'right',fontSize:11,formatter:o=>o.data.name},data:(d.anchors||[]).map(a=>({value:[a.x,a.y],name:a.name}))});
  c.setOption({legend:{type:'scroll',top:4,data:Object.keys(groups)},tooltip:{formatter:o=>esc((o.data&&o.data.name)||'')},grid:{left:10,right:10,top:34,bottom:10},
    xAxis:{scale:true,min:-1.15,max:1.15,axisLabel:{show:false},splitLine:{show:false}},yAxis:{scale:true,min:-1.15,max:1.15,axisLabel:{show:false},splitLine:{show:false}},series:series}, true);
  c.off('click'); c.on('click',p=>{ if(p.data&&p.data.id) wbOpenNode(p.data.id); });
}
function wbRenderMosaic(){
  const t=WB.data.table, el=wbEl('wb-mosaic'); if(!t||!el) return; const fields=['cluster','domain','origin','topic'].concat(Object.keys(WB.derived||{}));
  el._a=fields.indexOf(el._a)>=0?el._a:'cluster'; el._b=fields.indexOf(el._b)>=0?el._b:'domain';
  // warn when a split field has only one value → every bar is necessarily 100% one colour (not a bug)
  const distinct=f=>{ const s=new Set(); (t.rows||[]).forEach(r=>s.add((r[f]==null||r[f]==='')?'—':r[f])); return s.size; };
  const flat=(distinct(el._b)<=1)?('<div class="wbmapnote" style="margin:0 0 8px">“'+esc(el._b)+'” has a single value here, so every bar is 100% one colour — pick a field that varies (e.g. domain) to see real composition.</div>'):'';
  el.innerHTML='<div class="wbfilterbar">Split <select id="wbmosa">'+fields.map(f=>'<option'+(f===el._a?' selected':'')+'>'+f+'</option>').join('')+'</select> by <select id="wbmosb">'+fields.map(f=>'<option'+(f===el._b?' selected':'')+'>'+f+'</option>').join('')+'</select> · 100% stacked composition</div>'+flat+'<div id="wbmosaicchart"></div>';
  const a=wbEl('wbmosa'), b=wbEl('wbmosb'); if(a) a.onchange=e=>{ el._a=e.target.value; wbMosaicChart(); }; if(b) b.onchange=e=>{ el._b=e.target.value; wbRenderMosaic(); };
  wbMosaicChart();
}
function wbMosaicChart(){
  const t=WB.data.table, el=wbEl('wb-mosaic'); if(!t||!el) return; const rows=t.rows||[], a=el._a, b=el._b;
  const top=(f,n)=>{ const c={}; rows.forEach(r=>{ const v=(r[f]==null||r[f]==='')?'—':r[f]; c[v]=(c[v]||0)+1; }); return Object.keys(c).sort((x,y)=>c[y]-c[x]).slice(0,n); };
  const acat=top(a,12), bcat=top(b,8), cnt={};
  rows.forEach(r=>{ const x=(r[a]==null||r[a]==='')?'—':r[a], y=(r[b]==null||r[b]==='')?'—':r[b]; if(acat.indexOf(x)>=0&&bcat.indexOf(y)>=0){ const k=x+'|'+y; cnt[k]=(cnt[k]||0)+1; } });
  const tot={}; acat.forEach(x=>{ tot[x]=bcat.reduce((s,y)=>s+(cnt[x+'|'+y]||0),0)||1; });
  const series=bcat.map(y=>({name:y,type:'bar',stack:'t',emphasis:{focus:'series'},data:acat.map(x=>Math.round(100*(cnt[x+'|'+y]||0)/tot[x]))}));
  if(WB.charts['wbmosaicchart']){ try{WB.charts['wbmosaicchart'].dispose();}catch(e){} delete WB.charts['wbmosaicchart']; }
  const c=wbChart('wbmosaicchart'); if(!c) return;
  c.setOption({legend:{type:'scroll',top:4},tooltip:{trigger:'axis',axisPointer:{type:'shadow'}},grid:{left:8,right:14,top:34,bottom:74,containLabel:true},
    dataZoom:[{type:'inside',xAxisIndex:0,zoomOnMouseWheel:false}],
    xAxis:{type:'category',data:acat.map(s=>clip(s,12)),axisLabel:{rotate:35,fontSize:10}},yAxis:{type:'value',max:100,axisLabel:{formatter:'{value}%'}},series:series});
  // Informer on: hovering a bar segment analyses the nodes in that (split-category × colour) slice.
  wbInformerCellHook(c, p=>{ const xv=acat[p.dataIndex], yv=p.seriesName; if(xv==null||yv==null) return null;
    return {label:xv+' · '+yv+' ('+p.value+'%)', ids:wbCellIds(a, xv, b, yv)}; });
}
function wbRenderViolin(){
  const d=WB.data.violin, el=wbEl('wb-violin'); if(!d||!el) return;
  if(!d.available){ el.innerHTML='<div class="wbempty">Not enough data for violins.</div>'; return; }
  const feats=d.features||[]; el._feat=(el._feat&&feats.indexOf(el._feat)>=0)?el._feat:feats[0];
  el.innerHTML='<div class="wbfilterbar">Feature: <select id="wbviofeat">'+feats.map(f=>'<option'+(f===el._feat?' selected':'')+'>'+esc(f)+'</option>').join('')+'</select> · smoothed density (KDE) per cluster · taller = more nodes at that value</div><div id="wbviochart"></div>';
  const sel=wbEl('wbviofeat'); if(sel) sel.onchange=()=>{ el._feat=sel.value; wbVioChart(); };
  wbVioChart();
}
function wbVioChart(){
  const d=WB.data.violin, el=wbEl('wb-violin'); if(!d||!el) return;
  const feat=el._feat||(d.features||[])[0]; const series=((d.data||{})[feat])||[];
  if(WB.charts['wbviochart']){ try{WB.charts['wbviochart'].dispose();}catch(e){} delete WB.charts['wbviochart']; }
  const c=wbChart('wbviochart'); if(!c) return;
  const ss=series.map(s=>({name:clip(s.cluster||'—',18),type:'line',smooth:true,symbol:'none',
    areaStyle:{opacity:.16,color:colorFor(s.cluster||'—')},lineStyle:{width:2,color:colorFor(s.cluster||'—')},
    data:(s.x||[]).map((x,j)=>[x,(s.y||[])[j]])}));
  c.setOption({tooltip:{trigger:'axis'},legend:{type:'scroll',top:0},grid:{left:8,right:14,top:34,bottom:30,containLabel:true},
    xAxis:{type:'value',name:feat,nameLocation:'middle',nameGap:24}, yAxis:{type:'value',name:'density',axisLabel:{show:false}}, series:ss},true);
}
function wbRenderFeatrank(){
  const d=WB.data.feature_rank, note=wbEl('wbfrnote'); if(!d) return;
  if(note) note.textContent = d.available ? ('Ranked by one-way ANOVA F vs '+(d.grouped_by||'cluster')+' — taller = the feature that most separates the groups.') : 'Not enough data.';
  if(!d.available) return;
  const c=wbChart('wbfrchart'); if(!c) return; const items=(d.items||[]).slice().reverse();
  c.setOption({grid:{left:8,right:30,top:10,bottom:26,containLabel:true}, tooltip:{trigger:'axis',axisPointer:{type:'shadow'}},
    xAxis:{type:'value',name:'F'}, yAxis:{type:'category',data:items.map(x=>x.feature),axisLabel:{fontSize:11}},
    series:[{type:'bar',data:items.map(x=>x.f),itemStyle:{color:'#2b8a3e',borderRadius:[0,4,4,0]},label:{show:true,position:'right',fontSize:10,formatter:o=>o.value}}]},true);
}
function wbRenderSom(){
  const d=WB.data.som, note=wbEl('wbsomnote'); if(!d) return;
  if(note) note.textContent = d.available ? (d.g+'×'+d.g+' map · each cell is a neuron, the number is how many nodes landed there; neighbouring cells hold similar nodes.') : 'Need ≥6 nodes with embeddings.';
  if(!d.available) return;
  const c=wbChart('wbsomchart'); if(!c) return; const g=d.g; const data=[]; let mx=1; const tip={};
  (d.cells||[]).forEach(cell=>{ data.push([cell.gy,cell.gx,cell.count]); if(cell.count>mx)mx=cell.count; tip[cell.gx+'|'+cell.gy]=cell.labels||[]; });
  c.setOption({tooltip:{position:'top',formatter:o=>{ const ls=tip[o.value[1]+'|'+o.value[0]]||[]; return o.value[2]+' node'+(o.value[2]===1?'':'s')+(ls.length?'<br>'+ls.map(esc).join('<br>'):''); }},
    grid:{left:10,right:14,top:10,bottom:40,containLabel:true},
    xAxis:{type:'category',data:Array.from({length:g},(_,i)=>i),axisLabel:{show:false},splitArea:{show:true}},
    yAxis:{type:'category',data:Array.from({length:g},(_,i)=>i),axisLabel:{show:false},splitArea:{show:true}},
    visualMap:{min:0,max:mx,calculable:true,orient:'horizontal',left:'center',bottom:4,text:['busier','empty'],textStyle:{fontSize:10},inRange:{color:['#f4f6fb','#9bb0f0','#3b6cf6','#7a4dff']}},
    series:[{type:'heatmap',data:data,label:{show:true,fontSize:11,color:'#11151f',formatter:o=>o.value[2]||''},itemStyle:{borderColor:'#fff',borderWidth:2}}]},true);
}
function wbRenderCorresp(){
  const d=WB.data.correspondence; if(!d||!d.available) return;
  const c=wbChart('wbcachart'); if(!c) return;
  const rows=(d.rows||[]).map(p=>({value:[p.x,p.y],name:p.name})), cols=(d.cols||[]).map(p=>({value:[p.x,p.y],name:p.name}));
  c.setOption({legend:{top:4,data:['domains','clusters']},tooltip:{formatter:o=>esc((o.data&&o.data.name)||'')},grid:{left:12,right:14,top:34,bottom:12},
    xAxis:{scale:true,axisLabel:{show:false},splitLine:{lineStyle:{color:'#eef1f7'}}},yAxis:{scale:true,axisLabel:{show:false},splitLine:{lineStyle:{color:'#eef1f7'}}},
    series:[{name:'domains',type:'scatter',symbol:'circle',symbolSize:11,itemStyle:{color:'#3b6cf6'},label:{show:true,position:'right',fontSize:10,formatter:o=>clip(o.data.name,16)},data:rows},
            {name:'clusters',type:'scatter',symbol:'diamond',symbolSize:14,itemStyle:{color:'#e8590c'},label:{show:true,position:'right',fontSize:10,formatter:o=>clip(o.data.name,16)},data:cols}]},true);
}
function wbRenderConcord(){
  const t=WB.data.table, el=wbEl('wb-concord'); if(!t||!el) return; el._term=el._term||'';
  el.innerHTML='<div class="wbfilterbar">Term: <input id="wbcoterm" value="'+esc(el._term)+'" placeholder="type a word or phrase…" style="width:200px;padding:5px 10px;border:1px solid var(--line);border-radius:8px"> <button id="wbcogo" class="nbtn">Find</button> <span id="wbcocount" class="muted"></span></div><div id="wbcolist"></div>';
  const go=()=>{ const inp=wbEl('wbcoterm'); el._term=(inp&&inp.value||'').trim(); wbConcordList(); };
  const b=wbEl('wbcogo'); if(b) b.onclick=go; const inp=wbEl('wbcoterm'); if(inp) inp.addEventListener('keydown',e=>{ if(e.key==='Enter'){ e.preventDefault(); go(); } });
  wbConcordList();
}
function wbConcordList(){
  const t=WB.data.table, el=wbEl('wb-concord'), list=wbEl('wbcolist'), cc=wbEl('wbcocount'); if(!t||!el||!list) return;
  const term=(el._term||'').toLowerCase();
  if(!term){ list.innerHTML='<div class="wbempty">Type a term to see it in context across the selected nodes.</div>'; if(cc) cc.textContent=''; return; }
  const rows=t.rows||[]; const hits=[]; const W=46;
  rows.forEach(r=>{ const txt=(r.content_full||r.content||''); const low=txt.toLowerCase(); let from=0,idx;
    while((idx=low.indexOf(term,from))>=0 && hits.length<400){ const s=Math.max(0,idx-W), e=Math.min(txt.length,idx+term.length+W);
      hits.push({id:r.id,label:r.label,left:txt.slice(s,idx),mid:txt.slice(idx,idx+term.length),right:txt.slice(idx+term.length,e)}); from=idx+term.length; } });
  if(cc) cc.textContent=hits.length+' occurrence'+(hits.length===1?'':'s')+' in '+(new Set(hits.map(h=>h.id)).size)+' nodes';
  if(!hits.length){ list.innerHTML='<div class="wbempty">No occurrences of “'+esc(el._term)+'”.</div>'; return; }
  list.innerHTML='<div class="wbtablewrap"><table class="wbtbl"><thead><tr><th>node</th><th>context</th></tr></thead><tbody>'
    +hits.map(h=>'<tr data-id="'+esc(h.id)+'"><td>'+esc(clip(h.label,28))+'</td><td style="white-space:normal">…'+esc(h.left)+'<mark>'+esc(h.mid)+'</mark>'+esc(h.right)+'…</td></tr>').join('')+'</tbody></table></div>';
  list.querySelectorAll('tr[data-id]').forEach(r=>r.addEventListener('click',()=>wbOpenFromRow(r.getAttribute('data-id'))));
}
function wbRenderSieve(){
  const t=WB.data.table, el=wbEl('wb-sieve'); if(!t||!el) return; const fields=['cluster','domain','origin','topic'];
  el._a=fields.indexOf(el._a)>=0?el._a:'cluster'; el._b=fields.indexOf(el._b)>=0?el._b:'domain';
  el.innerHTML='<div class="wbfilterbar">Rows <select id="wbsva">'+fields.map(f=>'<option'+(f===el._a?' selected':'')+'>'+f+'</option>').join('')+'</select> × Cols <select id="wbsvb">'+fields.map(f=>'<option'+(f===el._b?' selected':'')+'>'+f+'</option>').join('')+'</select> · observed vs expected under independence</div><div id="wbsievechart"></div>';
  const a=wbEl('wbsva'),b=wbEl('wbsvb'); if(a) a.onchange=e=>{ el._a=e.target.value; wbSieveChart(); }; if(b) b.onchange=e=>{ el._b=e.target.value; wbSieveChart(); };
  wbSieveChart();
}
function wbSieveChart(){
  const t=WB.data.table, el=wbEl('wb-sieve'); if(!t||!el) return; const rows=t.rows||[], a=el._a, b=el._b;
  const top=(f,n)=>{ const c={}; rows.forEach(r=>{ const v=(r[f]==null||r[f]==='')?'—':r[f]; c[v]=(c[v]||0)+1; }); return Object.keys(c).sort((x,y)=>c[y]-c[x]).slice(0,n); };
  const acat=top(a,12), bcat=top(b,12), N=rows.length||1; const ai={},bi={}; acat.forEach((v,i)=>ai[v]=i); bcat.forEach((v,i)=>bi[v]=i);
  const obs={}, ra={}, rb={};
  rows.forEach(r=>{ const x=(r[a]==null||r[a]==='')?'—':r[a], y=(r[b]==null||r[b]==='')?'—':r[b]; if(x in ai && y in bi){ obs[ai[x]+'|'+bi[y]]=(obs[ai[x]+'|'+bi[y]]||0)+1; ra[x]=(ra[x]||0)+1; rb[y]=(rb[y]||0)+1; } });
  const data=[]; let mxd=0.5;
  acat.forEach((x,i)=>bcat.forEach((y,j)=>{ const o=obs[i+'|'+j]||0, e=((ra[x]||0)*(rb[y]||0))/N; const dev=(o-e)/Math.sqrt(e||1);
    data.push([j,i,Math.round(dev*100)/100,o,Math.round(e*10)/10]); if(Math.abs(dev)>mxd) mxd=Math.abs(dev); }));
  if(WB.charts['wbsievechart']){ try{WB.charts['wbsievechart'].dispose();}catch(e){} delete WB.charts['wbsievechart']; }
  const c=wbChart('wbsievechart'); if(!c) return;
  c.setOption({tooltip:{position:'top',formatter:o=>esc(acat[o.value[1]]+' × '+bcat[o.value[0]])+'<br>observed '+o.value[3]+' · expected '+o.value[4]+'<br>residual '+o.value[2]},
    grid:{left:8,right:14,top:10,bottom:84,containLabel:true},
    dataZoom:[{type:'inside',xAxisIndex:0,zoomOnMouseWheel:false},{type:'inside',yAxisIndex:0,zoomOnMouseWheel:false}],
    xAxis:{type:'category',data:bcat.map(s=>clip(s,12)),axisLabel:{rotate:40,fontSize:10}},
    yAxis:{type:'category',data:acat.map(s=>clip(s,16)),axisLabel:{fontSize:10}},
    visualMap:{min:-mxd,max:mxd,calculable:true,orient:'horizontal',left:'center',bottom:6,text:['more than expected','less than expected'],textStyle:{fontSize:10},inRange:{color:['#ef5350','#f7f7f7','#3b6cf6']}},
    series:[{type:'heatmap',data:data,label:{show:data.length<=140,fontSize:9,formatter:o=>o.value[3]}}]},true);
  // Informer on: hovering a cell analyses the nodes behind it (with the observed-vs-expected framing).
  wbInformerCellHook(c, p=>{ const rv=acat[p.value[1]], cv=bcat[p.value[0]]; if(rv==null||cv==null) return null;
    return {label:rv+' × '+cv+' — '+p.value[3]+' obs vs '+p.value[4]+' exp', ids:wbCellIds(a, rv, b, cv)}; });
}
function wbRenderVenn(){
  const t=WB.data.table, el=wbEl('wb-venn'); if(!t||!el) return; const fields=['entities','cluster','domain','topic'];
  el._field=fields.indexOf(el._field)>=0?el._field:'entities';
  const rows=t.rows||[];
  const setsOf=r=>{ if(el._field==='entities'){ return (r.entities||'').split(',').map(s=>s.trim()).filter(Boolean); } const v=(r[el._field]==null||r[el._field]==='')?'':r[el._field]; return v?[String(v)]:[]; };
  const freq={}; rows.forEach(r=>setsOf(r).forEach(v=>freq[v]=(freq[v]||0)+1));
  const top=Object.keys(freq).sort((x,y)=>freq[y]-freq[x]).slice(0,3);
  const head='<div class="wbfilterbar">Compare top values of <select id="wbvenf">'+fields.map(f=>'<option'+(f===el._field?' selected':'')+'>'+f+'</option>').join('')+'</select>'+(el._field==='entities'?' (multi-valued → real overlaps)':' (single-valued → groups are mutually exclusive)')+'</div>';
  if(top.length<2){ el.innerHTML=head+'<div class="wbempty">Need at least 2 distinct values of “'+esc(el._field)+'” in the selection.</div>'; const s0=wbEl('wbvenf'); if(s0) s0.onchange=e=>{ el._field=e.target.value; wbRenderVenn(); }; return; }
  const M={}; top.forEach(v=>M[v]=new Set()); rows.forEach(r=>{ const vs=new Set(setsOf(r)); top.forEach(v=>{ if(vs.has(v)) M[v].add(r.id); }); });
  const inter=(...sets)=>{ if(!sets.length) return []; let s=[...sets[0]]; for(let i=1;i<sets.length;i++) s=s.filter(x=>sets[i].has(x)); return s; };
  const only=(keep,drop)=>{ let s=[...keep[0]]; for(let i=1;i<keep.length;i++) s=s.filter(x=>keep[i].has(x)); drop.forEach(d=>{ s=s.filter(x=>!d.has(x)); }); return s; };
  const A=M[top[0]],B=M[top[1]],C=top[2]?M[top[2]]:null; const pal=['#4f6bed','#1f9e79','#c26a1c'];
  // Region id-sets kept for the Informer: hover/tap a COUNT on the diagram → analyse that region's nodes.
  const regions={}; let svg='';
  const lab=(x,y,txt,col)=>'<text x="'+x+'" y="'+y+'" text-anchor="middle" font-size="14" font-weight="700" fill="'+col+'">'+txt+'</text>';
  const rlab=(x,y,arr,rname)=>{ regions[rname]=arr;
    return '<text x="'+x+'" y="'+y+'" text-anchor="middle" font-size="14" font-weight="700" fill="#11151f" data-vr="'+esc(rname)+'" style="cursor:pointer">'+arr.length+'</text>'; };
  if(!C){
    svg='<svg viewBox="0 0 460 300" width="100%" height="300">'
      +'<circle cx="185" cy="150" r="100" fill="'+pal[0]+'" fill-opacity=".28" stroke="'+pal[0]+'"/>'
      +'<circle cx="275" cy="150" r="100" fill="'+pal[1]+'" fill-opacity=".28" stroke="'+pal[1]+'"/>'
      +rlab(120,155,only([A],[B]),'only '+top[0])+rlab(340,155,only([B],[A]),'only '+top[1])+rlab(230,155,inter(A,B),top[0]+' ∩ '+top[1])
      +lab(120,60,esc(clip(top[0],18)),pal[0])+lab(340,60,esc(clip(top[1],18)),pal[1])+'</svg>';
  } else {
    svg='<svg viewBox="0 0 460 360" width="100%" height="340">'
      +'<circle cx="180" cy="140" r="105" fill="'+pal[0]+'" fill-opacity=".25" stroke="'+pal[0]+'"/>'
      +'<circle cx="280" cy="140" r="105" fill="'+pal[1]+'" fill-opacity=".25" stroke="'+pal[1]+'"/>'
      +'<circle cx="230" cy="225" r="105" fill="'+pal[2]+'" fill-opacity=".25" stroke="'+pal[2]+'"/>'
      +rlab(120,120,only([A],[B,C]),'only '+top[0])+rlab(340,120,only([B],[A,C]),'only '+top[1])+rlab(230,300,only([C],[A,B]),'only '+top[2])
      +rlab(230,110,inter(A,B).filter(x=>!C.has(x)),top[0]+' ∩ '+top[1])
      +rlab(160,210,inter(A,C).filter(x=>!B.has(x)),top[0]+' ∩ '+top[2])
      +rlab(300,210,inter(B,C).filter(x=>!A.has(x)),top[1]+' ∩ '+top[2])
      +rlab(230,180,inter(A,B,C),'all three')
      +lab(110,40,esc(clip(top[0],16)),pal[0])+lab(350,40,esc(clip(top[1],16)),pal[1])+lab(230,345,esc(clip(top[2],16)),pal[2])+'</svg>';
  }
  el.innerHTML=head+'<div style="text-align:center">'+svg+'</div>';
  // Informer: hover (desktop) or tap (mobile) a region count → explain/analyse/evaluate those nodes.
  el.querySelectorAll('text[data-vr]').forEach(tx=>{ const go=()=>{ const rn=tx.getAttribute('data-vr'), ids=regions[rn]||[];
      if(ids.length) wbInformerSelection(ids, rn+' — '+ids.length+' nodes'); };
    tx.addEventListener('mouseenter', go); tx.addEventListener('click', go); });
  const s=wbEl('wbvenf'); if(s) s.onchange=e=>{ el._field=e.target.value; wbRenderVenn(); };
}
// ===================== Statistics & Inference panes =====================
// Recompute-only widgets (except forecast, which streams): each renders variable PICKERS straight from
// the payload's `columns` manifest, then POSTs /brain/analyze/widget on change. Scalar stats reuse the
// .wbcard tiles; every pane shows the payload's own honest `interp` line. LLM Interpret/Adjuster/Informer
// plug in through the same WB_INTERP_KEY / WB_ADJUST wiring as every other widget.
WB.infer=WB.infer||{};
function wbStar(p){ if(p==null) return ''; if(p<0.001) return '***'; if(p<0.01) return '**'; if(p<0.05) return '*'; return ''; }
function wbCardHtml(v,k){ return '<div class="wbcard"><div class="v">'+v+'</div><div class="k">'+esc(k)+'</div></div>'; }
function wbFresh(id){ if(WB.charts[id]){ try{WB.charts[id].dispose();}catch(e){} delete WB.charts[id]; } return wbChart(id); }
function wbOpt(list, sel){ return (list||[]).map(function(o){ return '<option value="'+esc(o)+'"'+(String(o)===String(sel)?' selected':'')+'>'+esc(o)+'</option>'; }).join(''); }
function wbNum(x, d){ if(x==null||x!==x) return '—'; var n=+x; var a=Math.abs(n); if(a!==0 && (a>=100000||a<0.001)) return n.toExponential(2); return n.toFixed(d==null?3:d); }
function wbPfmt(p){ if(p==null) return '—'; return p<0.001?'<0.001':(+p).toFixed(3); }
function wbSyncInfer(key,d,fields){ var o=WB.infer[key]||{}; fields.forEach(function(f){ if(d[f]!==undefined) o[f]=d[f]; }); WB.infer[key]=o; }
function wbInferRun(key, patch){
  var params=Object.assign({}, WB.infer[key]||{}, patch||{}); WB.infer[key]=params;
  var st=document.querySelector('#wb-'+key+' .wbinfstatus'); if(st) st.textContent='computing…';
  return fetch(withToken('/brain/analyze/widget'),{method:'POST',headers:authHeaders(true),credentials:'same-origin',
      body:JSON.stringify(Object.assign(wbTarget(), {key:key, params:params}))})
    .then(function(r){ return r.json(); })
    .then(function(d){ if(d&&d.payload){ WB.data[key]=d.payload; WB.adjust=WB.adjust||{}; WB.adjust[key]=params; if(typeof wbAutoSave==='function') wbAutoSave(); } if(WB.tab===key) wbRender(key); })
    .catch(function(){ if(WB.tab===key) wbRender(key); });
}
// First open of a recompute-only tab has no data yet → kick off a default compute once, guarded.
function wbInferEnsure(key){ if(WB.data[key]) return false; if(WB['_ld_'+key]) return true; WB['_ld_'+key]=1;
  wbInferRun(key,{}).then(function(){ WB['_ld_'+key]=0; }); return true; }
function wbLoadingHtml(){ return '<div class="wbinf"><div class="wbinfstatus">computing…</div></div>'; }

function wbRenderForecast(){
  var host=wbEl('wb-forecast'); if(!host) return;
  if(wbInferEnsure('forecast')){ host.innerHTML=wbLoadingHtml(); return; }
  var d=WB.data.forecast||{}; wbSyncInfer('forecast',d,['series','agg','method','time_field','horizon','date_mode']);
  var cols=(d.columns&&d.columns.numeric)||[]; var seriesOpts=['timeline'].concat(cols);
  // Date-axis honesty: publish-date-only (default, undated excluded+counted) vs first-seen fallback.
  var axisVal=(d.time_field==='created_at')?'created':(d.date_mode==='any'?'any':'content');
  var axisSel=(WB.mode!=='tabular')?('<label>Dates <select id="fcAxis">'
    +'<option value="content"'+(axisVal==='content'?' selected':'')+'>Published only</option>'
    +'<option value="any"'+(axisVal==='any'?' selected':'')+'>Published + first-seen</option>'
    +'<option value="created"'+(axisVal==='created'?' selected':'')+'>First seen</option>'
    +'</select></label>'):'';
  var undBadge=(d.n_undated>0&&WB.mode!=='tabular')?('<span class="wbinfstatus" style="color:#b25b00">'+d.n_undated+' undated'
    +((d.date_mode==='content_only'&&d.time_field==='content_date')?' excluded':'')+'</span>'
    +(canLLM()?('<button id="fcRecover" class="wbchip" title="AI reads each undated document and extracts its real publication date when one exists — never guessed; recovered dates are saved so every future analysis improves">✦ Recover dates</button>'):'')):'';
  var html='<div class="wbinf"><div class="wbinfctl">'
    +'<label>Series <select id="fcSeries">'+wbOpt(seriesOpts, d.series||'timeline')+'</select></label>'
    +axisSel
    +'<label>Method <select id="fcMethod">'+wbOpt(['holt','theil_sen'], d.method||'holt')+'</select></label>'
    +'<label>Horizon <input id="fcHorizon" type="number" min="1" max="24" value="'+(d.horizon||3)+'" style="width:56px"></label>'
    +undBadge
    +'<span class="wbinfstatus" id="fcStatus"></span></div>';
  if(!d.available){ host.innerHTML=html+'<div class="wbempty">'+esc(d.reason||'Not enough dated documents to forecast.')+'</div></div>'; wbFcBind(); return; }
  var tr=d.trend||{};
  html+='<div class="wbcards">'+wbCardHtml(tr.direction||'—','trend')
    +wbCardHtml(wbNum(tr.slope,2)+'/'+(d.granularity||'period'),'slope')
    +wbCardHtml(tr.significant?'yes':'no','significant')+wbCardHtml(d.n_points||0,'periods')+'</div>';
  html+='<div id="fcChart" class="wbinfchart"></div><div class="wbinfinterp">'+esc(d.interp||'')+'</div></div>';
  host.innerHTML=html; wbFcBind();
  var hist=d.history||[], fc=d.forecast||[]; var nH=hist.length;
  var cats=hist.map(function(h){return h.period;}).concat(fc.map(function(f){return f.period;}));
  var histV=hist.map(function(h){return h.value;});
  var lo=[], band=[], fcLine=[];
  for(var i=0;i<cats.length;i++){ lo.push(null); band.push(null); fcLine.push(null); }
  if(nH>0) fcLine[nH-1]=histV[nH-1];
  fc.forEach(function(f,idx){ lo[nH+idx]=f.lo; band[nH+idx]=(f.hi!=null&&f.lo!=null)?(f.hi-f.lo):null; fcLine[nH+idx]=f.value; });
  var c=wbFresh('fcChart'); if(!c) return;
  c.setOption({grid:{left:10,right:16,top:12,bottom:40,containLabel:true}, tooltip:{trigger:'axis'},
    xAxis:{type:'category', data:cats, axisLabel:{fontSize:10}}, yAxis:{type:'value'},
    series:[
      {name:'lo', type:'line', data:lo, lineStyle:{opacity:0}, stack:'ci', symbol:'none', silent:true},
      {name:'band', type:'line', data:band, lineStyle:{opacity:0}, areaStyle:{color:'rgba(122,77,255,0.15)'}, stack:'ci', symbol:'none', silent:true},
      {name:'history', type:'line', data:histV.concat(fc.map(function(){return null;})), itemStyle:{color:'#3b6cf6'}, lineStyle:{width:2}, symbolSize:5},
      {name:'forecast', type:'line', data:fcLine, itemStyle:{color:'#7a4dff'}, lineStyle:{type:'dashed',width:2}, symbolSize:5}
    ]},true);
}
function wbFcBind(){ var s=wbEl('fcSeries'), m=wbEl('fcMethod'), h=wbEl('fcHorizon');
  var ax=wbEl('fcAxis'); if(ax) ax.onchange=function(){
    var v=ax.value, patch=(v==='created')?{time_field:'created_at',date_mode:'any'}
      :(v==='any')?{time_field:'content_date',date_mode:'any'}:{time_field:'content_date',date_mode:'content_only'};
    wbInferRun('forecast',patch); };
  var rc=wbEl('fcRecover'); if(rc) rc.onclick=function(){ wbRecoverDates(rc); };
  if(s) s.onchange=function(){ wbInferRun('forecast',{series:s.value, agg:(s.value==='timeline'?'count':'mean')}); };
  if(m) m.onchange=function(){ wbInferRun('forecast',{method:m.value}); };
  if(h) h.onchange=function(){ wbInferRun('forecast',{horizon:Math.max(1,Math.min(24,parseInt(h.value)||3))}); }; }

function wbRenderRegression(){
  var host=wbEl('wb-regression'); if(!host) return;
  if(wbInferEnsure('regression')){ host.innerHTML=wbLoadingHtml(); return; }
  var d=WB.data.regression||{}; wbSyncInfer('regression',d,['method','outcome','predictors']);
  var cols=d.columns||{numeric:[],categorical:[]};
  var outcomeOpts=(cols.numeric||[]).concat(cols.categorical||[]);
  var chosen=d.predictors||[];
  var allPreds=(cols.numeric||[]).concat(cols.categorical||[]).filter(function(x){return x!==d.outcome;});
  var html='<div class="wbinf"><div class="wbinfctl">'
    +'<label>Model <select id="rgMethod">'+wbOpt(['ols','logistic'], d.method||'ols')+'</select></label>'
    +'<label>Outcome <select id="rgOutcome">'+wbOpt(outcomeOpts, d.outcome)+'</select></label>'
    +'<span class="wbinfstatus"></span></div>'
    +'<div class="wbchips">Predictors: '+allPreds.map(function(x){ var on=chosen.indexOf(x)>=0; return '<button class="wbchip'+(on?' on':'')+'" data-pred="'+esc(x)+'">'+esc(x)+'</button>'; }).join('')+'</div>';
  if(!d.available){ host.innerHTML=html+'<div class="wbempty">'+esc(d.reason||'Choose an outcome and at least one predictor.')+'</div></div>'; wbRgBind(); return; }
  var fit=d.fit||{};
  var tiles=(d.kind==='ols')
    ? wbCardHtml(wbNum(fit.r2,3),'R²')+wbCardHtml(wbNum(fit.adj_r2,3),'adj R²')+wbCardHtml(wbPfmt(fit.f_p),'model p')+wbCardHtml(d.n,'n')
    : wbCardHtml(wbNum(fit.accuracy,3),'accuracy')+wbCardHtml(wbNum(fit.auc,3),'AUC')+wbCardHtml(wbNum(fit.mcfadden_r2,3),'pseudo R²')+wbCardHtml(d.n,'n');
  html+='<div class="wbcards">'+tiles+'</div><div id="rgForest" class="wbinfchart"></div>';
  html+='<table class="wbinftab"><thead><tr><th>term</th><th>coef</th><th>95% CI</th><th>'+(d.kind==='ols'?'t':'z')+'</th><th>p</th></tr></thead><tbody>';
  (d.coefficients||[]).forEach(function(c){ html+='<tr><td>'+esc(c.name)+'</td><td>'+wbNum(c.coef,3)+'</td><td>['+wbNum(c.ci_lo,2)+', '+wbNum(c.ci_hi,2)+']</td><td>'+wbNum(c.stat,2)+'</td><td>'+wbPfmt(c.p)+' '+wbStar(c.p)+'</td></tr>'; });
  html+='</tbody></table>';
  var warn=(d.diagnostics&&d.diagnostics.warnings)||[];
  if(warn.length) html+='<div class="wbwarn">⚠ '+warn.map(esc).join(' · ')+'</div>';
  html+='<div class="wbinfinterp">'+esc(d.interp||'')+'</div></div>';
  host.innerHTML=html; wbRgBind();
  var coefs=(d.coefficients||[]).filter(function(c){return c.name!=='intercept';});
  var c=wbFresh('rgForest'); if(!c) return;
  c.setOption({grid:{left:130,right:24,top:8,bottom:28,containLabel:true},
    tooltip:{trigger:'item',formatter:function(o){var k=coefs[o.dataIndex]||{};return esc(k.name)+'<br>β='+wbNum(k.coef,3)+'<br>CI ['+wbNum(k.ci_lo,3)+', '+wbNum(k.ci_hi,3)+']<br>p='+wbPfmt(k.p);}},
    xAxis:{type:'value',name:'effect',splitLine:{lineStyle:{color:'#eef1f7'}}},
    yAxis:{type:'category',data:coefs.map(function(c){return c.name;}),inverse:true,axisLabel:{fontSize:11,width:120,overflow:'truncate'}},
    series:[{type:'custom', renderItem:function(params,api){ var i=api.value(0); var k=coefs[i]||{};
        var pLo=api.coord([k.ci_lo,i]), pHi=api.coord([k.ci_hi,i]), pC=api.coord([k.coef,i]);
        var real=(k.ci_lo>0||k.ci_hi<0); var col=real?'#4f6bed':'#9aa3b5';
        return {type:'group',children:[
          {type:'line',shape:{x1:pLo[0],y1:pLo[1],x2:pHi[0],y2:pHi[1]},style:{stroke:col,lineWidth:2}},
          {type:'circle',shape:{cx:pC[0],cy:pC[1],r:4},style:{fill:col}}]}; },
      data:coefs.map(function(_,i){return [i];}),
      markLine:{silent:true,symbol:'none',data:[{xAxis:0}],lineStyle:{color:'#d0455b',type:'dashed'}}}]},true);
}
function wbRgBind(){ var m=wbEl('rgMethod'), o=wbEl('rgOutcome');
  if(m) m.onchange=function(){ wbInferRun('regression',{method:m.value}); };
  if(o) o.onchange=function(){ wbInferRun('regression',{outcome:o.value}); };
  document.querySelectorAll('#wb-regression .wbchip').forEach(function(b){ b.onclick=function(){
    var cur=((WB.infer.regression&&WB.infer.regression.predictors)||[]).slice();
    var v=b.getAttribute('data-pred'), i=cur.indexOf(v); if(i>=0) cur.splice(i,1); else cur.push(v);
    wbInferRun('regression',{predictors:cur}); }; }); }

function wbRenderSignif(){
  var host=wbEl('wb-signif'); if(!host) return;
  if(wbInferEnsure('signif')){ host.innerHTML=wbLoadingHtml(); return; }
  var d=WB.data.signif||{}; wbSyncInfer('signif',d,['test','outcome','group_by','row_field','col_field','x','y']);
  var cols=d.columns||{numeric:[],categorical:[]}; var test=d.test||'anova';
  var html='<div class="wbinf"><div class="wbinfctl"><label>Test <select id="sgTest">'+wbOpt(['anova','ttest','chisq','corr'], test)+'</select></label>';
  if(test==='ttest'||test==='anova'){ html+='<label>Value <select id="sgOutcome">'+wbOpt(cols.numeric, d.outcome)+'</select></label>'
      +'<label>Group by <select id="sgGroup">'+wbOpt(cols.categorical, d.group_by)+'</select></label>'; }
  else if(test==='chisq'){ html+='<label>Rows <select id="sgRow">'+wbOpt(cols.categorical, d.row_field)+'</select></label>'
      +'<label>Cols <select id="sgCol">'+wbOpt(cols.categorical, d.col_field)+'</select></label>'; }
  else { html+='<label>X <select id="sgX">'+wbOpt(cols.numeric, d.x)+'</select></label>'
      +'<label>Y <select id="sgY">'+wbOpt(cols.numeric, d.y)+'</select></label>'; }
  html+='<span class="wbinfstatus"></span></div>';
  if(!d.available){ host.innerHTML=html+'<div class="wbempty">'+esc(d.reason||'Not enough data for this test.')+'</div></div>'; wbSgBind(); return; }
  var r=d.result||{}, eff=d.effect||{};
  var stat=(test==='chisq')?('χ²='+wbNum(r.chi2,2)):(test==='corr')?('r='+wbNum(r.r,3)):(test==='ttest')?('t='+wbNum(r.t,2)):('F='+wbNum(r.f,2));
  html+='<div class="wbcards">'+wbCardHtml(stat,'statistic')+wbCardHtml(wbPfmt(r.p)+' '+wbStar(r.p),'p-value')+wbCardHtml(wbNum(eff.value,3),eff.name||'effect')+wbCardHtml(eff.magnitude||'—','magnitude')+'</div>';
  html+='<div id="sgChart" class="wbinfchart"></div><div class="wbinfinterp">'+esc(d.interp||'')+'</div></div>';
  host.innerHTML=html; wbSgBind();
  var ch=d.chart||{}; var c=wbFresh('sgChart'); if(!c) return;
  if(ch.kind==='group_means'){ var s=ch.series||[];
    c.setOption({grid:{left:10,right:16,top:14,bottom:46,containLabel:true},tooltip:{trigger:'axis'},
      xAxis:{type:'category',data:s.map(function(x){return x.name;}),axisLabel:{fontSize:10,interval:0,rotate:s.length>5?30:0}},
      yAxis:{type:'value',name:d.outcome||''},
      series:[{type:'bar',data:s.map(function(x){return x.mean;}),itemStyle:{color:'#3b6cf6',borderRadius:[4,4,0,0]},label:{show:true,position:'top',fontSize:10,formatter:function(o){return wbNum(o.value,2);}}}]},true);
  } else if(ch.kind==='contingency'){ var rows=ch.rows||[], colsL=ch.cols||[], resm=ch.residuals||[]; var data=[]; var mx=1;
    for(var i=0;i<rows.length;i++) for(var j=0;j<colsL.length;j++){ var v=(resm[i]&&resm[i][j])||0; data.push([j,i,v]); if(Math.abs(v)>mx) mx=Math.abs(v); }
    c.setOption({tooltip:{position:'top',formatter:function(o){return esc(rows[o.value[1]])+' × '+esc(colsL[o.value[0]])+'<br>residual '+wbNum(o.value[2],2);}},
      grid:{left:10,right:14,top:10,bottom:64,containLabel:true},
      xAxis:{type:'category',data:colsL,axisLabel:{fontSize:10,interval:0,rotate:30}},
      yAxis:{type:'category',data:rows,axisLabel:{fontSize:10}},
      visualMap:{min:-mx,max:mx,calculable:true,orient:'horizontal',left:'center',bottom:4,inRange:{color:['#c0392b','#f4f6fb','#4f6bed']}},
      series:[{type:'heatmap',data:data,label:{show:true,fontSize:9,formatter:function(o){return wbNum(o.value[2],1);}}}]},true);
  } else { var pts=(ch.points||[]).map(function(p){return [p.x,p.y];});
    c.setOption({grid:{left:10,right:16,top:12,bottom:36,containLabel:true},tooltip:{trigger:'item'},
      xAxis:{type:'value',name:ch.x||'x',scale:true},yAxis:{type:'value',name:ch.y||'y',scale:true},
      series:[{type:'scatter',data:pts,symbolSize:7,itemStyle:{color:'#3b6cf6',opacity:0.6}}]},true);
  }
}
function wbSgBind(){ var t=wbEl('sgTest'); if(t) t.onchange=function(){ wbInferRun('signif',{test:t.value}); };
  [['sgOutcome','outcome'],['sgGroup','group_by'],['sgRow','row_field'],['sgCol','col_field'],['sgX','x'],['sgY','y']].forEach(function(pair){
    var el=wbEl(pair[0]); if(el) el.onchange=function(){ var patch={}; patch[pair[1]]=el.value; wbInferRun('signif',patch); }; }); }

function wbRenderCausal(){
  var host=wbEl('wb-causal'); if(!host) return;
  if(wbInferEnsure('causal')){ host.innerHTML=wbLoadingHtml(); return; }
  var d=WB.data.causal||{}; wbSyncInfer('causal',d,['method','outcome','treatment','covariates']);
  var cols=d.columns||{numeric:[],categorical:[]};
  var treatOpts=(cols.categorical||[]).concat(cols.numeric||[]);
  var chosen=d.covariates||[]; var covAll=(cols.numeric||[]).filter(function(x){return x!==d.outcome;});
  var html='<div class="wbinf"><div class="wbinfctl">'
    +'<label>Method <select id="cxMethod">'+wbOpt(['ipw','match','did','backdoor'], d.method||'ipw')+'</select></label>'
    +'<label>Treatment <select id="cxTreat"><option value="">— pick —</option>'+wbOpt(treatOpts, d.treatment)+'</select></label>'
    +'<label>Outcome <select id="cxOutcome">'+wbOpt(cols.numeric, d.outcome)+'</select></label>'
    +'<span class="wbinfstatus"></span></div>'
    +'<div class="wbchips">Adjust for: '+covAll.map(function(x){ var on=chosen.indexOf(x)>=0; return '<button class="wbchip'+(on?' on':'')+'" data-cov="'+esc(x)+'">'+esc(x)+'</button>'; }).join('')+'</div>';
  if(!d.available){ host.innerHTML=html+'<div class="wbempty">'+esc(d.reason||'Pick a treatment to estimate an effect.')+'</div></div>'; wbCxBind(); return; }
  var e=d.estimate||{}, nv=d.naive||{}, ov=d.overlap||{};
  html+='<div class="wbcards">'+wbCardHtml(wbNum(e.value,3),'estimate')
    +wbCardHtml('['+wbNum(e.ci_lo,2)+', '+wbNum(e.ci_hi,2)+']','95% CI')
    +wbCardHtml(wbNum(nv.value,3),'naive (unadj.)')
    +wbCardHtml(ov.common_support===false?'weak':'ok','overlap')+'</div>';
  html+='<div class="wbinflabel">'+esc(e.label||'')+'</div><div id="cxChart" class="wbinfchart"></div>';
  var warn=(d.assumptions&&d.assumptions.warnings)||[];
  if(warn.length) html+='<div class="wbwarn">⚠ '+warn.map(esc).join(' · ')+'</div>';
  html+='<div class="wbinfinterp">'+esc(d.interp||'')+'</div></div>';
  host.innerHTML=html; wbCxBind();
  var c=wbFresh('cxChart'); if(!c) return;
  if(d.method==='did' && d.did_series){ var s=d.did_series;
    c.setOption({grid:{left:10,right:16,top:22,bottom:30,containLabel:true},tooltip:{trigger:'axis'},legend:{top:0,data:['treated','control']},
      xAxis:{type:'category',data:['pre','post']},yAxis:{type:'value',name:d.outcome||''},
      series:[{name:'treated',type:'line',data:[s.pre_t,s.post_t],itemStyle:{color:'#4f6bed'},lineStyle:{width:2}},
              {name:'control',type:'line',data:[s.pre_c,s.post_c],itemStyle:{color:'#e8590c'},lineStyle:{width:2}}]},true);
  } else { var bal=(d.balance||[]).slice();
    c.setOption({grid:{left:120,right:24,top:10,bottom:30,containLabel:true},tooltip:{trigger:'axis'},
      xAxis:{type:'value',name:'|SMD|'},yAxis:{type:'category',data:bal.map(function(b){return b.covariate;}),axisLabel:{fontSize:11}},
      series:[{type:'bar',data:bal.map(function(b){return {value:b.smd_before,itemStyle:{color:(b.smd_before>0.1?'#e8590c':'#2b8a3e')}};}),
        markLine:{silent:true,symbol:'none',data:[{xAxis:0.1}],lineStyle:{color:'#d0455b',type:'dashed'}}}]},true);
  }
}
function wbCxBind(){ var m=wbEl('cxMethod'), t=wbEl('cxTreat'), o=wbEl('cxOutcome');
  if(m) m.onchange=function(){ wbInferRun('causal',{method:m.value}); };
  if(t) t.onchange=function(){ wbInferRun('causal',{treatment:t.value}); };
  if(o) o.onchange=function(){ wbInferRun('causal',{outcome:o.value}); };
  document.querySelectorAll('#wb-causal .wbchip').forEach(function(b){ b.onclick=function(){
    var cur=((WB.infer.causal&&WB.infer.causal.covariates)||[]).slice();
    var v=b.getAttribute('data-cov'), i=cur.indexOf(v); if(i>=0) cur.splice(i,1); else cur.push(v);
    wbInferRun('causal',{covariates:cur}); }; }); }

function wbRenderAbtest(){
  var host=wbEl('wb-abtest'); if(!host) return;
  // Dual (two-collection) mode compares A vs B; SINGLE mode splits THIS set by a categorical field.
  if(!WB.data.abtest && !WB['_ld_abtest']){ WB['_ld_abtest']=1;
    var patch = WB.dual
      ? {groups:{A:{name:(WB.dual.a&&WB.dual.a.name)||'A', ids:(WB.dual.a&&WB.dual.a.ids)||[]},
                 B:{name:(WB.dual.b&&WB.dual.b.name)||'B', ids:(WB.dual.b&&WB.dual.b.ids)||[]}}}
      : {group_by:(WB.infer.abtest&&WB.infer.abtest.group_by)||'cluster'};
    wbInferRun('abtest',patch).then(function(){ WB['_ld_abtest']=0; }); }
  var d=WB.data.abtest; if(!d){ host.innerHTML=wbLoadingHtml(); return; }
  var cols=d.columns||{numeric:[],categorical:[]};
  var html='<div class="wbinf">';
  if(!WB.dual){ html+='<div class="wbinfctl"><label>Split by <select id="abGroup">'+wbOpt(cols.categorical, (WB.infer.abtest&&WB.infer.abtest.group_by)||'cluster')+'</select></label><span class="wbinfstatus">or open the dual Workbench to compare two collections</span></div>'; }
  if(!d.available){ host.innerHTML=html+'<div class="wbempty">'+esc(d.reason||'Not enough data to compare.')+'</div></div>'; wbAbBind(); return; }
  html+='<div class="wbcards">'
    +wbCardHtml(esc(d.group_a.name)+' ('+d.group_a.n+')','group A')
    +wbCardHtml(esc(d.group_b.name)+' ('+d.group_b.n+')','group B')+'</div>';
  html+='<div id="abChart" class="wbinfchart"></div>';
  html+='<table class="wbinftab"><thead><tr><th>feature</th><th>'+esc(d.group_a.name)+'</th><th>'+esc(d.group_b.name)+'</th><th>diff</th><th>q</th></tr></thead><tbody>';
  (d.numeric||[]).forEach(function(r){ html+='<tr><td>'+esc(r.feature)+'</td><td>'+wbNum(r.mean_a,2)+'</td><td>'+wbNum(r.mean_b,2)+'</td><td>'+wbNum(r.diff,2)+'</td><td>'+wbPfmt(r.q)+' '+(r.sig||'')+'</td></tr>'; });
  html+='</tbody></table><div class="wbinfmuted">'+esc(d.multiple_comparison||'')+'</div>';
  html+='<div class="wbinfinterp">'+esc(d.interp||'')+'</div></div>';
  host.innerHTML=html; wbAbBind();
  var rr=(d.numeric||[]).slice().sort(function(a,b){return Math.abs(b.cohens_d||0)-Math.abs(a.cohens_d||0);}).reverse();
  var c=wbFresh('abChart'); if(!c) return;
  c.setOption({grid:{left:120,right:28,top:10,bottom:30,containLabel:true},tooltip:{trigger:'axis'},
    xAxis:{type:'value',name:"Cohen's d (A−B)"},
    yAxis:{type:'category',data:rr.map(function(r){return r.feature;}),axisLabel:{fontSize:11}},
    series:[{type:'bar',data:rr.map(function(r){return {value:r.cohens_d,itemStyle:{color:((r.q!=null&&r.q<0.05)?'#4f6bed':'#c3c9d6')}};}),
      markLine:{silent:true,symbol:'none',data:[{xAxis:0}],lineStyle:{color:'#9aa3b5'}},
      label:{show:true,position:'right',fontSize:10,formatter:function(o){return rr[o.dataIndex].sig||'';}}}]},true);
}
// Paid: AI date recovery — reads undated documents, extracts real publication dates (never guessed),
// persists them to the graph, then recomputes the forecast + overview so the trend improves in place.
function wbRecoverDates(btn){
  if(!gateLLM()) return;
  if(btn){ btn.disabled=true; btn.textContent='✦ Reading undated documents…'; }
  var st=wbEl('fcStatus');
  wbSSE('/brain/analyze/recover_dates', {ids:WB.ids}, function(d){
    if(d.type==='stage_progress' && st) st.textContent=d.done+'/'+d.total+' read';
    else if(d.type==='recovered' && st) st.textContent='found '+(d.date||'');
    else if(d.type==='done'){
      if(st) st.textContent=(d.recovered||0)+' dates recovered'+((d.still_undated||0)?(' · '+d.still_undated+' truly undated'):'');
      WB['_ld_forecast']=0; wbInferRun('forecast',{});
      fetch(withToken('/brain/analyze/widget'),{method:'POST',headers:authHeaders(true),credentials:'same-origin',
        body:JSON.stringify(Object.assign(wbTarget(),{key:'overview',params:{}}))})
        .then(function(r){return r.json();}).then(function(o){ if(o&&o.payload){ WB.data.overview=o.payload; if(WB.tab==='overview') wbRender('overview'); } }).catch(function(){});
    }
    else if(d.type==='_http' && d.status===402){ if(typeof openUpsell==='function') openUpsell(); }
  }).catch(function(){}).then(function(){ if(btn){ btn.disabled=false; btn.textContent='✦ Recover dates'; } });
}
// ===================== ✦ AI Present — NL → the most meaningful chart =====================
function wbRenderPresent(){
  var host=wbEl('wb-present'); if(!host) return;
  if(!host._built){ host._built=1;
    host.innerHTML='<div class="wbinf"><div class="wbinfctl" style="width:100%">'
      +'<input id="wbprq" placeholder="Show me… (e.g. \u201cnodes by domain\u201d, \u201caverage authority per cluster\u201d, \u201chow is volume trending\u201d)" style="flex:1;min-width:220px;border:1px solid var(--line);border-radius:9px;padding:8px 12px;font-size:13px;background:#f6f8fc">'
      +'<button id="wbprgo" class="wbimpgo">\u2726 Present</button></div>'
      +'<div id="wbprstat" class="wbinfmuted"></div><div id="wbprout"></div></div>';
    var go=wbEl('wbprgo'), q=wbEl('wbprq');
    if(go) go.onclick=wbPresentGo;
    if(q) q.addEventListener('keydown',function(e){ if(e.key==='Enter'){ e.preventDefault(); wbPresentGo(); } });
  }
}
async function wbPresentGo(){
  if(!gateLLM()) return;
  var q=(wbEl('wbprq')&&wbEl('wbprq').value||'').trim(); if(!q) return;
  var st=wbEl('wbprstat'), out=wbEl('wbprout');
  if(st) st.textContent='✦ choosing the most meaningful view…';
  try{
    var res=await fetch(withToken('/brain/analyze/present'),{method:'POST',headers:authHeaders(true),credentials:'same-origin',
      body:JSON.stringify(Object.assign(wbTarget(),{question:q}))});
    if(res.status===402){ if(typeof openUpsell==='function') openUpsell(); if(st) st.textContent='AI Present needs the AI model to be set up.'; return; }
    var d=await res.json();
    if(!d||!d.ok){ if(st) st.textContent=(d&&(d.error||(d.data&&d.data.error)))||'Could not build that view — try naming a column.'; return; }
    if(st) st.textContent=(d.spec.reason||'');
    wbPresentDraw(d.spec, d.data, out);
  }catch(e){ if(st) st.textContent='Something went wrong — try again.'; }
}
function wbPresentDraw(spec, data, out){
  if(!out) return;
  if(WB.charts['wbprchart']){ try{WB.charts['wbprchart'].dispose();}catch(e){} delete WB.charts['wbprchart']; }
  var title='<div class="wbph-title" style="font-size:15px;margin:10px 0 8px">'+esc(spec.title||'')+'</div>';
  if(spec.chart==='stat'){ out.innerHTML=title+'<div class="wbcards">'+wbCardHtml(wbNum(data.value,2),esc(data.label||''))+wbCardHtml(data.n||0,'rows')+'</div>'; return; }
  if(spec.chart==='table'||data.rows_hint){ out.innerHTML=title+'<div class="wbinfmuted">Opening the data table…</div>'; wbShowTab('table'); return; }
  out.innerHTML=title+'<div id="wbprchart" class="wbinfchart" style="height:360px"></div>';
  var c=wbChart('wbprchart'); if(!c) return;
  if(spec.chart==='scatter' && data.points){
    c.setOption({grid:{left:10,right:16,top:12,bottom:36,containLabel:true},tooltip:{trigger:'item',formatter:function(o){var p=data.points[o.dataIndex]||{};return esc(p.label||'')+'<br>'+spec.x+' '+p.x+' · '+spec.y+' '+p.y;}},
      xAxis:{type:'value',name:data.x,scale:true},yAxis:{type:'value',name:data.y,scale:true},
      series:[{type:'scatter',data:data.points.map(function(p){return [p.x,p.y];}),symbolSize:7,itemStyle:{color:'#4f6bed',opacity:0.65}}]},true);
  } else if(spec.chart==='line' && data.series){
    c.setOption({grid:{left:10,right:16,top:12,bottom:40,containLabel:true},tooltip:{trigger:'axis'},
      xAxis:{type:'category',data:data.series.map(function(x){return x.period;}),axisLabel:{fontSize:10}},yAxis:{type:'value'},
      series:[{type:'line',smooth:true,data:data.series.map(function(x){return x.value;}),areaStyle:{opacity:.12},itemStyle:{color:'#4f6bed'}}]},true);
  } else if(spec.chart==='heatmap' && data.matrix){
    var mx=1; data.matrix.forEach(function(r){r.forEach(function(v){ if(v>mx)mx=v; });});
    var cells=[]; data.matrix.forEach(function(r,i){ r.forEach(function(v,j){ cells.push([j,i,v]); }); });
    c.setOption({tooltip:{position:'top',formatter:function(o){return esc(data.rows[o.value[1]])+' × '+esc(data.cols[o.value[0]])+': '+o.value[2];}},
      grid:{left:10,right:14,top:10,bottom:64,containLabel:true},
      xAxis:{type:'category',data:data.cols,axisLabel:{fontSize:10,interval:0,rotate:30}},
      yAxis:{type:'category',data:data.rows,axisLabel:{fontSize:10}},
      visualMap:{min:0,max:mx,calculable:true,orient:'horizontal',left:'center',bottom:4,inRange:{color:['#f4f6fb','#9bb0f0','#4f6bed']}},
      series:[{type:'heatmap',data:cells,label:{show:true,fontSize:9},itemStyle:{borderColor:'#fff',borderWidth:2}}]},true);
  } else if(spec.chart==='pie' && data.items){
    c.setOption({tooltip:{trigger:'item'},legend:{bottom:0,textStyle:{fontSize:11}},
      series:[{type:'pie',radius:['38%','66%'],data:data.items.map(function(x){return {name:x.name,value:x.value};}),
        label:{fontSize:11},itemStyle:{borderColor:'#fff',borderWidth:2}}]},true);
  } else if(data.items){
    var items=data.items.slice().reverse();
    c.setOption({grid:{left:8,right:30,top:10,bottom:26,containLabel:true},tooltip:{trigger:'axis',axisPointer:{type:'shadow'}},
      xAxis:{type:'value',name:esc(data.measure||'')},yAxis:{type:'category',data:items.map(function(x){return x.name;}),axisLabel:{fontSize:11,width:140,overflow:'truncate'}},
      series:[{type:'bar',data:items.map(function(x){return x.value;}),itemStyle:{color:'#4f6bed',borderRadius:[0,4,4,0]},label:{show:true,position:'right',fontSize:10,formatter:function(o){return wbNum(o.value,1);}}}]},true);
  } else { out.innerHTML=title+'<div class="wbempty">Could not draw that — try different wording.</div>'; }
  setTimeout(function(){ wbAddMaxButtons(); }, 40);
}

function wbAbBind(){ var g=wbEl('abGroup'); if(g) g.onchange=function(){ WB['_ld_abtest']=0; wbInferRun('abtest',{group_by:g.value}); }; }

// ===================== Data-Analysis import (CSV → workbench) =====================
function openDataImport(){
  var ov=wbEl('wbdataimp');
  if(!ov){ ov=document.createElement('div'); ov.id='wbdataimp'; ov.className='wbimpov'; document.body.appendChild(ov); }
  ov.innerHTML='<div class="wbimpbox"><div class="wbimphd"><span>Analyze your data</span><button id="wbimpx" title="Close">✕</button></div>'
    +'<div class="wbimpbd"><p class="wbimpp">Upload a CSV (or paste rows) and run the workbench — clusters, correlations, regression, significance, forecast, A/B — over your own data. Numbers, categories and dates are detected automatically.</p>'
    +'<label class="wbimpf"><input type="file" id="wbimpfile" accept=".csv,.tsv,text/csv,text/plain"><span id="wbimpflbl">Choose a CSV file…</span></label>'
    +'<div class="wbimpor">or paste rows</div>'
    +'<textarea id="wbimptext" placeholder="date,region,revenue (header row, then one row per line)"></textarea>'
    +'<div class="wbimprow"><input id="wbimpname" placeholder="Dataset name" value="My data"><button id="wbimpgo" class="wbimpgo">Analyze &#8594;</button></div>'
    +'<div id="wbimpstat" class="wbimpstat"></div><div id="wbimplist" class="wbimplist"></div></div></div>';
  ov.style.display='flex';
  var close=function(){ ov.style.display='none'; };
  wbEl('wbimpx').onclick=close; ov.onclick=function(e){ if(e.target===ov) close(); };
  var fileText='';
  wbEl('wbimpfile').onchange=function(e){ var f=e.target.files&&e.target.files[0]; if(!f) return;
    if(f.size>30*1024*1024){ wbEl('wbimpstat').textContent='File too large (max 30 MB).'; return; }
    var rd=new FileReader(); rd.onload=function(){ fileText=String(rd.result||''); var l=wbEl('wbimpflbl'); if(l) l.textContent=f.name; wbEl('wbimpstat').textContent='Loaded '+f.name+' ('+Math.round(f.size/1024)+' KB)'; }; rd.readAsText(f); };
  wbEl('wbimpgo').onclick=async function(){
    var csv=fileText || (wbEl('wbimptext').value||'').trim();
    if(!csv){ wbEl('wbimpstat').textContent='Choose a file or paste some rows first.'; return; }
    wbEl('wbimpstat').textContent='Uploading…';
    try{
      var res=await fetch(withToken('/brain/analyze/upload'),{method:'POST',headers:authHeaders(true),credentials:'same-origin',
        body:JSON.stringify({name:(wbEl('wbimpname').value||'Dataset'), csv:csv})});
      if(res.status===401||res.status===403){ wbEl('wbimpstat').textContent='Please sign in to analyze your data.'; if(typeof openAuth==='function') openAuth(); return; }
      if(res.status===413){ wbEl('wbimpstat').textContent='That file is too large for your plan — trim it and retry.'; return; }
      var d=await res.json();
      if(!d||!d.dataset_id){ wbEl('wbimpstat').textContent=(d&&d.detail)||'Could not read that file.'; return; }
      close(); openDataWorkbench(d.dataset_id, d.name);
    }catch(e){ wbEl('wbimpstat').textContent='Upload failed — try again.'; }
  };
  fetch(withToken('/brain/analyze/datasets'),{credentials:'same-origin',headers:authHeaders(true)}).then(function(r){return r.json();}).then(function(d){
    var list=(d&&d.datasets)||[]; var el=wbEl('wbimplist'); if(!el||!list.length) return;
    el.innerHTML='<div class="wbimplh">Your recent datasets</div>'+list.map(function(x){
      return '<button class="wbimpitem" data-id="'+esc(x.dataset_id)+'" data-name="'+esc(x.name)+'">'+esc(x.name)+' <small>'+x.n_rows+' &#215; '+x.n_cols+'</small></button>'; }).join('');
    el.querySelectorAll('.wbimpitem').forEach(function(b){ b.onclick=function(){ close(); openDataWorkbench(b.getAttribute('data-id'), b.getAttribute('data-name')); }; });
  }).catch(function(){});
}

function wbRenderPredict(){
  const el=wbEl('wb-predict'), t=WB.data.table; if(!el||!t) return; const rows=t.rows||[];
  WB.predLabels=WB.predLabels||[]; WB.predTags=WB.predTags||{};
  const pr=(WB.predResult&&WB.predResult.ok)?WB.predResult:null;
  const chips=WB.predLabels.length?WB.predLabels.map(l=>'<span class="tchip">'+esc(l)+' <a data-rm="'+esc(l)+'">×</a></span>').join(''):'<span class="muted">none yet</span>';
  const opts=l=>'<option value="">(none)</option>'+WB.predLabels.map(x=>'<option'+(x===l?' selected':'')+'>'+esc(x)+'</option>').join('');
  el.innerHTML='<div class="wbfilterbar">Labels: '+chips+' <input id="wbpredlbl" placeholder="add label…" style="width:130px;padding:5px 10px;border:1px solid var(--line);border-radius:8px"> <button id="wbpredadd">Add</button> <button id="wbpredgo" class="nbtn primary" style="background:var(--accent);color:#fff;border-color:var(--accent)">Train &amp; predict</button>'
    +(pr?(' · <b>accuracy '+(pr.accuracy==null?'—':Math.round(pr.accuracy*100)+'%')+'</b> · predicted '+pr.predicted):'')+'</div>'
    +'<div class="wbtablewrap" style="max-height:calc(100dvh - 240px)"><table class="wbtbl"><thead><tr><th>node</th><th>your tag</th><th>predicted</th></tr></thead><tbody>'
    +rows.map(r=>{ const tag=WB.predTags[r.id]||''; const p=pr&&pr.predictions&&pr.predictions[r.id];
      return '<tr><td>'+esc(r.label)+'</td><td><select data-id="'+esc(r.id)+'" class="wbpredsel">'+opts(tag)+'</select></td><td>'+(tag?'<span class="muted">tagged</span>':(p?(esc(p.label)+' <span class="muted">'+Math.round(p.conf*100)+'%</span>'):'')) +'</td></tr>'; }).join('')
    +'</tbody></table></div>';
  const add=()=>{ const inp=wbEl('wbpredlbl'); const v=(inp&&inp.value||'').trim(); if(v&&WB.predLabels.indexOf(v)<0){ WB.predLabels.push(v); wbRenderPredict(); } };
  const ab=wbEl('wbpredadd'); if(ab) ab.onclick=add; const inp=wbEl('wbpredlbl'); if(inp) inp.addEventListener('keydown',e=>{ if(e.key==='Enter'){ e.preventDefault(); add(); } });
  el.querySelectorAll('a[data-rm]').forEach(a=>a.onclick=()=>{ const l=a.getAttribute('data-rm'); WB.predLabels=WB.predLabels.filter(x=>x!==l); Object.keys(WB.predTags).forEach(k=>{ if(WB.predTags[k]===l) delete WB.predTags[k]; }); wbRenderPredict(); });
  el.querySelectorAll('.wbpredsel').forEach(s=>s.addEventListener('change',()=>{ const id=s.getAttribute('data-id'); if(s.value) WB.predTags[id]=s.value; else delete WB.predTags[id]; }));
  const go=wbEl('wbpredgo'); if(go) go.onclick=wbPredict;
}
async function wbPredict(){
  const tags=WB.predTags||{}; const vals=Object.keys(tags).map(k=>tags[k]);
  if(new Set(vals).size<2 || vals.length<2){ setStat('tag at least 2 nodes across at least 2 labels first'); return; }
  setStat('training & predicting…');
  try{
    const r=await apiSend('POST','/brain/analyze/predict',{ids:WB.ids, labeled:tags});
    if(!r.ok){ setStat(r.reason||'prediction failed'); return; }
    WB.predResult=r; wbRenderPredict(); setStat('predicted '+r.predicted+' nodes · accuracy '+(r.accuracy==null?'—':Math.round(r.accuracy*100)+'%'));
  }catch(e){ actErr(e); }
}
// Offscreen-render a chart to a PNG data URL (for embedding charts in the exported report).
function wbOffPng(opt,w,h){ const div=document.createElement('div'); div.style.cssText='position:absolute;left:-99999px;top:0;width:'+(w||720)+'px;height:'+(h||400)+'px';
  document.body.appendChild(div); const c=echarts.init(div); let url='';
  try{ c.setOption(Object.assign({animation:false,backgroundColor:'#fff'},opt)); url=c.getDataURL({type:'png',backgroundColor:'#fff',pixelRatio:2}); }catch(e){}
  try{ c.dispose(); }catch(e){} document.body.removeChild(div); return url; }
function wbReportImages(){
  const out=[], D=WB.data;
  if(D.distributions&&(D.distributions.domain||[]).length){ const dd=(D.distributions.domain||[]).slice().reverse();
    out.push({title:'Top source domains',url:wbOffPng({grid:{left:8,right:18,top:8,bottom:8,containLabel:true},xAxis:{type:'value'},yAxis:{type:'category',data:dd.map(x=>x.name)},series:[{type:'bar',data:dd.map(x=>x.count),itemStyle:{color:'#3b6cf6'}}]})}); }
  if(D.embedding&&(D.embedding.points||[]).length){ const g={}; D.embedding.points.forEach(p=>{ (g[p.cluster]=g[p.cluster]||[]).push(p); });
    const s=Object.keys(g).map(k=>({name:k,type:'scatter',symbolSize:7,itemStyle:{color:colorFor(k)},data:g[k].map(p=>[p.x,p.y])}));
    out.push({title:'Embedding map (PCA)',url:wbOffPng({legend:{top:4,type:'scroll'},grid:{left:8,right:8,top:30,bottom:8},xAxis:{scale:true,axisLabel:{show:false}},yAxis:{scale:true,axisLabel:{show:false}},series:s})}); }
  if(D.clusters&&D.clusters.available){ const sz=(D.clusters.sizes||[]).slice().reverse();
    out.push({title:'Cluster sizes',url:wbOffPng({grid:{left:8,right:18,top:8,bottom:8,containLabel:true},xAxis:{type:'value'},yAxis:{type:'category',data:sz.map(x=>x.name)},series:[{type:'bar',data:sz.map(x=>x.count),itemStyle:{color:'#7a4dff'}}]})}); }
  return out.filter(x=>x.url);
}
// ===================== LLM research layer: Ask-the-data · Derive columns · Interpret =====================
// Map an active pane → the server widget key whose payload grounds the interpretation. Client-only
// panes (concord/predict) are omitted → the Interpret button hides for them. Client-only ANALYSIS
// panes (scatter/pivot/mosaic/sieve/venn) send a compact client-built payload instead — the server
// grounds on that JSON (unknown keys fall to its generic json-dump summary), so they interpret fine.
const WB_INTERP_KEY={overview:'overview',table:'table',dist:'distributions',map:'embedding',clusters:'clusters',
  silhouette:'clusters',keywords:'keywords',wordcloud:'keywords',rel:'relationships',topics:'topics',
  dendro:'hierarchical',distances:'distances',corr:'correlations',box:'box',violin:'violin',outliers:'outliers',
  neighbors:'neighbors',sentiment:'sentiment',radviz:'radviz',featrank:'feature_rank',som:'som',corresp:'correspondence',
  scatter:'scatter',pivot:'pivot',mosaic:'mosaic',sieve:'sieve',venn:'venn',
  forecast:'forecast',regression:'regression',signif:'signif',causal:'causal',abtest:'abtest'};
// Compact grounding payload for the client-computed scatter: what's on each axis, how correlated,
// who sits at the extremes, plus a small labelled sample. Kept small — the server clips at ~1600 chars.
function wbScatterPayload(){
  const el=wbEl('wb-scatter'), t=WB.data.table; if(!el||!t) return null;
  const rows=t.rows||[], xk=el._x||'centrality', yk=el._y||'authority';
  const pts=rows.map(r=>({l:r.label||'node', c:r.cluster||'', x:+wbScatterVal(r,xk)||0, y:+wbScatterVal(r,yk)||0}));
  if(!pts.length) return null;
  const mean=a=>a.reduce((s,v)=>s+v,0)/a.length, mx=mean(pts.map(p=>p.x)), my=mean(pts.map(p=>p.y));
  let sxy=0,sxx=0,syy=0; pts.forEach(p=>{ sxy+=(p.x-mx)*(p.y-my); sxx+=(p.x-mx)*(p.x-mx); syy+=(p.y-my)*(p.y-my); });
  const r2=(sxx>0&&syy>0)?(sxy/Math.sqrt(sxx*syy)):0, rd=v=>Math.round(v*1000)/1000;
  const top=k=>pts.slice().sort((a,b)=>b[k]-a[k]).slice(0,3).map(p=>clip(p.l,50)+' ('+rd(p[k])+')');
  return {chart:'scatter', x_field:xk, y_field:yk, n:pts.length, pearson_r:rd(r2),
    highest_x:top('x'), highest_y:top('y'),
    sample:pts.slice(0,20).map(p=>[clip(p.l,36), rd(p.x), rd(p.y), p.c])};
}
// Compact grounding payloads for the other client-computed widgets — same pattern as scatter:
// small labelled JSON the server can reason over (it clips at ~1600 chars).
function wbTopCats(rows, f, n){ const c={}; rows.forEach(r=>{ const v=(r[f]==null||r[f]==='')?'—':r[f]; c[v]=(c[v]||0)+1; });
  return Object.keys(c).sort((a,b)=>c[b]-c[a]).slice(0,n); }
function wbPivotPayload(){
  const el=wbEl('wb-pivot'), t=WB.data.table; if(!el||!t) return null; const rows=t.rows||[], rf=el._rf||'cluster', cf=el._cf||'domain';
  const rcat=wbTopCats(rows,rf,15), ccat=wbTopCats(rows,cf,15), cnt={};
  rows.forEach(r=>{ const a=(r[rf]==null||r[rf]==='')?'—':r[rf], b=(r[cf]==null||r[cf]==='')?'—':r[cf];
    if(rcat.indexOf(a)>=0&&ccat.indexOf(b)>=0){ const k=a+'|'+b; cnt[k]=(cnt[k]||0)+1; } });
  const cells=Object.keys(cnt).map(k=>{ const [a,b]=k.split('|'); return {row:a, col:b, count:cnt[k]}; })
    .sort((x,y)=>y.count-x.count).slice(0,25);
  return {chart:'pivot table (cross-counts of two categorical fields)', rows_field:rf, cols_field:cf, n:rows.length, top_cells:cells};
}
function wbMosaicPayload(){
  const el=wbEl('wb-mosaic'), t=WB.data.table; if(!el||!t) return null; const rows=t.rows||[], a=el._a||'cluster', b=el._b||'domain';
  const acat=wbTopCats(rows,a,12), bcat=wbTopCats(rows,b,8), cnt={};
  rows.forEach(r=>{ const x=(r[a]==null||r[a]==='')?'—':r[a], y=(r[b]==null||r[b]==='')?'—':r[b];
    if(acat.indexOf(x)>=0&&bcat.indexOf(y)>=0){ const k=x+'|'+y; cnt[k]=(cnt[k]||0)+1; } });
  const comp=acat.map(x=>{ const tot=bcat.reduce((s,y)=>s+(cnt[x+'|'+y]||0),0)||1;
    const parts={}; bcat.forEach(y=>{ const p=Math.round(100*(cnt[x+'|'+y]||0)/tot); if(p) parts[y]=p+'%'; });
    return {category:x, total:tot, composition:parts}; });
  return {chart:'mosaic (100% stacked composition)', split_field:a, by_field:b, n:rows.length, bars:comp.slice(0,12)};
}
function wbSievePayload(){
  const el=wbEl('wb-sieve'), t=WB.data.table; if(!el||!t) return null; const rows=t.rows||[], a=el._a||'cluster', b=el._b||'domain';
  const acat=wbTopCats(rows,a,12), bcat=wbTopCats(rows,b,12), N=rows.length||1, obs={}, ra={}, rb={};
  rows.forEach(r=>{ const x=(r[a]==null||r[a]==='')?'—':r[a], y=(r[b]==null||r[b]==='')?'—':r[b];
    if(acat.indexOf(x)>=0&&bcat.indexOf(y)>=0){ obs[x+'|'+y]=(obs[x+'|'+y]||0)+1; ra[x]=(ra[x]||0)+1; rb[y]=(rb[y]||0)+1; } });
  const notable=[];
  acat.forEach(x=>bcat.forEach(y=>{ const o=obs[x+'|'+y]||0, e=((ra[x]||0)*(rb[y]||0))/N, dev=(o-e)/Math.sqrt(e||1);
    notable.push({row:x, col:y, observed:o, expected:Math.round(e*10)/10, residual:Math.round(dev*100)/100}); }));
  notable.sort((p,q)=>Math.abs(q.residual)-Math.abs(p.residual));
  return {chart:'sieve (observed vs expected under independence; residual >0 = more than expected)',
    rows_field:a, cols_field:b, n:rows.length, most_notable_cells:notable.slice(0,15)};
}
function wbVennPayload(){
  const el=wbEl('wb-venn'), t=WB.data.table; if(!el||!t) return null; const rows=t.rows||[], f=el._field||'entities';
  const setsOf=r=>{ if(f==='entities'){ return (r.entities||'').split(',').map(s=>s.trim()).filter(Boolean); }
    const v=(r[f]==null||r[f]==='')?'':r[f]; return v?[String(v)]:[]; };
  const freq={}; rows.forEach(r=>setsOf(r).forEach(v=>freq[v]=(freq[v]||0)+1));
  const top=Object.keys(freq).sort((x,y)=>freq[y]-freq[x]).slice(0,3); if(top.length<2) return null;
  const M={}; top.forEach(v=>M[v]=new Set()); rows.forEach(r=>{ const vs=new Set(setsOf(r)); top.forEach(v=>{ if(vs.has(v)) M[v].add(r.id); }); });
  const inter=(p,q)=>[...M[p]].filter(x=>M[q].has(x)).length;
  const overlaps={}; for(let i=0;i<top.length;i++) for(let j=i+1;j<top.length;j++) overlaps[top[i]+' ∩ '+top[j]]=inter(top[i],top[j]);
  return {chart:'venn (overlap of the top values of one field across documents)', field:f, n:rows.length,
    sets:top.map(v=>({value:v, size:M[v].size})), overlaps:overlaps};
}
// The payload that grounds Interpret for the active widget: the server-computed block when there is
// one, else the client-built payload for client-only analysis panes.
const _WB_CLIENT_PAYLOAD={scatter:()=>wbScatterPayload(), pivot:()=>wbPivotPayload(),
  mosaic:()=>wbMosaicPayload(), sieve:()=>wbSievePayload(), venn:()=>wbVennPayload()};
function wbInterpPayload(key){ return WB.data[key] || (_WB_CLIENT_PAYLOAD[key]?_WB_CLIENT_PAYLOAD[key]():null); }

// Shared SSE reader: POST `body` to `url`, dispatch each parsed event to onEv. A non-OK response is
// surfaced as {type:'_http',status}. Returns true if the stream started.
async function wbSSE(url, body, onEv){
  const res=await fetch(withToken(url), {method:'POST', headers:authHeaders(true), credentials:'same-origin', body:JSON.stringify(body)});
  if(!res.ok||!res.body){ onEv({type:'_http', status:res.status}); return false; }
  const reader=res.body.getReader(), dec=new TextDecoder(); const NL=String.fromCharCode(10); let buf='';
  for(;;){ const rd=await reader.read(); if(rd.done) break; buf+=dec.decode(rd.value,{stream:true}); let i;
    while((i=buf.indexOf(NL+NL))>=0){ const chunk=buf.slice(0,i); buf=buf.slice(i+2);
      const dl=chunk.split(NL).find(l=>l.indexOf('data:')===0); if(!dl) continue;
      let d; try{ d=JSON.parse(dl.slice(5).trim()); }catch(e){ continue; } onEv(d); } }
  return true;
}
function wbRenderAI(){
  const el=wbEl('wb-ai'); if(!el) return; const paid=canLLM();
  el.querySelectorAll('.wbaibox input,.wbaibox button').forEach(b=>{ b.disabled=!paid; });
  let g=wbEl('wbaigatemsg');
  if(!paid){ if(!g){ g=document.createElement('div'); g.id='wbaigatemsg'; g.className='wbaigate';
      g.innerHTML='<b>AI research needs the AI model.</b><br>'+(authed()?'An admin of this install connects it':'Sign in')+' to ask the data and code new columns with AI. The 20 numeric widgets work without it.';
      el.insertBefore(g, el.querySelector('.wbaigrid')); } }
  else if(g){ g.remove(); }
}
async function wbAsk(){
  if(!gateLLM()) return;
  const q=((wbEl('wbaskq')&&wbEl('wbaskq').value)||'').trim(); if(!q){ setStat('type a question'); return; }
  if(WB.askBusy) return; WB.askBusy=true;
  const pipe=wbEl('wbaskpipe'), ans=wbEl('wbaskans'), go=wbEl('wbaskgo');
  if(go) go.disabled=true; if(pipe) pipe.textContent='Thinking…'; if(ans) ans.innerHTML='';
  let txt='', started=false;
  const deep=!!(wbEl('wbaskdeep')&&wbEl('wbaskdeep').checked);
  const body={ids:WB.ids, question:q, deep:deep};
  if(WB.derived&&Object.keys(WB.derived).length){ body.derived=WB.derived; body.derived_meta=WB.derivedMeta; }
  try{
    await wbSSE('/brain/analyze/ask', body, d=>{ const t=d.type;
      if(t==='_http'){ if(d.status===402&&typeof openUpsell==='function') openUpsell(); if(ans) ans.innerHTML='<div class="wbempty">Could not start (HTTP '+d.status+').</div>'; }
      else if(t==='subqueries'){ if(pipe) pipe.textContent='Researching: '+(d.items||[]).slice(0,4).join(' · '); }
      else if(t==='searching'){ if(pipe) pipe.textContent='Reading '+(d.count||'')+' web pages…'; }
      else if(t==='stage_start'){ if(pipe) pipe.textContent=d.label||d.key; }
      else if(t==='plan'){ if(pipe) pipe.textContent='Analyses: '+(d.analyses||[]).join(', ')+(d.read_sources?' · reading sources':''); }
      else if(t==='token'){ if(!started){ started=true; if(ans) ans.innerHTML=''; } txt+=d.text; if(ans){ ans.innerHTML=mdLite(txt); ans.scrollTop=ans.scrollHeight; } }
      else if(t==='done'){ if(pipe) pipe.textContent='Answer ready · '+(d.count||WB.ids.length)+' nodes'; } });
  }catch(e){}
  WB.askBusy=false; if(go) go.disabled=false;
}
async function wbDerive(){
  if(!gateLLM()) return;
  const q=((wbEl('wbderq')&&wbEl('wbderq').value)||'').trim(); if(!q){ setStat('describe the columns to code'); return; }
  if(WB.derBusy) return; WB.derBusy=true;
  const pipe=wbEl('wbderpipe'), go=wbEl('wbdergo');
  if(go) go.disabled=true; if(pipe) pipe.textContent='Designing the coding scheme…';
  try{
    await wbSSE('/brain/analyze/columns', {ids:WB.ids, request:q}, d=>{ const t=d.type;
      if(t==='_http'){ if(d.status===402&&typeof openUpsell==='function') openUpsell(); if(pipe) pipe.textContent='Could not start (HTTP '+d.status+').'; }
      else if(t==='schema'){ if(pipe) pipe.textContent='Coding columns: '+(d.columns||[]).map(c=>c.name).join(', '); }
      else if(t==='stage_start'){ if(pipe) pipe.textContent=d.label||d.key; }
      else if(t==='stage_progress'){ if(pipe) pipe.textContent='Coding '+(d.done||0)+'/'+(d.total||0)+' batch(es)…'; }
      else if(t==='columns'){ wbApplyDerived(d.derived||{}, d.meta||{}); }
      else if(t==='error'){ if(pipe) pipe.textContent=d.message||'coding failed'; }
      else if(t==='done'){ if(pipe) pipe.textContent='Coded '+((d.columns||[]).length)+' column(s) over '+(d.count||0)+' documents — folded into the charts.'; } });
  }catch(e){}
  WB.derBusy=false; if(go) go.disabled=false;
}
// Fold LLM-coded columns into the analysis: stash them, list them, and RE-RUN the free engine with the
// columns attached so the Table / Overview / Pivot / Mosaic immediately analyse BY the coded fields.
function wbApplyDerived(derived, meta){
  WB.derived=Object.assign(WB.derived||{}, derived||{});
  WB.derivedMeta=Object.assign(WB.derivedMeta||{}, meta||{});
  wbRenderDerCols(); wbReload();
  setStat('coded '+Object.keys(derived||{}).length+' column(s) — re-running the engine');
}
function wbRenderDerCols(){
  const box=wbEl('wbdercols'); if(!box) return; const cols=WB.derivedMeta||{}; const keys=Object.keys(cols);
  if(!keys.length){ box.innerHTML=''; return; }
  box.innerHTML='<div class="wbaisub" style="margin:6px 0 2px">Coded columns (now selectable in Table · Pivot · Mosaic):</div>'+keys.map(k=>{
    const m=cols[k]||{}; const vals=(m.values||[]).slice(0,8).map(v=>'<span>'+esc(String(v))+'</span>').join('');
    return '<div class="wbdercol"><div class="nm">'+esc(k)+' <span style="font-weight:400;color:#9aa3b5">('+(m.kind||'categorical')+')</span></div>'
      +(m.description?'<div class="ds">'+esc(m.description)+'</div>':'')+(vals?'<div class="vals">'+vals+'</div>':'')+'</div>'; }).join('');
}
// Re-stream /analyze/dataset carrying any coded columns, keeping the active tab.
function wbReload(){
  const extra={}; if(WB.derived&&Object.keys(WB.derived).length){ extra.derived=WB.derived; extra.derived_meta=WB.derivedMeta; }
  WB.data={}; const st=wbEl('wbstages'); if(st) st.innerHTML='';
  wbStream(WB.ids, extra).catch(e=>wbErr(String((e&&e.message)||e)));
}

// ===== Saved Workbenches (paid) — debounced server auto-save + exact cross-device restore =====
// The descriptor is the MINIMAL rebuildable state (ids/dual, tab, adjust params, map toggles,
// filters, LLM-derived columns, insights text) — never the computed dataset: the numpy engine
// recomputes that free from the ids, while paid LLM artifacts restore VERBATIM (never re-bought).
// Auto-saved (1.5s debounce) on every workbench change; restored from the Workbenches list in the
// research side panel — so paid research state survives sign-out and follows the user across devices.
WB.serverId=null; WB.name=''; WB.adjust={}; WB._restore=null; WB._sv=null; WB._saving=false;
let _wbList=null;
function wbDescriptor(){
  const d={v:1, ids:(WB.dual?null:(WB.ids||[]).slice()), side:WB.side||null,
    dual:WB.dual?{a:{ids:(WB.dual.a.ids||[]).slice(),name:WB.dual.a.name||'A',collId:WB.dual.a.collId||null},
                  b:{ids:(WB.dual.b.ids||[]).slice(),name:WB.dual.b.name||'B',collId:WB.dual.b.collId||null}}:null,
    sourceMode:WB.sourceMode||'nodes', tab:WB.tab||null, widgetParams:WB.adjust||{},
    mapColor:WB.mapColor||'cluster', mapProj:WB.mapProj||'pca',
    mapSize:WB.mapSize||null, scX:WB.scX||null, scY:WB.scY||null, scSize:WB.scSize||null,
    tableFilter:(WB.tableFilter||[]).slice(), checkSel:[...(WB.checkSel||new Set())],
    derived:(WB.derived&&Object.keys(WB.derived).length)?WB.derived:null,
    derivedMeta:(WB.derivedMeta&&Object.keys(WB.derivedMeta).length)?WB.derivedMeta:null,
    insReport:WB.insReport||null,
    predLabels:(WB.predLabels||[]).slice(), predTags:WB.predTags||{}};
  // Meaningful auto-name inputs (naming happens server-side): the launching collection's name +
  // the top free-keyword terms of this dataset.
  try{ if(!WB.dual && typeof collStore!=='undefined' && collStore &&
        (collIds()||[]).join(',')===(WB.ids||[]).join(',')) d.collName=collName(collStore.active); }catch(e){}
  try{ const kt=(((WB.data.keywords||{}).terms)||[]).slice(0,3)
        .map(t=>(t&&(t.term||t.name))||(Array.isArray(t)?t[0]:null)).filter(Boolean);
      if(kt.length) d.topTerms=kt; }catch(e){}
  return d;
}
function wbSavedFlash(){
  const el=wbEl('wbname'); if(!el) return;
  el.textContent=(WB.name||'Workbench')+' · saved ✓';
  clearTimeout(el._fl); el._fl=setTimeout(()=>{ el.textContent=WB.name||'Workbench'; }, 1600);
}
function wbSyncName(){
  let el=wbEl('wbname');
  if(!el){ const c=wbEl('wbcount'); if(!c||!c.parentNode) return;
    el=document.createElement('span'); el.id='wbname';
    el.style.cssText='margin-left:10px;font-size:12.5px;color:#3b6cf6;font-weight:600;cursor:pointer;'
      +'max-width:200px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;display:inline-block;vertical-align:middle';
    el.title='Saved workbench — click to rename';
    el.addEventListener('click', wbRenameCurrent);
    c.parentNode.insertBefore(el, c.nextSibling); }
  el.textContent=WB.serverId?(WB.name||'Workbench'):'';
  el.style.display=WB.serverId?'':'none';
}
async function wbRenameCurrent(){
  if(!WB.serverId) return;
  const nm=prompt('Workbench name', WB.name||''); if(nm==null) return;
  WB.name=(nm||'').trim()||WB.name; wbSyncName();
  try{ await fetch(withToken('/brain/workbench/'+WB.serverId+'/rename'),
    {method:'POST',headers:authHeaders(true),credentials:'same-origin',body:JSON.stringify({name:WB.name})}); }catch(e){}
  _wbList=null; if(sidePanel==='collection') renderWorkbenches(true);
}
function wbAutoSave(){
  if(!canLLM()) return;
  const w=wbEl('workbench'); if(!w||!w.classList.contains('show')) return;
  if(!(WB.ids&&WB.ids.length)) return;
  clearTimeout(WB._sv); WB._sv=setTimeout(_wbSaveNow, 1500);
}
async function _wbSaveNow(){
  clearTimeout(WB._sv);
  if(!canLLM()||WB._saving||!(WB.ids&&WB.ids.length)) return;
  WB._saving=true;
  try{
    const res=await fetch(withToken('/brain/workbench/save'),{method:'POST',headers:authHeaders(true),credentials:'same-origin',
      body:JSON.stringify({workbench_id:WB.serverId||undefined, name:WB.name||undefined, descriptor:wbDescriptor()})});
    if(res.ok){ const d=await res.json(); const isNew=!WB.serverId;
      WB.serverId=d.workbench_id; if(!WB.name) WB.name=d.name||'';
      wbSyncName(); wbSavedFlash(); _wbList=null;
      if(isNew) histAdd('wb', {wbid:WB.serverId}, WB.name||'Workbench');
      if(sidePanel==='collection') renderWorkbenches(true); }
  }catch(e){}
  WB._saving=false;
}
function _wbAdjCfgByKey(k){
  for(const t in WB_ADJUST){ const c=WB_ADJUST[t]; if(c.key===k && !c.local) return c; }
  return null;
}
// Consume the saved descriptor once the dataset stream lands. Staged: full-pages source mode and
// LLM-derived columns each re-stream (wbStream's done brings us back here); the final pass applies
// the map toggles, filters, per-widget adjust params, insights text and the active tab.
function _wbApplyRestore(){
  const d=WB._restore; if(!d) return;
  if(d.sourceMode==='full' && (WB.sourceMode||'nodes')!=='full'){
    WB._restore=Object.assign({}, d, {sourceMode:'nodes'});
    wbSetSource('full'); return;
  }
  if(d.derived && Object.keys(d.derived).length){
    WB.derived=Object.assign({}, d.derived); WB.derivedMeta=Object.assign({}, d.derivedMeta||{});
    WB._restore=Object.assign({}, d, {derived:null});
    try{ wbRenderDerCols(); }catch(e){}
    wbReload(); return;
  }
  WB._restore=null;
  if(d.mapColor && d.mapColor!=='cluster'){ WB.mapColor=d.mapColor; WB.mapColorUserSet=true;
    document.querySelectorAll('.wbseg[data-color]').forEach(x=>x.classList.toggle('on', x.getAttribute('data-color')===d.mapColor)); }
  if(d.mapProj && d.mapProj!=='pca'){ WB.mapProj=d.mapProj;
    document.querySelectorAll('.wbseg[data-proj]').forEach(x=>x.classList.toggle('on', x.getAttribute('data-proj')===d.mapProj)); }
  if(d.mapSize) WB.mapSize=+d.mapSize||null;
  if(d.scX) WB.scX=d.scX; if(d.scY) WB.scY=d.scY; if(d.scSize) WB.scSize=+d.scSize||null;
  if(d.tableFilter && d.tableFilter.length) WB.tableFilter=d.tableFilter.slice();
  if(d.checkSel && d.checkSel.length) WB.checkSel=new Set(d.checkSel);
  WB.adjust=Object.assign({}, d.widgetParams||{});
  Object.keys(WB.adjust).forEach(k=>{ const cfg=_wbAdjCfgByKey(k); if(cfg){ try{ wbAdjustRecompute(cfg, WB.adjust[k]); }catch(e){} } });
  if(d.insReport){ WB.insReport=d.insReport;
    const ir=wbEl('wbinsreport'); if(ir) ir.innerHTML=mdLite(d.insReport);
    const ie=wbEl('wbinsexport'); if(ie) ie.style.display='';
    const ig=wbEl('wbinsgo'); if(ig) ig.textContent='✦ Regenerate'; }
  if(d.predLabels && d.predLabels.length) WB.predLabels=d.predLabels.slice();
  if(d.predTags) WB.predTags=Object.assign({}, d.predTags);
  if(d.tab) setTimeout(()=>{ try{ const tb=document.querySelector('.wbtab[data-tab="'+d.tab+'"]');
    if(tb && !tb.classList.contains('disabled')) wbShowTab(d.tab); }catch(e){} }, 150);
  const saved=(d.dual?(((d.dual[d.side||'a']||{}).ids)||[]):(d.ids||[])).length;
  const got=((WB.data.table&&WB.data.table.rows)||[]).length;
  setStat('workbench restored'+((saved&&got&&got<saved)?(' — '+got+' of '+saved+' nodes still available'):''));
  wbAutoSave();
}
async function wbOpenSaved(id){
  if(!canLLM()){ gateLLM(); return; }
  setStat('loading workbench…');
  let d=null;
  try{ const r=await fetch(withToken('/brain/workbench/'+id),{headers:authHeaders(),credentials:'same-origin'});
    if(r.ok) d=await r.json(); }catch(e){}
  if(!d||!d.descriptor){ setStat('could not load that workbench'); return; }
  const desc=d.descriptor;
  const ids=desc.dual?(((desc.dual[desc.side||'a']||{}).ids)||[]):(desc.ids||[]);
  if(!ids.length){ setStat('this workbench is empty — delete it from the list'); return; }
  if(desc.dual){ WB.dual={a:{ids:(desc.dual.a.ids||[]).slice(), name:desc.dual.a.name||'A', collId:desc.dual.a.collId||null},
                          b:{ids:(desc.dual.b.ids||[]).slice(), name:desc.dual.b.name||'B', collId:desc.dual.b.collId||null}};
    WB.side=desc.side||'a'; }
  else { WB.dual=null; WB.side=null; }
  ensureLoaded(ids).catch(()=>{});
  WB._restore=desc;
  _wbBoot(ids.slice());
  WB.serverId=d.workbench_id; WB.name=d.name||''; wbSyncName();
}
async function wbFetchList(force){
  if(_wbList && !force) return _wbList;
  if(!canLLM()) return [];
  try{ const r=await fetch(withToken('/brain/workbench/list'),{headers:authHeaders(),credentials:'same-origin'});
    if(r.ok) _wbList=((await r.json()).items)||[]; }catch(e){}
  return _wbList||[];
}
async function renderWorkbenches(force){
  const host=document.getElementById('wbsavedbox'); if(!host) return;
  const items=await wbFetchList(force);
  const host2=document.getElementById('wbsavedbox'); if(!host2) return;   // panel switched mid-fetch
  if(!items.length){ host2.innerHTML=''; return; }
  host2.innerHTML='<h4 style="margin-top:16px">Workbenches · '+items.length+'</h4>'
    +items.map(w=>{ const t=Date.parse(String(w.updated_at||'').replace(' ','T'));
      return '<div class="clrow wbsrow" data-id="'+esc(w.workbench_id)+'" title="'+esc(w.name||'Workbench')+'">'
      +_svg(_P.analyze,14)+'<span class="hlbl">'+esc(clip(w.name||'Workbench',30))+'</span>'
      +'<span class="cc">'+(w.node_count||0)+' · '+histAgo(isNaN(t)?nowMs():t)+'</span>'
      +'<span class="crm wbsdel" title="Delete this workbench" data-id="'+esc(w.workbench_id)+'">✕</span></div>'; }).join('');
  host2.querySelectorAll('.wbsrow').forEach(el=>el.addEventListener('click',e=>{
    if(e.target.classList.contains('wbsdel')){ e.stopPropagation(); wbDeleteSaved(e.target.getAttribute('data-id')); return; }
    wbOpenSaved(el.getAttribute('data-id')); }));
}
async function wbDeleteSaved(id){
  try{ await fetch(withToken('/brain/workbench/'+id),{method:'DELETE',headers:authHeaders(),credentials:'same-origin'}); }catch(e){}
  if(WB.serverId===id){ WB.serverId=null; WB.name=''; wbSyncName(); }
  _wbList=null; renderWorkbenches(true); setStat('workbench deleted');
}
// Per-widget interpretation — stream a grounded explanation of the ACTIVE widget into the box under the header.
// ---- Adjust (free, zero-LLM): recompute the current widget with typed params — chart manipulation
// without a token. Grammar: "k=5" (clusters/topics), "top=40" (keywords), "group by domain|topic|
// origin|cluster" (relationships/box/violin/sentiment/feature-rank). Works for EVERYONE.
const WB_ADJUST={clusters:{key:'clusters',params:['k'],hint:'k=5 (number of groups)'},
  silhouette:{key:'clusters',params:['k'],hint:'k=5 (number of groups)'},
  topics:{key:'topics',params:['k'],hint:'k=6 (number of themes)'},
  keywords:{key:'keywords',params:['top'],hint:'top=40 (how many terms)'},
  wordcloud:{key:'keywords',params:['top'],hint:'top=60 (how many words)'},
  rel:{key:'relationships',params:['group_by'],hint:'group by domain / topic / origin'},
  box:{key:'box',params:['group_by'],hint:'group by domain / topic / origin'},
  violin:{key:'violin',params:['group_by'],hint:'group by domain / topic / origin'},
  sentiment:{key:'sentiment',params:['group_by'],hint:'group by domain / topic / origin'},
  featrank:{key:'feature_rank',params:['group_by'],hint:'group by domain / topic / origin'},
  // Client-computed cross-tabs: Adjust re-renders LOCALLY (no server recompute) — `local` names the
  // apply handler, `fields` the values a field param may take (derived columns added at parse time).
  pivot:{key:'pivot',local:'pivot',params:['rows','cols'],fields:['cluster','domain','origin','topic'],derived:true,hint:'topic by domain · rows topic · cols domain'},
  mosaic:{key:'mosaic',local:'mosaic',params:['split','by'],fields:['cluster','domain','origin','topic'],derived:true,hint:'split cluster by domain'},
  sieve:{key:'sieve',local:'sieve',params:['rows','cols'],fields:['cluster','domain','origin','topic'],hint:'cluster by domain · rows topic'},
  venn:{key:'venn',local:'venn',params:['field'],fields:['entities','cluster','domain','topic'],hint:'compare entities / cluster / domain / topic'},
  // Chart settings for the Embedding Map + Scatter: plain TEXT commands ("color by topic",
  // "projection tsne", "x recency", "point size 14") apply INSTANTLY client-side (free, zero-LLM);
  // any other wording falls through to the paid LLM — same bar, same flow as every widget.
  map:{key:'map',local:'map',params:['color','proj','size'],
    enums:{color:['cluster','km','comm','topic','dbscan','gmm','sent'],
           proj:['pca','mds','tsne','isomap','lle','spectral'],size:'num'},
    hint:'color by topic · projection tsne · point size 14 · or ask “points about X” to highlight'},
  scatter:{key:'scatter',local:'scatter',params:['x','y','size'],
    fields:['authority','centrality','degree','text_len','ent_count','recency','age_days','sentiment'],
    enums:{size:'num'},
    hint:'x recency · y authority · text_len vs recency · point size 12 · or ask “points about X”'},
  // Statistics & Inference: the dropdown pickers are the primary UX; this bar lets paid users STEER in
  // words ("regress authority on centrality and degree", "logistic", "forecast 6 months theil-sen",
  // "t-test authority by stance"). No client grammar — free-text falls straight through to the paid LLM
  // (/analyze/adjust), which the server validates against the manifest before any recompute.
  forecast:{key:'forecast',params:['series','method','horizon','agg','time_field'],hint:'forecast 6 months · theil-sen · series authority'},
  regression:{key:'regression',params:['outcome','predictors','method'],hint:'regress authority on centrality, degree · logistic'},
  signif:{key:'signif',params:['test','outcome','group_by','row_field','col_field','x','y'],hint:'t-test authority by stance · anova · chi-square domain by cluster · correlate centrality and authority'},
  causal:{key:'causal',params:['method','treatment','outcome','covariates'],hint:'effect of stance on authority adjusting for centrality · matching · diff in diff'},
  abtest:{key:'abtest',params:['group_by'],hint:'compare A vs B (open the dual Workbench)'}};
// Natural phrasings work too: number WORDS become digits ("ten groups" → "10 groups") and
// "k-means", "make it N clusters", "clusters = N" all parse — not just the strict "k=5" form.
const _WBNUM={one:1,two:2,three:3,four:4,five:5,six:6,seven:7,eight:8,nine:9,ten:10,eleven:11,twelve:12,
  thirteen:13,fourteen:14,fifteen:15,sixteen:16,seventeen:17,eighteen:18,nineteen:19,twenty:20,
  thirty:30,forty:40,fifty:50,sixty:60,eighty:80,hundred:100};
function _wbWordsToDigits(text){ return String(text||'').replace(/\\b(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|eighty|hundred)\\b/gi, m=>_WBNUM[m.toLowerCase()]); }
function wbAdjustParse(text, cfg){
  text=_wbWordsToDigits(text);
  const params={}; let m;
  if(cfg.params.indexOf('k')>=0 && (
      (m=text.match(/\\bk\\s*=?\\s*(\\d{1,2})\\b/i)) ||
      (m=text.match(/k[\\s-]*means?\\D{0,14}?(\\d{1,2})/i)) ||
      (m=text.match(/(\\d{1,2})\\s*(?:clusters|groups|topics|themes|buckets|segments)/i)) ||
      (m=text.match(/(?:clusters|groups|topics|themes|buckets|segments)\\D{0,12}?(\\d{1,2})/i)) )) params.k=+m[1];
  if(cfg.params.indexOf('top')>=0 && (
      (m=text.match(/\\btop\\s*=?\\s*(\\d{1,3})\\b/i)) ||
      (m=text.match(/(\\d{1,3})\\s*(?:terms|words|keywords)/i)) ||
      (m=text.match(/(?:show|first|limit)\\D{0,8}?(\\d{1,3})/i)) )) params.top=+m[1];
  if(cfg.params.indexOf('group_by')>=0 && (m=text.match(/group(?:ed)?\\s*(?:by)?\\s+([A-Za-z_]+)/i))) params.group_by=m[1].toLowerCase();
  // Cross-tab FIELD params (pivot/sieve rows+cols, mosaic split+by, venn field). A candidate word
  // only counts when it resolves to a real field of this widget (incl. derived columns) — so free
  // prose never accidentally re-renders the chart.
  const fld=w=>_wbAdjField(w, cfg);
  if(cfg.params.indexOf('rows')>=0){
    if((m=text.match(/\\brows?\\s*[:=]?\\s*(?:by\\s+)?([A-Za-z_]+)/i)) && fld(m[1])) params.rows=fld(m[1]);
    if((m=text.match(/\\bcol(?:umn)?s?\\s*[:=]?\\s*(?:by\\s+)?([A-Za-z_]+)/i)) && fld(m[1])) params.cols=fld(m[1]);
    if(!params.rows && !params.cols && (m=text.match(/([A-Za-z_]+)\\s+(?:by|vs|versus|x|×)\\s+([A-Za-z_]+)/i)) && fld(m[1]) && fld(m[2])){ params.rows=fld(m[1]); params.cols=fld(m[2]); }
  }
  if(cfg.params.indexOf('split')>=0){
    if((m=text.match(/\\bsplit\\s*[:=]?\\s*(?:by\\s+)?([A-Za-z_]+)/i)) && fld(m[1])) params.split=fld(m[1]);
    if((m=text.match(/([A-Za-z_]+)\\s+by\\s+([A-Za-z_]+)/i)) && fld(m[1]) && fld(m[2])){ params.split=fld(m[1]); params.by=fld(m[2]); }
    else if((m=text.match(/\\bby\\s+([A-Za-z_]+)/i)) && fld(m[1])) params.by=fld(m[1]);
  }
  if(cfg.params.indexOf('field')>=0){
    if((m=text.match(/\\b(?:compare|venn|field|of|by|use)\\s+([A-Za-z_]+)/i)) && fld(m[1])) params.field=fld(m[1]);
    else { const w=(text.match(/[A-Za-z_]+/g)||[]).map(fld).filter(Boolean); if(w.length===1) params.field=w[0]; }
  }
  // Chart-settings params (Embedding Map / Scatter): colour-by, projection, axis fields, point size.
  if(cfg.enums){
    if(cfg.params.indexOf('color')>=0){
      if((m=text.match(/colou?r(?:ed)?(?:\\s*(?:by|=|:))?\\s+([A-Za-z-]+)/i))){
        const v=_wbAdjEnum(m[1], cfg.enums.color); if(v) params.color=v; }
      // Bare algorithm names also set the colour-by — "k means", "communities", "topics",
      // "dbscan" typed alone (no "color by" prefix) still recolour the map.
      if(!params.color){ const words=(text.toLowerCase().replace(/k[\\s-]*means/g,'kmeans').match(/[a-z]+/g)||[]);
        for(const w of words){ const v=_wbAdjEnum(w, cfg.enums.color); if(v){ params.color=v; break; } } }
    }
    if(cfg.params.indexOf('proj')>=0 && (m=text.match(/\\b(pca|mds|t-?sne|isomap|lle|spectral)\\b/i)))
      params.proj=m[1].toLowerCase().replace('-','');
    if(cfg.enums.size && ((m=text.match(/\\b(?:point|dot|symbol)[\\s-]*size\\s*[:=]?\\s*(\\d{1,2})\\b/i)) ||
        (m=text.match(/\\bsize\\s*[:=]?\\s*(\\d{1,2})\\b/i)) ||
        (m=text.match(/\\b(?:points|dots)\\D{0,12}?(\\d{1,2})\\b/i)))) params.size=+m[1];
  }
  if(cfg.params.indexOf('x')>=0){
    if((m=text.match(/\\bx(?:[ -]?axis)?\\s*[:=]?\\s*([A-Za-z_]+)/i)) && fld(m[1])) params.x=fld(m[1]);
    if((m=text.match(/\\by(?:[ -]?axis)?\\s*[:=]?\\s*([A-Za-z_]+)/i)) && fld(m[1])) params.y=fld(m[1]);
    if(!params.x && !params.y && (m=text.match(/([A-Za-z_]+)\\s+(?:vs|versus|against)\\s+([A-Za-z_]+)/i)) && fld(m[1]) && fld(m[2])){ params.y=fld(m[1]); params.x=fld(m[2]); }
  }
  return Object.keys(params).length?params:null;
}
// Resolve a word to one of the widget's fields (tolerant of plural/singular + derived columns).
function _wbAdjField(w, cfg){
  if(!w) return null; w=String(w).toLowerCase();
  const cands=(cfg.fields||[]).concat(cfg.derived?Object.keys(WB.derived||{}).map(x=>String(x).toLowerCase()):[]);
  for(const c of cands){ if(c===w || c===w+'s' || c+'s'===w || (c==='entities'&&(w==='entity'||w==='entitie'))) return c; }
  return null;
}
// Resolve a word to one of a chart-setting's allowed values (tolerant of natural synonyms:
// "k-means"→km, "communities"→comm, "sentiment"→sent).
function _wbAdjEnum(w, list){ if(!w||!list) return null; w=String(w).toLowerCase().replace(/-/g,'');
  const syn={kmeans:'km',means:'km',community:'comm',communities:'comm',sentiment:'sent',
    topics:'topic',clusters:'cluster',graph:'cluster',mixture:'gmm',mixtures:'gmm'};
  w=syn[w]||w; return list.indexOf(w)>=0?w:null; }
// Local apply handlers for the client-computed cross-tabs — set the pane's field state and re-render.
const _WB_ADJ_LOCAL={
  pivot:p=>{ const el=wbEl('wb-pivot'); if(!el) return false; let ch=false;
    if(p.rows){ el._rf=p.rows; ch=true; } if(p.cols){ el._cf=p.cols; ch=true; }
    if(ch) wbRenderPivot(); return ch; },
  mosaic:p=>{ const el=wbEl('wb-mosaic'); if(!el) return false; let ch=false;
    if(p.split){ el._a=p.split; ch=true; } if(p.by){ el._b=p.by; ch=true; }
    if(ch) wbRenderMosaic(); return ch; },
  sieve:p=>{ const el=wbEl('wb-sieve'); if(!el) return false; let ch=false;
    if(p.rows){ el._a=p.rows; ch=true; } if(p.cols){ el._b=p.cols; ch=true; }
    if(ch) wbRenderSieve(); return ch; },
  venn:p=>{ const el=wbEl('wb-venn'); if(!el||!p.field) return false; el._field=p.field; wbRenderVenn(); return true; },
  // Embedding Map settings — colour-by / projection only apply when that layer is actually
  // computed for this dataset (same availability rule as the segmented buttons).
  map:p=>{ let ch=false;
    if(p.color){ const av={cluster:true, km:!!(WB.data.clusters&&WB.data.clusters.available), comm:!!WB.data.communities,
        topic:!!WB.data.topics, dbscan:!!(WB.data.dbscan&&WB.data.dbscan.available),
        gmm:!!(WB.data.gmm&&WB.data.gmm.available), sent:!!WB.data.sentiment};
      if(av[p.color]){ WB.mapColor=p.color; WB.mapColorUserSet=true;
        document.querySelectorAll('.wbseg[data-color]').forEach(x=>x.classList.toggle('on', x.getAttribute('data-color')===p.color)); ch=true; } }
    if(p.proj && (p.proj==='pca' || (((WB.data['proj_'+p.proj]||{}).points)||[]).length)){ WB.mapProj=p.proj;
      document.querySelectorAll('.wbseg[data-proj]').forEach(x=>x.classList.toggle('on', x.getAttribute('data-proj')===p.proj)); ch=true; }
    if(p.size){ WB.mapSize=p.size; ch=true; }
    if(ch){ wbRenderMap(); if(typeof wbAutoSave==='function') wbAutoSave(); } return ch; },
  // Scatter settings — axis fields validated against the live field list by the parser/recompute.
  scatter:p=>{ const el=wbEl('wb-scatter'); if(!el) return false; let ch=false;
    if(p.x){ el._x=p.x; WB.scX=p.x; ch=true; }
    if(p.y){ el._y=p.y; WB.scY=p.y; ch=true; }
    if(p.size){ WB.scSize=p.size; ch=true; }
    if(ch){ wbRenderScatter(); if(typeof wbAutoSave==='function') wbAutoSave(); } return ch; }};
// Say what happened RIGHT AT the Adjust bar — the bottom status line alone read as "nothing happened".
function wbAdjustFlash(msg, ok){
  setStat(msg);
  const bar=wbEl('wbadjbar'); if(!bar) return;
  let h=wbEl('wbadjhint');
  if(!h){ h=document.createElement('span'); h.id='wbadjhint'; bar.appendChild(h); }
  h.style.cssText='font-size:12px;font-weight:700;margin-left:6px;white-space:nowrap;color:'+(ok?'#1f9d6b':'#b25b00');
  h.textContent=msg;
  clearTimeout(h._t); h._t=setTimeout(()=>{ h.textContent=''; }, 5200);
}
async function wbAdjustRecompute(cfg, params){
  // Client-computed cross-tabs re-render locally — instant, no server call.
  if(cfg.local){
    // A value from the LLM fallback still has to be valid for THIS widget (it may name a derived
    // column that was deleted, or hallucinate) — validate before applying: enum settings against
    // their allowed list, sizes clamped to a sane range, field names against the live field set.
    const ok={}; for(const k in params){ const v=params[k];
      if(cfg.enums && cfg.enums[k]==='num'){ const n=Math.round(+String(v).replace(/[^\\d.]/g,'')); if(n>=4&&n<=32) ok[k]=n; }
      else if(cfg.enums && cfg.enums[k]){ const e=_wbAdjEnum(v, cfg.enums[k]); if(e) ok[k]=e; }
      else { const f=_wbAdjField(v, cfg); if(f) ok[k]=f; } }
    if(Object.keys(ok).length && _WB_ADJ_LOCAL[cfg.local] && _WB_ADJ_LOCAL[cfg.local](ok)){
      wbAdjustFlash('✓ '+Object.keys(ok).map(k=>k+'='+ok[k]).join(' · '), true); return true; }
    wbAdjustFlash('could not apply — try: '+cfg.hint, false); return false;
  }
  setStat('recomputing…');
  try{
    const res=await fetch(withToken('/brain/analyze/widget'),{method:'POST',headers:authHeaders(true),credentials:'same-origin',
      body:JSON.stringify(Object.assign(wbTarget(), {key:cfg.key, params:params}))});
    const d=await res.json();
    if(d&&d.payload){ WB.data[cfg.key]=d.payload; wbRender(WB.tab);
      WB.adjust=WB.adjust||{}; WB.adjust[cfg.key]=Object.assign({}, WB.adjust[cfg.key]||{}, params);   // saved-workbench state
      if(typeof wbAutoSave==='function') wbAutoSave();
      wbAdjustFlash('✓ recomputed · '+Object.keys(params).map(k=>k+'='+params[k]).join(' · '), true); return true; }
  }catch(e){}
  wbAdjustFlash('could not recompute — try: '+cfg.hint, false); return false;
}
async function wbAdjustApply(text){
  const cfg=WB_ADJUST[WB.tab]; if(!cfg) return false;
  const params=wbAdjustParse(text||'', cfg); if(!params) return false;
  await wbAdjustRecompute(cfg, params); return true;   // it WAS a command; don't fall through to the LLM
}
// Paid fallback: wording the free grammar rejected goes to the LLM, which maps it onto the widget's
// recompute params ("split these into ten groups by website" → {k:10, group_by:'domain'}) — then the
// SAME zero-LLM recompute runs. One small metered call; free users just see the grammar hint.
async function wbAdjustLLM(text){
  const cfg=WB_ADJUST[WB.tab]; if(!cfg) return false;
  wbAdjustFlash('✦ asking AI to read that…', true);
  try{
    const res=await fetch(withToken('/brain/analyze/adjust'),{method:'POST',headers:authHeaders(true),credentials:'same-origin',
      body:JSON.stringify({key:cfg.key, text:text, allowed:cfg.params})});
    if(res.status===402){ if(typeof openUpsell==='function') openUpsell(); wbAdjustFlash('AI adjust needs a plan — try: '+cfg.hint, false); return false; }
    const d=await res.json(), params=(d&&d.params)||{};
    if(Object.keys(params).length) return await wbAdjustRecompute(cfg, params);
  }catch(e){}
  wbAdjustFlash('couldn’t map that to this chart — try: '+cfg.hint, false); return false;
}
// Semantic point highlight on the Embedding Map / Scatter: a natural-language question ("shoes
// that work in both summer and winter") is scored against the brain via the SAME free graph/search
// endpoint; every point in this workbench that matches lights up, the rest dim. Zero LLM. Clearing
// is a click on the status chip (or applying any chart setting / running a new query).
async function wbChartQuery(text){
  wbAdjustFlash('finding points matching “'+clip(text,32)+'”…', true);
  try{
    const r=await fetch(withToken(searchUrl(text)),{credentials:'same-origin'}); const d=await r.json();
    const sc=(d&&d.scores)||{};
    const ids=new Set((WB.ids||[]).map(String));
    const hits=Object.keys(sc).filter(id=>ids.has(String(id)));
    if(!hits.length){ WB.queryHi=null; wbAdjustFlash('no points here matched “'+clip(text,30)+'”', false);
      if(WB.tab==='scatter') wbScatterChart(); else wbRenderMap(); return true; }
    WB.queryHi=new Set(hits); WB.queryHiText=text;
    if(WB.tab==='scatter') wbScatterChart(); else wbRenderMap();
    wbAdjustFlash('✓ '+hits.length+' points match “'+clip(text,28)+'” · click to clear', true);
  }catch(e){ wbAdjustFlash('could not run that query', false); }
  return true;
}
function wbClearQueryHi(){ if(!WB.queryHi) return; WB.queryHi=null; WB.queryHiText='';
  if(WB.tab==='scatter') wbScatterChart(); else if(WB.tab==='map') wbRenderMap(); }
// Persistent highlight status + Clear on the map/scatter sel-line (survives the 5s flash timeout).
function wbHiStatus(selId){ const el=wbEl(selId); if(!el) return;
  if(!WB.queryHi){ if(el._hi){ el.innerHTML=''; el._hi=false; } return; }
  el._hi=true; el.innerHTML='◎ '+WB.queryHi.size+' match “'+esc(clip(WB.queryHiText||'',30))+'” <a id="'+selId+'clr">Clear</a>';
  const c=wbEl(selId+'clr'); if(c) c.onclick=()=>wbClearQueryHi(); }
// Per-point emphasis when a semantic-query highlight is active: matched points keep full colour +
// grow a little; the rest fade back. Returns {itemStyle,symbolSize} to spread onto a data point.
function _wbHiStyle(id, baseSize){
  const hi=WB.queryHi; if(!hi) return {};
  return hi.has(String(id)) ? {symbolSize:baseSize+4} : {itemStyle:{opacity:0.12}};
}
// ---- Interpret → an ongoing conversation about the widget (paid). The first click explains the
// chart; then a chat input takes follow-up questions (grounded in the same widget data + the prior
// turns) AND the zero-LLM Adjust commands — "k=5" recomputes instantly without spending a token.
async function wbInterpret(){
  if(!gateLLM()) return;
  const tab=WB.tab, key=WB_INTERP_KEY[tab]; if(!key){ setStat('this view has no AI interpretation'); return; }
  const box=wbEl('wbinterpbox'), body=wbEl('wbinterpbody'), ttl=wbEl('wbinterptitle');
  if(box) box.style.display=''; if(ttl) ttl.textContent='✦ Interpreting '+(wbEl('wbphtitle')?wbEl('wbphtitle').textContent:tab)+'…';
  WB.interpKey=key; WB.interpThread=[];
  const adjHint=WB_ADJUST[tab]?(' — or adjust the chart: '+WB_ADJUST[tab].hint):'';
  if(body) body.innerHTML='<div id="wbinterpmain" class="wbinterpturn"><span class="wbempty" style="padding:0">Reading the result…</span></div>'
    +'<div id="wbinterpthread"></div>'
    +'<div class="wbinterprow"><input id="wbinterpq" placeholder="Ask a follow-up'+adjHint+'" autocomplete="off"><button id="wbinterpsend" title="Send">↑</button></div>';
  const main=wbEl('wbinterpmain');
  const inp=wbEl('wbinterpq'), snd=wbEl('wbinterpsend');
  if(snd) snd.addEventListener('click', wbInterpSend);
  if(inp) inp.addEventListener('keydown',e=>{ if(e.key==='Enter'){ e.preventDefault(); wbInterpSend(); } });
  let txt='', started=false; const payload=wbInterpPayload(key);
  try{
    await wbSSE('/brain/analyze/interpret', {ids:WB.ids, key:key, payload:payload}, d=>{ const t=d.type;
      if(t==='_http'){ if(d.status===402&&typeof openUpsell==='function') openUpsell(); if(main) main.innerHTML='<div class="wbempty" style="padding:6px 0">Could not interpret (HTTP '+d.status+').</div>'; }
      else if(t==='token'){ if(!started){ started=true; if(main) main.innerHTML=''; if(ttl) ttl.textContent='✦ AI interpretation — keep asking below'; } txt+=d.text; if(main) main.innerHTML=mdLite(txt); }
      else if(t==='done'){ if(ttl) ttl.textContent='✦ AI interpretation — keep asking below'; WB.interpBase=txt; } });
  }catch(e){}
}
async function wbInterpSend(){
  const inp=wbEl('wbinterpq'), thread=wbEl('wbinterpthread'); if(!inp||!thread) return;
  const q=(inp.value||'').trim(); if(!q || WB._interpBusy) return; inp.value='';
  // 1) chart-manipulation command? → instant zero-LLM recompute, no tokens
  if(WB_ADJUST[WB.tab] && wbAdjustParse(q, WB_ADJUST[WB.tab])){
    const ok=await wbAdjustApply(q);
    if(ok){ const sys=document.createElement('div'); sys.className='wbinterp-sys'; sys.textContent='⚙ '+q+' — chart updated (no AI tokens used)';
      thread.appendChild(sys); thread.scrollIntoView&&sys.scrollIntoView({block:'nearest'}); return; }
  }
  // 2) LLM follow-up grounded in the CURRENT widget data + compact prior turns
  if(!gateLLM()) return;
  WB._interpBusy=true;
  const u=document.createElement('div'); u.className='wbinterp-u'; u.textContent=q; thread.appendChild(u);
  const b=document.createElement('div'); b.className='wbinterpturn'; b.innerHTML='<span class="wbempty" style="padding:0">Thinking…</span>'; thread.appendChild(b);
  b.scrollIntoView({block:'nearest'});
  const hist=(WB.interpThread||[]).slice(-2).map(t=>'Q: '+t.q+'\\nA: '+(t.a||'').slice(0,400)).join('\\n');
  const question=(hist?('Earlier follow-ups:\\n'+hist+'\\n\\n'):'')+'Follow-up question: '+q;
  const key=WB.interpKey||WB_INTERP_KEY[WB.tab];
  let txt='', started=false;
  try{
    await wbSSE('/brain/analyze/interpret', {ids:WB.ids, key:key, payload:wbInterpPayload(key), question:question}, d=>{ const t=d.type;
      if(t==='_http'){ if(d.status===402&&typeof openUpsell==='function') openUpsell(); b.innerHTML='<span class="wbempty" style="padding:0">Could not answer (HTTP '+d.status+').</span>'; }
      else if(t==='token'){ if(!started){ started=true; b.innerHTML=''; } txt+=d.text; b.innerHTML=mdLite(txt); }
      else if(t==='done'){ (WB.interpThread=WB.interpThread||[]).push({q:q, a:txt}); } });
  }catch(e){}
  WB._interpBusy=false; b.scrollIntoView({block:'nearest'});
}
// ---- AI Informer: hover any scatter/embedding-map point → live LLM note about THAT point; lasso/
// box-select a GROUP (PCA/embedding) → the informer explains, analyses and evaluates that specific
// selection (shared theme, sub-themes/outliers, coherence + source quality). Paid. ----
let _wbInfTimer=null, _wbInfCur=null, _wbInfSelTimer=null, _wbInfSelKey=null;
function wbInformerBox(){ let b=wbEl('wbinformerbox'); if(!b){ b=document.createElement('div'); b.id='wbinformerbox'; b.className='wbinformerbox'; b.style.display='none'; document.body.appendChild(b); } return b; }
function wbToggleInformer(){ if(!canLLM()){ gateLLM(); return; }
  WB.informer=!WB.informer; const btn=wbEl('wbinformer'); if(btn) btn.classList.toggle('on', WB.informer);
  const box=wbInformerBox(); if(!WB.informer){ box.style.display='none'; _wbInfCur=null; _wbInfSelKey=null; clearTimeout(_wbInfTimer); clearTimeout(_wbInfSelTimer); }
  else { const ids=WB.tableFilter?[...WB.tableFilter]:[]; if(ids.length) wbInformerSelection(ids); }   // selection already on screen → analyse it right away
  setStat(WB.informer?'Informer on — hover a point for an AI note, or lasso/box-select a group to analyse that selection':'Informer off'); }
// Hook a scatter/map ECharts instance so hovering a data point drives the informer. Safe to call repeatedly.
function wbInformerHook(c){ if(!c) return;
  c.off('mouseover'); c.on('mouseover',p=>{ const id=p&&p.data&&p.data.id; if(id) wbInformerHover(id, p.data); }); }
function wbInformerHover(id, data){ if(!WB.informer || !canLLM() || !id || _wbInfCur===id) return;
  clearTimeout(_wbInfTimer); _wbInfTimer=setTimeout(()=>wbInformerShow(id, data), 420); }
async function wbInformerShow(id, data){
  _wbInfCur=id; const box=wbInformerBox(); box.style.display='block';
  const label=(data&&data.label) || (cy&&cy.getElementById(id).length&&cy.getElementById(id).data('label')) || 'point';
  const hd='<div class="wbinfhd">✦ '+esc(clip(label,42))+'</div>';
  WB._pointCache=WB._pointCache||{};
  if(WB._pointCache[id]){ box.innerHTML=hd+'<div class="wbinfbody">'+WB._pointCache[id]+'</div>'; return; }
  box.innerHTML=hd+'<div class="wbinfbody">Reading this point…</div>';
  let txt=''; const seq=id;
  try{
    await wbSSE('/brain/analyze/interpret', {ids:[id], key:'point'}, d=>{ if(_wbInfCur!==seq) return; const t=d.type; const b=box.querySelector('.wbinfbody');
      if(t==='_http'){ if(b) b.textContent='Unavailable ('+d.status+').'; }
      else if(t==='token'){ txt+=d.text; if(b) b.innerHTML=mdLite(txt); }
      else if(t==='done'){ WB._pointCache[id]=mdLite(txt); } });
  }catch(e){}
}
// Lasso/box selection → informer analyses THE GROUP. Debounced (brushSelected streams while the user
// drags); keyed on the id set so re-brushing the same points doesn't re-spend an LLM call.
function wbInformerSelection(ids, label){ if(!WB.informer || !canLLM()) return;
  if(!ids || !ids.length){ _wbInfSelKey=null; clearTimeout(_wbInfSelTimer); return; }
  clearTimeout(_wbInfSelTimer); _wbInfSelTimer=setTimeout(()=>_wbInfSelGo(ids.slice(0,60), label), 600); }
// Hook an aggregate chart (pivot/sieve heatmap cells, mosaic bar segments) so hovering a CELL drives
// the informer with the GROUP of nodes behind that cell. `pick(params)` → {label, ids} or null.
function wbInformerCellHook(c, pick){ if(!c) return;
  c.off('mouseover'); c.on('mouseover', p=>{ if(!WB.informer || !canLLM()) return;
    try{ const g=pick(p); if(g && g.ids && g.ids.length) wbInformerSelection(g.ids, g.label); }catch(e){} }); }
// Node ids behind one (rowField=rowVal × colField=colVal) cell of the data table.
function wbCellIds(rf, rv, cf, cv, cap){ const rows=(WB.data.table&&WB.data.table.rows)||[]; const ids=[];
  for(const r of rows){ const a=(r[rf]==null||r[rf]==='')?'—':String(r[rf]), b=(r[cf]==null||r[cf]==='')?'—':String(r[cf]);
    if(a===String(rv)&&b===String(cv)&&r.id){ ids.push(r.id); if(ids.length>=(cap||60)) break; } }
  return ids; }
async function _wbInfSelGo(ids, label){
  const seq='sel:'+(label||'')+':'+ids.length+':'+ids[0]+':'+ids[ids.length-1];
  if(_wbInfSelKey===seq) return; _wbInfSelKey=seq; _wbInfCur=null; clearTimeout(_wbInfTimer);
  const box=wbInformerBox(); box.style.display='block';
  const hd='<div class="wbinfhd">✦ '+(label?esc(clip(label,46)):('Selection — '+ids.length+' point'+(ids.length>1?'s':'')))+'</div>';
  box.innerHTML=hd+'<div class="wbinfbody">Analysing this selection…</div>';
  let txt='';
  try{
    await wbSSE('/brain/analyze/interpret', {ids:ids, key:'selection'}, d=>{ if(_wbInfSelKey!==seq) return; const b=box.querySelector('.wbinfbody');
      if(d.type==='_http'){ if(b) b.textContent='Unavailable ('+d.status+').'; }
      else if(d.type==='token'){ txt+=d.text; if(b) b.innerHTML=mdLite(txt); } });
  }catch(e){}
}
function wbPng(){
  const m={map:'wbmapchart', rel:'wbrelchart', clusters:'wbclsizechart', dendro:'wbdendrochart', distances:'wbdistchart', corr:'wbcorrchart', box:'wbboxchart', violin:'wbviochart', pivot:'wbpivotchart', radviz:'wbradvizchart', mosaic:'wbmosaicchart', sieve:'wbsievechart', sentiment:'wbsentdist', featrank:'wbfrchart', som:'wbsomchart', corresp:'wbcachart'};
  const id=m[WB.tab], c=id&&WB.charts[id];
  if(!c){ setStat('this view has no single chart to export — open Embedding Map, Relationships, Distances, Correlations or Dendrogram'); return; }
  const url=c.getDataURL({type:'png', backgroundColor:'#fff', pixelRatio:2});
  const a=document.createElement('a'); a.href=url; a.download='workbench-'+WB.tab+'.png'; a.click();
  setStat('exported the '+WB.tab+' chart as PNG');
}
(function(){ const x=wbEl('wbclose'); if(x) x.addEventListener('click', closeWorkbench);
  const fs=wbEl('wbfs'); if(fs) fs.addEventListener('click', wbToggleFs);
  // Mobile clamps the widget help to 2 lines — tapping it toggles the full text.
  const hp=wbEl('wbphhelp'); if(hp) hp.addEventListener('click', ()=>hp.classList.toggle('open'));
  const aug=wbEl('wbaug'); if(aug) aug.addEventListener('click', e=>{ e.stopPropagation(); wbAugToggle(); });
  const arl=wbEl('wbaugrel'); if(arl) arl.addEventListener('click', wbAugRelated);
  const agr=wbEl('wbauggrow'); if(agr) agr.addEventListener('click', wbAugGrow);
  document.addEventListener('click', e=>{ const pop=wbEl('wbaugpop'), wrap=wbEl('wbaugwrap');
    if(pop&&pop.classList.contains('show')&&wrap&&!wrap.contains(e.target)) pop.classList.remove('show'); });
  const csv=wbEl('wbcsv'); if(csv) csv.addEventListener('click', wbCsv);
  const png=wbEl('wbpng'); if(png) png.addEventListener('click', wbPng);
  const asd=wbEl('wbasdata'); if(asd) asd.addEventListener('click',()=>openDataFromNodes(WB.ids, WB.sourceMode));
  wbDecorateTabs();   // inject monoline icons into the sidebar tabs (once)
  document.addEventListener('keydown',e=>{ if(e.key==='Escape' && WB._maxid) wbCloseMaxChart(); });   // Esc closes a maximized chart
  const inf=wbEl('wbinformer'); if(inf) inf.addEventListener('click', wbToggleInformer);
  const ag=wbEl('wbadjgo'); if(ag) ag.addEventListener('click',()=>{ const ai=wbEl('wbadjq'); if(!ai||!ai.value.trim()) return; const t=ai.value.trim();
    wbAdjustApply(t).then(ok=>{ if(ok){ ai.value=''; return; }
      // On the map/scatter, a phrase that isn't a chart SETTING is a DATA QUESTION ("shoes for
      // summer and winter") → highlight the matching points (free, semantic). Beats a dead-end error.
      if((WB.tab==='map'||WB.tab==='scatter') && t.split(/\\s+/).length>=2){ wbChartQuery(t).then(()=>{ ai.value=''; }); return; }
      if(canLLM()) wbAdjustLLM(t).then(ok2=>{ if(ok2) ai.value=''; });        // paid: AI reads the wording
      else wbAdjustFlash('didn’t catch that — try: '+((WB_ADJUST[WB.tab]||{}).hint||'k=5'), false); }); });
  const aq=wbEl('wbadjq'); if(aq) aq.addEventListener('keydown',e=>{ if(e.key==='Enter'){ e.preventDefault(); const ag2=wbEl('wbadjgo'); if(ag2) ag2.click(); } });
  const ig=wbEl('wbinsgo'); if(ig) ig.addEventListener('click', wbInsights);
  const im=wbEl('wbinsmd'); if(im) im.addEventListener('click', wbInsMd);
  const ic=wbEl('wbinscopy'); if(ic) ic.addEventListener('click', wbInsCopy);
  const ip=wbEl('wbinsprint'); if(ip) ip.addEventListener('click', wbInsPrint);
  // LLM research layer: Ask-the-data, Derive columns, per-widget Interpret
  const akg=wbEl('wbaskgo'); if(akg) akg.addEventListener('click', wbAsk);
  const akq=wbEl('wbaskq'); if(akq) akq.addEventListener('keydown',e=>{ if(e.key==='Enter') wbAsk(); });
  const drg=wbEl('wbdergo'); if(drg) drg.addEventListener('click', wbDerive);
  const drq=wbEl('wbderq'); if(drq) drq.addEventListener('keydown',e=>{ if(e.key==='Enter') wbDerive(); });
  const itp=wbEl('wbinterp'); if(itp) itp.addEventListener('click', wbInterpret);
  const itx=wbEl('wbinterpx'); if(itx) itx.addEventListener('click',()=>{ const b=wbEl('wbinterpbox'); if(b) b.style.display='none'; });
  document.querySelectorAll('.wbtab').forEach(t=>t.addEventListener('click',()=>{ if(!t.classList.contains('disabled')) wbShowTab(t.getAttribute('data-tab')); }));
  document.querySelectorAll('.wbseg[data-color]').forEach(b=>b.addEventListener('click',()=>{ if(b.classList.contains('disabled'))return;
    WB.mapColorUserSet=true; WB.mapColor=b.getAttribute('data-color'); document.querySelectorAll('.wbseg[data-color]').forEach(x=>x.classList.toggle('on', x===b)); wbRenderMap(); wbAutoSave(); }));
  document.querySelectorAll('.wbseg[data-proj]').forEach(b=>b.addEventListener('click',()=>{ if(b.classList.contains('disabled'))return;
    WB.mapProj=b.getAttribute('data-proj'); document.querySelectorAll('.wbseg[data-proj]').forEach(x=>x.classList.toggle('on', x===b)); wbRenderMap(); wbAutoSave(); }));
  const _dsp=wbEl('wbdendrospread'); if(_dsp) _dsp.addEventListener('click',()=>{ WB.dendroSpread=!WB.dendroSpread; wbRenderDendro(); });
  document.querySelectorAll('#wbsrc .wbseg').forEach(b=>b.addEventListener('click',()=>wbSetSource(b.getAttribute('data-src'))));
  ['selworkbench2','selworkbenchM'].forEach(id=>{ const el=wbEl(id); if(el) el.addEventListener('click',()=>openWorkbench(selectedIds())); });
  const _tap=wbEl('wbmaptap'); if(_tap) _tap.addEventListener('click',()=>{ WB.tapSelect=!WB.tapSelect; _tap.classList.toggle('on', WB.tapSelect); setStat(WB.tapSelect?'Tap dots to add them to the table filter':'Tap-select off'); });
  window.addEventListener('resize',()=>{ if(wbEl('workbench').classList.contains('show')) wbResizeCharts(); });
  document.addEventListener('keydown',e=>{ if(e.key==='Escape'&&wbEl('workbench').classList.contains('show')){ const m=wbEl('wbmain'); if(m&&m.classList.contains('wb-fs')) wbToggleFs(); else closeWorkbench(); } });
})();

// ---- geolocation: region-aware serving. Two layers, AUTOMATIC, nothing shown on screen:
//   (1) IP-coarse baseline on load (city/country, no consent needed).
//   (2) Precise upgrade: auto-request the browser Geolocation API → exact city/road. The browser
//       remembers a granted permission, so for a returning/granted user this is SILENT + instant (no
//       prompt, like Google reusing OS/account consent); a brand-new browser sees ONE native prompt;
//       denial just keeps the IP baseline. Precise (source='gps') wins and is never clobbered by the
//       IP heartbeat. ----
let GEO=null;
try{ GEO=JSON.parse(localStorage.getItem('sb_geo')||'null'); }catch(e){ GEO=null; }
function geoNear(){ if(!GEO||GEO.source==='none') return '';
  // full available precision: suburb (GPS fix / set neighbourhood) → city → country, so an
  // implicit-local grow searches "daycare Findlay Creek Ottawa" rather than city-wide. Road
  // level stays out — street names over-constrain a web query.
  const out=[]; [GEO.suburb,GEO.city,GEO.country].forEach(b=>{ if(b&&out.indexOf(b)<0) out.push(b); });
  return out.slice(0,3).join(' '); }                                  // e.g. "Findlay Creek Ottawa Canada"
function geoNearParam(){ const n=geoNear(); let s=n?('&near='+encodeURIComponent(n)):'';
  // browser-set country → engine region bias for grow/deep-research (server prefers profile > gcc > IP)
  if(GEO&&GEO.source!=='none'&&GEO.country_code) s+='&gcc='+encodeURIComponent(GEO.country_code);
  return s; }
function visitorId(){ let v=localStorage.getItem('sb_vid');
  if(!v){ v='v_'+nowMs()+'_'+Math.floor(Math.random()*1e9); localStorage.setItem('sb_vid',v); } return v; }
// Record the visit + coarse IP location (and keep a presence heartbeat so admins see "who is viewing
// now"). The POST also returns our IP location, used as the baseline — but never DOWNGRADES a precise
// GPS fix we already have.
async function track(first){
  try{ const r=await fetch(withToken('/brain/track'),{method:'POST',
      headers:authHeaders(true), credentials:'same-origin',
      body:JSON.stringify({vid:visitorId(), path:(location.pathname||'')+(location.search||''), first:!!first})});
    if(r.ok){ const d=await r.json();
      // user-set (account 'profile' / browser 'manual') always wins; otherwise the IP baseline
      // never downgrades a precise GPS fix
      if(d&&d.source!=='none' && (d.source==='profile' || !(GEO&&(GEO.source==='gps'||GEO.source==='profile'||GEO.source==='manual')))){
        GEO=d; localStorage.setItem('sb_geo',JSON.stringify(d)); } }
  }catch(e){}
}
// Auto-upgrade to exact GPS location. Silent if the permission is already granted (returning user); a
// first-time browser shows ONE native prompt; denial/timeout is a no-op (IP baseline stays).
function tryPreciseLocation(){
  if(!navigator.geolocation) return;
  if(GEO&&(GEO.source==='profile'||GEO.source==='manual')) return;   // a user-SET location outranks the device (Google behaviour)
  navigator.geolocation.getCurrentPosition(async pos=>{
    if(GEO&&(GEO.source==='profile'||GEO.source==='manual')) return;
    try{ const r=await fetch('/brain/geo',{method:'POST',headers:{'Content-Type':'application/json'},
        body:JSON.stringify({lat:pos.coords.latitude, lon:pos.coords.longitude})});
      if(r.ok){ const d=await r.json(); if(d && (d.city||d.road)){ GEO=d; localStorage.setItem('sb_geo',JSON.stringify(d)); } }
    }catch(e){}
  }, ()=>{}, {enableHighAccuracy:true, timeout:8000, maximumAge:600000});
}
async function loadGeo(){ await track(true); setInterval(()=>track(false), 60000); tryPreciseLocation(); }

// Auth boot: establish the HttpOnly cookie (embed: from the parent token; standalone: migrate any
// legacy localStorage JWT) BEFORE loading identity, so no authed request ever needs a ?token= URL.
const _authBoot = (EMBED ? embedEstablish() : migrateLegacyToken());
_authBoot.then(loadMe);
// Standalone emits no token at all (cookie-only), so it boots IMMEDIATELY — first paint stays fast.
// Embed holds its first tracked request + LOD load until the cookie is set, so nothing (not even the
// boot-time /brain/track) ever rides ?token=. (Relies on the embed iframe being SAME-ORIGIN with
// /brain — nginx proxies both on one host; if the dashboard ever moves to a different site, the
// cookie won't ride the iframe and this must be revisited.)
if(EMBED){ _authBoot.then(()=>{ loadGeo(); boot(); }); }
else { loadGeo(); boot(); }
</script></body></html>"""

