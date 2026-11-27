"""
/brain/embed — the website search-bar embed (GAP-1, moat #4).

PUBLIC surface (unauthenticated, hostile input — the audit's mandatory controls):
  GET /brain/embed/v1/search     zero-LLM cited answers over PUBLIC + explicitly-published nodes
  GET /brain/embed/v1/widget.js  the drop-in snippet (text-only rendering, Shadow DOM)
  GET /brain/embed/v1/demo       plain host page showing the widget (key format-validated)

ADMIN surface (workspace session, tenant admin only):
  POST /brain/embed/keys                 mint a publishable key (origin allowlist required)
  GET  /brain/embed/keys                 list keys (prefix only — full key shown once at mint)
  POST /brain/embed/keys/{id}/revoke
  POST /brain/embed/publish              flip metadata.embeddable on a node / whole source
  GET  /brain/embed/published            list what is currently published

Charter notes:
  * The public path NEVER reads cookies or the Authorization header — `current_principal` is not
    in its dependency chain, so a logged-in browser on the same origin cannot be silently promoted
    to a company Viewer (the neura_session auto-attach trap from the audit).
  * The key resolves to Viewer(embed_tenant_id=...) ONLY — scope is the tenant's EXPLICITLY-published
    set (metadata.embeddable=true, company-visibility, unrestricted), NOT the global public graph,
    enforced inside retrieval SQL/Qdrant filters (permissions/visibility.py), not post-filtered.
  * Read-only by construction: no grow, no miss-logging side writes except a best-effort
    sb_events usage row. Honest-empty on no match — serving, never generation.
  * Zero-LLM hot path: hybrid retrieval + extractive composition; nothing model-shaped inline.
"""
from __future__ import annotations

import re
import time
import uuid
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from loguru import logger
from pydantic import BaseModel, Field

import billing as billing_mod
import embed_store
from auth import Principal, require_login, require_editor
from config import get_settings
from database import get_knowledge_pool, get_pool
from embed_widget import DEMO_HTML_TEMPLATE, GRAPH_VIEW_HTML, WIDGET_JS
from graph.nodes import fetch_nodes_by_ids
from models import Viewer
from retrieval import highlight as highlight_mod, hybrid, sentence_index

settings = get_settings()

router = APIRouter(prefix="/brain/embed", tags=["embed"])

# Warm-answer cache (the viewer's _ANSWER_CACHE pattern): keyed by tenant + normalized query so
# tenants never share entries; TTL + hard size bound, wholesale clear on overflow. Only stores
# responses built from the embed viewer's own scope, so a hit can never widen visibility.
_CACHE: dict[str, tuple[float, dict]] = {}
_CACHE_TTL_S = 300.0
_CACHE_MAX = 512


# Client IP: only a proxy header the operator trusts counts (TRUSTED_PROXY_HEADER).
from netutil import client_ip as _client_ip  # noqa: E402

def _self_origin(request: Request) -> Optional[str]:
    """Origin this service is being served AS (proxy-aware). Lets pages we host ourselves — the
    /v1/demo page — use any key without the tenant allow-listing us. Spoofing Host+Origin off-browser
    yields only public+published data, which an attacker gets by honoring the contract anyway."""
    host = (request.headers.get("host") or "").strip().lower()
    if not host:
        return None
    proto = (request.headers.get("x-forwarded-proto") or request.url.scheme or "https").split(",")[0].strip()
    return embed_store.normalize_origin(f"{proto}://{host}")


def _cors_headers(request: Request, krow: Optional[dict]) -> dict[str, str]:
    """Echo the caller's origin ONLY when the key allows it (or it is our own origin). Never `*`,
    never credentials. Applied to error responses too so the widget can read 4xx bodies."""
    headers = {"Vary": "Origin", "X-Content-Type-Options": "nosniff",
               "Referrer-Policy": "strict-origin-when-cross-origin",
               "Cache-Control": "private, max-age=60"}
    origin = request.headers.get("origin") or ""
    cand = embed_store.normalize_origin(origin) if origin else None
    if cand and krow is not None:
        allowed = set(krow.get("allowed_origins") or [])
        if cand in allowed or cand == _self_origin(request):
            headers["Access-Control-Allow-Origin"] = origin
    return headers


def _origin_ok(request: Request, krow: dict) -> bool:
    if embed_store.origin_allowed(krow, request.headers.get("origin") or "",
                                  request.headers.get("referer") or ""):
        return True
    # Pages served from our own origin (the demo) are implicitly allowed.
    cand = embed_store.normalize_origin(request.headers.get("origin") or "")
    if cand is None:
        cand = embed_store.normalize_origin(request.headers.get("referer") or "")
    self_o = _self_origin(request)
    return bool(cand and self_o and cand == self_o)


@router.get("/v1/search")
async def embed_search(request: Request,
                       key: str = Query(..., min_length=8, max_length=80),
                       q: str = Query(..., min_length=1, max_length=300),
                       limit: int = Query(default=5)) -> JSONResponse:
    ip = _client_ip(request)
    # Per-IP pre-gate BEFORE any DB work: a public key can be scraped from the page HTML, so an
    # unknown/format-valid key must not cost a DB round-trip per request. This cap covers both the
    # unknown-key flood and the key-lookup itself. Cheap Redis incr; fails open like its siblings.
    if not await billing_mod.rate_allow(f"embedip:{ip}",
                                        per_minute=settings.sb_embed_per_minute,
                                        per_day=settings.sb_embed_daily_cap_per_ip):
        h = {"Retry-After": "60", "Vary": "Origin"}
        return JSONResponse({"error": "rate_limited"}, status_code=429, headers=h)
    krow = await embed_store.resolve_key(key)
    if not krow:
        raise HTTPException(status_code=401, detail="unknown or revoked embed key")
    cors = _cors_headers(request, krow)
    if not _origin_ok(request, krow):
        return JSONResponse({"error": "origin_not_allowed"}, status_code=403, headers=cors)
    allowed = (await billing_mod.rate_allow(f"embed:{krow['key_id']}:{ip}",
                                            per_minute=settings.sb_embed_per_minute)
               and await billing_mod.rate_allow(f"embedkey:{krow['key_id']}",
                                                per_day=settings.sb_embed_daily_cap_per_key))
    if not allowed:
        h = dict(cors)
        h["Retry-After"] = "60"
        return JSONResponse({"error": "rate_limited"}, status_code=429, headers=h)
    await embed_store.touch_key(krow["key_id"])   # throttled last_used_at bump (post-gate)

    limit = max(1, min(int(limit), 10))
    q2 = " ".join(q.split())
    empty = {"query": q2, "answer": None, "results": [], "total": 0}
    words = [w for w in q2.split() if any(c.isalpha() or c.isdigit() for c in w)]
    if len(q2) < 2 or not words:
        return JSONResponse(empty, headers=cors)

    ckey = f"{krow['tenant_id']}::{q2.lower()}::{limit}"
    hit = _CACHE.get(ckey)
    if hit and time.monotonic() - hit[0] < _CACHE_TTL_S:
        return JSONResponse(hit[1], headers=cors)

    # The ONLY place this viewer shape is built: embed scope, nothing else (see models.Viewer).
    viewer = Viewer(embed_tenant_id=str(krow["tenant_id"]))
    try:
        res = await hybrid.search(q2, viewer, top_k=max(limit, 12))
    except Exception as e:
        logger.error(f"embed search failed: {e}")
        return JSONResponse({"error": "search_unavailable"}, status_code=503, headers=cors)

    dense = res.get("dense") or {}
    lexical = set(res.get("lexical") or [])
    floor = float(settings.sb_embed_relevance_floor)
    keep = [i for i in (res.get("ranked") or [])
            if (dense.get(i) or 0.0) >= floor or i in lexical]
    if not keep:
        _cache_put(ckey, empty)
        return JSONResponse(empty, headers=cors)

    # viewer passed through — fetch_nodes_by_ids without it filters only status='active' (the
    # audit's IDOR note), and these ids feed the response body directly.
    bodies = await fetch_nodes_by_ids(keep[:12], viewer=viewer)
    keep = [i for i in keep if i in bodies]
    if not keep:
        _cache_put(ckey, empty)
        return JSONResponse(empty, headers=cors)

    sv_bulk: dict[str, Any] = {}
    try:
        sv_bulk = await sentence_index.get_sentences_bulk(keep[:12])
    except Exception:
        pass

    # Featured answer = the SINGLE best-matched node's own content (coherent), NOT a cross-node
    # stitch. Stitching several near-duplicate forum answers produced the garbled "answer" the demo
    # showed; one node reads cleanly. compose_extractive with max_sources=1 reuses the zero-LLM
    # sentence picker over just the top node.
    top = bodies[keep[0]]
    answer = None
    try:
        comp = highlight_mod.compose_extractive(
            q2, [{"qa_id": keep[0], "label": _clean_title(top),
                  "source_link": top.get("source_url"),
                  "answer": top.get("answer") or top.get("context") or "",
                  "sentence_vectors": sv_bulk.get(keep[0]) or None}],
            qvec=res.get("qvec"), max_sources=1)
        if comp and comp.get("answer"):
            answer = {"text": comp["answer"],
                      "citations": [{"id": keep[0], "label": _clean_title(top),
                                     "url": _public_url(top.get("source_url"))}]}
    except Exception as e:
        logger.warning(f"embed compose failed (serving cards only): {e}")

    results = []
    for qid in keep[:limit]:
        b = bodies[qid]
        text = b.get("answer") or b.get("context") or ""
        snippet = ""
        try:
            shl = await highlight_mod.highlight(q2, text, qvec=res.get("qvec"),
                                                sentence_vectors=sv_bulk.get(qid) or None)
            snippet = (shl or {}).get("snippet") or ""
        except Exception:
            pass
        if not snippet:
            snippet = text
        results.append({"id": qid, "title": _clean_title(b),
                        "snippet": _trim(snippet, 320),
                        "url": _public_url(b.get("source_url"))})

    payload = {"query": q2, "answer": answer, "results": results, "total": len(results)}
    _cache_put(ckey, payload)
    # Usage evidence (sb_visits discipline: append-only, best-effort, never blocks the answer).
    try:
        pool = await get_pool()
        await pool.execute(
            "INSERT INTO sb_events (event_type, query, tenant_id) VALUES ('embed_query',$1,$2::uuid)",
            q2[:300], krow["tenant_id"])
    except Exception:
        pass
    return JSONResponse(payload, headers=cors)


def _public_url(url: Optional[str]) -> Optional[str]:
    """Only http(s) URLs leave the embed as a source link. Internal-scheme sources
    (neura-post://, neura-ticket://) have no public web page — the widget links those to the
    Neura-hosted answer page instead (built client-side from the node id)."""
    u = (url or "").strip()
    return u if u.startswith("http://") or u.startswith("https://") else None


_PREFIX_RE = re.compile(r"^(comment|ticket|re|reply|answer)\s*:\s*", re.I)


def _trim(text: str, n: int) -> str:
    """Whitespace-collapse and truncate at a WORD boundary (no mid-word '…Respo' cut) with an
    ellipsis. Pure text in → pure text out; the widget still renders via textContent."""
    s = " ".join(str(text or "").split())
    if len(s) <= n:
        return s
    cut = s[:n]
    sp = cut.rfind(" ")
    return (cut[:sp] if sp > n * 0.6 else cut).rstrip() + "…"


def _clean_title(b: dict) -> str:
    """Human title for a result card. Forum/answer nodes store the answer text in `label`, which
    reads badly as a title; prefer the node's `question` (the thread/topic) when it is a distinct,
    reasonable length, else fall back to a word-trimmed label. Strips 'Comment:'/'Ticket:' prefixes."""
    q = " ".join(str(b.get("question") or "").split())
    q = _PREFIX_RE.sub("", q)
    label = _PREFIX_RE.sub("", " ".join(str(b.get("label") or "").split()))
    # A page/thread's question is the topic — use it when it's a sensible headline.
    if q and 6 <= len(q) <= 120 and q.lower() != label.lower():
        return _trim(q, 120)
    return _trim(label or q or "Untitled", 120)


def _cache_put(key: str, payload: dict) -> None:
    if len(_CACHE) >= _CACHE_MAX:
        _CACHE.clear()
    _CACHE[key] = (time.monotonic(), payload)


@router.get("/v1/widget.js")
async def widget_js() -> Response:
    return Response(WIDGET_JS, media_type="application/javascript; charset=utf-8",
                    headers={"Cache-Control": "public, max-age=3600",
                             "X-Content-Type-Options": "nosniff"})


@router.get("/v1/graph-view", response_class=HTMLResponse)
async def graph_view(key: str = Query(..., min_length=8, max_length=80)) -> HTMLResponse:
    """Hosted interactive graph page (Cytoscape), shown inside the widget via an iframe. The shell
    is static — it reads key+q from its own URL and calls the key-enforced /v1/graph for data — so
    serving it needs only a well-formed key (the data endpoint is the real gate). No origin check:
    it is a navigable/framed page, and the same-origin data fetch it makes carries the gate."""
    if not embed_store.KEY_RE.match(key.strip()):
        raise HTTPException(status_code=400, detail="malformed embed key")
    return HTMLResponse(GRAPH_VIEW_HTML, headers={"Cache-Control": "public, max-age=600",
                                                  "X-Content-Type-Options": "nosniff"})


async def _gate(request: Request, key: str, *, check_origin: bool = True):
    """Public-surface gate: per-IP pre-cap → resolve key → (optional) origin allowlist.
    `check_origin=True` for CORS DATA fetches (/graph, /search) the widget makes with an Origin
    header. `check_origin=False` for NAVIGABLE pages (/answer): a user clicking a result opens a
    top-level navigation, which carries NO Origin header (and Referer may be stripped), so an origin
    check there would wrongly 403 every click. Such pages are gated by the key + published-only scope
    alone — they only ever show already-published content, so the key is the right (and sufficient)
    guard. Returns (krow, cors) or raises."""
    ip = _client_ip(request)
    if not await billing_mod.rate_allow(f"embedip:{ip}", per_minute=settings.sb_embed_per_minute,
                                        per_day=settings.sb_embed_daily_cap_per_ip):
        raise HTTPException(status_code=429, detail="rate_limited")
    krow = await embed_store.resolve_key(key)
    if not krow:
        raise HTTPException(status_code=401, detail="unknown or revoked embed key")
    if check_origin and not _origin_ok(request, krow):
        raise HTTPException(status_code=403, detail="origin_not_allowed")
    return krow, _cors_headers(request, krow)


@router.get("/v1/graph")
async def embed_graph(request: Request,
                      key: str = Query(..., min_length=8, max_length=80),
                      q: Optional[str] = Query(default=None, max_length=300),
                      ids: Optional[str] = Query(default=None, max_length=2000),
                      limit: int = Query(default=40)) -> JSONResponse:
    """Emit the knowledge GRAPH for a SEARCH — the result nodes (+ edges among them), each carrying a
    CONTRIBUTION score so the viewer can size nodes by importance, mirroring the main search graph.
    Node set (embed-scoped, re-validated through the viewer — never widened beyond the published set):
      * `ids` given → exactly those result nodes (what the widget passes after a search);
      * else `q`    → the query's result set (same rank + relevance floor as /v1/search);
      * else        → the whole published set (initial/full view).
    Contribution `score` (0..1, normalized): query relevance (dense cosine, exact hits floored) when a
    query is present, blended with the node's graph centrality/pagerank; edge degree as the fallback so
    a hub still reads as important with no query. Edges carry their weight `score`."""
    krow, cors = await _gate(request, key)
    viewer = Viewer(embed_tenant_id=str(krow["tenant_id"]))
    limit = max(4, min(int(limit), 60))
    q2 = " ".join(q.split()) if q and q.strip() else ""

    dense: dict[str, float] = {}
    lexical: set = set()
    if q2:
        try:
            res = await hybrid.search(q2, viewer, top_k=max(limit, 12))
            dense = res.get("dense") or {}
            lexical = set(res.get("lexical") or [])
            ranked = list(res.get("ranked") or [])
        except Exception as e:
            logger.warning(f"embed graph search failed: {e}")
            ranked = []
    else:
        ranked = []

    id_list: list[str] = []
    if ids:
        for x in ids.split(","):
            x = x.strip()
            try:
                uuid.UUID(x)
                id_list.append(x)
            except (ValueError, AttributeError):
                continue
            if len(id_list) >= limit:
                break
    elif q2:
        floor = float(settings.sb_embed_relevance_floor)
        id_list = [i for i in ranked if (dense.get(i, 0.0) >= floor or i in lexical)][:limit]
    if not id_list:
        from permissions.visibility import sql_clause
        clause, params = sql_clause(viewer, next_param_idx=1)
        kpool = await get_knowledge_pool()
        rows = await kpool.fetch(
            f"SELECT qa_id::text FROM sb_qa_nodes WHERE {clause} "
            f"ORDER BY created_at DESC LIMIT {limit}", *params)
        id_list = [r["qa_id"] for r in rows]

    bodies = await fetch_nodes_by_ids(id_list, viewer=viewer)   # re-filter: only visible published nodes
    id_list = [i for i in id_list if i in bodies]
    if not id_list:
        return JSONResponse({"nodes": [], "edges": []}, headers=cors)

    kpool = await get_knowledge_pool()
    # Base graph importance (same signals the main viewer sizes by).
    cen: dict[str, tuple] = {}
    try:
        crows = await kpool.fetch(
            "SELECT qa_id::text AS id, COALESCE(graph_centrality,0) AS cen, "
            "COALESCE(pagerank_score,0) AS pr FROM sb_qa_nodes WHERE qa_id = ANY($1::uuid[])", id_list)
        cen = {r["id"]: (float(r["cen"]), float(r["pr"])) for r in crows}
    except Exception as e:
        logger.warning(f"embed graph centrality fetch failed: {e}")

    # Edges among the visible node set only (weighted).
    edges = []
    deg: dict[str, int] = {}
    try:
        erows = await kpool.fetch(
            "SELECT from_node::text AS s, to_node::text AS t, edge_type, COALESCE(score,0.5) AS w "
            "FROM sb_edges WHERE from_node = ANY($1::uuid[]) AND to_node = ANY($1::uuid[]) LIMIT 300",
            id_list)
        seen = set(id_list)
        for r in erows:
            if r["s"] in seen and r["t"] in seen and r["s"] != r["t"]:
                edges.append({"source": r["s"], "target": r["t"],
                              "type": (r["edge_type"] or "related")[:24], "score": round(float(r["w"]), 3)})
                deg[r["s"]] = deg.get(r["s"], 0) + 1
                deg[r["t"]] = deg.get(r["t"], 0) + 1
    except Exception as e:
        logger.warning(f"embed graph edges failed: {e}")

    # Contribution score per node.
    raw: dict[str, float] = {}
    for i in id_list:
        c, pr = cen.get(i, (0.0, 0.0))
        base = max(c, pr * 20.0, (deg.get(i, 0) / 6.0))
        if q2:
            rel = float(dense.get(i, 0.0))
            if i in lexical:
                rel = max(rel, 0.65)          # an exact keyword hit is a strong contribution
            raw[i] = 0.85 * rel + 0.15 * min(base, 1.0)
        else:
            raw[i] = base
    # Spread min→max across the set so the top contributor reads clearly biggest and the weakest
    # smallest (min-max), with a floor so the smallest node stays legible.
    vals = list(raw.values())
    lo, hi = min(vals), max(vals)
    rng = (hi - lo) or 0.0
    nodes = []
    for i in id_list:
        norm = 0.6 if rng == 0 else 0.15 + 0.85 * (raw[i] - lo) / rng
        nodes.append({"id": i, "label": _clean_title(bodies[i]),
                      "kind": bodies[i].get("node_kind") or "node",
                      "score": round(norm, 4),
                      "centrality": round(cen.get(i, (0.0, 0.0))[0], 4)})
    return JSONResponse({"nodes": nodes, "edges": edges}, headers=cors)


@router.get("/v1/answer", response_class=HTMLResponse)
async def embed_answer(request: Request,
                       key: str = Query(..., min_length=8, max_length=80),
                       id: str = Query(..., min_length=8, max_length=64)) -> HTMLResponse:
    """Neura-hosted, embed-scoped, read-only ANSWER PAGE for one published node — the click-through
    destination for widget results/citations that have no public web URL of their own. Renders the
    node's topic + answer + related published neighbors, all escaped (store-raw → escape-at-sink)."""
    krow, cors = await _gate(request, key, check_origin=False)   # navigable page — no Origin on a click
    viewer = Viewer(embed_tenant_id=str(krow["tenant_id"]))
    qid = id.strip()
    try:
        uuid.UUID(qid)
    except (ValueError, AttributeError):
        raise HTTPException(status_code=400, detail="bad id")
    bodies = await fetch_nodes_by_ids([qid], viewer=viewer)
    b = bodies.get(qid)
    if not b:   # not visible / not published / wrong tenant → honest 404, never a leak
        raise HTTPException(status_code=404, detail="not found")

    title = _clean_title(b)
    body = " ".join(str(b.get("answer") or b.get("context") or "").split())
    src = _public_url(b.get("source_url"))
    # Related published neighbors (edges within the visible set only).
    related = []
    try:
        kpool = await get_knowledge_pool()
        erows = await kpool.fetch(
            "SELECT CASE WHEN from_node=$1::uuid THEN to_node ELSE from_node END::text AS nid "
            "FROM sb_edges WHERE from_node=$1::uuid OR to_node=$1::uuid LIMIT 12", qid)
        nb_ids = [r["nid"] for r in erows]
        nb = await fetch_nodes_by_ids(nb_ids, viewer=viewer) if nb_ids else {}
        for nid in nb_ids:
            if nid in nb:
                related.append((nid, _clean_title(nb[nid])))
    except Exception:
        pass
    html = _render_answer_page(key, title, body, src, related[:8])
    h = dict(cors)
    h["Cache-Control"] = "private, max-age=120"
    return HTMLResponse(html, headers=h)


def _esc(s: str) -> str:
    return (str(s or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;").replace("'", "&#39;"))


def _render_answer_page(key: str, title: str, body: str, src: Optional[str],
                        related: list) -> str:
    """All dynamic values escaped; `key` is format-validated by resolve_key upstream. Never innerHTML
    of node content on the client — this is server-rendered, escaped HTML."""
    rel_html = ""
    if related:
        items = "".join(
            f'<li><a href="/brain/embed/v1/answer?key={_esc(key)}&amp;id={_esc(nid)}">{_esc(lbl)}</a></li>'
            for nid, lbl in related)
        rel_html = f'<div class="rel"><h2>Related</h2><ul>{items}</ul></div>'
    src_html = (f'<p class="src"><a href="{_esc(src)}" target="_blank" rel="noopener noreferrer nofollow">'
                f'View source</a></p>') if src else ""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(_trim(title, 70))}</title>
<style>
body{{margin:0;font:16px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
     background:#f4f6f8;color:#1a1d21}}
.card{{max-width:720px;margin:40px auto;padding:32px;background:#fff;border:1px solid #e6e9ef;
      border-radius:16px}}
h1{{font-size:22px;margin:0 0 14px}} h2{{font-size:15px;margin:22px 0 8px;color:#475467}}
.body{{white-space:pre-wrap}} .rel ul{{margin:6px 0;padding-left:18px}}
.rel a{{color:#3550c4;text-decoration:none}} .rel a:hover{{text-decoration:underline}}
.src a{{color:#3550c4}} .foot{{margin-top:24px;font-size:12.5px;color:#98a2b3}}
@media(prefers-color-scheme:dark){{body{{background:#0f1216;color:#e6e8ec}}
.card{{background:#15181d;border-color:#2c313a}} h2{{color:#9aa4b2}}
.rel a,.src a{{color:#8fa6ff}} .foot{{color:#667085}}}}
</style></head><body>
<div class="card">
<h1>{_esc(title)}</h1>
<div class="body">{_esc(body)}</div>
{src_html}
{rel_html}
<p class="foot">Answered from published knowledge · Neura</p>
</div></body></html>"""


@router.get("/v1/demo", response_class=HTMLResponse)
async def embed_demo(key: str = Query(..., min_length=8, max_length=80)) -> HTMLResponse:
    # The key is the page's only dynamic value; hard format gate → nothing injectable.
    if not embed_store.KEY_RE.match(key.strip()):
        raise HTTPException(status_code=400, detail="malformed embed key")
    html = DEMO_HTML_TEMPLATE.replace("__EMBED_KEY__", key.strip())
    return HTMLResponse(html, headers={"Cache-Control": "no-store",
                                       "X-Content-Type-Options": "nosniff"})


# ---------------------------------------------------------------- admin surface

def _require_tenant_admin(principal: Principal) -> str:
    tid = principal.viewer.tenant_id
    roles = principal.viewer.roles or []
    if not tid or not ({"admin", "owner"} & set(roles)):
        raise HTTPException(status_code=403,
                            detail="workspace admin only — embed keys publish company knowledge to your website")
    return str(tid)


class KeyCreateRequest(BaseModel):
    name: str = "website"
    allowed_origins: list[str] = Field(min_length=1, max_length=embed_store.MAX_ORIGINS_PER_KEY)


@router.post("/keys")
async def create_key(req: KeyCreateRequest,
                     principal: Principal = Depends(require_editor)) -> dict:
    tid = _require_tenant_admin(principal)
    await embed_store.ensure_schema()
    try:
        out = await embed_store.create_key(tid, name=req.name, origins=req.allowed_origins,
                                           created_by=str(principal.user_id))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    out["note"] = ("copy the key now — it is shown once. Paste the snippet on the allowed site: "
                   '<script src="https://YOUR-NEURA-HOST/brain/embed/v1/widget.js" '
                   f'data-key="{out["key"]}" async></script>')
    return out


@router.get("/keys")
async def list_keys(principal: Principal = Depends(require_login)) -> dict:
    tid = _require_tenant_admin(principal)
    await embed_store.ensure_schema()
    return {"keys": await embed_store.list_keys(tid)}


@router.post("/keys/{key_id}/revoke")
async def revoke_key(key_id: str, principal: Principal = Depends(require_editor)) -> dict:
    tid = _require_tenant_admin(principal)
    ok = await embed_store.revoke_key(tid, key_id)
    if not ok:
        raise HTTPException(status_code=404, detail="key not found")
    return {"revoked": key_id}


class PublishRequest(BaseModel):
    qa_id: Optional[str] = None
    source_id: Optional[str] = None
    embeddable: bool = True


@router.post("/publish")
async def publish(req: PublishRequest, principal: Principal = Depends(require_editor)) -> dict:
    tid = _require_tenant_admin(principal)
    try:
        ids = await embed_store.set_embeddable(tid, qa_id=req.qa_id, source_id=req.source_id,
                                               on=req.embeddable)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))
    if not ids:
        raise HTTPException(status_code=404,
                            detail="nothing to update — the node must be yours, active, "
                                   "company-visibility, and not role/user-restricted")
    return {"updated": ids, "count": len(ids), "embeddable": req.embeddable}


@router.get("/published")
async def published(principal: Principal = Depends(require_login)) -> dict:
    tid = _require_tenant_admin(principal)
    return {"published": await embed_store.list_published(tid)}
