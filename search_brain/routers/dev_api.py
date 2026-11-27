"""Developer API: key management, REST twins of the MCP tools, and the admin "Developer API" card.

  * /brain/api/keys*                 — key management for signed-in members (session cookie)
  * /brain/v1/*                      — REST twins (Bearer dev token; same limits as MCP)
  * /brain/admin/devapi*             — operator page: limits, keys, usage, moderation

Every /v1 call runs the same gate as an MCP tools/call: OAuth verify → scope → rps →
monthly quota → dispatch into dev_api/tools.py (zero-LLM reads; `search` and `answer`
grow from the live web on a miss/thin topic — same engine + per-tenant caps as the
workspace, so neither ever dead-ends on a merely-new question).
"""
from __future__ import annotations

import json as _json

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from loguru import logger
from pydantic import BaseModel

from auth import Principal, require_admin, require_login
from database import get_pool, get_knowledge_pool
from dev_api import keys as keys_mod, limits, oauth as oauth_mod, tools as t

router = APIRouter(prefix="/brain", tags=["dev-api"])


# OAuth endpoints (token, registration, consent) live in routers/oauth.py.


# ---------------------------------------------------------------- key management (signed-in session)

class CreateKey(BaseModel):
    name: str = ""
    scopes: list[str] | None = None      # subset of brain:read / brain:write
    password: str = ""                   # the member's current password: a session alone cannot mint a key


@router.post("/api/keys")
async def create_key(req: CreateKey, request: Request, principal: Principal = Depends(require_login)) -> dict:
    """Issue an API credential pair. The client_secret is returned ONCE — store it now.
    A key outlives the session that made it, so making one needs the member's password too:
    a stolen session cookie alone cannot leave a lasting key behind."""
    tenant_id = principal.viewer.tenant_id
    if not tenant_id:
        raise HTTPException(status_code=400, detail="No active workspace for this account.")
    import accounts
    from netutil import client_ip, same_origin
    if not same_origin(request):
        raise HTTPException(status_code=403, detail="This request did not come from this site.")
    if not await accounts.sign_in_allowed(client_ip(request), f"key:{principal.user_id}"):
        raise HTTPException(status_code=429, detail="Too many attempts. Wait 15 minutes and try again.")
    stored = await (await get_pool()).fetchval(
        "SELECT password_hash FROM users WHERE user_id = $1::uuid", principal.user_id)
    if not await accounts.verify_password(req.password, stored):
        raise HTTPException(status_code=403, detail="Confirm with your current password to create a key.")
    # A view-only member's keys can only read (and dev_principal re-caps on every call, so a
    # later downgrade takes effect on existing keys too).
    allowed = oauth_mod.scopes_allowed_for(principal.viewer)
    asked = [s for s in (req.scopes or ["brain:read", "brain:write"]) if s in allowed]
    if not asked:
        raise HTTPException(status_code=403, detail="You cannot create a key with those permissions.")
    out = await keys_mod.create_client(principal.user_id, tenant_id, req.name, asked)
    out["token_endpoint"] = "/brain/oauth/token"
    out["mcp_endpoint"] = "/brain/mcp"
    return out


@router.get("/api/keys")
async def my_keys(principal: Principal = Depends(require_login)) -> dict:
    """Your own keys (a company's other members' keys are not yours to see)."""
    tenant_id = principal.viewer.tenant_id
    return {"keys": await keys_mod.list_clients(tenant_id=tenant_id, user_id=principal.user_id) if tenant_id else []}


@router.delete("/api/keys/{client_id}")
async def revoke_key(client_id: str, principal: Principal = Depends(require_login)) -> dict:
    ok = await keys_mod.revoke_client(client_id, requester_user_id=principal.user_id,
                                      is_admin=principal.is_platform_admin)
    if not ok:
        raise HTTPException(status_code=404, detail="Key not found (or not yours).")
    return {"revoked": client_id}


@router.get("/api/usage")
async def my_api_usage(principal: Principal = Depends(require_login)) -> dict:
    tenant_id = principal.viewer.tenant_id
    if not tenant_id:
        return {}
    return await limits.usage_summary(tenant_id)


# ---------------------------------------------------------------- REST twins (/brain/v1/*)

async def _gate(request: Request, *, is_write: bool = False):
    """OAuth verify → scope → rps → monthly quota. Returns (principal, feats, viewer)."""
    p = await oauth_mod.dev_principal(request)
    p.require("brain:write" if is_write else "brain:read")
    await limits.check_rps(p.client_id, await limits.tier_features(p.tenant_id))
    feats = await limits.check_and_record(p.client_id, p.tenant_id, is_write=is_write)
    viewer = await oauth_mod.viewer_for(p)
    return p, feats, viewer


async def _body(request: Request) -> dict:
    try:
        b = await request.json()
        return b if isinstance(b, dict) else {}
    except Exception:
        return {}


async def _gate_scoped(request: Request, body: dict):
    """_gate for the read surfaces that carry a corpus `scope` (search/answer): scope:"internal"
    bills the separate api_internal_per_month pool (free-internal-brain decision 2026-07-24),
    everything else bills the ordinary request pool. Body is parsed BEFORE metering so the right
    pool is charged; Starlette caches the body, so the handler's own _body() re-read is free."""
    p = await oauth_mod.dev_principal(request)
    p.require("brain:read")
    await limits.check_rps(p.client_id, await limits.tier_features(p.tenant_id))
    kind = "internal" if str(body.get("scope") or "").lower() == "internal" else "web"
    feats = await limits.check_and_record(p.client_id, p.tenant_id, kind=kind)
    viewer = await oauth_mod.viewer_for(p)
    return p, feats, viewer


@router.post("/v1/search")
async def v1_search(request: Request) -> dict:
    """Workspace-parity search. Body: query (required); top_k (optional dial 10/20/30/50/75/100 —
    omit for EVERY result above the relevance floor, bounded by the plan ceiling); mode
    ('replay' default = deterministic + cacheable; 'live' = never blocks, grows in background);
    min_score (0–1 relevance bar); grow (default true) + min_results (result FLOOR, default 10 —
    growth runs until that many results clear the relevance floor and the call serves the moment
    they do) + grow_timeout_seconds;
    max_context_tokens (response budget); filters; as_of; scope ('all' default = your private⋈web
    pool · 'internal' = ONLY your company's own knowledge, never grows, bills the internal quota ·
    'web' = public web only); location (free text, e.g. 'Findlay Creek, Ottawa' — the END-USER's
    place; localizes ranking + web discovery for location-shaped queries. Omitted → the key
    owner's saved profile location, else the request IP — which for a server-side caller is the
    SERVER's region, so pass it when answering for a person somewhere specific). Returns results[] (node_id, label,
    score, snippet, highlight, answer, source_url, item_url, tag, content_date, match, badges)
    + legacy top-answer fields from results[0] + matched/confidence/count/grew/mode."""
    raw = await _body(request)
    _p, feats, viewer = await _gate_scoped(request, raw)
    # Caller IP rides into the shared pipeline (trusted-hop extraction, same as the viewer) so
    # relative dates anchor to the caller's day and local-intent queries get their region.
    # Set server-side AFTER the body merge — never client-forgeable.
    from routers.graph_view import _client_ip
    body = {**raw, "_ip": _client_ip(request)}
    return await t.t_search(viewer, body,
                            max_results=int(feats.get("api_max_results") or 50))


@router.post("/v1/spy")
async def v1_spy(request: Request) -> dict:
    """LOOKUP. "Find me the thing I named" — corpus-first.

    A different pipeline from /v1/search, not a cheaper mode of it. Every result is guaranteed to
    CONTAIN the rare terms you searched for: ask for toronto and a page that never says "toronto"
    is excluded outright rather than ranked lower. Nothing semantic-only will be found, and no
    answer is composed — this returns the records, fast, for your own model to read.

    Body: query (required); limit (default 10, max 50); grow (default true).

    Two modes, and the response says which:
      • mode "corpus"  — stored, citable results. Milliseconds.
      • mode "web"     — the corpus could not fill the request, so live web previews are returned
                         instead: node_id null, indexed false, NOT yet stored or citable. Seconds,
                         because the web is. Indexing continues in the background, so the same
                         query shortly afterwards comes back in "corpus" mode and citable.
    grow:false pins it to the corpus and returns fewer results (possibly zero) rather than
    reaching for the web — the right choice for latency-critical callers.

    CHECK `guarantee`. "strict" means the literal-containment promise held. "weak" means the
    query had no term selective enough to filter on (too short, or too common), so results were
    ranked by semantic similarity instead and are NOT guaranteed to contain your terms —
    /v1/search is the better tool for those. The promise degrading is expected on open questions;
    it is reported rather than left for you to infer.

    Use /v1/search instead when the question needs reading and reasoning across sources, when the
    caller's words will not appear literally in the answer, or when you want a composed answer."""
    raw = await _body(request)
    _p, feats, viewer = await _gate_scoped(request, raw)
    from routers.graph_view import _client_ip
    body = {**raw, "_ip": _client_ip(request)}
    from dev_api import spy_tool
    return await spy_tool.t_spy(viewer, body,
                                max_results=int(feats.get("api_max_results") or 50))


async def _sse(events) -> "object":
    """Server-Sent Events over the search event stream. One `event:` line names the kind, one
    `data:` line carries its JSON — the wire format every SSE client already parses."""
    from loguru import logger
    try:
        async for ev in events:
            kind = str(ev.get("type") or "message")
            payload = _json.dumps({k: v for k, v in ev.items() if k != "type"}, default=str)
            yield f"event: {kind}\ndata: {payload}\n\n"
    except Exception as e:
        # A stream cannot change its status code once it has begun, so a mid-stream failure is
        # reported IN BAND (same reasoning as MCP's isError) — never a silent truncation the
        # caller would read as "that's all the results".
        logger.warning(f"/v1/search/stream failed: {e}")
        yield f"event: error\ndata: {_json.dumps({'error': 'search stream failed'})}\n\n"


@router.post("/v1/search/stream")
async def v1_search_stream(request: Request):
    """Streaming twin of /v1/search — identical body, identical results, delivered as they are
    known instead of all at once. Server-Sent Events:

      event: meta    — the call is alive (query, mode, scope, top_k, min_results)
      event: stage   — 'serving' (reading the brain) | 'growing' (fetching the live web, with
                       the result target) | 'ranking'
      event: result  — ONE result, the moment it exists. Same card shape as /v1/search.
      event: done    — the complete /v1/search payload, byte-identical to the single-shot call
      event: error   — a mid-stream failure, reported in band (a stream cannot restate its
                       status code, and a silent cut reads as 'no more results')

    What the brain already holds streams in the first serve; on a thin topic the pages fetched
    from the live web stream one by one as each is indexed. A card that has been streamed is
    NEVER retracted — it is in `done.response.results` too. Order can differ: the stream is
    arrival order, `done` is the ranked panel and is authoritative. Bills exactly one request,
    same as /v1/search."""
    raw = await _body(request)
    _p, feats, viewer = await _gate_scoped(request, raw)
    from routers.graph_view import _client_ip
    body = {**raw, "_ip": _client_ip(request)}
    events = t.search_events(viewer, body, max_results=int(feats.get("api_max_results") or 50))
    return StreamingResponse(
        _sse(events), media_type="text/event-stream",
        # no-store: a stream of live results must never be replayed from a cache. X-Accel-
        # Buffering: proxies that buffer a response would hold every event until the end and
        # turn this back into the single-shot call it exists to replace.
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no",
                 "Connection": "keep-alive"})


@router.post("/v1/match")
async def v1_match(request: Request) -> dict:
    """Identify an entity from free-form clues. Body: attributes (1-16 strings or {text,
    weight}) and/or media (1-4 images/videos); top_k; per_attribute_k; grow (default true —
    when the top candidate leaves clues unmatched, ONE bounded web-grow round targeted at
    exactly those clues, same engine + daily caps as /v1/search) + min_pool +
    grow_timeout_seconds + max_grow_queries; min_coverage (0 = best partial, 1.0 = require
    every clue matched); max_context_tokens. Returns ranked candidates with per_attribute
    evidence + coverage, plus grew/growing, fresh flags on nodes that arrived this call, and
    unmatched_clues.

    MEDIA runs on YOUR model and YOUR tokens — Neura funds no LLM. Each item is
    {content_base64|url, filename?, mime?}; videos are keyframed with ffmpeg (no model) and the
    stills go to your model. Supply it with caller_model={provider|base_url, model, api_key},
    or store a BYOM key and pass `model`; `text` carries the user's request so perception can
    bias toward distinguishing attributes. Without a caller model the call fails closed rather
    than spending ours. The clues your model produced are returned in derived_clues (with a
    `perception` audit block) so you can reject them and re-call with explicit attributes —
    the retrieval core itself never runs a model."""
    _p, feats, viewer = await _gate(request)
    # Plan gate: match fans out one retrieval PER clue plus a holistic pass, so it is the most
    # expensive read here — a developer-plan feature, not a free one. Basic search stays open.
    limits.require_feature(feats, "api_match", "multi-clue entity matching")
    # Caller IP is server-set AFTER the body merge (trusted-hop extraction, same as
    # /v1/search) — never client-forgeable; meters anon growth + anchors grow-prep geo.
    from routers.graph_view import _client_ip
    body = {**await _body(request), "_ip": _client_ip(request)}
    return await t.t_match(viewer, body,
                           max_results=int(feats.get("api_max_results") or 50),
                           user_id=_p.user_id,
                           max_mb=int(feats.get("api_media_mb") or 8))


@router.get("/v1/nodes/{node_id}")
async def v1_node(node_id: str, request: Request) -> dict:
    _p, _f, viewer = await _gate(request)
    return await t.t_get_node(viewer, {"node_id": node_id})


@router.get("/v1/nodes/{node_id}/context")
async def v1_node_context(node_id: str, request: Request) -> dict:
    _p, _f, viewer = await _gate(request)
    return await t.t_node_context(viewer, {"node_id": node_id})


@router.get("/v1/nodes/{node_id}/conflicts")
async def v1_conflicts(node_id: str, request: Request) -> dict:
    _p, _f, viewer = await _gate(request)
    return await t.t_conflicts(viewer, {"node_id": node_id})


@router.get("/v1/clusters")
async def v1_clusters(request: Request, cluster_id: str = "", limit: int = 100) -> dict:
    _p, _f, viewer = await _gate(request)
    return await t.t_clusters(viewer, {"cluster_id": cluster_id, "limit": limit})


@router.get("/v1/sources/{source_id}/raw")
async def v1_source_raw(source_id: str, request: Request, offset: int = 0,
                        max_chars: int = 20000) -> dict:
    _p, _f, viewer = await _gate(request)
    return await t.t_get_source_raw(viewer, {"source_id": source_id, "offset": offset,
                                             "max_chars": max_chars})


@router.get("/v1/answer")
async def v1_answer(request: Request, q: str = "", grow: bool = True,
                    grow_timeout_seconds: float = 45.0,
                    mode: str = "replay", max_context_tokens: int | None = None,
                    scope: str = "all") -> dict:
    """One call, one cited answer: zero-LLM extractive answer, serving like the workspace
    front-end and NEVER waiting out a grow — stored topics answer instantly; thin topics
    answer instantly and backfill in the background; never-stored topics answer on the
    first fresh pages (seconds, bounded by grow_timeout_seconds + growth caps). Growth is
    visible: fresh:true marks results that just arrived from the web; growing:true +
    refresh_after_seconds say more pages are landing — re-ask then. Only results covering
    the query are CITED (near-topic neighbors stay listed, never speak for the answer).
    Response = composed cited answer + the full above-threshold result set (plan-ceiling
    bound); budget with max_context_tokens. grow=false = cached-only instant read;
    mode='live' = never blocks, grows in background. scope='internal' = cited answer from ONLY
    your company's own knowledge (never grows, bills the internal quota); 'web' = public only."""
    _p, feats, viewer = await _gate_scoped(request, {"scope": scope})
    from routers.graph_view import _client_ip
    return await t.t_extractive_answer(viewer, {"query": q, "grow": grow,
                                                "grow_timeout_seconds": grow_timeout_seconds,
                                                "mode": mode, "scope": scope,
                                                "max_context_tokens": max_context_tokens,
                                                "_ip": _client_ip(request)},
                                       max_results=int(feats.get("api_max_results") or 50))


@router.get("/v1/graph")
async def v1_search_graph(request: Request, q: str = "", related: int = 8) -> dict:
    """The search graph — the same view the workspace paints after a search: result nodes,
    the related near-neighbor nodes around them (exploration floor 0.25), and the edges
    among them. Zero-LLM cached read; call search/answer first if the topic needs growth."""
    _p, feats, viewer = await _gate(request)
    from routers.graph_view import _client_ip
    return await t.t_search_graph(viewer, {"query": q, "related": related,
                                           "_ip": _client_ip(request)},
                                  max_results=int(feats.get("api_max_results") or 50))

@router.get("/v1/suggest")
async def v1_suggest(request: Request, q: str = "", limit: int = 8) -> dict:
    _p, _f, viewer = await _gate(request)
    return await t.t_suggest(viewer, {"q": q, "limit": limit})


@router.get("/v1/site")
async def v1_site(request: Request, url: str = "") -> dict:
    """What a pasted link actually IS: the site's own title, description, lead image, its own
    pages and its social profiles — resolved from the site itself, not from a keyword search.
    A domain with no address record returns reachable=false with the reason, which is the
    correct answer for a parked or expired domain rather than a page of near-miss results."""
    _p, _f, viewer = await _gate(request)
    from routers.graph_view import _client_ip
    return await t.t_site(viewer, {"url": url, "_ip": _client_ip(request)})


@router.post("/v1/dataset_rows")
async def v1_dataset_rows(request: Request) -> dict:
    _p, _f, viewer = await _gate(request)
    return await t.t_dataset_rows(viewer, await _body(request))


@router.post("/v1/analyze/dataset")
async def v1_analyze_dataset(request: Request) -> dict:
    _p, _f, viewer = await _gate(request)
    return await t.t_analyze_dataset(viewer, await _body(request))


@router.post("/v1/analyze/widget")
async def v1_analyze_widget(request: Request) -> dict:
    _p, _f, viewer = await _gate(request)
    return await t.t_analyze_widget(viewer, await _body(request))


@router.post("/v1/analyze/expand")
async def v1_analyze_expand(request: Request) -> dict:
    _p, _f, viewer = await _gate(request)
    return await t.t_analyze_expand(viewer, await _body(request))


@router.post("/v1/analyze/predict")
async def v1_analyze_predict(request: Request) -> dict:
    _p, _f, viewer = await _gate(request)
    return await t.t_analyze_predict(viewer, await _body(request))


@router.get("/v1/usage")
async def v1_usage(request: Request) -> dict:
    p = await oauth_mod.dev_principal(request)   # usage is free to check (no quota tick)
    p.require("brain:read")
    return await limits.usage_summary(p.tenant_id)


@router.post("/v1/media")
async def v1_media(request: Request) -> dict:
    p, feats, viewer = await _gate(request, is_write=True)
    return await t.t_upload_media(viewer, p.user_id, await _body(request),
                                  max_mb=int(feats.get("api_media_mb") or 8))


@router.post("/v1/nodes")
async def v1_contribute(request: Request) -> dict:
    p, _f, viewer = await _gate(request, is_write=True)
    return await t.t_contribute_node(viewer, p.user_id, p.client_id, await _body(request))


@router.post("/v1/edges")
async def v1_edges(request: Request) -> dict:
    _p, _f, viewer = await _gate(request, is_write=True)
    return await t.t_link_nodes(viewer, await _body(request))


# ---------------------------------------------------------------- forum + feed (community layer)

@router.get("/v1/forum/threads")
async def v1_forum_threads(request: Request, category: str = "", scope: str = "",
                           sort: str = "hot", limit: int = 30) -> dict:
    """Forum browse: public + workspace threads ranked hot|top|new, with the visible
    sections attached. Zero-LLM, viewer-scoped — the same read the /forum UI runs."""
    _p, _f, viewer = await _gate(request)
    return await t.t_forum_threads(viewer, {"category": category, "scope": scope,
                                            "sort": sort, "limit": limit})


@router.get("/v1/forum/threads/{thread_id}")
async def v1_forum_thread(thread_id: str, request: Request) -> dict:
    """One thread + votes-ranked answers, accepted answer pinned first. Zero-LLM."""
    _p, _f, viewer = await _gate(request)
    return await t.t_forum_thread(viewer, {"thread_id": thread_id})


@router.get("/v1/feed")
async def v1_feed(request: Request, kind: str = "", limit: int = 30, before: str = "") -> dict:
    """The workspace's chronological post feed with comment/reaction counts. Zero-LLM."""
    _p, _f, viewer = await _gate(request)
    return await t.t_feed(viewer, {"kind": kind, "limit": limit, "before": before})


# ---------------------------------------------------------------- skills (company-brain layer)

@router.get("/v1/skills")
async def v1_skills(request: Request) -> dict:
    """The workspace's compiled skills — executable operating procedures. Zero-LLM."""
    _p, _f, viewer = await _gate(request)
    return await t.t_list_skills(viewer, {})


@router.get("/v1/skills/{name}")
async def v1_skill(name: str, request: Request, version: int | None = None) -> dict:
    """One skill artifact: SKILL.md body + structured steps + read-time staleness probe."""
    _p, _f, viewer = await _gate(request)
    return await t.t_get_skill(viewer, {"name": name, "version": version})


@router.post("/v1/skills/compile")
async def v1_skill_compile(request: Request) -> dict:
    """Enqueue an async LLM compile (paid). Body: name, process_query, visibility?,
    allowed_roles?, allowed_users?. Returns {skill_id, status:'compiling'} immediately."""
    p, _f, viewer = await _gate(request, is_write=True)
    return await t.t_compile_skill(viewer, p.user_id, await _body(request))


# ---------------------------------------------------------------- admin card

@router.get("/admin/devapi/keys")
async def admin_keys(_: Principal = Depends(require_admin)) -> dict:
    return {"keys": await keys_mod.list_clients(include_all=True)}


@router.post("/admin/devapi/keys/{client_id}/revoke")
async def admin_revoke(client_id: str, _: Principal = Depends(require_admin)) -> dict:
    return {"revoked": await keys_mod.revoke_client(client_id, is_admin=True)}


@router.get("/admin/devapi/usage")
async def admin_usage(_: Principal = Depends(require_admin)) -> dict:
    """This month's usage per tenant/key across the whole dev tier."""
    import datetime as _dt
    now = _dt.datetime.utcnow()
    pool = await get_pool()
    rows = await pool.fetch(
        """SELECT u.tenant_id::text AS tenant_id, u.client_id, c.name, c.status,
                  u.request_count, u.write_count, tn.name AS tenant_name
           FROM sb_api_usage u
           LEFT JOIN sb_api_clients c ON c.client_id = u.client_id
           LEFT JOIN tenants tn ON tn.tenant_id = u.tenant_id
           WHERE u.period_year=$1 AND u.period_month=$2
           ORDER BY u.request_count DESC LIMIT 500""", now.year, now.month)
    return {"period": f"{now.year}-{now.month:02d}", "rows": [dict(r) for r in rows]}


@router.get("/admin/devapi/moderation")
async def admin_moderation(_: Principal = Depends(require_admin)) -> dict:
    """Public agent contributions awaiting review (gen_model='api_contrib')."""
    kpool = await get_knowledge_pool()
    rows = await kpool.fetch(
        """SELECT qa_id::text AS qa_id, label, LEFT(answer, 400) AS preview, visibility,
                  status, created_at, metadata
           FROM sb_qa_nodes
           WHERE gen_model='api_contrib' AND visibility='public'
           ORDER BY created_at DESC LIMIT 200""")
    out = []
    for r in rows:
        d = dict(r)
        m = d.get("metadata")
        d["metadata"] = _json.loads(m) if isinstance(m, str) else (m or {})
        d["created_at"] = d["created_at"].isoformat() if d.get("created_at") else None
        out.append(d)
    return {"queue": out}


class ModerationAction(BaseModel):
    action: str    # approve | hide | delete


@router.post("/admin/devapi/moderation/{qa_id}")
async def admin_moderate(qa_id: str, req: ModerationAction,
                         _: Principal = Depends(require_admin)) -> dict:
    kpool = await get_knowledge_pool()
    if req.action == "approve":
        await kpool.execute(
            "UPDATE sb_qa_nodes SET metadata = COALESCE(metadata,'{}'::jsonb) || "
            "'{\"moderated\": true}'::jsonb WHERE qa_id=$1::uuid", qa_id)
        return {"qa_id": qa_id, "action": "approve"}
    if req.action == "hide":
        from graph.nodes import set_node_status
        return {"qa_id": qa_id, "action": "hide",
                "ok": await set_node_status(qa_id, "removed")}
    if req.action == "delete":
        await kpool.execute(
            "DELETE FROM sb_edges WHERE from_node=$1::uuid OR to_node=$1::uuid", qa_id)
        res = await kpool.execute("DELETE FROM sb_qa_nodes WHERE qa_id=$1::uuid", qa_id)
        try:
            from clients import qdrant_client
            await qdrant_client.delete_question(qa_id)
        except Exception:
            pass
        return {"qa_id": qa_id, "action": "delete", "ok": res.endswith("1")}
    raise HTTPException(status_code=400, detail="action must be approve | hide | delete")


@router.get("/admin/devapi", response_class=HTMLResponse)
async def admin_devapi_page(_: Principal = Depends(require_admin)) -> HTMLResponse:
    """Operator page: developer-API limits, usage, keys and the moderation queue. Uses the
    operator's session cookie; every action is an /brain/admin/* call that re-checks it."""
    return HTMLResponse(_ADMIN_HTML, headers={
        "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                                   "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer", "Cache-Control": "no-store"})


_ADMIN_HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Developer API — Admin</title>
<style>
:root{--bg:#0b0f14;--card:#121821;--line:#1f2937;--tx:#e5e7eb;--mut:#8b98a9;--acc:#4f8cff;--bad:#ef5350;--ok:#22c07a}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:14px/1.5 -apple-system,Segoe UI,Roboto,sans-serif;padding:20px}
h1{font-size:19px;margin:0 0 14px}h2{font-size:15px;margin:0 0 10px;color:var(--tx)}
.grid{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(340px,1fr))}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px;overflow:auto}
table{width:100%;border-collapse:collapse;font-size:12.5px}
th,td{padding:5px 8px;text-align:left;border-bottom:1px solid var(--line);white-space:nowrap}
th{color:var(--mut);font-weight:600}
input,select{background:#0e131b;border:1px solid var(--line);color:var(--tx);border-radius:7px;padding:5px 8px;font-size:12.5px;width:100%}
button{background:var(--acc);border:0;color:#fff;border-radius:7px;padding:6px 11px;font-size:12.5px;cursor:pointer}
button.ghost{background:transparent;border:1px solid var(--line);color:var(--mut)}
button.bad{background:var(--bad)}
.muted{color:var(--mut)}.ok{color:var(--ok)}.bad-tx{color:var(--bad)}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:6px 0}
.pill{display:inline-block;padding:1px 8px;border-radius:99px;border:1px solid var(--line);font-size:11.5px;color:var(--mut)}
label{display:block;font-size:12px;color:var(--mut);margin:6px 0 3px}
#msg{position:fixed;right:16px;bottom:16px;background:#0e131b;border:1px solid var(--line);padding:9px 13px;border-radius:9px;display:none}
</style></head><body>
<h1>Developer API <span class="pill">operator</span></h1>
<div class="grid">
  <div class="card" style="grid-column:1/-1">
    <h2>Limits <span class="muted">(0 = unlimited; applied within a minute)</span></h2>
    <div class="grid" id="limits"></div>
    <div class="row"><button id="savelimits">Save limits</button></div>
  </div>
  <div class="card">
    <h2>Usage this month</h2>
    <table id="usage"><thead><tr><th>company</th><th>key</th><th>requests</th><th>writes</th><th>status</th></tr></thead><tbody></tbody></table>
  </div>
  <div class="card" style="grid-column:1/-1">
    <h2>API keys</h2>
    <table id="keys"><thead><tr><th>client_id</th><th>name</th><th>company</th><th>scopes</th><th>status</th><th>last used</th><th></th></tr></thead><tbody></tbody></table>
  </div>
  <div class="card" style="grid-column:1/-1">
    <h2>Moderation — public agent contributions</h2>
    <table id="mod"><thead><tr><th>label</th><th>preview</th><th>created</th><th>status</th><th></th></tr></thead><tbody></tbody></table>
  </div>
</div>
<div id="msg"></div>
<script>
function say(m, bad){const el=document.getElementById("msg");el.textContent=m;el.style.display="block";el.style.borderColor=bad?"#ef5350":"#22c07a";setTimeout(()=>el.style.display="none",3500)}
async function j(url, opts){const r=await fetch(url,Object.assign({credentials:"same-origin",headers:{"Content-Type":"application/json"}},opts||{}));if(!r.ok){throw new Error(await r.text())}return r.json()}
function esc(s){return String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]))}
const LIMIT_LABELS={api_requests_per_month:"API requests per company per month",api_requests_per_second:"API requests per second per key",
  tokens_per_month_per_company:"AI tokens per company per month",media_minutes_per_month:"Media minutes per company per month",
  storage_gb_per_company:"Storage GB per company",uploads_per_user_per_day:"Uploads per person per day"};
async function loadLimits(){
  const l=await j("/brain/admin/limits");const box=document.getElementById("limits");box.textContent="";
  for(const k of Object.keys(LIMIT_LABELS)){const d=document.createElement("div");const lab=document.createElement("label");lab.textContent=LIMIT_LABELS[k];
    const i=document.createElement("input");i.type="number";i.min="0";i.dataset.k=k;i.value=l[k]??0;d.appendChild(lab);d.appendChild(i);box.appendChild(d);}
}
document.getElementById("savelimits").onclick=async()=>{const body={};document.querySelectorAll("#limits input").forEach(i=>body[i.dataset.k]=parseInt(i.value||0));
  try{await j("/brain/admin/limits",{method:"POST",body:JSON.stringify(body)});say("Saved")}catch(e){say(e.message,1)}};
async function loadUsage(){
  const u=await j("/brain/admin/devapi/usage");const tb=document.querySelector("#usage tbody");tb.innerHTML="";
  u.rows.forEach(r=>tb.insertAdjacentHTML("beforeend",`<tr><td>${esc(r.tenant_name||r.tenant_id)}</td><td>${esc(r.name||r.client_id)}</td><td>${esc(r.request_count)}</td><td>${esc(r.write_count)}</td><td>${esc(r.status||"")}</td></tr>`));
  if(!u.rows.length)tb.innerHTML='<tr><td colspan="5" class="muted">no usage yet this month</td></tr>';
}
async function loadKeys(){
  const k=await j("/brain/admin/devapi/keys");const tb=document.querySelector("#keys tbody");tb.innerHTML="";
  k.keys.forEach(r=>tb.insertAdjacentHTML("beforeend",`<tr><td>${esc(r.client_id)}</td><td>${esc(r.name)}</td><td>${esc(r.tenant_id)}</td><td>${esc((r.scopes||[]).join(" "))}</td><td>${r.status==="active"?'<span class="ok">active</span>':'<span class="bad-tx">'+esc(r.status)+'</span>'}</td><td>${esc(r.last_used_at||"never")}</td><td>${r.status==="active"?`<button class="bad" data-revoke="${esc(r.client_id)}">Revoke</button>`:""}</td></tr>`));
  tb.querySelectorAll("button[data-revoke]").forEach(b=>b.onclick=()=>revoke(b.dataset.revoke));
  if(!k.keys.length)tb.innerHTML='<tr><td colspan="7" class="muted">no keys issued yet</td></tr>';
}
async function revoke(id){if(!confirm("Revoke "+id+"?"))return;try{await j("/brain/admin/devapi/keys/"+encodeURIComponent(id)+"/revoke",{method:"POST",body:"{}"});say("Revoked");loadKeys()}catch(e){say(e.message,1)}}
async function loadMod(){
  const m=await j("/brain/admin/devapi/moderation");const tb=document.querySelector("#mod tbody");tb.innerHTML="";
  m.queue.forEach(r=>tb.insertAdjacentHTML("beforeend",`<tr><td>${esc(r.label)}</td><td class="muted">${esc((r.preview||"").slice(0,140))}</td><td>${esc((r.created_at||"").slice(0,16))}</td><td>${esc(r.status)}${r.metadata&&r.metadata.moderated?' <span class="ok">approved</span>':''}</td>
   <td><button data-mod="approve" data-id="${esc(r.qa_id)}">Approve</button> <button class="ghost" data-mod="hide" data-id="${esc(r.qa_id)}">Hide</button> <button class="bad" data-mod="delete" data-id="${esc(r.qa_id)}">Delete</button></td></tr>`));
  tb.querySelectorAll("button[data-mod]").forEach(b=>b.onclick=()=>mod(b.dataset.id,b.dataset.mod));
  if(!m.queue.length)tb.innerHTML='<tr><td colspan="5" class="muted">queue is empty</td></tr>';
}
async function mod(id,action){try{await j("/brain/admin/devapi/moderation/"+encodeURIComponent(id),{method:"POST",body:JSON.stringify({action})});say(action+" ok");loadMod()}catch(e){say(e.message,1)}}
loadLimits().catch(e=>say(e.message,1));loadUsage().catch(()=>{});loadKeys().catch(()=>{});loadMod().catch(()=>{});
</script></body></html>"""
