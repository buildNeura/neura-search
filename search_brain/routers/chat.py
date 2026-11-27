"""
Brain-chat (NH/chat): multi-turn, retrieval-grounded conversation over the knowledge graph.

- Scoped: the caller can pass `scope` (selected node ids) so the chat is grounded ONLY in that
  subgraph; otherwise it retrieves across the whole permitted brain (hybrid search).
- Glass-box: emits the nodes it used (sources) so the viewer can light them up + cite them.
- Needs the install's chat model (docs/models.md) and counts against the company's AI limits;
  standard search works without it.
- Streamed token-by-token as SSE (EventSource: token via ?token=), multi-turn via conversation_id.
- mode=compare → a structured Agreements / Conflicts / Gaps comparison of the selected nodes.
"""
from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from auth import require_login, Principal
import billing as billing_mod
import chat_store
from retrieval import hybrid
from clients import web_search
from clients import geo
from config import get_settings
from loguru import logger
from graph.nodes import get_node, fetch_nodes_by_ids, fetch_source_texts
from retrieval.highlight import strip_para_tags as _strip_tags

_settings = get_settings()
from clients.llm_provider import generate_stream, generate_json

router = APIRouter(prefix="/brain", tags=["chat"])

_CHAT_SYSTEM = (
    "You are the company knowledge brain — a retrieval-grounded assistant that CAN and DOES search "
    "the live web to grow the brain when it lacks an answer. The CONTEXT below is assembled for you "
    "automatically: it draws on the stored brain and, whenever the brain fell short, on fresh web "
    "pages that were just searched, scraped, and stored on your behalf before this turn. So you never "
    "decide whether to search — that already happened. "
    "Answer the user's question using the CONTEXT below, citing supporting items inline as [n] "
    "(matching the numbers in CONTEXT). Do not invent facts. If the CONTEXT genuinely does not cover "
    "the question, say briefly what specific information is missing — but NEVER claim you are unable "
    "to search, that you lack live/web access, or that you can only work from provided text; that is "
    "false. Be concise and direct.\n\nCONTEXT:\n")

# Explicit "go search the web" intent. When the user directly asks the brain to search/look something
# up, we ALWAYS grow the web (and merge with anything retrieved) even if the brain returned nearby
# nodes — otherwise a request like "can you do a search on X" would be answered from stale neighbours.
_SEARCH_INTENT = (
    "search", "look up", "look it up", "look this up", "find out", "google", "web search",
    "on the web", "online", "browse", "do a search", "run a search", "can you find",
    "look into", "research ", "find information", "find me")


def _wants_web_search(q: str) -> bool:
    ql = (q or "").lower()
    return any(p in ql for p in _SEARCH_INTENT)


# Pure acknowledgements / greetings — never worth firing a web-grow on (weak coverage would otherwise
# search the web for "ok thanks"). Matched on the whole message, punctuation-stripped.
_PLEASANTRIES = {
    "ok", "okay", "thanks", "thank you", "ty", "ok thanks", "thanks!", "cool", "nice", "great",
    "got it", "gotcha", "sure", "yes", "no", "yep", "nope", "hi", "hello", "hey", "yo", "sounds good"}


def _worth_growing(q: str) -> bool:
    """Is this message substantive enough to justify a web-grow? Real questions yes; bare
    acknowledgements/greetings no. Explicit 'search X' requests bypass this entirely."""
    s = "".join(ch for ch in (q or "").lower() if ch.isalnum() or ch.isspace()).strip()
    return bool(s) and s not in _PLEASANTRIES

_COMPARE_SYSTEM = (
    "You compare knowledge items. Using ONLY the CONTEXT below, output GitHub-flavored markdown with "
    "exactly these three sections:\n"
    "**Agreements** — where the items concur\n"
    "**Conflicts** — where they contradict each other; name which is more authoritative or recent if "
    "the context lets you judge\n"
    "**Gaps** — relevant questions the items do not answer\n"
    "Cite items as [n]. If a section has nothing, write \"None.\".\n\nCONTEXT:\n")

_FU_SYSTEM = ("Suggest 3 short, specific follow-up questions a user might ask next, based on the "
              "question and answer. Return STRICT JSON {\"questions\":[\"q1\",\"q2\",\"q3\"]}.")


async def _build_context(q: str, viewer, scope_ids: list[str], deep: bool = False) -> tuple[list[dict], float | None]:
    """Permission-scoped context nodes: from the selection if given, else hybrid retrieval. Each node
    also carries `raw` — its full source-page text — so the chat reasons over the real page, not just
    the terse extracted answer.

    Returns ``(ctx, top_cosine)`` where ``top_cosine`` is the best dense similarity of the whole-brain
    retrieval (before the relevance floor) so the caller can tell a confident hit from WEAK coverage —
    nearby-but-not-actually-answering nodes — and grow the web to supplement. ``None`` for a scoped
    selection (the caller chose those nodes; we don't second-guess coverage).

    ``deep`` = the user's "work through the nodes' raw source pages" toggle: reason over the FULL stored
    raw pages (and live-fetch any that aren't archived yet, working through the node's link), at the cost
    of latency. Default (False) = fast: archived text only, tighter budget, no live scrape."""
    ctx: list[dict] = []
    top: float | None = None
    if scope_ids:
        n = 0
        for i in scope_ids[:_settings.chat_scope_max]:   # cover the whole selection (≤ max; above → map-reduce)
            node = await get_node(i, viewer)           # permission-checked per id (client-supplied)
            if not node:
                continue
            n += 1
            ctx.append({"n": n, "qa_id": node["qa_id"], "label": node.get("label") or "node",
                        "answer": _strip_tags(node.get("answer") or node.get("context") or "")[:700],
                        "source_link": node.get("source_url") or ""})
    else:
        res = await hybrid.search(q, viewer, top_k=6)        # already permission-scoped
        # Apply a relevance FLOOR: hybrid.search always returns the nearest nodes (no floor), so a
        # whole-brain chat would otherwise "ground" on irrelevant neighbours and never miss. Keep only
        # nodes whose top cosine clears the floor → a genuinely-uncovered question yields empty ctx,
        # which triggers the web-grow fallback in the endpoint (search on the user's behalf).
        dense = res.get("dense") or {}
        ranked = (res.get("ranked") or [])[:6]
        top = max((dense.get(i, 0.0) for i in ranked), default=None)  # best match BEFORE the floor
        ids = [i for i in ranked if dense.get(i, 0.0) >= _settings.chat_relevance_floor]
        bodies = await fetch_nodes_by_ids(ids)
        n = 0
        for i in ids:
            b = bodies.get(i)
            if not b:
                continue
            n += 1
            ctx.append({"n": n, "qa_id": i, "label": b.get("label") or "node",
                        "answer": _strip_tags(b.get("answer") or b.get("context") or "")[:700],
                        "source_link": b.get("source_url") or ""})
    # FAST (default): chat is INTERACTIVE — never block first-token on a live page scrape (that stalled
    # chat ~14s/page) and cap the raw context tight (a 40k-char prompt decodes ~2 tok/s → ~40s answers).
    # Use ARCHIVED text only + the node's concise excerpt answer.
    # DEEP (user toggle): reason over the FULL stored raw pages and live-fetch any not-yet-archived link
    # → richer/grounded but slower. Background grow/reason paths always use the full budget.
    if deep:
        per_node, total, max_nodes, live = (_settings.reason_raw_per_node, _settings.reason_raw_total,
                                            _settings.reason_raw_nodes, _settings.reason_raw_live_fetch)
    else:
        per_node, total, max_nodes, live = (min(_settings.reason_raw_per_node, 3500),
                                            min(_settings.reason_raw_total, 14000),
                                            min(_settings.reason_raw_nodes, 5), False)
    raw = await fetch_source_texts([c["qa_id"] for c in ctx], viewer, per_node, total, max_nodes,
                                   live_fetch=live, live_timeout=_settings.reason_raw_live_timeout,
                                   query=q)
    for c in ctx:
        # Tags out of the prompt: chat answers are human-facing, and a model can't echo a
        # positional tag it never sees. (Agent surfaces keep tags — they don't come through here.)
        c["raw"] = _strip_tags(raw.get(c["qa_id"], ""))
    return ctx, top


def _merge_ctx(base: list[dict], extra: list[dict]) -> list[dict]:
    """Combine two context lists (e.g. the weak brain hits + freshly-grown web nodes), dropping
    duplicates by qa_id and renumbering [n] sequentially, capped at chat_scope_max."""
    out: list[dict] = []
    seen: set = set()
    for c in list(base) + list(extra):
        qid = c.get("qa_id")
        if qid in seen:
            continue
        seen.add(qid)
        out.append({**c, "n": len(out) + 1})
        if len(out) >= _settings.chat_scope_max:
            break
    return out


def _context_block(ctx: list[dict]) -> str:
    """Format context for the LLM. When a node's full source page is available, give that verbatim
    instead of the short answer so the model can ground in the real content."""
    out = []
    for c in ctx:
        src = f' (source: {c["source_link"]})' if c.get("source_link") else ""
        if c.get("raw"):
            out.append(f'[{c["n"]}] {c["label"]}{src}\nSOURCE PAGE:\n{c["raw"]}')
        else:
            out.append(f'[{c["n"]}] {c["label"]} — {c["answer"]}{src}')
    return "\n\n".join(out)


@router.get("/chat")
async def chat(
    request: Request,
    q: str = Query("", description="the user's message"),
    conversation_id: str = Query(None, description="continue an existing conversation"),
    scope: str = Query(None, description="comma-separated node ids to ground the chat in (selection)"),
    mode: str = Query("chat", description="chat | compare"),
    near: str = Query("", description="caller's region — biases the web-grow fallback toward local results when the question has local intent"),
    deep: bool = Query(False, description="reason over the nodes' FULL stored raw source pages (slower)"),
    deep_research: bool = Query(False, description="iterative targeted web research: reformulate the question into sub-queries, multi-pass grow, grade coverage, retry, then answer (slower, thorough)"),
    principal: Principal = Depends(require_login),
) -> StreamingResponse:
    """Streamed, grounded brain-chat (SSE). Needs the install's chat model."""
    plan = await billing_mod.resolve_llm_access(principal.user_id, principal.viewer.tenant_id)
    if plan is None:
        raise HTTPException(status_code=402, detail="AI is not set up on this install. An admin connects a model (see docs/models.md).")
    viewer = principal.viewer
    q = (q or "").strip()
    scope_ids = [s for s in (scope or "").split(",") if s.strip()]
    is_compare = (mode or "chat").lower() == "compare"
    if not q and not is_compare:
        raise HTTPException(status_code=400, detail="Empty message.")

    async def gen():
        try:
            # 1) resolve / create the conversation thread
            cid = conversation_id
            if cid:
                if not await chat_store.owns(cid, principal.user_id):
                    cid = None
            if not cid:
                title = (q or ("Compare " + str(len(scope_ids)) + " nodes"))[:120]
                cid = await chat_store.create_conversation(principal.user_id, viewer.tenant_id, scope_ids, title)
            yield "data: " + json.dumps({"type": "meta", "conversation_id": cid}) + "\n\n"

            # 1b) DEEP RESEARCH — the user asked for a thorough web dig on a specific question. Route
            # through the iterative engine (reformulate → multi-pass grow → grade → retry → answer)
            # instead of the single-pass grow. It streams progress + sources + the answer tokens; we
            # persist the turn and offer follow-ups exactly like a normal chat turn.
            if deep_research and q and not is_compare:
                from analysis import deep_research as dr
                parts: list[str] = []
                dr_sources: list[dict] = []
                _drh = ""
                try:
                    from routers.graph_view import _client_ip as _cip_fn0
                    _cip0 = _cip_fn0(request)
                    _ln0 = await geo.local_now(_cip0)
                    _gl0 = await geo.from_ip(_cip0)
                    _drh = ", ".join(x for x in (_gl0.get("city"), _gl0.get("region"), _gl0.get("country")) if x)
                    _drt = _ln0.date().isoformat() if _ln0 else ""
                except Exception:
                    _drh, _drt = "", ""
                async for ev in dr.deep_research(q, viewer, plan, near=near, scope_ids=scope_ids or None,
                                                 today=_drt, location=_drh):
                    t = ev.get("type")
                    if t == "answer":
                        continue                                   # the answer also arrives as tokens
                    if t == "node":
                        nid = (ev.get("item") or {}).get("id")
                        if nid:
                            yield "data: " + json.dumps({"type": "node", "id": nid}) + "\n\n"
                        continue
                    if t == "sources":
                        dr_sources = ev.get("items") or []
                    if t == "token":
                        parts.append(ev["text"])
                    if t != "done":
                        yield "data: " + json.dumps(ev) + "\n\n"
                answer = "".join(parts).strip()
                if not is_compare and answer:
                    try:
                        fu, _uu = await generate_json(_FU_SYSTEM, f"Q: {q}\nA: {answer[:800]}", max_tokens=180, plan=plan)
                        qs = [s for s in ((fu or {}).get("questions") or []) if isinstance(s, str)][:3]
                        if qs:
                            yield "data: " + json.dumps({"type": "followups", "items": qs}) + "\n\n"
                    except Exception:
                        pass
                await chat_store.add_message(cid, "user", q, None, 0)
                await chat_store.add_message(cid, "assistant", answer, dr_sources, 0)
                yield "data: " + json.dumps({"type": "done", "conversation_id": cid}) + "\n\n"
                return

            # Tell the viewer what's happening BEFORE the (possibly multi-second) retrieval, so the
            # chat bubble shows live progress instead of a bare blinking caret while we work.
            yield "data: " + json.dumps({"type": "status", "text": "Searching your brain…"}) + "\n\n"

            # 2) retrieval-grounded context (glass-box: tell the viewer which nodes we use)
            ctx, top = await _build_context(q, viewer, scope_ids, deep=deep)

            # 2b) WEB-GROW — the brain doesn't (adequately) cover this yet, so search on the user's
            # behalf using the SAME discovery+extraction pipeline as a normal search (creates real,
            # reusable nodes) and MERGE the fresh pages into the grounding. Never for compare. Fires on:
            #   • a true miss (no context at all),
            #   • an EXPLICIT search request ("can you look up X") — even if near-neighbours exist, and
            #   • WEAK coverage — whole-brain retrieval returned some nodes but its best match is only
            #     marginally above the floor (< chat_confident_floor), i.e. related-but-may-not-answer.
            # This is why "how do they pay $8 drivers?" no longer dead-ends on tangential Spark nodes.
            explicit = _wants_web_search(q)
            # auto-grow (miss / weak coverage) only for substantive turns; explicit "search X" always grows.
            auto = (not ctx or ((not scope_ids) and (top is not None)
                                and top < _settings.chat_confident_floor)) and _worth_growing(q)
            # A single-pass grow/weak turn is exactly where DEEP research helps — offer it after the answer
            # so the user discovers the capability at the moment it matters (they didn't know to toggle it).
            offer_deep = bool(q and not is_compare and not deep_research and (explicit or auto))
            if (q and not is_compare and _settings.chat_grow_results > 0 and web_search.available()
                    and (explicit or auto)):
                yield "data: " + json.dumps({"type": "growing", "query": q}) + "\n\n"
                try:
                    from graphs import web_growth_graph
                    grow_plan = await billing_mod.extraction_plan(getattr(viewer, "tenant_id", None) or "")
                    # Region-aware only on explicit local intent, so general questions aren't constrained.
                    grow_q = (f"{q} {near}".strip()
                              if (near and geo.wants_local(q) and not geo.query_place_terms(q)) else q)
                    grown_ids: list[str] = []
                    async for ev in web_growth_graph.stream(grow_q, viewer, grow_plan,
                                                            max_results=_settings.chat_grow_results):
                        if ev.get("type") == "searching":
                            yield "data: " + json.dumps(ev) + "\n\n"
                        elif ev.get("type") == "node" and (ev.get("item") or {}).get("id"):
                            grown_ids.append(ev["item"]["id"])
                    if grown_ids:
                        grown_ctx, _ = await _build_context(q, viewer, grown_ids, deep=deep)
                        # Keep the original (weak but on-topic) hits AND the fresh web pages together.
                        ctx = _merge_ctx(ctx, grown_ctx)
                except Exception as e:
                    logger.warning(f"chat web-grow fallback failed: {e}")

            # The full source-page text (`raw`) is for the LLM prompt only — don't ship it to the
            # browser; the glass-box "sources" event just needs the lightweight node refs.
            client_items = [{k: v for k, v in c.items() if k != "raw"} for c in ctx]
            yield "data: " + json.dumps({"type": "sources", "items": client_items}) + "\n\n"
            for c in ctx:
                yield "data: " + json.dumps({"type": "node", "id": c["qa_id"]}) + "\n\n"
            if not ctx:
                # Reached only when even a web-grow turned up nothing usable (or grow is off/unavailable).
                # Never imply we "can't search" — we did; the web just had nothing groundable.
                msg = ("I searched the brain and the web but couldn't find anything solid to ground an "
                       "answer on. Try rephrasing, or narrow the question." if web_search.available()
                       else "Nothing in the accessible brain to ground that on yet.")
                yield "data: " + json.dumps({"type": "token", "text": msg}) + "\n\n"
                await chat_store.add_message(cid, "user", q or "(compare)", None, 0)
                await chat_store.add_message(cid, "assistant", msg, [], 0)
                yield "data: " + json.dumps({"type": "done", "conversation_id": cid}) + "\n\n"
                return

            # 3) build the prompt (system carries the context; history gives multi-turn memory).
            # DATE + LOCATION header (founder 2026-07-22): every LLM surface — chat, reason
            # (deep), compare — gets the caller's local date and IP-derived location, same as
            # the featured answer. Without them the model can't resolve "here"/"today" or pick
            # local units; the header forbids location overriding a place the user names.
            _hdr = ""
            try:
                from routers.graph_view import _client_ip as _cip_fn
                _cip = _cip_fn(request)
                _lnow = await geo.local_now(_cip)
                _gl = await geo.from_ip(_cip)
                _locs = ", ".join(x for x in (_gl.get("city"), _gl.get("region"),
                                              _gl.get("country")) if x) or (near or "")
                _hdr = ((f"TODAY (user's local date): {_lnow.date().isoformat()}\n" if _lnow else "")
                        + (f"USER LOCATION (IP-derived, approximate — never overrides a place the "
                           f"user names explicitly): {_locs}\n" if _locs else ""))
                if _hdr:
                    _hdr += "\n"
            except Exception:
                _hdr = ""
            system = _hdr + (_COMPARE_SYSTEM if is_compare else _CHAT_SYSTEM) + _context_block(ctx)
            messages = await chat_store.get_history(cid, limit=8)
            user_msg = q or "Compare and contrast these items."
            messages.append({"role": "user", "content": user_msg})

            # Last status before the model's first token — reading the (possibly large) source pages
            # then decoding can take a beat; keep the bubble alive rather than blank.
            yield "data: " + json.dumps({"type": "status", "text": "Reading sources & composing…"}) + "\n\n"

            # 4) stream the grounded answer
            parts, total = [], 0
            async for ev in generate_stream(system, messages, max_tokens=900, plan=plan):
                if ev["type"] == "token":
                    parts.append(ev["text"])
                    yield "data: " + json.dumps({"type": "token", "text": ev["text"]}) + "\n\n"
                elif ev["type"] == "usage":
                    total += int(ev.get("total", 0) or 0)
                elif ev["type"] == "error":
                    yield "data: " + json.dumps({"type": "token", "text": "\n\n_(generation interrupted)_"}) + "\n\n"
            answer = "".join(parts).strip()

            # 5) follow-up suggestions (chat mode only)
            if not is_compare and answer:
                try:
                    fu, uu = await generate_json(_FU_SYSTEM, f"Q: {q}\nA: {answer[:800]}", max_tokens=180, plan=plan)
                    total += int((uu or {}).get("total", 0) or 0)
                    qs = [s for s in ((fu or {}).get("questions") or []) if isinstance(s, str)][:3]
                    if qs:
                        yield "data: " + json.dumps({"type": "followups", "items": qs}) + "\n\n"
                except Exception:
                    pass

            # 6) meter + persist
            if total and getattr(plan, "meter", False) and getattr(plan, "tenant_id", None):
                try:
                    await billing_mod.record_usage(plan.tenant_id, total)
                except Exception:
                    pass
            await chat_store.add_message(cid, "user", user_msg, None, 0)
            await chat_store.add_message(cid, "assistant", answer, ctx, total)
            # Discoverability: on a weak/miss turn, offer a deeper multi-pass web dig (one click re-asks
            # the same question with deep_research=on).
            if offer_deep and answer:
                yield "data: " + json.dumps({"type": "offer_deep_research", "q": q}) + "\n\n"
            yield "data: " + json.dumps({"type": "done", "conversation_id": cid}) + "\n\n"
        except Exception as e:
            yield "data: " + json.dumps({"type": "token", "text": f"Chat failed: {e}"}) + "\n\n"
            yield "data: " + json.dumps({"type": "done"}) + "\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no",
                                      "Connection": "keep-alive"})


@router.get("/chat/conversations")
async def list_conversations(principal: Principal = Depends(require_login)) -> dict:
    return {"conversations": await chat_store.list_conversations(principal.user_id)}


@router.get("/chat/conversations/{conversation_id}")
async def get_conversation(conversation_id: str, principal: Principal = Depends(require_login)) -> dict:
    if not await chat_store.owns(conversation_id, principal.user_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"messages": await chat_store.get_messages(conversation_id)}


@router.delete("/chat/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str, principal: Principal = Depends(require_login)) -> dict:
    if not await chat_store.delete_conversation(conversation_id, principal.user_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"ok": True}
