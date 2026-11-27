"""GET/POST /brain/search — Q&A-primary retrieval, depth=context.
Anonymous-capable + ZERO LLM (free standard search). Identity comes from the verified
token (Viewer), never from query params."""
from __future__ import annotations

import asyncio
import json
from typing import Any, Optional

from fastapi import APIRouter, Depends, Query, Request
from loguru import logger

from models import SearchRequest, SearchResult, Viewer
from retrieval import (hybrid, confidence, analysis as analysis_mod, fallback, reranker, facets, term_coverage,
                       highlight as highlight_mod, sentence_index, synthesis as synthesis_mod,
                       query_intent as query_intent_mod, freshness as freshness_mod)
from graph.nodes import fetch_nodes_by_ids, bump_usage
from graph.edges import get_conflicts
from database import get_pool, get_knowledge_pool
from auth import current_principal, Principal
from config import get_settings
from routers.geo import client_ip as _trusted_ip
import billing as billing_mod

settings = get_settings()

router = APIRouter(prefix="/brain", tags=["search"])

# Nodes whose sentence-vector re-index is already in flight (LRU recovery below) — bounded so
# crafted query storms can't fan out unbounded background embed calls.
_SENT_REINDEX_INFLIGHT: set = set()


def _is_low_value(query: str) -> bool:
    """MH6: junk/low-value query → don't log as growth demand (keeps the index + analytics clean).
    Surface-only heuristic (sector-agnostic): too short, or no real word."""
    q = (query or "").strip()
    if len(q) < 4:
        return True
    words = [w for w in q.replace("?", " ").split() if any(c.isalpha() for c in w)]
    return not any(len(w) >= 3 for w in words)


async def _log_miss(query: str, viewer: Viewer) -> None:
    """Record a search miss (demand signal the auto-crawler grows on). Shared DB, best-effort."""
    if _is_low_value(query):
        return
    try:
        pool = await get_pool()
        tid = getattr(viewer, "tenant_id", None)
        await pool.execute(
            "INSERT INTO sb_events (event_type, query, tenant_id) VALUES ('miss',$1,$2::uuid)",
            query, (tid if tid else None))
    except Exception:
        pass


async def _log_highstakes(query: str, qa_id: str, viewer: Viewer) -> None:
    """Governance audit trail for high-stakes answers (I5). Best-effort."""
    try:
        pool = await get_pool()
        tid = getattr(viewer, "tenant_id", None)
        await pool.execute(
            "INSERT INTO sb_events (event_type, qa_id, query, tenant_id) VALUES ('high_stakes',$1::uuid,$2,$3::uuid)",
            qa_id, query, (tid if tid else None))
    except Exception:
        pass


@router.get("/search", response_model=SearchResult)
async def search_get(
    request: Request,
    q: str = Query(..., description="search query"),
    top_k: int = Query(default=5),
    depth: str = Query(default="context", description='"context" or "analysis"'),
    principal: Principal = Depends(current_principal),
) -> SearchResult:
    """Browser-friendly GET variant: /brain/search?q=...  (same logic as POST)."""
    # Trusted-hop extraction (cf-connecting-ip → rightmost XFF → socket peer): behind nginx the
    # socket peer IS the proxy, so request.client.host geolocated the server, never the caller.
    return await _run_search(SearchRequest(query=q, top_k=top_k, depth=depth), principal,
                             client_ip=_trusted_ip(request))


@router.post("/search", response_model=SearchResult)
async def search(request: Request, req: SearchRequest,
                 principal: Principal = Depends(current_principal)) -> SearchResult:
    return await _run_search(req, principal, client_ip=_trusted_ip(request))


@router.get("/suggest")
async def suggest(q: str = Query(..., min_length=1), limit: int = Query(default=8),
                  principal: Principal = Depends(current_principal)) -> dict:
    """NH6 suggested-questions autocomplete. Drawn from node LABELS/TOPICS (never the hidden
    match-key question), permission-scoped. Anonymous-capable, zero-LLM."""
    from permissions.visibility import sql_clause
    clause, params = sql_clause(principal.viewer, next_param_idx=2)
    limit = max(1, min(int(limit), 20))
    pool = await get_knowledge_pool()
    rows = await pool.fetch(
        f"""SELECT DISTINCT label FROM sb_qa_nodes
            WHERE label IS NOT NULL AND label <> '' AND (label ILIKE $1 OR topic ILIKE $1) AND {clause}
            ORDER BY label LIMIT {limit}""", f"%{q.strip()}%", *params)
    return {"suggestions": [r["label"] for r in rows]}


def _provenance(body: dict) -> tuple[Optional[str], Optional[list[int]]]:
    """Pull the verbatim source quote (+ paragraph refs) from a node's stored provenance.
    Returns (evidence, refs) — the trust receipt shown beneath the highlighted snippet."""
    p = body.get("provenance")
    if isinstance(p, str):
        try:
            p = json.loads(p)
        except Exception:
            p = None
    if not isinstance(p, dict):
        return None, None
    ev = highlight_mod.clean_quote(p.get("evidence") or "") or None
    refs = []
    for x in (p.get("paragraph_refs") or []):
        try:
            refs.append(int(x))
        except (TypeError, ValueError):
            continue
    return ev, (refs or None)


async def _synthesize(query: str, ranked: list[str], qvec, plan) -> Optional[dict[str, Any]]:
    """Step 3 (paid/LLM tier): fuse the top matched nodes into one cited answer. Each source
    carries its highlighted sentence + verbatim evidence for display. Best-effort; None to keep
    the single-node highlight."""
    top_ids = ranked[:4]
    if len(top_ids) < 2:
        return None
    bodies = await fetch_nodes_by_ids(top_ids)
    sv_bulk = await sentence_index.get_sentences_bulk(top_ids)
    srcs: list[dict[str, Any]] = []
    for qid in top_ids:
        b = bodies.get(qid)
        if not b:
            continue
        ftext = b.get("answer") or b.get("context") or ""
        shl = await highlight_mod.highlight(query, ftext, qvec=qvec,
                                            sentence_vectors=sv_bulk.get(qid) or None)
        ev, _refs = _provenance(b)
        srcs.append({"qa_id": qid, "label": b.get("label"), "answer": ftext,
                     "source_link": b.get("source_url"), "snippet": shl["snippet"], "evidence": ev})
    return await synthesis_mod.synthesize(query, srcs, plan)


async def _run_search(req: SearchRequest, principal: Principal, allow_grow: bool = True,
                      client_ip: str = "") -> SearchResult:
    # allow_grow=False (developer API / MCP tier): CACHED-ONLY reads — no miss logging, no
    # grow-on-miss node creation, no passage-node spawning. Retrieval + extractive answers
    # over what's already archived only, so a read can never trigger a write or a fetch.
    viewer = principal.viewer
    # Query understanding (FREE, rules-first): temporal intent + relative-date resolution. Drives
    # fresh-vs-cache routing below and biases ranking toward fresh nodes for time-sensitive queries.
    # Relative dates anchor to the CALLER's local day (IP timezone, offline lookup; "" → UTC) —
    # the server's UTC date is a day ahead of any user west of Greenwich every evening. Hoisted
    # (local_now never raises) so the dated-answer block below reuses the same anchor.
    from clients import geo as _geo
    _unow = await _geo.local_now(client_ip)
    try:
        # allow_llm=False: this is the interactive hot path — intent stays rules-only here (the
        # LLM judgement runs on the grow path where latency is acceptable). This surface was the
        # one search entry point missing the guard (cost audit 2026-07-25): with llm_fallback
        # enabled it would have fired a per-search model call.
        intent = await query_intent_mod.understand(req.query, tenant_id=viewer.tenant_id, now=_unow,
                                                   allow_llm=False)
    except Exception:
        intent = None
    qdf = float(getattr(intent, "qdf", 0.0) or 0.0)
    # Retrieve a WIDER pool than requested (run-4 P1b): the coverage re-rank below can only promote
    # what retrieval returned — with pool == top_k (5), the right entity-pair card often isn't in
    # the pool at all and the re-rank is a no-op. 12 mirrors the paragraph-flood window; the list
    # is cut back to top_k right after ordering, so response size and downstream cost don't change.
    _pool_k = max(int(req.top_k or 5), 12)
    res = await hybrid.search(req.query, viewer, _pool_k, qdf=qdf)
    # Resolve the caller's plan once (used by the optional reranker + lazy fallback). Anonymous = None.
    plan = None
    if not principal.is_anonymous:
        try:
            plan = await billing_mod.resolve_llm_access(principal.user_id, viewer.tenant_id)
        except Exception:
            plan = None
    # ALL-TIERS rerank (founder decision 2026-07-15): the module gates itself on the admin
    # kill-switch and fails open; `plan` is informational only. The old `if plan else` here made
    # this the ONE surface where anonymous/free callers skipped rerank, contradicting
    # /graph/search and the module contract (cost audit 2026-07-25 §9.1).
    ranked = await reranker.rerank(req.query, res["ranked"], plan)
    # Coverage-FIRST stable re-rank (run-4 P1b, port of the viewer's /graph/search ordering): a
    # result covering every informative query term outranks one covering only some, so a freshly
    # grown "b200 vs h200 bandwidth" node beats a high-cosine "h200 vs h100" page that never says
    # 'b200'. The corpus-level missing-term gate below can't catch this once SOME candidate carries
    # the term — ordering has to. Stable within equal coverage; fail-open on any error.
    try:
        _cover = await term_coverage.per_result_coverage_weighted(req.query, ranked)
    except Exception:
        _cover = {}
    if _cover:
        _pos = {qid: i for i, qid in enumerate(ranked)}
        ranked = sorted(ranked, key=lambda qid: (-_cover.get(qid, 0), _pos[qid]))
    ranked = ranked[:max(1, int(req.top_k or 5))]   # pool was widened for the re-rank only
    # Filters: structured facets (System A) + optional NL filter (System B, LLM → facets).
    filters = dict(req.filters or {})
    if req.as_of:
        filters["as_of"] = req.as_of
    if req.nl_filter and plan is not None:
        filters.update(await facets.translate_nl(req.nl_filter, plan))
    if filters:
        ranked = await facets.apply(ranked, filters)
    matched, conf, top = confidence.assess(ranked, res["dense"])

    # Freshness routing (QDF): for a time-sensitive query, a cached node that's stale for the
    # resolved date window is demoted to a MISS so the grow-on-miss path fetches fresh — this is
    # what stops "today's X" from serving yesterday's cached node.
    stale_demoted = False
    if matched and top and allow_grow:
        # allow_grow gate (run-4 P1b): the demote exists so the GROW path can fetch fresh. On
        # cached-only surfaces (developer API / MCP) there is no grow — demoting the best cached
        # match just re-routes to the extractive-archive fallback, which is how a "b200 vs h200"
        # query got served an h200-vs-h100 chunk. Cached-only callers keep the best cached match.
        try:
            if await freshness_mod.should_bypass_cache(intent, top, conf=conf):
                matched, stale_demoted = False, True
        except Exception:
            pass

    # Missing-facet gate (mirrors the viewer's /graph/search gate): the query names something NO
    # retrieved candidate contains while other terms ARE covered — the match is about a different
    # specific thing sharing vocabulary (wrong-route flights at ~0.60). Below the higher floor,
    # demote to a MISS so the grow path fetches the real answer instead of serving the wrong one.
    if matched and top and conf < settings.missing_term_floor:
        try:
            if await term_coverage.missing_terms(req.query, ranked):
                matched = False
        except Exception:
            pass

    if not matched or not top:
        if allow_grow:
            asyncio.create_task(_log_miss(req.query, viewer))   # demand signal for auto-growth (non-blocking)
        # I2/I3 lazy fallback: answer from an archived source body + grow a PERMANENT node so the next
        # identical query is a fast hit. Plan-holders get an LLM-synthesised answer; if there's no plan
        # (or synth comes back empty) we fall to a ZERO-LLM EXTRACTIVE answer — the matching chunk
        # verbatim — so even free/anon "the answer is in the raw body" cases get served AND registered.
        synth = None
        if plan is not None:
            synth = await fallback.lazy_answer(req.query, viewer, plan, qvec=res.get("qvec"))
            if synth and getattr(plan, "meter", False) and getattr(plan, "tenant_id", None):
                try:
                    await billing_mod.record_usage(plan.tenant_id, synth.get("tokens", 0))
                except Exception:
                    pass
        if synth is None:
            synth = await fallback.lazy_answer_extractive(req.query, viewer, qvec=res.get("qvec"))
        # Run-4 P1b, the seam that served "h200 vs h100" for a b200-vs-h200 query: the missing-facet
        # gate demotes a good match over a FILLER term ('exact' in no card), then this fallback
        # serves an archive chunk that carries the filler but MISSES the entity ('b200'). Hold the
        # fallback to the gate's own standard: its chunk must contain every informative query term
        # the candidate pool covered — else it is lexically WORSE than what was just demoted, and
        # the honest move is a miss (which routes to grow where allowed). Conservative: a stemming
        # mismatch can only decline the fallback, never serve a worse one. Sector-agnostic.
        if synth and (synth.get("answer") or "").strip():
            try:
                _terms = term_coverage.informative_terms(req.query)
                if len(_terms) >= 2:
                    _absent_all = await term_coverage.missing_terms(req.query, ranked)
                    _txt = (synth.get("answer") or "").lower()
                    _needed = [t for t in _terms if t not in _absent_all]
                    _gone = [t for t in _needed if t not in _txt]
                    if _gone and len(_gone) < len(_needed):
                        logger.info(f"fallback declined (chunk missing covered terms {_gone}) q='{req.query[:50]}'")
                        synth = None
            except Exception:
                pass
        if synth:
            if allow_grow:
                asyncio.create_task(fallback.grow_internal(req.query, synth))  # I3 — registered forever
            hl = await highlight_mod.highlight(req.query, synth["answer"], qvec=res.get("qvec"))
            return SearchResult(matched=True, confidence=conf, coverage=conf,
                                context=synth["answer"], answer=synth["answer"],
                                snippet=hl["snippet"], highlight_sentence_idx=hl["sentence_idx"],
                                source_link=synth.get("source_url"), label=synth.get("label"))
        # No node yet — but never a dead end. Signal that the live web-grow path can answer this.
        # On a freshness demote, prefer the date-resolved query for discovery (e.g. "X 2026-06-24").
        can_grow = plan is not None and allow_grow
        grow_q = (getattr(intent, "normalized_terms", None) or req.query) if stale_demoted else req.query
        return SearchResult(
            matched=False,
            confidence=conf,
            coverage=conf,
            can_grow=can_grow,
            grow_query=grow_q,
            stale=stale_demoted or None,
            message=("Refreshing this from the web — the cached answer is out of date."
                     if stale_demoted else
                     "Growing this from the web — fetching sources now."
                     if can_grow else
                     "Not in the brain yet. Sign in to grow it from the web."),
        )

    bodies = await fetch_nodes_by_ids([top])
    body = bodies.get(top)
    if not body:  # raced with a delete / permission edge — treat as miss
        return SearchResult(matched=False, confidence=conf, coverage=conf,
                            message="Match no longer available.")

    logger.debug(f"search hit qa={top} conf={conf}")
    asyncio.create_task(bump_usage([top]))   # MH7 most-used analytics (non-blocking)
    # MH4: surface any nodes that contradict the top match (never silently pick one).
    try:
        conflicts = await get_conflicts(top, viewer)
    except Exception:
        conflicts = []
    # Contract: context + link (+ answer for convenience). The caller's LLM composes the reply.
    # depth="analysis" → also attach the cluster-aware knowledge neighborhood (§7f).
    analysis = None
    if (req.depth or "context").lower() == "analysis":
        try:
            analysis = await analysis_mod.build(top, res.get("ranked", []), viewer, conf)
        except Exception as e:
            logger.warning(f"analysis build failed for qa={top}: {e}")
    # I5 high-stakes: cite the verbatim source-of-record passage (not the generated answer) + audit.
    source_passage = None
    if req.high_stakes:
        try:
            sp = await fallback.source_passage(top, req.query)
            if sp:
                source_passage = sp["passage"]
        except Exception as e:
            logger.warning(f"high-stakes passage failed for qa={top}: {e}")
        asyncio.create_task(_log_highstakes(req.query, top, viewer))
    # Extractive highlight (free, zero-LLM): surface the precise answer sentence(s) up front,
    # full paragraph stays in context/answer for "show full answer". Reuses the query embedding
    # and PRECOMPUTED sentence vectors (step 2) when present — no per-query sentence embed.
    full_text = body.get("answer") or body.get("context") or ""
    sv = await sentence_index.get_sentences(top)
    # LRU recovery (demand-paged, mirrors the eviction in prune_worker._sentence_lru): a served
    # node whose precomputed sentence vectors were evicted re-indexes in the BACKGROUND — this ask
    # uses the graceful no-vector highlight path, the next ask has vectors again. Fire-and-forget;
    # never blocks the response. The bounded in-flight set stops rapid repeat queries double-
    # spawning the same node and caps how fast crafted queries can drive background embed calls.
    if not sv and len(full_text) >= 300 and top not in _SENT_REINDEX_INFLIGHT \
            and len(_SENT_REINDEX_INFLIGHT) < 200:
        _SENT_REINDEX_INFLIGHT.add(top)

        async def _reindex(qid: str, text: str) -> None:
            try:
                await sentence_index.index_node(qid, text)
            except Exception:
                pass
            finally:
                _SENT_REINDEX_INFLIGHT.discard(qid)
        asyncio.create_task(_reindex(top, full_text))
    hl = await highlight_mod.highlight(req.query, full_text, qvec=res.get("qvec"),
                                       sentence_vectors=sv or None)
    # Demand-driven passage→node (ZERO-LLM): a HIT on a large source PAGE whose body answered the query
    # via a focused passage → promote that passage into its OWN node so the next identical query hits it
    # directly. The child keeps the page's source_url, so it can still reach the full raw page for deeper
    # analysis. Background, best-effort, deduped against an existing same-question node.
    try:
        sidx = hl.get("sentence_idx")
        if allow_grow and len(full_text) >= 600 and sidx is not None and sidx >= 0 and sv:
            lo, hi = max(0, sidx - 1), min(len(sv), sidx + 2)
            from retrieval.highlight import strip_para_tags
            passage = strip_para_tags(" ".join(t for t, _ in sv[lo:hi]).strip()) or (hl.get("snippet") or "")
            if 40 <= len(passage) < 0.7 * len(full_text):
                asyncio.create_task(fallback.spawn_passage_node(req.query, top, passage))
    except Exception:
        pass
    # Verbatim source quote backing the highlight (trust receipt — free, from stored provenance).
    evidence, evidence_refs = _provenance(body)

    # Step 3 (paid/LLM tier): when the caller has a plan and asks depth=analysis, fuse the top
    # matched nodes into one cited answer. Additive — the single-node fields above are unchanged.
    synthesized = None
    if plan is not None and (req.depth or "context").lower() == "analysis" and len(ranked) >= 2:
        try:
            synthesized = await _synthesize(req.query, ranked, res.get("qvec"), plan)
            if synthesized and getattr(plan, "meter", False) and getattr(plan, "tenant_id", None):
                try:
                    await billing_mod.record_usage(plan.tenant_id, synthesized.get("tokens", 0))
                except Exception:
                    pass
        except Exception as e:
            logger.warning(f"synthesis failed for '{req.query[:50]}': {e}")

    # Date-aware concise answer for a time-sensitive query, over the top matched nodes. PAID-ONLY (no
    # server LLM budget for free/anonymous callers) + gated on the synthesis toggle. Free callers still
    # get retrieval + the extractive highlight; runs on the synthesis model (admin-picked, can be lighter).
    dated_answer = None
    if plan is not None and getattr(intent, "is_time_sensitive", False):
        try:
            s_cfg = await billing_mod.get_setting("synthesis", {})
            if (s_cfg or {}).get("enabled", True):
                import datetime as _dt
                splan = await billing_mod.synthesis_plan(viewer.tenant_id or "", s_cfg)
                d_bodies = await fetch_nodes_by_ids(ranked[:4]) if len(ranked) >= 1 else {}
                d_srcs = [{"label": (d_bodies.get(q) or {}).get("label"),
                           "answer": (d_bodies.get(q) or {}).get("answer"),
                           "source_link": (d_bodies.get(q) or {}).get("source_url")}
                          for q in ranked[:4] if d_bodies.get(q)]
                # "As of <date>" = the CALLER's local date (same anchor the intent resolved with).
                # TARGET is the full resolved WINDOW, never just its first day: a bare-year query
                # ("fifa 2026 final") resolves to 2026-01-01..2026-12-31, and passing window_start
                # alone made the model anchor to Jan 1 and answer "has not yet occurred as of
                # January 1, 2026" for an event that happened in July (verified live 2026-07-20).
                _ws = getattr(intent, "window_start", None)
                _we = getattr(intent, "window_end", None)
                _target = _ws if not _ws or not _we or _we == _ws else f"{_ws} to {_we}"
                da = await synthesis_mod.concise_dated(
                    req.query, d_srcs, _unow.date().isoformat(), splan,
                    target=_target)
                dated_answer = (da or {}).get("answer")
        except Exception as e:
            logger.warning(f"dated answer failed for '{req.query[:50]}': {e}")

    return SearchResult(
        matched=True,
        confidence=conf,
        coverage=conf,
        dated_answer=dated_answer,
        context=body.get("context") or body.get("answer"),
        answer=body.get("answer"),
        snippet=hl["snippet"],
        highlight_sentence_idx=hl["sentence_idx"],
        evidence=evidence,
        evidence_refs=evidence_refs,
        synthesized=True if synthesized else None,
        synthesized_answer=(synthesized or {}).get("answer"),
        sources=(synthesized or {}).get("sources"),
        source_link=body.get("source_url"),
        qa_id=top,
        label=body.get("label"),
        conflicts=conflicts or None,
        source_passage=source_passage,
        analysis=analysis,
    )
