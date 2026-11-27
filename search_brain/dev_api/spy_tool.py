"""
spy orchestration — the fast lookup, and what happens when the corpus cannot answer it.

Separate module by intent: `spy` must never be able to break `/v1/search`. It reuses the corpus
(read-only) and the growth engine (unchanged), and imports a few helpers from dev_api.tools
WITHOUT modifying any of them.

The miss path is the interesting half. `spy` cannot serve an empty result set — a lookup tool that
answers "nothing" on a topic the web covers is worse than a slow one. So on a miss it does exactly
what the research path does: publishes the live discovery previews immediately and lets fetching,
extracting and indexing run detached. Nodes are created as usual; the caller simply is not made to
wait for them. The topic is hot within seconds, and every later `spy` on it is a millisecond
corpus hit.

That means `spy` has two honest latency modes and says which one it used. A caller building on a
latency promise has to be able to tell a ~200ms corpus answer from a ~3s bundle of unverified web
previews, and the payload must never blur them.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any

from loguru import logger

from models import Viewer
from retrieval import spy as spy_mod
# Read-only reuse. These are the research path's helpers and are NOT modified here — the discovery
# memo in particular means a speculative call and the grow that follows share ONE web fetch.
from dev_api.tools import (_grow_prep, _discovery_query, usable_discovery_text,
                           _canon_url, _BG_GROWS)

MAX_LIMIT = 50
# How long the miss path will wait for discovery before giving up and answering honestly short.
# Above the 15s discovery cap would mean promising something discovery itself will not deliver.
DISCOVERY_WAIT_S = 15.0


def _coverage(text: str, terms: list[str]) -> int:
    """How many of the query's informative terms this text contains. Deliberately the SAME
    question the SQL asks of stored rows, so the two are on ONE scale — unlike their scores,
    which are a corpus fusion on one side and a discovery cosine on the other and cannot be
    compared. Prefix match rather than exact, so "farmer" counts "farmers"; it only has to
    agree with the SQL closely enough to ORDER by, not to gate."""
    t = (text or "").lower()
    return sum(1 for w in terms if w and w.lower()[:6] in t)


def _preview(d: dict) -> dict:
    """A discovery result as a spy row. node_id null + indexed false is the whole contract: this
    has been seen on the web and nothing more — not fetched, not cleaned, not stored, not citable."""
    return {"node_id": None, "label": d.get("title"), "snippet": (d.get("content") or "").strip(),
            "answer": (d.get("content") or "").strip(), "source_url": d.get("url"),
            "score": round(float(d.get("score") or 0.0), 4), "indexed": False}


def _row(r: dict) -> dict:
    """A stored node as a spy row. Lean by design — no badges, no highlights, no composed answer."""
    body = (r.get("answer") or "").strip()
    return {"node_id": r.get("node_id"), "label": r.get("label"),
            "snippet": body[:400], "answer": body, "source_url": r.get("source_url"),
            "content_date": (r.get("content_date").isoformat()
                             if hasattr(r.get("content_date"), "isoformat") else r.get("content_date")),
            "score": r.get("score"), "indexed": True}


async def t_spy(viewer: Viewer, args: dict, *, max_results: int = 50) -> dict[str, Any]:
    """Fast lookup with an honest fallback. See the /v1/spy docstring for the caller contract."""
    # Late import, matching how dev_api.tools reaches the same singletons — importing
    # routers.graph_view at module scope would create a cycle through the router package.
    from routers import graph_view as _gv
    t0 = time.monotonic()
    q = str(args.get("query") or "").strip()
    if not q:
        return {"matched": False, "mode": "corpus", "count": 0, "results": [],
                "message": "query is required", "took_ms": 0}

    try:
        limit = int(args.get("limit") or 10)
    except (TypeError, ValueError):
        limit = 10
    limit = max(1, min(limit, MAX_LIMIT, max_results))
    # Grow when the corpus comes back with FEWER than this. Defaults to the FULL limit, not 1.
    #
    # It was 1 ("grow only when empty") to protect the fast path, and that was wrong: a topic
    # holding four nodes served four forever, because any result at all suppressed the top-up.
    # Founder hit exactly that — a kite grow was cut short at 4 nodes and every later lookup
    # returned those 4 and never went back for the rest. A partial corpus is the common case, not
    # the exception, so "some results" cannot be the bar for "done".
    #
    # The cost is honest: a topic we hold thinly now pays a few seconds to fill out, once, and is
    # fast and complete from then on. Callers who want a hard latency ceiling pass grow:false or a
    # lower min_results.
    try:
        min_results = int(args.get("min_results") or limit)
    except (TypeError, ValueError):
        min_results = limit
    min_results = max(1, min(min_results, limit))
    grow_ok = args.get("grow") is not False
    _ip = str(args.get("_ip") or "")

    # Discovery starts BEFORE the corpus lookup, so a miss does not pay for it serially. On a hit
    # the speculative fetch is simply discarded — SearXNG is self-hosted, so an unused call costs
    # its own egress and nothing else.
    _prep: tuple | None = None
    if grow_ok and _gv.web_search.available():
        try:
            _prep = await _grow_prep(_discovery_query(q), viewer.tenant_id, _ip)
            from graphs.web_growth_graph import planned_discovery_n as _pdn
            # rank=False: spy gates on mandatory terms and fuses with its own dense+lexical
            # score immediately after, so the provider-side semantic ordering is work it throws
            # away — and it was 5,572ms of a 7,314ms cold call. The grow below still fetches a
            # RANKED set for ingestion (different memo key), off the critical path.
            _gv.web_search.start_speculative(_prep[0], country=_prep[2],
                                             max_results=await _pdn(), rank=False)
        except Exception as e:
            logger.debug(f"spy: speculative discovery skipped: {e}")
            _prep = None

    _t_pre = time.monotonic()
    view = await spy_mod.lookup(q, viewer, limit=limit)
    _t_look = time.monotonic()
    rows = []
    for _src in (view.get("results") or []):
        _r = _row(_src)
        _r["coverage"] = int(_src.get("coverage") or 0)
        rows.append(_r)
    logger.info(f"t_spy legs: prelude {(_t_pre-t0)*1000:.0f}ms | lookup {(_t_look-_t_pre)*1000:.0f}ms "
                f"| total-so-far {(_t_look-t0)*1000:.0f}ms '{q[:34]}'")

    # Corpus mode returns HERE, before the merge-sort further down — so it has to apply the same
    # ordering itself or the `ordering` field is a lie for the common case. It was: rows came back
    # in the SQL's fused-score order while the payload claimed coverage was the primary key.
    rows.sort(key=lambda r: (int(r.get("coverage") or 0), float(r.get("score") or 0.0)),
              reverse=True)

    if len(rows) >= min_results or not grow_ok or _prep is None:
        return {"matched": bool(rows), "mode": "corpus", "count": len(rows), "results": rows,
                "terms_required": view.get("terms_required"),
                "relaxed": view.get("relaxed"), "dense_used": view.get("dense_used"),
                "took_ms": int((time.monotonic() - t0) * 1000),
                **({} if rows else
                   {"message": "Nothing stored covers those terms." if not grow_ok else
                    "Nothing stored covers those terms, and the web could not be reached."})}

    # ---- MISS: serve the web, index behind the response --------------------------------------
    import billing as billing_mod
    grow_q, grow_ttl, cc = _prep
    tid = viewer.tenant_id
    try:
        if tid:
            cap = _gv._settings.sb_growth_daily_cap
            if not await billing_mod.rate_allow(f"apigrow:{tid}", per_day=cap) \
                    or await billing_mod.growth_count_today(tid) >= cap:
                return {"matched": bool(rows), "mode": "corpus", "count": len(rows),
                        "results": rows, "took_ms": int((time.monotonic() - t0) * 1000),
                        "message": "this account has reached its limit for new material today"}
            await billing_mod.log_growth(tid, q)
    except Exception as e:
        # Fail CLOSED on the spend gate: an unknown budget is not permission to spend.
        logger.warning(f"spy: grow cap check failed (fail-closed): {e}")
        return {"matched": bool(rows), "mode": "corpus", "count": len(rows), "results": rows,
                "took_ms": int((time.monotonic() - t0) * 1000),
                "message": "temporarily limited to existing material"}

    try:
        disc = await asyncio.wait_for(
            _gv.web_search.discover(grow_q, country=cc, rank=False), timeout=DISCOVERY_WAIT_S)
    except Exception as e:
        logger.warning(f"spy: discovery failed for '{q[:50]}': {e}")
        disc = []

    seen = {_canon_url(r.get("source_url") or "") for r in rows}
    previews = []
    for d in (disc or []):
        u = _canon_url(d.get("url") or "")
        if not u or u in seen:
            continue
        # Same evidence bar as every other provisional card: a nav dump is not a result, and on a
        # miss these previews are the entire answer.
        if not usable_discovery_text((d.get("content") or "").strip()):
            continue
        seen.add(u)
        previews.append(_preview(d))
        if len(rows) + len(previews) >= limit:
            break

    # Node creation runs as usual — detached. Strong ref: a bare task can be garbage-collected
    # mid-flight, which would silently abandon the indexing this whole path depends on.
    if disc:
        async def _bg() -> None:
            try:
                eplan = await billing_mod.extraction_plan(tid or "")
                async for _ in _gv._grow_stream(grow_q, viewer, eplan,
                                                   ttl_days=grow_ttl, country=cc):
                    pass
            except Exception as e:
                logger.warning(f"spy: background grow ended for '{q[:40]}': {e}")
        task = asyncio.create_task(_bg())
        _BG_GROWS.add(task)
        task.add_done_callback(_BG_GROWS.discard)

    # ORDER BY HOW MUCH OF THE QUESTION EACH RESULT COVERS, across BOTH groups.
    #
    # Stored-first was right about scores being incomparable and wrong about what follows from
    # it. Reported live: a page containing "smallholder" once, in passing, was served as the top
    # result for "how can we sell software to rural farmers" — above previews that actually
    # answered it — because it happened to be stored. Coverage gives the two groups one honest
    # axis, so a barely-relevant stored row sinks beneath a preview that covers the question.
    # Citable still wins ties: same coverage, prefer the thing that is verified and durable.
    _terms = view.get("terms_all") or []
    _min_cov = int(view.get("coverage_required") or 1)
    for _r in rows:
        _r["_cov"] = int(_r.get("coverage", 0) or 0)
    for _p in previews:
        _p["_cov"] = _coverage(f"{_p.get('label') or ''} {_p.get('snippet') or ''}", _terms)
    out = sorted(rows + previews,
                 key=lambda r: (r.get("_cov", 0), 1 if r.get("node_id") else 0,
                                float(r.get("score") or 0.0)),
                 reverse=True)
    # Publish the number that ACTUALLY sorted the list. `score` alone was decoration: a caller saw
    # 0.93, 0.90, 0.87, 0.77, then 1.0 and could only read it as a broken sort. coverage is the
    # primary key, score the tiebreak within equal coverage — both visible, order now explicable.
    for _r in out:
        _r["coverage"] = _r.pop("_cov", 0)
    n_prev = sum(1 for r in out if not r.get("node_id"))
    return {
        "matched": bool(out), "mode": "web", "count": len(out), "results": out,
        "indexing": bool(disc),
        # NO PROSE ABOUT HOW RETRIEVAL WORKS. `guarantee_note` and `ordering` used to carry
        # sentences explaining the term gate, the coverage sort and the dense bypass — written to
        # stop the payload contradicting itself, and the effect was a running description of the
        # engine's design shipped to every caller and read aloud by any model. A response should
        # show WHAT was found and whether it can be trusted (node_id / indexed), never how.
        "took_ms": int((time.monotonic() - t0) * 1000),
        "message": (f"{len(rows)} stored result(s) plus {n_prev} unverified web preview(s) — the "
                    "previews are not stored or citable yet. Ask again shortly and they will be."
                    if rows and n_prev else
                    "Serving what the web just returned — unverified previews, not yet stored or "
                    "citable. Ask again shortly and they will be."
                    if n_prev else
                    "Nothing stored covers those terms and the web returned nothing usable."),
    }
