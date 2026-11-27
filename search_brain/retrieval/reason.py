"""
Decision-tree query mode (Phase 3) + glass-box trace (Phase 6 backend).

Instead of a one-shot hybrid lookup, this traces *how* the brain reaches an
answer: retrieve candidates → walk the graph to related nodes → keep/reject each
on relevance → synthesize a cited answer. Every step references a real node id so
the viewer can light the graph up live.

The keep/reject reasoning + final answer come from one grounded LLM call
(model-agnostic via clients.llm_provider). If no LLM is configured or it fails,
a deterministic edge-weight walk produces the same shape — the feature degrades,
it doesn't break.

`reason_stream()` is an async generator of plain dict events:
  {"type":"start","query":..}
  {"type":"search","hits":[{id,label,score}..]}
  {"type":"step","id":..,"label":..,"act":"searched|walked|kept|rejected","note":..}
  {"type":"answer","text":..,"citations":[{id,label}..]}
  {"type":"done"}
The router serialises these as SSE.
"""
from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import Any, AsyncIterator

from loguru import logger

from config import get_settings
from models import Viewer
from retrieval import hybrid
from graph import edges as edges_mod
from graph import nodes as nodes_mod
from clients.llm_provider import generate_json

settings = get_settings()

_KEEP_EDGE = 0.55   # deterministic-fallback: edge score at/above this = "kept"

_SYSTEM = (
    "You trace how a knowledge brain answers a question, as a transparent reasoning tree. "
    "You are given the user's question and a set of candidate Q&A nodes (each with a short handle, "
    "label, question and answer) plus how they link to each other. "
    "Produce a concise reasoning trace that starts from the best-matching node, walks across links to "
    "related nodes, and keeps or rejects each by whether it actually helps answer the question. "
    "Then give a grounded answer using ONLY the kept nodes, and cite them.\n"
    "Return STRICT JSON: {\"trace\":[{\"h\":\"h1\",\"act\":\"searched|walked|kept|rejected\",\"note\":\"<=12 words\"}],"
    "\"answer\":\"grounded synthesis\",\"citations\":[\"h1\",\"h2\"]}. "
    "Use only the given handles. Keep the trace to at most 12 steps. For the answer, give 2-4 sentences "
    "for a small set, but a thorough multi-point synthesis (cover the main agreements, differences and "
    "gaps) when many nodes are given. Be honest: if nothing fits, say so in answer with empty citations."
)


def _clip(s: str, n: int) -> str:
    s = (s or "").strip()
    return s[:n] + "…" if len(s) > n else s


async def _llm_trace(query: str, items: list[dict], links: dict[str, list[str]], plan=None,
                     max_out: int = 900) -> tuple:
    """One grounded LLM call → {trace, answer, citations} keyed by handle, or None.
    When an item carries `raw` (the full source-page text), the LLM gets that verbatim instead of the
    terse extracted answer — so it reasons over the real page, not a 200-char summary."""
    lines = []
    for it in items:
        lk = ", ".join(links.get(it["h"], [])) or "—"
        raw = (it.get("raw") or "").strip()
        if raw:
            body = f'  Q: {_clip(it["question"], 200)}\n  SOURCE PAGE:\n{raw}\n  links: {lk}'
        else:
            body = f'  Q: {_clip(it["question"], 200)}\n  A: {_clip(it["answer"], 600)}\n  links: {lk}'
        lines.append(f'[{it["h"]}] {it["label"]}\n{body}')
    user = f"QUESTION: {query}\n\nCANDIDATE NODES:\n" + "\n".join(lines)
    out, usage = await generate_json(_SYSTEM, user, max_tokens=max_out, plan=plan)
    if not isinstance(out, dict) or "trace" not in out:
        return None, usage
    return out, usage


def _fallback_trace(query: str, items: list[dict], links: dict[str, list[str]],
                    edge_score: dict[tuple[str, str], float]) -> dict[str, Any]:
    """Deterministic walk: start at top candidate, keep/reject neighbours by edge weight."""
    if not items:
        return {"trace": [], "answer": "Nothing relevant in the brain yet.", "citations": []}
    top = items[0]
    trace = [{"h": top["h"], "act": "searched", "note": "strongest match for the query"}]
    citations = [top["h"]]
    seen = {top["h"]}
    for h in links.get(top["h"], []):
        if h in seen:
            continue
        seen.add(h)
        sc = edge_score.get((top["h"], h), edge_score.get((h, top["h"]), 0.0))
        if sc >= _KEEP_EDGE:
            trace.append({"h": h, "act": "kept", "note": f"closely linked ({sc:.2f})"})
            citations.append(h)
        else:
            trace.append({"h": h, "act": "rejected", "note": f"weak link ({sc:.2f})"})
        if len(trace) >= 7:
            break
    answer = top["answer"]
    return {"trace": trace, "answer": _clip(answer, 600), "citations": citations}


# ---- Map-reduce over a LARGE selection (Phase 1.5) ---------------------------------------------
# When a selection exceeds the single-call max, we don't drop nodes: we batch them, summarise each
# batch in PARALLEL, stream each batch's completion live (glass-box — R1), then synthesise across all
# batch summaries. Deterministic coverage of every node, bounded cost, real-time progress.
_MAP_SYSTEM = (
    "You analyse a BATCH of knowledge nodes (documents) for a user's question. Extract the key "
    "claims/facts in this batch that are relevant to the question, plus a short theme label. "
    "Return STRICT JSON {\"summary\":\"3-6 sentences of concrete key points\",\"theme\":\"<=6 words\"}. "
    "Use ONLY the given content; be specific (names, numbers, positions). If nothing is relevant, say so."
)
_REDUCE_SYSTEM = (
    "You synthesise several BATCH SUMMARIES (each already covering many knowledge nodes) into ONE "
    "grounded analysis that answers the user's question over the WHOLE set. Cover the main points, the "
    "agreements, the differences/conflicts, and the gaps across all batches. Be thorough and structured. "
    "Return STRICT JSON {\"answer\":\"a thorough multi-point synthesis\",\"citations\":[]}. Be honest about uncertainty."
)


async def _map_batch(query: str, items: list[dict], plan=None) -> tuple:
    lines = [f"- {it['label']}: {_clip(it.get('answer') or it.get('question') or '', 400)}" for it in items]
    user = f"QUESTION: {query}\n\nNODES IN THIS BATCH:\n" + "\n".join(lines)
    return await generate_json(_MAP_SYSTEM, user, max_tokens=520, plan=plan)


async def _reduce(query: str, summaries: list[dict], plan=None) -> tuple:
    blocks = [f"[batch {i+1}] theme: {s.get('theme', '')}\n{s.get('summary', '')}"
              for i, s in enumerate(summaries) if s]
    user = f"QUESTION: {query}\n\nBATCH SUMMARIES:\n" + "\n\n".join(blocks)
    return await generate_json(_REDUCE_SYSTEM, user, max_tokens=1700, plan=plan)


async def _reason_mapreduce(query: str, viewer: Viewer, all_ids: list[str],
                            plan=None) -> AsyncIterator[dict[str, Any]]:
    """Glass-box map-reduce over a large selection. Streams: search (all nodes light up) → per-batch
    'step' as each batch summary lands (live) → 'thinking' progress → reduce → grounded answer."""
    yield {"type": "start", "query": query}
    graph = await edges_mod.get_subgraph(viewer, all_ids)
    nbi = {n["id"]: n for n in graph["nodes"]}
    sub = [i for i in all_ids if i in nbi]                 # permission-visible, original order
    if not sub:
        yield {"type": "answer", "text": "Select some nodes to analyze.", "citations": []}
        yield {"type": "done"}
        return
    yield {"type": "search", "hits": [{"id": i, "label": nbi[i].get("label") or "node", "score": 1.0} for i in sub]}
    bodies = await nodes_mod.fetch_nodes_by_ids(sub)
    bn = max(5, int(settings.analysis_mapreduce_batch))
    batches = [sub[i:i + bn] for i in range(0, len(sub), bn)]
    nb = len(batches)
    yield {"type": "thinking", "note": f"Analysing {len(sub)} nodes in {nb} batches (map-reduce)…"}

    async def _do(idx: int, ids: list[str]):
        items = [{"label": nbi.get(i, {}).get("label") or "node",
                  "question": (bodies.get(i, {}).get("question") or ""),
                  "answer": (bodies.get(i, {}).get("answer") or "")} for i in ids]
        out, usage = await _map_batch(query or "Summarize and connect these nodes.", items, plan)
        return idx, ids, out, usage

    tasks = [asyncio.create_task(_do(k, b)) for k, b in enumerate(batches)]
    summaries: list[dict | None] = [None] * nb
    total_usage, done = 0, 0
    for fut in asyncio.as_completed(tasks):                 # stream each batch the instant it finishes
        try:
            idx, ids, out, usage = await fut
        except Exception as e:
            logger.warning(f"map-reduce batch failed: {e}")
            done += 1
            continue
        done += 1
        total_usage += (usage or {}).get("total", 0)
        theme = (out.get("theme") if isinstance(out, dict) else "") or ""
        summ = (out.get("summary") if isinstance(out, dict) else "") or ""
        summaries[idx] = {"theme": theme, "summary": summ}
        rep = ids[0]
        yield {"type": "step", "id": rep, "label": nbi.get(rep, {}).get("label") or "node",
               "act": "kept", "note": _clip(f"batch {idx + 1}/{nb} ({len(ids)} nodes): {theme or 'summarized'}", 80)}
        yield {"type": "thinking", "note": f"Summarised {done}/{nb} batches…"}

    valid = [s for s in summaries if s]
    yield {"type": "thinking", "note": f"Synthesising across {nb} batches ({len(sub)} nodes)…"}
    out, usage = await _reduce(query or "Summarize and connect these nodes.", valid, plan)
    total_usage += (usage or {}).get("total", 0)
    used_llm = isinstance(out, dict) and bool(out.get("answer"))
    if not used_llm:                                       # degrade: stitch the batch themes
        themes = "; ".join(s["theme"] for s in valid if s.get("theme"))
        out = {"answer": f"Across {len(sub)} nodes, the main themes are: {themes}." if themes
               else f"Analysed {len(sub)} nodes; no clear synthesis available."}
    if plan is not None and getattr(plan, "meter", False) and getattr(plan, "tenant_id", None) and total_usage:
        try:
            from billing import record_usage
            await record_usage(plan.tenant_id, total_usage)
        except Exception:
            pass
    cites = [{"id": b[0], "label": nbi.get(b[0], {}).get("label") or "node"} for b in batches][:10]
    yield {"type": "answer", "text": _clip(out.get("answer") or "", 3500),
           "citations": cites, "engine": "llm" if used_llm else "graph"}
    yield {"type": "done"}


async def reason_stream(query: str, viewer: Viewer, plan=None, anchor: str = None) -> AsyncIterator[dict[str, Any]]:
    # `anchor` is accepted for signature-parity with the LangGraph path; this legacy fallback
    # ignores it (global reasoning) — an acceptable degradation when LangGraph is unavailable.
    query = (query or "").strip()
    yield {"type": "start", "query": query}
    if not query:
        yield {"type": "answer", "text": "Ask a question.", "citations": []}
        yield {"type": "done"}
        return

    res = await hybrid.search(query, viewer, top_k=8)
    dense = res.get("dense", {})
    ranked = res.get("ranked", [])

    graph = await edges_mod.get_graph(viewer)
    nbi = {n["id"]: n for n in graph["nodes"]}
    adj: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for e in graph["edges"]:
        adj[e["source"]].append((e["target"], e["score"]))
        adj[e["target"]].append((e["source"], e["score"]))

    # Honest candidate set: keep nodes whose semantic similarity is close to the BEST match
    # (adaptive floor = 65% of the top score, but at least 0.30), capped at 8. So a query with one
    # dominant match shows a few candidates and a broad query shows more — the count reflects the
    # query, not a constant slice (it used to be a hardcoded [:6]).
    scored = sorted(((i, float(dense.get(i, 0.0))) for i in ranked if i in nbi),
                    key=lambda x: x[1], reverse=True)
    scored = [(i, s) for i, s in scored if s > 0]
    top_score = scored[0][1] if scored else 0.0
    floor = max(0.30, top_score * 0.65)
    cands = [{"id": i, "label": (nbi.get(i, {}).get("label") or "node"), "score": round(s, 3)}
             for i, s in scored if s >= floor][:8]
    yield {"type": "search", "hits": cands}
    if not cands:
        yield {"type": "answer", "text": "Nothing in the brain matches that yet.", "citations": []}
        yield {"type": "done"}
        return

    # Working subgraph: top candidates + their strongest neighbours.
    sub: list[str] = []
    for c in cands[:4]:
        if c["id"] not in sub:
            sub.append(c["id"])
        for (m, _s) in sorted(adj[c["id"]], key=lambda x: -x[1])[:3]:
            if m in nbi and m not in sub:
                sub.append(m)
    sub = sub[:10]

    handle = {i: f"h{k+1}" for k, i in enumerate(sub)}
    id_of = {h: i for i, h in handle.items()}
    bodies = await nodes_mod.fetch_nodes_by_ids(sub)
    items = [{
        "h": handle[i], "id": i,
        "label": (nbi.get(i, {}).get("label") or "node"),
        "question": (bodies.get(i, {}).get("question") or nbi.get(i, {}).get("question") or ""),
        "answer": (bodies.get(i, {}).get("answer") or ""),
    } for i in sub]

    links: dict[str, list[str]] = defaultdict(list)
    edge_score: dict[tuple[str, str], float] = {}
    subset = set(sub)
    for s in sub:
        for (m, sc) in adj[s]:
            if m in subset:
                links[handle[s]].append(handle[m])
                edge_score[(handle[s], handle[m])] = sc

    # The reasoning LLM call below is the slow step — tell the viewer we're working so it can
    # show a pending indicator instead of looking stalled.
    yield {"type": "thinking", "note": "Weighing candidates and walking the graph…"}
    out, usage = await _llm_trace(query, items, links, plan)
    used_llm = out is not None
    if not used_llm:
        out = _fallback_trace(query, items, links, edge_score)
    elif plan is not None and getattr(plan, "meter", False) and getattr(plan, "tenant_id", None):
        try:
            from billing import record_usage
            await record_usage(plan.tenant_id, (usage or {}).get("total", 0))
        except Exception:
            pass

    # Stream the trace steps (each maps back to a real node id).
    for step in (out.get("trace") or [])[:7]:
        i = id_of.get(step.get("h"))
        if not i:
            continue
        yield {"type": "step", "id": i, "label": nbi.get(i, {}).get("label") or "node",
               "act": (step.get("act") or "walked"), "note": _clip(step.get("note") or "", 80)}

    cites = []
    for h in (out.get("citations") or []):
        i = id_of.get(h)
        if i:
            cites.append({"id": i, "label": nbi.get(i, {}).get("label") or "node"})
    yield {"type": "answer", "text": _clip(out.get("answer") or "", 700),
           "citations": cites, "engine": "llm" if used_llm else "graph"}
    yield {"type": "done"}


async def reason_over_nodes(query: str, viewer: Viewer, node_ids: list[str],
                            plan=None) -> AsyncIterator[dict[str, Any]]:
    """Reason over an EXPLICIT set of nodes (a user's multi-selection) instead of the hybrid
    candidate set — same glass-box trace + grounded answer, scoped to the selection."""
    query = (query or "").strip()
    all_ids = [i for i in (node_ids or []) if i]
    # LARGE selection → map-reduce (batch → summarise ∥ → synthesise), streamed live. Covers EVERY node.
    if len(all_ids) > settings.reason_select_max:
        async for ev in _reason_mapreduce(query, viewer, all_ids, plan):
            yield ev
        return
    yield {"type": "start", "query": query}
    # Resolve EXACTLY the selected ids (permission-scoped, NOT pagerank-bounded). get_graph() caps at
    # the top-N by pagerank for the LOD viewer, so a selection of search results outside that window
    # would otherwise vanish here ("Select some nodes to reason over") — get_subgraph never drops them.
    sel = all_ids[:settings.reason_select_max]   # cover the whole selection (≤ max)
    graph = await edges_mod.get_subgraph(viewer, sel)
    nbi = {n["id"]: n for n in graph["nodes"]}
    sub = [i for i in sel if i in nbi]                    # keep only visible selected nodes
    if not sub:
        yield {"type": "answer", "text": "Select some nodes to reason over.", "citations": []}
        yield {"type": "done"}
        return
    adj: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for e in graph["edges"]:
        adj[e["source"]].append((e["target"], e["score"]))
        adj[e["target"]].append((e["source"], e["score"]))
    yield {"type": "search", "hits": [{"id": i, "label": nbi.get(i, {}).get("label") or "node",
                                       "score": 1.0} for i in sub]}

    handle = {i: f"h{k+1}" for k, i in enumerate(sub)}
    id_of = {h: i for i, h in handle.items()}
    bodies = await nodes_mod.fetch_nodes_by_ids(sub)
    raw = await nodes_mod.fetch_source_texts(sub, viewer, settings.reason_raw_per_node,
                                             settings.reason_raw_total, settings.reason_raw_nodes,
                                             live_fetch=settings.reason_raw_live_fetch,
                                             live_timeout=settings.reason_raw_live_timeout,
                                             query=query)
    # Tags out of the prompt (human-facing surface — the model can't echo what it never sees).
    from retrieval.highlight import strip_para_tags as _st
    items = [{"h": handle[i], "id": i, "label": (nbi.get(i, {}).get("label") or "node"),
              "question": (bodies.get(i, {}).get("question") or nbi.get(i, {}).get("question") or ""),
              "answer": _st(bodies.get(i, {}).get("answer") or ""), "raw": _st(raw.get(i, ""))} for i in sub]
    links: dict[str, list[str]] = defaultdict(list)
    edge_score: dict[tuple[str, str], float] = {}
    subset = set(sub)
    for s in sub:
        for (m, sc) in adj[s]:
            if m in subset:
                links[handle[s]].append(handle[m])
                edge_score[(handle[s], handle[m])] = sc

    n_sel = len(sub)
    yield {"type": "thinking", "note": f"Reasoning over your selection ({n_sel} node{'s' if n_sel != 1 else ''})…"}
    # Scale the output budget to the selection: a big set warrants a fuller, multi-point synthesis.
    max_out = min(1800, 800 + 18 * n_sel)
    out, usage = await _llm_trace(query or "Summarize and connect these nodes.", items, links, plan, max_out=max_out)
    used_llm = out is not None
    if not used_llm:
        out = _fallback_trace(query, items, links, edge_score)
    elif plan is not None and getattr(plan, "meter", False) and getattr(plan, "tenant_id", None):
        try:
            from billing import record_usage
            await record_usage(plan.tenant_id, (usage or {}).get("total", 0))
        except Exception:
            pass
    for step in (out.get("trace") or [])[:12]:
        i = id_of.get(step.get("h"))
        if not i:
            continue
        yield {"type": "step", "id": i, "label": nbi.get(i, {}).get("label") or "node",
               "act": (step.get("act") or "walked"), "note": _clip(step.get("note") or "", 80)}
    cites = []
    for h in (out.get("citations") or []):
        i = id_of.get(h)
        if i:
            cites.append({"id": i, "label": nbi.get(i, {}).get("label") or "node"})
    ans_max = min(2400, 700 + 28 * n_sel)   # let a large-selection synthesis be longer
    yield {"type": "answer", "text": _clip(out.get("answer") or "", ans_max),
           "citations": cites, "engine": "llm" if used_llm else "graph"}
    yield {"type": "done"}
