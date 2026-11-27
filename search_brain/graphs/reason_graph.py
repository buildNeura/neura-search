"""
Reason flow as a LangGraph StateGraph (M-D): retrieve -> scout -> frame -> reason.

`retrieve` pulls a WIDE candidate pool (settings.reason_pool_k) and tags each node with its
cluster. `scout` is a cheap, grounded LLM step that decides — with NO fixed ceiling — which
candidates are genuinely relevant AND whether to pull more members from any on-topic cluster
(it can "search through clusters"); both decisions are made by the model, then a single bounded
DB query materialises the extra members. `frame` then walks the graph around that dynamic set
and `reason` writes the cited trace.

Every step is kept lightning-fast: the scout call is tiny (small prompt, ~220 output tokens),
cluster lookups are single indexed queries, and the pool/select/expand sizes are all bounded by
config. The public `stream()` yields the SAME SSE event dicts as before (start / search / step /
answer / done) — candidates now light up after `scout` (the model-chosen set), not `retrieve`.
Pure helpers (_llm_trace, _fallback_trace, _clip) are reused from retrieval.reason.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, AsyncIterator

from langgraph.graph import StateGraph, START, END

from config import get_settings
from graphs.state import BrainState
from retrieval import hybrid
from retrieval.reason import _clip, _llm_trace, _fallback_trace
from clients.llm_provider import generate_json
from graph import edges as edges_mod
from graph import nodes as nodes_mod

settings = get_settings()

_SCOUT_SYSTEM = (
    "You are the retrieval scout for a knowledge brain. Given a question, a ranked list of "
    "candidate nodes (handle, label, relevance score, and the cluster each belongs to) and the "
    "clusters present, decide which nodes are GENUINELY worth reasoning over — as few or as many "
    "as the question warrants, with NO fixed number. If a cluster is clearly central to the "
    "question and you want more of its nodes than were retrieved, list that cluster's tag in "
    "'expand' to pull in more members.\n"
    "Return STRICT JSON: {\"keep\":[\"h1\",\"h3\"],\"expand\":[\"c2\"],\"note\":\"<=10 words why\"}. "
    "Use only the given node handles and cluster tags. Keep only what helps; drop weak matches. "
    "'expand' may be empty. Be decisive and brief."
)


async def _cluster_map(ids: list[str], viewer: Any) -> tuple[dict, dict]:
    """node_id -> cluster_id, and cluster_id -> {label, summary, member_count} for the given nodes.
    One indexed, permission-scoped query."""
    if not ids:
        return {}, {}
    from database import get_knowledge_pool
    from permissions.visibility import sql_clause
    clause, params = sql_clause(viewer, next_param_idx=2)   # $1 = the id array
    pool = await get_knowledge_pool()
    # Single-table query so the permission clause (bare `tenant_id`/`visibility`/…) binds
    # unambiguously to sb_qa_nodes — sb_clusters also has a tenant_id, so a JOIN would be ambiguous.
    rows = await pool.fetch(
        f"""SELECT qa_id::text AS id, cluster_id::text AS cid FROM sb_qa_nodes
            WHERE qa_id = ANY($1::uuid[]) AND cluster_id IS NOT NULL AND {clause}""", ids, *params)
    node_cluster: dict = {r["id"]: r["cid"] for r in rows}
    cids = list({r["cid"] for r in rows})
    clusters: dict = {}
    if cids:
        crows = await pool.fetch(
            "SELECT cluster_id::text AS cid, label, summary, member_count FROM sb_clusters "
            "WHERE cluster_id = ANY($1::uuid[])", cids)
        clusters = {r["cid"]: {"cluster_id": r["cid"], "label": r["label"] or "cluster",
                               "summary": r["summary"] or "", "member_count": r["member_count"] or 0}
                    for r in crows}
    return node_cluster, clusters


async def _cluster_members(cluster_ids: list[str], viewer: Any, exclude: list[str], per: int) -> list[dict]:
    """Top-`per` members (by centrality) of each cluster the scout expanded, permission-scoped,
    excluding nodes already selected. One windowed query."""
    if not cluster_ids:
        return []
    from database import get_knowledge_pool
    from permissions.visibility import sql_clause
    clause, params = sql_clause(viewer, next_param_idx=4)   # $1 cluster ids, $2 exclude, $3 per
    pool = await get_knowledge_pool()
    rows = await pool.fetch(
        f"""SELECT id, label FROM (
                SELECT n.qa_id::text AS id, COALESCE(n.label,'node') AS label,
                       ROW_NUMBER() OVER (PARTITION BY n.cluster_id
                                          ORDER BY n.graph_centrality DESC NULLS LAST) AS rn
                FROM sb_qa_nodes n
                WHERE n.cluster_id = ANY($1::uuid[]) AND NOT (n.qa_id = ANY($2::uuid[])) AND {clause}
            ) t WHERE t.rn <= $3""", cluster_ids, exclude or [], per, *params)
    return [{"id": r["id"], "label": r["label"]} for r in rows]


def _default_select(cands: list) -> list:
    """Fallback when no LLM plan is available or the scout output is unusable: the old honest
    behaviour — the already-floor-filtered pool, capped at 8."""
    return cands[:8]


async def _retrieve(state: BrainState) -> dict:
    # WIDE pool: the scout (not a constant slice) decides the final count, so give it headroom.
    res = await hybrid.search(state["query"], state["viewer"], top_k=settings.reason_pool_k)
    dense, ranked = res.get("dense", {}), res.get("ranked", [])
    # Candidate universe = the search's OWN ranked results (NOT the pagerank-bounded LOD get_graph),
    # so a relevant but low-pagerank node — outside the top-N window — is never filtered out of
    # reasoning. get_subgraph is permission-scoped and resolves exactly the ranked ids.
    graph = await edges_mod.get_subgraph(state["viewer"], ranked)
    nbi = {n["id"]: n for n in graph["nodes"]}
    adj: dict = defaultdict(list)
    for e in graph["edges"]:
        adj[e["source"]].append((e["target"], e["score"]))
        adj[e["target"]].append((e["source"], e["score"]))
    # Keep graph nodes whose semantic similarity is close to the best match (>=65% of the top
    # score, min 0.30) — a relevance floor, not a count. The scout narrows from here.
    scored = sorted(((i, float(dense.get(i, 0.0))) for i in ranked if i in nbi),
                    key=lambda x: x[1], reverse=True)
    scored = [(i, s) for i, s in scored if s > 0]
    top_score = scored[0][1] if scored else 0.0
    floor = max(0.30, top_score * 0.65)
    cands = [{"h": f"h{k+1}", "id": i, "label": (nbi.get(i, {}).get("label") or "node"),
              "score": round(s, 3)}
             for k, (i, s) in enumerate((i, s) for i, s in scored if s >= floor)][:settings.reason_pool_k]
    node_cluster, clusters = await _cluster_map([c["id"] for c in cands], state["viewer"])
    return {"cands": cands, "nbi": nbi, "adj": dict(adj),
            "node_cluster": node_cluster, "clusters": clusters}


async def _retrieve_anchored(state: BrainState) -> dict:
    """Scoped reasoning: candidates = the anchor node + its directly connected nodes, ranked by
    relevance to the typed question (mirrors the viewer's `doScoped` — score globally, restrict to
    the node's neighborhood). NO fresh global pull: candidates are strictly the anchor's connected
    nodes. Falls back to global `_retrieve` if the anchor is missing/invisible."""
    anchor = state.get("anchor")
    # Resolve the anchor's ecosystem DIRECTLY (not via the pagerank-bounded get_graph) so a
    # low-pagerank anchor outside the LOD top-N window — e.g. a freshly grown node — still scopes
    # correctly instead of silently falling back to a global search.
    graph = await edges_mod.get_neighborhood(state["viewer"], anchor) if anchor else {"nodes": [], "edges": []}
    nbi = {n["id"]: n for n in graph["nodes"]}
    adj: dict = defaultdict(list)
    for e in graph["edges"]:
        adj[e["source"]].append((e["target"], e["score"]))
        adj[e["target"]].append((e["source"], e["score"]))
    if not anchor or anchor not in nbi:
        return await _retrieve(state)            # anchor gone/not visible → behave globally
    # Ecosystem = anchor + its directly connected nodes (same set the viewer focuses).
    eco = {anchor} | {m for (m, _s) in adj.get(anchor, []) if m in nbi}
    # Rank the ecosystem by question relevance (scoping, not a fresh global search).
    res = await hybrid.search(state["query"], state["viewer"], top_k=settings.reason_pool_k)
    dense = res.get("dense", {})
    others = sorted((i for i in eco if i != anchor),
                    key=lambda i: float(dense.get(i, 0.0)), reverse=True)
    ordered = [anchor] + others                  # anchor always first (the focus)
    cands = [{"h": f"h{k+1}", "id": i, "label": (nbi.get(i, {}).get("label") or "node"),
              "score": (1.0 if i == anchor else round(float(dense.get(i, 0.0)), 3))}
             for k, i in enumerate(ordered)][:settings.reason_max_select]
    node_cluster, clusters = await _cluster_map([c["id"] for c in cands], state["viewer"])
    return {"cands": cands, "nbi": nbi, "adj": dict(adj), "anchored": True,
            "node_cluster": node_cluster, "clusters": clusters}


async def _scout(state: BrainState) -> dict:
    """LLM decides the dynamic candidate set + which clusters to pull more from. Fast: tiny prompt,
    ~220 output tokens, then at most one bounded member query. Degrades to _default_select."""
    cands = state.get("cands") or []
    plan = state.get("plan")
    if not cands:
        return {"cands": [], "used_scout": False, "scout_usage": 0}
    if state.get("anchored"):
        # Scoped reasoning: reason over the WHOLE connected ecosystem (no LLM narrowing) — and
        # skipping the scout call keeps anchored reasoning to a single LLM call (fast).
        return {"cands": cands, "used_scout": False, "scout_usage": 0}
    if plan is None:
        return {"cands": _default_select(cands), "used_scout": False, "scout_usage": 0}

    clusters = state.get("clusters") or {}
    node_cluster = state.get("node_cluster") or {}
    ctag = {cid: f"c{k+1}" for k, cid in enumerate(clusters.keys())}      # short cluster handles
    tag_cluster = {t: cid for cid, t in ctag.items()}

    lines = []
    for c in cands:
        cl = clusters.get(node_cluster.get(c["id"]))
        tag = f" · {cl['label']} [{ctag[cl['cluster_id']]}]" if cl else ""
        lines.append(f'[{c["h"]}] {_clip(c["label"], 70)} ({c["score"]}){tag}')
    user = f"QUESTION: {state['query']}\n\nCANDIDATES:\n" + "\n".join(lines)
    if clusters:
        user += "\n\nCLUSTERS (expand to pull more members):\n" + "\n".join(
            f'[{ctag[cid]}] {cl["label"]} — {cl["member_count"]} nodes — {_clip(cl["summary"], 90)}'
            for cid, cl in clusters.items())

    out, usage = await generate_json(_SCOUT_SYSTEM, user, max_tokens=220, plan=plan)
    used = (usage or {}).get("total", 0)
    if not isinstance(out, dict) or "keep" not in out:
        return {"cands": _default_select(cands), "used_scout": False, "scout_usage": used}

    by_h = {c["h"]: c for c in cands}
    selected = [by_h[h] for h in (out.get("keep") or []) if isinstance(h, str) and h in by_h]
    if not selected:
        selected = _default_select(cands)

    exp_cids = [tag_cluster[t] for t in (out.get("expand") or [])
                if isinstance(t, str) and t in tag_cluster]
    have = {c["id"] for c in selected}
    if exp_cids:
        for m in await _cluster_members(exp_cids, state["viewer"], list(have), settings.reason_cluster_pull):
            if m["id"] not in have:
                have.add(m["id"])
                selected.append({"h": "", "id": m["id"], "label": m["label"], "score": 0.0,
                                 "from_cluster": True})

    final = selected[: settings.reason_max_select]
    for k, c in enumerate(final):           # re-handle the final dynamic set h1..hN
        c["h"] = f"h{k+1}"
    return {"cands": final, "used_scout": True, "scout_usage": used,
            "scout_note": _clip(out.get("note") or "", 80)}


async def _frame(state: BrainState) -> dict:
    cands, nbi, adj = state["cands"], state["nbi"], state["adj"]
    if not cands:
        return {"items": [], "links": {}, "id_of": {}, "edge_score": {}}
    # The scout already chose the relevant set — frame ALL of them, plus a couple of strong
    # neighbours each, bounded so the reason prompt stays small/fast. In anchored (scoped) mode the
    # candidate set IS the node's connected ecosystem, so skip the 2nd-hop expansion to keep
    # reasoning strictly within those connected nodes.
    sub: list = []
    expand = not state.get("anchored")
    for c in cands:
        if c["id"] not in sub:
            sub.append(c["id"])
        if expand:
            for (m, _s) in sorted(adj.get(c["id"], []), key=lambda x: -x[1])[:2]:
                if m in nbi and m not in sub:
                    sub.append(m)
    sub = sub[: max(10, settings.reason_max_select)]
    handle = {i: f"h{k+1}" for k, i in enumerate(sub)}
    id_of = {h: i for i, h in handle.items()}
    bodies = await nodes_mod.fetch_nodes_by_ids(sub)
    # Full source-page text for the top nodes (sub is ordered: chosen candidates first, then neighbours)
    # so reasoning sees the real page, not just the terse extracted answer.
    raw = await nodes_mod.fetch_source_texts(sub, state["viewer"], settings.reason_raw_per_node,
                                             settings.reason_raw_total, settings.reason_raw_nodes,
                                             live_fetch=settings.reason_raw_live_fetch,
                                             live_timeout=settings.reason_raw_live_timeout,
                                             query=state["query"])
    # Tags out of the prompt (human-facing surface — the model can't echo what it never sees).
    from retrieval.highlight import strip_para_tags as _st
    items = [{"h": handle[i], "id": i, "label": (nbi.get(i, {}).get("label") or "node"),
              "question": (bodies.get(i, {}).get("question") or nbi.get(i, {}).get("question") or ""),
              "answer": _st(bodies.get(i, {}).get("answer") or ""), "raw": _st(raw.get(i, ""))} for i in sub]
    links: dict = defaultdict(list)
    edge_score: dict = {}
    subset = set(sub)
    for s in sub:
        for (m, sc) in adj.get(s, []):
            if m in subset:
                links[handle[s]].append(handle[m])
                edge_score[(handle[s], handle[m])] = sc
    return {"items": items, "links": dict(links), "id_of": id_of, "edge_score": edge_score}


async def _reason(state: BrainState) -> dict:
    items, links, plan = state["items"], state["links"], state.get("plan")
    if not items:
        return {"trace": [], "answer": "Nothing in the brain matches that yet.",
                "citations": [], "used_llm": False, "usage_total": 0}
    out, usage = await _llm_trace(state["query"], items, links, plan)
    used = out is not None
    if not used:
        out = _fallback_trace(state["query"], items, links, state.get("edge_score", {}))
    return {"trace": out.get("trace") or [], "answer": out.get("answer") or "",
            "citations": out.get("citations") or [], "used_llm": used,
            "usage_total": (usage or {}).get("total", 0)}


def _build():
    g = StateGraph(BrainState)
    g.add_node("retrieve", _retrieve)
    g.add_node("retrieve_anchored", _retrieve_anchored)
    g.add_node("scout", _scout)
    g.add_node("frame", _frame)
    g.add_node("reason", _reason)
    # Scoped reasoning enters through retrieve_anchored (anchor on a node + its connected nodes);
    # global reasoning through retrieve. Both converge on scout → frame → reason.
    g.add_conditional_edges(START, lambda s: "retrieve_anchored" if s.get("anchor") else "retrieve",
                            {"retrieve_anchored": "retrieve_anchored", "retrieve": "retrieve"})
    g.add_edge("retrieve_anchored", "scout")
    g.add_edge("retrieve", "scout")
    g.add_edge("scout", "frame")
    g.add_edge("frame", "reason")
    g.add_edge("reason", END)
    return g.compile()


_GRAPH = _build()


async def stream(query: str, viewer: Any, plan: Any = None, anchor: str = None) -> AsyncIterator[dict]:
    """Drive the graph and yield the SSE events (same wire format as before). `anchor` (optional
    node id) runs SCOPED reasoning over that node + its connected ecosystem instead of a global
    search."""
    query = (query or "").strip()
    yield {"type": "start", "query": query}
    if not query:
        yield {"type": "answer", "text": "Ask a question.", "citations": []}
        yield {"type": "done"}
        return

    final: dict = {}
    async for upd in _GRAPH.astream({"query": query, "viewer": viewer, "plan": plan, "anchor": anchor},
                                    stream_mode="updates"):
        for node, delta in upd.items():
            final.update(delta or {})
            if node == "scout":
                # Candidates light up AFTER the scout — the model-chosen set, not the wide pool.
                yield {"type": "search", "hits": final.get("cands", [])}
                if not final.get("cands"):
                    yield {"type": "answer", "text": "Nothing in the brain matches that yet.", "citations": []}
                    yield {"type": "done"}
                    return
                # the reason node (LLM) is the slow step — tell the viewer we're working so it can
                # show a pending spinner instead of looking stalled during the gap.
                yield {"type": "thinking",
                       "note": final.get("scout_note") or "Weighing candidates and walking the graph…"}
            elif node == "reason":
                nbi, id_of = final.get("nbi", {}), final.get("id_of", {})
                # Materialise the walk first so each step can carry the total count — the viewer
                # paces the walk against a fixed time budget instead of a flat per-step delay.
                walk = []
                for step in (final.get("trace") or [])[:7]:
                    i = id_of.get(step.get("h"))
                    if i:
                        walk.append((i, step))
                for i, step in walk:
                    yield {"type": "step", "id": i, "label": nbi.get(i, {}).get("label") or "node",
                           "act": (step.get("act") or "walked"), "note": _clip(step.get("note") or "", 80),
                           "n": len(walk)}
                # Meter both LLM steps (scout + reason) against the tenant token pool.
                total_tokens = final.get("usage_total", 0) + final.get("scout_usage", 0)
                if plan is not None and getattr(plan, "meter", False) and getattr(plan, "tenant_id", None) and total_tokens:
                    try:
                        from billing import record_usage
                        await record_usage(plan.tenant_id, total_tokens)
                    except Exception:
                        pass
                cites = []
                for h in (final.get("citations") or []):
                    i = id_of.get(h)
                    if i:
                        cites.append({"id": i, "label": nbi.get(i, {}).get("label") or "node"})
                yield {"type": "answer", "text": _clip(final.get("answer") or "", 700),
                       "citations": cites, "engine": "llm" if final.get("used_llm") else "graph"}
    yield {"type": "done"}
