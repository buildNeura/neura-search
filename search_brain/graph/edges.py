"""
Edge building (lite version of M3 — no PageRank/clusters yet) and graph read.

Edges connect Q&A nodes that are related, scored by question-embedding cosine
similarity (pulled from Qdrant) plus a small boost for shared entities. Kept to
the top-K edges per node so the graph is explorable, not a hairball.
"""
from __future__ import annotations

import asyncio
import math
import uuid
from typing import Any

from loguru import logger
from qdrant_client.http import models as qm

from config import get_settings
from database import get_knowledge_pool as get_pool  # knowledge tables live in the dedicated brain DB
from clients.qdrant_client import get_client
from permissions.visibility import sql_clause
from models import Viewer

settings = get_settings()

# Shared advisory-lock key: serializes edge writes (build_edges / build_edges_for) against
# node hard-deletes (graph.nodes.prune_expired). Without it, build_edges reads the active-node
# set, spends seconds scoring in a thread, and can then INSERT an edge for a node prune_expired
# deleted in that window → sb_edges_from_node_fkey violation (the analytics-worker error). Both
# sides take pg_advisory_xact_lock(EDGES_LOCK_KEY); whoever holds it runs to commit first.
EDGES_LOCK_KEY = 0x5B_ED_9E_04   # arbitrary constant, shared with graph.nodes

_SIM_THRESHOLD = settings.edge_similarity_threshold   # min cosine to draw a semantic edge
_TOP_PER_NODE = 6       # cap edges per node (richer, more-connected ecosystem; still not a hairball)
_CLUSTER_LINK = 0.60    # a new node joins its strongest neighbour's cluster only if the link ≥ this
_DEG_CAP = 30           # degree at which importance (log-degree) saturates to ~1.0
_CONFLICT_QSIM = 0.97   # essentially the SAME question (near-identical text), not a paraphrase
_CONFLICT_AJAC = 0.35   # …but answers diverge (low token overlap) → candidate contradiction (MH4).
                        # Cheap heuristic: surfaces same-question/divergent-answer pairs for review
                        # (never auto-resolves). High bar avoids flagging complementary phrasings.


def _ans_tokens(s: str) -> set[str]:
    """Cheap answer fingerprint for conflict detection: alnum tokens, len>2 (no LLM)."""
    cleaned = "".join(c.lower() if (c.isalnum() or c.isspace()) else " " for c in (s or ""))
    return {w for w in cleaned.split() if len(w) > 2}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _norm_ent(e: str) -> str:
    """Light entity resolution: fold case/whitespace and a trailing plural 's'
    so "Refunds", "refund" and " Refund " all resolve to one entity. Keeps the
    shared-entity boost from missing obvious variants. Sector-agnostic — no
    hardcoded vocabulary, just surface normalisation."""
    e = " ".join((e or "").lower().split())
    if len(e) > 3 and e.endswith("s") and not e.endswith("ss"):
        e = e[:-1]
    return e


def _ent_set(raw: list[str] | None) -> set[str]:
    return {n for n in (_norm_ent(e) for e in (raw or [])) if n}


def _norm(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _cos(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # inputs already normalized


def _pairwise_edges(points: list[tuple[str, list[float]]], ents: dict[str, set],
                    answs: dict[str, set]) -> tuple[dict[tuple[str, str], tuple[float, str]], int]:
    """Pure-CPU pairwise edge computation (run via asyncio.to_thread). Top-K per node by similarity +
    shared-entity boost; conflict edges (high q-sim, divergent answers) forced in. Returns (edges, n_conflicts)."""
    per_node: dict[str, list[tuple[str, float, str]]] = {pid: [] for pid, _ in points}
    conflicts: list[tuple[str, str, float]] = []
    for i in range(len(points)):
        ai, av = points[i]
        for j in range(i + 1, len(points)):
            bj, bv = points[j]
            sim = _cos(av, bv)
            if sim >= _CONFLICT_QSIM and _jaccard(answs.get(ai, set()), answs.get(bj, set())) < _CONFLICT_AJAC:
                conflicts.append((ai, bj, round(sim, 4)))
            overlap = len(ents.get(ai, set()) & ents.get(bj, set()))
            if sim < _SIM_THRESHOLD and overlap == 0:
                continue
            score = round(min(1.0, sim + 0.08 * min(overlap, 3)), 4)
            etype = "shares_entity" if overlap > 0 else "related"
            per_node[ai].append((bj, score, etype))
            per_node[bj].append((ai, score, etype))
    edges: dict[tuple[str, str], tuple[float, str]] = {}
    for nid, lst in per_node.items():
        for to, score, etype in sorted(lst, key=lambda x: x[1], reverse=True)[:_TOP_PER_NODE]:
            key = (nid, to) if nid < to else (to, nid)
            prev = edges.get(key)
            if prev is None or score > prev[0]:
                edges[key] = (score, etype)
    for a, b, score in conflicts:                # force-include conflicts (labelled 'contradicts')
        key = (a, b) if a < b else (b, a)
        edges[key] = (score, "contradicts")
    return edges, len(conflicts)


async def build_edges() -> dict[str, int]:
    """Recompute all edges from current node embeddings. Returns counts."""
    client = get_client()

    # Pull every active question vector from Qdrant.
    points: list[tuple[str, list[float]]] = []
    offset = None
    while True:
        batch, offset = await client.scroll(
            collection_name=settings.qa_collection,
            scroll_filter=qm.Filter(
                must=[qm.FieldCondition(key="status", match=qm.MatchValue(value="active"))]
            ),
            with_vectors=True,
            with_payload=False,
            limit=256,
            offset=offset,
        )
        points.extend((str(p.id), _norm(p.vector)) for p in batch if p.vector)
        if offset is None:
            break

    # Entities + answers per ACTIVE node (entities → shared-entity boost; answers → conflicts).
    pool = await get_pool()
    async with pool.acquire() as conn:
        # two-layer integrity (plan §2.6): sponsored ad nodes never enter the ORGANIC edge graph that
        # feeds contribution/PageRank — excluding them here also drops their Qdrant points below (the
        # active_ids filter), so ad money cannot manufacture organic relevance.
        rows = await conn.fetch(
            "SELECT qa_id::text, entities, answer FROM sb_qa_nodes "
            "WHERE status='active' AND origin <> 'sponsored'")
    ents: dict[str, set[str]] = {r["qa_id"]: _ent_set(r["entities"]) for r in rows}
    answs: dict[str, set[str]] = {r["qa_id"]: _ans_tokens(r["answer"]) for r in rows}

    # Only edge active PG nodes — drop orphan Qdrant points (deleted nodes) so we never write a
    # dangling edge (FK-safe + correct).
    active_ids = set(ents.keys())
    points = [(pid, v) for (pid, v) in points if pid in active_ids]
    if len(points) < 2:
        return {"nodes": len(points), "edges": 0, "conflicts": 0}

    # Pairwise scoring is O(N²) pure-Python — OFFLOAD to a thread so it never blocks the event loop
    # (it used to freeze in-flight grows / the whole server for tens of seconds at 1000+ nodes).
    edges, n_conflicts = await asyncio.to_thread(_pairwise_edges, points, ents, answs)

    # Rebuild the edges table. Serialize against prune_expired (advisory lock) and re-read the
    # live node set INSIDE the txn so an endpoint deleted during the (seconds-long) scoring above
    # can't produce a dangling INSERT → FK violation. Both guards together make it race-free.
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock($1)", EDGES_LOCK_KEY)
            await conn.execute("TRUNCATE sb_edges")
            if edges:
                live = {r[0] for r in await conn.fetch("SELECT qa_id::text FROM sb_qa_nodes")}
                rows_to_insert = [(a, b, et, sc) for (a, b), (sc, et) in edges.items()
                                  if a in live and b in live]
                if rows_to_insert:
                    await conn.executemany(
                        "INSERT INTO sb_edges (from_node, to_node, edge_type, score) "
                        "VALUES ($1::uuid,$2::uuid,$3,$4) ON CONFLICT DO NOTHING",
                        rows_to_insert)

    logger.info(f"build_edges: {len(points)} nodes -> {len(edges)} edges ({n_conflicts} conflicts)")
    return {"nodes": len(points), "edges": len(edges), "conflicts": n_conflicts}


async def build_edges_for(node_ids: list[str]) -> dict[str, int]:
    """INCREMENTAL edge build: connect specific (newly-grown) nodes to their nearest existing
    neighbours via Qdrant ANN — O(K) lookups per node, INSERT-only (no TRUNCATE). Fast + restart-safe,
    unlike the O(N²) full build_edges() which at thousands of nodes takes minutes and gets killed by a
    redeploy mid-build (leaving new nodes isolated). The heavy global PageRank/cluster rebuild stays on
    the analytics worker; this just wires the new nodes in IMMEDIATELY after a grow."""
    ids = [str(i) for i in (node_ids or []) if i]
    if not ids:
        return {"nodes": 0, "edges": 0}
    client = get_client()
    pool = await get_pool()
    rows = await pool.fetch(
        # two-layer integrity (plan §2.6): never wire a sponsored ad node into the organic graph,
        # even if its id is passed in — paid placement edges are a separate (later) sponsored layer.
        "SELECT qa_id::text, entities, label, topic, cluster_id::text AS cid "
        "FROM sb_qa_nodes WHERE qa_id = ANY($1::uuid[]) AND status='active' AND origin <> 'sponsored'", ids)
    if not rows:
        return {"nodes": 0, "edges": 0}
    new_ids = [r["qa_id"] for r in rows]
    ent_new = {r["qa_id"]: _ent_set(r["entities"]) for r in rows}
    has_cluster = {r["qa_id"]: bool(r["cid"]) for r in rows}
    label_of = {r["qa_id"]: (r["label"] or r["topic"] or "Cluster") for r in rows}
    # Track each node's strongest neighbour + degree so we can assign its cluster + importance with NO
    # extra queries and NO LLM: cluster = inherit the strongest neighbour's cluster (single-link), and
    # importance = a normalised log-degree (cheap proxy for PageRank, computed locally per node).
    best: dict[str, tuple[str, float]] = {}
    best_any: dict[str, tuple[str, float]] = {}   # strongest neighbour EVEN below the edge threshold
    deg: dict[str, int] = {}
    try:
        recs = await client.retrieve(collection_name=settings.qa_collection, ids=new_ids, with_vectors=True)
        vec_of = {str(p.id): _norm(p.vector) for p in recs if getattr(p, "vector", None)}
    except Exception as e:
        logger.warning(f"build_edges_for: vector retrieve failed: {e}")
        return {"nodes": len(new_ids), "edges": 0}
    active_filter = qm.Filter(must=[qm.FieldCondition(key="status", match=qm.MatchValue(value="active"))])
    pairs: dict[tuple[str, str], tuple[float, str]] = {}
    for nid in new_ids:
        v = vec_of.get(nid)
        if not v:
            continue
        try:
            hits = await get_client().query_points(
                collection_name=settings.qa_collection, query=v, query_filter=active_filter,
                limit=_TOP_PER_NODE + 5, with_payload=True)
        except Exception as e:
            logger.warning(f"build_edges_for: ANN failed for {nid}: {e}")
            continue
        for p in hits.points:
            other = (p.payload or {}).get("node_id") or str(p.id)   # variants → their node
            sim = float(p.score)
            if other == nid:
                continue
            if nid not in best_any or sim > best_any[nid][1]:        # remember the nearest, threshold aside
                best_any[nid] = (other, sim)
            if sim < _SIM_THRESHOLD:
                continue
            overlap = len(ent_new.get(nid, set()) & ent_new.get(other, set()))
            sc = round(min(1.0, sim + 0.08 * min(overlap, 3)), 4)
            deg[nid] = deg.get(nid, 0) + 1
            if nid not in best or sim > best[nid][1]:
                best[nid] = (other, sim)
            a, b = (nid, other) if nid < other else (other, nid)
            if (a, b) not in pairs or sc > pairs[(a, b)][0]:
                pairs[(a, b)] = (sc, "shares_entity" if overlap > 0 else "related")
    # Orphan rescue: any new node that found NO above-threshold neighbour still gets ONE edge to its
    # single nearest neighbour (its real, sub-threshold score). RAW-mode siblings (title-led short embed
    # key) routinely sit just under the 0.50 floor → without this they come back isolated with degree 0,
    # graph_centrality 0 and a singleton cluster (the reported "no interconnection / no contribution
    # score"). This guarantees every grown node has degree ≥ 1 without weakening the real edges above.
    for nid in new_ids:
        if deg.get(nid, 0) == 0 and nid in best_any:
            other, sim = best_any[nid]
            deg[nid] = 1
            if nid not in best or sim > best[nid][1]:
                best[nid] = (other, sim)
            a, b = (nid, other) if nid < other else (other, nid)
            if (a, b) not in pairs:
                pairs[(a, b)] = (round(min(1.0, max(0.0, sim)), 4), "related")
    if pairs:
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT pg_advisory_xact_lock($1)", EDGES_LOCK_KEY)
                # Same FK-safety as build_edges: only edge endpoints that still exist (a neighbour
                # may have been pruned between the ANN lookup and here).
                live = {r[0] for r in await conn.fetch("SELECT qa_id::text FROM sb_qa_nodes")}
                rows_to_insert = [(a, b, et, sc) for (a, b), (sc, et) in pairs.items()
                                  if a in live and b in live]
                if rows_to_insert:
                    await conn.executemany(
                        "INSERT INTO sb_edges (from_node, to_node, edge_type, score) "
                        "VALUES ($1::uuid,$2::uuid,$3,$4) ON CONFLICT DO NOTHING",
                        rows_to_insert)

    # ---- cluster assignment + importance (NO LLM, NO global recompute) ----
    # A node WITHOUT a cluster inherits its strongest neighbour's cluster (if that link is strong
    # enough); else it starts a fresh cluster. Importance = normalised log-degree. Both are local.
    cluster_seeds = [best[n][0] for n in new_ids if not has_cluster.get(n) and n in best]
    nb_cluster: dict[str, str] = {}
    if cluster_seeds:
        crows = await pool.fetch(
            "SELECT qa_id::text, cluster_id::text AS cid FROM sb_qa_nodes WHERE qa_id = ANY($1::uuid[])",
            list(set(cluster_seeds)))
        nb_cluster = {r["qa_id"]: r["cid"] for r in crows if r["cid"]}
    updates = []
    new_clusters: list[tuple[str, str]] = []   # (cid, label) for brand-new clusters that need an sb_clusters row
    for nid in new_ids:
        cent = round(min(1.0, math.log1p(deg.get(nid, 0)) / math.log1p(_DEG_CAP)), 5)
        new_cid = None
        if not has_cluster.get(nid):
            nb, score = best.get(nid, (None, 0.0))
            inherited = nb_cluster.get(nb) if (nb and score >= _CLUSTER_LINK) else None
            if inherited:
                new_cid = inherited                # inherit strongest neighbour's (already-existing) cluster
            else:
                new_cid = str(uuid.uuid4())        # else start a fresh cluster — MUST seed sb_clusters first
                new_clusters.append((new_cid, (label_of.get(nid) or "Cluster")[:200]))
        updates.append((nid, cent, new_cid))
    if updates:
        async with pool.acquire() as conn:
            async with conn.transaction():
                if new_clusters:
                    # Seed the sb_clusters row for every fresh cluster BEFORE pointing a node at it,
                    # otherwise the UPDATE below violates sb_qa_nodes_cluster_id_fkey (which silently
                    # crashed the analytics worker every cycle, leaving grown nodes un-clustered).
                    await conn.executemany(
                        "INSERT INTO sb_clusters (cluster_id, label, member_count, level, updated_at) "
                        "VALUES ($1::uuid, $2, 0, 0, NOW()) ON CONFLICT (cluster_id) DO NOTHING",
                        new_clusters)
                await conn.executemany(
                    "UPDATE sb_qa_nodes SET graph_centrality=$2, pagerank_score=$2, "
                    "cluster_id=COALESCE($3::uuid, cluster_id) WHERE qa_id=$1::uuid", updates)
    # Flag the touched nodes (both edge endpoints — their degree changed) + assigned clusters so the
    # worker's refresh re-aggregates ONLY these, not the whole graph (bounded → billion-safe).
    try:
        from graph import analytics as _an
        endpoints = {x for pair in pairs for x in pair}
        _an.mark_dirty(node_ids=set(new_ids) | endpoints,
                       cluster_ids={u[2] for u in updates if u[2]})
    except Exception:
        pass
    logger.info(f"build_edges_for: {len(new_ids)} new nodes -> {len(pairs)} edges (+clusters/importance)")
    return {"nodes": len(new_ids), "edges": len(pairs)}


_repair_cursor: str | None = None   # rolling position (qa_id) for the localized edge-repair sweep


async def repair_edges(limit: int = 200) -> dict[str, Any]:
    """Localized edge REPAIR — re-link a small ROLLING BATCH of nodes each call, never the whole graph.
    Takes the next `limit` nodes after the cursor, re-runs the incremental ANN linker on them (so a node
    that was inserted when the index was sparse, or whose neighbourhood has since changed, picks up the
    right neighbours), then advances the cursor; wraps to the start at the end. Cost is O(limit · log N)
    per call — completely independent of total node count, so it's the billion-safe replacement for the
    O(N²) full build_edges(). Run it on a cadence by the analytics worker; the graph self-heals over time
    while every brand-new node is still linked instantly at insert (build_edges_for)."""
    global _repair_cursor
    pool = await get_pool()
    rows = await pool.fetch(
        # two-layer integrity (plan §2.6): organic edge-repair skips sponsored ad nodes.
        "SELECT qa_id::text FROM sb_qa_nodes WHERE status='active' AND origin <> 'sponsored' "
        "  AND ($1::uuid IS NULL OR qa_id > $1::uuid) "
        "ORDER BY qa_id LIMIT $2",
        _repair_cursor, int(limit))
    if not rows:                          # reached the end → wrap around on the next cycle
        _repair_cursor = None
        return {"repaired": 0, "wrapped": True}
    ids = [r["qa_id"] for r in rows]
    _repair_cursor = ids[-1]
    res = await build_edges_for(ids)
    logger.info(f"repair_edges: re-linked {len(ids)} nodes -> {res.get('edges', 0)} edges (cursor advanced)")
    return {"repaired": len(ids), "edges": res.get("edges", 0)}


async def get_conflicts(qa_id: str, viewer: Viewer) -> list[dict[str, Any]]:
    """Nodes that CONTRADICT a given node (MH4) — visible to the viewer, with authority+recency
    so the caller can resolve. The Brain surfaces conflicts, never silently picks one."""
    clause, params = sql_clause(viewer, next_param_idx=2)
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            f"""SELECT n.qa_id::text AS qa_id, n.label, n.authority_tier,
                       n.last_verified_at, e.score
                FROM sb_edges e
                JOIN sb_qa_nodes n
                  ON n.qa_id = CASE WHEN e.from_node=$1::uuid THEN e.to_node ELSE e.from_node END
                WHERE e.edge_type='contradicts' AND (e.from_node=$1::uuid OR e.to_node=$1::uuid)
                  AND {clause}
                ORDER BY n.authority_tier DESC, n.last_verified_at DESC""",
            qa_id, *params)
    return [{"qa_id": r["qa_id"], "label": r["label"],
             "authority_tier": r["authority_tier"], "score": round(float(r["score"]), 4)} for r in rows]


async def get_graph(
    viewer: Viewer,
    *,
    cluster_id: str | None = None,
    limit: int = 1500,
) -> dict[str, Any]:
    """Return {nodes, edges} visible to the viewer (permission-scoped).

    ALWAYS bounded: the node set is capped at `limit`, ordered by influence
    (pagerank → centrality), so this can never dump the whole brain into the
    frontend as it grows. Optional `cluster_id` scopes the set to one cluster's
    members (the LOD "expand a cluster" path). Node neighbourhood expansion is a
    separate endpoint (see graph_view./graph/expand) to avoid duplicating that SQL.
    """
    # Allocate our own params BEFORE sql_clause so its (variable count) visibility
    # params land in the remaining $N slots. $1 = limit; $2 = cluster_id (optional).
    params: list[Any] = [limit]
    node_extra = ""
    if cluster_id:
        params.append(cluster_id)
        node_extra = " AND cluster_id = $2::uuid"
    clause, vis = sql_clause(viewer, next_param_idx=len(params) + 1)
    params.extend(vis)
    pool = await get_pool()
    async with pool.acquire() as conn:
        node_rows = await conn.fetch(
            f"""SELECT qa_id::text AS id, label, question, hover_sentence, topic, origin, authority_tier,
                       graph_centrality, pagerank_score, cluster_id::text AS cluster_id, cluster_path, source_url
                FROM sb_qa_nodes WHERE {clause}{node_extra}
                ORDER BY pagerank_score DESC NULLS LAST, graph_centrality DESC NULLS LAST
                LIMIT $1""",
            *params,
        )
        visible = [r["id"] for r in node_rows]
        edge_rows = await conn.fetch(
            """SELECT from_node::text AS source, to_node::text AS target, score, edge_type
               FROM sb_edges
               WHERE from_node = ANY($1::uuid[]) AND to_node = ANY($1::uuid[])""",
            visible,
        ) if visible else []

    nodes = [
        {
            "id": r["id"],
            # label computed server-side (question is the secret-sauce match key — NOT sent to clients)
            "label": (r["label"] or (r["topic"] or r["question"] or "")[:24]),
            "hover_sentence": r["hover_sentence"],
            "topic": r["topic"],
            "origin": r["origin"],
            "centrality": round(float(r["graph_centrality"] or 0.0), 4),
            "pagerank": round(float(r["pagerank_score"] or 0.0), 5),
            "cluster_id": r["cluster_id"],
            "cluster": r["cluster_path"],
            "source_url": r["source_url"] or "",
        }
        for r in node_rows
    ]
    edges = [
        {"source": r["source"], "target": r["target"], "score": float(r["score"]), "type": r["edge_type"]}
        for r in edge_rows
    ]
    return {"nodes": nodes, "edges": edges}


async def get_subgraph(viewer: Viewer, node_ids: list[str]) -> dict[str, Any]:
    """Return {nodes, edges} for an EXPLICIT set of node ids (permission-scoped), with
    edges only among that set. Unlike get_graph(), this is NOT bounded by pagerank — it
    resolves exactly the requested ids — so a user's multi-selection of search results
    (which can include low-pagerank nodes outside get_graph's top-N window) always
    resolves. Visibility-scoped: ids the viewer can't see are silently dropped."""
    ids = [i for i in (node_ids or []) if i and str(i).strip()]
    if not ids:
        return {"nodes": [], "edges": []}
    clause, vis = sql_clause(viewer, next_param_idx=2)   # $1 = the id array
    pool = await get_pool()
    async with pool.acquire() as conn:
        node_rows = await conn.fetch(
            f"""SELECT qa_id::text AS id, label, question, hover_sentence, topic, origin, authority_tier,
                       graph_centrality, pagerank_score, cluster_id::text AS cluster_id, cluster_path, source_url
                FROM sb_qa_nodes WHERE qa_id = ANY($1::uuid[]) AND {clause}""",
            ids, *vis,
        )
        visible = [r["id"] for r in node_rows]
        edge_rows = await conn.fetch(
            """SELECT from_node::text AS source, to_node::text AS target, score, edge_type
               FROM sb_edges
               WHERE from_node = ANY($1::uuid[]) AND to_node = ANY($1::uuid[])""",
            visible,
        ) if visible else []
    nodes = [
        {
            "id": r["id"],
            "label": (r["label"] or (r["topic"] or r["question"] or "")[:24]),
            "question": r["question"],
            "hover_sentence": r["hover_sentence"],
            "topic": r["topic"],
            "origin": r["origin"],
            "centrality": round(float(r["graph_centrality"] or 0.0), 4),
            "pagerank": round(float(r["pagerank_score"] or 0.0), 5),
            "cluster_id": r["cluster_id"],
            "cluster": r["cluster_path"],
            "source_url": r["source_url"] or "",
        }
        for r in node_rows
    ]
    edges = [
        {"source": r["source"], "target": r["target"], "score": float(r["score"]), "type": r["edge_type"]}
        for r in edge_rows
    ]
    return {"nodes": nodes, "edges": edges}


async def get_neighborhood(viewer: Viewer, anchor: str) -> dict[str, Any]:
    """The anchor + its directly connected nodes (permission-scoped), NOT pagerank-bounded — so
    scoped reasoning on a low-pagerank node (e.g. a freshly grown one outside get_graph's top-N
    window) still resolves the anchor and its real ecosystem. Returns the same {nodes, edges} shape
    as get_subgraph, restricted to the anchor's neighbourhood."""
    if not anchor or not str(anchor).strip():
        return {"nodes": [], "edges": []}
    clause, vis = sql_clause(viewer, next_param_idx=2)   # $1 = anchor id
    pool = await get_pool()
    nb_ids = await pool.fetch(
        f"""SELECT CASE WHEN e.from_node=$1::uuid THEN e.to_node ELSE e.from_node END::text AS id
            FROM sb_edges e
            JOIN sb_qa_nodes n
              ON n.qa_id = CASE WHEN e.from_node=$1::uuid THEN e.to_node ELSE e.from_node END
            WHERE (e.from_node=$1::uuid OR e.to_node=$1::uuid) AND n.status='active' AND {clause}""",
        anchor, *vis)
    ids = [anchor] + [r["id"] for r in nb_ids]
    return await get_subgraph(viewer, ids)
