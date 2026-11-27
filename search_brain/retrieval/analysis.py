"""
depth="analysis" retrieval payload (§7f).

Beyond the default {context, link, confidence}, a connected LLM/agent can request the full
**cluster-aware knowledge neighborhood** around the matched node: the primary node, its
connected nodes + relationships (type/score), its cluster (label/summary/node_role +
related clusters), ranked alternatives, coverage and an as-of time. The Brain never authors
the final answer — it returns rich, permission-scoped STRUCTURE for the caller to reason over.
Zero-LLM (pure retrieval), so it stays anonymous-capable like standard search.
"""
from __future__ import annotations

import json
from typing import Any, Optional

from database import get_knowledge_pool
from permissions.visibility import sql_clause
from models import Viewer


async def build(top: str, ranked: list[str], viewer: Viewer, coverage: float) -> Optional[dict[str, Any]]:
    pool = await get_knowledge_pool()
    clause, params = sql_clause(viewer, next_param_idx=2)   # $1 = the matched node id
    async with pool.acquire() as conn:
        node = await conn.fetchrow(
            "SELECT qa_id::text AS id, label, answer, context, topic, source_url, "
            "cluster_id::text AS cid, graph_centrality, authority_tier, canonical, "
            "last_verified_at, valid_from, created_at "
            "FROM sb_qa_nodes WHERE qa_id=$1::uuid AND status='active'", top)
        if not node:
            return None
        # connected nodes + relationships (permission-scoped neighbours), with direction
        nb = await conn.fetch(
            f"""SELECT n.qa_id::text AS id, n.label, n.hover_sentence, n.topic, e.edge_type, e.score,
                       CASE WHEN e.from_node=$1::uuid THEN 'out' ELSE 'in' END AS direction
                FROM sb_edges e
                JOIN sb_qa_nodes n
                  ON n.qa_id = CASE WHEN e.from_node=$1::uuid THEN e.to_node ELSE e.from_node END
                WHERE (e.from_node=$1::uuid OR e.to_node=$1::uuid) AND {clause}
                ORDER BY e.score DESC LIMIT 12""", top, *params)
        # relationships AMONG the neighbourhood set (edges between primary + neighbours)
        nbset = [top] + [r["id"] for r in nb]
        rels = await conn.fetch(
            "SELECT from_node::text AS a, to_node::text AS b, edge_type, score FROM sb_edges "
            "WHERE from_node = ANY($1::uuid[]) AND to_node = ANY($1::uuid[])", nbset)
        # cluster + node role (central/peripheral within its cluster)
        cluster = None
        if node["cid"]:
            c = await conn.fetchrow(
                "SELECT cluster_id::text AS id, label, summary, related_clusters, "
                "parent_cluster_id::text AS parent FROM sb_clusters WHERE cluster_id=$1::uuid", node["cid"])
            if c:
                mx = await conn.fetchval(
                    "SELECT COALESCE(MAX(graph_centrality),0) FROM sb_qa_nodes "
                    "WHERE cluster_id=$1::uuid AND status='active'", node["cid"])
                ncen = float(node["graph_centrality"] or 0.0)
                role = "central" if (mx and ncen >= 0.6 * float(mx)) else "peripheral"
                rc = c["related_clusters"]
                rc = json.loads(rc) if isinstance(rc, str) else (rc or [])
                # resolve related-cluster labels to their CURRENT names (stored labels can lag a cycle)
                if rc:
                    cur = await conn.fetch(
                        "SELECT cluster_id::text AS id, label FROM sb_clusters WHERE cluster_id = ANY($1::uuid[])",
                        [r.get("cluster_id") for r in rc if r.get("cluster_id")])
                    cur_label = {r["id"]: r["label"] for r in cur}
                    rc = [{**r, "label": cur_label.get(r.get("cluster_id"), r.get("label"))} for r in rc]
                parent = None
                if c["parent"]:
                    pr = await conn.fetchrow("SELECT label FROM sb_clusters WHERE cluster_id=$1::uuid", c["parent"])
                    parent = pr["label"] if pr else None
                cluster = {"cluster_id": c["id"], "label": c["label"], "summary": c["summary"],
                           "parent": parent, "node_role": role, "related_clusters": rc}

    # alternatives = conflicting nodes first (MH4), then other ranked candidates to cross-check
    from graph.edges import get_conflicts
    from graph.nodes import fetch_nodes_by_ids
    alternatives = []
    seen = {top}
    for c in await get_conflicts(top, viewer):
        alternatives.append({"qa_id": c["qa_id"], "label": c["label"],
                             "authority": c.get("authority_tier"), "conflict": True})
        seen.add(c["qa_id"])
    alt_ids = [r for r in ranked if r not in seen][:5]
    if alt_ids:
        bodies = await fetch_nodes_by_ids(alt_ids)
        for aid in alt_ids:
            x = bodies.get(aid)
            if x:
                alternatives.append({"qa_id": aid, "label": x.get("label"),
                                     "source_link": x.get("source_url"), "conflict": False})

    lv = node["last_verified_at"]
    as_of = node["valid_from"] or node["created_at"]
    return {
        "primary": {"qa_id": node["id"], "label": node["label"], "answer": node["answer"],
                    "context": node["context"] or node["answer"], "topic": node["topic"],
                    "source_link": node["source_url"], "confidence": round(float(coverage), 4),
                    "authority": node["authority_tier"], "canonical": bool(node["canonical"]),
                    "last_verified": lv.isoformat() if lv else None},
        "cluster": cluster,
        "neighborhood": [{"qa_id": r["id"], "label": r["label"], "hover": r["hover_sentence"],
                          "topic": r["topic"], "relationship_type": r["edge_type"],
                          "relationship_score": round(float(r["score"]), 4),
                          "direction": r["direction"]} for r in nb],
        "relationships": [{"from_id": r["a"], "to_id": r["b"], "type": r["edge_type"],
                           "score": round(float(r["score"]), 4)} for r in rels],
        "alternatives": alternatives,
        "coverage": round(float(coverage), 4),
        "as_of": as_of.isoformat() if as_of else None,
    }
