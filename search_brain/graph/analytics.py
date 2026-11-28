"""
Graph analytics (Phase 2 / M3): weighted PageRank centrality + community
detection, written back to sb_qa_nodes (pagerank_score, graph_centrality,
cluster_id, cluster_path) and sb_clusters.

No numpy/networkx dependency — the brain graph is small (top-K edges per node),
so we use pure-Python power iteration (PageRank) and label propagation
(communities). Both run in a FIXED node order so repeated builds are
deterministic / reproducible (no random seed to drift).

Run after edges are (re)built — see edges.build_edges and the build endpoint.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from collections import defaultdict
from typing import Any

from loguru import logger

from database import get_knowledge_pool as get_pool  # knowledge tables live in the dedicated brain DB


def pagerank(node_ids: list[str], adj: dict[str, list[tuple[str, float]]],
             wsum: dict[str, float], damping: float = 0.85,
             iters: int = 100, tol: float = 1e-9) -> dict[str, float]:
    """Weighted PageRank via power iteration. A node spreads its rank to
    neighbours in proportion to edge weight; dangling (edgeless) nodes spread
    their mass uniformly. Returns {id: score} summing to ~1."""
    n = len(node_ids)
    if n == 0:
        return {}
    pr = {i: 1.0 / n for i in node_ids}
    base = (1.0 - damping) / n
    for _ in range(iters):
        nxt = {i: base for i in node_ids}
        dangling = sum(pr[i] for i in node_ids if wsum.get(i, 0.0) <= 0)
        dshare = damping * dangling / n
        for i in node_ids:
            w = wsum.get(i, 0.0)
            if w > 0:
                spread = damping * pr[i] / w
                for (m, ew) in adj.get(i, ()):  # ew = edge weight
                    nxt[m] += spread * ew
        if dshare:
            for i in node_ids:
                nxt[i] += dshare
        diff = sum(abs(nxt[i] - pr[i]) for i in node_ids)
        pr = nxt
        if diff < tol:
            break
    return pr


def communities(node_ids: list[str], adj: dict[str, list[tuple[str, float]]],
                iters: int = 40) -> dict[str, str]:
    """Weighted label propagation. Each node adopts the strongest-weighted label
    among its neighbours; ties break on the smallest label id so the result is
    deterministic. Returns {id: community_label}. Edgeless nodes keep their own
    label (a singleton community)."""
    label = {i: i for i in node_ids}
    order = sorted(node_ids)
    for _ in range(iters):
        changed = False
        for i in order:
            nbrs = adj.get(i)
            if not nbrs:
                continue
            votes: dict[str, float] = defaultdict(float)
            for (m, w) in nbrs:
                votes[label[m]] += (w if w > 0 else 0.0) + 1e-9
            top = max(votes.values())
            best = min(k for k, v in votes.items() if abs(v - top) < 1e-12)  # deterministic tie-break
            if label[i] != best:
                label[i] = best
                changed = True
        if not changed:
            break
    return label


# §7e cluster tuning
_MATCH_THRESHOLD = 0.4    # Jaccard(new community, existing cluster) to keep its stable id + LLM label
_RELABEL_DRIFT = 0.30     # member-count drift on a kept cluster that forces an LLM relabel
_MAX_RELATED = 6          # related_clusters kept per cluster


def related_clusters(node_ids: list[str], adj: dict[str, list[tuple[str, float]]],
                     cid_of: dict[str, str]) -> dict[str, list[tuple[str, float]]]:
    """Inter-cluster links from cross-cluster edge weight. Returns
    {cluster_id: [(other_cluster_id, link_strength 0..1), ...]}. Cheap (no LLM)."""
    xw: dict[tuple[str, str], float] = defaultdict(float)
    for i in node_ids:
        ci = cid_of.get(i)
        for (m, w) in adj.get(i, ()):
            cj = cid_of.get(m)
            if ci and cj and ci != cj and w > 0:
                key = (ci, cj) if ci < cj else (cj, ci)
                xw[key] += w
    per: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for (a, b), w in xw.items():
        per[a].append((b, w)); per[b].append((a, w))
    out: dict[str, list[tuple[str, float]]] = {}
    for cid, lst in per.items():
        mx = max(w for _, w in lst) or 1.0
        lst.sort(key=lambda x: (x[1], x[0]), reverse=True)
        out[cid] = [(o, round(w / mx, 4)) for o, w in lst[:_MAX_RELATED]]
    return out


def _build_parents(assigns: list[dict], rel: dict[str, list[tuple[str, float]]],
                   crows: list, label_of: dict[str, str], count_of: dict[str, int]):
    """Group level-0 clusters into parent THEMES (level-1) by running community detection on
    the cluster graph (related_clusters = edges). Parents reconcile to the prior build by
    child-set overlap (stable ids → LLM summary survives). Singleton groups get no parent.
    Returns (parent_assigns, {child_cid: parent_pid})."""
    cids = [a["cid"] for a in assigns]
    cadj: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for cid in cids:
        for (o, s) in rel.get(cid, []):
            cadj[cid].append((o, s))
    grouping = communities(cids, cadj)
    groups: dict[str, list[str]] = defaultdict(list)
    for cid in cids:
        groups[grouping[cid]].append(cid)

    old_parent_children: dict[str, set] = defaultdict(set)
    old_parent_meta: dict[str, Any] = {}
    for r in crows:
        if int(r["level"] or 0) == 1:
            old_parent_meta[r["id"]] = r
        if r["parent"]:
            old_parent_children[r["parent"]].add(r["id"])

    parent_assigns: list[dict] = []
    child_parent: dict[str, str] = {}
    used: set[str] = set()
    for childset in sorted(groups.values(), key=lambda g: (-len(g), g[0])):
        if len(childset) < 2:
            continue                                   # lone clusters need no parent theme
        s = set(childset)
        best, best_j = None, 0.0
        for opid, oset in old_parent_children.items():
            if opid in used or opid not in old_parent_meta:
                continue
            inter = len(s & oset)
            if not inter:
                continue
            j = inter / len(s | oset)
            if j > best_j:
                best_j, best = j, opid
        total = sum(count_of[c] for c in childset)
        fallback = (label_of[max(childset, key=lambda c: count_of[c])] or "Theme")[:200]
        if best and best_j >= _MATCH_THRESHOLD:
            used.add(best)
            m = old_parent_meta[best]
            lmc = int(m["labeled_member_count"] or 0)
            drift = abs(total - lmc) / max(lmc, 1)
            relabel = (m["summary"] is None) or (lmc > 0 and drift > _RELABEL_DRIFT)
            p = {"pid": best, "label": (m["label"] or fallback),
                 "summary": (None if relabel else m["summary"]),
                 "lmc": (0 if relabel else lmc), "member_count": total}
        else:
            p = {"pid": str(uuid.uuid4()), "label": fallback, "summary": None,
                 "lmc": 0, "member_count": total}
        parent_assigns.append(p)
        for c in childset:
            child_parent[c] = p["pid"]
    return parent_assigns, child_parent


_REBUILD_LOCK = 0x5EA2C4A1   # pg_advisory_lock key: one analytics rebuild at a time, across every process
_local_lock: "asyncio.Lock | None" = None


async def rebuild_analytics() -> dict[str, int]:
    """One rebuild at a time, across every process: two at once update the same node and cluster rows
    in different orders and deadlock (each upload and the background workers start one)."""
    global _local_lock
    if _local_lock is None:
        _local_lock = asyncio.Lock()
    # In-process first, so one process never holds several pool connections waiting on the database
    # lock (the rebuild itself needs another connection; waiting ones could starve it).
    async with _local_lock:
        pool = await get_pool()
        async with pool.acquire() as lock_conn:
            await lock_conn.execute("SELECT pg_advisory_lock($1)", _REBUILD_LOCK)
            try:
                return await _rebuild_analytics()
            finally:
                await lock_conn.execute("SELECT pg_advisory_unlock($1)", _REBUILD_LOCK)


async def _rebuild_analytics() -> dict[str, int]:
    """Recompute PageRank + communities from the current edge set and persist them.
    Clusters get **stable ids** (matched to the prior build by membership overlap) so their
    LLM label/summary + hierarchy survive across rebuilds; only new or significantly-changed
    clusters are flagged for (debounced, async) LLM relabelling. M0 is single-tenant-shared."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        nrows = await conn.fetch(
            # two-layer integrity (plan §2.6): organic PageRank/communities exclude sponsored ad nodes.
            # Page Partitioning (Phase 5): PARA nodes are excluded from analytics entirely — they
            # have no edges and their scores/cluster are COPIED from their page anchor
            # (propagate_para_scores), never computed. Keeps analytics cost independent of tiling.
            "SELECT qa_id::text AS id, topic, cluster_id::text AS cid FROM sb_qa_nodes "
            "WHERE status='active' AND origin <> 'sponsored' AND node_kind IS DISTINCT FROM 'para'")
        erows = await conn.fetch(
            "SELECT from_node::text AS a, to_node::text AS b, score FROM sb_edges")
        crows = await conn.fetch(
            "SELECT cluster_id::text AS id, label, summary, labeled_member_count, "
            "parent_cluster_id::text AS parent, level FROM sb_clusters")

    node_ids = [r["id"] for r in nrows]
    if not node_ids:
        async with pool.acquire() as conn:
            await conn.execute("UPDATE sb_qa_nodes SET cluster_id=NULL")
            await conn.execute("DELETE FROM sb_clusters")
        return {"nodes": 0, "communities": 0}
    topic_of = {r["id"]: (r["topic"] or "") for r in nrows}
    idset = set(node_ids)

    adj: dict[str, list[tuple[str, float]]] = defaultdict(list)
    wsum: dict[str, float] = defaultdict(float)
    for r in erows:
        a, b, w = r["a"], r["b"], float(r["score"] or 0.0)
        if a in idset and b in idset and a != b:
            adj[a].append((b, w)); adj[b].append((a, w))
            wsum[a] += w; wsum[b] += w

    # PageRank (100-iteration power method) + label-propagation are O(N·iters) pure-Python — OFFLOAD
    # to threads so a rebuild never blocks the event loop / freezes in-flight grows.
    pr = await asyncio.to_thread(pagerank, node_ids, adj, wsum)
    mx = max(pr.values()) or 1.0
    centrality = {i: pr[i] / mx for i in node_ids}   # normalised 0..1 for the UI

    comm = await asyncio.to_thread(communities, node_ids, adj)
    members: dict[str, list[str]] = defaultdict(list)
    for i in node_ids:
        members[comm[i]].append(i)

    # ---- reconcile new communities with existing clusters (stable ids) ----
    old_meta = {r["id"]: r for r in crows}
    old_members: dict[str, set] = defaultdict(set)
    for r in nrows:
        if r["cid"] and r["cid"] in old_meta:
            old_members[r["cid"]].add(r["id"])

    cid_of: dict[str, str] = {}
    path_of: dict[str, str] = {}
    assigns: list[dict] = []
    used_old: set[str] = set()
    for ids in sorted(members.values(), key=lambda g: (-len(g), g[0])):
        s = set(ids)
        best, best_j = None, 0.0
        for ocid, oset in old_members.items():
            if ocid in used_old:
                continue
            inter = len(s & oset)
            if not inter:
                continue
            j = inter / len(s | oset)
            if j > best_j:
                best_j, best = j, ocid
        counts: dict[str, int] = defaultdict(int)
        for i in ids:
            counts[topic_of[i]] += 1
        fallback = (max(counts, key=lambda k: (counts[k], k)) or "Cluster")[:200]
        if best and best_j >= _MATCH_THRESHOLD:
            used_old.add(best)
            m = old_meta[best]
            lmc = int(m["labeled_member_count"] or 0)
            drift = abs(len(ids) - lmc) / max(lmc, 1)
            relabel = (m["summary"] is None) or (lmc > 0 and drift > _RELABEL_DRIFT)
            a = {"cid": best, "ids": ids, "label": (m["label"] or fallback),
                 "summary": (None if relabel else m["summary"]),
                 "lmc": (0 if relabel else lmc),
                 "parent": m["parent"], "level": int(m["level"] or 0)}
        else:
            a = {"cid": str(uuid.uuid4()), "ids": ids, "label": fallback,
                 "summary": None, "lmc": 0, "parent": None, "level": 0}
        assigns.append(a)
        for i in ids:
            cid_of[i] = a["cid"]
            path_of[i] = a["label"]

    rel = related_clusters(node_ids, adj, cid_of)
    label_of = {a["cid"]: a["label"] for a in assigns}
    count_of = {a["cid"]: len(a["ids"]) for a in assigns}

    # ---- hierarchy: group level-0 clusters into parent themes (level-1) ----
    parents, child_parent = _build_parents(assigns, rel, crows, label_of, count_of)
    parent_label = {p["pid"]: p["label"] for p in parents}
    # node cluster_path becomes "Parent / Child" when a parent exists
    for a in assigns:
        pid = child_parent.get(a["cid"])
        path = f"{parent_label[pid]} / {a['label']}" if pid else a["label"]
        for i in a["ids"]:
            path_of[i] = path[:400]

    cluster_rows = []
    for a in assigns:                                    # level-0 leaves
        rj = [{"cluster_id": o, "label": label_of.get(o, ""), "link_strength": ls}
              for o, ls in rel.get(a["cid"], [])]
        cluster_rows.append((a["cid"], a["label"], a["summary"], len(a["ids"]),
                             0, child_parent.get(a["cid"]), json.dumps(rj), a["lmc"]))
    for p in parents:                                    # level-1 parent themes
        cluster_rows.append((p["pid"], p["label"], p["summary"], p["member_count"],
                             1, None, json.dumps([]), p["lmc"]))
    current_ids = [a["cid"] for a in assigns] + [p["pid"] for p in parents]

    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.executemany(
                """INSERT INTO sb_clusters
                     (cluster_id,label,summary,member_count,level,parent_cluster_id,
                      related_clusters,labeled_member_count,updated_at)
                   VALUES ($1::uuid,$2,$3,$4,$5,$6::uuid,$7::jsonb,$8,NOW())
                   ON CONFLICT (cluster_id) DO UPDATE SET
                     label=EXCLUDED.label, summary=EXCLUDED.summary,
                     member_count=EXCLUDED.member_count, level=EXCLUDED.level,
                     parent_cluster_id=EXCLUDED.parent_cluster_id,
                     related_clusters=EXCLUDED.related_clusters,
                     labeled_member_count=EXCLUDED.labeled_member_count, updated_at=NOW()""",
                cluster_rows)
            await conn.executemany(
                "UPDATE sb_qa_nodes SET pagerank_score=$2, graph_centrality=$3, "
                "cluster_id=$4::uuid, cluster_path=$5 WHERE qa_id=$1::uuid",
                [(i, pr[i], centrality[i], cid_of[i], path_of[i]) for i in node_ids])
            await conn.execute(_AUTHORITY_FULL_SQL)   # real authority from the just-persisted centrality
            # drop clusters (leaf or parent) that no longer exist
            await conn.execute(
                "DELETE FROM sb_clusters WHERE NOT (cluster_id = ANY($1::uuid[]))", current_ids)

    # debounced async LLM naming of new / drifted clusters (cheap, never inline)
    try:
        import cluster_labeler
        cluster_labeler.schedule()
    except Exception as e:
        logger.warning(f"cluster labeler schedule failed: {e}")

    logger.info(f"analytics: {len(node_ids)} nodes, {len(members)} communities, {len(parents)} parent themes")
    # Page Partitioning (Phase 5): the full rebuild reset cluster_id table-wide (incl. paras'
    # copied values) — re-copy every para's signals from its anchor now the graph is rebuilt.
    try:
        await propagate_para_scores(None)
    except Exception as e:
        logger.warning(f"rebuild_analytics: para score propagation failed: {e}")
    return {"nodes": len(node_ids), "communities": len(members), "parents": len(parents)}


_DEG_CAP = 30   # degree at which importance (log-degree) saturates to ~1.0 (matches edges._DEG_CAP)

# Real authority_score = trust prior (origin tier) + graph centrality (log-degree) + recency decay.
# Persisted alongside centrality so it's reusable brain-wide (ranking prior, filters); pure SQL, ZERO-LLM.
# Weights sum to 1.0 → output is naturally 0..1, with the tier prior dominating so authority ≠ pure
# popularity. NOTE: authority_tier is INVERTED — 3=scholarly/accredited (highest), 2=system/company,
# 1=user_public (lowest); default 2. Getting the CASE backwards would rank user posts above scholarly.
_AUTH_W_TIER = 0.50
_AUTH_W_CENT = 0.35
_AUTH_W_REC = 0.15
_AUTH_HALFLIFE_DAYS = 180
_AUTH_LN2 = 0.6931                          # ln(2) — the half-life decay constant
_AUTH_TIER_CASE = "CASE {col}.authority_tier WHEN 3 THEN 0.8 WHEN 1 THEN 0.3 ELSE 0.5 END"
_AUTH_RECENCY = ("exp(-{ln2} * EXTRACT(EPOCH FROM (NOW() - COALESCE({col}.created_at, "
                 "NOW() - INTERVAL '3650 days'))) / 86400.0 / {hl})")


def _auth_recency(col: str) -> str:
    return _AUTH_RECENCY.format(ln2=_AUTH_LN2, col=col, hl=float(_AUTH_HALFLIFE_DAYS))


# Full-table authority backfill (admin / rebuild only): reads the freshly-persisted graph_centrality
# column, so it also covers degree-0 nodes (which the degree-join UPDATEs skip). A whole-table scan is
# fine here — these paths are one-off, NOT the per-cycle worker. The bounded worker path computes the
# identical blend inline from the dirty node's fresh degree (see refresh_incremental).
_AUTHORITY_FULL_SQL = (
    "UPDATE sb_qa_nodes n SET authority_score = LEAST(1.0, GREATEST(0.0, "
    f"{_AUTH_W_TIER} * ({_AUTH_TIER_CASE.format(col='n')}) "
    f"+ {_AUTH_W_CENT} * COALESCE(n.graph_centrality, 0.0) "
    f"+ {_AUTH_W_REC} * {_auth_recency('n')})) WHERE n.status='active' AND n.origin <> 'sponsored'"
    " AND n.node_kind IS DISTINCT FROM 'para'"  # two-layer integrity (plan §2.6); paras copy their anchor's score
)

# DIRTY-SET bounding: edges.build_edges_for/repair_edges call mark_dirty() with the nodes + clusters
# they touched; the worker's refresh_incremental() then re-aggregates ONLY those — so its cost scales
# with what CHANGED this cycle, not the total node count. In-process sets (single search-brain worker);
# a restart just means the next refresh sees an empty set and waits for new changes (self-heals).
_dirty_nodes: set[str] = set()
_dirty_clusters: set[str] = set()


def mark_dirty(node_ids=None, cluster_ids=None) -> None:
    """Flag nodes/clusters whose edges or membership changed, so the next refresh re-aggregates only them."""
    if node_ids:
        _dirty_nodes.update(str(i) for i in node_ids if i)
    if cluster_ids:
        _dirty_clusters.update(str(c) for c in cluster_ids if c)


async def refresh_incremental(full: bool = False) -> dict[str, int]:
    """LLM-FREE analytics refresh — the billion-safe replacement for rebuild_analytics on the worker
    cadence. Cluster assignment + per-node importance already happen at insert (edges.build_edges_for);
    this keeps the AGGREGATES current with cheap SQL and ZERO model calls:
      1. importance  = normalised log-degree per node (cheap PageRank proxy — no power iteration),
      2. clusters    = member_count + FREE label = the most-central member's name (no LLM),
      3. cluster_path = the cluster's label (so the viewer colours/labels nodes).
    DEFAULT (full=False): BOUNDED to the dirty set (nodes/clusters changed this cycle) — cost scales
    with CHANGE, not total N → billion-safe. full=True scans the whole table (admin / one-off / initial
    backfill). Preserves existing parent-theme hierarchy + related_clusters (only label/count touched)."""
    pool = await get_pool()
    if full:
        nodes_filter, clusters_filter, params_imp, params_clu = "", "", [float(_DEG_CAP)], []
    else:
        nodes = list(_dirty_nodes); clusters = list(_dirty_clusters)
        _dirty_nodes.clear(); _dirty_clusters.clear()
        if not nodes and not clusters:
            return {"clusters": 0, "skipped": True}        # nothing changed → no work
        # clusters touched include those of the dirty nodes (a node's degree/centrality shift can change
        # which member is most-central → the label). Resolve them cheaply.
        async with pool.acquire() as conn:
            if nodes:
                crows = await conn.fetch(
                    "SELECT DISTINCT cluster_id::text AS cid FROM sb_qa_nodes "
                    "WHERE qa_id = ANY($1::uuid[]) AND cluster_id IS NOT NULL", nodes)
                clusters = list(set(clusters) | {r["cid"] for r in crows})

    async with pool.acquire() as conn:
        # 1. importance = log-degree — only for dirty nodes (indexed edge lookups), or all if full
        if full:
            await conn.execute(
                """WITH deg AS (SELECT node, count(*) c FROM (
                       SELECT from_node node FROM sb_edges UNION ALL SELECT to_node FROM sb_edges) x
                     GROUP BY node)
                   UPDATE sb_qa_nodes n SET graph_centrality=LEAST(1.0, ln(1+d.c)/ln(1+$1::float)),
                          pagerank_score=LEAST(1.0, ln(1+d.c)/ln(1+$1::float))
                     FROM deg d WHERE n.qa_id = d.node""", float(_DEG_CAP))
            # authority from the just-persisted centrality column → covers degree-0 nodes too
            await conn.execute(_AUTHORITY_FULL_SQL)
        elif nodes:
            # authority computed INLINE from the dirty node's fresh degree (d.c) — the centrality column
            # is being set in the same statement, so reading it would get the stale value. Stays bounded.
            auth = ("LEAST(1.0, GREATEST(0.0, "
                    f"{_AUTH_W_TIER} * ({_AUTH_TIER_CASE.format(col='n')}) "
                    f"+ {_AUTH_W_CENT} * LEAST(1.0, ln(1+d.c)/ln(1+$2::float)) "
                    f"+ {_AUTH_W_REC} * {_auth_recency('n')}))")
            await conn.execute(
                f"""WITH deg AS (SELECT id, count(*) c FROM (
                       SELECT from_node id FROM sb_edges WHERE from_node = ANY($1::uuid[])
                       UNION ALL SELECT to_node FROM sb_edges WHERE to_node = ANY($1::uuid[])) x
                     GROUP BY id)
                   UPDATE sb_qa_nodes n SET graph_centrality=LEAST(1.0, ln(1+d.c)/ln(1+$2::float)),
                          pagerank_score=LEAST(1.0, ln(1+d.c)/ln(1+$2::float)),
                          authority_score={auth}
                     FROM deg d WHERE n.qa_id = d.id""", nodes, float(_DEG_CAP))
        # 2. clusters: member_count + FREE label (most-central member) — bounded to dirty clusters
        clause = "" if full else "AND cluster_id = ANY($1::uuid[])"
        args = [] if full else [clusters]
        if full or clusters:
            await conn.execute(
                f"""INSERT INTO sb_clusters (cluster_id, label, member_count, level, updated_at)
                    SELECT cluster_id,
                           COALESCE((array_agg(label ORDER BY graph_centrality DESC NULLS LAST))[1], 'Cluster'),
                           count(*), 0, NOW()
                      FROM sb_qa_nodes WHERE cluster_id IS NOT NULL AND status='active' AND origin <> 'sponsored' AND node_kind IS DISTINCT FROM 'para' {clause}
                      GROUP BY cluster_id
                    ON CONFLICT (cluster_id) DO UPDATE SET
                        label=EXCLUDED.label, member_count=EXCLUDED.member_count, updated_at=NOW()""",
                *args)
            # 3. cluster_path = label, for members of the (re)labelled clusters
            await conn.execute(
                f"""UPDATE sb_qa_nodes n SET cluster_path = c.label FROM sb_clusters c
                     WHERE n.cluster_id = c.cluster_id AND n.cluster_path IS DISTINCT FROM c.label
                       {'' if full else 'AND n.cluster_id = ANY($1::uuid[])'}""",
                *args)
        if full:                                            # empty-cluster cleanup only on the full pass
            await conn.execute(
                """DELETE FROM sb_clusters c WHERE NOT EXISTS (
                       SELECT 1 FROM sb_qa_nodes n WHERE n.cluster_id = c.cluster_id AND n.status='active')""")
    # Page Partitioning (Phase 5): paras carry COPIED anchor scores — refresh the copies for the
    # sources whose nodes changed this cycle (dirty-scoped; full pass copies all). Best-effort.
    try:
        if full:
            await propagate_para_scores(None)
        elif nodes:
            srows = await pool.fetch(
                "SELECT DISTINCT source_id::text AS sid FROM sb_qa_nodes "
                "WHERE qa_id = ANY($1::uuid[]) AND source_id IS NOT NULL", nodes)
            sids = [r["sid"] for r in srows]
            if sids:
                await propagate_para_scores(sids)
    except Exception as e:
        logger.warning(f"refresh_incremental: para score propagation failed: {e}")
    n = len(clusters) if not full else -1
    logger.info(f"refresh_incremental (no-LLM, {'full' if full else 'bounded'}): {n if n>=0 else 'all'} clusters")
    return {"clusters": (n if n >= 0 else 0), "bounded": not full}


async def propagate_para_scores(source_ids: list[str] | None = None) -> int:
    """Page Partitioning (Phase 5): PARA nodes carry their PAGE ANCHOR's ranking signals
    (authority/pagerank/centrality + cluster identity) — COPIED, never computed: paras have no
    edges and are excluded from every analytics sweep, so tiling never inflates analytics cost.
    SECURITY: the copy is scope-pinned (same visibility + same tenant as the anchor) — even if an
    anchor/para scope ever diverged, a private anchor's signals can't bleed onto a public para or
    vice-versa. Dirty-scoped via `source_ids`; None = all para sources (rebuild/backfill)."""
    pool = await get_pool()
    scope = "AND p.source_id = ANY($1::uuid[])" if source_ids else ""
    args = [source_ids] if source_ids else []
    res = await pool.execute(
        f"""UPDATE sb_qa_nodes p SET
                authority_score = a.authority_score,
                pagerank_score  = a.pagerank_score,
                graph_centrality = a.graph_centrality,
                cluster_id = a.cluster_id,
                cluster_path = a.cluster_path
            FROM sb_qa_nodes a
            WHERE p.node_kind = 'para' AND p.status = 'active' {scope}
              AND a.node_kind = 'page' AND a.status = 'active'
              AND a.source_id = p.source_id
              AND a.visibility = p.visibility
              AND a.tenant_id IS NOT DISTINCT FROM p.tenant_id""", *args)
    try:
        return int(res.split()[-1])
    except Exception:
        return 0
