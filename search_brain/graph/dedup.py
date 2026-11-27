"""
Semantic dedup (MH4) — admin-triggered, non-destructive.

Finds near-duplicate Q&A nodes (near-identical QUESTION embedding AND near-identical answer
text) and merges them: the lower-authority / older node is SUPERSEDED by the higher one
(status='superseded', valid_to=now, superseded_by=survivor, dropped from the dense index).
Reversible at the PG level. Kept admin-triggered (not on every rebuild) so auto-rebuilds never
silently hide nodes. Conflict detection (same question, divergent answers) lives in
graph/edges.build_edges as 'contradicts' edges.
"""
from __future__ import annotations

from loguru import logger
from qdrant_client.http import models as qm

from config import get_settings
from database import get_knowledge_pool as get_pool
from clients.qdrant_client import get_client
from graph.edges import _norm, _cos, _ans_tokens, _jaccard
from graph.nodes import set_node_status

settings = get_settings()

_DUP_QSIM = 0.95     # near-identical question
_DUP_AJAC = 0.80     # near-identical answer → true duplicate (not a conflict)


async def find_duplicates() -> list[tuple[str, str]]:
    """Return [(survivor_id, superseded_id)] for near-duplicate pairs, survivor chosen by
    authority_tier then recency."""
    client = get_client()
    points: list[tuple[str, list[float]]] = []
    offset = None
    while True:
        batch, offset = await client.scroll(
            collection_name=settings.qa_collection,
            # Page Partitioning (Phase 5): PARA nodes never enter dedup — ordered page fragments
            # legitimately repeat across sources; merging them would corrupt page reconstruction.
            scroll_filter=qm.Filter(
                must=[qm.FieldCondition(key="status", match=qm.MatchValue(value="active"))],
                must_not=[qm.FieldCondition(key="node_kind", match=qm.MatchValue(value="para"))]),
            with_vectors=True, with_payload=False, limit=256, offset=offset)
        points.extend((str(p.id), _norm(p.vector)) for p in batch if p.vector)
        if offset is None:
            break
    if len(points) < 2:
        return []

    pool = await get_pool()
    rows = await pool.fetch(
        # two-layer integrity (plan §2.6): organic dedup ignores sponsored ad nodes — advertisers may
        # create duplicate product nodes in the ad layer without them being merged into / against organic.
        "SELECT qa_id::text, answer, authority_tier, created_at FROM sb_qa_nodes "
        "WHERE status='active' AND origin <> 'sponsored' AND node_kind IS DISTINCT FROM 'para'")
    meta = {r["qa_id"]: (int(r["authority_tier"] or 2), r["created_at"]) for r in rows}
    answs = {r["qa_id"]: _ans_tokens(r["answer"]) for r in rows}

    pairs: list[tuple[str, str]] = []
    superseded: set[str] = set()
    for i in range(len(points)):
        ai, av = points[i]
        if ai in superseded:
            continue
        for j in range(i + 1, len(points)):
            bj, bv = points[j]
            if bj in superseded:
                continue
            if _cos(av, bv) < _DUP_QSIM:
                continue
            if _jaccard(answs.get(ai, set()), answs.get(bj, set())) < _DUP_AJAC:
                continue
            # survivor = higher authority, then newer
            ta, tb = meta.get(ai, (2, None)), meta.get(bj, (2, None))
            keep, drop = (ai, bj) if (ta[0], ta[1] or 0) >= (tb[0], tb[1] or 0) else (bj, ai)
            pairs.append((keep, drop))
            superseded.add(drop)
    return pairs


async def dedupe() -> dict:
    """Find + merge near-duplicates. Returns counts."""
    pairs = await find_duplicates()
    for survivor, dup in pairs:
        await set_node_status(dup, "superseded", superseded_by=survivor)
    logger.info(f"dedupe: merged {len(pairs)} duplicate nodes")
    return {"merged": len(pairs), "pairs": pairs}
