"""
Precomputed answer-sentence vectors (answer-highlight step 2).

At ingest (and on node edits) we split each answer into sentences, embed them once with
the same Voyage 'document' embedder, and store the vectors in `sb_qa_sentences`. At search
time the highlighter fetches a matched node's sentence vectors and cosines them against the
already-computed query vector — so the free-tier featured-snippet needs ZERO per-query embeds
(step 1 re-embedded every answer's sentences on each search). Falls back transparently to the
step-1 query-time embed when a node hasn't been indexed yet.

No pgvector dependency: vectors are stored as REAL[] and cosine is done in Python over a
node's handful of sentences (cheap). Best-effort throughout — a missing index never breaks
search, it just triggers the query-time fallback.
"""
from __future__ import annotations

import uuid

from loguru import logger

from database import get_knowledge_pool as get_pool
from retrieval.highlight import split_sentences, strip_para_tags

# Cap on answer-sentence points pushed to Qdrant per node (the PG sidecar still stores all sentences
# for highlighting). Bounds index growth for pathologically long RAW pages; covers multi-facet recall.
_MAX_QDRANT_SENTENCES = 80


async def _push_sentence_points(qa_id: str, sentences: list[str], vecs: list, payload: dict) -> None:
    """Upsert a node's answer sentences as Qdrant points (is_sentence=True, node_id=qa_id) so the node
    is retrievable by its ANSWER body, not just its question. Replaces any prior sentence points."""
    from clients import qdrant_client
    await qdrant_client.delete_sentences(qa_id)
    n = min(len(sentences), len(vecs), _MAX_QDRANT_SENTENCES)
    pts = []
    for i in range(n):
        pid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{qa_id}:s{i}"))
        pts.append((pid, list(vecs[i]), {**payload, "node_id": qa_id, "is_sentence": True}))
    if pts:
        await qdrant_client.upsert_points(pts)

# Reuse step-1's sentence splitter so index-time and any fallback split identically.

_DDL = """
CREATE TABLE IF NOT EXISTS sb_qa_sentences (
    qa_id      UUID NOT NULL REFERENCES sb_qa_nodes(qa_id) ON DELETE CASCADE,
    ordinal    INT  NOT NULL,
    text       TEXT NOT NULL,
    vector     REAL[] NOT NULL,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (qa_id, ordinal)
);
CREATE INDEX IF NOT EXISTS idx_sb_qa_sentences_qa ON sb_qa_sentences(qa_id);
"""


async def ensure_schema() -> None:
    """Idempotently create sb_qa_sentences (covers existing prod DBs, where brain_init only
    runs on a fresh volume). Called at startup; safe to call repeatedly."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(_DDL)


async def index_node(qa_id: str, answer_text: str, payload: dict | None = None) -> int:
    """(Re)build a node's sentence vectors from its answer. Replaces any existing rows.
    Returns the number of sentences indexed. Best-effort — logs and returns 0 on failure.
    If `payload` (the node's Qdrant permission payload) is given, the sentences are ALSO upserted to
    Qdrant as answer-content retrieval points so the node is findable by its answer body."""
    # Positional tags never enter the sentence index: they'd pollute the sentence EMBEDDINGS
    # (retrieval) and leak into every display path fed from these rows.
    text = strip_para_tags((answer_text or "").strip())
    sentences = split_sentences(text)
    pool = await get_pool()
    try:
        if len(sentences) <= 1:
            # Single sentence → highlighting always returns the full text; no vectors needed.
            async with pool.acquire() as conn:
                await conn.execute("DELETE FROM sb_qa_sentences WHERE qa_id=$1::uuid", qa_id)
            if payload is not None:
                try:
                    from clients import qdrant_client
                    await qdrant_client.delete_sentences(qa_id)
                except Exception:
                    pass
            return 0
        from clients import embeddings
        vecs = await embeddings.embed_documents(sentences)
        if not vecs or len(vecs) != len(sentences):
            return 0
        rows = [(qa_id, i, s, [float(x) for x in vecs[i]]) for i, s in enumerate(sentences)]
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("DELETE FROM sb_qa_sentences WHERE qa_id=$1::uuid", qa_id)
                await conn.executemany(
                    "INSERT INTO sb_qa_sentences (qa_id, ordinal, text, vector) "
                    "VALUES ($1::uuid,$2,$3,$4)", rows)
        if payload is not None:                       # also index for answer-content dense retrieval
            try:
                await _push_sentence_points(qa_id, sentences, vecs, payload)
            except Exception as e:
                logger.warning(f"sentence_index: Qdrant sentence upsert failed for {qa_id}: {e}")
        return len(rows)
    except Exception as e:
        logger.warning(f"sentence_index.index_node failed for {qa_id}: {e}")
        return 0


async def get_sentences(qa_id: str) -> list[tuple[str, list[float]]]:
    """A node's stored (sentence_text, vector) pairs in original order. [] if not indexed."""
    pool = await get_pool()
    try:
        rows = await pool.fetch(
            "SELECT text, vector FROM sb_qa_sentences WHERE qa_id=$1::uuid ORDER BY ordinal", qa_id)
        # strip on READ too — rows indexed before the write-side strip still carry tags
        return [(strip_para_tags(r["text"]), list(r["vector"])) for r in rows]
    except Exception:
        return []


async def get_sentences_bulk(qa_ids: list[str]) -> dict[str, list[tuple[str, list[float]]]]:
    """Batched get_sentences for several nodes (viewer top-N). Missing nodes are absent."""
    if not qa_ids:
        return {}
    pool = await get_pool()
    out: dict[str, list[tuple[str, list[float]]]] = {}
    try:
        rows = await pool.fetch(
            "SELECT qa_id::text AS qa_id, text, vector FROM sb_qa_sentences "
            "WHERE qa_id = ANY($1::uuid[]) ORDER BY qa_id, ordinal", qa_ids)
        for r in rows:
            out.setdefault(r["qa_id"], []).append((strip_para_tags(r["text"]), list(r["vector"])))
    except Exception:
        pass
    return out


async def delete_node(qa_id: str) -> None:
    """Drop a node's sentence vectors (on hard delete; soft-deletes are harmless to leave)."""
    pool = await get_pool()
    try:
        await pool.execute("DELETE FROM sb_qa_sentences WHERE qa_id=$1::uuid", qa_id)
    except Exception:
        pass


async def backfill(limit: int = 1000, only_missing: bool = True) -> dict:
    """Index sentence vectors for existing active nodes (one-time backfill of the corpus).
    only_missing=True skips nodes that already have sentence rows. Returns counts."""
    pool = await get_pool()
    where_missing = (
        "AND NOT EXISTS (SELECT 1 FROM sb_qa_sentences s WHERE s.qa_id = n.qa_id)"
        if only_missing else "")
    rows = await pool.fetch(
        f"""SELECT qa_id::text AS qa_id, COALESCE(answer, context) AS text
            FROM sb_qa_nodes n
            WHERE status='active' AND COALESCE(answer, context) IS NOT NULL {where_missing}
            ORDER BY created_at LIMIT {int(limit)}""")
    indexed = sentences = 0
    for r in rows:
        n = await index_node(r["qa_id"], r["text"] or "")
        if n:
            indexed += 1
            sentences += n
    logger.info(f"sentence_index.backfill: {indexed}/{len(rows)} nodes, {sentences} sentences")
    return {"nodes_seen": len(rows), "nodes_indexed": indexed, "sentences": sentences}


async def backfill_qdrant(limit: int = 100000) -> dict:
    """One-off: push the ALREADY-COMPUTED answer-sentence vectors (in sb_qa_sentences) to Qdrant as
    answer-content retrieval points, with each node's permission payload. No re-embedding."""
    from clients import qdrant_client
    pool = await get_pool()
    nodes = await pool.fetch(
        f"""SELECT n.qa_id::text AS qa_id, n.tenant_id::text AS tenant_id, n.visibility,
                   n.allowed_roles, n.origin, n.authority_tier
            FROM sb_qa_nodes n
            WHERE n.status='active'
              AND EXISTS (SELECT 1 FROM sb_qa_sentences s WHERE s.qa_id=n.qa_id)
            ORDER BY n.created_at LIMIT {int(limit)}""")
    pushed = pts_total = 0
    for nrow in nodes:
        srows = await pool.fetch(
            "SELECT ordinal, vector FROM sb_qa_sentences WHERE qa_id=$1::uuid ORDER BY ordinal LIMIT $2",
            nrow["qa_id"], _MAX_QDRANT_SENTENCES)
        if not srows:
            continue
        payload = {"node_id": nrow["qa_id"], "tenant_id": nrow["tenant_id"],
                   "visibility": nrow["visibility"], "allowed_roles": list(nrow["allowed_roles"] or []),
                   "origin": nrow["origin"], "authority_tier": nrow["authority_tier"],
                   "status": "active", "is_sentence": True}
        try:
            await qdrant_client.delete_sentences(nrow["qa_id"])
            pts = [(str(uuid.uuid5(uuid.NAMESPACE_URL, f"{nrow['qa_id']}:s{r['ordinal']}")),
                    list(r["vector"]), payload) for r in srows]
            await qdrant_client.upsert_points(pts)
            pushed += 1
            pts_total += len(pts)
        except Exception as e:
            logger.warning(f"backfill_qdrant: {nrow['qa_id']} failed: {e}")
    logger.info(f"sentence_index.backfill_qdrant: {pushed} nodes, {pts_total} sentence points")
    return {"nodes": pushed, "points": pts_total}
