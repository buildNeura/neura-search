"""
Qdrant client for the dense question index. Reuses the already-running Qdrant
container (QDRANT_URL/QDRANT_API_KEY). Collection bootstrap is idempotent.

Payload carries the permission + ranking fields so filtering happens inside Qdrant:
node_id, tenant_id, visibility, allowed_roles[], origin, authority_tier,
authority_score, canonical, cluster_id, status, recency_bucket.
"""
from __future__ import annotations

import asyncio
import warnings
from typing import Any, Optional
from urllib.parse import urlparse

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qm
from loguru import logger

from config import get_settings

settings = get_settings()
_client: Optional[AsyncQdrantClient] = None

# Plain-HTTP is only acceptable when Qdrant is a same-host compose peer — over any other network
# the API key (and all tenants' vectors) would transit cleartext. Fail closed at client creation
# rather than warn: if Qdrant ever moves to its own droplet, QDRANT_URL must become https.
_PLAINTEXT_OK_HOSTS = {"qdrant", "localhost", "127.0.0.1"}


def get_client() -> AsyncQdrantClient:
    global _client
    if _client is None:
        parsed = urlparse(settings.qdrant_url)
        if parsed.scheme == "http" and parsed.hostname not in _PLAINTEXT_OK_HOSTS:
            raise RuntimeError(
                f"QDRANT_URL {settings.qdrant_url!r} sends the API key over plaintext to a "
                f"non-local host — use https:// for any Qdrant not on the compose network."
            )
        with warnings.catch_warnings():
            # The client warns "Api key is used with an insecure connection" on http:// — the
            # guard above has already proven this is the sanctioned same-host case.
            warnings.filterwarnings("ignore", message=".*insecure connection.*")
            _client = AsyncQdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key or None,
                prefer_grpc=False,
            )
    return _client


async def _must_succeed(op: str, qa_id: str, attempt, tries: int = 3) -> None:
    """Run a payload-sync/delete op with retries, raising on final failure. These ops keep the
    dense index consistent with Postgres for SECURITY state (visibility/tenant/removal) — a
    swallowed failure would leave a revoked or deleted node discoverable by its former audience,
    so the caller must see the failure instead of reporting success."""
    for i in range(tries):
        try:
            await attempt()
            return
        except Exception as e:
            if i == tries - 1:
                logger.error(f"qdrant {op} FAILED after {tries} attempts for {qa_id}: {e}")
                raise
            await asyncio.sleep(0.2 * (2 ** i))


# Phase-1 serving config (2026-07-10): int8 scalar quantization keeps a 4x-smaller copy of every
# vector in RAM for the ANN walk (~1.5% recall cost, recovered by rescoring against originals);
# originals move to mmap-on-disk so the doubled post-tiling index stops competing for RAM on the
# shared droplet. max_optimization_threads=1 caps segment-optimization (the post-backfill "yellow"
# rebuild) to one core so bulk ingest can't starve live searches of CPU.
_QUANTIZATION = qm.ScalarQuantization(
    scalar=qm.ScalarQuantizationConfig(type=qm.ScalarType.INT8, quantile=0.99, always_ram=True)
)
_OPTIMIZERS = qm.OptimizersConfigDiff(max_optimization_threads=1)


async def _apply_serving_config(client: AsyncQdrantClient, name: str) -> None:
    """Bring an existing collection up to the Phase-1 config. Only sends the fields that actually
    differ — update_collection triggers a background re-optimization, so a no-diff boot must not
    re-trigger it."""
    info = await client.get_collection(name)
    cfg = info.config
    updates: dict[str, Any] = {}
    if cfg.quantization_config is None:
        updates["quantization_config"] = _QUANTIZATION
    vec = cfg.params.vectors
    if isinstance(vec, qm.VectorParams) and not vec.on_disk:
        updates["vectors_config"] = {"": qm.VectorParamsDiff(on_disk=True)}
    if cfg.optimizer_config.max_optimization_threads != 1:
        updates["optimizers_config"] = _OPTIMIZERS
    if updates:
        await client.update_collection(collection_name=name, **updates)
        logger.info(f"Qdrant serving config applied to {name}: {sorted(updates)}")


class IndexMismatch(RuntimeError):
    """The vector index was built for a different embedding model or size: refuse to serve."""


async def ensure_collections() -> None:
    """Create sb_qa_questions (+ payload indexes) if missing. Idempotent. Raises IndexMismatch
    when an existing collection holds vectors of another size than EMBEDDING_DIM."""
    client = get_client()
    existing = {c.name for c in (await client.get_collections()).collections}

    for name in (settings.qa_collection, settings.chunk_collection):
        if name in existing:
            vec = (await client.get_collection(name)).config.params.vectors
            size = getattr(vec, "size", None)
            if size is not None and int(size) != int(settings.embedding_dim):
                raise IndexMismatch(
                    f"the index '{name}' holds {size}-dimension vectors but EMBEDDING_DIM is "
                    f"{settings.embedding_dim}. Use the model the index was built with, or start a "
                    f"fresh index (see docs/models.md, 'Changing the embedding model').")
        if name not in existing:
            await client.create_collection(
                collection_name=name,
                vectors_config=qm.VectorParams(
                    size=settings.embedding_dim, distance=qm.Distance.COSINE,
                    on_disk=True,
                ),
                hnsw_config=qm.HnswConfigDiff(m=16, ef_construct=64),
                quantization_config=_QUANTIZATION,
                optimizers_config=_OPTIMIZERS,
            )
            logger.info(f"Qdrant collection created: {name}")
        else:
            try:
                await _apply_serving_config(client, name)
            except Exception as e:
                # Serving config is an optimization, never a boot blocker.
                logger.warning(f"Qdrant serving-config check failed for {name}: {e}")

    # Payload indexes for fast filtered search on the Q&A collection.
    for field, schema in (
        ("tenant_id", qm.PayloadSchemaType.KEYWORD),
        ("visibility", qm.PayloadSchemaType.KEYWORD),
        ("origin", qm.PayloadSchemaType.KEYWORD),
        ("status", qm.PayloadSchemaType.KEYWORD),
        ("allowed_roles", qm.PayloadSchemaType.KEYWORD),
        ("allowed_users", qm.PayloadSchemaType.KEYWORD),  # account-level sharing (string user_ids)
        ("node_id", qm.PayloadSchemaType.KEYWORD),   # for variant points + delete-by-node
        ("is_sentence", qm.PayloadSchemaType.BOOL),   # answer-sentence points (answer-content retrieval)
        ("node_kind", qm.PayloadSchemaType.KEYWORD),  # Page Partitioning (v3): kind filter + kill switch
        ("embeddable", qm.PayloadSchemaType.BOOL),    # website-embed publish flag (public search-bar)
    ):
        try:
            await client.create_payload_index(
                collection_name=settings.qa_collection,
                field_name=field,
                field_schema=schema,
            )
        except Exception as e:
            # Idempotent re-creation is expected; anything else would silently degrade filtered
            # search (filters stay CORRECT without an index — just slow), so surface it.
            if "already exists" not in str(e).lower():
                logger.warning(f"Qdrant payload index {field}: {e}")

    # Capacity canary for the always_ram quantized copy: the 512M qdrant cgroup holds roughly
    # ~200k points (int8 copy + HNSW + process). Warn early so corpus growth raises the limit
    # BEFORE it becomes an OOM-kill crash loop (dense search outage for every tenant).
    try:
        n = (await client.get_collection(settings.qa_collection)).points_count or 0
        if n > 150_000:
            logger.warning(
                f"Qdrant capacity: {n} points in {settings.qa_collection} — nearing the ~200k "
                f"headroom of the 512M container limit; raise the limit before ingesting more.")
    except Exception:
        pass


async def upsert_question(qa_id: str, vector: list[float], payload: dict[str, Any]) -> None:
    await get_client().upsert(
        collection_name=settings.qa_collection,
        points=[qm.PointStruct(id=qa_id, vector=vector, payload=payload)],
    )


async def upsert_points(points: list[tuple[str, list[float], dict[str, Any]]]) -> None:
    """Upsert several points at once (e.g. a node's main question + paraphrase variants).
    Each point's payload should carry node_id so variants resolve back to the node."""
    if not points:
        return
    await get_client().upsert(
        collection_name=settings.qa_collection,
        points=[qm.PointStruct(id=pid, vector=v, payload=p) for pid, v, p in points],
    )


async def retrieve_vectors(ids: list[str]) -> dict[str, list[float]]:
    """Fetch stored embedding vectors for a set of node ids (the main question point per node).
    Used by the Analysis Workbench to project the selection (PCA/clustering). Missing ids are skipped."""
    out: dict[str, list[float]] = {}
    if not ids:
        return out
    client = get_client()
    BATCH = 256
    for k in range(0, len(ids), BATCH):
        chunk = ids[k:k + BATCH]
        try:
            recs = await client.retrieve(collection_name=settings.qa_collection, ids=chunk, with_vectors=True)
        except Exception as e:
            logger.warning(f"qdrant retrieve_vectors failed: {e}")
            continue
        for p in recs:
            v = p.vector
            if isinstance(v, dict):          # named-vector collections → take the first
                v = next(iter(v.values()), None)
            if v is not None:
                out[str(p.id)] = list(v)
    return out


async def set_node_payload(qa_id: str, fields: dict[str, Any]) -> None:
    """Update payload fields (e.g. visibility/tenant_id on publish) across all of a node's points.
    Retries then RAISES on failure — a swallowed error here left the dense payload stale after
    set_visibility, keeping a revoked node discoverable by its former audience."""
    # NOTE: set_payload's selector kwarg is `points` (delete's is `points_selector`) — passing
    # the wrong name silently no-ops, which would leave a node's dense payload STALE after
    # set_visibility. Verified against the prod qdrant-client signature.
    await _must_succeed("set_payload", qa_id, lambda: get_client().set_payload(
        collection_name=settings.qa_collection,
        payload=fields,
        points=qm.FilterSelector(filter=qm.Filter(
            must=[qm.FieldCondition(key="node_id", match=qm.MatchValue(value=qa_id))])),
    ))


async def delete_question(qa_id: str) -> None:
    """Drop a node's question point AND any paraphrase-variant points (payload node_id==qa_id)
    so it fully leaves dense retrieval (on supersede / remove). Retries then RAISES on failure —
    callers that tolerate a stale point (bulk cleanup loops) wrap their own try/except."""
    await _must_succeed("delete", qa_id, lambda: get_client().delete(
        collection_name=settings.qa_collection,
        points_selector=qm.FilterSelector(filter=qm.Filter(
            must=[qm.FieldCondition(key="node_id", match=qm.MatchValue(value=qa_id))])),
    ))


_SENT = qm.FieldCondition(key="is_sentence", match=qm.MatchValue(value=True))


def _with_sentence(base: Optional[qm.Filter], want: bool) -> qm.Filter:
    """Clone a permission filter, restricting to (want=True) or excluding (want=False) sentence points,
    so the question channel and the answer-sentence channel share the same permission rules but never
    return each other's points."""
    base = base or qm.Filter()
    must = list(base.must or [])
    must_not = list(base.must_not or [])
    (must if want else must_not).append(_SENT)
    return qm.Filter(must=must, must_not=must_not, should=base.should, min_should=base.min_should)


async def search_questions(
    vector: list[float], query_filter: qm.Filter, top_k: int
) -> list[tuple[str, float, dict]]:
    """Return [(qa_id, score, payload)] for the nearest permitted QUESTION points (excludes the
    answer-sentence points so the question channel stays clean). ``query_filter`` is REQUIRED —
    always `qdrant_filter(viewer)`; a None filter would search every tenant's points."""
    if query_filter is None:
        raise ValueError("search_questions requires a permission filter (qdrant_filter(viewer))")
    res = await get_client().query_points(
        collection_name=settings.qa_collection,
        query=vector,
        query_filter=_with_sentence(query_filter, want=False),
        limit=top_k,
        with_payload=True,
    )
    return [(str(p.id), float(p.score), p.payload or {}) for p in res.points]


async def search_sentences(
    vector: list[float], query_filter: qm.Filter, top_k: int
) -> list[tuple[str, float, dict]]:
    """Return [(node_id, score, payload)] for the nearest permitted ANSWER-SENTENCE points. Callers
    collapse by node_id (a node has many sentence points) — answer-content / multi-facet retrieval.
    ``query_filter`` is REQUIRED — see search_questions."""
    if query_filter is None:
        raise ValueError("search_sentences requires a permission filter (qdrant_filter(viewer))")
    res = await get_client().query_points(
        collection_name=settings.qa_collection,
        query=vector,
        query_filter=_with_sentence(query_filter, want=True),
        limit=top_k,
        with_payload=True,
    )
    return [((p.payload or {}).get("node_id") or str(p.id), float(p.score), p.payload or {}) for p in res.points]


async def delete_sentences(qa_id: str) -> None:
    """Drop a node's answer-sentence points (node_id==qa_id AND is_sentence) without touching its
    question/variant points — used before re-indexing a changed answer. Retries then RAISES —
    stale sentence points are the same discoverability leak class as stale question points."""
    await _must_succeed("delete_sentences", qa_id, lambda: get_client().delete(
        collection_name=settings.qa_collection,
        points_selector=qm.FilterSelector(filter=qm.Filter(must=[
            qm.FieldCondition(key="node_id", match=qm.MatchValue(value=qa_id)), _SENT])),
    ))
