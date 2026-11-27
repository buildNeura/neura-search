"""
I3 — content-addressed embedding cache (Page Partitioning, docs/page-partitioning.md).

A paragraph's embedding is a pure function of its text, so boilerplate repeated across pages
(syndicated content, quotes, shared footers) need embed only once. Cuts the all-at-once backfill
(Phase 6) and re-scrape carry-over (Phase 3) cost.

SECURITY (charter carry-forward T11 — existence oracle): the cache is consulted / populated for
PUBLIC-visibility content ONLY. If a private/tenant paragraph could probe the cache, a cache-hit
timing difference would reveal that *someone, somewhere* embedded that exact text — a cross-tenant
existence side-channel. Private content therefore always embeds fresh and never touches the table.
"""
from __future__ import annotations

import hashlib

from loguru import logger

from clients import embeddings
from config import get_settings
from database import get_knowledge_pool


def _sha(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


async def embed_documents(texts: list[str], *, public: bool) -> list[list[float]]:
    """Embed `texts`, using the shared cache ONLY when `public` is True. Same return contract as
    clients.embeddings.embed_documents (one vector per input, order preserved). Fail-safe: any cache
    error falls back to a direct embed — the cache is an optimization, never a correctness dependency."""
    if not texts:
        return []
    if not public:
        return await embeddings.embed_documents(texts)   # T11: private content never touches the cache

    _settings = get_settings()
    dim = _settings.embedding_dim
    model = _settings.active_embedding_model
    keys = [_sha(t) for t in texts]
    hits: dict[str, list[float]] = {}
    try:
        kpool = await get_knowledge_pool()
        # Model-scoped read: a vector is only a hit for the model that produced it — without this,
        # an embedding-model swap (F3, same 1024 dims) would silently serve stale vectors forever.
        rows = await kpool.fetch(
            "SELECT text_sha256, vector FROM sb_embed_cache "
            "WHERE text_sha256 = ANY($1::char(64)[]) AND model = $2",
            list(set(keys)), model)
        for r in rows:
            v = list(r["vector"] or [])
            if len(v) == dim:                            # ignore any malformed/legacy row
                hits[r["text_sha256"]] = v
    except Exception as e:
        logger.warning(f"embed_cache read failed (falling back to direct embed): {e}")

    miss_idx = [i for i, k in enumerate(keys) if k not in hits]
    fresh: dict[str, list[float]] = {}
    if miss_idx:
        vecs = await embeddings.embed_documents([texts[i] for i in miss_idx])
        for i, v in zip(miss_idx, vecs):
            fresh[keys[i]] = v
        # Store only well-formed vectors (dim cap — a malformed vector must never poison the cache).
        # ON CONFLICT DO UPDATE (not DO NOTHING): after a model swap the old-model row for the same
        # text is lazily overwritten with the new model's vector on first re-embed.
        writable = [(k, v, model) for k, v in fresh.items() if len(v) == dim]
        if writable:
            try:
                kpool = await get_knowledge_pool()
                await kpool.executemany(
                    "INSERT INTO sb_embed_cache (text_sha256, vector, model) VALUES ($1,$2,$3) "
                    "ON CONFLICT (text_sha256) DO UPDATE SET vector=EXCLUDED.vector, "
                    "model=EXCLUDED.model, created_at=NOW()", writable)
            except Exception as e:
                logger.warning(f"embed_cache write failed (non-fatal): {e}")

    return [hits.get(k) or fresh.get(k) for k in keys]
