"""
Text embeddings for the index and for queries: any model the operator connects.

  * EMBED_URL set: any server speaking the OpenAI embeddings API (POST {EMBED_URL}/embeddings):
    the bundled text-embeddings-inference server (http://embed:80/v1), Ollama
    (http://host:11434/v1), vLLM, LM Studio, OpenAI, Azure OpenAI, Mistral, Together, DeepInfra...
    Set EMBEDDING_MODEL, EMBEDDING_DIM (the model's vector size), EMBED_API_KEY if it needs one,
    and EMBED_QUERY_PREFIX / EMBED_DOCUMENT_PREFIX for models trained with them
    (e5: "query: " / "passage: ", nomic: "search_query: " / "search_document: "), and
    EMBED_TEXT_SUFFIX for models that need an end token the server does not add (Qwen3-Embedding
    through Ollama or llama.cpp: "<|endoftext|>").
    EMBED_TRUNCATE=true keeps the first EMBEDDING_DIM numbers of a longer vector, rescaled to
    length one: only for models trained for it (Matryoshka: Qwen3-Embedding, text-embedding-3...).
  * Otherwise VOYAGE_API_KEY: hosted Voyage (voyage-4, asymmetric query/document inputs).

The model that built the index is recorded on first start; starting later with a different model
is refused (check_index_model), because vectors from two models are not comparable.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Optional

import httpx
from loguru import logger

from config import get_settings

settings = get_settings()

# In-process LRU cache for QUERY embeddings: the same query is often embedded several times per
# search (global + scoped + grow-related). Query → vector is deterministic, so caching is exact.
_QCACHE: "OrderedDict[str, list[float]]" = OrderedDict()
_QCACHE_MAX = 4096

_voyage = None
_http: Optional[httpx.AsyncClient] = None
_dim_checked = False


def provider() -> str:
    return "openai-compatible" if settings.embed_url else "voyage"


def _qkey(text: str) -> str:
    return settings.active_embedding_model + "\x1f" + " ".join((text or "").lower().split())


def _get():
    """The Voyage client (hosted provider only)."""
    global _voyage
    if _voyage is None:
        import voyageai
        _voyage = voyageai.AsyncClient(api_key=settings.voyage_api_key)
        logger.info(f"embeddings: hosted provider ({settings.active_embedding_model})")
    return _voyage


def _embed_server() -> httpx.AsyncClient:
    global _http
    if _http is None:
        headers = {"Authorization": f"Bearer {settings.embed_api_key}"} if settings.embed_api_key else {}
        _http = httpx.AsyncClient(base_url=settings.embed_url.rstrip("/"), headers=headers,
                                  timeout=httpx.Timeout(60.0, connect=5.0),
                                  limits=httpx.Limits(max_connections=16, max_keepalive_connections=8))
        logger.info(f"embeddings: {settings.embed_url} ({settings.active_embedding_model})")
    return _http


async def _remote_embed(texts: list[str], prefix: str) -> list[list[float]]:
    """POST /embeddings in batches (OpenAI request and response shape)."""
    global _dim_checked
    out: list[list[float]] = []
    step = max(1, int(settings.embed_batch or 32))
    for i in range(0, len(texts), step):
        end = settings.embed_text_suffix or ""
        batch = [prefix + (t if (t or "").strip() else " ") + end for t in texts[i:i + step]]
        body = {"input": batch, "model": settings.active_embedding_model, "encoding_format": "float"}
        r = await _embed_server().post("/embeddings", json=body)
        r.raise_for_status()
        payload = r.json()
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, list) or len(data) != len(batch):
            raise RuntimeError("the embedding server returned an unexpected shape")
        ordered = sorted(data, key=lambda row: int(row.get("index", 0)))   # servers may answer out of order
        vecs = [row["embedding"] for row in ordered]
        want = int(settings.embedding_dim)
        if settings.embed_truncate and vecs and len(vecs[0]) > want:
            vecs = [_unit(v[:want]) for v in vecs]
        if not _dim_checked:
            if len(vecs[0]) != want:
                raise RuntimeError(f"the embedding model returns {len(vecs[0])}-dimension vectors but "
                                   f"EMBEDDING_DIM is {settings.embedding_dim}; set it to {len(vecs[0])} "
                                   f"on a fresh index (see docs/models.md)")
            _dim_checked = True
        out.extend(vecs)
    return out


def _unit(v: list[float]) -> list[float]:
    """The vector rescaled to length one, so a shortened vector still compares by cosine."""
    norm = sum(x * x for x in v) ** 0.5 or 1.0
    return [x / norm for x in v]


async def embed_documents(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    if settings.embed_url:
        return await _remote_embed(texts, settings.embed_document_prefix)
    res = await _get().embed(texts, model=settings.active_embedding_model, input_type="document")
    return res.embeddings


async def embed_query(text: str) -> list[float]:
    """Embed a query, from the bounded LRU cache when the same query was seen before."""
    key = _qkey(text)
    cached = _QCACHE.get(key)
    if cached is not None:
        _QCACHE.move_to_end(key)
        return cached
    if settings.embed_url:
        vec = (await _remote_embed([text], settings.embed_query_prefix))[0]
    else:
        res = await _get().embed([text], model=settings.active_embedding_model, input_type="query")
        vec = res.embeddings[0]
    _QCACHE[key] = vec
    _QCACHE.move_to_end(key)
    if len(_QCACHE) > _QCACHE_MAX:
        _QCACHE.popitem(last=False)
    return vec


async def check_index_model() -> None:
    """Record the embedding model on first start; refuse to start under a different one."""
    from billing import get_setting, set_setting
    from clients.qdrant_client import IndexMismatch
    current = f"{settings.active_embedding_model} ({settings.embedding_dim} dimensions)"
    recorded = (await get_setting("embedding_index", {})).get("model")
    if not recorded:
        await set_setting("embedding_index", {"model": current})
        return
    if recorded != current:
        raise IndexMismatch(
            f"this index was built with {recorded}, but the service is configured for {current}. "
            f"Vectors from two models cannot be compared. Use the original model, or start a fresh "
            f"index (see docs/models.md, 'Changing the embedding model').")
