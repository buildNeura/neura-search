"""
Optional rerank stage (read-path quality): a cross-encoder scores (query, candidate) together,
which ranks far better than comparing separate embeddings. It is the precision pass over hybrid
retrieval's recall-oriented RRF order.

Providers: Qwen3-Reranker on DeepInfra (the default with DEEPINFRA_API_KEY), a text-embeddings-inference server (RERANK_URL,
recommended; on by default when set, since it costs nothing per call), or hosted Voyage
rerank-2.5 when only VOYAGE_API_KEY is set (off by default).

Gates (cost + latency): sb_settings('reranker').enabled is the admin switch; a hard timeout and
FAIL-OPEN, so any error or timeout returns the RRF order untouched and retrieval is never slower
than the timeout. Candidates are node ids already permission-filtered by hybrid.search.
"""
from __future__ import annotations

import asyncio
import hashlib
import time
from collections import OrderedDict

from loguru import logger

from config import get_settings
from database import get_knowledge_pool
import billing as billing_mod

settings = get_settings()

_MAX_TOP_N = 20         # never send more candidates than this (cost + latency bound)
_TIMEOUT_S = 2.0        # hard cap; on expiry the caller keeps the RRF order (fail-open)

_DEFAULTS = {"enabled": bool(settings.rerank_url), "model": "rerank-2.5", "top_n": 20}


def available() -> bool:
    return bool(settings.rerank_url or settings.voyage_api_key)

# Rerank result cache (cost audit 2026-07-25 §9.2/§9.3: at 1B searches/mo an uncached rerank is
# a $100k+/mo API line or a 15-30 GPU fleet self-hosted; queries repeat heavily, and for the SAME
# query + SAME candidate head the cross-encoder is deterministic). Keyed on
# (query, head ids, model) so any retrieval change naturally misses. In-process, TTL-bounded.
_CACHE: "OrderedDict[str, tuple[float, list[str]]]" = OrderedDict()
_CACHE_TTL_S = 300.0
_CACHE_MAX = 2048


def _cache_key(query: str, head: list[str], model: str) -> str:
    raw = (query or "").strip().lower() + "|" + ",".join(head) + "|" + model
    return hashlib.md5(raw.encode("utf-8")).hexdigest()


async def _cfg() -> dict:
    try:
        return {**_DEFAULTS, **(await billing_mod.get_setting("reranker", {}) or {})}
    except Exception:
        return dict(_DEFAULTS)


async def enabled() -> bool:
    return bool((await _cfg()).get("enabled"))


_http = None


async def _scored_order(query: str, docs: list[str], model: str) -> list[int]:
    """Indexes of `docs`, most relevant first."""
    global _http
    if settings.rerank_url:
        import httpx
        if _http is None:
            headers = {"Authorization": f"Bearer {settings.rerank_api_key}"} if settings.rerank_api_key else {}
            _http = httpx.AsyncClient(base_url=settings.rerank_url.rstrip("/"), headers=headers,
                                      timeout=httpx.Timeout(_TIMEOUT_S, connect=2.0))
        if (settings.rerank_format or "tei").lower() == "cohere":
            # Cohere-style: {model, query, documents} → {results: [{index, relevance_score}]}
            r = await _http.post("/rerank", json={"model": settings.rerank_model, "query": query,
                                                  "documents": docs, "top_n": len(docs)})
            r.raise_for_status()
            rows = [{"index": x.get("index"), "score": x.get("relevance_score", 0.0)}
                    for x in (r.json().get("results") or []) if isinstance(x, dict)]
        elif (settings.rerank_format or "").lower() == "deepinfra":
            # DeepInfra's inference API: POST /{model} {queries, documents} → {scores: [...]}, in document order
            r = await _http.post("/" + (settings.rerank_model or "").lstrip("/"),
                                 json={"queries": [query], "documents": docs})
            r.raise_for_status()
            rows = [{"index": i, "score": s} for i, s in enumerate(r.json().get("scores") or [])]
        else:
            # text-embeddings-inference: {query, texts} → [{index, score}]
            r = await _http.post("/rerank", json={"query": query, "texts": docs, "truncate": True})
            r.raise_for_status()
            rows = r.json()
        rows = sorted(rows, key=lambda x: float(x.get("score") or 0.0), reverse=True)
        return [int(x["index"]) for x in rows if isinstance(x, dict) and x.get("index") is not None]
    from clients.embeddings import _get          # hosted: same client/key as embeddings
    res = await _get().rerank(query, docs, model=model, top_k=len(docs))
    return [r.index for r in (res.results or [])]


async def rerank_texts(query: str, items: list[tuple[str, str]]) -> list[str]:
    """Cross-encode (key, text) pairs and return the keys in relevance order.

    Text-based rather than id-based, because the highest-value candidates on a cold call are NOT
    stored nodes: they are live web previews with no row to read `question` from. Scoring both
    kinds here is also what makes mixing them defensible — a stored node's retrieval rank and a
    preview's embedding cosine are different scales and must never be compared directly, but a
    cross-encoder scores every candidate against the query on ONE scale.

    Fail-open in every branch: the caller's original order is returned on disable/timeout/error."""
    keys = [k for k, _t in items]
    cfg = await _cfg()
    if len(items) < 2 or not cfg.get("enabled") or not available():
        return keys
    top_n = max(2, min(int(cfg.get("top_n") or 20), _MAX_TOP_N))
    head, tail = items[:top_n], [k for k, _t in items[top_n:]]
    model = (settings.rerank_model or "local-reranker") if settings.rerank_url else str(cfg.get("model") or "rerank-2.5")
    ck = _cache_key(query, [k for k, _t in head], model)
    hit = _CACHE.get(ck)
    if hit and (time.monotonic() - hit[0]) < _CACHE_TTL_S:
        _CACHE.move_to_end(ck)
        return list(hit[1]) + tail
    usable = [(k, t) for k, t in head if (t or "").strip()]
    if len(usable) < 2:
        return keys
    try:
        order = await asyncio.wait_for(_scored_order(query, [t for _k, t in usable], model),
                                       timeout=_TIMEOUT_S)
        reordered, seen = [], set()
        for i in order:
            if isinstance(i, int) and 0 <= i < len(usable) and usable[i][0] not in seen:
                reordered.append(usable[i][0]); seen.add(usable[i][0])
        for k, _t in usable:                     # anything the reranker omitted, in original order
            if k not in seen:
                reordered.append(k); seen.add(k)
        for k, _t in head:                       # head entries with no text keep their slots
            if k not in seen:
                reordered.append(k); seen.add(k)
        _CACHE[ck] = (time.monotonic(), list(reordered))
        _CACHE.move_to_end(ck)
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
        return reordered + tail
    except asyncio.TimeoutError:
        logger.warning(f"rerank timed out (> {_TIMEOUT_S}s), keeping prior order")
        return keys
    except Exception as e:
        logger.warning(f"rerank failed, keeping prior order: {e}")
        return keys


async def rerank(query: str, ranked: list[str], plan=None) -> list[str]:
    """Return `ranked` reordered by the cross-encoder (same set, head reranked, tail untouched).
    No-op if disabled / no key / any error — the RRF order is always a safe fallback. Works for
    ANY caller (anonymous included) — server-funded; `plan` is ignored for gating."""
    cfg = await _cfg()
    if len(ranked) < 2 or not cfg.get("enabled") or not available():
        return ranked
    top_n = max(2, min(int(cfg.get("top_n") or 20), _MAX_TOP_N))
    head, tail = ranked[:top_n], ranked[top_n:]
    try:
        pool = await get_knowledge_pool()
        rows = await pool.fetch(
            "SELECT qa_id::text AS id, question FROM sb_qa_nodes WHERE qa_id = ANY($1::uuid[])", head)
        qmap = {r["id"]: (r["question"] or "").strip() for r in rows}
    except Exception as e:
        logger.warning(f"rerank text lookup failed, keeping RRF order: {e}")
        return ranked
    if sum(1 for cid in head if qmap.get(cid)) < 2:
        return ranked
    return await rerank_texts(query, [(cid, qmap.get(cid, "")) for cid in head]) + tail
