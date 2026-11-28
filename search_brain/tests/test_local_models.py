"""Connecting your own models: embeddings over the OpenAI embeddings API, reranking over the TEI or
the Cohere-style API (stand-in transports with the real request and response shapes)."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from clients import embeddings
from retrieval import reranker


@pytest.fixture
def remote(monkeypatch):
    s = embeddings.settings
    monkeypatch.setattr(s, "embed_url", "http://embed:80/v1")
    monkeypatch.setattr(s, "embedding_model", "Qwen/Qwen3-Embedding-0.6B")
    monkeypatch.setattr(s, "embedding_dim", 3)
    monkeypatch.setattr(s, "embed_batch", 32)
    monkeypatch.setattr(s, "embed_query_prefix", "")
    monkeypatch.setattr(s, "embed_document_prefix", "")
    monkeypatch.setattr(s, "embed_truncate", False)
    monkeypatch.setattr(s, "embed_text_suffix", "")
    monkeypatch.setattr(s, "rerank_url", "http://your-reranker:80")
    monkeypatch.setattr(s, "rerank_format", "tei")
    embeddings._QCACHE.clear()
    embeddings._dim_checked = False
    reranker._CACHE.clear()
    yield s
    embeddings._http = None
    reranker._http = None


def _openai_embeddings(seen):
    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert request.url.path == "/v1/embeddings" and body["model"] == "Qwen/Qwen3-Embedding-0.6B"
        seen.append(body["input"])
        data = [{"object": "embedding", "index": i, "embedding": [float(len(t)), 0.0, 1.0]}
                for i, t in enumerate(body["input"])]
        return httpx.Response(200, json={"object": "list", "data": list(reversed(data))})   # any order
    return httpx.MockTransport(handle)


def test_documents_go_in_batches_and_come_back_in_order(remote):
    seen = []
    embeddings._http = httpx.AsyncClient(base_url="http://embed:80/v1", transport=_openai_embeddings(seen))
    texts = [f"text {i}" * (i + 1) for i in range(70)]
    vecs = asyncio.run(embeddings.embed_documents(texts))
    assert [len(b) for b in seen] == [32, 32, 6]
    assert [v[0] for v in vecs] == [float(len(t)) for t in texts]          # order restored by index


def test_prefixes_are_applied_to_queries_and_documents(remote, monkeypatch):
    monkeypatch.setattr(remote, "embed_query_prefix", "query: ")
    monkeypatch.setattr(remote, "embed_document_prefix", "passage: ")
    seen = []
    embeddings._http = httpx.AsyncClient(base_url="http://embed:80/v1", transport=_openai_embeddings(seen))
    asyncio.run(embeddings.embed_query("refund policy"))
    asyncio.run(embeddings.embed_documents(["Returns within 45 days"]))
    assert seen == [["query: refund policy"], ["passage: Returns within 45 days"]]


def test_an_end_token_is_appended_to_every_text(remote, monkeypatch):
    monkeypatch.setattr(remote, "embed_text_suffix", "<|endoftext|>")
    seen = []
    embeddings._http = httpx.AsyncClient(base_url="http://embed:80/v1", transport=_openai_embeddings(seen))
    asyncio.run(embeddings.embed_query("refund policy"))
    asyncio.run(embeddings.embed_documents(["Returns within 45 days"]))
    assert seen == [["refund policy<|endoftext|>"], ["Returns within 45 days<|endoftext|>"]]


def test_query_cache_is_keyed_by_model(remote, monkeypatch):
    seen = []
    embeddings._http = httpx.AsyncClient(base_url="http://embed:80/v1", transport=_openai_embeddings(seen))
    asyncio.run(embeddings.embed_query("Refund policy"))
    asyncio.run(embeddings.embed_query("refund   POLICY"))
    assert len(seen) == 1                                 # second call served from the cache
    monkeypatch.setattr(remote, "embedding_model", "other-model")
    embeddings._http = httpx.AsyncClient(
        base_url="http://embed:80/v1",
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0, 0.0]}]})))
    asyncio.run(embeddings.embed_query("refund policy"))   # a different model never reuses old vectors
    assert len(seen) == 1


def test_a_wrong_vector_size_is_refused_with_a_clear_message(remote, monkeypatch):
    monkeypatch.setattr(remote, "embedding_dim", 1024)
    embeddings._http = httpx.AsyncClient(base_url="http://embed:80/v1", transport=_openai_embeddings([]))
    with pytest.raises(RuntimeError, match="EMBEDDING_DIM"):
        asyncio.run(embeddings.embed_documents(["a"]))


def test_a_matryoshka_model_can_be_cut_to_the_index_size(remote, monkeypatch):
    long = httpx.MockTransport(lambda r: httpx.Response(200, json={"data": [
        {"index": 0, "embedding": [3.0, 4.0, 0.0, 9.0, 9.0, 9.0]}]}))
    monkeypatch.setattr(remote, "embedding_dim", 3)
    embeddings._http = httpx.AsyncClient(base_url="http://embed:80/v1", transport=long)
    with pytest.raises(RuntimeError, match="EMBEDDING_DIM"):            # not without asking for it
        asyncio.run(embeddings.embed_documents(["a"]))
    embeddings._dim_checked = False
    monkeypatch.setattr(remote, "embed_truncate", True)
    [v] = asyncio.run(embeddings.embed_documents(["a"]))
    assert v == [0.6, 0.8, 0.0]                                        # first 3 numbers, length one


def test_a_wrong_shaped_reply_is_an_error(remote):
    bad = httpx.MockTransport(lambda r: httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0, 0.0]}]}))
    embeddings._http = httpx.AsyncClient(base_url="http://embed:80/v1", transport=bad)
    with pytest.raises(RuntimeError):
        asyncio.run(embeddings.embed_documents(["a", "b"]))


def test_starting_under_a_different_model_is_refused(remote, monkeypatch):
    import billing
    from clients.qdrant_client import IndexMismatch
    store = {}

    async def get_setting(key, default=None):
        return dict(store.get(key, default or {}))

    async def set_setting(key, value):
        store[key] = dict(value)
    monkeypatch.setattr(billing, "get_setting", get_setting)
    monkeypatch.setattr(billing, "set_setting", set_setting)
    asyncio.run(embeddings.check_index_model())            # first start records the model
    asyncio.run(embeddings.check_index_model())            # same model: fine
    monkeypatch.setattr(remote, "embedding_model", "intfloat/e5-large-v2")
    with pytest.raises(IndexMismatch):
        asyncio.run(embeddings.check_index_model())


async def _on():
    return {"enabled": True, "top_n": 20, "model": "x"}


def test_rerank_tei_format(remote, monkeypatch):
    monkeypatch.setattr(reranker, "_cfg", _on)

    def handle(request):
        body = json.loads(request.content)
        assert request.url.path == "/rerank" and body["query"] == "q"
        scores = {"alpha": 0.1, "beta": 0.9, "gamma": 0.5}
        return httpx.Response(200, json=[{"index": i, "score": scores[t]} for i, t in enumerate(body["texts"])])
    reranker._http = httpx.AsyncClient(base_url="http://your-reranker:80", transport=httpx.MockTransport(handle))
    assert asyncio.run(reranker.rerank_texts("q", [("a", "alpha"), ("b", "beta"), ("c", "gamma")])) == ["b", "c", "a"]


def test_rerank_cohere_format(remote, monkeypatch):
    monkeypatch.setattr(reranker, "_cfg", _on)
    monkeypatch.setattr(remote, "rerank_format", "cohere")
    monkeypatch.setattr(remote, "rerank_model", "rerank-v3.5")

    def handle(request):
        body = json.loads(request.content)
        assert body["model"] == "rerank-v3.5" and body["documents"] == ["alpha", "beta"]
        return httpx.Response(200, json={"results": [{"index": 1, "relevance_score": 0.8},
                                                     {"index": 0, "relevance_score": 0.2}]})
    reranker._http = httpx.AsyncClient(base_url="http://your-reranker:80", transport=httpx.MockTransport(handle))
    assert asyncio.run(reranker.rerank_texts("q", [("a", "alpha"), ("b", "beta")])) == ["b", "a"]


def test_rerank_fails_open(remote, monkeypatch):
    monkeypatch.setattr(reranker, "_cfg", _on)
    reranker._http = httpx.AsyncClient(base_url="http://your-reranker:80",
                                       transport=httpx.MockTransport(lambda r: httpx.Response(503)))
    assert asyncio.run(reranker.rerank_texts("q", [("a", "x"), ("b", "y")])) == ["a", "b"]
