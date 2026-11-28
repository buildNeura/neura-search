"""Safe defaults: a company's knowledge is never public unless someone chose so, and the
instructions agents read never promise a field the server strips before they see it."""
from __future__ import annotations

import asyncio
import json
import re

from models import Viewer
from auth import Principal


def test_an_upload_without_a_scope_is_for_the_company_only():
    from routers import ingest
    assert ingest.IngestRequest(text="x").visibility == "company"
    p = Principal(user_id="00000000-0000-0000-0000-000000000001",
                  viewer=Viewer(tenant_id="00000000-0000-0000-0000-0000000000aa"), is_platform_admin=False)
    vis, tid, _roles, _users = asyncio.run(ingest._resolve_scope(p, None, "", [], []))
    assert (vis, tid) == ("company", "00000000-0000-0000-0000-0000000000aa")
    first = re.search(r'<select id="vis">\s*<option value="(\w+)"', open(ingest.__file__).read())
    assert first and first.group(1) == "company"


def test_agent_instructions_name_only_fields_agents_receive():
    from routers import mcp
    stripped = set(mcp._MODEL_HIDDEN_TOP) | set(mcp._MODEL_HIDDEN_RESULT)
    texts = [mcp.SERVER_INSTRUCTIONS] + [t["description"] for t in mcp.TOOLS]
    named = {f for text in texts for f in re.findall(r"`([a-z_]+)(?::[^`]*)?`", text)}
    assert not (named & stripped), f"instructions name stripped fields: {named & stripped}"
    assert "relevance score" not in mcp.SERVER_INSTRUCTIONS


def test_the_reranker_card_names_the_reranker_in_use(monkeypatch):
    """The Admin console showed the hosted default (rerank-2.5) even with the bundled reranker."""
    from routers import billing
    from retrieval import reranker

    async def no_saved(_key, default=None):
        return default
    monkeypatch.setattr(billing.billing_mod, "get_setting", no_saved)
    admin = Principal(user_id="00000000-0000-0000-0000-000000000001", viewer=Viewer(tenant_id=None),
                      is_platform_admin=True)
    monkeypatch.setattr(reranker.settings, "rerank_url", "http://your-reranker:80")
    monkeypatch.setattr(reranker.settings, "rerank_model", "")
    shown = asyncio.run(billing.get_reranker(admin))
    assert shown["model"] != "rerank-2.5" and "RERANK_URL" in shown["model"] and shown["available"]
    monkeypatch.setattr(reranker.settings, "rerank_model", "rerank-v3.5")
    assert asyncio.run(billing.get_reranker(admin))["model"] == "rerank-v3.5"
    monkeypatch.setattr(reranker.settings, "rerank_url", "")
    monkeypatch.setattr(reranker.settings, "voyage_api_key", "k")
    assert asyncio.run(billing.get_reranker(admin))["model"] == "rerank-2.5"


def test_the_default_chat_model_is_deepseek_v4_pro(monkeypatch):
    """With only a DeepInfra key, chat used to ask DeepInfra for claude-haiku-4-5, a model it does not serve."""
    import billing
    from clients import llm_provider
    s = billing.settings
    for name, value in (("llm_base_url", ""), ("sb_gen_provider", ""), ("sb_gen_model", ""),
                        ("deepinfra_api_key", "k"), ("atlascloud_api_key", ""), ("anthropic_api_key", "")):
        monkeypatch.setattr(s, name, value)
    assert billing._default_model("generation") == "deepseek-ai/DeepSeek-V4-Pro"
    assert billing._default_model("extraction") == "deepseek-ai/DeepSeek-V4-Flash"
    prov, base, key, model = llm_provider._attempts(None)[0]
    assert (prov, model) == ("deepinfra", "deepseek-ai/DeepSeek-V4-Pro") and "deepinfra" in base
    monkeypatch.setattr(s, "deepinfra_api_key", ""); monkeypatch.setattr(s, "anthropic_api_key", "a")
    assert billing._default_model("generation") == "claude-haiku-4-5"
    assert llm_provider._attempts(None)[0][3] == "claude-haiku-4-5"
    monkeypatch.setattr(s, "sb_gen_model", "deepseek-ai/DeepSeek-V4-Flash")
    assert llm_provider._attempts(None)[0][3] == "deepseek-ai/DeepSeek-V4-Flash"


def test_one_deepinfra_key_fills_in_qwen3_embedding_and_reranker():
    from config import Settings, apply_deepinfra_defaults, DEEPINFRA_OPENAI, DEEPINFRA_INFERENCE
    s = apply_deepinfra_defaults(Settings(deepinfra_api_key="k", embed_url="", rerank_url="", voyage_api_key="",
                                          embedding_model="", embedding_dim=1024, embed_truncate=False))
    assert (s.embed_url, s.embedding_model, s.embed_api_key, s.embed_truncate) == (DEEPINFRA_OPENAI, "Qwen/Qwen3-Embedding-8B", "k", True)
    assert (s.rerank_url, s.rerank_format, s.rerank_model, s.rerank_api_key) == (DEEPINFRA_INFERENCE, "deepinfra", "Qwen/Qwen3-Reranker-8B", "k")
    own = apply_deepinfra_defaults(Settings(deepinfra_api_key="k", embed_url="http://embed:80/v1", rerank_url="",
                                            embedding_model="Qwen/Qwen3-Embedding-0.6B", voyage_api_key=""))
    assert own.embed_url == "http://embed:80/v1" and not own.embed_truncate      # a server you named is kept
    none = apply_deepinfra_defaults(Settings(deepinfra_api_key="", embed_url="", rerank_url="", voyage_api_key=""))
    assert none.embed_url == "" and none.rerank_url == ""


def test_the_deepinfra_reranker_format(monkeypatch):
    import httpx
    from retrieval import reranker
    seen = {}
    def handler(request):
        seen["path"], seen["body"] = request.url.path, json.loads(request.content)
        return httpx.Response(200, json={"scores": [0.1, 0.9, 0.5]})
    monkeypatch.setattr(reranker.settings, "rerank_url", "https://api.deepinfra.com/v1/inference")
    monkeypatch.setattr(reranker.settings, "rerank_format", "deepinfra")
    monkeypatch.setattr(reranker.settings, "rerank_model", "Qwen/Qwen3-Reranker-8B")
    monkeypatch.setattr(reranker, "_http", httpx.AsyncClient(base_url="https://api.deepinfra.com/v1/inference",
                                                             transport=httpx.MockTransport(handler)))
    order = asyncio.run(reranker._scored_order("why", ["a", "b", "c"], "x"))
    assert order == [1, 2, 0]
    assert seen["path"] == "/v1/inference/Qwen/Qwen3-Reranker-8B" and seen["body"] == {"queries": ["why"], "documents": ["a", "b", "c"]}


def test_analytics_rebuilds_run_one_at_a_time(monkeypatch):
    """Two rebuilds at once deadlocked in Postgres (seen loading 113 documents in a row)."""
    from graph import analytics
    log, running = [], {"now": 0, "most": 0}
    class Conn:
        async def execute(self, sql, *a): log.append(sql.split("(")[0])
    class Acq:
        async def __aenter__(self): return Conn()
        async def __aexit__(self, *e): return False
    class Pool:
        def acquire(self): return Acq()
    async def pool(): return Pool()
    async def body():
        running["now"] += 1; running["most"] = max(running["most"], running["now"])
        await asyncio.sleep(0.01); running["now"] -= 1; return {"nodes": 1, "communities": 1}
    monkeypatch.setattr(analytics, "get_pool", pool)
    monkeypatch.setattr(analytics, "_rebuild_analytics", body)
    monkeypatch.setattr(analytics, "_local_lock", None)
    async def three(): return await asyncio.gather(*(analytics.rebuild_analytics() for _ in range(3)))
    assert len(asyncio.run(three())) == 3
    assert running["most"] == 1
    assert log == ["SELECT pg_advisory_lock", "SELECT pg_advisory_unlock"] * 3
