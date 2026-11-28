"""Safe defaults: a company's knowledge is never public unless someone chose so, and the
instructions agents read never promise a field the server strips before they see it."""
from __future__ import annotations

import asyncio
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
    monkeypatch.setattr(reranker.settings, "rerank_url", "http://rerank:80")
    monkeypatch.setattr(reranker.settings, "rerank_model", "")
    shown = asyncio.run(billing.get_reranker(admin))
    assert shown["model"] != "rerank-2.5" and "RERANK_URL" in shown["model"] and shown["available"]
    monkeypatch.setattr(reranker.settings, "rerank_model", "rerank-v3.5")
    assert asyncio.run(billing.get_reranker(admin))["model"] == "rerank-v3.5"
    monkeypatch.setattr(reranker.settings, "rerank_url", "")
    monkeypatch.setattr(reranker.settings, "voyage_api_key", "k")
    assert asyncio.run(billing.get_reranker(admin))["model"] == "rerank-2.5"
