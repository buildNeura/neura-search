"""
Brain-chat persistence (multi-turn conversations grounded in the knowledge graph).

Conversations + messages live on the SHARED DB (user/tenant identity scope), alongside
sb_events / sb_saved_searches. Schema is created lazily (CREATE TABLE IF NOT EXISTS) so no
migration step is needed on deploy — mirrors retrieval.sentence_index.ensure_schema().
"""
from __future__ import annotations

import json
from typing import Any, Optional

from loguru import logger

from database import get_pool   # shared identity/billing DB

_ready = False

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sb_chat_conversations (
    conversation_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         TEXT,
    tenant_id       UUID,
    title           TEXT,
    scope_node_ids  TEXT[] DEFAULT '{}',
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    updated_at      TIMESTAMPTZ DEFAULT NOW()
);
CREATE TABLE IF NOT EXISTS sb_chat_messages (
    message_id      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id UUID REFERENCES sb_chat_conversations(conversation_id) ON DELETE CASCADE,
    role            TEXT,                 -- user | assistant
    content         TEXT,
    citations       JSONB,                -- [{n,qa_id,label,source_link}]
    tokens          INT DEFAULT 0,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS sb_chat_msg_conv ON sb_chat_messages(conversation_id, created_at);
CREATE INDEX IF NOT EXISTS sb_chat_conv_user ON sb_chat_conversations(user_id, updated_at DESC);
"""


async def ensure_schema() -> None:
    global _ready
    if _ready:
        return
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(_SCHEMA)
    _ready = True


async def create_conversation(user_id: str, tenant_id: Optional[str], scope_ids: list[str],
                              title: str) -> str:
    await ensure_schema()
    pool = await get_pool()
    cid = await pool.fetchval(
        "INSERT INTO sb_chat_conversations (user_id, tenant_id, title, scope_node_ids) "
        "VALUES ($1,$2::uuid,$3,$4) RETURNING conversation_id",
        user_id, (tenant_id or None), (title or "New chat")[:120], scope_ids or [])
    return str(cid)


async def owns(conversation_id: str, user_id: str) -> bool:
    await ensure_schema()
    pool = await get_pool()
    row = await pool.fetchrow(
        "SELECT 1 FROM sb_chat_conversations WHERE conversation_id=$1::uuid AND user_id=$2",
        conversation_id, user_id)
    return row is not None


async def add_message(conversation_id: str, role: str, content: str,
                      citations: Optional[list] = None, tokens: int = 0) -> None:
    await ensure_schema()
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO sb_chat_messages (conversation_id, role, content, citations, tokens) "
            "VALUES ($1::uuid,$2,$3,$4::jsonb,$5)",
            conversation_id, role, content, json.dumps(citations or []), int(tokens or 0))
        await conn.execute(
            "UPDATE sb_chat_conversations SET updated_at=NOW() WHERE conversation_id=$1::uuid",
            conversation_id)


async def get_history(conversation_id: str, limit: int = 8) -> list[dict[str, Any]]:
    """Last `limit` messages (chronological) for prompting the LLM."""
    await ensure_schema()
    pool = await get_pool()
    rows = await pool.fetch(
        "SELECT role, content FROM sb_chat_messages WHERE conversation_id=$1::uuid "
        "ORDER BY created_at DESC LIMIT $2", conversation_id, limit)
    return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]


async def list_conversations(user_id: str, limit: int = 50) -> list[dict[str, Any]]:
    await ensure_schema()
    pool = await get_pool()
    rows = await pool.fetch(
        "SELECT conversation_id::text, title, updated_at FROM sb_chat_conversations "
        "WHERE user_id=$1 ORDER BY updated_at DESC LIMIT $2", user_id, limit)
    return [dict(r) for r in rows]


async def get_messages(conversation_id: str) -> list[dict[str, Any]]:
    await ensure_schema()
    pool = await get_pool()
    rows = await pool.fetch(
        "SELECT role, content, citations, created_at FROM sb_chat_messages "
        "WHERE conversation_id=$1::uuid ORDER BY created_at", conversation_id)
    out = []
    for r in rows:
        d = dict(r)
        c = d.get("citations")
        d["citations"] = json.loads(c) if isinstance(c, str) else (c or [])
        out.append(d)
    return out


async def delete_conversation(conversation_id: str, user_id: str) -> bool:
    await ensure_schema()
    pool = await get_pool()
    res = await pool.execute(
        "DELETE FROM sb_chat_conversations WHERE conversation_id=$1::uuid AND user_id=$2",
        conversation_id, user_id)
    return res.endswith("1") or res.split()[-1] != "0"
