"""Social layer storage — comments and reactions on knowledge nodes.

Employee posts themselves are ordinary sb_qa_nodes (metadata.post=true) so they are
instantly searchable, scopeable and skill-compilable like every other piece of knowledge;
this module adds the two genuinely NEW tables: threaded comments and one-per-user
reactions. Both are tenant-scoped and only reachable through a node the viewer can see
(the router enforces node visibility BEFORE any read/write here).
"""
from __future__ import annotations

import uuid
from typing import Optional

from database import get_knowledge_pool

_SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS sb_node_comments (
    comment_id  UUID PRIMARY KEY,
    qa_id       UUID NOT NULL,
    tenant_id   UUID,
    user_id     UUID NOT NULL,
    author_name TEXT,
    body        TEXT NOT NULL,
    status      VARCHAR(12) NOT NULL DEFAULT 'active',  -- active|removed
    created_at  TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_sb_comments_node ON sb_node_comments(qa_id, created_at DESC)
    WHERE status='active';

CREATE TABLE IF NOT EXISTS sb_node_reactions (
    qa_id      UUID NOT NULL,
    user_id    UUID NOT NULL,
    kind       VARCHAR(12) NOT NULL,   -- up | down | insightful
    created_at TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (qa_id, user_id)
);

-- Feed scan: posts are a sparse subset of nodes (mirrors migration 078 — kept here so an
-- existing knowledge-DB volume, where 078 never auto-ran, still gets the index at startup).
CREATE INDEX IF NOT EXISTS idx_sb_qa_posts ON sb_qa_nodes(tenant_id, created_at DESC)
    WHERE metadata->>'post' = 'true';
"""

MAX_COMMENT = 4000
REACTIONS = {"up", "down", "insightful"}


async def ensure_schema() -> None:
    kpool = await get_knowledge_pool()
    async with kpool.acquire() as conn:
        await conn.execute(_SCHEMA_DDL)


DAILY_COMMENT_CAP = 200   # per-user flood guard (real use never hits it)


async def _create_comment_node(parent_qa_id: str, user_id: str, author_name: str, body: str) -> str:
    """Each comment is its OWN graph node (searchable, part of the graph), scoped EXACTLY like the
    post it hangs off, linked to it by an edge. Returns the comment node's qa_id (used as comment_id
    so listing/counts/delete stay one lookup). Zero-LLM."""
    from graph.nodes import create_node
    from graph.contrib import _add_edge
    from models import CreateNodeRequest, CreatedBy

    kpool = await get_knowledge_pool()
    # Inherit the parent post's exact scope so a comment can never be more visible than the post.
    prow = await kpool.fetchrow(
        "SELECT visibility, tenant_id::text AS tenant_id, allowed_roles, allowed_users "
        "FROM sb_qa_nodes WHERE qa_id=$1::uuid", parent_qa_id)
    vis = (prow and prow["visibility"]) or "company"
    tid = prow["tenant_id"] if prow else None
    roles = list(prow["allowed_roles"]) if prow and prow["allowed_roles"] else []
    users = [str(u) for u in prow["allowed_users"]] if prow and prow["allowed_users"] else []

    label = (body.strip().split("\n", 1)[0])[:80] or "comment"
    creq = CreateNodeRequest(
        question=f"Comment: {label}", answer=body[:MAX_COMMENT], origin="company",
        visibility=vis, tenant_id=tid, allowed_roles=roles, allowed_users=users,
        created_by=CreatedBy(user_id=user_id, name=author_name or None),
        author_type="person", why_created="comment on a workspace node")
    filled = {"question": f"Comment: {label}", "answer": body[:MAX_COMMENT], "context": body[:MAX_COMMENT],
              "label": label, "hover_sentence": label, "entities": [], "topic": None,
              "llm_completed_fields": []}
    node = await create_node(creq, filled)
    cqa = node["qa_id"]
    try:
        await kpool.execute(
            "UPDATE sb_qa_nodes SET metadata = COALESCE(metadata,'{}'::jsonb) || $2::jsonb WHERE qa_id=$1::uuid",
            cqa, json.dumps({"comment": True, "parent_qa_id": parent_qa_id}))
    except Exception:
        pass
    try:   # link comment → post (parent) so the thread is traversable in the graph
        await _add_edge(parent_qa_id, cqa, "related", 0.9)
    except Exception:
        pass
    return cqa


async def add_comment(qa_id: str, tenant_id: Optional[str], user_id: str,
                      author_name: str, body: str) -> dict:
    kpool = await get_knowledge_pool()
    async with kpool.acquire() as conn:
        today = await conn.fetchval(
            "SELECT COUNT(*) FROM sb_node_comments WHERE user_id=$1::uuid "
            "AND created_at > NOW() - INTERVAL '24 hours'", user_id)
        if int(today or 0) >= DAILY_COMMENT_CAP:
            raise ValueError("daily comment limit reached")
    # Create the comment as a real graph node; use its qa_id as the comment_id so the relational
    # index (listing/counts/delete) and the graph node are the SAME identity.
    cid = await _create_comment_node(qa_id, user_id, author_name, body)
    async with kpool.acquire() as conn:
        await conn.execute(
            """INSERT INTO sb_node_comments (comment_id, qa_id, tenant_id, user_id, author_name, body)
               VALUES ($1::uuid,$2::uuid,$3::uuid,$4::uuid,$5,$6)""",
            cid, qa_id, tenant_id, user_id, (author_name or "")[:120], body[:MAX_COMMENT])
    return {"comment_id": cid, "qa_id": qa_id}


async def list_comments(qa_id: str, limit: int = 100) -> list[dict]:
    kpool = await get_knowledge_pool()
    async with kpool.acquire() as conn:
        rows = await conn.fetch(
            """SELECT comment_id::text, user_id::text, author_name, body, created_at
               FROM sb_node_comments WHERE qa_id=$1::uuid AND status='active'
               ORDER BY created_at ASC LIMIT $2""", qa_id, min(max(limit, 1), 200))
    return [dict(r) for r in rows]


async def remove_comment(comment_id: str, user_id: str, tenant_id: Optional[str], *,
                         is_admin: bool, is_platform_admin: bool = False) -> bool:
    """Author or workspace admin removes; soft-delete. The workspace-admin path is scoped to
    the admin's OWN tenant — admin of tenant A must never delete tenant B's comments."""
    kpool = await get_knowledge_pool()
    async with kpool.acquire() as conn:
        if is_platform_admin:
            tag = await conn.execute(
                "UPDATE sb_node_comments SET status='removed' WHERE comment_id=$1::uuid",
                comment_id)
        elif is_admin and tenant_id:
            tag = await conn.execute(
                "UPDATE sb_node_comments SET status='removed' "
                "WHERE comment_id=$1::uuid AND (tenant_id=$2::uuid OR user_id=$3::uuid)",
                comment_id, tenant_id, user_id)
        else:
            tag = await conn.execute(
                "UPDATE sb_node_comments SET status='removed' "
                "WHERE comment_id=$1::uuid AND user_id=$2::uuid", comment_id, user_id)
    removed = tag.endswith("1")
    if removed:
        # comment_id IS the comment node's qa_id — retire the graph node too so it leaves search.
        try:
            from graph.nodes import set_node_status
            await set_node_status(comment_id, "removed")
        except Exception:
            pass
    return removed


async def comment_counts(qa_ids: list[str]) -> dict[str, int]:
    if not qa_ids:
        return {}
    kpool = await get_knowledge_pool()
    async with kpool.acquire() as conn:
        rows = await conn.fetch(
            """SELECT qa_id::text AS id, COUNT(*) AS n FROM sb_node_comments
               WHERE qa_id = ANY($1::uuid[]) AND status='active' GROUP BY qa_id""", qa_ids)
    return {r["id"]: int(r["n"]) for r in rows}


async def react(qa_id: str, user_id: str, kind: Optional[str]) -> dict:
    """Upsert one reaction per (node, user); kind=None clears it."""
    kpool = await get_knowledge_pool()
    async with kpool.acquire() as conn:
        if kind is None:
            await conn.execute(
                "DELETE FROM sb_node_reactions WHERE qa_id=$1::uuid AND user_id=$2::uuid",
                qa_id, user_id)
        else:
            await conn.execute(
                """INSERT INTO sb_node_reactions (qa_id, user_id, kind) VALUES ($1::uuid,$2::uuid,$3)
                   ON CONFLICT (qa_id, user_id) DO UPDATE SET kind=EXCLUDED.kind, created_at=NOW()""",
                qa_id, user_id, kind)
        rows = await conn.fetch(
            "SELECT kind, COUNT(*) AS n FROM sb_node_reactions WHERE qa_id=$1::uuid GROUP BY kind",
            qa_id)
    return {r["kind"]: int(r["n"]) for r in rows}


async def reaction_counts(qa_ids: list[str]) -> dict[str, dict]:
    if not qa_ids:
        return {}
    kpool = await get_knowledge_pool()
    async with kpool.acquire() as conn:
        rows = await conn.fetch(
            """SELECT qa_id::text AS id, kind, COUNT(*) AS n FROM sb_node_reactions
               WHERE qa_id = ANY($1::uuid[]) GROUP BY qa_id, kind""", qa_ids)
    out: dict[str, dict] = {}
    for r in rows:
        out.setdefault(r["id"], {})[r["kind"]] = int(r["n"])
    return out
