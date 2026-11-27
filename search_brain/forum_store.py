"""Forum layer — categories/sections + thread listing/sorting, on top of the existing
primitives: a THREAD is a post (sb_qa_nodes, metadata.forum=true + forum_category slug,
partitioned like any post); an ANSWER is a comment-node (social_store); a VOTE is a reaction
(up/down). This module owns only what's genuinely new — categories and the forum-shaped
reads (hot/top/new ranking, accepted answer). Zero-LLM.

Scope: categories and threads are either PUBLIC (world-visible, part of the public brain) or
COMPANY (a workspace's private forum). Read visibility is enforced by the same
permissions.visibility clause every other node read uses.
"""
from __future__ import annotations

import json
import re
import uuid
from typing import Optional

from database import get_knowledge_pool
from models import Viewer
from permissions.visibility import sql_clause

_SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS sb_forum_categories (
    category_id  UUID PRIMARY KEY,
    scope        VARCHAR(12) NOT NULL DEFAULT 'company',
    tenant_id    UUID,
    slug         VARCHAR(64) NOT NULL,
    name         TEXT NOT NULL,
    description  TEXT,
    icon         VARCHAR(32),
    sort         INT DEFAULT 0,
    thread_count INT DEFAULT 0,
    created_by   UUID,
    created_at   TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (scope, tenant_id, slug)
);
CREATE INDEX IF NOT EXISTS idx_sb_forum_cat ON sb_forum_categories(scope, tenant_id, sort);
-- Public categories have tenant_id=NULL, and NULLs are distinct in a UNIQUE constraint — so the
-- table UNIQUE(scope,tenant_id,slug) never dedupes public slugs. This partial index does.
CREATE UNIQUE INDEX IF NOT EXISTS uq_sb_forum_public_slug ON sb_forum_categories(slug)
    WHERE tenant_id IS NULL;
CREATE INDEX IF NOT EXISTS idx_sb_qa_forum ON sb_qa_nodes((metadata->>'forum_category'), created_at DESC)
    WHERE metadata->>'forum' = 'true';
"""

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,62}[a-z0-9]$")
SORTS = ("hot", "top", "new")


class ForumError(Exception):
    def __init__(self, msg: str, status: int = 400):
        super().__init__(msg)
        self.status = status


async def ensure_schema() -> None:
    kpool = await get_knowledge_pool()
    async with kpool.acquire() as conn:
        await conn.execute(_SCHEMA_DDL)


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (name or "").lower()).strip("-")
    return s[:64] or "general"


# ---------------------------------------------------------------- categories

async def create_category(*, scope: str, tenant_id: Optional[str], name: str,
                          description: str = "", icon: str = "", slug: str = "",
                          created_by: Optional[str] = None, sort: int = 0) -> dict:
    scope = scope if scope in ("public", "company") else "company"
    if scope == "company" and not tenant_id:
        raise ForumError("a workspace is required for a company category", 403)
    name = (name or "").strip()[:120]
    if len(name) < 2:
        raise ForumError("category name is required")
    slug = (slug or _slugify(name))
    if not _SLUG_RE.match(slug):
        raise ForumError("slug must be kebab-case (3-64 chars)")
    cid = str(uuid.uuid4())
    kpool = await get_knowledge_pool()
    async with kpool.acquire() as conn:
        try:
            await conn.execute(
                """INSERT INTO sb_forum_categories
                   (category_id, scope, tenant_id, slug, name, description, icon, sort, created_by)
                   VALUES ($1::uuid,$2,$3::uuid,$4,$5,$6,$7,$8,$9::uuid)""",
                cid, scope, (None if scope == "public" else tenant_id), slug, name,
                description[:500], icon[:32], sort, created_by)
        except Exception as e:
            if "duplicate key" in str(e).lower():
                raise ForumError(f"a '{slug}' category already exists here", 409)
            raise
    return {"category_id": cid, "scope": scope, "slug": slug, "name": name}


async def list_categories(viewer: Viewer) -> list[dict]:
    """Public categories (always) + the viewer's company categories."""
    kpool = await get_knowledge_pool()
    async with kpool.acquire() as conn:
        rows = await conn.fetch(
            """SELECT category_id::text, scope, slug, name, description, icon, sort, thread_count
               FROM sb_forum_categories
               WHERE scope='public' OR (scope='company' AND tenant_id=$1::uuid)
               ORDER BY scope DESC, sort ASC, name ASC""",
            viewer.tenant_id)
    return [dict(r) for r in rows]


async def _category(slug: str, viewer: Viewer) -> Optional[dict]:
    kpool = await get_knowledge_pool()
    async with kpool.acquire() as conn:
        row = await conn.fetchrow(
            """SELECT category_id::text, scope, slug, name, description, icon
               FROM sb_forum_categories
               WHERE slug=$2 AND (scope='public' OR (scope='company' AND tenant_id=$1::uuid))
               ORDER BY scope DESC LIMIT 1""",
            viewer.tenant_id, slug)
    return dict(row) if row else None


# ---------------------------------------------------------------- threads (reads)

def _hot(score: int, answers: int, age_hours: float) -> float:
    # Reddit-ish: engagement over time-decay. +1 so brand-new zero-score threads still surface.
    return (score + answers + 1) / pow(age_hours + 2.0, 1.5)


async def list_threads(viewer: Viewer, *, category: str = "", scope: str = "",
                       sort: str = "hot", limit: int = 30) -> dict:
    """Threads the viewer can see, optionally within a category / scope, ranked hot|top|new.
    Each carries score (up−down), answer count, author, category. Visibility is enforced by
    sql_clause (the same gate every node read uses) — a caller can never widen it via params."""
    import social_store
    sort = sort if sort in SORTS else "hot"
    limit = min(max(limit, 1), 100)
    # $1 = category filter (nullable), $2 = scope filter (nullable), then sql_clause params.
    clause, params = sql_clause(viewer, next_param_idx=3)
    scope_f = scope if scope in ("public", "company") else None
    where = [
        "metadata->>'forum' = 'true'",
        "($1::text IS NULL OR metadata->>'forum_category' = $1)",
        # scope filter: 'public' → visibility='public'; 'company' → not public. Never widens the
        # visibility gate below, only narrows within it.
        "($2::text IS NULL OR ($2='public' AND visibility='public') OR ($2='company' AND visibility<>'public'))",
        clause,
    ]
    args: list = [category or None, scope_f, *params]
    sql = (f"SELECT qa_id::text, question AS title, answer AS body, visibility, created_by, "
           f"metadata->>'forum_category' AS category, metadata->>'accepted_answer_id' AS accepted, "
           f"created_at, EXTRACT(EPOCH FROM (NOW()-created_at))/3600.0 AS age_h "
           f"FROM sb_qa_nodes WHERE {' AND '.join(where)} "
           f"ORDER BY created_at DESC LIMIT 300")
    kpool = await get_knowledge_pool()
    rows = await kpool.fetch(sql, *args)
    ids = [r["qa_id"] for r in rows]
    reacts = await social_store.reaction_counts(ids)
    comments = await social_store.comment_counts(ids)
    threads = []
    for r in rows:
        d = dict(r)
        if isinstance(d.get("created_by"), str):
            try: d["created_by"] = json.loads(d["created_by"])
            except Exception: d["created_by"] = None
        rc = reacts.get(d["qa_id"], {})
        d["score"] = int(rc.get("up", 0)) - int(rc.get("down", 0))
        d["answers"] = comments.get(d["qa_id"], 0)
        d["body"] = (d.get("body") or "")[:400]
        d["hot"] = _hot(d["score"], d["answers"], float(d.pop("age_h", 0) or 0))
        threads.append(d)
    if sort == "top":
        threads.sort(key=lambda t: (t["score"], t["answers"]), reverse=True)
    elif sort == "hot":
        threads.sort(key=lambda t: t["hot"], reverse=True)
    # 'new' is already created_at DESC
    return {"threads": threads[:limit], "count": min(len(threads), limit), "sort": sort}


async def get_thread(viewer: Viewer, qa_id: str) -> dict:
    """A thread (question) + its answers (comment-nodes), answers ranked by votes with the
    accepted answer pinned first."""
    import social_store
    from graph.nodes import get_node
    node = await get_node(qa_id, viewer)
    if not node:
        raise ForumError("thread not found", 404)
    meta = node.get("metadata")          # JSONB comes back from asyncpg as a string
    if isinstance(meta, str):
        try: meta = json.loads(meta)
        except Exception: meta = {}
    meta = meta or {}
    if meta.get("forum") is not True:
        raise ForumError("thread not found", 404)
    accepted = meta.get("accepted_answer_id")
    comments = await social_store.list_comments(qa_id, limit=200)
    reacts = await social_store.reaction_counts([c["comment_id"] for c in comments])
    for c in comments:
        rc = reacts.get(c["comment_id"], {})
        c["score"] = int(rc.get("up", 0)) - int(rc.get("down", 0))
        c["accepted"] = (c["comment_id"] == accepted)
    comments.sort(key=lambda c: (c["accepted"], c["score"]), reverse=True)
    trc = (await social_store.reaction_counts([qa_id])).get(qa_id, {})
    return {
        "qa_id": qa_id, "title": node.get("question"), "body": node.get("answer"),
        "category": meta.get("forum_category"), "visibility": node.get("visibility"),
        "created_by": node.get("created_by"),
        "score": int(trc.get("up", 0)) - int(trc.get("down", 0)),
        "accepted_answer_id": accepted, "answers": comments,
    }


async def accept_answer(viewer: Viewer, qa_id: str, answer_id: str, *,
                        user_id: str, is_admin: bool, is_platform_admin: bool = False) -> dict:
    """Thread author (or an admin) marks one answer accepted. Stored on the thread's metadata;
    verified the thread is visible and the answer belongs to it. A WORKSPACE admin may only
    moderate NON-public threads in their own tenant (get_node already tenant-gates those); a
    PUBLIC thread can only be resolved by its asker or a Neura platform admin — a workspace
    admin must not moderate the shared public surface."""
    from graph.nodes import get_node
    node = await get_node(qa_id, viewer)
    if not node:
        raise ForumError("thread not found", 404)
    cb = node.get("created_by")
    if isinstance(cb, str):
        try: cb = json.loads(cb)
        except Exception: cb = {}
    owner = str((cb or {}).get("user_id") or "")
    node_is_public = node.get("visibility") == "public"
    allowed = (owner == str(user_id) or is_platform_admin
               or (is_admin and not node_is_public))
    if not allowed:
        raise ForumError("only the asker or an admin can accept an answer", 403)
    kpool = await get_knowledge_pool()
    belongs = await kpool.fetchval(
        "SELECT 1 FROM sb_node_comments WHERE comment_id=$1::uuid AND qa_id=$2::uuid AND status='active'",
        answer_id, qa_id)
    if not belongs:
        raise ForumError("that answer is not on this thread", 400)
    await kpool.execute(
        "UPDATE sb_qa_nodes SET metadata = COALESCE(metadata,'{}'::jsonb) || $2::jsonb WHERE qa_id=$1::uuid",
        qa_id, json.dumps({"accepted_answer_id": str(answer_id)}))
    return {"qa_id": qa_id, "accepted_answer_id": str(answer_id)}
