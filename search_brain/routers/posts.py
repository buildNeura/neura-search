"""Employee posts — the social half of the company brain.

POST /brain/posts                      — post an idea/brainstorm/article/complaint/praise
GET  /brain/posts                      — the workspace feed (chronological, scoped, zero-LLM)
GET  /brain/nodes/{qa_id}/comments     — thread on any visible node
POST /brain/nodes/{qa_id}/comments     — comment on any visible node
DELETE /brain/comments/{comment_id}    — author or workspace admin removes
POST /brain/nodes/{qa_id}/react        — up | down | insightful (one per user; null clears)

A post IS a knowledge node (metadata.post=true): it lands in the same graph, the same
5-scope visibility, the same search, and the same skills compiler — an engineer's
incident write-up becomes searchable knowledge the moment it's posted, and the
'incident-response' skill can cite it. Comments/reactions live in social_store and are
only reachable through a node the viewer can already see.
"""
from __future__ import annotations

import json
import uuid

from fastapi import APIRouter, Depends, HTTPException
from loguru import logger
from pydantic import BaseModel, Field

import social_store
from auth import Principal, require_login, require_editor
from database import get_knowledge_pool
from graph.nodes import create_node, get_node
from models import CreateNodeRequest, CreatedBy
from permissions.visibility import sql_clause

router = APIRouter(prefix="/brain", tags=["posts"])

POST_KINDS = {"idea", "brainstorm", "article", "blog", "complaint", "praise", "question", "note"}
MAX_POST = 64_000


class PostRequest(BaseModel):
    title: str = Field(min_length=3, max_length=200)
    body: str = Field(min_length=1, max_length=MAX_POST)
    kind: str = "note"                       # idea|brainstorm|article|blog|complaint|praise|question|note
    scope: str = "company"                   # company | role | account (posts are internal by default)
    allowed_roles: list[str] = []
    allowed_users: list[str] = []


def _require_workspace(principal: Principal) -> str:
    tid = principal.viewer.tenant_id
    if not tid:
        raise HTTPException(status_code=403, detail="join or create a workspace to post")
    return tid


async def create_post_node(principal: Principal, *, title: str, body: str, kind: str,
                           scope: str, allowed_roles: list[str] | None = None,
                           allowed_users: list[str] | None = None,
                           extra_meta: dict | None = None,
                           why: str = "workspace post") -> dict:
    """Shared post/thread creation: archive the body as a SOURCE, create the PAGE ANCHOR node
    (metadata.post=true + any extra_meta), and background-tile it into paragraph nodes exactly
    like a web page. Reused by the feed (/posts) and the forum (/forum threads). Returns
    {qa_id, source_id, scope}. `scope` may be public|company|role|account.
    """
    import billing as billing_mod
    import growth_audit
    import tiling_ingest

    tenant_id = principal.viewer.tenant_id
    is_public = scope == "public"
    if not is_public and not tenant_id:
        raise HTTPException(status_code=403, detail="join or create a workspace to post")

    # Free-tier daily cap (posts create nodes). Metered PER-USER regardless of tenant — a public
    # thread from a tenant-less user must still be capped, or the public brain has an uncapped
    # spam/embedding-cost sink (a logged-in account with no workspace could loop public threads).
    premium = False
    if tenant_id:
        premium = bool((await billing_mod.tenant_quota(tenant_id)).get("premium"))
    ok, w = await billing_mod.free_ingest_allow(str(principal.user_id), premium)
    if not ok:
        raise HTTPException(status_code=429, detail=w)

    roles = [str(r)[:64] for r in (allowed_roles or [])][:32] if scope == "role" else []
    users: list[str] = []
    if scope == "account":
        for u in (allowed_users or [])[:64]:
            try:
                uuid.UUID(str(u))
            except (ValueError, AttributeError, TypeError):
                raise HTTPException(status_code=400, detail="allowed_users must be user UUIDs")
            users.append(str(u))
        if principal.user_id and str(principal.user_id) not in users:
            users.append(str(principal.user_id))

    # Node scope: public → visibility='public', tenant_id=None (world-visible, public brain);
    # everything else is tenant-scoped with the chosen sharing facet.
    vis = "public" if is_public else scope
    node_tenant = None if is_public else tenant_id
    src_tenant = None if is_public else tenant_id

    from routers.ingest import _creator
    created_by_d = None
    try:
        created_by_d = await _creator(principal)
    except Exception:
        pass
    creator = (CreatedBy(**created_by_d) if created_by_d
               else CreatedBy(user_id=str(principal.user_id)))

    source_id = None
    try:
        source_id = await growth_audit.archive_source(
            url=f"neura-post://{node_tenant or 'public'}/{uuid.uuid4().hex}", title=title,
            markdown=body, tenant_id=src_tenant, visibility=vis, source_kind="post",
            allowed_users=users or None)
    except Exception as e:
        logger.warning(f"post archive failed (continuing as single node): {e}")

    creq = CreateNodeRequest(
        question=title, answer=body, origin="company" if not is_public else "user_public",
        visibility=vis, tenant_id=node_tenant, allowed_roles=roles, allowed_users=users,
        created_by=creator, author_type="person", why_created=why,
        source_id=source_id, node_kind="page")
    filled = {"question": title, "answer": body, "context": body,
              "label": title[:80], "hover_sentence": body.split(".")[0][:200],
              "entities": [], "topic": None, "llm_completed_fields": []}
    node = await create_node(creq, filled)
    qa_id = node["qa_id"]

    meta = {"post": True, "post_kind": kind}
    if extra_meta:
        meta.update(extra_meta)
    try:
        kpool = await get_knowledge_pool()
        await kpool.execute(
            "UPDATE sb_qa_nodes SET metadata = COALESCE(metadata,'{}'::jsonb) || $2::jsonb WHERE qa_id=$1::uuid",
            qa_id, json.dumps(meta))
    except Exception as e:
        logger.warning(f"post metadata store failed for {qa_id}: {e}")

    if source_id:
        import asyncio
        cb = created_by_d if isinstance(created_by_d, dict) else None
        asyncio.create_task(tiling_ingest.maybe_tile(
            source_id, origin="company" if not is_public else "user_public",
            allowed_roles=roles, created_by=cb))

    return {"qa_id": qa_id, "source_id": source_id, "scope": scope}


@router.post("/posts")
async def create_post(req: PostRequest, principal: Principal = Depends(require_editor)) -> dict:
    _require_workspace(principal)
    kind = req.kind if req.kind in POST_KINDS else "note"
    scope = req.scope if req.scope in ("company", "role", "account") else "company"
    out = await create_post_node(
        principal, title=req.title, body=req.body, kind=kind, scope=scope,
        allowed_roles=req.allowed_roles, allowed_users=req.allowed_users,
        why=f"workspace post ({kind})")
    return {"qa_id": out["qa_id"], "kind": kind, "scope": scope,
            "note": "posted — partitioned into your brain and live in the feed"}


@router.get("/posts")
async def feed(kind: str = "", limit: int = 30, before: str = "",
               principal: Principal = Depends(require_login)) -> dict:
    """Chronological workspace feed of posts the viewer can see. Zero-LLM, one query."""
    tenant_id = _require_workspace(principal)
    limit = min(max(limit, 1), 100)
    clause, params = sql_clause(principal.viewer, next_param_idx=3)
    sql = (f"SELECT qa_id::text, question AS title, answer AS body, visibility, created_by, "
           f"metadata->>'post_kind' AS kind, created_at "
           f"FROM sb_qa_nodes WHERE tenant_id=$1::uuid AND metadata->>'post'='true' AND {clause}")
    args: list = [tenant_id, limit, *params]
    n = 3 + len(params)
    if kind and kind in POST_KINDS:
        sql += f" AND metadata->>'post_kind' = ${n}"
        args.append(kind)
        n += 1
    if before:
        sql += f" AND created_at < ${n}::timestamptz"
        args.append(before)
    sql += " ORDER BY created_at DESC LIMIT $2"
    kpool = await get_knowledge_pool()
    try:
        rows = await kpool.fetch(sql, *args)
    except Exception:
        raise HTTPException(status_code=400, detail="bad feed cursor")
    posts = []
    ids = []
    for r in rows:
        d = dict(r)
        if isinstance(d.get("created_by"), str):
            try:
                d["created_by"] = json.loads(d["created_by"])
            except Exception:
                d["created_by"] = None
        d["body"] = (d.get("body") or "")[:2000]   # feed preview; full body via get_node
        posts.append(d)
        ids.append(d["qa_id"])
    comments = await social_store.comment_counts(ids)
    reactions = await social_store.reaction_counts(ids)
    for p in posts:
        p["comments"] = comments.get(p["qa_id"], 0)
        p["reactions"] = reactions.get(p["qa_id"], {})
    return {"posts": posts, "count": len(posts)}


async def _visible_node_or_404(qa_id: str, principal: Principal) -> dict:
    node = await get_node(qa_id, principal.viewer)
    if not node:
        raise HTTPException(status_code=404, detail="node not found")
    return node


class CommentRequest(BaseModel):
    body: str = Field(min_length=1, max_length=social_store.MAX_COMMENT)


@router.get("/nodes/{qa_id}/comments")
async def get_comments(qa_id: str, principal: Principal = Depends(require_login)) -> dict:
    await _visible_node_or_404(qa_id, principal)
    return {"comments": await social_store.list_comments(qa_id)}


@router.post("/nodes/{qa_id}/comments")
async def add_comment(qa_id: str, req: CommentRequest,
                      principal: Principal = Depends(require_editor)) -> dict:
    await _visible_node_or_404(qa_id, principal)
    name = ""
    try:
        from routers.ingest import _creator
        c = await _creator(principal)
        name = (c or {}).get("name") or ""
    except Exception:
        pass
    try:
        return await social_store.add_comment(
            qa_id, principal.viewer.tenant_id, str(principal.user_id), name, req.body)
    except ValueError as e:
        raise HTTPException(status_code=429, detail=str(e))


@router.delete("/comments/{comment_id}")
async def delete_comment(comment_id: str,
                         principal: Principal = Depends(require_login)) -> dict:
    is_admin = "admin" in (principal.viewer.roles or [])
    ok = await social_store.remove_comment(
        comment_id, str(principal.user_id), principal.viewer.tenant_id,
        is_admin=is_admin, is_platform_admin=bool(principal.is_platform_admin))
    if not ok:
        raise HTTPException(status_code=404, detail="comment not found (only the author or an admin can remove)")
    return {"removed": comment_id}


class ReactRequest(BaseModel):
    kind: str | None = None   # up | down | insightful | null = clear


@router.post("/nodes/{qa_id}/react")
async def react(qa_id: str, req: ReactRequest,
                principal: Principal = Depends(require_login)) -> dict:
    if req.kind is not None and req.kind not in social_store.REACTIONS:
        raise HTTPException(status_code=400, detail="kind must be up | down | insightful | null")
    # Flood guard (2026-07-17 audit residual): each call is an upsert + GROUP BY recount, and the
    # score feeds retrieval ranking — without a cap one account can compute-DoS the endpoint or
    # brute-walk vote timings. Self-votes are already blocked below; this bounds sheer volume.
    import billing as billing_mod
    if not await billing_mod.rate_allow(f"react:{principal.user_id}", per_minute=20, per_day=500):
        raise HTTPException(status_code=429, detail="too many reactions — slow down")
    node = await _visible_node_or_404(qa_id, principal)
    # Block self-voting — an author must not react to their own post/answer/comment. Without
    # this, one account inflates its own ranking (the forum sorts by reaction score, which
    # feeds retrieval), a Sybil/self-promotion vector on the shared public + company surfaces.
    cb = node.get("created_by")
    if isinstance(cb, str):
        try: cb = json.loads(cb)
        except Exception: cb = {}
    if str((cb or {}).get("user_id") or "") == str(principal.user_id):
        raise HTTPException(status_code=403, detail="you cannot react to your own content")
    counts = await social_store.react(qa_id, str(principal.user_id), req.kind)
    return {"qa_id": qa_id, "reactions": counts}
