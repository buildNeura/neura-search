"""Forum routes — a Reddit/Quora-style Q&A forum with categories (sections), threads,
answers, voting and accepted answers, in two scopes: PUBLIC (world-visible, part of the
public brain) and COMPANY (a workspace's private forum).

Reuse: a thread is a post (partitioned like any post), an answer is a comment-node, a vote
is a reaction. This router adds categories + forum-shaped reads + accepted-answer.

Reads are anonymous-OK (public forum is world-readable; the visibility gate returns only
what the caller may see). Writes require login. Category creation requires admin (workspace
admin for company categories, platform admin for public ones) — a spam guard.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

import forum_store
import social_store
from auth import Principal, current_principal, require_login, require_editor
from routers.posts import create_post_node

router = APIRouter(prefix="/brain", tags=["forum"])


def _http(e: forum_store.ForumError) -> HTTPException:
    return HTTPException(status_code=e.status, detail=str(e))


# ---------------------------------------------------------------- categories

class CategoryRequest(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    scope: str = "company"            # company | public
    slug: str = ""
    description: str = ""
    icon: str = ""
    sort: int = 0


@router.get("/forum/categories")
async def list_categories(principal: Principal = Depends(current_principal)) -> dict:
    return {"categories": await forum_store.list_categories(principal.viewer)}


@router.post("/forum/categories")
async def create_category(req: CategoryRequest,
                          principal: Principal = Depends(require_editor)) -> dict:
    scope = req.scope if req.scope in ("public", "company") else "company"
    # Public categories: platform admin only. Company categories: workspace owner/admin only.
    if scope == "public" and not principal.is_platform_admin:
        raise HTTPException(status_code=403, detail="public sections are created by Neura admins")
    if scope == "company" and "admin" not in (principal.viewer.roles or []):
        raise HTTPException(status_code=403, detail="workspace admin required to create a section")
    try:
        return await forum_store.create_category(
            scope=scope, tenant_id=principal.viewer.tenant_id, name=req.name, slug=req.slug,
            description=req.description, icon=req.icon, sort=req.sort,
            created_by=str(principal.user_id))
    except forum_store.ForumError as e:
        raise _http(e)


# ---------------------------------------------------------------- threads

class ThreadRequest(BaseModel):
    category: str = Field(min_length=1, max_length=64)   # category slug
    scope: str = "company"                               # company | public
    title: str = Field(min_length=5, max_length=200)
    body: str = Field(min_length=1, max_length=64_000)


@router.get("/forum/threads")
async def list_threads(category: str = "", scope: str = "", sort: str = "hot",
                       limit: int = 30,
                       principal: Principal = Depends(current_principal)) -> dict:
    return await forum_store.list_threads(
        principal.viewer, category=category, scope=scope, sort=sort, limit=limit)


@router.post("/forum/threads")
async def create_thread(req: ThreadRequest,
                        principal: Principal = Depends(require_editor)) -> dict:
    scope = req.scope if req.scope in ("public", "company") else "company"
    # The category must exist AND its scope must match (no posting a company thread into a
    # public section or vice-versa; company categories are checked against the viewer's tenant
    # inside _category).
    cat = await forum_store._category(req.category, principal.viewer)
    if not cat or cat["scope"] != scope:
        raise HTTPException(status_code=404, detail="section not found for this scope")
    if scope == "company" and not principal.viewer.tenant_id:
        raise HTTPException(status_code=403, detail="join a workspace to post here")
    out = await create_post_node(
        principal, title=req.title, body=req.body, kind="question", scope=scope,
        extra_meta={"forum": True, "forum_category": req.category, "forum_scope": scope},
        why=f"forum thread ({req.category})")
    return {"qa_id": out["qa_id"], "category": req.category, "scope": scope}


@router.get("/forum/threads/{qa_id}")
async def get_thread(qa_id: str, principal: Principal = Depends(current_principal)) -> dict:
    try:
        return await forum_store.get_thread(principal.viewer, qa_id)
    except forum_store.ForumError as e:
        raise _http(e)


class AnswerRequest(BaseModel):
    body: str = Field(min_length=1, max_length=social_store.MAX_COMMENT)


@router.post("/forum/threads/{qa_id}/answers")
async def add_answer(qa_id: str, req: AnswerRequest,
                     principal: Principal = Depends(require_editor)) -> dict:
    # Reuse the comment-as-node path (visibility-gated by the thread node). An answer IS a
    # comment-node linked to the thread.
    from graph.nodes import get_node
    node = await get_node(qa_id, principal.viewer)
    if not node:
        raise HTTPException(status_code=404, detail="thread not found")
    name = ""
    try:
        from routers.ingest import _creator
        name = (await _creator(principal) or {}).get("name") or ""
    except Exception:
        pass
    try:
        return await social_store.add_comment(
            qa_id, principal.viewer.tenant_id, str(principal.user_id), name, req.body)
    except ValueError as e:
        raise HTTPException(status_code=429, detail=str(e))


class AcceptRequest(BaseModel):
    answer_id: str


@router.post("/forum/threads/{qa_id}/accept")
async def accept(qa_id: str, req: AcceptRequest,
                 principal: Principal = Depends(require_editor)) -> dict:
    try:
        return await forum_store.accept_answer(
            principal.viewer, qa_id, req.answer_id, user_id=str(principal.user_id),
            is_admin="admin" in (principal.viewer.roles or []),
            is_platform_admin=bool(principal.is_platform_admin))
    except forum_store.ForumError as e:
        raise _http(e)
