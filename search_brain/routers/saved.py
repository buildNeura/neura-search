"""
Saved searches / alerts (NH8).

A logged-in user follows a query; /updates re-runs each saved query (permission-scoped) and
returns nodes that newly matched since they last checked, then advances last_checked_at — a
poll-based alert (no push infra needed). Saved searches live on the shared DB (user-scoped).
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from database import get_pool, get_knowledge_pool
from auth import require_login, Principal
from retrieval import hybrid, confidence

router = APIRouter(prefix="/brain", tags=["saved"])


class SavedSearchRequest(BaseModel):
    query: str


@router.post("/saved_searches")
async def create_saved(req: SavedSearchRequest, principal: Principal = Depends(require_login)) -> dict:
    if not (req.query or "").strip():
        raise HTTPException(status_code=400, detail="query required")
    pool = await get_pool()
    sid = await pool.fetchval(
        "INSERT INTO sb_saved_searches (user_id, tenant_id, query) VALUES ($1,$2::uuid,$3) RETURNING saved_id",
        principal.user_id, (principal.viewer.tenant_id or None), req.query.strip())
    return {"ok": True, "saved_id": str(sid)}


@router.get("/saved_searches")
async def list_saved(principal: Principal = Depends(require_login)) -> dict:
    pool = await get_pool()
    rows = await pool.fetch(
        "SELECT saved_id::text, query, created_at, last_checked_at FROM sb_saved_searches "
        "WHERE user_id=$1 ORDER BY created_at DESC", principal.user_id)
    return {"saved": [dict(r) for r in rows]}


@router.delete("/saved_searches/{saved_id}")
async def delete_saved(saved_id: str, principal: Principal = Depends(require_login)) -> dict:
    pool = await get_pool()
    res = await pool.execute(
        "DELETE FROM sb_saved_searches WHERE saved_id=$1::uuid AND user_id=$2", saved_id, principal.user_id)
    if not res.endswith("1"):
        raise HTTPException(status_code=404, detail="Saved search not found.")
    return {"ok": True}


@router.get("/saved_searches/updates")
async def updates(principal: Principal = Depends(require_login)) -> dict:
    """For each saved search, return nodes that matched AND were created since the last check; advance the cursor."""
    pool = await get_pool()
    kpool = await get_knowledge_pool()
    saved = await pool.fetch(
        "SELECT saved_id::text, query, last_checked_at FROM sb_saved_searches WHERE user_id=$1",
        principal.user_id)
    out = []
    for s in saved:
        res = await hybrid.search(s["query"], principal.viewer, 10)
        matched, _conf, _top = confidence.assess(res["ranked"], res["dense"])
        new_nodes = []
        if matched and res["ranked"]:
            rows = await kpool.fetch(
                "SELECT qa_id::text, label, topic, created_at FROM sb_qa_nodes "
                "WHERE qa_id = ANY($1::uuid[]) AND status='active' AND created_at > $2 "
                "ORDER BY created_at DESC", res["ranked"], s["last_checked_at"])
            new_nodes = [dict(r) for r in rows]
        if new_nodes:
            out.append({"saved_id": s["saved_id"], "query": s["query"], "new": new_nodes})
        await pool.execute("UPDATE sb_saved_searches SET last_checked_at=NOW() WHERE saved_id=$1::uuid", s["saved_id"])
    return {"updates": out, "count": sum(len(u["new"]) for u in out)}
