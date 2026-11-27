"""
Saved Workbenches + Collections sync endpoints (paid feature).

The viewer auto-saves the open workbench's descriptor (debounced) and syncs the
collections store write-through; on sign-in it pulls both back, so paid research
state survives sign-out and follows the user across devices. All endpoints are
login-required AND paid-gated (same 402 pattern as the analyze LLM endpoints) —
the free tier keeps its localStorage-only behavior.
"""
from __future__ import annotations

import json
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

import billing as billing_mod
import workbench_store
from auth import Principal, require_login

router = APIRouter(prefix="/brain", tags=["workbench"])


async def _paid(principal: Principal) -> None:
    plan = await billing_mod.resolve_llm_access(principal.user_id, principal.viewer.tenant_id)
    if plan is None:
        raise HTTPException(status_code=402,
                            detail="Saving workbenches needs the AI model, which an admin of this install "
                                   "connects (see docs/models.md).")


class SaveWorkbenchRequest(BaseModel):
    workbench_id: Optional[str] = None
    name: Optional[str] = None
    descriptor: dict[str, Any]


class RenameRequest(BaseModel):
    name: str


class CollectionsPut(BaseModel):
    store: dict[str, Any]
    base_rev: int = 0


@router.post("/workbench/save")
async def workbench_save(req: SaveWorkbenchRequest,
                         principal: Principal = Depends(require_login)) -> dict:
    await _paid(principal)
    if len(json.dumps(req.descriptor)) > workbench_store.MAX_DESCRIPTOR_BYTES:
        raise HTTPException(status_code=413,
                            detail="Workbench too large to save — trim derived columns.")
    row = await workbench_store.upsert_workbench(
        principal.user_id, principal.viewer.tenant_id,
        req.workbench_id, (req.name or "").strip() or None, req.descriptor)
    return {"workbench_id": row["workbench_id"], "name": row["name"],
            "updated_at": str(row["updated_at"])}


@router.get("/workbench/list")
async def workbench_list(principal: Principal = Depends(require_login)) -> dict:
    await _paid(principal)
    items = await workbench_store.list_workbenches(principal.user_id)
    for it in items:
        it["updated_at"] = str(it["updated_at"])
    return {"items": items}


@router.get("/workbench/{workbench_id}")
async def workbench_get(workbench_id: str,
                        principal: Principal = Depends(require_login)) -> dict:
    await _paid(principal)
    row = await workbench_store.get_workbench(workbench_id, principal.user_id)
    if not row:
        raise HTTPException(status_code=404, detail="Workbench not found.")
    row["updated_at"] = str(row["updated_at"])
    return row


@router.post("/workbench/{workbench_id}/rename")
async def workbench_rename(workbench_id: str, req: RenameRequest,
                           principal: Principal = Depends(require_login)) -> dict:
    await _paid(principal)
    ok = await workbench_store.rename_workbench(workbench_id, principal.user_id, req.name)
    if not ok:
        raise HTTPException(status_code=404, detail="Workbench not found.")
    return {"ok": True}


@router.delete("/workbench/{workbench_id}")
async def workbench_delete(workbench_id: str,
                           principal: Principal = Depends(require_login)) -> dict:
    await _paid(principal)
    ok = await workbench_store.delete_workbench(workbench_id, principal.user_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Workbench not found.")
    return {"ok": True}


@router.get("/collections")
async def collections_get(principal: Principal = Depends(require_login)) -> dict:
    await _paid(principal)
    return await workbench_store.get_collections(principal.user_id)


@router.put("/collections")
async def collections_put(req: CollectionsPut,
                          principal: Principal = Depends(require_login)) -> dict:
    await _paid(principal)
    if len(json.dumps(req.store)) > workbench_store.MAX_COLLECTIONS_BYTES:
        raise HTTPException(status_code=413, detail="Collections store too large to sync.")
    res = await workbench_store.put_collections(
        principal.user_id, principal.viewer.tenant_id, req.store, req.base_rev)
    if res.get("conflict"):
        raise HTTPException(status_code=409, detail={"rev": res["rev"], "store": res["store"]})
    return {"rev": res["rev"]}
