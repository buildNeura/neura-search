"""Skills routes (workspace, session-auth) — the executable-procedure layer of the company brain.

POST /brain/skills/compile  — start an async compile (LLM, paid, off the hot path)
GET  /brain/skills          — list the workspace's skills (zero-LLM)
GET  /brain/skills/{name}   — the full SKILL artifact + read-time freshness probe (zero-LLM)

Agent-facing twins live in routers/dev_api.py (/brain/v1/skills*) and routers/mcp.py
(list_skills / get_skill / compile_skill tools).
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

import skills as skills_mod
from auth import Principal, require_login, require_editor

router = APIRouter(prefix="/brain", tags=["skills"])


class CompileRequest(BaseModel):
    name: str = Field(max_length=64)             # kebab-case process id ('handle-refund')
    process_query: str = Field(max_length=500)   # what to mine ("how do refunds get handled?")
    visibility: str = "company"                  # company | role | account (never public)
    allowed_roles: list[str] = []
    allowed_users: list[str] = []


def _http(e: skills_mod.SkillError) -> HTTPException:
    return HTTPException(status_code=e.status, detail=str(e))


@router.post("/skills/compile")
async def compile_skill(req: CompileRequest,
                        principal: Principal = Depends(require_editor)) -> dict:
    try:
        return await skills_mod.start_compile(
            principal, req.name, req.process_query, visibility=req.visibility,
            allowed_roles=req.allowed_roles, allowed_users=req.allowed_users)
    except skills_mod.SkillError as e:
        raise _http(e)


@router.get("/skills")
async def list_skills(principal: Principal = Depends(require_login)) -> dict:
    return await skills_mod.list_skills(principal.viewer)


@router.get("/skills/{name}")
async def get_skill(name: str, version: int | None = None,
                    principal: Principal = Depends(require_login)) -> dict:
    try:
        return await skills_mod.get_skill(principal.viewer, name, version)
    except skills_mod.SkillError as e:
        raise _http(e)
