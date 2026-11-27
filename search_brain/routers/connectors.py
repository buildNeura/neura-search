"""Connector routes — authorize, list and manage standing external-knowledge syncs.

GET  /brain/connectors               — list the workspace's connectors (member; redacted)
GET  /brain/connectors/gmail/start   — begin Google OAuth (workspace owner/admin only)
GET  /brain/connectors/gmail/callback— OAuth redirect target (signed-state verified)
POST /brain/connectors/{id}/status   — pause | resume (active) | revoke (owner/admin)

Config-gated like LinkedIn auth: no-ops with 503 until GOOGLE_CONNECTOR_CLIENT_ID/SECRET
are set. CSRF on the OAuth round-trip is closed with a signed, 10-minute, single-purpose
state JWT carrying the initiating user + tenant — the callback trusts state, not cookies.
"""
from __future__ import annotations

import time
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse
from jose import jwt as jose_jwt
from jose.exceptions import JWTError
from loguru import logger
from pydantic import BaseModel

import connector_worker
import connectors_store as store
from auth import Principal, current_principal, require_login, require_editor
from config import get_settings

settings = get_settings()

router = APIRouter(prefix="/brain", tags=["connectors"])

_STATE_TTL = 600


def _require_admin_role(principal: Principal) -> str:
    """Connecting an external account exposes its content to the workspace — owner/admin only."""
    tid = principal.viewer.tenant_id
    if not tid:
        raise HTTPException(status_code=403, detail="a workspace is required")
    if "admin" not in (principal.viewer.roles or []):
        raise HTTPException(status_code=403, detail="workspace owner/admin required to manage connectors")
    return tid


def _state_token(principal: Principal, tenant_id: str) -> str:
    return jose_jwt.encode(
        {"sub": str(principal.user_id), "tid": str(tenant_id), "purpose": "connector_gmail",
         "jti": str(uuid.uuid4()), "exp": int(time.time()) + _STATE_TTL},
        settings.derive_key("oauth-state"), algorithm="HS256")


_used_jti: dict[str, float] = {}   # in-process fallback ONLY (Redis-down); TTL-bounded


async def _consume_jti(jti: str) -> bool:
    """Atomically claim a single-use state id. Returns True if THIS caller claimed it (first use),
    False if it was already consumed (replay). Backed by Redis SET NX so the guard is SHARED across
    workers and survives restarts (2026-07-18: was a per-process dict → a replay could land on a
    different worker or after a restart and slip through). Falls back to the in-process dict only
    when Redis is unavailable — still blocking replays within the worker that handled the flow."""
    try:
        from clients.redis_client import get_client
        r = get_client()
        if r is not None:
            # NX = set only if absent → the first callback wins; EX matches the state lifetime so
            # the key self-expires. A replay finds the key present → set returns falsy → rejected.
            claimed = await r.set(f"sb:oauth_state:{jti}", "1", nx=True, ex=_STATE_TTL)
            return bool(claimed)
    except Exception as e:
        logger.warning(f"connector state Redis check failed — in-process fallback: {e}")
    now = time.time()
    for j, exp in list(_used_jti.items()):
        if exp < now:
            _used_jti.pop(j, None)
    if jti in _used_jti:
        return False
    _used_jti[jti] = now + _STATE_TTL
    return True


async def _verify_state(state: str) -> dict:
    try:
        data = jose_jwt.decode(state, settings.derive_key("oauth-state"), algorithms=["HS256"])
    except JWTError:
        raise HTTPException(status_code=400, detail="invalid or expired authorization state")
    if data.get("purpose") != "connector_gmail" or not data.get("sub") or not data.get("tid"):
        raise HTTPException(status_code=400, detail="invalid authorization state")
    # Consume the jti — a state is good for exactly one callback (replay defense-in-depth), enforced
    # atomically across workers/restarts.
    jti = str(data.get("jti") or "")
    if not jti or not await _consume_jti(jti):
        raise HTTPException(status_code=400, detail="authorization state already used — restart the flow")
    return data


@router.get("/connectors")
async def list_connectors(principal: Principal = Depends(require_login)) -> dict:
    tid = principal.viewer.tenant_id
    if not tid:
        return {"connectors": []}
    from clients import google_connector as g
    return {"connectors": await store.list_for_tenant(tid),
            "available": {"gmail": g.enabled()},
            "worker": connector_worker.status()}


@router.get("/connectors/gmail/start")
async def gmail_start(principal: Principal = Depends(require_login)) -> dict:
    from clients import google_connector as g
    if not g.enabled():
        raise HTTPException(status_code=503, detail="Gmail connector is not configured on this deployment")
    tid = _require_admin_role(principal)
    store._fernet()   # fail-closed early: no encryption key → refuse before sending the user out
    return {"authorize_url": g.auth_url(_state_token(principal, tid))}


@router.get("/connectors/gmail/callback")
async def gmail_callback(request: Request, code: str = "", state: str = "",
                         error: str = "",
                         principal: Principal = Depends(current_principal)) -> HTMLResponse:
    """Google redirects here. The signed state carries the initiating admin + tenant, but we ALSO
    require the completing browser to be logged in AS that same admin — otherwise a tenant-A admin
    could phish a victim into consenting and bind the VICTIM's mailbox into tenant A. State is
    single-use (jti-consumed) and expires in 10 min."""
    from clients import google_connector as g
    if not g.enabled():
        raise HTTPException(status_code=503, detail="Gmail connector is not configured")
    if error or not code:
        return HTMLResponse("<h3>Connection cancelled.</h3>", status_code=400)
    data = await _verify_state(state)
    # Anti-phishing bind: the person finishing the flow must BE the admin who started it.
    if principal.is_anonymous or str(principal.user_id) != str(data.get("sub")):
        return HTMLResponse(
            "<h3>Sign in required.</h3><p>Open this page while signed in to the same Neura "
            "account that started the connection, then retry.</p>", status_code=403)
    if str(principal.viewer.tenant_id) != str(data.get("tid")):
        return HTMLResponse("<h3>Workspace mismatch — restart the connection.</h3>", status_code=403)
    try:
        tok = await g.exchange_code(code)
        refresh = tok.get("refresh_token")
        if not refresh:
            return HTMLResponse("<h3>Google did not grant offline access — remove the app at "
                                "myaccount.google.com/permissions and retry.</h3>", status_code=400)
        prof = await g.profile(tok["access_token"])
        email = str(prof.get("emailAddress") or "")[:200]
        await store.create(data["tid"], "gmail", email, {"refresh_token": refresh},
                           created_by=data["sub"], scope="company")
    except store.ConnectorError as e:
        raise HTTPException(status_code=e.status, detail=str(e))
    except Exception as e:
        logger.warning(f"gmail connector callback failed: {type(e).__name__}")
        return HTMLResponse("<h3>Connection failed — try again.</h3>", status_code=502)
    return HTMLResponse(
        "<h3>Gmail connected.</h3><p>New mail now flows into the company brain "
        "automatically. You can close this tab.</p>")


class StatusRequest(BaseModel):
    status: str   # active | paused | revoked


@router.post("/connectors/{connector_id}/status")
async def set_status(connector_id: str, req: StatusRequest,
                     principal: Principal = Depends(require_editor)) -> dict:
    tid = _require_admin_role(principal)
    try:
        ok = await store.set_status(connector_id, tid, req.status)
    except store.ConnectorError as e:
        raise HTTPException(status_code=e.status, detail=str(e))
    if not ok:
        raise HTTPException(status_code=404, detail="connector not found")
    return {"connector_id": connector_id, "status": req.status}
