"""API credential management (OAuth clients) for the developer tier.

A credential pair = client_id ('sbk_…', public) + client_secret ('sbs_…', shown ONCE
at creation). Only sha256(pepper || secret) is stored — never the secret itself, so
there is nothing to leak or decrypt. Exchanged for a short-lived access token at
POST /brain/oauth/token (client_credentials grant).
"""
from __future__ import annotations

import hashlib
import hmac
import secrets
from typing import Any, Optional

from config import get_settings
from database import get_pool

settings = get_settings()


def _pepper() -> str:
    # Dedicated pepper if configured; otherwise a key derived from the master secret, so the
    # hash is never unsalted and never keyed with the session-signing key.
    return settings.api_key_pepper or settings.derive_key("key-pepper")


def hash_secret(secret: str) -> str:
    return hashlib.sha256((_pepper() + secret).encode()).hexdigest()


def _gen_pair() -> tuple[str, str]:
    return "sbk_" + secrets.token_urlsafe(16), "sbs_" + secrets.token_urlsafe(32)


async def create_client(user_id: str, tenant_id: str, name: str = "",
                        scopes: Optional[list[str]] = None) -> dict[str, Any]:
    """Issue a credential pair. Returns the SECRET — the only time it is ever visible."""
    client_id, secret = _gen_pair()
    scopes = [s for s in (scopes or ["brain:read", "brain:write"])
              if s in ("brain:read", "brain:write")] or ["brain:read"]
    pool = await get_pool()
    await pool.execute(
        """INSERT INTO sb_api_clients (client_id, tenant_id, user_id, name, secret_hash, scopes)
           VALUES ($1, $2::uuid, $3::uuid, $4, $5, $6::text[])""",
        client_id, tenant_id, user_id, (name or "")[:120], hash_secret(secret), scopes)
    return {"client_id": client_id, "client_secret": secret, "name": name or "",
            "scopes": scopes, "status": "active"}


async def verify_client(client_id: str, secret: str) -> Optional[dict[str, Any]]:
    """Constant-time secret check → the active client row (or None)."""
    if not client_id or not secret:
        return None
    pool = await get_pool()
    row = await pool.fetchrow(
        "SELECT client_id, tenant_id::text AS tenant_id, user_id::text AS user_id, name, "
        "secret_hash, scopes, status FROM sb_api_clients WHERE client_id=$1", client_id)
    if not row or row["status"] != "active":
        return None
    if not hmac.compare_digest(row["secret_hash"], hash_secret(secret)):
        return None
    await pool.execute("UPDATE sb_api_clients SET last_used_at=NOW() WHERE client_id=$1", client_id)
    return dict(row)


async def get_client(client_id: str) -> Optional[dict[str, Any]]:
    pool = await get_pool()
    row = await pool.fetchrow(
        "SELECT client_id, tenant_id::text AS tenant_id, user_id::text AS user_id, name, "
        "scopes, status, created_at, last_used_at FROM sb_api_clients WHERE client_id=$1", client_id)
    return dict(row) if row else None


async def list_clients(tenant_id: Optional[str] = None, user_id: Optional[str] = None,
                       include_all: bool = False) -> list[dict[str, Any]]:
    """Keys for a tenant/user (dashboard) or every key (admin, include_all=True)."""
    pool = await get_pool()
    base = ("SELECT client_id, tenant_id::text AS tenant_id, user_id::text AS user_id, name, "
            "scopes, status, created_at, last_used_at FROM sb_api_clients")
    if include_all:
        rows = await pool.fetch(base + " ORDER BY created_at DESC LIMIT 500")
    elif tenant_id and user_id:
        rows = await pool.fetch(base + " WHERE tenant_id=$1::uuid AND user_id=$2::uuid ORDER BY created_at DESC",
                                tenant_id, user_id)
    elif tenant_id:
        rows = await pool.fetch(base + " WHERE tenant_id=$1::uuid ORDER BY created_at DESC", tenant_id)
    elif user_id:
        rows = await pool.fetch(base + " WHERE user_id=$1::uuid ORDER BY created_at DESC", user_id)
    else:
        return []
    return [dict(r) for r in rows]


async def revoke_client(client_id: str, *, requester_user_id: Optional[str] = None,
                        is_admin: bool = False) -> bool:
    """Soft revoke. Non-admins may only revoke their own keys."""
    pool = await get_pool()
    if is_admin:
        res = await pool.execute(
            "UPDATE sb_api_clients SET status='revoked' WHERE client_id=$1", client_id)
    else:
        res = await pool.execute(
            "UPDATE sb_api_clients SET status='revoked' WHERE client_id=$1 AND user_id=$2::uuid",
            client_id, requester_user_id)
    return res.endswith("1")
