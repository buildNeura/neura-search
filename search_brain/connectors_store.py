"""Connector accounts — standing links from a workspace to external knowledge sources.

The "keeps it current" half of the company brain: a connector is CONTINUOUS, not one-shot.
Each row is one authorized external account (v1: Gmail; the schema is provider-agnostic so
Slack/Drive/tickets reuse it) with an adaptive sync cadence (connector_worker.py) that
feeds the SAME archive→extract→node pipeline as uploads — so connector knowledge gets the
identical scoping, provenance, freshness and retrieval treatment.

Security: OAuth refresh tokens are Fernet-encrypted at rest with the platform key
(settings.byom_encryption_key — same discipline as BYOM keys). FAIL-CLOSED: if no
encryption key is configured, connectors cannot be created at all. Tokens are decrypted
transiently per sync and never logged or returned by any API.
"""
from __future__ import annotations

import json
import uuid
from typing import Any, Optional

from database import get_knowledge_pool

_SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS sb_connectors (
    connector_id   UUID PRIMARY KEY,
    tenant_id      UUID NOT NULL,
    provider       VARCHAR(24) NOT NULL,            -- 'gmail' (slack/drive/tickets later)
    account_label  TEXT,                            -- e.g. the mailbox address (display only)
    auth_enc       TEXT NOT NULL,                   -- Fernet-encrypted JSON {refresh_token}
    scope          VARCHAR(12) NOT NULL DEFAULT 'company',  -- company | account (creator-only)
    status         VARCHAR(12) NOT NULL DEFAULT 'active',   -- active|paused|error|revoked
    sync_state     JSONB DEFAULT '{}'::jsonb,       -- {history_id, last_synced_at}
    interval_hours DOUBLE PRECISION,                -- adaptive cadence (worker halves/doubles)
    next_sync_at   TIMESTAMPTZ,                     -- due-first scheduling (NULL = due now)
    items_ingested INT DEFAULT 0,
    error          TEXT,
    created_by     UUID,
    created_at     TIMESTAMPTZ DEFAULT NOW(),
    updated_at     TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (tenant_id, provider, account_label)
);
CREATE INDEX IF NOT EXISTS idx_sb_connectors_due ON sb_connectors(next_sync_at) WHERE status='active';
"""

PROVIDERS = {"gmail"}


async def ensure_schema() -> None:
    kpool = await get_knowledge_pool()
    async with kpool.acquire() as conn:
        await conn.execute(_SCHEMA_DDL)


class ConnectorError(Exception):
    def __init__(self, msg: str, status: int = 400):
        super().__init__(msg)
        self.status = status


def _fernet():
    import billing as billing_mod
    f = billing_mod._fernet()
    if f is None:   # fail-closed: never store a live refresh token unencrypted
        raise ConnectorError("connector storage is not configured (encryption key missing) — "
                             "set BYOM_ENCRYPTION_KEY before connecting accounts", 503)
    return f


def encrypt_auth(auth: dict) -> str:
    return _fernet().encrypt(json.dumps(auth).encode()).decode()


def decrypt_auth(auth_enc: str) -> dict:
    return json.loads(_fernet().decrypt(auth_enc.encode()).decode())


async def create(tenant_id: str, provider: str, account_label: str, auth: dict,
                 created_by: str, scope: str = "company") -> dict:
    if provider not in PROVIDERS:
        raise ConnectorError(f"unknown provider '{provider}'")
    scope = scope if scope in ("company", "account") else "company"
    enc = encrypt_auth(auth)
    cid = str(uuid.uuid4())
    kpool = await get_knowledge_pool()
    async with kpool.acquire() as conn:
        await conn.execute(
            """INSERT INTO sb_connectors (connector_id, tenant_id, provider, account_label,
                                          auth_enc, scope, created_by, next_sync_at)
               VALUES ($1::uuid,$2::uuid,$3,$4,$5,$6,$7::uuid,NOW())
               ON CONFLICT (tenant_id, provider, account_label) DO UPDATE
                 SET auth_enc=EXCLUDED.auth_enc, status='active', error=NULL,
                     next_sync_at=NOW(), updated_at=NOW()""",
            cid, tenant_id, provider, (account_label or "")[:200], enc, scope, created_by)
        row = await conn.fetchrow(
            "SELECT connector_id::text FROM sb_connectors WHERE tenant_id=$1::uuid AND provider=$2 AND account_label=$3",
            tenant_id, provider, (account_label or "")[:200])
    return {"connector_id": row["connector_id"], "provider": provider,
            "account_label": account_label, "status": "active"}


_PUBLIC_COLS = ("connector_id::text, provider, account_label, scope, status, "
                # strip both internal sync cursors — history_id and the recent Gmail message-id
                # set (leaking those to every workspace member is needless metadata exposure).
                "sync_state - 'history_id' - 'recent_ids' AS sync_state, interval_hours, "
                "next_sync_at, items_ingested, error, created_at")


async def list_for_tenant(tenant_id: str) -> list[dict]:
    """Redacted listing — auth_enc NEVER leaves this module."""
    kpool = await get_knowledge_pool()
    async with kpool.acquire() as conn:
        rows = await conn.fetch(
            f"SELECT {_PUBLIC_COLS} FROM sb_connectors WHERE tenant_id=$1::uuid "
            "AND status <> 'revoked' ORDER BY created_at DESC LIMIT 100", tenant_id)
    return [dict(r) for r in rows]


async def get_owned(connector_id: str, tenant_id: str) -> Optional[dict]:
    """Full row (incl. auth_enc) — tenant-checked; for the worker/router only."""
    try:
        uuid.UUID(connector_id)
    except ValueError:
        return None
    kpool = await get_knowledge_pool()
    async with kpool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT *, connector_id::text AS cid, tenant_id::text AS tid FROM sb_connectors "
            "WHERE connector_id=$1::uuid AND tenant_id=$2::uuid", connector_id, tenant_id)
    return dict(row) if row else None


async def set_status(connector_id: str, tenant_id: str, status: str) -> bool:
    if status not in ("active", "paused", "revoked"):
        raise ConnectorError("status must be active | paused | revoked")
    kpool = await get_knowledge_pool()
    async with kpool.acquire() as conn:
        tag = await conn.execute(
            "UPDATE sb_connectors SET status=$3, error=NULL, "
            "next_sync_at=CASE WHEN $3='active' THEN NOW() ELSE next_sync_at END, "
            "updated_at=NOW() WHERE connector_id=$1::uuid AND tenant_id=$2::uuid",
            connector_id, tenant_id, status)
    return tag.endswith("1")


async def record_sync(connector_id: str, *, sync_state: dict, items: int,
                      interval_hours: float, next_hours: float, error: Optional[str] = None,
                      fatal: bool = False) -> None:
    """A TRANSIENT error records the message + backs off the cadence but keeps status='active' —
    a single network blip must never permanently halt a "standing" sync (only `fatal` errors,
    e.g. revoked/invalid_grant, flip to 'error' and require an admin resume)."""
    new_status = "error" if fatal else None
    kpool = await get_knowledge_pool()
    async with kpool.acquire() as conn:
        await conn.execute(
            """UPDATE sb_connectors
               SET sync_state=$2::jsonb, items_ingested=items_ingested+$3,
                   interval_hours=$4, next_sync_at=NOW() + make_interval(secs => $5),
                   error=$6, status=COALESCE($7, status),
                   updated_at=NOW()
               WHERE connector_id=$1::uuid""",
            connector_id, json.dumps(sync_state), items, interval_hours,
            max(60.0, next_hours * 3600.0), (error or None) and str(error)[:500], new_status)


async def due(limit: int = 4) -> list[dict]:
    kpool = await get_knowledge_pool()
    async with kpool.acquire() as conn:
        rows = await conn.fetch(
            """SELECT *, connector_id::text AS cid, tenant_id::text AS tid FROM sb_connectors
               WHERE status='active' AND (next_sync_at IS NULL OR next_sync_at <= NOW())
               ORDER BY next_sync_at ASC NULLS FIRST LIMIT $1""", limit)
    return [dict(r) for r in rows]


async def next_due_at() -> Optional[Any]:
    kpool = await get_knowledge_pool()
    async with kpool.acquire() as conn:
        return await conn.fetchval(
            "SELECT MIN(next_sync_at) FROM sb_connectors WHERE status='active'")
