"""
Website-embed key store — the credential + publish layer behind the search-bar widget (moat #4).

Model (security charter, embed audit 2026-07-17):
  * A tenant admin mints a PUBLISHABLE key (`nbe_…`, shown once, sha256+pepper stored — the
    dev_api/keys.py pattern). The key is expected to appear in the tenant's public web page, so it
    is worthless beyond its scope BY DESIGN: it resolves to a Viewer carrying ONLY
    `embed_tenant_id` — never tenant_id/user_id — so retrieval can serve public nodes plus the
    tenant's EXPLICITLY published set and nothing else (permissions/visibility.py).
  * Publishing is an explicit per-node/per-source act (`metadata.embeddable=true` + the Qdrant
    payload flag). Only company-visibility, unrestricted (no allowed_users/roles) nodes may be
    published; `visibility='company'` content NEVER reaches the widget without this flag.
  * Every key pins an ORIGIN ALLOWLIST; the public endpoint enforces it (plus per-key/per-IP rate
    caps in billing.rate_allow). Browser-enforced only — a curl caller can spoof Origin — so the
    allowlist is theft-hygiene, not the authorization boundary; the visibility scope is.

Table lives on the SHARED (identity) pool next to sb_api_clients: keys are tenant credentials,
not knowledge. Runtime ensure_schema (prod has no migration runner for this DB) mirrors
migrations/080_sb_embed_keys.sql.
"""
from __future__ import annotations

import hashlib
import re
import secrets
import uuid
from typing import Any, Optional
from urllib.parse import urlsplit

from loguru import logger

from config import get_settings
from database import get_pool

settings = get_settings()

KEY_PREFIX = "nbe_"
KEY_RE = re.compile(r"^nbe_[A-Za-z0-9_-]{16,64}$")
MAX_KEYS_PER_TENANT = 10
MAX_ORIGINS_PER_KEY = 20

_SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS sb_embed_keys (
    key_id          UUID PRIMARY KEY,
    tenant_id       UUID NOT NULL,
    name            TEXT NOT NULL DEFAULT 'website',
    key_hash        CHAR(64) NOT NULL,
    key_prefix      VARCHAR(16) NOT NULL,
    allowed_origins TEXT[] NOT NULL DEFAULT '{}',
    status          VARCHAR(12) NOT NULL DEFAULT 'active',
    created_by      UUID,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_used_at    TIMESTAMPTZ
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_sb_embed_keys_hash ON sb_embed_keys(key_hash);
CREATE INDEX IF NOT EXISTS idx_sb_embed_keys_tenant ON sb_embed_keys(tenant_id);
"""

_ready = False


async def ensure_schema() -> None:
    global _ready
    if _ready:
        return
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(_SCHEMA_DDL)
    _ready = True


def _hash(key: str) -> str:
    """sha256(pepper + key) — same construction as dev_api/keys.hash_secret (single pepper source)."""
    pepper = settings.api_key_pepper or settings.derive_key("key-pepper")
    return hashlib.sha256((pepper + key).encode()).hexdigest()


def normalize_origin(raw: str) -> Optional[str]:
    """Canonical `scheme://host[:port]` (lowercase) or the literal 'null' (file:// test pages).
    Returns None when the value is not a usable origin — callers reject, never coerce."""
    v = (raw or "").strip().lower()
    if not v:
        return None
    if v == "null":
        return "null"
    try:
        p = urlsplit(v)
    except ValueError:
        return None
    if p.scheme not in ("http", "https") or not p.hostname:
        return None
    host = p.hostname
    port = f":{p.port}" if p.port and p.port not in (80, 443) else ""
    return f"{p.scheme}://{host}{port}"


def origin_allowed(row: dict, origin_header: str, referer: str) -> bool:
    """Enforce the key's origin allowlist. Prefer the Origin header; fall back to the Referer's
    origin (plain GET navigations). NO header at all → reject (fail-closed) — every browser fetch
    from an embedding page sends one of the two; header-less callers are scripts."""
    allowed = set(row.get("allowed_origins") or [])
    if not allowed:
        return False
    cand = normalize_origin(origin_header) if origin_header else None
    if cand is None and referer:
        cand = normalize_origin(referer)
    if cand is None:
        return False
    return cand in allowed


async def create_key(tenant_id: str, *, name: str, origins: list[str],
                     created_by: Optional[str]) -> dict[str, Any]:
    """Mint a key. Returns the FULL key exactly once; only the hash is stored."""
    norm: list[str] = []
    for o in origins[:MAX_ORIGINS_PER_KEY]:
        n = normalize_origin(o)
        if n is None:
            raise ValueError(f"'{o}' is not a valid origin (use https://your-site.com)")
        if n not in norm:
            norm.append(n)
    if not norm:
        raise ValueError("at least one allowed origin is required")
    pool = await get_pool()
    count = await pool.fetchval(
        "SELECT count(*) FROM sb_embed_keys WHERE tenant_id=$1::uuid AND status='active'", tenant_id)
    if int(count or 0) >= MAX_KEYS_PER_TENANT:
        raise ValueError(f"key limit reached ({MAX_KEYS_PER_TENANT} active keys per workspace)")
    key = KEY_PREFIX + secrets.token_urlsafe(24)
    key_id = str(uuid.uuid4())
    await pool.execute(
        "INSERT INTO sb_embed_keys (key_id, tenant_id, name, key_hash, key_prefix, allowed_origins, created_by) "
        "VALUES ($1::uuid,$2::uuid,$3,$4,$5,$6::text[],$7::uuid)",
        key_id, tenant_id, (name or "website")[:80], _hash(key), key[:12], norm, created_by)
    return {"key_id": key_id, "key": key, "key_prefix": key[:12], "name": (name or "website")[:80],
            "allowed_origins": norm}


async def list_keys(tenant_id: str) -> list[dict[str, Any]]:
    pool = await get_pool()
    rows = await pool.fetch(
        "SELECT key_id::text, name, key_prefix, allowed_origins, status, created_at, last_used_at "
        "FROM sb_embed_keys WHERE tenant_id=$1::uuid ORDER BY created_at DESC", tenant_id)
    return [dict(r) for r in rows]


async def revoke_key(tenant_id: str, key_id: str) -> bool:
    pool = await get_pool()
    res = await pool.execute(
        "UPDATE sb_embed_keys SET status='revoked' WHERE key_id=$1::uuid AND tenant_id=$2::uuid",
        key_id, tenant_id)
    return res.endswith("1")


async def resolve_key(raw_key: str) -> Optional[dict[str, Any]]:
    """raw key → active key row, or None. Format-gate first (cheap reject for junk), then an exact
    lookup on the peppered sha256 (unique index) — the hash IS the lookup key, so there is no
    secret-vs-secret comparison to time-attack, and a DB leak alone cannot be replayed. Read-only:
    the `last_used_at` write is a SEPARATE throttled call (touch_key) the caller makes only AFTER
    its rate gates pass — resolve_key must never write, or a scraped public key floods the DB."""
    k = (raw_key or "").strip()
    if not KEY_RE.match(k):
        return None
    pool = await get_pool()
    row = await pool.fetchrow(
        "SELECT key_id::text, tenant_id::text, name, allowed_origins, status "
        "FROM sb_embed_keys WHERE key_hash=$1", _hash(k))
    if not row or row["status"] != "active":
        return None
    return dict(row)


async def touch_key(key_id: str) -> None:
    """Best-effort `last_used_at` bump, throttled to ~once/minute/key via a Redis marker so a
    high-QPS widget doesn't UPDATE the row on every request. Never raises, never blocks the answer."""
    try:
        from clients.redis_client import get_client
        r = get_client()
        if r is not None:
            marker = f"sb:embedtouch:{key_id}"
            if not await r.set(marker, "1", ex=60, nx=True):
                return   # already touched this minute
        pool = await get_pool()
        await pool.execute("UPDATE sb_embed_keys SET last_used_at=now() WHERE key_id=$1::uuid", key_id)
    except Exception:
        pass


# ---------------------------------------------------------------- publish flag

async def set_embeddable(tenant_id: str, *, qa_id: Optional[str] = None,
                         source_id: Optional[str] = None, on: bool = True) -> list[str]:
    """Flip metadata.embeddable on a tenant-owned node (or every node of a tenant-owned source).
    Guards (all inside the SQL — fail-closed):
      * row must belong to THIS tenant;
      * only plain company-visibility rows qualify — 'role'-scoped and account-shared
        (allowed_users) content stays unpublishable (narrower-than-company sharing must never
        reach the open web via an admin bulk action);
      * unpublish (on=False) has no visibility guard — revoking must always work.
    Mirrors the flag into the Qdrant payload per node so the dense channel matches the SQL half.
    Returns the affected qa_ids."""
    from database import get_knowledge_pool
    from clients import qdrant_client
    if not (qa_id or source_id) or (qa_id and source_id):
        raise ValueError("pass exactly one of qa_id | source_id")
    kpool = await get_knowledge_pool()
    col, val = ("qa_id", qa_id) if qa_id else ("source_id", source_id)

    if not on:
        # UNPUBLISH — retract from BOTH channels, Qdrant FIRST. If the dense mirror fails we raise
        # BEFORE flipping the SQL flag, so the node stays consistently published (both serve) and a
        # retry re-tries cleanly — never the window where SQL says hidden but Qdrant still serves it.
        # No visibility guard: revoking must always succeed regardless of the node's current scope.
        ids = [r["qa_id"] for r in await kpool.fetch(
            f"SELECT qa_id::text FROM sb_qa_nodes WHERE {col}=$1::uuid AND tenant_id=$2::uuid "
            f"AND status='active' AND (metadata->>'embeddable')='true'", val, tenant_id)]
        for nid in ids:
            try:
                await qdrant_client.set_node_payload(nid, {"embeddable": False})
            except Exception as e:
                logger.warning(f"unpublish dense-retract failed for {nid}: {e}")
                raise RuntimeError("unpublish incomplete — dense index not retracted; retry")
        if ids:
            await kpool.execute(
                f"UPDATE sb_qa_nodes SET metadata = COALESCE(metadata,'{{}}'::jsonb) || "
                f"'{{\"embeddable\": false}}'::jsonb WHERE {col}=$1::uuid AND tenant_id=$2::uuid",
                val, tenant_id)
        return ids

    # PUBLISH — flip the SQL flag first (guarded to company-visibility, fully-unrestricted, owned,
    # active rows), then mirror into Qdrant. A partial dense mirror only UNDER-serves (SQL-visible,
    # dense-invisible), which is safe; we log and return so the admin can see/retry.
    guard = ("AND visibility='company' AND (allowed_users IS NULL OR allowed_users='{}') "
             "AND (allowed_roles IS NULL OR allowed_roles='{}')")
    ids = [r["qa_id"] for r in await kpool.fetch(
        f"UPDATE sb_qa_nodes SET metadata = COALESCE(metadata,'{{}}'::jsonb) || "
        f"'{{\"embeddable\": true}}'::jsonb "
        f"WHERE {col}=$1::uuid AND tenant_id=$2::uuid AND status='active' {guard} "
        f"RETURNING qa_id::text", val, tenant_id)]
    for nid in ids:
        try:
            await qdrant_client.set_node_payload(nid, {"embeddable": True})
        except Exception as e:
            logger.warning(f"embeddable payload mirror failed for {nid} (SQL-published, dense retry needed): {e}")
    return ids


async def list_published(tenant_id: str, limit: int = 200) -> list[dict[str, Any]]:
    from database import get_knowledge_pool
    kpool = await get_knowledge_pool()
    rows = await kpool.fetch(
        "SELECT qa_id::text, label, node_kind, source_id::text, source_url, created_at "
        "FROM sb_qa_nodes WHERE tenant_id=$1::uuid AND status='active' "
        "AND (metadata->>'embeddable')='true' ORDER BY created_at DESC LIMIT $2",
        tenant_id, min(int(limit), 500))
    return [dict(r) for r in rows]
