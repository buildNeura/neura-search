"""
Workbench + Collections persistence (paid research state, server-side).

Solves "everything resets on sign-out": the Analysis Workbench state and Research
Collections were localStorage-only, so a paid user lost them across sign-out/devices.

- sb_workbenches: one row per saved workbench — a small versioned JSON DESCRIPTOR
  (node ids/dual, tab, adjust params, LLM-derived columns, insights text), never the
  computed dataset. Restore re-streams /brain/analyze/dataset from the ids (free
  numpy) and re-applies the params; LLM artifacts are restored verbatim, never
  re-bought. Auto-saved (debounced) by the viewer on every workbench change.
- sb_collections: one row per user — the exact localStorage v2 store shape
  {order,names,sets,active}, with a rev counter for optimistic concurrency
  (PUT with a stale base_rev → 409 + current store, client merges and retries).

Lives on the SHARED identity/billing DB, scoped by user_id (+tenant_id), created
lazily (CREATE TABLE IF NOT EXISTS) — mirrors chat_store.py, no migration needed.
"""
from __future__ import annotations

import json
from typing import Any, Optional

from database import get_pool   # shared identity/billing DB

_ready = False

# Descriptors are tiny (ids + params); LLM-derived columns are the only field that can
# grow. Cap protects the row size — the viewer gets a clear 413 and can trim.
MAX_DESCRIPTOR_BYTES = 300_000
MAX_COLLECTIONS_BYTES = 600_000

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sb_workbenches (
    workbench_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id      TEXT NOT NULL,
    tenant_id    UUID,
    name         TEXT NOT NULL DEFAULT 'Workbench',
    descriptor   JSONB NOT NULL,
    node_count   INT DEFAULT 0,
    tab          TEXT,
    created_at   TIMESTAMPTZ DEFAULT NOW(),
    updated_at   TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS sb_wb_user ON sb_workbenches(user_id, updated_at DESC);
CREATE TABLE IF NOT EXISTS sb_collections (
    user_id    TEXT PRIMARY KEY,
    tenant_id  UUID,
    store      JSONB NOT NULL,
    rev        INT NOT NULL DEFAULT 1,
    updated_at TIMESTAMPTZ DEFAULT NOW()
);
"""


async def ensure_schema() -> None:
    global _ready
    if _ready:
        return
    pool = await get_pool()
    async with pool.acquire() as conn:
        async with conn.transaction():
            # Two first requests at once would both create the tables and one would fail.
            await conn.execute("SELECT pg_advisory_xact_lock(hashtext('sb_workbenches schema'))")
            await conn.execute(_SCHEMA)
    _ready = True


def _counts_of(descriptor: dict) -> tuple[int, Optional[str]]:
    """Denormalized list-row fields from a descriptor: node count + active tab."""
    ids = descriptor.get("ids") or []
    dual = descriptor.get("dual") or {}
    if dual:
        ids = (dual.get("a", {}).get("ids") or []) + (dual.get("b", {}).get("ids") or [])
    return len(ids), (descriptor.get("tab") or None)


def _auto_name(descriptor: dict) -> str:
    """Meaningful default name, best signal first: dual collection names → launching
    collection name → top free-keyword terms (client passes them) → generic count."""
    dual = descriptor.get("dual") or {}
    if dual:
        a = (dual.get("a", {}).get("name") or "A").strip()
        b = (dual.get("b", {}).get("name") or "B").strip()
        return f"{a} vs {b}"[:80]
    coll = (descriptor.get("collName") or "").strip()
    if coll:
        return coll[:80]
    terms = [t for t in (descriptor.get("topTerms") or []) if isinstance(t, str) and t.strip()][:3]
    if terms:
        return " · ".join(t.strip() for t in terms)[:80]
    n, _ = _counts_of(descriptor)
    return f"Workbench · {n} nodes"


async def upsert_workbench(user_id: str, tenant_id: Optional[str],
                           workbench_id: Optional[str], name: Optional[str],
                           descriptor: dict) -> dict[str, Any]:
    await ensure_schema()
    pool = await get_pool()
    node_count, tab = _counts_of(descriptor)
    blob = json.dumps(descriptor)
    if workbench_id:
        row = await pool.fetchrow(
            """UPDATE sb_workbenches
               SET descriptor=$3::jsonb, node_count=$4, tab=$5,
                   name=COALESCE($6, name), updated_at=NOW()
               WHERE workbench_id=$1::uuid AND user_id=$2
               RETURNING workbench_id::text, name, updated_at""",
            workbench_id, user_id, blob, node_count, tab, (name or None))
        if row:
            return dict(row)
        # id not found / not owned → fall through to create a fresh row
    row = await pool.fetchrow(
        """INSERT INTO sb_workbenches (user_id, tenant_id, name, descriptor, node_count, tab)
           VALUES ($1,$2::uuid,$3,$4::jsonb,$5,$6)
           RETURNING workbench_id::text, name, updated_at""",
        user_id, (tenant_id or None), (name or _auto_name(descriptor))[:80],
        blob, node_count, tab)
    return dict(row)


async def list_workbenches(user_id: str, limit: int = 60) -> list[dict[str, Any]]:
    await ensure_schema()
    pool = await get_pool()
    rows = await pool.fetch(
        """SELECT workbench_id::text, name, node_count, tab, updated_at
           FROM sb_workbenches WHERE user_id=$1 ORDER BY updated_at DESC LIMIT $2""",
        user_id, limit)
    return [dict(r) for r in rows]


async def get_workbench(workbench_id: str, user_id: str) -> Optional[dict[str, Any]]:
    await ensure_schema()
    pool = await get_pool()
    row = await pool.fetchrow(
        """SELECT workbench_id::text, name, descriptor, node_count, tab, updated_at
           FROM sb_workbenches WHERE workbench_id=$1::uuid AND user_id=$2""",
        workbench_id, user_id)
    if not row:
        return None
    d = dict(row)
    if isinstance(d.get("descriptor"), str):
        d["descriptor"] = json.loads(d["descriptor"])
    return d


async def rename_workbench(workbench_id: str, user_id: str, name: str) -> bool:
    await ensure_schema()
    pool = await get_pool()
    res = await pool.execute(
        "UPDATE sb_workbenches SET name=$3, updated_at=NOW() "
        "WHERE workbench_id=$1::uuid AND user_id=$2",
        workbench_id, user_id, (name or "Workbench")[:80])
    return res.split()[-1] != "0"


async def delete_workbench(workbench_id: str, user_id: str) -> bool:
    await ensure_schema()
    pool = await get_pool()
    res = await pool.execute(
        "DELETE FROM sb_workbenches WHERE workbench_id=$1::uuid AND user_id=$2",
        workbench_id, user_id)
    return res.split()[-1] != "0"


# ---- collections (whole-store sync with optimistic concurrency) ----

async def get_collections(user_id: str) -> dict[str, Any]:
    await ensure_schema()
    pool = await get_pool()
    row = await pool.fetchrow(
        "SELECT store, rev FROM sb_collections WHERE user_id=$1", user_id)
    if not row:
        return {"store": None, "rev": 0}
    store = row["store"]
    return {"store": json.loads(store) if isinstance(store, str) else store, "rev": row["rev"]}


async def put_collections(user_id: str, tenant_id: Optional[str], store: dict,
                          base_rev: int) -> dict[str, Any]:
    """Write-through with a rev check: base_rev must match the stored rev (0 = first
    write). Mismatch → {"conflict": True, current store+rev} so the client merges."""
    await ensure_schema()
    pool = await get_pool()
    blob = json.dumps(store)
    async with pool.acquire() as conn:
        async with conn.transaction():
            row = await conn.fetchrow(
                "SELECT rev FROM sb_collections WHERE user_id=$1 FOR UPDATE", user_id)
            if row is None:
                await conn.execute(
                    "INSERT INTO sb_collections (user_id, tenant_id, store, rev) "
                    "VALUES ($1,$2::uuid,$3::jsonb,1)", user_id, (tenant_id or None), blob)
                return {"rev": 1}
            if int(base_rev or 0) != int(row["rev"]):
                cur = await conn.fetchrow(
                    "SELECT store, rev FROM sb_collections WHERE user_id=$1", user_id)
                s = cur["store"]
                return {"conflict": True, "rev": cur["rev"],
                        "store": json.loads(s) if isinstance(s, str) else s}
            new_rev = int(row["rev"]) + 1
            await conn.execute(
                "UPDATE sb_collections SET store=$2::jsonb, rev=$3, updated_at=NOW() "
                "WHERE user_id=$1", user_id, blob, new_rev)
            return {"rev": new_rev}
