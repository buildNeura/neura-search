"""
Data-Analysis datasets — server-side storage for uploaded tables (Data mode of the workbench).

One row per uploaded table on the SHARED identity/billing DB, scoped by user_id (+tenant_id), created
lazily (CREATE TABLE IF NOT EXISTS) — mirrors workbench_store.py, no migration needed. Rows/types are
stored verbatim so /brain/analyze/dataset & /widget can rebuild the (numpy) TabularContext on demand,
exactly like a corpus workbench restores from node ids.

Tiering caps are enforced at the endpoint; the hard ceilings here protect memory/CPU regardless of tier.
"""
from __future__ import annotations

import json
from typing import Any, Optional

from database import get_pool   # shared identity/billing DB

_ready = False

# Hard ceilings (bytes / counts) — a tier can be smaller but never larger than these.
MAX_DATASET_BYTES = 24_000_000     # ~24 MB of stored cells per dataset

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sb_datasets (
    dataset_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id    TEXT NOT NULL,
    tenant_id  UUID,
    name       TEXT NOT NULL DEFAULT 'Dataset',
    headers    JSONB NOT NULL,
    columns    JSONB NOT NULL,
    rows       JSONB NOT NULL,
    n_rows     INT DEFAULT 0,
    n_cols     INT DEFAULT 0,
    created_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS sb_ds_user ON sb_datasets(user_id, created_at DESC);
"""


async def ensure_schema() -> None:
    global _ready
    if _ready:
        return
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(_SCHEMA)
    _ready = True


async def create_dataset(user_id: str, tenant_id: Optional[str], name: str,
                         headers: list, rows: list, columns: list,
                         max_datasets: int = 3) -> dict[str, Any]:
    """Persist a parsed table; evict the caller's oldest datasets beyond `max_datasets` (LRU)."""
    await ensure_schema()
    pool = await get_pool()
    blob = json.dumps(rows)
    if len(blob) > MAX_DATASET_BYTES:                # last-resort guard (endpoint caps rows first)
        raise ValueError("dataset too large")
    row = await pool.fetchrow(
        """INSERT INTO sb_datasets (user_id, tenant_id, name, headers, columns, rows, n_rows, n_cols)
           VALUES ($1,$2::uuid,$3,$4::jsonb,$5::jsonb,$6::jsonb,$7,$8)
           RETURNING dataset_id::text, name, n_rows, n_cols, created_at""",
        user_id, (tenant_id or None), (name or "Dataset")[:80],
        json.dumps(headers), json.dumps(columns), blob, len(rows), len(headers))
    # LRU eviction — keep only the newest `max_datasets` for this user.
    await pool.execute(
        """DELETE FROM sb_datasets WHERE user_id=$1 AND dataset_id NOT IN (
               SELECT dataset_id FROM sb_datasets WHERE user_id=$1
               ORDER BY created_at DESC LIMIT $2)""",
        user_id, max(1, int(max_datasets)))
    return dict(row)


async def get_dataset(dataset_id: str, user_id: str) -> Optional[dict[str, Any]]:
    """Fetch a dataset the caller OWNS (ownership enforced in SQL — no IDOR)."""
    await ensure_schema()
    pool = await get_pool()
    row = await pool.fetchrow(
        """SELECT dataset_id::text, name, headers, columns, rows, n_rows, n_cols, created_at
           FROM sb_datasets WHERE dataset_id=$1::uuid AND user_id=$2""",
        dataset_id, user_id)
    if not row:
        return None
    d = dict(row)
    for k in ("headers", "columns", "rows"):
        if isinstance(d.get(k), str):
            d[k] = json.loads(d[k])
    return d


async def list_datasets(user_id: str, limit: int = 60) -> list[dict[str, Any]]:
    await ensure_schema()
    pool = await get_pool()
    rows = await pool.fetch(
        """SELECT dataset_id::text, name, n_rows, n_cols, created_at
           FROM sb_datasets WHERE user_id=$1 ORDER BY created_at DESC LIMIT $2""",
        user_id, limit)
    return [dict(r) for r in rows]


async def delete_dataset(dataset_id: str, user_id: str) -> bool:
    await ensure_schema()
    pool = await get_pool()
    res = await pool.execute(
        "DELETE FROM sb_datasets WHERE dataset_id=$1::uuid AND user_id=$2",
        dataset_id, user_id)
    return res.split()[-1] != "0"


async def count_datasets(user_id: str) -> int:
    await ensure_schema()
    pool = await get_pool()
    return int(await pool.fetchval("SELECT count(*) FROM sb_datasets WHERE user_id=$1", user_id) or 0)
