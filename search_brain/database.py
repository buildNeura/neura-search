"""
Postgres access for the Search Brain.

Two layers (both reuse the existing Postgres+pgvector container):
- A SQLAlchemy async engine for `init_db()` health check / future ORM use.
- A shared asyncpg pool for the hot path (raw SQL: FTS, node CRUD), mirroring the
  direct-asyncpg pattern in manager/inference_rag_retriever.py.
"""
from __future__ import annotations

from typing import Optional

import asyncpg
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import declarative_base
from sqlalchemy import text
from loguru import logger

from config import get_settings

settings = get_settings()

engine = create_async_engine(
    settings.pg_async_url,
    echo=settings.environment == "development",
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=10,
)
async_session_maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
Base = declarative_base()

# Two asyncpg pools:
#   _pool           -> SHARED DB (identity/billing/audit: users, tenants, byom, sb_tiers/subs/usage/settings/events)
#   _knowledge_pool -> DEDICATED KNOWLEDGE DB (sb_qa_nodes/sources/source_chunks/edges/clusters)
# When BRAIN_DATABASE_URL is unset, brain_pg_dsn == pg_dsn, so both point at the same DB
# (single-DB mode) — fully backward-compatible.
_pool: Optional[asyncpg.Pool] = None
_knowledge_pool: Optional[asyncpg.Pool] = None


async def get_pool() -> asyncpg.Pool:
    """Shared DB pool (identity / billing / audit)."""
    global _pool
    if _pool is None:
        _pool = await asyncpg.create_pool(settings.pg_dsn, min_size=1, max_size=8)
        logger.info("✅ asyncpg pool created (shared DB)")
    return _pool


async def get_knowledge_pool() -> asyncpg.Pool:
    """Dedicated knowledge DB pool (the brain's search index / Q&A / raw / graph).
    Falls back to the shared pool when no separate BRAIN_DATABASE_URL is configured."""
    global _knowledge_pool
    if settings.brain_pg_dsn == settings.pg_dsn:
        return await get_pool()
    if _knowledge_pool is None:
        # 8 was oversubscribed. Ingestion alone can want up to 12 connections concurrently
        # (deepen 4 + node-build 8), so a live search queued for a CONNECTION behind background
        # work nobody was waiting on — measured as expensive queries going 1.08s -> 2.30s during
        # a grow while cheap ones were unaffected. Connections are cheap here (a few MB each on a
        # 104k-row database); serving latency is not.
        _knowledge_pool = await asyncpg.create_pool(
            settings.brain_pg_dsn, min_size=2,
            max_size=max(8, int(getattr(settings, "sb_knowledge_pool_max", 0) or 24)))
        logger.info("✅ asyncpg pool created (dedicated knowledge DB)")
    return _knowledge_pool


async def init_db() -> None:
    async with engine.begin() as conn:
        await conn.execute(text("SELECT 1"))
    await get_pool()
    await get_knowledge_pool()
    logger.info("✅ Database connection successful")


async def close_db() -> None:
    global _pool, _knowledge_pool
    if _pool is not None:
        await _pool.close()
        _pool = None
    if _knowledge_pool is not None:
        await _knowledge_pool.close()
        _knowledge_pool = None
    await engine.dispose()
