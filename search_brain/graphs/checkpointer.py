"""
Durable LangGraph checkpointer for resumable crawl runs.

The auto-crawl pipeline (graphs/crawl_graph) is a multi-step StateGraph; without a
checkpointer a process restart mid-run loses the discovered/harvested work. This wires a
psycopg3 ``AsyncPostgresSaver`` on the SHARED Postgres so each run's state is persisted step
by step and an interrupted run can be resumed.

SAFETY: search_brain's hot path is asyncpg; the checkpointer keeps its OWN psycopg3
connection (a separate, long-lived conn). If the dependency or connection is unavailable the
factory returns ``None`` and crawl_graph falls back to a checkpointer-less compile — the
brain keeps working, runs just aren't resumable.
"""
from __future__ import annotations

from typing import Optional

from loguru import logger

from config import get_settings

settings = get_settings()

_saver = None          # the live AsyncPostgresSaver (None until initialized / on failure)
_cm = None             # the async context manager kept open for the saver's lifetime
_init_tried = False    # init is attempted once; we don't hammer a broken connection


async def get_checkpointer():
    """Return a durable AsyncPostgresSaver (initialized once), or None if unavailable."""
    global _saver, _cm, _init_tried
    if _saver is not None:
        return _saver
    if _init_tried:
        return None
    _init_tried = True
    try:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        _cm = AsyncPostgresSaver.from_conn_string(settings.pg_dsn)
        _saver = await _cm.__aenter__()
        await _saver.setup()            # idempotent: creates checkpoint tables if absent
        logger.info("✅ durable crawl checkpointer ready (AsyncPostgresSaver, shared DB)")
        return _saver
    except Exception as e:
        logger.warning(f"durable checkpointer unavailable ({e}); crawl runs won't be resumable")
        _saver, _cm = None, None
        return None


async def close() -> None:
    """Close the saver's connection on shutdown."""
    global _saver, _cm
    if _cm is not None:
        try:
            await _cm.__aexit__(None, None, None)
        except Exception:
            pass
    _saver, _cm = None, None
