"""Every column the code writes must exist on a FRESH install.

Builds a brand-new database the way startup does (schema files, then every module's own schema
step, then the tables modules create on first use), then reads every `INSERT INTO sb_x (...)` and
`UPDATE sb_x SET col = ...` in the code and checks each column exists. A column that only ever
existed on one hand-edited server fails here. Needs TEST_POSTGRES_URL (a disposable Postgres whose
user may create databases, with pgvector available)."""
from __future__ import annotations

import asyncio
import os
import pathlib
import re
import secrets
from urllib.parse import urlsplit, urlunsplit

import pytest

pytestmark = pytest.mark.skipif(not os.environ.get("TEST_POSTGRES_URL"),
                                reason="needs TEST_POSTGRES_URL (disposable Postgres)")

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _code_writes() -> dict[str, set[str]]:
    writes: dict[str, set[str]] = {}
    for p in ROOT.rglob("*.py"):
        if "tests" in p.parts:
            continue
        text = p.read_text(errors="ignore")
        for m in re.finditer(r"INSERT INTO\s+(sb_\w+)\s*\(([^)]*)\)", text, re.I):
            cols = {c.strip().strip('"') for c in m.group(2).replace("\n", " ").split(",")}
            writes.setdefault(m.group(1).lower(), set()).update(c for c in cols if re.fullmatch(r"[a-z_][a-z0-9_]*", c))
        for m in re.finditer(r"UPDATE\s+(sb_\w+)(?:\s+(?!SET\b)\w+)?\s+SET\s+(.*?)(?:\bWHERE\b|\bRETURNING\b|\bFROM\b|\"\"\"|\"\)|'\))",
                             text, re.I | re.S):
            for col in re.findall(r"(?:^|,)\s*([a-z_][a-z0-9_]*)\s*=", m.group(2), re.I):
                writes.setdefault(m.group(1).lower(), set()).add(col.lower())
    return writes


async def _fresh_database_columns(monkeypatch) -> dict[str, set[str]]:
    import asyncpg
    import database
    from config import get_settings
    base = os.environ["TEST_POSTGRES_URL"]
    name = "contract_" + secrets.token_hex(4)
    admin = await asyncpg.connect(base)
    await admin.execute(f'CREATE DATABASE "{name}"')
    u = urlsplit(base)
    dsn = urlunsplit((u.scheme, u.netloc, "/" + name, u.query, u.fragment))
    s = get_settings()
    monkeypatch.setattr(s, "postgres_url", dsn)
    monkeypatch.setattr(s, "database_url", "")
    monkeypatch.setattr(s, "brain_database_url", "")
    database._pool = database._knowledge_pool = None
    try:
        import schema_migrations, accounts                                      # noqa: E401
        await schema_migrations.apply_pending()
        await accounts.ensure_schema()
        from retrieval import sentence_index
        from graph import nodes
        from dev_api import schema as dev_schema
        import chat_store, refresh_worker, feed_worker, insight_worker, skills, connectors_store  # noqa: E401
        import social_store, forum_store, embed_store, workbench_store, datasets_store, visits     # noqa: E401
        for mod in (sentence_index, nodes, chat_store, refresh_worker, feed_worker, insight_worker,
                    dev_schema, skills, connectors_store, social_store, forum_store, embed_store,
                    workbench_store, datasets_store, visits):
            await mod.ensure_schema()
        import fetch_meter
        from clients import firecrawl
        pool = await database.get_pool()
        await pool.execute(fetch_meter._DDL)
        await pool.execute(firecrawl._RUNG_DDL)
        rows = await pool.fetch("SELECT table_name, column_name FROM information_schema.columns "
                                "WHERE table_schema = 'public'")
        cols: dict[str, set[str]] = {}
        for r in rows:
            cols.setdefault(r["table_name"], set()).add(r["column_name"])
        return cols
    finally:
        if database._pool is not None:
            await database._pool.close()
        database._pool = database._knowledge_pool = None
        await admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        await admin.close()


def test_every_written_column_exists_on_a_fresh_install(monkeypatch):
    have = asyncio.run(_fresh_database_columns(monkeypatch))
    missing = []
    for table, cols in sorted(_code_writes().items()):
        if table not in have:
            missing.append(f"table {table} (columns {sorted(cols)})")
            continue
        for c in sorted(cols - have[table]):
            missing.append(f"{table}.{c}")
    assert not missing, "written by the code but absent on a fresh install:\n  " + "\n  ".join(missing)
