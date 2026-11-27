"""A fresh database gets the whole schema; re-runs change nothing; a broken file rolls back and
stops. Needs TEST_POSTGRES_URL (a disposable Postgres with the pgvector extension available)."""
from __future__ import annotations

import asyncio
import os
import pathlib

import pytest

pytestmark = pytest.mark.skipif(not os.environ.get("TEST_POSTGRES_URL"),
                                reason="needs TEST_POSTGRES_URL (disposable Postgres)")

import database  # noqa: E402
import schema_migrations  # noqa: E402


def _run(fn):
    async def wrapper():
        database._pool = None
        try:
            pool = await database.get_pool()
            await pool.execute("DROP SCHEMA IF EXISTS mig_test CASCADE")
            await pool.execute("CREATE SCHEMA mig_test")
            return await fn(pool)
        finally:
            if database._pool is not None:
                await database._pool.execute("DROP SCHEMA IF EXISTS mig_test CASCADE")
                await database._pool.close()
            database._pool = None
    return asyncio.run(wrapper())


def test_file_names_are_numbered_and_unique():
    files = schema_migrations.pending_files()
    assert files and files[0][0] == 1
    assert [n for n, _ in files] == sorted({n for n, _ in files})


def test_a_failing_file_rolls_back_and_is_not_recorded(tmp_path, monkeypatch):
    (tmp_path / "001_ok.sql").write_text("CREATE TABLE mig_test.ok_table (id int);")
    (tmp_path / "002_broken.sql").write_text("CREATE TABLE mig_test.half (id int);\nSELECT * FROM no_such_table;")
    monkeypatch.setattr(schema_migrations, "SQL_DIR", tmp_path)

    async def body(pool):
        await pool.execute("DELETE FROM sb_schema_version WHERE version IN (1, 2)") if await pool.fetchval(
            "SELECT to_regclass('sb_schema_version') IS NOT NULL") else None
        with pytest.raises(Exception):
            await schema_migrations.apply_pending()
        assert await pool.fetchval("SELECT to_regclass('mig_test.ok_table') IS NOT NULL")
        assert not await pool.fetchval("SELECT to_regclass('mig_test.half') IS NOT NULL")    # rolled back
        versions = {r[0] for r in await pool.fetch("SELECT version FROM sb_schema_version")}
        assert 1 in versions and 2 not in versions
        await pool.execute("DELETE FROM sb_schema_version WHERE version IN (1, 2)")
    _run(body)


def test_concurrent_starts_apply_once(tmp_path, monkeypatch):
    (tmp_path / "001_count.sql").write_text(
        "CREATE TABLE mig_test.runs (n int); INSERT INTO mig_test.runs VALUES (1);")
    monkeypatch.setattr(schema_migrations, "SQL_DIR", tmp_path)

    async def body(pool):
        if await pool.fetchval("SELECT to_regclass('sb_schema_version') IS NOT NULL"):
            await pool.execute("DELETE FROM sb_schema_version WHERE version = 1")
        results = await asyncio.gather(*[schema_migrations.apply_pending() for _ in range(4)])
        assert sum(len(r) for r in results) == 1
        assert await pool.fetchval("SELECT count(*) FROM mig_test.runs") == 1
        await pool.execute("DELETE FROM sb_schema_version WHERE version = 1")
    _run(body)


def test_real_schema_files_are_plain_sql():
    for _, path in schema_migrations.pending_files():
        text = pathlib.Path(path).read_text()
        assert "\\connect" not in text and "\\restrict" not in text, path.name   # psql-only commands
