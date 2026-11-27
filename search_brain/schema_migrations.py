"""
Versioned schema changes: search_brain/sql/NNN_name.sql, applied once each, in order, at startup.

  * Each file runs in its own transaction and is recorded in sb_schema_version; a failure rolls
    that file back and stops startup (a half-applied schema never serves traffic).
  * A Postgres advisory lock serialises concurrent starts (several workers or containers).
  * Applied files are never edited; a change is a new file with the next number.

Run on its own:  python -m schema_migrations   (prints what it applied)
"""
from __future__ import annotations

import asyncio
import hashlib
import pathlib
import re

from loguru import logger

from database import get_pool

SQL_DIR = pathlib.Path(__file__).resolve().parent / "sql"
_LOCK_KEY = 0x5EA2C4A1          # arbitrary, stable: "schema migrations" for this service
_NAME = re.compile(r"^(\d{3})_[a-z0-9_]+\.sql$")


def pending_files() -> list[tuple[int, pathlib.Path]]:
    found = []
    for p in sorted(SQL_DIR.glob("*.sql")):
        m = _NAME.match(p.name)
        if not m:
            raise RuntimeError(f"schema file {p.name} must be named NNN_lowercase_name.sql")
        found.append((int(m.group(1)), p))
    numbers = [n for n, _ in found]
    if len(numbers) != len(set(numbers)):
        raise RuntimeError("two schema files share a number")
    return found


async def apply_pending() -> list[str]:
    pool = await get_pool()
    applied: list[str] = []
    async with pool.acquire() as conn:
        await conn.execute("SELECT pg_advisory_lock($1)", _LOCK_KEY)
        try:
            await conn.execute(
                """CREATE TABLE IF NOT EXISTS sb_schema_version (
                       version    integer PRIMARY KEY,
                       name       text NOT NULL,
                       checksum   text NOT NULL,
                       applied_at timestamptz NOT NULL DEFAULT now())""")
            done = {r["version"]: r["checksum"] for r in await conn.fetch(
                "SELECT version, checksum FROM sb_schema_version")}
            for number, path in pending_files():
                text = path.read_text()
                checksum = hashlib.sha256(text.encode()).hexdigest()
                if number in done:
                    if done[number] != checksum:
                        logger.warning(f"schema: {path.name} changed after it was applied; "
                                       "applied files must not be edited (add a new file instead)")
                    continue
                async with conn.transaction():
                    await conn.execute(text)
                    await conn.execute(
                        "INSERT INTO sb_schema_version (version, name, checksum) VALUES ($1, $2, $3)",
                        number, path.name, checksum)
                applied.append(path.name)
                logger.info(f"schema: applied {path.name}")
        finally:
            await conn.execute("SELECT pg_advisory_unlock($1)", _LOCK_KEY)
    return applied


if __name__ == "__main__":
    print("applied:", asyncio.run(apply_pending()) or "nothing (up to date)")
