"""Visitor tracking — who visited (history) and who is viewing now (presence), with location.

Two tables on the SHARED identity DB, created lazily (CREATE TABLE IF NOT EXISTS — no migration step,
mirrors chat_store):
  • sb_visits   — one row per page load (full history: who, when, where-from).
  • sb_presence — one row per live visitor, UPSERTed by a ~60s heartbeat; "viewing now" = last_seen
                  within a short window.

Location is the coarse IP-derived city/country (see clients/geo). Identity is the user_id when signed
in (names/emails are joined from `users` at read time, so a rename reflects automatically); anonymous
visitors are tracked by a client-generated visitor_id so they can still be counted without an account."""
from __future__ import annotations

from typing import Any, Optional

from loguru import logger

from database import get_pool

_ready = False

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sb_visits (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    ts            TIMESTAMPTZ DEFAULT NOW(),
    visitor_id    TEXT,
    user_id       TEXT,
    tenant_id     UUID,
    is_admin      BOOLEAN DEFAULT FALSE,
    anonymous     BOOLEAN DEFAULT TRUE,
    ip            TEXT,
    city          TEXT,
    region        TEXT,
    country       TEXT,
    country_code  TEXT,
    lat           DOUBLE PRECISION,
    lon           DOUBLE PRECISION,
    user_agent    TEXT,
    path          TEXT
);
CREATE INDEX IF NOT EXISTS sb_visits_ts   ON sb_visits(ts DESC);
CREATE INDEX IF NOT EXISTS sb_visits_user ON sb_visits(user_id);

CREATE TABLE IF NOT EXISTS sb_presence (
    visitor_id    TEXT PRIMARY KEY,
    last_seen     TIMESTAMPTZ DEFAULT NOW(),
    user_id       TEXT,
    tenant_id     UUID,
    is_admin      BOOLEAN DEFAULT FALSE,
    anonymous     BOOLEAN DEFAULT TRUE,
    ip            TEXT,
    city          TEXT,
    region        TEXT,
    country       TEXT,
    country_code  TEXT,
    lat           DOUBLE PRECISION,
    lon           DOUBLE PRECISION,
    user_agent    TEXT,
    path          TEXT
);
CREATE INDEX IF NOT EXISTS sb_presence_seen ON sb_presence(last_seen DESC);
"""


async def ensure_schema() -> None:
    global _ready
    if _ready:
        return
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(_SCHEMA)
    _ready = True


async def record(visitor_id: str, user_id: Optional[str], tenant_id: Optional[str], is_admin: bool,
                 loc: dict[str, Any], ip: str, user_agent: str, path: str, first: bool) -> None:
    """Heartbeat: always refresh presence; on the first ping of a page load also append a visit row."""
    try:
        await ensure_schema()
        anon = user_id is None
        city, region = loc.get("city"), loc.get("region")
        country, cc = loc.get("country"), loc.get("country_code")
        lat, lon = loc.get("lat"), loc.get("lon")
        ua = (user_agent or "")[:400]
        path = (path or "")[:200]
        tid = tenant_id or None
        pool = await get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """INSERT INTO sb_presence (visitor_id,last_seen,user_id,tenant_id,is_admin,anonymous,
                       ip,city,region,country,country_code,lat,lon,user_agent,path)
                   VALUES ($1,NOW(),$2,$3::uuid,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14)
                   ON CONFLICT (visitor_id) DO UPDATE SET last_seen=NOW(), user_id=EXCLUDED.user_id,
                       tenant_id=EXCLUDED.tenant_id, is_admin=EXCLUDED.is_admin, anonymous=EXCLUDED.anonymous,
                       ip=EXCLUDED.ip, city=EXCLUDED.city, region=EXCLUDED.region, country=EXCLUDED.country,
                       country_code=EXCLUDED.country_code, lat=EXCLUDED.lat, lon=EXCLUDED.lon,
                       user_agent=EXCLUDED.user_agent, path=EXCLUDED.path""",
                visitor_id, user_id, tid, is_admin, anon, ip, city, region, country, cc, lat, lon, ua, path)
            if first:
                await conn.execute(
                    """INSERT INTO sb_visits (visitor_id,user_id,tenant_id,is_admin,anonymous,ip,city,
                           region,country,country_code,lat,lon,user_agent,path)
                       VALUES ($1,$2,$3::uuid,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14)""",
                    visitor_id, user_id, tid, is_admin, anon, ip, city, region, country, cc, lat, lon, ua, path)
    except Exception as e:
        logger.warning(f"visits.record failed: {e}")


def _place(r) -> str:
    parts = [r.get("city"), r.get("region"), r.get("country")]
    seen, out = set(), []
    for p in parts:
        if p and p not in seen:
            seen.add(p); out.append(p)
    return ", ".join(out)


async def active(minutes: int = 5, limit: int = 200) -> list[dict]:
    """Who is viewing right now — presence rows seen within the window, newest first."""
    await ensure_schema()
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            f"""SELECT p.*, u.full_name, u.email
                FROM sb_presence p LEFT JOIN users u ON u.user_id = NULLIF(p.user_id,'')::uuid
                WHERE p.last_seen > NOW() - INTERVAL '{int(minutes)} minutes'
                ORDER BY p.last_seen DESC LIMIT $1""", int(limit))
    out = []
    for r in rows:
        d = dict(r)
        out.append({
            "visitor_id": d["visitor_id"], "user_id": d.get("user_id"),
            "name": d.get("full_name"), "email": d.get("email"),
            "anonymous": d.get("anonymous"), "is_admin": d.get("is_admin"),
            "ip": d.get("ip"), "place": _place(d), "country_code": d.get("country_code"),
            "lat": d.get("lat"), "lon": d.get("lon"), "user_agent": d.get("user_agent"),
            "path": d.get("path"), "last_seen": d["last_seen"].isoformat() if d.get("last_seen") else None,
        })
    return out


async def recent(limit: int = 5000, days: int = 30) -> list[dict]:
    """Who visited — visit rows within the last `days` (default a month), newest first, with the
    signed-in user's name/email joined. `days<=0` means no time window (full retained history)."""
    await ensure_schema()
    pool = await get_pool()
    window = "" if int(days) <= 0 else f"WHERE v.ts > NOW() - INTERVAL '{int(days)} days'"
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            f"""SELECT v.*, u.full_name, u.email
               FROM sb_visits v LEFT JOIN users u ON u.user_id = NULLIF(v.user_id,'')::uuid
               {window}
               ORDER BY v.ts DESC LIMIT $1""", int(limit))
    out = []
    for r in rows:
        d = dict(r)
        out.append({
            "ts": d["ts"].isoformat() if d.get("ts") else None, "visitor_id": d.get("visitor_id"),
            "user_id": d.get("user_id"), "name": d.get("full_name"), "email": d.get("email"),
            "anonymous": d.get("anonymous"), "is_admin": d.get("is_admin"),
            "ip": d.get("ip"), "place": _place(d), "country_code": d.get("country_code"),
            "lat": d.get("lat"), "lon": d.get("lon"), "user_agent": d.get("user_agent"), "path": d.get("path"),
        })
    return out


async def stats() -> dict:
    """Headline counts for the admin card."""
    await ensure_schema()
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """SELECT
                 (SELECT count(*) FROM sb_presence WHERE last_seen > NOW() - INTERVAL '5 minutes')    AS viewing_now,
                 (SELECT count(*) FROM sb_visits   WHERE ts::date = CURRENT_DATE)                      AS visits_today,
                 (SELECT count(DISTINCT visitor_id) FROM sb_visits WHERE ts::date = CURRENT_DATE)      AS unique_today,
                 (SELECT count(DISTINCT visitor_id) FROM sb_visits WHERE ts > NOW() - INTERVAL '30 days') AS unique_30d,
                 -- All-time distinct visitors: sb_visits is append-only, so this only ever grows (never resets).
                 (SELECT count(DISTINCT visitor_id) FROM sb_visits)                                    AS unique_total""")
    return dict(row) if row else {}
