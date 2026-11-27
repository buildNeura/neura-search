"""
The bots' shared to-do list (sql/002_crawl_frontier.sql): seeds, the pages they lead to, and
which site is next. Every process that crawls for this install, the search service and any
dedicated crawlers on any machine, shares it through Postgres.

  add_seed    an operator's starting points (links, or text with links in it) and their reach
  claim       pages for this process's bots: one per site at a time, longest-waiting site first
  finish      what happened to a page
  retry       put a page back on the list, for later
  enqueue     a read page's links, within its seed's reach, depth and page budget
  sweep       pages whose bot stopped (its lease ran out) go back on the list

Each call is one short transaction that never waits on the network while it holds a lock. The
to-do list only schedules; whether a request may go out is still crawl_policy's decision.
"""
from __future__ import annotations

import asyncio
from typing import Optional

import asyncpg
from loguru import logger

import crawl_links as L
from config import get_settings

LEASE_S = 15 * 60                  # a page a bot took comes back to the list after this long
MAX_ATTEMPTS = 3
START_URLS_MAX = 10_000
TEXT_MAX = 1_000_000               # characters of pasted text read for links
FOCUS_MAX = 50
FOCUS_WORD_MAX = 100
MAX_DEPTH = 50
MAX_PAGES = 100_000_000
DEFAULT_DEPTH = {"page": 0, "section": 10, "site": 10, "web": 3}
DEFAULT_PAGES = 10_000
POOL_MAX = 6                       # its own small pool: crawling never queues sign-ins or searches
NOTE_MAX = 300

STATES = ("queued", "held", "taken", "done", "gone", "refused", "skipped", "failed")


class SeedError(ValueError):
    """The seed cannot be added as given (the message says why, for the operator)."""


_pool: Optional[asyncpg.Pool] = None
_pool_lock: Optional[asyncio.Lock] = None


async def pool() -> "asyncpg.Pool":
    global _pool, _pool_lock
    if _pool is not None:
        return _pool
    if _pool_lock is None:
        _pool_lock = asyncio.Lock()
    async with _pool_lock:
        if _pool is None:
            _pool = await asyncpg.create_pool(get_settings().pg_dsn, min_size=1, max_size=POOL_MAX)
    return _pool


async def close() -> None:
    global _pool, _pool_lock
    if _pool is not None:
        await _pool.close()
    _pool, _pool_lock = None, None


def _host_interval() -> float:
    import crawl_policy
    return max(crawl_policy.MIN_INTERVAL_FLOOR_S, float(get_settings().crawl_min_interval_seconds))


async def _retrying(fn):
    """Run fn(conn) in a transaction, again if Postgres broke a deadlock by picking it."""
    for attempt in range(3):
        try:
            async with (await pool()).acquire() as conn:
                async with conn.transaction():
                    return await fn(conn)
        except (asyncpg.exceptions.DeadlockDetectedError,
                asyncpg.exceptions.SerializationError):
            if attempt == 2:
                raise
            await asyncio.sleep(0.05 * (attempt + 1))


async def _bump_hosts(conn, counts: dict[str, int]) -> None:
    """Add to each site's count of pages waiting (sorted, so two writers lock in one order)."""
    if not counts:
        return
    hosts = sorted(counts)
    await conn.execute(
        """INSERT INTO sb_crawl_hosts AS h (host, queued)
           SELECT x.host, x.n FROM unnest($1::text[], $2::int[]) AS x(host, n) ORDER BY x.host
           ON CONFLICT (host) DO UPDATE SET queued = GREATEST(h.queued + EXCLUDED.queued, 0)""",
        hosts, [counts[h] for h in hosts])


def _tally(hosts) -> dict[str, int]:
    out: dict[str, int] = {}
    for h in hosts:
        out[h] = out.get(h, 0) + 1
    return out


# ------------------------------------------------------------------ adding to the list

async def _enqueue(conn, seed_id: int, items: list[tuple[str, str]], depth: int,
                   restart: bool = False) -> int:
    """Add (url, kind) pairs for a seed at a depth, within its page budget. Addresses already
    on the list are left as they are, unless restart: the operator named them as starting
    points again, so they are taken back under this seed and read again."""
    seed = await conn.fetchrow(
        "SELECT max_pages - pages_queued AS room, paused FROM sb_crawl_seeds "
        "WHERE seed_id = $1 FOR UPDATE", seed_id)
    if seed is None or seed["room"] <= 0 or not items:
        return 0
    kinds: dict[str, str] = {}
    for url, kind in items:
        kinds.setdefault(url, kind)
    room = seed["room"]
    state = "held" if seed["paused"] else "queued"
    added: list[str] = []
    counted = 0
    if restart:
        old = await conn.fetch(
            "SELECT page_id, url, host, state FROM sb_crawl_frontier WHERE url = ANY($1::text[]) "
            "ORDER BY page_id FOR UPDATE", list(kinds)[:room])
        retake = [r for r in old if r["state"] != "taken"]
        if retake:
            await conn.execute(
                """UPDATE sb_crawl_frontier SET seed_id = $2, depth = 0, state = $3, attempts = 0,
                          lease_until = NULL, done_at = NULL, note = NULL, last_status = NULL
                    WHERE page_id = ANY($1::bigint[])""",
                [r["page_id"] for r in retake], seed_id, state)
            if state == "queued":
                added += [r["host"] for r in retake if r["state"] != "queued"]
        counted = len(retake)
        on_list = {r["url"] for r in old}
    else:
        on_list = {r["url"] for r in await conn.fetch(
            "SELECT url FROM sb_crawl_frontier WHERE url = ANY($1::text[])", list(kinds))}
    urls = [u for u in kinds if u not in on_list][: max(0, room - counted)]
    if urls:
        rows = await conn.fetch(
            """INSERT INTO sb_crawl_frontier (url, host, seed_id, depth, kind, state)
               SELECT x.url, x.host, $3, $4, x.kind, $5
                 FROM unnest($1::text[], $2::text[], $6::text[]) AS x(url, host, kind)
               ON CONFLICT (url) DO NOTHING
               RETURNING host""",
            urls, [L.hostname(u) for u in urls], seed_id, depth, state,
            [kinds[u] for u in urls])
        counted += len(rows)
        if state == "queued":
            added += [r["host"] for r in rows]
    if counted:
        await conn.execute("UPDATE sb_crawl_seeds SET pages_queued = pages_queued + $2 "
                           "WHERE seed_id = $1", seed_id, counted)
    await _bump_hosts(conn, _tally(added))
    return counted


async def enqueue(seed_id: int, items: list[tuple[str, str]], depth: int) -> int:
    if not items:
        return 0
    return await _retrying(lambda conn: _enqueue(conn, seed_id, items, depth))


def _clean_focus(focus) -> list[str]:
    out: list[str] = []
    for w in focus or []:
        w = " ".join(str(w).split()).lower()
        if not w:
            continue
        if len(w) > FOCUS_WORD_MAX:
            raise SeedError(f"a focus word or phrase is longer than {FOCUS_WORD_MAX} characters")
        if w not in out:
            out.append(w)
    if len(out) > FOCUS_MAX:
        raise SeedError(f"give at most {FOCUS_MAX} focus words")
    return out


async def add_seed(*, links=(), lists=(), text: str = "", scope: str = "site",
                   max_depth: Optional[int] = None, max_pages: Optional[int] = None,
                   focus=(), label: str = "", added_by: Optional[str] = None) -> dict:
    """Give the bots somewhere to start.

    links  page addresses (a sitemap or feed address is recognised and read as a list)
    lists  sitemap or RSS/Atom feed addresses
    text   any text: every web address in it becomes a starting point
    scope  how far from the starting points the bots go:
             page     only the starting pages (and the pages their sitemaps/feeds list)
             section  links under the starting pages' folders on the same site
             site     links anywhere on the starting sites and their subdomains, plus each
                      site's sitemaps
             web      links anywhere
    max_depth  link hops from a starting page (page scope: always 0)
    max_pages  the most pages this seed may put on the list
    focus  words or phrases: a page found by following links is kept (and its links followed)
           only when it mentions one of them. Starting pages are always kept.
    """
    scope = (scope or "site").strip().lower()
    if scope not in L.SCOPES:
        raise SeedError("scope must be page, section, site or web")
    if len(text or "") > TEXT_MAX:
        raise SeedError(f"the text is longer than {TEXT_MAX:,} characters")
    label = " ".join(str(label or "").split())
    if len(label) > 200:
        raise SeedError("the label is longer than 200 characters")
    starts: dict[str, str] = {}
    for raw in list(links or [])[: START_URLS_MAX + 1]:
        u = L.normalize(str(raw))
        if not u:
            raise SeedError(f"not a web address: {str(raw)[:120]}")
        starts.setdefault(u, "list" if L.looks_like_list(u) else "page")
    for raw in list(lists or [])[: START_URLS_MAX + 1]:
        u = L.normalize(str(raw))
        if not u:
            raise SeedError(f"not a web address: {str(raw)[:120]}")
        starts[u] = "list"
    for u in L.urls_in_text(text or "", limit=START_URLS_MAX + 1):
        starts.setdefault(u, "list" if L.looks_like_list(u) else "page")
    if not starts:
        raise SeedError("give at least one web address: a link, a sitemap, or text with links in it")
    if len(starts) > START_URLS_MAX:
        raise SeedError(f"give at most {START_URLS_MAX:,} starting addresses per seed")
    try:
        depth = DEFAULT_DEPTH[scope] if max_depth is None else int(max_depth)
        pages = DEFAULT_PAGES if max_pages is None else int(max_pages)
    except (TypeError, ValueError):
        raise SeedError("max_depth and max_pages must be whole numbers")
    if scope == "page":
        depth = 0
    if not 0 <= depth <= MAX_DEPTH:
        raise SeedError(f"max_depth must be between 0 and {MAX_DEPTH}")
    if not 1 <= pages <= MAX_PAGES:
        raise SeedError(f"max_pages must be between 1 and {MAX_PAGES:,}")
    words = _clean_focus(focus)
    reach = L.reach_of(scope, list(starts))

    async def run(conn):
        seed_id = await conn.fetchval(
            """INSERT INTO sb_crawl_seeds (label, scope, max_depth, max_pages, focus, reach, added_by)
               VALUES ($1, $2, $3, $4, $5::text[], $6::text[], $7::uuid) RETURNING seed_id""",
            label, scope, depth, pages, words, reach, added_by)
        n = await _enqueue(conn, seed_id, list(starts.items()), 0, restart=True)
        return seed_id, n

    seed_id, n = await _retrying(run)
    logger.info(f"crawler: seed {seed_id} added ({scope}, {len(starts)} starting addresses)")
    return {"seed_id": seed_id, "label": label, "scope": scope, "max_depth": depth,
            "max_pages": pages, "focus": words, "reach": reach,
            "starting_addresses": len(starts), "on_the_list": n}


# ------------------------------------------------------------------ the bots' side

async def claim(n: int) -> list[dict]:
    """Up to n pages for this process's bots: one per site, only from sites with no page of ours
    in flight, the sites whose turn came longest ago first. Each page is locked as it is taken
    and comes with its seed's settings as they are at that moment. Taking a page pushes the
    site's next turn out by the pace interval, so no other bot anywhere takes the same site."""
    if n <= 0:
        return []
    interval = _host_interval()

    async def run(conn):
        hosts = await conn.fetch(
            """SELECT h.host FROM sb_crawl_hosts h
                WHERE h.queued > 0 AND h.next_at <= now()
                  AND NOT EXISTS (SELECT 1 FROM sb_crawl_frontier t
                                   WHERE t.host = h.host AND t.state = 'taken')
                ORDER BY h.next_at LIMIT $1 FOR UPDATE SKIP LOCKED""", int(n))
        if not hosts:
            return []
        names = [r["host"] for r in hosts]
        # Two statements on purpose. Inside an UPDATE ... FROM, Postgres may run the picking
        # subquery again for every row it updates; FOR UPDATE then passes over the rows this
        # same command already took, so LIMIT 1 per site would hand out every page of the site.
        picked = await conn.fetch(
            """SELECT x.page_id FROM unnest($1::text[]) AS h(host)
                 CROSS JOIN LATERAL (
                       SELECT page_id FROM sb_crawl_frontier
                        WHERE host = h.host AND state = 'queued'
                        ORDER BY depth, turn, page_id LIMIT 1
                        FOR UPDATE SKIP LOCKED) x""", names)
        taken = await conn.fetch(
            """UPDATE sb_crawl_frontier
                  SET state = 'taken', attempts = attempts + 1,
                      lease_until = now() + make_interval(secs => $2::float8)
                WHERE page_id = ANY($1::bigint[]) AND state = 'queued'
            RETURNING page_id, url, host, seed_id, depth, kind, attempts""",
            [r["page_id"] for r in picked], float(LEASE_S))
        rows = [dict(r) for r in taken]
        seeds = {r["seed_id"]: r for r in await conn.fetch(
            "SELECT seed_id, scope, max_depth, focus, reach FROM sb_crawl_seeds "
            "WHERE seed_id = ANY($1::bigint[])", list({r["seed_id"] for r in rows}))}
        for r in rows:
            s = seeds.get(r["seed_id"])
            if s:
                r.update(scope=s["scope"], max_depth=s["max_depth"], focus=list(s["focus"]),
                         reach=list(s["reach"]))
        rows = [r for r in rows if "scope" in r]
        got = [r["host"] for r in rows]
        # A site whose count said "waiting" but had nothing is put right here.
        await conn.execute(
            """UPDATE sb_crawl_hosts
                  SET queued = CASE WHEN host = ANY($1::text[]) THEN GREATEST(queued - 1, 0) ELSE 0 END,
                      next_at = CASE WHEN host = ANY($1::text[])
                                     THEN now() + make_interval(secs => $3::float8) ELSE next_at END
                WHERE host = ANY($2::text[])""", got, names, interval)
        return rows

    return await _retrying(run)


def _note(note: Optional[str]) -> Optional[str]:
    return None if note is None else str(note)[:NOTE_MAX]


async def finish(page_id: int, host: str, state: str, *, status: Optional[int] = None,
                 note: Optional[str] = None, hold_s: Optional[float] = None) -> None:
    """Record a page's outcome. hold_s: the site's own pace (its Crawl-delay) when that is longer
    than the default, so its next page waits as long."""
    if state not in ("done", "gone", "refused", "skipped", "failed"):
        raise ValueError(state)

    async def run(conn):
        await conn.execute(
            """UPDATE sb_crawl_frontier SET state = $2, last_status = $3, note = $4,
                      done_at = now(), lease_until = NULL
                WHERE page_id = $1 AND state = 'taken'""",
            page_id, state, status, _note(note))
        if hold_s:
            await conn.execute(
                "UPDATE sb_crawl_hosts SET next_at = GREATEST(next_at, now() + make_interval(secs => $2::float8)) "
                "WHERE host = $1", host, float(hold_s))

    await _retrying(run)


async def retry(page_id: int, host: str, delay_s: float, *, count: bool = True,
                note: Optional[str] = None) -> str:
    """Put a taken page back for later, behind the site's other waiting pages. count=False when
    no request reached the site (its pace, or the clock was unreachable), so it does not use up
    one of the page's attempts. After MAX_ATTEMPTS counted tries the page is marked failed. A
    page of a seed paused meanwhile goes back held. Returns the new state."""
    async def run(conn):
        state = await conn.fetchval(
            """UPDATE sb_crawl_frontier f
                  SET state = CASE WHEN $2 AND f.attempts >= $3 THEN 'failed'
                                   WHEN s.paused THEN 'held' ELSE 'queued' END,
                      attempts = CASE WHEN $2 THEN f.attempts ELSE GREATEST(f.attempts - 1, 0) END,
                      turn = f.turn + 1,
                      done_at = CASE WHEN $2 AND f.attempts >= $3 THEN now() ELSE NULL END,
                      lease_until = NULL, note = $4
                 FROM sb_crawl_seeds s
                WHERE f.page_id = $1 AND f.state = 'taken' AND s.seed_id = f.seed_id
            RETURNING f.state""", page_id, bool(count), MAX_ATTEMPTS, _note(note))
        if state == "queued":
            await conn.execute(
                """INSERT INTO sb_crawl_hosts AS h (host, queued, next_at)
                   VALUES ($1, 1, now() + make_interval(secs => $2::float8))
                   ON CONFLICT (host) DO UPDATE
                      SET queued = h.queued + 1,
                          next_at = GREATEST(h.next_at, EXCLUDED.next_at)""", host, float(delay_s))
        return state or "gone"

    return await _retrying(run)


async def sweep(batch: int = 1000) -> int:
    """Pages whose bot stopped before finishing (its process died) go back on the list once
    their lease runs out (held, if their seed was paused meanwhile); after MAX_ATTEMPTS they are
    marked failed. Returns how many moved."""
    async def run(conn):
        rows = await conn.fetch(
            """UPDATE sb_crawl_frontier f
                  SET state = CASE WHEN f.attempts >= $1 THEN 'failed'
                                   WHEN s.paused THEN 'held' ELSE 'queued' END,
                      done_at = CASE WHEN f.attempts >= $1 THEN now() ELSE NULL END,
                      note = CASE WHEN f.attempts >= $1 THEN 'its bot stopped before finishing'
                                  ELSE f.note END,
                      lease_until = NULL
                 FROM sb_crawl_seeds s
                WHERE s.seed_id = f.seed_id
                  AND f.page_id IN (SELECT page_id FROM sb_crawl_frontier
                                     WHERE state = 'taken' AND lease_until < now()
                                     ORDER BY page_id LIMIT $2 FOR UPDATE SKIP LOCKED)
            RETURNING f.host, f.state""", MAX_ATTEMPTS, int(batch))
        await _bump_hosts(conn, _tally(r["host"] for r in rows if r["state"] == "queued"))
        await conn.execute("DELETE FROM sb_crawl_workers WHERE seen_at < now() - interval '1 day'")
        return len(rows)

    return await _retrying(run)


# ------------------------------------------------------------------ the operator's side

async def _move(seed_id: int, from_state: str, to_state: str, sign: int) -> int:
    async def run(conn):
        rows = await conn.fetch(
            """UPDATE sb_crawl_frontier SET state = $3
                WHERE page_id IN (SELECT page_id FROM sb_crawl_frontier
                                   WHERE seed_id = $1 AND state = $2 ORDER BY page_id FOR UPDATE)
            RETURNING host""", seed_id, from_state, to_state)
        counts = {h: sign * n for h, n in _tally(r["host"] for r in rows).items()}
        await _bump_hosts(conn, counts)
        return len(rows)
    return await _retrying(run)


async def set_paused(seed_id: int, paused: bool) -> Optional[dict]:
    """Pause a seed (its waiting pages are held) or resume it. None when there is no such seed."""
    found = await (await pool()).fetchval(
        "UPDATE sb_crawl_seeds SET paused = $2 WHERE seed_id = $1 RETURNING seed_id",
        seed_id, bool(paused))
    if found is None:
        return None
    if paused:
        moved = await _move(seed_id, "queued", "held", -1)
    else:
        moved = await _move(seed_id, "held", "queued", +1)
    return {"seed_id": seed_id, "paused": bool(paused), "pages_moved": moved}


async def remove_seed(seed_id: int) -> bool:
    """Forget a seed and its to-do list. Pages already kept stay in the index."""
    async def run(conn):
        gone = await conn.fetchval("SELECT seed_id FROM sb_crawl_seeds WHERE seed_id = $1 FOR UPDATE",
                                   seed_id)
        if gone is None:
            return False
        rows = await conn.fetch("DELETE FROM sb_crawl_frontier WHERE seed_id = $1 RETURNING host, state",
                                seed_id)
        await conn.execute("DELETE FROM sb_crawl_seeds WHERE seed_id = $1", seed_id)
        await _bump_hosts(conn, {h: -n for h, n in _tally(r["host"] for r in rows
                                                         if r["state"] == "queued").items()})
        return True
    return await _retrying(run)


_RECOUNT_LOCK = 0x5EA2C4A2


async def recount() -> int:
    """Put every site's count of waiting pages right (one process at a time). The counts are
    kept in step as pages move; this repairs any that drifted. Returns how many it changed."""
    async def run(conn):
        if not await conn.fetchval("SELECT pg_try_advisory_xact_lock($1)", _RECOUNT_LOCK):
            return 0
        fixed = await conn.fetch(
            """UPDATE sb_crawl_hosts h SET queued = COALESCE(c.n, 0)
                 FROM sb_crawl_hosts h2
                 LEFT JOIN (SELECT host, count(*)::int AS n FROM sb_crawl_frontier
                             WHERE state = 'queued' GROUP BY host) c ON c.host = h2.host
                WHERE h.host = h2.host AND h.queued <> COALESCE(c.n, 0)
            RETURNING h.host""")
        missing = await conn.fetch(
            """INSERT INTO sb_crawl_hosts (host, queued)
               SELECT host, count(*)::int FROM sb_crawl_frontier f WHERE state = 'queued'
                  AND NOT EXISTS (SELECT 1 FROM sb_crawl_hosts h WHERE h.host = f.host)
                GROUP BY host
               ON CONFLICT (host) DO NOTHING RETURNING host""")
        return len(fixed) + len(missing)
    return await _retrying(run)


async def list_seeds(limit: int = 200) -> list[dict]:
    p = await pool()
    seeds = await p.fetch(
        """SELECT seed_id, label, scope, max_depth, max_pages, focus, reach, pages_queued, paused,
                  created_at FROM sb_crawl_seeds ORDER BY seed_id DESC LIMIT $1""",
        max(1, min(int(limit), 1000)))
    ids = [s["seed_id"] for s in seeds]
    counts: dict[int, dict[str, int]] = {}
    for r in await p.fetch(
            "SELECT seed_id, state, count(*)::int AS n FROM sb_crawl_frontier "
            "WHERE seed_id = ANY($1::bigint[]) GROUP BY seed_id, state", ids):
        counts.setdefault(r["seed_id"], {})[r["state"]] = r["n"]
    out = []
    for s in seeds:
        d = dict(s)
        d["created_at"] = s["created_at"].isoformat()
        d["focus"], d["reach"] = list(s["focus"]), list(s["reach"])
        d["pages"] = {k: counts.get(s["seed_id"], {}).get(k, 0) for k in STATES}
        out.append(d)
    return out


async def recent(limit: int = 50, seed_id: Optional[int] = None) -> list[dict]:
    p = await pool()
    rows = await p.fetch(
        """SELECT url, seed_id, depth, kind, state, last_status, note, done_at
             FROM sb_crawl_frontier
            WHERE done_at IS NOT NULL AND ($2::bigint IS NULL OR seed_id = $2)
            ORDER BY done_at DESC LIMIT $1""", max(1, min(int(limit), 500)), seed_id)
    return [{**dict(r), "done_at": r["done_at"].isoformat()} for r in rows]


async def heartbeat(worker_id: str, machine: str, role: str, bots: int, busy: int, pages: int,
                    clock: str = "") -> None:
    await (await pool()).execute(
        """INSERT INTO sb_crawl_workers (worker_id, machine, role, bots, busy, pages, clock)
           VALUES ($1, $2, $3, $4, $5, $6, $7)
           ON CONFLICT (worker_id) DO UPDATE SET bots = EXCLUDED.bots, busy = EXCLUDED.busy,
                 pages = EXCLUDED.pages, clock = EXCLUDED.clock, seen_at = now()""",
        worker_id[:100], machine[:200], role, int(bots), int(busy), int(pages), clock[:20])


async def worker_gone(worker_id: str) -> None:
    await (await pool()).execute("DELETE FROM sb_crawl_workers WHERE worker_id = $1", worker_id)


async def pages_done_since(hours: float) -> int:
    return int(await (await pool()).fetchval(
        "SELECT count(*) FROM sb_crawl_frontier WHERE done_at > now() - make_interval(secs => $1::float8)",
        float(hours) * 3600) or 0)


async def status() -> dict:
    """The whole crawl at a glance: pages by state, sites waiting, pages per hour, and every
    crawler process seen in the last two minutes with its bots."""
    p = await pool()
    by_state = {r["state"]: r["n"] for r in await p.fetch(
        "SELECT state, count(*)::int AS n FROM sb_crawl_frontier GROUP BY state")}
    sites = await p.fetchval("SELECT count(*) FROM sb_crawl_hosts WHERE queued > 0")
    workers = await p.fetch(
        """SELECT worker_id, machine, role, bots, busy, pages, clock, started_at, seen_at
             FROM sb_crawl_workers WHERE seen_at > now() - interval '2 minutes'
            ORDER BY role, machine, worker_id""")
    clocks = {w["clock"] for w in workers if w["clock"]}
    return {
        "pages": {k: by_state.get(k, 0) for k in STATES},
        "sites_waiting": int(sites or 0),
        "pages_last_hour": await pages_done_since(1),
        "pages_last_day": await pages_done_since(24),
        "workers": [{**dict(w), "started_at": w["started_at"].isoformat(),
                     "seen_at": w["seen_at"].isoformat()} for w in workers],
        "bots_running": sum(int(w["bots"]) for w in workers),
        # Processes on different clocks do not share one pace per site (docs/crawler.md).
        "clocks_agree": len(clocks) <= 1 and "local" not in clocks or len(workers) <= 1,
    }
