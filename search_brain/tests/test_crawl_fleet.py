"""The bots at any size (crawl_clock.py, crawl_frontier.py, crawler.py, docs/crawler.md): the
operator says where they start and how far they go; any number of bots in any number of
processes share one to-do list and one per-site clock, so more bots never means more requests to
one site.

The link and sitemap tests need nothing. The clock tests need TEST_REDIS_URL and/or
TEST_POSTGRES_URL; the to-do list, bots and controls need TEST_POSTGRES_URL (a fresh database is
made for this file), and the controls also TEST_REDIS_URL."""
from __future__ import annotations

import asyncio
import gzip
import os
import pathlib
import secrets
import time
from urllib.parse import urlsplit, urlunsplit

import httpx
import pytest

import crawl_clock
import crawl_links as L
import crawl_policy as C
from config import get_settings

PG = os.environ.get("TEST_POSTGRES_URL")
REDIS = os.environ.get("TEST_REDIS_URL")
needs_pg = pytest.mark.skipif(not PG, reason="needs TEST_POSTGRES_URL")
needs_redis = pytest.mark.skipif(not REDIS, reason="needs TEST_REDIS_URL")


@pytest.fixture(autouse=True)
def _polite_defaults(monkeypatch):
    C._robots.clear()
    C._robots_loading.clear()
    crawl_clock.use(crawl_clock.LocalClock())

    async def public(_url):
        return True
    monkeypatch.setattr(C, "_public", public)
    monkeypatch.setattr(C, "MIN_INTERVAL_FLOOR_S", 0.0)
    monkeypatch.setattr(get_settings(), "crawl_min_interval_seconds", 0.0)
    C._transport = httpx.MockTransport(lambda req: httpx.Response(404))   # no robots.txt anywhere
    yield
    C._transport = None
    crawl_clock.use(None)


# ------------------------------------------------------------------ addresses and links

def test_normalize_gives_one_spelling_per_page():
    assert L.normalize("HTTPS://Example.COM:443/a?b=1#top") == "https://example.com/a?b=1"
    assert L.normalize("http://example.com:80") == "http://example.com/"
    assert L.normalize("https://example.com:8443/x") == "https://example.com:8443/x"
    assert L.normalize("/b", "https://example.com/a/") == "https://example.com/b"
    assert L.normalize("https://bücher.example/") == "https://xn--bcher-kva.example/"


@pytest.mark.parametrize("bad", [
    "javascript:alert(1)", "mailto:someone@example.com", "ftp://example.com/", "file:///etc/passwd",
    "https://user:pw@example.com/", "https://user@example.com/", "https://exa mple.com/",
    "https://example.com/\x00", "https://example.com/" + "a" * 2100, "https://:80/", "",
])
def test_normalize_refuses_what_is_not_a_fetchable_page(bad):
    assert L.normalize(bad) is None


def test_links_follow_the_base_and_skip_nofollow_and_files():
    html = """<html><head><base href="https://cdn.example.com/docs/"></head><body>
      <a href="intro">Intro</a> <a href='intro#part2'>again</a>
      <a href=/about>About</a> <a rel="nofollow ugc" href="/paid">Paid</a>
      <a href="/logo.png">logo</a> <a href="/style.css">css</a>
      <a href="mailto:x@example.com">mail</a> <a href="https://other.example/x?a=1&amp;b=2">x</a>
      <a>no href</a></body></html>"""
    assert L.links_in_html(html, "https://example.com/page") == [
        "https://cdn.example.com/docs/intro", "https://cdn.example.com/about",
        "https://other.example/x?a=1&b=2"]


def test_links_are_capped_per_page():
    html = "".join(f'<a href="/p{i}">p</a>' for i in range(2000))
    assert len(L.links_in_html(html, "https://example.com/")) == L.LINKS_PER_PAGE


@pytest.mark.parametrize("meta,expect", [
    ('<meta name="robots" content="noindex, follow">', {"noindex"}),
    ('<meta name="ROBOTS" content="NOFOLLOW">', {"nofollow"}),
    ('<meta name="robots" content="none">', {"noindex", "nofollow"}),
    ('<meta name="NeuraSearchBot" content="noindex">', {"noindex"}),
    ('<meta name="googlebot" content="noindex,nofollow">', set()),        # not addressed to us
    ('<meta content="noindex" name="robots">', {"noindex"}),
])
def test_robots_meta(meta, expect):
    assert L.robots_meta(f"<html><head>{meta}</head></html>") == expect


def test_addresses_in_pasted_text():
    text = ("Our sites: https://www.example.com/, and (https://docs.example.com/guide). "
            "Feed at https://blog.example.com/feed.xml; also https://www.example.com/ again.")
    assert L.urls_in_text(text) == ["https://www.example.com/", "https://docs.example.com/guide",
                                    "https://blog.example.com/feed.xml"]


def test_reach_of_each_scope():
    site = L.reach_of("site", ["https://www.example.com/a/b"])
    assert site == ["example.com"]
    for ok in ("https://example.com/x", "https://www.example.com/", "https://docs.example.com/y"):
        assert L.in_reach("site", site, ok)
    for no in ("https://evil-example.com/", "https://example.com.evil.net/", "https://other.org/"):
        assert not L.in_reach("site", site, no)
    sec = L.reach_of("section", ["https://www.example.com/docs/guide.html"])
    assert sec == ["example.com/docs/"]
    assert L.in_reach("section", sec, "https://example.com/docs/api/x")
    assert not L.in_reach("section", sec, "https://example.com/blog/x")
    assert not L.in_reach("section", sec, "https://docs.example.com/docs/x")
    assert not L.in_reach("section", sec, "https://example.com/docs-old/x")
    assert L.in_reach("web", [], "https://anything.example/")


def test_lists_are_recognised_by_address():
    for u in ("https://example.com/sitemap.xml", "https://example.com/s.xml.gz",
              "https://example.com/feed", "https://example.com/blog/rss/", "https://example.com/a.atom"):
        assert L.looks_like_list(u), u
    for u in ("https://example.com/", "https://example.com/feedback", "https://example.com/rss-news"):
        assert not L.looks_like_list(u), u


def test_parse_sitemap_index_urlset_rss_and_atom():
    idx = """<?xml version="1.0"?><sitemapindex xmlns="x"><sitemap><loc>https://example.com/s1.xml</loc></sitemap>
             <sitemap><loc> https://example.com/s2.xml.gz </loc></sitemap></sitemapindex>"""
    assert L.parse_list(idx, "https://example.com/sitemap.xml") == (
        [], ["https://example.com/s1.xml", "https://example.com/s2.xml.gz"])
    urlset = """<urlset><url><loc>https://example.com/a?x=1&amp;y=2</loc></url>
                <url><loc><![CDATA[https://example.com/b]]></loc></url><url><loc>javascript:x</loc></url></urlset>"""
    assert L.parse_list(urlset, "https://example.com/s.xml") == (
        ["https://example.com/a?x=1&y=2", "https://example.com/b"], [])
    rss = "<rss><channel><link>https://example.com/</link><item><title>t</title><link>https://example.com/post1</link></item></channel></rss>"
    assert L.parse_list(rss, "https://example.com/feed")[0] == ["https://example.com/post1"]
    atom = """<feed><entry><link rel="replies" href="https://example.com/c"/><link href="https://example.com/e1"/></entry>
              <entry><link rel="alternate" href="/e2"/></entry></feed>"""
    assert L.parse_list(atom, "https://example.com/a.atom")[0] == ["https://example.com/e1", "https://example.com/e2"]


def test_a_gzip_bomb_stops_at_the_limit():
    bomb = gzip.compress(b"<urlset>" + b" " * 5_000_000)
    assert len(L.unpack(bomb, limit=1_000_000)) == 1_000_000
    assert L.unpack(b"\x1f\x8bnot gzip") == b""
    assert L.unpack(b"<urlset/>") == b"<urlset/>"


# ------------------------------------------------------------------ the page reader's new answers

def _reader(monkeypatch, answers: list, calls: list):
    from clients import firecrawl as F

    def firecrawl_api(request: httpx.Request) -> httpx.Response:
        import json
        calls.append(json.loads(request.content))
        return httpx.Response(200, json=answers.pop(0))
    real = httpx.AsyncClient

    def client(*a, **kw):
        if kw.get("transport") is None:
            kw["transport"] = httpx.MockTransport(firecrawl_api)
        return real(*a, **kw)
    monkeypatch.setattr(F.httpx, "AsyncClient", client)

    async def no_rung(_d):
        return None

    async def no_set(_d, _r):
        return None
    monkeypatch.setattr(F, "_rung_get", no_rung)
    monkeypatch.setattr(F, "_rung_set", no_set)
    F._SCRAPE_SEM = F._RENDER_SEM = None
    return F


_TEXT = "A real paragraph of text that a person wrote, with several sentences in it. " * 8


def _fc(md: str, raw: str, status: int = 200, url: str = "https://site.example/a") -> dict:
    return {"success": True, "data": {"markdown": md, "html": "", "rawHtml": raw,
                                      "metadata": {"statusCode": status, "url": url, "title": "t"}}}


def test_reader_returns_links_and_a_noindex_page_is_never_kept(monkeypatch):
    raw = '<head><meta name="robots" content="noindex"></head><a href="/next">n</a>'
    calls: list = []
    F = _reader(monkeypatch, [_fc(_TEXT, raw), _fc(_TEXT, raw)], calls)
    report: dict = {}
    assert asyncio.run(F.scrape("https://site.example/a", report=report)) is None
    assert report["why"] == "noindex" and len(calls) == 1                     # and no browser render
    page = asyncio.run(F.scrape("https://site.example/a", keep_noindex=True))
    assert page["noindex"] and page["markdown"] == "" and page["links"] == ["https://site.example/next"]


def test_reader_gives_no_links_for_a_nofollow_page(monkeypatch):
    raw = '<head><meta name="robots" content="nofollow"></head><a href="/next">n</a>'
    F = _reader(monkeypatch, [_fc(_TEXT, raw)], [])
    page = asyncio.run(F.scrape("https://site.example/a"))
    assert page["markdown"] and page["links"] == [] and page["nofollow"]


def test_reader_resolves_links_against_where_it_landed(monkeypatch):
    F = _reader(monkeypatch, [_fc(_TEXT, '<a href="b">b</a>', url="https://site.example/dir/a")], [])
    page = asyncio.run(F.scrape("https://site.example/old"))
    assert page["links"] == ["https://site.example/dir/b"]


def test_reader_reports_why_a_page_did_not_come_back(monkeypatch):
    C._transport = httpx.MockTransport(lambda req: httpx.Response(
        200, text="User-agent: *\nDisallow: /private\n") if req.url.path == "/robots.txt" else httpx.Response(404))
    calls: list = []
    F = _reader(monkeypatch, [_fc("", "", status=404, url="https://site.example/gone")], calls)
    r1: dict = {}
    assert asyncio.run(F.scrape("https://site.example/private/x", report=r1)) is None
    assert r1["why"] == C.ROBOTS_NO and calls == []
    r2: dict = {}
    assert asyncio.run(F.scrape("https://site.example/gone", report=r2)) is None
    assert r2["why"] == "gone" and r2["status"] == 404 and r2["fetched"]


# ------------------------------------------------------------------ the per-site clock

def test_auto_clock_follows_the_infrastructure(monkeypatch):
    monkeypatch.setattr(get_settings(), "crawl_clock", "auto")
    monkeypatch.setattr(get_settings(), "redis_url", "redis://redis:6379")
    assert crawl_clock.choice() == "redis"
    monkeypatch.setattr(get_settings(), "redis_url", "")
    assert crawl_clock.choice() == "postgres"
    monkeypatch.setattr(get_settings(), "crawl_clock", "LOCAL")
    assert crawl_clock.choice() == "local"


def test_a_bad_clock_name_is_refused(monkeypatch):
    from config import startup_problems
    monkeypatch.setattr(get_settings(), "crawl_clock", "memcached")
    assert any("CRAWL_CLOCK" in p for p in startup_problems(get_settings()))
    crawl_clock.use(None)
    with pytest.raises(ValueError):
        crawl_clock.get()


async def _many_turns(clocks, host: str, interval: float, n: int) -> list[float]:
    """n bots spread over the given clocks all ask for the same site at once. Returns when each
    would start its request (when the store answered, plus the wait it was given). Connections
    are opened first, as in a running crawler, so a slow first connect is not counted."""
    await asyncio.gather(*[clocks[i % len(clocks)].take_turn(f"warm{i}.example", 0, 1) for i in range(n)])

    async def one(i):
        wait = await clocks[i % len(clocks)].take_turn(host, interval, 1000)
        return time.monotonic() + wait
    return sorted(await asyncio.gather(*[one(i) for i in range(n)]))


def _spaced(starts: list[float], interval: float, slack: float = 0.05) -> bool:
    """Consecutive requests at least the interval apart, give or take the store's answer time."""
    return all(b - a >= interval - slack for a, b in zip(starts, starts[1:]))


@needs_redis
def test_redis_clock_gives_every_bot_its_own_slot_across_processes():
    import redis.asyncio as redis

    async def go():
        a = crawl_clock.RedisClock(redis.from_url(REDIS, decode_responses=True))   # process 1
        b = crawl_clock.RedisClock(redis.from_url(REDIS, decode_responses=True))   # process 2
        host = f"site-{secrets.token_hex(4)}.example"
        starts = await _many_turns([a, b], host, 0.2, 12)
        too_far = await a.take_turn(host, 0.2, 0.5)
        assert await b.strike(host) == 1 and await a.strike(host) == 2
        await a.clear(host)
        assert await b.strike(host) == 1
        other = f"slow-{secrets.token_hex(4)}.example"
        await a.push_back(other, 30)
        later = await b.take_turn(other, 1, 1000)
        return starts, too_far, later
    starts, too_far, later = asyncio.run(go())
    assert _spaced(starts, 0.2) and starts[-1] - starts[0] >= 11 * 0.2 - 0.05
    assert too_far is None
    assert 28 < later <= 30.5


@needs_redis
def test_an_unreachable_redis_clock_means_no_fetch():
    import redis.asyncio as redis
    crawl_clock.use(crawl_clock.RedisClock(redis.from_url("redis://127.0.0.1:1", socket_connect_timeout=0.5)))
    assert asyncio.run(C.admit("https://site.example/a")) == C.CLOCK_NO


# ------------------------------------------------------------------ a fresh database for this file

@pytest.fixture(scope="module")
def fresh_pg():
    if not PG:
        pytest.skip("needs TEST_POSTGRES_URL")
    import asyncpg
    name = "crawl_" + secrets.token_hex(4)
    u = urlsplit(PG)
    dsn = urlunsplit((u.scheme, u.netloc, "/" + name, u.query, u.fragment))

    async def make():
        admin = await asyncpg.connect(PG)
        await admin.execute(f'CREATE DATABASE "{name}"')
        await admin.close()
    asyncio.run(make())
    with pytest.MonkeyPatch.context() as mp:
        _point_at(mp, dsn)

        async def schema():
            import database
            import schema_migrations
            import accounts
            try:
                await schema_migrations.apply_pending()
                await accounts.ensure_schema()
            finally:
                if database._pool is not None:
                    await database._pool.close()
                database._pool = None
        asyncio.run(schema())
    yield dsn

    async def drop():
        admin = await asyncpg.connect(PG)
        await admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        await admin.close()
    asyncio.run(drop())


def _point_at(mp, dsn: str) -> None:
    import database
    s = get_settings()
    mp.setattr(s, "postgres_url", dsn)
    mp.setattr(s, "database_url", "")
    mp.setattr(s, "brain_database_url", "")
    database._pool = database._knowledge_pool = None


@pytest.fixture
def pg(fresh_pg, monkeypatch):
    """Every test starts with an empty to-do list. Use pg(fn) to run fn() on a fresh loop."""
    import crawl_frontier as F
    import database
    _point_at(monkeypatch, fresh_pg)

    def run(fn, *args):
        async def wrapped():
            F._pool = F._pool_lock = None
            database._pool = None
            try:
                return await fn(*args)
            finally:
                await F.close()
                if database._pool is not None:
                    await database._pool.close()
                database._pool = None
        return asyncio.run(wrapped())

    async def empty():
        p = await F.pool()
        await p.execute("TRUNCATE sb_crawl_seeds, sb_crawl_frontier, sb_crawl_hosts, sb_crawl_workers, "
                        "sb_crawl_clock RESTART IDENTITY CASCADE")
    run(empty)
    return run


@needs_pg
def test_postgres_clock_gives_every_bot_its_own_slot(pg):
    async def go():
        a, b = crawl_clock.PostgresClock(), crawl_clock.PostgresClock()
        starts = await _many_turns([a, b], "site.example", 0.2, 12)
        too_far = await a.take_turn("site.example", 0.2, 0.5)
        assert await a.strike("busy.example") == 1 and await b.strike("busy.example") == 2
        await a.clear("busy.example")
        assert await b.strike("busy.example") == 1
        await a.push_back("slow.example", 30)
        later = await b.take_turn("slow.example", 1, 1000)
        return starts, too_far, later
    starts, too_far, later = pg(go)
    assert _spaced(starts, 0.2) and too_far is None and 28 < later <= 30.5


@needs_pg
def test_an_unreachable_postgres_clock_means_no_fetch(pg, monkeypatch):
    import crawl_frontier as F
    monkeypatch.setattr(get_settings(), "postgres_url", "postgresql://nobody:x@127.0.0.1:1/none")
    crawl_clock.use(crawl_clock.PostgresClock())

    async def go():
        F._pool = F._pool_lock = None
        return await C.admit("https://site.example/a")
    assert asyncio.run(go()) == C.CLOCK_NO


@needs_pg
def test_backoff_on_a_shared_clock_reaches_the_other_processes(pg):
    async def go():
        crawl_clock.use(crawl_clock.PostgresClock())
        C.note_status("https://busy.example/x", 429, "120")
        await asyncio.gather(*list(C._pending))
        other = crawl_clock.PostgresClock()                       # another process
        return await other.take_turn("busy.example", 1, 1000)
    assert pg(go) > 100


# ------------------------------------------------------------------ the to-do list

@needs_pg
def test_a_seed_needs_real_addresses(pg):
    import crawl_frontier as F
    for kwargs in ({}, {"links": ["not a url"]}, {"links": ["https://x.example/"], "scope": "planet"},
                   {"text": "no links here"}, {"links": ["https://x.example/"], "max_pages": 0},
                   {"links": ["https://x.example/"], "max_depth": 99},
                   {"links": ["https://x.example/"], "focus": [f"w{i}" for i in range(51)]},
                   {"links": ["https://x.example/"], "focus": ["w" * 101]}):
        with pytest.raises(F.SeedError):
            pg(lambda: F.add_seed(**kwargs))


@needs_pg
def test_seed_from_text_finds_pages_and_lists(pg):
    import crawl_frontier as F

    async def go():
        out = await F.add_seed(text="see https://www.example.com/ and https://www.example.com/sitemap.xml "
                                    "or https://blog.example.com/feed", scope="site", label="Example")
        rows = await (await F.pool()).fetch("SELECT url, kind, depth, state FROM sb_crawl_frontier ORDER BY url")
        return out, [tuple(r) for r in rows]
    out, rows = pg(go)
    assert out["reach"] == ["example.com"] and out["on_the_list"] == 3 and out["max_depth"] == 10
    assert rows == [("https://blog.example.com/feed", "list", 0, "queued"),
                    ("https://www.example.com/", "page", 0, "queued"),
                    ("https://www.example.com/sitemap.xml", "list", 0, "queued")]


@needs_pg
def test_claim_takes_one_page_per_site_longest_waiting_first(pg, monkeypatch):
    import crawl_frontier as F
    monkeypatch.setattr(get_settings(), "crawl_min_interval_seconds", 5.0)

    async def go():
        big = [f"https://big.example/p{i}" for i in range(50)]
        small = [f"https://s{i}.example/" for i in range(5)]
        await F.add_seed(links=big + small, scope="web")
        first = await F.claim(20)
        second = await F.claim(20)                 # every site was just taken: nothing is due
        return first, second
    first, second = pg(go)
    hosts = [p["host"] for p in first]
    assert len(first) == 6 and len(set(hosts)) == 6 and second == []


@needs_pg
def test_one_claim_never_hands_out_two_pages_of_a_site(pg):
    """Whatever plan Postgres picks: with statistics, with many pages per site."""
    import crawl_frontier as F

    async def go():
        await F.add_seed(links=[f"https://{h}.example/p{i}" for h in ("one", "two") for i in range(40)],
                         scope="page")
        p = await F.pool()
        db = await p.fetchval("SELECT current_database()")
        got = []
        # Each join method Postgres might choose, one after another (new connections pick it up).
        for setting in ("", "enable_hashjoin", "enable_mergejoin"):
            if setting:
                await p.execute(f'ALTER DATABASE "{db}" SET {setting} = off')
            await F.close()
            p = await F.pool()
            await p.execute("ANALYZE sb_crawl_frontier; ANALYZE sb_crawl_hosts")
            await p.execute("UPDATE sb_crawl_hosts SET next_at = now() - interval '1 second'")
            await p.execute("UPDATE sb_crawl_frontier SET state = 'queued' WHERE state = 'taken'")
            got.append([r["host"] for r in await F.claim(10)])
        await p.execute(f'ALTER DATABASE "{db}" RESET ALL')
        return got
    for hosts in pg(go):
        assert sorted(hosts) == ["one.example", "two.example"], hosts


@needs_pg
def test_two_processes_never_take_the_same_page(pg):
    import crawl_frontier as F

    async def go():
        await F.add_seed(links=[f"https://h{i}.example/" for i in range(60)], scope="web")
        a, b = await asyncio.gather(F.claim(40), F.claim(40))
        return [p["page_id"] for p in a], [p["page_id"] for p in b]
    a, b = pg(go)
    assert len(a) + len(b) == 60 and not set(a) & set(b)


@needs_pg
def test_the_page_budget_and_duplicates(pg):
    import crawl_frontier as F

    async def go():
        s = await F.add_seed(links=["https://example.com/"], scope="site", max_pages=5)
        n1 = await F.enqueue(s["seed_id"], [(f"https://example.com/p{i}", "page") for i in range(3)], 1)
        n2 = await F.enqueue(s["seed_id"], [("https://example.com/p0", "page"), ("https://example.com/p9", "page"),
                                            ("https://example.com/p8", "page"), ("https://example.com/p7", "page")], 1)
        queued = await (await F.pool()).fetchval("SELECT queued FROM sb_crawl_hosts WHERE host='example.com'")
        return n1, n2, queued
    n1, n2, queued = pg(go)
    assert n1 == 3 and n2 == 1 and queued == 5           # p0 was already there and costs nothing


@needs_pg
def test_pause_holds_a_seed_and_remove_forgets_it(pg):
    import crawl_frontier as F

    async def go():
        a = await F.add_seed(links=["https://a.example/"], scope="page")
        b = await F.add_seed(links=["https://b.example/"], scope="page")
        await F.set_paused(a["seed_id"], True)
        while_paused = [p["host"] for p in await F.claim(10)]
        await F.set_paused(a["seed_id"], False)
        await (await F.pool()).execute("UPDATE sb_crawl_hosts SET next_at = now() - interval '1 second'")
        after = [p["host"] for p in await F.claim(10)]
        c = await F.add_seed(links=["https://c.example/x", "https://c.example/y"], scope="page")
        assert await F.remove_seed(c["seed_id"])
        left = await (await F.pool()).fetchval("SELECT queued FROM sb_crawl_hosts WHERE host='c.example'")
        return while_paused, after, left, await F.set_paused(999, True)
    while_paused, after, left, missing = pg(go)
    assert while_paused == ["b.example"] and after == ["a.example"] and left == 0 and missing is None


@needs_pg
def test_a_page_whose_bot_died_comes_back_then_fails(pg):
    import crawl_frontier as F

    async def go():
        await F.add_seed(links=["https://a.example/"], scope="page")
        states = []
        for _ in range(F.MAX_ATTEMPTS):
            await (await F.pool()).execute("UPDATE sb_crawl_hosts SET next_at = now() - interval '1 second'")
            taken = await F.claim(1)
            assert len(taken) == 1
            await (await F.pool()).execute("UPDATE sb_crawl_frontier SET lease_until = now() - interval '1 second'")
            await F.sweep()
            states.append(await (await F.pool()).fetchval("SELECT state FROM sb_crawl_frontier"))
        return states
    assert pg(go) == ["queued", "queued", "failed"]


@needs_pg
def test_a_pace_retry_does_not_use_up_an_attempt(pg):
    import crawl_frontier as F

    async def go():
        await F.add_seed(links=["https://a.example/"], scope="page")
        for _ in range(5):
            await (await F.pool()).execute("UPDATE sb_crawl_hosts SET next_at = now() - interval '1 second'")
            [p] = await F.claim(1)
            await F.retry(p["page_id"], p["host"], 0, count=False)
        return await (await F.pool()).fetchrow("SELECT state, attempts FROM sb_crawl_frontier")
    row = pg(go)
    assert row["state"] == "queued" and row["attempts"] == 0


@needs_pg
def test_naming_a_read_page_again_reads_it_again_under_the_new_seed(pg):
    import crawl_frontier as F

    async def go():
        a = await F.add_seed(links=["https://a.example/"], scope="page")
        [p] = await F.claim(1)
        await F.finish(p["page_id"], p["host"], "done")
        b = await F.add_seed(links=["https://a.example/"], scope="site", max_depth=2)
        row = await (await F.pool()).fetchrow("SELECT seed_id, state, depth FROM sb_crawl_frontier")
        return a["seed_id"], b["seed_id"], dict(row)
    a, b, row = pg(go)
    assert row == {"seed_id": b, "state": "queued", "depth": 0}


# ------------------------------------------------------------------ the bots

import crawler as _crawler_module  # noqa: E402
from clients import firecrawl as _firecrawl_module  # noqa: E402
_REAL_HOLD_FOR = _crawler_module._hold_for
_REAL_SCRAPE = _firecrawl_module.scrape


def _page(links, text=_TEXT, **extra):
    return {"url": "", "title": "t", "markdown": text, "content": text, "status": 200,
            "links": links, "nofollow": False, **extra}


@pytest.fixture
def bots(pg, monkeypatch):
    """The bots with a fake page reader: pages come from PAGES; kept pages are recorded."""
    import crawler
    from clients import firecrawl
    pages: dict[str, dict] = {}
    kept: list[str] = []
    read: list[tuple[str, float]] = []

    async def scrape(url, timeout=30.0, *, report=None, keep_noindex=False, max_wait=None):
        why = await C.admit(url, max_wait=10)           # the real clock still decides
        if why:
            report["why"] = why
            return None
        read.append((url, time.monotonic()))
        C.note_status(url, 200 if url in pages else 404)   # the site's answer, as the real reader reports it
        if url in pages:
            return pages[url]
        report["why"] = "gone"
        return None

    async def keep(url, page):
        kept.append(url)
        return 3

    async def no_hold(_url):
        return None

    async def no_sitemaps(_url):
        return []
    monkeypatch.setattr(firecrawl, "scrape", scrape)
    monkeypatch.setattr(crawler, "_keep", keep)
    monkeypatch.setattr(crawler, "_hold_for", no_hold)
    monkeypatch.setattr(C, "sitemaps", no_sitemaps)
    return pg, pages, kept, read


@needs_pg
def test_a_bot_follows_links_only_within_reach(bots):
    import crawl_frontier as F
    import crawler
    pg, pages, kept, _ = bots
    pages["https://example.com/"] = _page(["https://example.com/a", "https://docs.example.com/b",
                                           "https://elsewhere.example/c"])

    async def go():
        await F.add_seed(links=["https://example.com/"], scope="site", max_depth=1)
        [p] = await F.claim(1)
        state = await crawler.handle(p)
        rows = await (await F.pool()).fetch("SELECT url, depth, state, kind FROM sb_crawl_frontier ORDER BY url")
        return state, [tuple(r) for r in rows]
    state, rows = pg(go)
    assert state == "done" and kept == ["https://example.com/"]
    assert rows == [("https://docs.example.com/b", 1, "queued", "page"),
                    ("https://example.com/", 0, "done", "page"),
                    ("https://example.com/a", 1, "queued", "page"),
                    ("https://example.com/sitemap.xml", 0, "queued", "list")]


@needs_pg
def test_depth_focus_noindex_and_nofollow(bots):
    import crawl_frontier as F
    import crawler
    pg, pages, kept, _ = bots
    pages["https://w.example/"] = _page(["https://w.example/on", "https://w.example/off"])
    pages["https://w.example/on"] = _page(["https://w.example/deeper"], text="All about Battery charging. " + _TEXT)
    pages["https://w.example/off"] = _page(["https://w.example/never"], text="Cooking recipes. " + _TEXT)
    pages["https://n.example/"] = _page(["https://n.example/follow-me"], text="", noindex=True)
    pages["https://f.example/"] = _page([], nofollow=True)

    async def go():
        s = await F.add_seed(links=["https://w.example/", "https://n.example/", "https://f.example/"],
                             scope="web", max_depth=1, focus=["battery"])
        out = []
        for _ in range(4):
            await (await F.pool()).execute("UPDATE sb_crawl_hosts SET next_at = now() - interval '1 second'")
            for p in await F.claim(10):
                out.append((p["url"], await crawler.handle(p)))
        rows = {r["url"]: (r["depth"], r["state"], r["note"]) for r in
                await (await F.pool()).fetch("SELECT url, depth, state, note FROM sb_crawl_frontier")}
        return s, rows
    s, rows = pg(go)
    assert "https://w.example/on" in kept and "https://w.example/off" not in kept
    assert "https://w.example/deeper" not in rows and "https://w.example/never" not in rows   # depth 1 is the end
    assert "focus" in rows["https://w.example/off"][2]
    assert "https://n.example/" not in kept and "https://n.example/follow-me" in rows
    assert "not to be indexed" in rows["https://n.example/"][2]


@needs_pg
def test_refusals_are_booked_and_the_pace_is_retried_later(bots, monkeypatch):
    import crawl_frontier as F
    import crawler
    pg, pages, kept, _ = bots
    C._transport = httpx.MockTransport(lambda req: httpx.Response(
        200, text="User-agent: NeuraSearchBot\nDisallow: /\n") if req.url.host == "no.example"
        else httpx.Response(404))

    async def go():
        await F.add_seed(links=["https://no.example/x", "https://gone.example/y"], scope="page")
        states = {p["url"]: await crawler.handle(p) for p in await F.claim(10)}
        crawl_clock.use(crawl_clock.LocalClock())
        await F.add_seed(links=["https://busy.example/z"], scope="page")
        await crawl_clock.get().push_back("busy.example", 60)          # another bot just asked it
        [p] = await F.claim(1)
        states[p["url"]] = await crawler.handle(p)
        row = await (await F.pool()).fetchrow("SELECT state, attempts, note FROM sb_crawl_frontier "
                                              "WHERE url = 'https://busy.example/z'")
        return states, dict(row)
    states, row = pg(go)
    assert states == {"https://no.example/x": "refused", "https://gone.example/y": "gone",
                      "https://busy.example/z": "queued"}
    assert row["attempts"] == 0 and "pace" in row["note"] and kept == []


@needs_pg
def test_a_sitemap_puts_its_pages_on_the_list(bots, monkeypatch):
    import crawl_frontier as F
    import crawler
    pg, *_ = bots
    body = gzip.compress(b"<urlset><url><loc>https://example.com/one</loc></url>"
                         b"<url><loc>https://other.example/two</loc></url>"
                         b"<url><loc>https://example.com/pic.png</loc></url></urlset>")
    C._transport = httpx.MockTransport(lambda req: httpx.Response(200, content=body)
                                       if req.url.path == "/s.xml.gz" else httpx.Response(404))

    async def go():
        await F.add_seed(lists=["https://example.com/s.xml.gz"], scope="page")
        [p] = await F.claim(1)
        state = await crawler.handle(p)
        rows = await (await F.pool()).fetch("SELECT url, kind, state FROM sb_crawl_frontier ORDER BY url")
        return state, [tuple(r) for r in rows]
    state, rows = pg(go)
    assert state == "done"
    assert rows == [("https://example.com/one", "page", "queued"),
                    ("https://example.com/s.xml.gz", "list", "done")]


@needs_pg
def test_two_processes_of_bots_keep_one_pace_per_site(bots, monkeypatch):
    """Two crawler processes with four bots each work through two sites of six pages. Every
    site still gets one request per interval: the to-do list and the shared clock both hold."""
    import crawl_frontier as F
    import crawler
    pg, pages, kept, read = bots
    interval = 0.3
    monkeypatch.setattr(get_settings(), "crawl_min_interval_seconds", interval)
    monkeypatch.setattr(crawler, "_hold_for", _REAL_HOLD_FOR)        # the whole real path
    urls = [f"https://{h}.example/p{i}" for h in ("one", "two") for i in range(6)]
    for u in urls:
        pages[u] = _page([])

    async def fixed(self):
        return 4
    monkeypatch.setattr(crawler.Runner, "target", fixed)

    async def go():
        crawl_clock.use(crawl_clock.PostgresClock())
        await F.add_seed(links=urls, scope="page")
        a, b = crawler.Runner("crawler"), crawler.Runner("crawler")
        t0 = time.monotonic()
        while time.monotonic() - t0 < 15:
            await a.step()
            await b.step()
            await asyncio.sleep(0.02)
            if await (await F.pool()).fetchval(
                    "SELECT count(*) FROM sb_crawl_frontier WHERE state IN ('queued','taken')") == 0:
                break
        await asyncio.gather(*a._tasks, *b._tasks)
        return await (await F.pool()).fetchval("SELECT count(*) FROM sb_crawl_frontier WHERE state = 'done'")
    done = pg(go)
    assert done == 12 and sorted(kept) == sorted(urls)
    for host in ("one.example", "two.example"):
        times = sorted(t for u, t in read if f"//{host}/" in u)
        assert len(times) == 6 and _spaced(times, interval), (host, [round(b - a, 3) for a, b in zip(times, times[1:])])
    both = sorted(t for _u, t in read)
    assert any(abs(x - y) < interval / 2 for x, y in zip(both, both[1:]))   # the two sites at once


def test_bot_numbers_follow_the_operator(monkeypatch):
    import crawler
    cfg = {"enabled": True, "service_bots": 3, "crawler_bots": 20, "max_pages_per_day": 0}

    async def settings():
        return dict(cfg)
    monkeypatch.setattr(crawler, "settings", settings)
    monkeypatch.setattr(get_settings(), "crawl_bots", None)
    service, fleet = crawler.Runner("service"), crawler.Runner("crawler")
    assert asyncio.run(service.target()) == 3 and asyncio.run(fleet.target()) == 20
    cfg["crawler_bots"] = 40                                          # changed while running
    assert asyncio.run(fleet.target()) == 40
    monkeypatch.setattr(get_settings(), "crawl_bots", 7)               # this machine fixes its own
    assert asyncio.run(fleet.target()) == 7
    cfg["enabled"] = False                                            # off means off, everywhere
    assert asyncio.run(fleet.target()) == 0 and asyncio.run(service.target()) == 0


def test_settings_are_checked():
    import crawler
    cur = dict(crawler.CRAWL_DEFAULTS)
    assert crawler.clean_settings({"service_bots": "8", "enabled": None}, cur)["service_bots"] == 8
    for bad in ({"crawler_bots": 257}, {"service_bots": -1}, {"max_pages_per_day": -5},
                {"crawler_bots": "many"}):
        with pytest.raises(ValueError):
            crawler.clean_settings(bad, cur)
    assert "surprise" not in crawler.clean_settings({"surprise": 1}, cur)


# ------------------------------------------------------------------ the operator's controls

@pytest.fixture
def web(fresh_pg, monkeypatch):
    if not REDIS:
        pytest.skip("needs TEST_REDIS_URL")
    import functools
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    import accounts
    import billing
    import clients.redis_client as rc
    import crawl_frontier as F
    import database
    from routers import auth_session, crawl
    _point_at(monkeypatch, fresh_pg)
    monkeypatch.setattr(accounts, "_SCRYPT_N", 2 ** 12)
    app = FastAPI()
    app.include_router(auth_session.router)
    app.include_router(crawl.router)

    async def reset():
        database._pool = None
        F._pool = F._pool_lock = None
        rc._client = None
        billing._setting_cache.clear()
        accounts._mem_counts.clear()
        pool = await database.get_pool()
        await pool.execute("TRUNCATE sb_crawl_seeds, sb_crawl_frontier, sb_crawl_hosts, sb_crawl_workers, "
                           "tenant_members, users, tenants, sb_settings CASCADE")
        await rc.get_client().flushdb()
        tid = await accounts.create_company("Acme")
        await accounts.create_user(email="op@acme.test", full_name="Op", tenant_id=tid, role="owner",
                                   password="correct horse battery staple", is_operator=True)
        await accounts.create_user(email="owner@acme.test", full_name="Ow", tenant_id=tid, role="owner",
                                   password="correct horse battery staple")

    async def close():
        await F.close()
        if database._pool is not None:
            await database._pool.close()
        database._pool = None

    with TestClient(app, base_url="http://testserver") as client:
        client.portal.call(reset)
        client.run = lambda fn, *a: client.portal.call(functools.partial(fn, *a))
        yield client
        client.portal.call(close)


def _sign_in(c, email):
    r = c.post("/brain/auth/login", json={"email": email, "password": "correct horse battery staple"})
    assert r.status_code == 200


def test_only_the_operator_reaches_the_controls(web):
    from routers import crawl
    paths = [(m, r.path.replace("{seed_id}", "1")) for r in crawl.router.routes
             for m in r.methods if not r.path.endswith("/manage")]
    assert len(paths) == 8
    for method, path in paths:                                        # nobody signed in
        assert web.request(method, path, json={}).status_code == 401, path
    _sign_in(web, "owner@acme.test")                                  # a company owner, not the operator
    for method, path in paths:
        assert web.request(method, path, json={}).status_code == 403, path


def test_the_operator_starts_and_steers_the_bots(web):
    _sign_in(web, "op@acme.test")
    r = web.post("/brain/crawl/seeds", json={"text": "start at https://www.example.com/docs/", "scope": "section"})
    assert r.status_code == 200 and r.json()["reach"] == ["example.com/docs/"]
    assert web.post("/brain/crawl/seeds", json={"links": ["https://x.example/"]},
                    headers={"Origin": "https://evil.example"}).status_code == 403
    assert web.post("/brain/crawl/seeds", json={"links": ["javascript:alert(1)"]}).status_code == 400
    assert web.post("/brain/crawl/settings", json={"crawler_bots": 300}).status_code == 422
    assert web.post("/brain/crawl/settings", json={"crawler_bots": 32, "service_bots": 0},
                    headers={"Origin": "https://evil.example"}).status_code == 403
    r = web.post("/brain/crawl/settings", json={"crawler_bots": 32, "service_bots": 0})
    assert r.status_code == 200 and r.json()["settings"]["crawler_bots"] == 32
    o = web.get("/brain/crawl").json()
    assert o["settings"]["service_bots"] == 0 and o["status"]["pages"]["queued"] == 1
    [seed] = web.get("/brain/crawl/seeds").json()["seeds"]
    assert web.post(f"/brain/crawl/seeds/{seed['seed_id']}/pause").json()["pages_moved"] == 1
    assert web.delete(f"/brain/crawl/seeds/{seed['seed_id']}").status_code == 200
    assert web.delete(f"/brain/crawl/seeds/{seed['seed_id']}").status_code == 404


def test_the_crawler_page_holds_no_data_and_cannot_be_framed(web):
    r = web.get("/brain/crawl/manage")
    assert r.status_code == 200 and "frame-ancestors 'none'" in r.headers["content-security-policy"]
    assert "innerHTML" not in r.text                                  # every value goes in as text


@needs_pg
def test_the_command_line(pg, capsys, monkeypatch, tmp_path):
    import crawl_cli
    import billing
    billing._setting_cache.clear()
    f = tmp_path / "links.txt"
    f.write_text("https://a.example/\nnot a link\nhttps://b.example/feed\n")
    assert crawl_cli.main(["add", "--file", str(f), "--scope", "page", "--label", "From a file"]) == 0
    assert '"starting_addresses": 2' in capsys.readouterr().out
    assert crawl_cli.main(["add", "javascript:x"]) == 1
    assert crawl_cli.main(["bots", "--crawler", "12"]) == 0
    assert '"crawler_bots": 12' in capsys.readouterr().out
    assert crawl_cli.main(["bots", "--crawler", "999"]) == 1
    assert crawl_cli.main(["off"]) == 0 and '"enabled": false' in capsys.readouterr().out
    assert crawl_cli.main(["status"]) == 0


# ------------------------------------------------------------------ the review's findings, pinned
# (docs/design/crawler-fleet.md, Review)

def test_dot_segments_are_resolved_before_robots_txt_and_reach():
    assert L.normalize("https://v.example/public/../admin/x") == "https://v.example/admin/x"
    assert L.normalize("https://v.example/a/%2e%2e/admin") == "https://v.example/admin"
    assert L.normalize("https://v.example/a/./b/") == "https://v.example/a/b/"
    assert L.normalize(r"https://victim.com\.example.com/") == "https://victim.com/.example.com/"
    assert L.normalize("https://bad_host!.example/") is None
    sec = L.Reach("section", L.reach_of("section", ["https://example.com/docs/a"]))
    assert not sec.allows(L.normalize("https://example.com/docs/../private/payroll"))
    C._transport = httpx.MockTransport(lambda req: httpx.Response(200, text="User-agent: *\nDisallow: /admin\n")
                                       if req.url.path == "/robots.txt" else httpx.Response(404))
    assert asyncio.run(C.admit("https://v.example/public/../admin/x")) == C.ROBOTS_NO


@pytest.mark.parametrize("hostile", [
    "<a " + "x" * 2_000_000,                                   # one endless attribute run
    "<a href=" * 300_000,                                      # tags that never close
    "<meta name=robots content=" + "a" * 1_000_000,
])
def test_hostile_html_is_scanned_in_linear_time(hostile):
    t0 = time.monotonic()
    L.links_in_html(hostile, "https://h.example/")
    L.robots_meta(hostile)
    assert time.monotonic() - t0 < 3.0


@pytest.mark.parametrize("hostile", [
    "<loc>" + " " * 2_000_000,
    "<item>" * 300_000,
    "<urlset>" + "<loc> https://e.example/a </loc>" * 50_000 + "<entry>" * 100_000,
])
def test_hostile_sitemaps_are_scanned_in_linear_time(hostile):
    t0 = time.monotonic()
    L.parse_list(hostile, "https://e.example/s.xml")
    assert time.monotonic() - t0 < 3.0


def test_hostile_robots_wildcards_match_in_linear_time():
    # A regex built from this rule backtracks through every way to place the eight a's (seconds
    # at 50 characters, hours at a few hundred); matching piece by piece is instant.
    rules = C.parse("User-agent: *\nDisallow: /" + "*a" * 8 + "*b\n")
    t0 = time.monotonic()
    assert rules.allows("/" + "a" * 60) and rules.allows("/" + "a" * 2000)
    assert not rules.allows("/" + "a" * 60 + "b")
    assert time.monotonic() - t0 < 1.0


_BOMB_CHILD = r"""
import sys; sys.path.insert(0, '.')
import tests.conftest  # noqa
import asyncio, resource, httpx
import crawl_policy as C, crawl_clock
crawl_clock.use(crawl_clock.LocalClock())
async def public(_u): return True
C._public = public
C.MIN_INTERVAL_FLOOR_S = 0.0
bomb, enc = open(sys.argv[1], 'rb').read(), sys.argv[2]
def site(req):       # a real server's answer: streamed, not read in advance
    if req.url.path == '/robots.txt':
        return httpx.Response(404)
    return httpx.Response(200, headers={'Content-Encoding': enc}, stream=httpx.ByteStream(bomb))
C._transport = httpx.MockTransport(site)
unit = 1 if sys.platform == 'darwin' else 1024
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
try:
    kept = len(asyncio.run(C.fetch('https://bomb.example/sitemap.xml', max_bytes=20_000_000)).content)
except ValueError:
    kept = -1
after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit
print(kept, after - before)
"""


@pytest.mark.parametrize("enc", ["gzip", "zstd"])
def test_a_compression_bomb_stays_small(enc, tmp_path):
    import gzip as _gzip
    import subprocess
    import sys
    if enc == "zstd":
        zstd = pytest.importorskip("zstandard")
        c = zstd.ZstdCompressor(level=19).compressobj()
        data = b"".join(c.compress(b"\0" * (1 << 20)) for _ in range(256)) + c.flush()
    else:
        data = _gzip.compress(b"\0" * (256 << 20), compresslevel=9)
    path = tmp_path / "bomb"
    path.write_bytes(data)
    out = subprocess.run([sys.executable, "-c", _BOMB_CHILD, str(path), enc], cwd=str(pathlib.Path(__file__).parent.parent),
                         capture_output=True, text=True, timeout=120, check=True).stdout.split()
    kept, grew = int(out[0]), int(out[1])
    assert grew < 100_000_000, f"{len(data):,} bytes on the wire grew the process by {grew / 1e6:.0f} MB"
    assert (kept == -1) if enc == "zstd" else (0 < kept <= 20_000_000)


@needs_pg
def test_a_page_that_turns_noindex_is_withdrawn(pg, monkeypatch):
    from graph import nodes
    from clients import qdrant_client
    dropped: list = []

    async def drop(qa_id):
        dropped.append(qa_id)
    monkeypatch.setattr(qdrant_client, "delete_question", drop)

    async def go():
        import database
        p = await database.get_pool()
        await p.execute("TRUNCATE sb_qa_nodes CASCADE")
        await p.execute(
            "INSERT INTO sb_qa_nodes (question, answer, source_url, visibility, status) VALUES "
            "('q1','a1','https://n.example/p','public','active'), "
            "('q2','a2','https://n.example/p','private','active'), "
            "('q3','a3','https://n.example/other','public','active')")
        n = await nodes.withdraw_source("https://n.example/p")
        rows = {r["question"]: r["status"] for r in await p.fetch("SELECT question, status FROM sb_qa_nodes")}
        return n, rows
    n, rows = pg(go)
    assert n == 1 and rows == {"q1": "withdrawn", "q2": "active", "q3": "active"} and len(dropped) == 1


def test_the_refresh_bot_withdraws_a_page_that_now_says_noindex(monkeypatch):
    import refresh_worker
    from clients import firecrawl
    from graph import nodes
    withdrawn: list = []

    async def scrape(url, *, report=None, **kw):
        report["why"] = "noindex"
        return None

    async def withdraw(url):
        withdrawn.append(url)
        return 1

    async def resched(*a, **kw):
        return None
    monkeypatch.setattr(firecrawl, "scrape", scrape)
    monkeypatch.setattr(nodes, "withdraw_source", withdraw)
    monkeypatch.setattr(refresh_worker, "_reschedule", resched)
    r = {"url": "https://n.example/p", "id": "00000000-0000-0000-0000-000000000001", "interval_hours": 24,
         "content_hash": "x", "http_etag": None, "http_last_modified": None}
    asyncio.run(refresh_worker._refresh_one(None, r, None, {"conditional_get": False}))
    assert withdrawn == ["https://n.example/p"]


@needs_pg
def test_removing_a_seed_while_its_page_is_being_read_keeps_the_counts_right(pg):
    import crawl_frontier as F

    async def go():
        a = await F.add_seed(links=["https://shared.example/a"], scope="page")
        await F.add_seed(links=["https://shared.example/b"], scope="page")
        [taken] = await F.claim(5)                        # a bot is reading one page of the site
        assert await F.remove_seed(a["seed_id"]) if taken["url"].endswith("/a") else True
        p = await F.pool()
        await p.execute("UPDATE sb_crawl_hosts SET next_at = now() - interval '1 second'")
        if taken["url"].endswith("/b"):
            await F.finish(taken["page_id"], taken["host"], "done")
            assert await F.remove_seed(a["seed_id"])
            await p.execute("UPDATE sb_crawl_hosts SET next_at = now() - interval '1 second'")
            return taken["url"], await F.claim(5), await p.fetchval(
                "SELECT queued FROM sb_crawl_hosts WHERE host = 'shared.example'")
        return taken["url"], await F.claim(5), await p.fetchval(
            "SELECT queued FROM sb_crawl_hosts WHERE host = 'shared.example'")
    first, later, counter = pg(go)
    if first.endswith("/a"):                              # a's page vanished mid-read: b is next
        assert [r["url"] for r in later] == ["https://shared.example/b"] and counter == 0
    else:                                                 # b was read; a's seed is gone: nothing left
        assert later == [] and counter == 0


@needs_pg
def test_recount_repairs_a_count_that_drifted(pg):
    import crawl_frontier as F

    async def go():
        await F.add_seed(links=["https://drift.example/a", "https://drift.example/b"], scope="page")
        p = await F.pool()
        await p.execute("UPDATE sb_crawl_hosts SET queued = 0")          # drifted low: stranded
        stranded = await F.claim(5)
        fixed = await F.recount()
        return stranded, fixed, await F.claim(5)
    stranded, fixed, later = pg(go)
    assert stranded == [] and fixed == 1 and len(later) == 1


@needs_pg
def test_a_paused_seeds_page_in_flight_comes_back_held(pg):
    import crawl_frontier as F

    async def go():
        s = await F.add_seed(links=["https://p.example/a"], scope="page")
        [taken] = await F.claim(1)
        await F.set_paused(s["seed_id"], True)
        state = await F.retry(taken["page_id"], taken["host"], 0, count=False)
        p = await F.pool()
        await p.execute("UPDATE sb_crawl_hosts SET next_at = now() - interval '1 second'")
        return state, await F.claim(5)
    state, later = pg(go)
    assert state == "held" and later == []


@needs_pg
def test_sitemaps_and_their_nested_lists_stay_within_reach(bots, monkeypatch):
    import crawl_frontier as F
    import crawler
    pg, *_ = bots
    index = ("<sitemapindex><sitemap><loc>https://example.com/s2.xml</loc></sitemap>"
             "<sitemap><loc>https://victim.example/account/delete?id=1</loc></sitemap></sitemapindex>")
    C._transport = httpx.MockTransport(lambda req: httpx.Response(200, text=index)
                                       if req.url.path == "/sitemap.xml" else httpx.Response(404))

    async def robots_sitemaps(_url):
        return ["https://victim.example/x.xml", "https://example.com/sitemap.xml"]
    monkeypatch.setattr(C, "sitemaps", robots_sitemaps)

    async def go():
        await F.add_seed(lists=["https://example.com/sitemap.xml"], scope="site")
        [p] = await F.claim(1)
        await crawler.handle(p)
        return sorted(r["url"] for r in await (await F.pool()).fetch("SELECT url FROM sb_crawl_frontier"))
    assert pg(go) == ["https://example.com/s2.xml", "https://example.com/sitemap.xml"]


@needs_pg
def test_a_javascript_page_on_a_slow_site_waits_its_turn_and_is_read(bots, monkeypatch):
    """The render needs a second turn on a site whose Crawl-delay is longer than half the page
    timeout. The bot waits for it instead of giving up and asking again forever."""
    import crawl_frontier as F
    import crawler
    from clients import firecrawl
    pg, pages, kept, _ = bots
    monkeypatch.setattr(crawler, "PAGE_TIMEOUT_S", 1.0)
    monkeypatch.setattr(crawler, "TURN_WAIT_S", 5.0)
    monkeypatch.setattr(firecrawl, "scrape", _REAL_SCRAPE)
    C._transport = httpx.MockTransport(lambda req: httpx.Response(200, text="User-agent: *\nCrawl-delay: 1.2\n")
                                       if req.url.path == "/robots.txt" else httpx.Response(404))
    asked: list = []

    def firecrawl_api(req: httpx.Request) -> httpx.Response:
        import json as _json
        body = _json.loads(req.content)
        asked.append("plain" if body.get("fastMode") else "render")
        md = "Please enable JavaScript to view this site." if body.get("fastMode") else _TEXT
        return httpx.Response(200, json={"success": True, "data": {
            "markdown": md, "rawHtml": "", "metadata": {"statusCode": 200, "url": body["url"]}}})
    real = httpx.AsyncClient

    def client(*a, **kw):
        if kw.get("transport") is None:
            kw["transport"] = httpx.MockTransport(firecrawl_api)
        return real(*a, **kw)
    monkeypatch.setattr(firecrawl.httpx, "AsyncClient", client)

    async def none(*_a):
        return None
    monkeypatch.setattr(firecrawl, "_rung_get", none)
    monkeypatch.setattr(firecrawl, "_rung_set", none)
    firecrawl._SCRAPE_SEM = firecrawl._RENDER_SEM = None

    async def go():
        await F.add_seed(links=["https://js.example/app"], scope="page")
        [p] = await F.claim(1)
        return await crawler.handle(p)
    assert pg(go) == "done" and asked == ["plain", "render"] and kept == ["https://js.example/app"]
