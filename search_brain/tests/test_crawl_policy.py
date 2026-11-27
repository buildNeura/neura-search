"""The bot's manners (crawl_policy.py, docs/crawler.md): it says who it is, obeys robots.txt
(RFC 9309), keeps each site's pace, backs off when asked, and takes no for an answer.

No test here touches the network: robots.txt and pages come from an httpx.MockTransport."""
from __future__ import annotations

import asyncio
import pathlib
import re
import time

import httpx
import pytest

import crawl_clock
import crawl_policy as C
from config import get_settings

ROOT = pathlib.Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    """Fresh caches and clocks per test, every address public, and a short pace."""
    C._robots.clear()
    C._robots_loading.clear()
    crawl_clock.use(crawl_clock.LocalClock())

    async def public(_url):
        return True
    monkeypatch.setattr(C, "_public", public)
    monkeypatch.setattr(get_settings(), "crawl_min_interval_seconds", 0.0)
    monkeypatch.setattr(C, "MIN_INTERVAL_FLOOR_S", 0.0)
    yield
    C._transport = None


def _serve(routes: dict, seen: list | None = None):
    """MockTransport from {url: (status, body, headers)}; anything else is a 404."""
    def answer(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        status, body, hdrs = routes.get(str(request.url), (404, "", {}))
        if isinstance(status, httpx.TransportError):
            raise status
        return httpx.Response(status, content=body.encode() if isinstance(body, str) else body,
                              headers=hdrs)
    return httpx.MockTransport(answer)


# ------------------------------------------------------------------ parsing (RFC 9309)

def test_our_group_overrides_the_star_group():
    r = C.parse("User-agent: *\nDisallow: /\n\nUser-agent: NeuraSearchBot\nDisallow: /private\n")
    assert r.allows("/public") and not r.allows("/private/x")


def test_star_group_applies_when_none_names_us():
    r = C.parse("User-agent: OtherBot\nDisallow: /\n\nUser-agent: *\nDisallow: /tmp/\n")
    assert r.allows("/") and not r.allows("/tmp/a")


def test_agent_match_ignores_case_and_version():
    assert not C.parse("User-agent: neurasearchbot/2.0\nDisallow: /\n").allows("/x")


def test_groups_naming_us_are_combined():
    r = C.parse("User-agent: NeuraSearchBot\nDisallow: /a\n\nUser-agent: NeuraSearchBot\nDisallow: /b\n")
    assert not r.allows("/a") and not r.allows("/b") and r.allows("/c")


def test_consecutive_user_agent_lines_share_one_group():
    r = C.parse("User-agent: OtherBot\nUser-agent: NeuraSearchBot\nDisallow: /shared\n")
    assert not r.allows("/shared")


def test_longest_match_wins_and_a_tie_goes_to_allow():
    r = C.parse("User-agent: *\nDisallow: /folder\nAllow: /folder/page\n"
                "Disallow: /same\nAllow: /same\n")
    assert r.allows("/folder/page.html")
    assert not r.allows("/folder/other")
    assert r.allows("/same")


def test_wildcards_and_end_anchor():
    r = C.parse("User-agent: *\nDisallow: /*.pdf$\nDisallow: /search*q=\n")
    assert not r.allows("/files/report.pdf")
    assert r.allows("/files/report.pdf?download=1")       # $ anchors the end
    assert not r.allows("/search?lang=en&q=x")
    assert r.allows("/searching")


def test_query_is_part_of_the_path():
    assert not C.parse("User-agent: *\nDisallow: /*?\n").allows("/page?id=1")


def test_empty_disallow_allows_everything():
    assert C.parse("User-agent: *\nDisallow:\n").allows("/anything")


def test_rules_before_any_user_agent_line_are_ignored():
    assert C.parse("Disallow: /\nUser-agent: *\nAllow: /\n").allows("/x")


def test_percent_encoding_is_normalized():
    r = C.parse("User-agent: *\nDisallow: /%7Ejoe/\nDisallow: /a%3cd\nDisallow: /bär\n")
    assert not r.allows("/~joe/index.html")                 # unreserved escape decoded
    assert not r.allows("/a%3Cd")                           # reserved escape compared upper-case
    assert not r.allows("/b%C3%A4r")                        # non-ASCII rule encoded as UTF-8


def test_comments_bom_crawl_delay_and_sitemaps():
    r = C.parse("﻿User-agent: *  # everyone\nCrawl-delay: 2.5\nDisallow: /x # no\n"
                "Sitemap: https://site.example/sitemap.xml\n")
    assert not r.allows("/x") and r.crawl_delay == 2.5
    assert r.sitemaps == ["https://site.example/sitemap.xml"]


# ------------------------------------------------------------------ fetching robots.txt

def _load(routes, origin="https://site.example"):
    C._transport = _serve(routes)
    return asyncio.run(C._load_robots(origin))


def test_robots_200_is_parsed():
    rules, ttl = _load({"https://site.example/robots.txt": (200, "User-agent: *\nDisallow: /a\n", {})})
    assert not rules.allows("/a") and rules.allows("/b") and ttl == C.ROBOTS_TTL_S


@pytest.mark.parametrize("status", [401, 403, 404, 410])
def test_robots_4xx_means_no_rules(status):
    rules, _ = _load({"https://site.example/robots.txt": (status, "", {})})
    assert rules.allows("/anything")


@pytest.mark.parametrize("status", [429, 500, 502, 503])
def test_robots_unreachable_means_fetch_nothing(status):
    rules, ttl = _load({"https://site.example/robots.txt": (status, "", {})})
    assert not rules.allows("/") and ttl == C.ROBOTS_RETRY_S


def test_robots_network_error_means_fetch_nothing():
    rules, _ = _load({"https://site.example/robots.txt": (httpx.ConnectError("down"), "", {})})
    assert not rules.allows("/")


def test_robots_redirect_is_followed_across_hosts():
    rules, _ = _load({
        "https://site.example/robots.txt": (301, "", {"location": "https://cdn.example/robots.txt"}),
        "https://cdn.example/robots.txt": (200, "User-agent: *\nDisallow: /private\n", {}),
    })
    assert not rules.allows("/private")


def test_robots_redirect_to_an_internal_address_means_fetch_nothing(monkeypatch):
    async def public(url):
        return "internal" not in url
    monkeypatch.setattr(C, "_public", public)
    rules, _ = _load({"https://site.example/robots.txt":
                      (302, "", {"location": "https://internal.example/robots.txt"})})
    assert not rules.allows("/")


def test_robots_body_is_cut_at_the_limit():
    big = "User-agent: *\n" + ("# filler\n" * (C.ROBOTS_MAX_BYTES // 9 + 10)) + "Disallow: /late\n"
    rules, _ = _load({"https://site.example/robots.txt": (200, big, {})})
    assert rules.allows("/late")                         # past the parse limit, ignored


def test_robots_is_fetched_once_per_site_and_sends_our_name():
    seen: list = []
    C._transport = _serve({"https://site.example/robots.txt": (200, "User-agent: *\nAllow: /\n", {})}, seen)

    async def many():
        return await asyncio.gather(*[C.allowed(f"https://site.example/p{i}") for i in range(10)])

    assert all(asyncio.run(many()))
    assert len(seen) == 1
    assert "NeuraSearchBot/" in seen[0].headers["user-agent"]


# ------------------------------------------------------------------ pace and back-off

def test_admit_refuses_what_robots_disallows():
    C._transport = _serve({"https://site.example/robots.txt": (200, "User-agent: *\nDisallow: /no\n", {})})
    assert "robots.txt" in asyncio.run(C.admit("https://site.example/no/page"))
    assert asyncio.run(C.admit("https://site.example/yes")) is None


def test_one_request_per_site_per_interval(monkeypatch):
    monkeypatch.setattr(get_settings(), "crawl_min_interval_seconds", 0.3)
    C._transport = _serve({})                            # robots.txt 404: no rules

    async def two_then_other():
        await asyncio.gather(C.rules_for("https://site.example/"), C.rules_for("https://other.example/"))
        assert await C.admit("https://site.example/a") is None
        t1 = time.monotonic()
        assert await C.admit("https://other.example/a") is None     # another site: no wait
        t_other = time.monotonic() - t1
        assert await C.admit("https://site.example/b") is None      # same site: waits its turn
        return t_other, time.monotonic() - t1

    t_other, t_same = asyncio.run(two_then_other())
    assert t_other < 0.2 and t_same >= 0.28


def test_robots_txt_waits_its_turn_too(monkeypatch):
    monkeypatch.setattr(get_settings(), "crawl_min_interval_seconds", 0.3)
    seen: list = []
    C._transport = _serve({}, seen)

    async def go():
        t0 = time.monotonic()
        assert await C.admit("https://site.example/a") is None      # robots.txt, then the page
        return time.monotonic() - t0
    assert asyncio.run(go()) >= 0.28 and [r.url.path for r in seen] == ["/robots.txt"]


def test_a_turn_too_far_off_is_refused_not_waited(monkeypatch):
    C._transport = _serve({})

    async def go():
        await C.rules_for("https://site.example/")
        get_settings().crawl_min_interval_seconds = 5.0
        assert await C.admit("https://site.example/a", max_wait=1) is None
        return await C.admit("https://site.example/b", max_wait=1)

    assert "pace" in asyncio.run(go())


def test_crawl_delay_makes_the_pace_slower_never_faster(monkeypatch):
    monkeypatch.setattr(get_settings(), "crawl_min_interval_seconds", 0.0)
    C._transport = _serve({"https://site.example/robots.txt": (200, "User-agent: *\nCrawl-delay: 30\n", {})})

    async def go():
        assert await C.admit("https://site.example/a") is None
        return await C.admit("https://site.example/b", max_wait=1)

    assert "pace" in asyncio.run(go())


def test_429_and_503_push_the_next_turn_out():
    C.note_status("https://busy.example/x", 429, "120")
    assert crawl_clock.get().next_at["busy.example"] - time.monotonic() > 100     # Retry-After honoured
    C.note_status("https://slow.example/x", 503)
    first = crawl_clock.get().next_at["slow.example"] - time.monotonic()
    C.note_status("https://slow.example/x", 503)
    second = crawl_clock.get().next_at["slow.example"] - time.monotonic()
    assert 50 < first < 70 and second > 100                       # doubles without Retry-After
    C.note_status("https://slow.example/x", 200)
    assert "slow.example" not in crawl_clock.get().strikes                       # a good answer resets it


def test_backoff_is_capped():
    C.note_status("https://busy.example/x", 429, "999999")
    assert crawl_clock.get().next_at["busy.example"] - time.monotonic() <= C.BACKOFF_MAX_S + 1


# ------------------------------------------------------------------ one polite request

def test_fetch_sends_our_user_agent_over_the_callers():
    seen: list = []
    C._transport = _serve({"https://site.example/page": (200, "hello", {})}, seen)
    r = asyncio.run(C.fetch("https://site.example/page",
                            extra_headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0) Chrome/126"}))
    assert r.status == 200 and r.text == "hello"
    page = [q for q in seen if q.url.path == "/page"][0]
    assert page.headers["user-agent"] == C.user_agent()


def test_fetch_checks_every_redirect_hop_against_robots():
    C._transport = _serve({
        "https://site.example/robots.txt": (200, "User-agent: *\nDisallow: /secret\n", {}),
        "https://site.example/open": (302, "", {"location": "/secret/file"}),
    })
    with pytest.raises(C.Refused):
        asyncio.run(C.fetch("https://site.example/open"))


def test_fetch_refuses_a_non_public_address(monkeypatch):
    async def public(url):
        return False
    monkeypatch.setattr(C, "_public", public)
    with pytest.raises(C.Refused):
        asyncio.run(C.fetch("http://127.0.0.1/"))


def test_fetch_without_redirects_returns_the_3xx():
    C._transport = _serve({"https://site.example/old": (301, "", {"location": "https://site.example/new"})})
    r = asyncio.run(C.fetch("https://site.example/old", follow_redirects=False))
    assert r.status == 301


# ------------------------------------------------------------------ the page reader

def _firecrawl(monkeypatch, answers: list, calls: list):
    """Stand in for the Firecrawl API: each POST takes the next answer; calls records payloads."""
    from clients import firecrawl as F

    def firecrawl_api(request: httpx.Request) -> httpx.Response:
        import json
        calls.append(json.loads(request.content))
        return httpx.Response(200, json=answers.pop(0))

    real = httpx.AsyncClient

    def client(*a, **kw):
        if kw.get("transport") is None:                  # crawl_policy brings its own (robots.txt)
            kw["transport"] = httpx.MockTransport(firecrawl_api)
        return real(*a, **kw)

    monkeypatch.setattr(F.httpx, "AsyncClient", client)

    async def no_rung(_d):
        return None
    strikes: list = []

    async def set_rung(d, r):
        strikes.append((d, r))
    monkeypatch.setattr(F, "_rung_get", no_rung)
    monkeypatch.setattr(F, "_rung_set", set_rung)
    F._SCRAPE_SEM = F._RENDER_SEM = None
    C._transport = _serve({})                            # robots.txt 404 everywhere: no rules
    return F, strikes


def _page(md: str, status: int = 200, url: str = "https://site.example/a") -> dict:
    return {"success": True, "data": {"markdown": md, "html": "", "rawHtml": "",
                                      "metadata": {"statusCode": status, "url": url, "title": "t"}}}


_ARTICLE = "This is a real article with several sentences of text in it. " * 10


def test_reader_sends_our_user_agent_through_firecrawl(monkeypatch):
    calls: list = []
    F, _ = _firecrawl(monkeypatch, [_page(_ARTICLE)], calls)
    page = asyncio.run(F.scrape("https://site.example/a"))
    assert page and calls[0]["headers"]["User-Agent"] == C.user_agent()


def test_reader_does_not_call_firecrawl_for_a_disallowed_page(monkeypatch):
    calls: list = []
    F, _ = _firecrawl(monkeypatch, [], calls)
    C._transport = _serve({"https://site.example/robots.txt": (200, "User-agent: NeuraSearchBot\nDisallow: /\n", {})})
    assert asyncio.run(F.scrape("https://site.example/a")) is None
    assert calls == []


def test_a_wall_stops_the_reader_and_strikes_the_site(monkeypatch):
    calls: list = []
    wall = "Attention Required! Verify you are human. " + "x " * 200
    F, strikes = _firecrawl(monkeypatch, [_page(wall)], calls)
    assert asyncio.run(F.scrape("https://site.example/a")) is None
    assert len(calls) == 1                                # no browser render after a refusal
    assert ("site.example", "hard_blocked") in strikes


@pytest.mark.parametrize("status", [401, 403, 404, 410, 429, 503])
def test_a_refusing_or_gone_status_is_not_rendered(monkeypatch, status):
    calls: list = []
    F, strikes = _firecrawl(monkeypatch, [_page("", status)], calls)
    assert asyncio.run(F.scrape("https://site.example/a")) is None
    assert len(calls) == 1 and strikes == []              # one URL's 403 says nothing about the site


def test_a_javascript_shell_is_rendered(monkeypatch):
    calls: list = []
    F, strikes = _firecrawl(monkeypatch, [_page("Please enable JavaScript to view this site."),
                                          _page(_ARTICLE)], calls)
    page = asyncio.run(F.scrape("https://site.example/a"))
    assert page and len(calls) == 2 and "waitFor" in calls[1]
    assert calls[1]["headers"]["User-Agent"] == C.user_agent()
    assert ("site.example", "render") in strikes


def test_a_redirect_to_a_disallowed_page_is_dropped(monkeypatch):
    calls: list = []
    F, _ = _firecrawl(monkeypatch, [_page(_ARTICLE, url="https://site.example/private/x")], calls)
    C._transport = _serve({"https://site.example/robots.txt": (200, "User-agent: *\nDisallow: /private\n", {})})
    assert asyncio.run(F.scrape("https://site.example/a")) is None


def test_structured_reader_returns_a_refusal_without_rendering(monkeypatch):
    calls: list = []
    wall = "Access denied. You don't have permission to access this server. " + "x " * 200
    F, _ = _firecrawl(monkeypatch, [_page(wall, 403)], calls)
    page = asyncio.run(F.scrape_structured("https://site.example/a"))
    assert len(calls) == 1
    assert page is None or F.answer_was_no(page) == "refused"


# ------------------------------------------------------------------ YouTube captions

def test_caption_requests_are_admitted_and_named(monkeypatch):
    from clients import youtube as Y

    async def no(url, max_wait=0):
        return "the site's robots.txt asks this bot not to fetch it"
    monkeypatch.setattr(C, "admit", no)

    async def go():
        session = Y._polite_session(asyncio.get_running_loop())
        assert session.headers["User-Agent"] == C.user_agent()
        return await asyncio.to_thread(session.get, "https://www.youtube.com/watch?v=abcdefghijk")

    with pytest.raises(Y.NotAllowed):
        asyncio.run(go())


# ------------------------------------------------------------------ the /bot page

def test_bot_page_says_what_it_is_and_escapes_the_contact(monkeypatch):
    from fastapi.testclient import TestClient
    from main import app
    monkeypatch.setattr(get_settings(), "crawler_contact", '<script>x</script> ops@site.example')
    r = TestClient(app).get("/bot")
    assert r.status_code == 200
    assert "NeuraSearchBot" in r.text and "Disallow: /" in r.text
    assert "<script>" not in r.text and "&lt;script&gt;" in r.text
    assert "mailto:" not in r.text
    assert "script-src" not in r.headers["content-security-policy"]


# ------------------------------------------------------------------ nothing works around a no

_BROWSER_UA = re.compile(r"Mozilla/5\.0 \((Macintosh|Windows NT|X11|Linux; Android|iPhone|iPad)")
_FORBIDDEN = ("curl_cffi", "impersonate", "proxies=", "proxy_config", "GenericProxyConfig",
              "residential", "user-agents")


def _source_files():
    return [p for p in ROOT.rglob("*.py") if "tests" not in p.parts and "__pycache__" not in p.parts]


def test_no_code_disguises_the_bot_or_borrows_addresses():
    found = []
    for p in _source_files():
        text = p.read_text()
        if _BROWSER_UA.search(text):
            found.append(f"{p.relative_to(ROOT)}: a real browser's User-Agent")
        for word in _FORBIDDEN:
            if word in text:
                found.append(f"{p.relative_to(ROOT)}: {word}")
    assert not found, found


# Modules that open their own HTTP clients, and why that is not fetching a web page. Anything
# else that reaches the web must go through crawl_policy.
_OWN_CLIENTS = {
    "crawl_policy.py": "the polite client itself",
    "clients/firecrawl.py": "calls the Firecrawl API, after crawl_policy.admit for each page",
    "clients/embeddings.py": "the operator's embedding model API",
    "retrieval/reranker.py": "the operator's reranker API",
    "clients/llm_provider.py": "the operator's chat model API",
    "clients/google_connector.py": "the Gmail API, with the user's OAuth grant",
    "clients/geo.py": "the geocoding API and the free geo database download",
    "clients/neura_media.py": "the bundled media service",
    "clients/speech.py": "the operator's speech-to-text model API (media is fetched through crawl_policy)",
    "clients/web_search.py": "the operator's SearXNG",
    "dev_api/perception.py": "the operator's vision model API (media links use crawl_policy)",
}


def test_every_other_web_request_goes_through_crawl_policy():
    rogue = []
    for p in _source_files():
        rel = str(p.relative_to(ROOT))
        text = p.read_text()
        if re.search(r"httpx\.(Async)?Client\(|requests\.(get|post|Session)\(|aiohttp|urlopen\(", text):
            if rel not in _OWN_CLIENTS and rel != "clients/youtube.py":
                rogue.append(rel)
    assert not rogue, f"these open their own HTTP clients; route web fetches through crawl_policy: {rogue}"
