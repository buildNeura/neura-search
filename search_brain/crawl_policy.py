"""
How this install's bot behaves on other people's sites. Every request Search makes to a web page
(the page reader, the refresh, feed and link-check bots, site cards, YouTube captions, media
links) goes through here first.

  * It says who it is. One User-Agent, NeuraSearchBot, linking to this install's /bot page.
  * It asks first. Each site's robots.txt is read and obeyed (RFC 9309) before any other page on
    that site is fetched, and re-read at least once a day.
  * It keeps a pace. At most one request to a site every CRAWL_MIN_INTERVAL_SECONDS, slower when
    the site's robots.txt sets a Crawl-delay, and it backs off when a site answers 429 or 503.
  * It takes no for an answer. No disguised browser, no borrowed addresses, no retry around a
    refusal (see docs/crawler.md).

The per-site clock lives where the operator chose (crawl_clock.py, CRAWL_CLOCK): in this process,
or in Redis or Postgres shared by every search service and crawler that points at it, so any
number of bots on any number of machines still make one request per site per interval.
"""
from __future__ import annotations

import asyncio
import contextlib as _ctx
import re
import time
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from typing import Optional
from urllib.parse import quote, urljoin, urlsplit

import zlib

import httpx
from loguru import logger

import crawl_clock
import crawl_links
from config import get_settings

BOT_TOKEN = "NeuraSearchBot"        # the name robots.txt rules address
BOT_VERSION = "1.0"

ROBOTS_MAX_BYTES = 512_000          # RFC 9309 2.5: parse at least the first 500 KiB
ROBOTS_TTL_S = 24 * 3600            # RFC 9309 2.4: a cached copy is used for at most 24 hours
ROBOTS_RETRY_S = 15 * 60            # unreachable: fetch nothing from the site, ask again later
ROBOTS_TIMEOUT_S = 5.0
MAX_REDIRECTS = 5                   # RFC 9309 2.3.1.2: follow at least five
BACKOFF_FIRST_S = 60.0
BACKOFF_MAX_S = 3600.0
NOT_NOW_TTL_S = 60.0                # robots.txt not asked yet (the site's pace): ask again soon
ROBOTS_MAX_WAIT_S = 20.0
_CACHE_MAX = 20_000

# Tests replace this with an httpx.MockTransport; None means the real network.
_transport: Optional[httpx.AsyncBaseTransport] = None


def user_agent() -> str:
    base = get_settings().public_base
    info = f"; +{base}/bot" if base else ""
    return f"Mozilla/5.0 (compatible; {BOT_TOKEN}/{BOT_VERSION}{info})"


def headers(extra: Optional[dict] = None) -> dict:
    """Request headers for an outbound fetch: the caller's, with our User-Agent always on top,
    and only the compressions this process can unpack within its size limits."""
    out = dict(extra or {})
    for k in [k for k in out if k.lower() in ("user-agent", "accept-encoding")]:
        del out[k]
    out["User-Agent"] = user_agent()
    out["Accept-Encoding"] = "gzip, deflate"
    return out


# ------------------------------------------------------------------ robots.txt (RFC 9309)

_UNRESERVED = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")
_PCT = re.compile(r"%([0-9A-Fa-f]{2})")


def _normalize(s: str) -> str:
    """RFC 9309 2.2.2: compare paths with escaped unreserved characters decoded, other escapes in
    upper case, and anything outside printable ASCII percent-encoded as UTF-8."""
    def _one(m: re.Match) -> str:
        ch = chr(int(m.group(1), 16))
        return ch if ch in _UNRESERVED else "%" + m.group(1).upper()
    s = _PCT.sub(_one, s)
    return "".join(c if 0x20 < ord(c) < 0x7F else quote(c, safe="") for c in s)


class _Glob:
    """A robots.txt path pattern anchored at the start: `*` is any run of characters and a
    trailing `$` anchors the end (RFC 9309 2.2.3). Matched by finding each piece between the
    stars in turn, which takes time in proportion to the path whatever the pattern; a regex
    built from a hostile robots.txt could take exponential time."""
    __slots__ = ("parts", "end")

    def __init__(self, path: str) -> None:
        self.end = path.endswith("$")
        self.parts = (path[:-1] if self.end else path).split("*")

    def match(self, s: str) -> bool:
        parts = self.parts
        if not s.startswith(parts[0]):
            return False
        if len(parts) == 1:
            return len(s) == len(parts[0]) if self.end else True
        pos = len(parts[0])
        for piece in parts[1:-1]:
            if piece:
                at = s.find(piece, pos)
                if at < 0:
                    return False
                pos = at + len(piece)
        last = parts[-1]
        if self.end:
            return len(s) - len(last) >= pos and s.endswith(last)
        return not last or s.find(last, pos) >= 0


def _pattern(path: str) -> _Glob:
    return _Glob(path)


@dataclass
class Rules:
    """The robots.txt rules that apply to this bot on one site."""
    allow: list = field(default_factory=list)       # [(length, compiled pattern)]
    disallow: list = field(default_factory=list)
    crawl_delay: Optional[float] = None
    sitemaps: list = field(default_factory=list)
    everything: Optional[bool] = None               # True allow all, False refuse all, None use rules
    later: str = ""                                 # not read yet: why (the site's pace, the clock)

    def allows(self, path_and_query: str) -> bool:
        if self.everything is not None:
            return self.everything
        p = _normalize(path_and_query or "/")
        best, allowed = -1, True
        for n, rx in self.disallow:
            if n > best and rx.match(p):
                best, allowed = n, False
        for n, rx in self.allow:                    # the longest match wins; a tie goes to allow
            if n >= best and rx.match(p):
                best, allowed = n, True
        return allowed


ALLOW_ALL = Rules(everything=True)
REFUSE_ALL = Rules(everything=False)


def _agent_name(value: str) -> str:
    return value.split("/", 1)[0].strip().lower()


def parse(text: str, token: str = BOT_TOKEN) -> Rules:
    """The rules for `token` in a robots.txt body. Groups naming the token are combined; when
    none does, the `*` groups are. Rules before the first user-agent line belong to no group."""
    groups: list[dict] = []
    current: Optional[dict] = None
    in_agents = False
    sitemaps: list[str] = []
    for raw in (text or "").lstrip("﻿").splitlines():
        line = raw.split("#", 1)[0].strip()
        name, colon, value = line.partition(":")
        if not colon:
            continue
        name, value = name.strip().lower(), value.strip()
        if name == "sitemap":
            if value:
                sitemaps.append(value)
            continue
        if name in ("user-agent", "useragent", "user agent"):
            if current is None or not in_agents:
                current = {"agents": [], "allow": [], "disallow": [], "delay": None}
                groups.append(current)
            current["agents"].append(_agent_name(value))
            in_agents = True
            continue
        if current is None:
            continue
        if name in ("allow", "disallow"):
            in_agents = False
            if value:                                       # an empty rule matches nothing
                norm = _normalize(value)
                current[name].append((len(norm), _pattern(norm)))
        elif name == "crawl-delay":
            in_agents = False
            try:
                d = float(value)
                if d >= 0:
                    current["delay"] = d
            except ValueError:
                pass
    tok = token.lower()
    mine = [g for g in groups if tok in g["agents"]] or [g for g in groups if "*" in g["agents"]]
    delays = [g["delay"] for g in mine if g["delay"] is not None]
    return Rules(allow=[r for g in mine for r in g["allow"]],
                 disallow=[r for g in mine for r in g["disallow"]],
                 crawl_delay=max(delays) if delays else None,
                 sitemaps=sitemaps)


def _origin(url: str) -> Optional[str]:
    try:
        p = urlsplit(url)
        if p.scheme not in ("http", "https") or not p.hostname:
            return None
        port = f":{p.port}" if p.port else ""
    except ValueError:
        return None
    return f"{p.scheme}://{p.hostname.lower()}{port}"


async def _public(url: str) -> bool:
    """A public web address: the same check the ingest paths use (resolves the name and refuses
    loopback, private, link-local and metadata addresses)."""
    import ingest_guard
    return bool(await asyncio.to_thread(ingest_guard.sanitize_source_url, url))


async def _read_capped(resp: httpx.Response, cap: int) -> bytes:
    """At most `cap` bytes of the body: counted on the wire, then unpacked no further than `cap`,
    so a small compressed answer cannot grow into gigabytes in memory. An encoding we did not
    ask for (anything but gzip or deflate) is refused."""
    raw = bytearray()
    try:
        async for piece in resp.aiter_raw():
            raw += piece
            if len(raw) > cap:
                break
    except httpx.StreamConsumed:                   # an in-memory response, already read: not the network
        return resp.content[:cap]
    enc = (resp.headers.get("content-encoding") or "").strip().lower()
    if enc in ("", "identity"):
        return bytes(raw[:cap])
    if enc in ("gzip", "x-gzip", "deflate"):
        for wbits in ((16 + zlib.MAX_WBITS,) if "gzip" in enc else (zlib.MAX_WBITS, -zlib.MAX_WBITS)):
            try:
                return zlib.decompressobj(wbits).decompress(bytes(raw), cap)
            except zlib.error:
                continue
        return b""
    raise ValueError(f"unrequested content encoding {enc[:20]!r}")


async def _load_robots(origin: str) -> tuple[Rules, float]:
    """Fetch and parse one site's robots.txt (RFC 9309 2.3.1): a 2xx body is parsed; a 4xx means
    there are no rules; a 5xx, a 429, a network failure or a refused redirect means the site is
    unreachable, and nothing is fetched from it until it is asked again."""
    url = origin + "/robots.txt"
    try:
        async with httpx.AsyncClient(timeout=ROBOTS_TIMEOUT_S, follow_redirects=False,
                                     headers=headers(), transport=_transport) as client:
            for _ in range(MAX_REDIRECTS + 1):
                if not await _public(url):
                    return REFUSE_ALL, ROBOTS_RETRY_S
                later = await _robots_turn(url)          # robots.txt keeps the site's pace too
                if later:
                    return Rules(everything=False, later=later), NOT_NOW_TTL_S
                async with client.stream("GET", url) as r:
                    note_status(url, r.status_code, r.headers.get("retry-after"))
                    if r.is_redirect and r.headers.get("location"):
                        url = crawl_links.normalize(r.headers["location"], url)
                        if not url:
                            return REFUSE_ALL, ROBOTS_RETRY_S
                        continue
                    if 200 <= r.status_code < 300:
                        body = await _read_capped(r, ROBOTS_MAX_BYTES)
                        return parse(body.decode("utf-8", "replace")), ROBOTS_TTL_S
                    if 400 <= r.status_code < 500 and r.status_code != 429:
                        return ALLOW_ALL, ROBOTS_TTL_S
                    return REFUSE_ALL, ROBOTS_RETRY_S
            return ALLOW_ALL, ROBOTS_TTL_S                  # RFC 9309: past five redirects, unavailable
    except Exception as e:
        logger.info(f"crawler: robots.txt unreachable for {origin} ({type(e).__name__})")
        return REFUSE_ALL, ROBOTS_RETRY_S


_robots: dict[str, tuple[float, Rules]] = {}               # origin -> (expires at, rules)
_robots_loading: dict[str, asyncio.Task] = {}


async def rules_for(url: str) -> Rules:
    origin = _origin(url)
    if not origin:
        return REFUSE_ALL
    now = time.monotonic()
    hit = _robots.get(origin)
    if hit and hit[0] > now:
        return hit[1]
    task = _robots_loading.get(origin)
    if task is None or task.get_loop() is not asyncio.get_running_loop():
        task = asyncio.get_running_loop().create_task(_load_and_store(origin))
        _robots_loading[origin] = task
    return await asyncio.shield(task)          # one caller giving up must not cancel the others


async def _load_and_store(origin: str) -> Rules:
    try:
        rules, ttl = await _load_robots(origin)
        if len(_robots) >= _CACHE_MAX:
            now = time.monotonic()
            for k in [k for k, (exp, _r) in _robots.items() if exp <= now]:
                del _robots[k]
            if len(_robots) >= _CACHE_MAX:
                for k in sorted(_robots, key=lambda k: _robots[k][0])[:_CACHE_MAX // 2]:
                    del _robots[k]
        _robots[origin] = (time.monotonic() + ttl, rules)
        return rules
    finally:
        _robots_loading.pop(origin, None)


def _request_path(url: str) -> str:
    """The path and query the server will really be asked for ("/a/../b" is "/b"), which is
    what robots.txt is checked against."""
    p = urlsplit(url)
    return crawl_links.clean_path(p.path or "/") + (f"?{p.query}" if p.query else "")


async def allowed(url: str) -> bool:
    """Does robots.txt let this bot fetch `url`? (No pacing; see admit.)"""
    path = _request_path(url)
    if path == "/robots.txt":
        return True
    rules = await rules_for(url)
    return not rules.later and rules.allows(path)


async def sitemaps(url: str) -> list[str]:
    """The Sitemap lines of the site's robots.txt."""
    return list((await rules_for(url)).sitemaps)


# ------------------------------------------------------------------ pace per site

NOT_WEB = "not a web address"
NOT_PUBLIC = "not a public web address"
ROBOTS_NO = "the site's robots.txt asks this bot not to fetch it"
PACE_NO = "the site's pace does not allow another request yet"
CLOCK_NO = "the site's pace cannot be checked right now"


def _host(url: str) -> str:
    try:
        return (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""


MIN_INTERVAL_FLOOR_S = 1.0      # CRAWL_MIN_INTERVAL_SECONDS below this counts as this


def interval_for(rules: "Rules") -> float:
    """Seconds between two requests to one site: the operator's minimum (never below one
    second), or the site's Crawl-delay when that is longer."""
    floor = max(MIN_INTERVAL_FLOOR_S, float(get_settings().crawl_min_interval_seconds))
    return max(floor, rules.crawl_delay or 0.0)


async def admit(url: str, *, max_wait: float = 30.0) -> Optional[str]:
    """None when this bot may fetch `url` now (after waiting its turn on the site); otherwise
    the reason it may not (one of the *_NO strings above)."""
    host = _host(url)
    if not host or not _origin(url):
        return NOT_WEB
    if not await _public(url):                     # every time: a name can change what it points at
        return NOT_PUBLIC
    rules = await rules_for(url)
    if rules.later:
        return rules.later
    path = _request_path(url)
    if path != "/robots.txt" and not rules.allows(path):
        return ROBOTS_NO
    clock = crawl_clock.get()
    try:
        wait = await clock.take_turn(host, interval_for(rules), max_wait)
    except crawl_clock.Unavailable as e:
        logger.warning(f"crawler: not fetching {host}: {e}")
        return CLOCK_NO
    if wait is None:
        return PACE_NO
    if wait > 0:
        await asyncio.sleep(wait)
        try:                                       # the site may have said "slow down" meanwhile
            if await clock.held(host) > 0:
                return PACE_NO
        except crawl_clock.Unavailable:
            return CLOCK_NO
    return None


async def _robots_turn(url: str) -> str:
    """robots.txt is a request like any other: it waits its turn on the site. '' when it may go."""
    floor = max(MIN_INTERVAL_FLOOR_S, float(get_settings().crawl_min_interval_seconds))
    try:
        wait = await crawl_clock.get().take_turn(_host(url), floor, ROBOTS_MAX_WAIT_S)
    except crawl_clock.Unavailable:
        return CLOCK_NO
    if wait is None:
        return PACE_NO
    if wait > 0:
        await asyncio.sleep(wait)
    return ""


def _retry_after(value: Optional[str]) -> Optional[float]:
    if not value:
        return None
    v = value.strip()
    if v.isdigit():
        return float(v)
    try:
        return max(0.0, parsedate_to_datetime(v).timestamp() - time.time())
    except (TypeError, ValueError, IndexError, OverflowError):
        return None


def _backoff(strikes: int, given: Optional[float]) -> float:
    delay = given if given is not None else BACKOFF_FIRST_S * (2 ** min(strikes - 1, 20))
    return min(BACKOFF_MAX_S, delay)


async def slow_down(host: str, status: int, given: Optional[float]) -> float:
    """The site asked the bot to slow down: count the strike and hold every request to it."""
    clock = crawl_clock.get()
    n = await clock.strike(host)
    delay = _backoff(n, given)
    await clock.hold(host, delay)
    logger.info(f"crawler: {host} answered {status}; next request in {delay:.0f}s")
    return delay


_pending: set = set()             # background clock writes, held so they are not collected
_pending_by_host: dict[str, set] = {}


def _spawn(coro, host: str = "") -> None:
    try:
        job = asyncio.get_running_loop().create_task(coro)
    except RuntimeError:
        coro.close()
        logger.warning("crawler: a site's answer was not recorded (no event loop)")
        return
    _pending.add(job)
    if host:
        _pending_by_host.setdefault(host, set()).add(job)

    def done(t: asyncio.Task) -> None:
        _pending.discard(t)
        jobs = _pending_by_host.get(host)
        if jobs is not None:
            jobs.discard(t)
            if not jobs:
                _pending_by_host.pop(host, None)
        if not t.cancelled() and t.exception() is not None:
            logger.warning(f"crawler: a site's answer was not recorded: {t.exception()}")
    job.add_done_callback(done)


def note_status(url: str, status: Optional[int], retry_after: Optional[str] = None) -> None:
    """Record a site's answer. 429 and 503 push the site's next turn out (Retry-After when the
    site gives one, else doubling from a minute, at most an hour); any other answer resets it.
    Callers do not wait: on a shared clock the write runs in the background, well inside the
    second before the site's next turn."""
    host = _host(url)
    if not host or not status:
        return
    try:
        status = int(status)
    except (TypeError, ValueError):
        return
    clock = crawl_clock.get()
    if status in (429, 503):
        given = _retry_after(retry_after)
        if isinstance(clock, crawl_clock.LocalClock):      # no I/O: record it now
            n = clock.strikes.get(host, 0) + 1
            clock.strikes[host] = n
            delay = _backoff(n, given)
            clock.hold_now(host, delay)
            logger.info(f"crawler: {host} answered {status}; next request in {delay:.0f}s")
        else:
            _spawn(slow_down(host, status, given), host)
        return
    # The next request starts a full interval after this answer arrived, not after this request
    # was sent: a queue in between (Firecrawl's) must not bunch two requests together.
    pace = _pace_known(url)
    if isinstance(clock, crawl_clock.LocalClock):
        clock.strikes.pop(host, None)
        clock.next_at[host] = max(clock.next_at.get(host, 0.0), time.monotonic() + pace)
    else:
        _spawn(_answered(clock, host, pace), host)


def _pace_known(url: str) -> float:
    hit = _robots.get(_origin(url) or "")
    if hit and not hit[1].later:
        return interval_for(hit[1])
    return max(MIN_INTERVAL_FLOOR_S, float(get_settings().crawl_min_interval_seconds))


async def _answered(clock, host: str, pace: float) -> None:
    await clock.clear(host)
    await clock.push_back(host, pace)


# ------------------------------------------------------------------ one polite request

class Refused(Exception):
    """The bot may not fetch this address (not public, robots.txt, or the site's pace)."""


@dataclass
class Fetched:
    status: int
    headers: httpx.Headers
    content: bytes
    url: str                                    # after redirects

    @property
    def text(self) -> str:
        m = re.search(r"charset=([\w.-]+)", self.headers.get("content-type", ""), re.I)
        try:
            return self.content.decode(m.group(1) if m else "utf-8", "replace")
        except LookupError:
            return self.content.decode("utf-8", "replace")


# ------------------------------------------------------------------ one request per site in flight

_busy: dict[str, asyncio.Future] = {}        # host -> done when this process's request to it is answered


@_ctx.asynccontextmanager
async def turn(url: str, *, max_wait: float = 30.0):
    """admit(), plus at most one request per site in flight from this process: the block that
    makes the request runs inside, and the next request to the same site cannot start until
    this one's answer is in and its turn after that has come. A queue between us and the site
    (Firecrawl's) therefore cannot bunch two of our requests together. Yields None when the
    request may go, else the reason it may not."""
    host = _host(url)
    running = asyncio.get_running_loop()
    deadline = time.monotonic() + max_wait
    while True:
        prev = _busy.get(host)
        if prev is None or prev.done() or prev.get_loop() is not running:
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            yield PACE_NO
            return
        try:
            await asyncio.wait_for(asyncio.shield(prev), remaining)
        except asyncio.TimeoutError:
            yield PACE_NO
            return
    mine = running.create_future()
    _busy[host] = mine
    try:
        yield await admit(url, max_wait=max(0.0, deadline - time.monotonic()))
    finally:
        jobs = list(_pending_by_host.get(host, ()))
        if jobs:                                   # the answer's clock write lands before the next turn
            with _ctx.suppress(Exception):
                await asyncio.wait_for(asyncio.gather(*jobs, return_exceptions=True), 2.0)
        if _busy.get(host) is mine:
            del _busy[host]
        if not mine.done():
            mine.set_result(None)


async def fetch(url: str, *, method: str = "GET", extra_headers: Optional[dict] = None,
                timeout: float = 15.0, max_bytes: int = 2_000_000, follow_redirects: bool = True,
                max_wait: float = 30.0) -> Fetched:
    """One request the polite way: a public address only, robots.txt obeyed, the site's pace
    kept, our User-Agent, and every redirect hop checked the same way before it is followed.
    Raises Refused when the bot may not fetch it; network errors raise as usual."""
    current = crawl_links.normalize(url)           # what is checked is exactly what is sent
    hops = MAX_REDIRECTS if follow_redirects else 0
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False,
                                 transport=_transport) as client:
        for i in range(hops + 1):
            if not current:
                raise Refused(NOT_WEB)
            async with turn(current, max_wait=max_wait) as why:
                if why:
                    raise Refused(why)
                async with client.stream(method, current, headers=headers(extra_headers)) as r:
                    note_status(current, r.status_code, r.headers.get("retry-after"))
                    if follow_redirects and r.is_redirect and r.headers.get("location") and i < hops:
                        current = crawl_links.normalize(r.headers["location"], current)
                        continue
                    body = b"" if method == "HEAD" or max_bytes <= 0 else await _read_capped(r, max_bytes)
                    return Fetched(r.status_code, r.headers, body, current)   # past the last hop: the 3xx itself
    raise Refused("too many redirects")                                    # not reached
