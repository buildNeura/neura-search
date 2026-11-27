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

Pacing is kept in this process, which is right for the one-process service in docker-compose.yml.
A fleet of fetch workers needs the per-site clock in a shared store instead (docs/scaling.md).
"""
from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from typing import Optional
from urllib.parse import quote, urljoin, urlsplit

import httpx
from loguru import logger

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
_CACHE_MAX = 20_000

# Tests replace this with an httpx.MockTransport; None means the real network.
_transport: Optional[httpx.AsyncBaseTransport] = None


def user_agent() -> str:
    base = get_settings().public_base
    info = f"; +{base}/bot" if base else ""
    return f"Mozilla/5.0 (compatible; {BOT_TOKEN}/{BOT_VERSION}{info})"


def headers(extra: Optional[dict] = None) -> dict:
    """Request headers for an outbound fetch: the caller's, with our User-Agent always on top."""
    out = dict(extra or {})
    for k in [k for k in out if k.lower() == "user-agent"]:
        del out[k]
    out["User-Agent"] = user_agent()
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


def _pattern(path: str) -> re.Pattern:
    """A robots.txt path as a regex anchored at the start: `*` is any run of characters and a
    trailing `$` anchors the end (RFC 9309 2.2.3)."""
    end = path.endswith("$")
    body = path[:-1] if end else path
    rx = ".*".join(re.escape(part) for part in body.split("*"))
    return re.compile(rx + ("$" if end else ""), re.S)


@dataclass
class Rules:
    """The robots.txt rules that apply to this bot on one site."""
    allow: list = field(default_factory=list)       # [(length, compiled pattern)]
    disallow: list = field(default_factory=list)
    crawl_delay: Optional[float] = None
    sitemaps: list = field(default_factory=list)
    everything: Optional[bool] = None               # True allow all, False refuse all, None use rules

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
    buf = bytearray()
    async for piece in resp.aiter_bytes():
        buf += piece
        if len(buf) >= cap:
            break
    return bytes(buf[:cap])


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
                async with client.stream("GET", url) as r:
                    if r.is_redirect and r.headers.get("location"):
                        url = urljoin(url, r.headers["location"])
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


async def allowed(url: str) -> bool:
    """Does robots.txt let this bot fetch `url`? (No pacing; see admit.)"""
    p = urlsplit(url)
    if (p.path or "/") == "/robots.txt":
        return True
    path = (p.path or "/") + (f"?{p.query}" if p.query else "")
    return (await rules_for(url)).allows(path)


async def sitemaps(url: str) -> list[str]:
    """The Sitemap lines of the site's robots.txt."""
    return list((await rules_for(url)).sitemaps)


# ------------------------------------------------------------------ pace per site

_next_at: dict[str, float] = {}             # host -> when its next request may start (monotonic)
_strikes: dict[str, int] = {}               # host -> consecutive 429/503 answers


def _host(url: str) -> str:
    try:
        return (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""


def _take_turn(host: str, interval: float, max_wait: float) -> Optional[float]:
    """Reserve the host's next slot. Returns the wait before it, or None when it is further off
    than the caller will wait. No await between reading and writing, so callers never share one."""
    now = time.monotonic()
    start = max(now, _next_at.get(host, 0.0))
    if start - now > max_wait:
        return None
    _next_at[host] = start + interval
    if len(_next_at) > 50_000:
        for k in [k for k, t in _next_at.items() if t < now]:
            del _next_at[k]
    return start - now


async def admit(url: str, *, max_wait: float = 30.0) -> Optional[str]:
    """None when this bot may fetch `url` now (after waiting its turn on the site); otherwise
    the reason it may not."""
    host = _host(url)
    if not host or not _origin(url):
        return "not a web address"
    rules = await rules_for(url)
    p = urlsplit(url)
    if (p.path or "/") != "/robots.txt":
        if not rules.allows((p.path or "/") + (f"?{p.query}" if p.query else "")):
            return "the site's robots.txt asks this bot not to fetch it"
    interval = max(float(get_settings().crawl_min_interval_seconds), rules.crawl_delay or 0.0)
    wait = _take_turn(host, interval, max_wait)
    if wait is None:
        return "the site's pace does not allow another request yet"
    if wait > 0:
        await asyncio.sleep(wait)
    return None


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


def note_status(url: str, status: Optional[int], retry_after: Optional[str] = None) -> None:
    """Record a site's answer. 429 and 503 push the site's next turn out (Retry-After when the
    site gives one, else doubling from a minute, at most an hour); any other answer resets it."""
    host = _host(url)
    if not host or not status:
        return
    try:
        status = int(status)
    except (TypeError, ValueError):
        return
    if status in (429, 503):
        n = _strikes.get(host, 0) + 1
        _strikes[host] = n
        delay = _retry_after(retry_after)
        if delay is None:
            delay = BACKOFF_FIRST_S * (2 ** (n - 1))
        delay = min(BACKOFF_MAX_S, delay)
        _next_at[host] = max(_next_at.get(host, 0.0), time.monotonic() + delay)
        logger.info(f"crawler: {host} answered {status}; next request in {delay:.0f}s")
    else:
        _strikes.pop(host, None)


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


async def fetch(url: str, *, method: str = "GET", extra_headers: Optional[dict] = None,
                timeout: float = 15.0, max_bytes: int = 2_000_000, follow_redirects: bool = True,
                max_wait: float = 30.0) -> Fetched:
    """One request the polite way: a public address only, robots.txt obeyed, the site's pace
    kept, our User-Agent, and every redirect hop checked the same way before it is followed.
    Raises Refused when the bot may not fetch it; network errors raise as usual."""
    current = url
    hops = MAX_REDIRECTS if follow_redirects else 0
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False,
                                 transport=_transport) as client:
        for i in range(hops + 1):
            if not await _public(current):
                raise Refused("not a public web address")
            why = await admit(current, max_wait=max_wait)
            if why:
                raise Refused(why)
            async with client.stream(method, current, headers=headers(extra_headers)) as r:
                note_status(current, r.status_code, r.headers.get("retry-after"))
                if follow_redirects and r.is_redirect and r.headers.get("location") and i < hops:
                    current = urljoin(current, r.headers["location"])
                    continue
                body = b"" if method == "HEAD" or max_bytes <= 0 else await _read_capped(r, max_bytes)
                return Fetched(r.status_code, r.headers, body, current)   # past the last hop: the 3xx itself
    raise Refused("too many redirects")                                    # not reached
