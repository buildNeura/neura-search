"""
Browser-rendered SERP discovery — a FALLBACK source of result links.

Why this exists: SearXNG reaches the engines over plain HTTP from a proxy exit, and they answer
accordingly. Measured on prod: `unresponsive_engines` reports brave as "too many requests" and
startpage as "CAPTCHA" on essentially every call, so a typical discovery runs on DuckDuckGo
alone. Rendering the same engines in a real browser is not rate-limited the same way — measured
through our existing Playwright service: brave returned 23 result links and bing 8, neither
blocked. That is a materially wider candidate pool from infrastructure already running.

⚠️ GOOGLE IS DELIBERATELY NOT HERE. Measured the same way, a full 25s browser render of
google.com/search returned 8,986 chars whose only outbound link was the reCAPTCHA loader. There
are no results to parse. Defeating that needs a hardened browser build, IPs with browsing
history, and a CAPTCHA path — which is a vendor's product, not a rung. Adding google to ENGINES
would burn 25s per call to receive a challenge page.

SECURITY (charter, threat-modelled before implementation):
  * SSRF — the host is NEVER caller-influenced. ENGINES is a fixed allow-list and the query is
    urlencoded into ONE query parameter; nothing from the caller reaches scheme, host or path.
    _url() re-parses what it built and refuses anything whose host left the allow-list, so a
    template edit cannot silently open a hole.
  * INJECTION — a SERP is attacker-influenceable by construction (that is what SEO is). Titles
    and snippets are returned raw here and MUST pass the caller's existing _sanitize/authority
    filters before becoming nodes; this module deliberately performs no trust laundering.
  * COST / DoS — a render costs seconds of shared browser capacity. Bounded by a process-wide
    semaphore so it can never starve real page scraping, and by a hard per-engine timeout.
  * FAIL-CLOSED — every failure path returns [], so the caller keeps whatever it already had.
  * SECRETS — queries can contain user text; only a short prefix is ever logged, never the URL.
"""
from __future__ import annotations

import asyncio
import base64
import re
from typing import Any
from urllib.parse import urlencode, urlsplit

from loguru import logger

# Fixed allow-list. Adding a host here is a security decision, not a config tweak.
ENGINES: dict[str, tuple[str, str]] = {
    # name: (base search URL, hostname that the built URL must resolve to)
    "brave": ("https://search.brave.com/search", "search.brave.com"),
    "bing": ("https://www.bing.com/search", "www.bing.com"),
}

# Shared with page scraping. Deliberately small: this is a fallback, and a browser render that
# starves the scrape tier costs more than the results it returns.
_MAX_CONCURRENT = 2
_SEM: "asyncio.Semaphore | None" = None

RENDER_TIMEOUT_S = 30.0
_WAIT_AFTER_LOAD_MS = 2000
_MAX_CHARS = 400_000          # a rendered SERP is ~40KB; anything larger is not a SERP

# Hosts that are never results — the engine's own chrome, trackers, and consent plumbing.
_CHROME = re.compile(
    r"(?:^|\.)(?:brave\.com|bing\.com|microsoft\.com|msn\.com|google\.com|gstatic\.com|"
    r"googleapis\.com|doubleclick\.net|bat\.bing\.com|go\.microsoft\.com|duckduckgo\.com|"
    r"w3\.org|schema\.org|mozilla\.org|apple\.com)$", re.I)

_MD_LINK = re.compile(r"\[([^\]]{3,200})\]\((https?://[^\s\)]+)\)")
# A rendered SERP puts most result URLs in the markdown as BARE links, not as [title](url) —
# measured on brave: 17 titled links (all its own chrome) versus 23 bare external result URLs.
# Reading only the titled form found the chrome and missed every actual result.
_BARE_URL = re.compile(r"(?<!\()\bhttps?://[^\s\)\]\"'<>]+")


def _sem() -> "asyncio.Semaphore":
    global _SEM
    if _SEM is None:
        _SEM = asyncio.Semaphore(_MAX_CONCURRENT)
    return _SEM


def _url(engine: str, query: str) -> str:
    """Build the SERP URL, then VERIFY it still points at the allow-listed host.

    Building and checking are separate on purpose: the check is what holds if the template is
    ever edited carelessly, and it costs nothing."""
    base, host = ENGINES[engine]
    url = f"{base}?{urlencode({'q': query})}"
    parts = urlsplit(url)
    if parts.scheme != "https" or (parts.hostname or "").lower() != host:
        raise ValueError(f"serp url failed host check for {engine}")
    return url


def _real_url(target: str) -> str:
    """Resolve a SERP link target to the page it actually points at.

    Bing wraps every result in a redirect — https://www.bing.com/ck/a?...&u=a1<base64>&... — so
    the visible link is Bing's, not the result's. The parser previously took the DISPLAY string
    instead, which arrives with markdown emphasis baked in ("https://**my.clevelandclinic.org**")
    and is not a fetchable URL at all. Brave links straight at the target and needs nothing."""
    t = (target or "").strip()
    if "bing.com/ck/a" not in t:
        return t
    m = re.search(r"[?&]u=a1([A-Za-z0-9_\-]+)", t)
    if not m:
        return ""
    raw = m.group(1)
    try:
        return base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)).decode("utf-8", "replace")
    except Exception:
        return ""


def _clean(text: str) -> str:
    """Strip markdown emphasis and collapse whitespace. SERPs bold the matched terms and that
    markup reaches a model verbatim if left in."""
    return re.sub(r"\s+", " ", re.sub(r"[*_`\\]+", "", text or "")).strip()


def _results_from(markup: str, limit: int) -> list[dict[str, Any]]:
    """Pull (url, title, snippet) out of a rendered SERP.

    Structure-agnostic by design — it reads markdown links and the prose that follows them rather
    than engine-specific CSS selectors, so an engine redesign lowers the yield instead of breaking
    the rung. One result per host: a SERP repeats its own domains (sitelinks, cached copies) far
    more than it repeats real results.

    The snippet is the paragraph AFTER the link. Earlier this field was just the title duplicated,
    on the reasoning that snippets are not reliably adjacent — they are, they simply follow the
    link rather than sitting inside it, and the cost of that shortcut was cold previews with
    nothing to read."""
    out: list[dict[str, Any]] = []
    seen_hosts: set[str] = set()
    for m in _MD_LINK.finditer(markup or ""):
        inner, target = m.group(1), m.group(2)
        u = _real_url(target)
        host = (urlsplit(u).hostname or "").lower()
        if not u.startswith("http") or not host or _CHROME.search(host) or host in seen_hosts:
            continue
        # Title. Bing splits one result across TWO links: the first carries the URL with a
        # breadcrumb inside it, the second carries the real title. Brave puts the title on the
        # last line of a single link. So: take the best line from this link, and if it looks
        # like a URL or breadcrumb, look ahead for the next link's text instead.
        def _pick(block: str) -> str:
            cands = [_clean(x) for x in re.split(r"\\?\n", block) if _clean(x)]
            # Reject presentation lines: images, breadcrumbs, bare URLs, and the SITE NAME —
            # "clevelandclinic.org" is a domain, not a title, and it is what engines stack above
            # the real one. A domain has no spaces and a TLD-looking tail.
            out2 = []
            for c in cands:
                if len(c) < 4 or c.startswith("![") or "›" in c:
                    continue
                if c.lower().startswith(("http://", "https://")):
                    continue
                if " " not in c and re.search(r"\.[a-z]{2,6}$", c, re.I):
                    continue
                out2.append(c)
            return max(out2, key=len) if out2 else ""

        title = _pick(inner)
        _look = markup[m.end(): m.end() + 700]
        if not title:
            nxt = _MD_LINK.search(_look)
            if nxt:
                title = _pick(nxt.group(1))
                _look = _look[nxt.end():]
        if not title:
            title = host
        # Snippet: the first real sentence-like prose after the title link. Taking "everything up
        # to the next link" is not enough — engines put a horizontal rule, a breadcrumb and rating
        # chrome between the title and the description, and that chrome is what the caller ends up
        # storing as page content. So walk the following block and take the first line that reads
        # like prose rather than layout.
        snippet = ""
        for line in re.split(r"\\?\n", _look):
            c = _clean(line)
            if len(c) < 40:                              # too short to be a description
                continue
            if c.startswith(("[", "![", "http://", "https://")) or "›" in c[:120]:
                continue
            if re.fullmatch(r"[-=_*·•\s|]+", c):          # rules and separators
                continue
            # The title is rendered again below the link on most engines. That echo is not a
            # description, and storing it produced previews whose snippet equalled their title.
            _c, _t = c.lower(), title.lower()
            if len(_t) >= 12 and (_c.startswith(_t[:40]) or _t.startswith(_c[:40])):
                continue
            snippet = c[:400]
            break
        seen_hosts.add(host)
        out.append({"url": u, "title": title,
                    "content": snippet if len(snippet) >= 40 else title})
        if len(out) >= limit:
            break
    return out


async def fetch(query: str, engine: str, limit: int = 20) -> list[dict[str, Any]]:
    """Render one engine's SERP and return [{url, title, content}]. [] on any failure."""
    q = (query or "").strip()
    if not q or engine not in ENGINES:
        return []
    try:
        url = _url(engine, q)
    except Exception as e:
        logger.warning(f"serp_browser: refusing to fetch — {e}")
        return []
    try:
        async with _sem():
            from clients import firecrawl
            # The existing two-tier ladder is enough here: measured, brave returned 23 links and
            # bing 8 through plain scrape(), because a SERP is not the thin/blocked shape that
            # forces escalation. No separate browser call to maintain.
            page = await asyncio.wait_for(firecrawl.scrape(url, timeout=RENDER_TIMEOUT_S - 5),
                                          timeout=RENDER_TIMEOUT_S)
    except asyncio.TimeoutError:
        logger.info(f"serp_browser: {engine} render timed out for '{q[:40]}'")
        return []
    except Exception as e:
        logger.warning(f"serp_browser: {engine} render failed for '{q[:40]}': {type(e).__name__}")
        return []
    markup = ((page or {}).get("markdown") or (page or {}).get("content") or "")[:_MAX_CHARS]
    if re.search(r"unusual traffic|/sorry/|are you a robot|verify you are human|recaptcha", markup, re.I):
        logger.info(f"serp_browser: {engine} served a challenge, not results")
        return []
    res = _results_from(markup, limit)
    logger.info(f"serp_browser: {engine} yielded {len(res)} links for '{q[:40]}'")
    return res


async def fetch_all(query: str, limit_per_engine: int = 20) -> list[dict[str, Any]]:
    """Render every allow-listed engine concurrently and merge, best-first, deduped by URL."""
    results = await asyncio.gather(*[fetch(query, e, limit_per_engine) for e in ENGINES],
                                   return_exceptions=True)
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r in results:
        if isinstance(r, Exception):
            continue
        for item in r:
            u = (item.get("url") or "").rstrip("/")
            if u and u not in seen:
                seen.add(u)
                merged.append(item)
    return merged
