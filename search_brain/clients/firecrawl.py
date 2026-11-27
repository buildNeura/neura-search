"""
Firecrawl client: the page reader. Firecrawl (self-hosted, firecrawl-api:3002) turns each page
into clean markdown (+ html + metadata), which we archive in sb_sources/sb_source_chunks and
split into knowledge. A key is sent only if configured (hosted firecrawl.dev).

Every fetch goes through crawl_policy first: robots.txt obeyed, the site's pace kept, and our
own User-Agent sent through Firecrawl to the site. Two tiers: a plain fetch, then a browser
render only for pages that need JavaScript to show their content. A site that refuses (an
anti-bot wall, 401, 403, 429, 503) is left alone; nothing here works around a refusal.
"""
from __future__ import annotations

import asyncio
import re
from typing import Any, Optional
from urllib.parse import urlsplit, urljoin

import httpx
from loguru import logger

import crawl_links
import crawl_policy
from config import get_settings

settings = get_settings()

_IMG_TAG = re.compile(r"<img\b[^>]*?\bsrc=[\"']([^\"']+)[\"']", re.I)
_IMG_BAD = ("data:", "blob:", ".svg", "sprite", "icon", "logo", "avatar", "1x1", "pixel", "spacer", "tracking")


def _collect_images(d: dict, html: str, base_url: str, limit: int = 8) -> list[str]:
    """Real, indexable image URLs from a scraped page: Firecrawl's `images` array (when requested) +
    og:image + a fallback parse of <img src>. Keeps http(s) only, drops data-URIs / icons / trackers,
    resolves relative URLs, dedups, caps to `limit` (lead first)."""
    out: list[str] = []
    seen: set[str] = set()

    def _add(u: str) -> None:
        u = (u or "").strip()
        if not u or u in seen:
            return
        u = urljoin(base_url, u)
        low = u.lower()
        if not low.startswith("http"):
            return
        if any(b in low for b in _IMG_BAD):
            return
        seen.add(u)
        out.append(u)

    meta = d.get("metadata") or {}
    for k in ("ogImage", "og:image", "image"):
        v = meta.get(k)
        if isinstance(v, str):
            _add(v)
    for u in (d.get("images") or []):
        if isinstance(u, str):
            _add(u)
    if len(out) < limit:
        for m in _IMG_TAG.findall(html or ""):
            _add(m)
            if len(out) >= limit:
                break
    return out[:limit]


def _host(url: str) -> str:
    try:
        h = (urlsplit(url).hostname or "").lower()
        return h[4:] if h.startswith("www.") else h
    except Exception:
        return ""


# --- publish-date extraction (zero-LLM) -------------------------------------------------------
# A scraped page's ORIGINAL publish date — required for the workbench (a source with no date isn't
# useful there). Sites declare it in HTML <meta>/OpenGraph/JSON-LD, which Firecrawl already parses
# into `metadata`. We scan a broad, lowercased key set (CMS/framework naming varies), preferring an
# explicit PUBLISHED date, falling back to MODIFIED, then JSON-LD datePublished in the raw html.
import datetime as _dt

_META_PUB_KEYS = ("published_time", "publishedtime", "article:published_time", "og:article:published_time",
                  "datepublished", "date", "pubdate", "publishdate", "dc.date", "dc.date.issued",
                  "dcterms.date", "dcterms.created", "sailthru.date", "parsely-pub-date",
                  "citation_publication_date", "citation_date", "prism.publicationdate", "timestamp")
_META_MOD_KEYS = ("modified_time", "modifiedtime", "article:modified_time", "og:updated_time",
                  "datemodified", "lastmod", "last-modified", "revised")
_JSONLD_PUBDATE = re.compile(r'"date(?:Published|Created)"\s*:\s*"([^"]{4,40})"', re.I)
_ISO_DATE_IN = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
_SLASH_DATE_IN = re.compile(r"\b(\d{4})/(\d{1,2})/(\d{1,2})\b")
_META_TAG = re.compile(r"<meta\b[^>]*>", re.I)
_META_ATTR = re.compile(r"""([\w:.\-]+)\s*=\s*["']([^"']*)["']""")
_HTML_SCAN_CAP = 250_000   # bound the raw-HTML regex scan (head + early JSON-LD sit near the top)


def _meta_from_html(raw_html: str) -> dict:
    """Parse <meta name|property|itemprop=… content=…> from raw HTML into {key.lower(): content} —
    Firecrawl's `metadata` dict frequently omits date keys that ARE present as head meta tags."""
    out: dict = {}
    for tag in _META_TAG.findall(raw_html or "")[:400]:
        attrs = {k.lower(): v for k, v in _META_ATTR.findall(tag)}
        key = (attrs.get("property") or attrs.get("name") or attrs.get("itemprop") or "").lower()
        val = attrs.get("content")
        if key and val and key not in out:
            out[key] = val
    return out


def _one_meta(v: Any) -> str:
    """Coerce a metadata value (str | list | None) to a single string."""
    if isinstance(v, str):
        return v
    if isinstance(v, (list, tuple)) and v:
        return _one_meta(v[0])
    return ""


def _parse_meta_date(s: str) -> Optional[str]:
    """A metadata date string → validated 'YYYY-MM-DD' or None. Handles ISO-8601 (with time/tz),
    'YYYY-MM-DD' and 'YYYY/M/D'; rejects implausible years and invalid month/day."""
    s = (s or "").strip()
    if not s:
        return None
    m = _ISO_DATE_IN.search(s) or _SLASH_DATE_IN.search(s)
    if not m:
        return None
    try:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if not (1990 <= y <= 2100):
            return None
        return _dt.date(y, mo, d).isoformat()       # validates month/day
    except (ValueError, TypeError):
        return None


def _publish_date(meta: dict, html: str = "") -> Optional[str]:
    """Best original publish date for a scraped page as 'YYYY-MM-DD', or None. Preference:
    explicit PUBLISHED date (metadata dict → head <meta> tags → JSON-LD datePublished) → MODIFIED
    date. Reads data the scrape already returned (metadata + raw HTML) — zero-LLM, zero extra IO."""
    scan = (html or "")[:_HTML_SCAN_CAP]
    ml = {str(k).lower(): v for k, v in (meta or {}).items()}
    for k, v in _meta_from_html(scan).items():           # merge head meta tags (dict often omits dates)
        ml.setdefault(k, v)
    for k in _META_PUB_KEYS:
        d = _parse_meta_date(_one_meta(ml.get(k)))
        if d:
            return d
    m = _JSONLD_PUBDATE.search(scan)
    if m:
        d = _parse_meta_date(m.group(1))
        if d:
            return d
    for k in _META_MOD_KEYS:
        d = _parse_meta_date(_one_meta(ml.get(k)))
        if d:
            return d
    return None


_MAX_REDIRECTS = 5   # SSRF guard: hops we manually follow (re-validating each) in the direct fetchers
_MAX_CHARS = 80000   # cap raw text we keep per page (archival + extraction budget). Raised from
                     # 24000 for whole-page coverage (extraction v2); safety ceiling vs runaway pages.


def available() -> bool:
    return bool(settings.firecrawl_api_url)


# Markers that mean the site refused the bot (an anti-bot or block wall), not the article — so we
# neither archive the wall nor try again another way. Kept short and high-precision.
_BLOCK_MARKERS = (
    "access denied", "permission to access", "you don't have permission", "request blocked",
    "are you a robot", "verify you are human", "captcha", "cloudflare",
    "403 forbidden", "attention required",
)
# "Enable JavaScript" is not a refusal: the page builds itself in the browser, so it is rendered.
_NEEDS_JS_MARKERS = ("enable javascript",)
# Answers that mean no: leave the page alone (429 and 503 also slow the bot on that site).
_REFUSED_STATUS = frozenset({401, 403, 429, 503})
_GONE_STATUS = frozenset({404, 410})


_MD_LINK_RE = re.compile(r"\[[^\]]*\]\([^)]*\)")
_MD_IMG_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_MD_PUNCT_RE = re.compile(r"[\s*#>|_-]+")
# Six+ consecutive word-ish tokens — the cheapest "this is a sentence, not a menu" test.
_PROSE_RE = re.compile(r"(?:\b[\w'’-]+\b[ ,;:]+){5}\b[\w'’-]+\b")


def _contentless(md: str) -> bool:
    """Long, but not the page: a navigation shell with nothing but links in it.

    A JS-rendered site serves its chrome first and paints content client-side. The fetch
    engine captures that shell, which is often SEVERAL KILOBYTES of link markup — so a pure
    length test calls it a success and the ladder never escalates to the browser render.
    carboncredits.com cost 114 junk nodes over a month exactly this way: 6,000 characters of
    nav, zero prices, never once rendered, and re-fetched on every carbon query because a
    stub node can never satisfy coverage.

    DELIBERATELY CONSERVATIVE — both conditions, and both tuned against measured data rather
    than taste. Over a random 220-source sample: strip the links out and genuine pages retain
    at least 2.3% of their text (median 69%), while the nav shell retained 0.4% and contained
    no sentence anywhere. An earlier cut used a link-density test alone and flagged oilprice,
    agentadvice and followalice — all of which are link-heavy AND real, and all of which had
    produced good paragraph tiles. Escalating those would have spent browser renders (and the
    sites' bandwidth) re-fetching pages we already had, so the bar stays where the data is.
    """
    t = (md or "").strip()
    if not t:
        return True
    stripped = _MD_LINK_RE.sub(" ", _MD_IMG_RE.sub(" ", t))
    stripped = _MD_PUNCT_RE.sub(" ", stripped).strip()
    if len(stripped) / len(t) >= 0.02:     # real text survives link-stripping
        return False
    return not _PROSE_RE.search(stripped)  # ...and not one sentence in the whole document


def _looks_blocked(md: str) -> bool:
    """Not real content: an anti-bot/consent wall, a stub, or a nav-only shell.

    After the plain fetch, a stub or a shell means RENDER (the page needs JavaScript, which is
    what carboncredits.com needed and never got) and a wall means stop (see _refused); after
    the render it means skip without archiving. Only a wall strikes the domain, and striking
    requires real anti-bot vocabulary, so this cannot be used to suppress a legitimate site by
    pointing thin URLs at it.
    """
    t = (md or "").strip()
    if len(t) < 250:                       # too thin to be a real article
        return True
    head = t[:600].lower()
    if any(m in head for m in _BLOCK_MARKERS + _NEEDS_JS_MARKERS):
        return True
    return _contentless(t)


def _wall(md: str) -> bool:
    """The text is the site's refusal page (anti-bot vocabulary near the top)."""
    head = (md or "").strip()[:600].lower()
    return any(m in head for m in _BLOCK_MARKERS)


def _status(page: Optional[dict]) -> Optional[int]:
    try:
        return int((page or {}).get("status") or 0) or None
    except (TypeError, ValueError):
        return None


def _refused(page: Optional[dict]) -> bool:
    """The site said no to the bot: a refusing status or a wall. Not retried in any other way."""
    if not page:
        return False
    return _status(page) in _REFUSED_STATUS or _wall(page.get("markdown") or "")


# --- F9: per-domain RUNG MEMORY --------------------------------------------------------------
# Without memory the ladder re-learns every domain on every URL: a JavaScript site costs a doomed
# plain fetch (1-6s) before its render, and a site that refuses the bot is asked again and again.
# Remember the outcome per host:
#   'render'       → the plain fetch only gets a JavaScript shell here: render straight away.
#                    Re-probed after RENDER_TTL so a site that changes falls back to the plain fetch.
#   'hard_blocked' → the site refused the bot (a wall) at least twice: leave it alone for
#                    BLOCK_TTL instead of asking again.
# Small PG table (survives deploys) + bounded in-process cache (one PK lookup per scrape at most).
# ── Global scrape-load caps (incident 2026-07-27) ────────────────────────────────────────
# Concurrency was bounded INSIDE one grow (Semaphore(4) in web_growth_graph) but unbounded
# ACROSS grows: 15 concurrent grows ran ~60 simultaneous fetches and the playwright renderer
# thrashed at 99% of its memory ceiling — warm searches went 0.9s → 10.4s. These two gates
# bound the BOX, not the grow: however many grows are running, at most _SCRAPE_MAX fetches are
# in flight and at most _RENDER_MAX of them may hold a browser render. A single user-facing
# grow (≤4 concurrent fetches) never queues; a query storm becomes a queue instead of a
# brownout. Lazy init: the semaphores must bind to the serving event loop, not import time.
# Both are the operator's to set (FETCH_MAX_IN_FLIGHT, RENDER_MAX_IN_FLIGHT): they describe how
# much this box's Firecrawl can take, so they move together with Firecrawl's own capacity.
_SCRAPE_MAX = max(1, int(settings.fetch_max_in_flight))
_RENDER_MAX = max(1, min(int(settings.render_max_in_flight), _SCRAPE_MAX))
_SCRAPE_SEM: "asyncio.Semaphore | None" = None
_RENDER_SEM: "asyncio.Semaphore | None" = None


def _load_sems() -> tuple["asyncio.Semaphore", "asyncio.Semaphore"]:
    global _SCRAPE_SEM, _RENDER_SEM
    if _SCRAPE_SEM is None:
        _SCRAPE_SEM = asyncio.Semaphore(_SCRAPE_MAX)
        _RENDER_SEM = asyncio.Semaphore(_RENDER_MAX)
    return _SCRAPE_SEM, _RENDER_SEM


_RUNG_RENDER_TTL_S = 7 * 86400
_RUNG_BLOCK_TTL_S = 1 * 86400
_RUNG_CACHE: dict[str, tuple[float, str]] = {}   # domain -> (monotonic_at, rung)
_RUNG_CACHE_MAX = 5000
_RUNG_DDL = ("CREATE TABLE IF NOT EXISTS sb_domain_rungs ("
             "domain VARCHAR(255) PRIMARY KEY, rung VARCHAR(16) NOT NULL, "
             "ok_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), fail_count INT DEFAULT 0)")
_rung_schema_ready = False


def _rung_ttl(rung: str) -> int:
    return _RUNG_BLOCK_TTL_S if rung == "hard_blocked" else _RUNG_RENDER_TTL_S


async def _rung_pool():
    global _rung_schema_ready
    from database import get_knowledge_pool
    kpool = await get_knowledge_pool()
    if not _rung_schema_ready:
        await kpool.execute(_RUNG_DDL)
        _rung_schema_ready = True
    return kpool


async def _rung_get(domain: str) -> Optional[str]:
    """The remembered rung for a domain, or None (unknown/expired/error → full ladder)."""
    if not domain or len(domain) > 255:
        return None
    import time as _t
    hit = _RUNG_CACHE.get(domain)
    if hit and _t.monotonic() - hit[0] < _rung_ttl(hit[1]):
        return hit[1]
    try:
        kpool = await _rung_pool()
        row = await kpool.fetchrow(
            "SELECT rung, fail_count, EXTRACT(EPOCH FROM (NOW() - ok_at)) AS age_s "
            "FROM sb_domain_rungs WHERE domain=$1", domain)
        if not row:
            return None
        if float(row["age_s"] or 0) > _rung_ttl(row["rung"]):
            return None                                    # expired → re-probe the full ladder
        # hard_blocked is authoritative only after ≥2 strikes — one URL's anti-bot stub (or a
        # transient hiccup) must not 24h-block a whole domain.
        if row["rung"] == "hard_blocked" and int(row["fail_count"] or 0) < 2:
            return None
        if len(_RUNG_CACHE) > _RUNG_CACHE_MAX:
            _RUNG_CACHE.clear()
        _RUNG_CACHE[domain] = (_t.monotonic(), row["rung"])
        return row["rung"]
    except Exception:
        return None                                        # memory is an optimization, never a gate


async def _rung_set(domain: str, rung: str) -> None:
    if not domain or len(domain) > 255 or rung not in ("direct", "render", "hard_blocked"):
        return
    import time as _t
    try:
        kpool = await _rung_pool()
        # strike increment computed in Python: reusing $2 in both a varchar column position and a
        # text comparison makes asyncpg raise AmbiguousParameterError (verified live).
        inc = 1 if rung == "hard_blocked" else 0
        await kpool.execute(
            "INSERT INTO sb_domain_rungs (domain, rung, ok_at, fail_count) "
            "VALUES ($1, $2, NOW(), $3) "
            "ON CONFLICT (domain) DO UPDATE SET rung=$2, ok_at=NOW(), "
            "fail_count = CASE WHEN $3 > 0 THEN sb_domain_rungs.fail_count + 1 ELSE 0 END",
            domain, rung, inc)
        if len(_RUNG_CACHE) > _RUNG_CACHE_MAX:
            _RUNG_CACHE.clear()
        _RUNG_CACHE[domain] = (_t.monotonic(), rung)
    except Exception:
        pass


async def scrape(url: str, timeout: float = 30.0, *, report: Optional[dict] = None,
                 keep_noindex: bool = False, max_wait: Optional[float] = None) -> Optional[dict[str, Any]]:
    """Scrape a URL → {url, title, markdown, html, content, links, ...} or None. Self-hosted
    Firecrawl only. Returns None when the page is empty, gone, refused or disallowed by
    robots.txt (so callers fall back to their own snippet instead of archiving garbage), and when
    the page asks not to be indexed (<meta name="robots" content="noindex">). keep_noindex=True
    returns such a page with empty text and noindex=True, for the bots that follow its links.
    `report`, when given, receives why no page came back: {"why": ..., "status": ...}, and
    "fetched": True once a request really went to the site. max_wait: how long to wait for the
    site's turn (default half the timeout; the bots, which are in no hurry, wait longer).

    TWO TIERS, both from this machine under our own name:
      1. fastMode → Firecrawl's fetch engine, plain HTTP (~1-3s) — enough for most pages.
      2. Only when tier 1 got a JavaScript shell, a stub or no answer → a browser render.
    A refusal on either tier ends it: no further attempt in any other way.
    F9 rung-memory steers the ladder per domain: known JavaScript sites skip tier 1; sites that
    refused the bot are left alone inside their block TTL."""
    report = report if report is not None else {}
    url = crawl_links.normalize(url) or ""
    if not url:
        report["why"] = crawl_policy.NOT_WEB
        return None
    report["max_wait"] = max_wait
    dom = _host(url)
    rung = await _rung_get(dom)
    if rung == "hard_blocked":
        logger.info(f"firecrawl: {dom} refused this bot recently — leaving {url} alone")
        report["why"] = "blocked"
        return None
    scrape_sem, _ = _load_sems()
    async with scrape_sem:
        page = await _scrape_ladder(url, dom, rung, timeout, report)
    if page is not None and page.get("noindex") and not keep_noindex:
        report["why"] = "noindex"
        return None
    return page


async def _stop_on_no(page: Optional[dict], url: str, dom: str, report: Optional[dict] = None) -> bool:
    """True when the answer ends the ladder: the page is gone, or the site refused the bot. A
    wall strikes the domain (rung memory); a refusing status alone does not, because a single
    URL that 403s says nothing about the rest of the site."""
    report = report if report is not None else {}
    if not page:
        return False
    if _status(page) in _GONE_STATUS:
        report.update(why="gone", status=_status(page))
        return True
    if _refused(page):
        logger.info(f"firecrawl: {url} refused this bot (status {_status(page)}) — leaving it")
        report.update(why="refused", status=_status(page))
        if _wall(page.get("markdown") or ""):
            await _rung_set(dom, "hard_blocked")
        return True
    return False


async def _scrape_ladder(url: str, dom: str, rung, timeout: float,
                         report: Optional[dict] = None) -> Optional[dict[str, Any]]:
    report = report if report is not None else {}
    if rung != "render":
        page = await _firecrawl_scrape(url, timeout, fast=True, report=report)
        if await _stop_on_no(page, url, dom, report):
            return None
        if page and page.get("noindex"):
            return page                              # it asked not to be kept: no render either
        if report.get("why") in _NOT_ADMITTED:
            return None                              # robots.txt or the site's pace said no
        if page and not _looks_blocked(page.get("markdown") or ""):
            logger.info(f"firecrawl scrape via=direct for {url}")
            if rung is not None:                     # was remembered as something else → correct it
                await _rung_set(dom, "direct")
            return page
        logger.info(f"firecrawl: plain fetch got no content for {url} — rendering in the browser")
    else:
        logger.info(f"firecrawl: rung-memory says {dom} needs JavaScript — rendering")
    _, render_sem = _load_sems()
    fetched, wait = report.get("fetched"), report.get("max_wait")
    report.clear()
    report["max_wait"] = wait
    if fetched:
        report["fetched"] = True
    async with render_sem:                     # playwright is the scarce resource — cap it hardest
        page = await _firecrawl_scrape(url, timeout, fast=False, report=report)
    if not page:
        report.setdefault("why", "failed")
        return None       # fetch failure ≠ block (dead URL / timeout) — never strike the domain
    if await _stop_on_no(page, url, dom, report):
        return None
    if page.get("noindex"):
        return page
    if _looks_blocked(page.get("markdown") or ""):
        # Thin-but-markerless = dead/empty page → skip WITHOUT striking the domain: extract mode
        # lets users submit arbitrary URLs, so thin-page strikes would let two crafted dead links
        # suppress a whole legitimate domain's growth for 24h (censorship-DoS).
        logger.info(f"firecrawl: thin page for {url} — skipping")
        report["why"] = "thin"
        return None
    logger.info(f"firecrawl scrape via=render for {url}")
    await _rung_set(dom, "render")
    return page


async def scrape_direct(url: str, timeout: float = 6.0) -> Optional[dict[str, Any]]:
    """Tier-1 ONLY (fetch engine, plain HTTP, no browser): the page, or None when
    refused/thin/failed. For latency-bounded callers (grow's scrape-first window) — a JavaScript
    site returns None in about a second instead of burning the window on a browser render; the
    caller falls back to its snippet and leaves the full scrape to its background deepen."""
    # F9 rung-memory: a domain KNOWN to need a render (or that refused the bot) can't succeed on
    # tier 1 — return None in ~0ms so the latency-bounded caller falls to its snippet instead of
    # burning its window on a doomed fetch.
    dom = _host(url)
    rung = await _rung_get(dom)
    if rung in ("render", "hard_blocked"):
        return None
    page = await _firecrawl_scrape(url, timeout, fast=True)
    if await _stop_on_no(page, url, dom):
        return None
    if page and not _looks_blocked(page.get("markdown") or ""):
        return page
    return None


def _firecrawl_headers() -> dict:
    if settings.firecrawl_api_key and settings.firecrawl_api_key != "self-hosted":
        return {"Authorization": f"Bearer {settings.firecrawl_api_key}"}
    return {}


_NOT_ADMITTED = (crawl_policy.NOT_WEB, crawl_policy.NOT_PUBLIC, crawl_policy.ROBOTS_NO,
                 crawl_policy.PACE_NO, crawl_policy.CLOCK_NO)


def _page_directives(raw_html: str, base: str) -> tuple[set, list]:
    """(robots meta directives, links) of one page. Run in a worker thread: the scans are
    linear, but a 2 MB page still takes a moment the event loop should not wait for."""
    directives = crawl_links.robots_meta(raw_html)
    links = [] if "nofollow" in directives else crawl_links.links_in_html(raw_html, base)
    return directives, links


async def _final_url_ok(url: str, meta: dict) -> bool:
    """Firecrawl follows redirects itself; a page it landed on that robots.txt disallows is
    dropped, as if it had not been fetched."""
    final = (meta or {}).get("url") or url
    if final == url:
        return True
    try:
        return await crawl_policy.allowed(final)
    except Exception:
        return False


async def _ask_firecrawl(url: str, payloads: list[dict], timeout: float,
                         report: dict) -> Optional[dict[str, Any]]:
    """One page read through Firecrawl, inside crawl_policy.turn(): the site's turn first, and at
    most one of our requests to the site in flight until its answer is in, so Firecrawl's own
    queue cannot bunch two requests together. `payloads` are tried in order while Firecrawl
    answers 400 (a build that rejects a format; the site was not asked). Returns Firecrawl's
    data dict, or None with report["why"] set."""
    wait = report.get("max_wait")
    async with crawl_policy.turn(url, max_wait=float(wait) if wait else max(1.0, timeout / 2)) as why:
        if why:
            logger.info(f"crawler: not fetching {url}: {why}")
            report["why"] = why
            return None
        report["fetched"] = True
        for i, payload in enumerate(payloads):
            try:
                async with httpx.AsyncClient(timeout=timeout) as client:
                    resp = await client.post(f"{settings.firecrawl_api_url}/v1/scrape",
                                             headers=_firecrawl_headers(), json=payload)
                if resp.status_code == 400 and i + 1 < len(payloads):
                    continue
                resp.raise_for_status()
                body = resp.json()
            except Exception as e:
                logger.warning(f"firecrawl scrape failed for {url}: {e}")
                report["why"] = "failed"
                return None
            if not body.get("success"):
                report["why"] = "failed"
                return None
            d = body.get("data", {}) or {}
            meta = d.get("metadata", {}) or {}
            crawl_policy.note_status(url, meta.get("statusCode") or meta.get("status_code"))
            return d
    report["why"] = "failed"
    return None


async def _firecrawl_scrape(url: str, timeout: float = 30.0, fast: bool = False,
                            report: Optional[dict] = None) -> Optional[dict[str, Any]]:
    """Self-hosted Firecrawl scrape → {url, title, markdown, html, content, status, ...}, or None
    on failure, empty or not admitted. An empty page that answered with a refusing or gone status
    comes back as {url, status, markdown: ""} so the ladder stops instead of rendering it.
    fast=True sends fastMode (fetch engine) and MUST omit waitFor: any browser-only option steers
    Firecrawl's engine selection to playwright, defeating the cheap tier."""
    report = report if report is not None else {}
    if not url or not available():
        report["why"] = "failed"
        return None
    # onlyMainContent: Firecrawl strips nav/header/footer/sidebars (readability) server-side
    # → the markdown is the article/thread body, so extraction isn't starved by nav junk
    # (the main reason forum/thin pages fell back to shallow).
    # NOTE: this Firecrawl build does NOT accept "images" as a format — sending it makes the
    # WHOLE request 400 (so every scrape returned nothing). Images are recovered from the
    # html/metadata by _collect_images instead.
    # rawHtml: the FULL document (incl. <head>) — needed to read the publish date from
    # <meta article:published_time>/JSON-LD datePublished, which onlyMainContent strips from
    # `html` and which Firecrawl's `metadata` dict often omits. Parsed then discarded (not
    # stored) — the workbench needs a date on every source.
    # headers: our User-Agent, which Firecrawl sends to the site on both tiers.
    payload = ({"url": url, "formats": ["markdown", "html", "rawHtml"],
                "fastMode": True, "onlyMainContent": True,
                "headers": crawl_policy.headers()} if fast else
               {"url": url, "formats": ["markdown", "html", "rawHtml"],
                "waitFor": 2000, "onlyMainContent": True,
                "headers": crawl_policy.headers()})
    d = await _ask_firecrawl(url, [payload], timeout, report)
    if d is None:
        return None
    meta = d.get("metadata", {}) or {}
    status = meta.get("statusCode") or meta.get("status_code")
    if not await _final_url_ok(url, meta):
        logger.info(f"crawler: {url} redirected to a page robots.txt disallows — dropped")
        report["why"] = crawl_policy.ROBOTS_NO
        return None
    raw_html = d.get("rawHtml") or d.get("html") or ""
    final = (meta.get("url") if isinstance(meta.get("url"), str) else None) or url
    directives, links = await asyncio.to_thread(_page_directives, raw_html, final)
    md = (d.get("markdown") or "")[:_MAX_CHARS]
    if ("noindex" in directives and not _wall(md)
            and _status({"status": status}) not in (_REFUSED_STATUS | _GONE_STATUS)):
        return {"url": url, "status": status, "markdown": "", "content": "", "title": "",
                "noindex": True, "nofollow": "nofollow" in directives, "links": links}
    if not md.strip():
        stub = {"url": url, "status": status, "markdown": ""}
        if _status(stub) in (_REFUSED_STATUS | _GONE_STATUS):
            return stub
        report["why"] = "thin"
        return None
    html = (d.get("html") or "")[:_MAX_CHARS]
    # Fetch meter (cost audit 2026-07-25): renders are the line to price (a render pulls the
    # page's scripts and images too, ~0.5–1.5 MB on the wire). Fire-and-forget; never in the
    # fetch's critical path.
    try:
        import fetch_meter
        fetch_meter.record("fc_fast" if fast else "fc_render",
                           len(md) + len(html), render=(not fast))
    except Exception:
        pass
    return {
        "url": url,
        "title": meta.get("title") or "",
        "markdown": md,
        "html": html,
        "content": md,
        "status": status,   # final HTTP status → dead-link guard
        "images": _collect_images(d, html, url),   # real source-page images (lead first)
        "published_date": _publish_date(meta, d.get("rawHtml") or html),   # original publish date (workbench)
        "links": links,                            # for the bots (crawler.py); none when nofollow
        "nofollow": "nofollow" in directives,
    }


# ---------------------------------------------------------------------------
# Structured scrape — raw-HTML variant for the zero-LLM page extractor.
#
# The normal scrape() uses onlyMainContent:True, which strips <head> — exactly
# where schema.org JSON-LD lives — and item grids often sit in the "chrome"
# readability removes. scrape_structured() fetches the WHOLE document and
# plucks JSON-LD / rel=next / video URLs from the full raw HTML BEFORE any
# truncation (catalog pages blow past _MAX_CHARS long before the markup).
# ---------------------------------------------------------------------------

_RAW_HTML_MAX = 600_000   # DOM-heuristic tier needs the item grid; JSON-LD is plucked pre-cap anyway

_JSONLD_RE = re.compile(
    r"<script\b[^>]*type\s*=\s*[\"']application/ld\+json[\"'][^>]*>(.*?)</script>",
    re.I | re.S,
)
_NEXT_LINK_RE = re.compile(
    r"<link\b[^>]*rel\s*=\s*[\"']next[\"'][^>]*href\s*=\s*[\"']([^\"']+)[\"']"
    r"|<link\b[^>]*href\s*=\s*[\"']([^\"']+)[\"'][^>]*rel\s*=\s*[\"']next[\"']",
    re.I,
)
_OG_VIDEO_RE = re.compile(
    r"<meta\b[^>]*(?:property|name)\s*=\s*[\"']og:video(?::url|:secure_url)?[\"'][^>]*content\s*=\s*[\"']([^\"']+)[\"']"
    r"|<meta\b[^>]*content\s*=\s*[\"']([^\"']+)[\"'][^>]*(?:property|name)\s*=\s*[\"']og:video(?::url|:secure_url)?[\"']",
    re.I,
)
_VIDEO_SRC_RE = re.compile(r"<(?:video|source)\b[^>]*src\s*=\s*[\"']([^\"']+)[\"']", re.I)


def _pluck_jsonld(raw_html: str) -> list[str]:
    return [m.strip() for m in _JSONLD_RE.findall(raw_html or "") if m.strip()]


# --- Hidden framework-state JSON (React/Next/Apollo/Vue) --------------------------------------
# Modern sites (Yelp, MSN, many catalogs) put their REAL records NOT in ld+json but in the JS state
# their frontend hydrates from: <script id="__NEXT_DATA__">, hypernova/application-json script blobs,
# and window.__APOLLO_STATE__ / __INITIAL_STATE__ assignments. Plucking these lets the extractor pull
# records even when there's no schema.org markup. Bounded + best-effort; the extractor walks them.
_NEXT_DATA_RE = re.compile(
    r"<script\b[^>]*\bid\s*=\s*[\"']__NEXT_DATA__[\"'][^>]*>(.*?)</script>", re.I | re.S)
_JSON_SCRIPT_RE = re.compile(
    r"<script\b[^>]*\btype\s*=\s*[\"']application/json[\"'][^>]*>(.*?)</script>", re.I | re.S)
_STATE_ASSIGN_RE = re.compile(
    r"(?:window|self)\s*\.\s*"
    r"(?:__APOLLO_STATE__|__INITIAL_STATE__|__PRELOADED_STATE__|__NUXT__|__REDUX_STATE__)\s*=\s*",
    re.I)


def _balanced_json(s: str, start: int, cap: int = _RAW_HTML_MAX) -> str:
    """Substring s[start:] up to the bracket that balances s[start] ('{' or '['), respecting JS
    strings/escapes. '' if unbalanced within cap. Only the outer bracket type is counted, which is
    correct for well-formed JSON (a different inner bracket type is self-balancing)."""
    if start >= len(s) or s[start] not in "{[":
        return ""
    open_ch = s[start]
    close_ch = "}" if open_ch == "{" else "]"
    depth = 0
    in_str = False
    quote = ""
    esc = False
    end = min(len(s), start + cap)
    for i in range(start, end):
        c = s[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == quote:
                in_str = False
            continue
        if c in "\"'":
            in_str = True
            quote = c
        elif c == open_ch:
            depth += 1
        elif c == close_ch:
            depth -= 1
            if depth == 0:
                return s[start:i + 1]
    return ""


def _pluck_state_json(raw_html: str, limit: int = 12) -> list[str]:
    """Raw JSON blobs from framework state containers. Returns candidate JSON strings (each starts
    with '{' or '['), deduped and bounded. Hypernova bodies wrapped in an HTML comment are unwrapped."""
    html = raw_html or ""
    out: list[str] = []
    seen: set[str] = set()

    def _add(blob: str) -> None:
        b = (blob or "").strip()
        if b.startswith("<!--") and b.endswith("-->"):
            b = b[4:-3].strip()   # hypernova HTML-comment wrapper
        if len(b) < 40 or b[0] not in "{[":
            return
        key = b[:120]
        if key in seen:
            return
        seen.add(key)
        out.append(b[:_RAW_HTML_MAX])

    for m in _NEXT_DATA_RE.finditer(html):
        _add(m.group(1))
        if len(out) >= limit:
            return out[:limit]
    for m in _JSON_SCRIPT_RE.finditer(html):
        _add(m.group(1))
        if len(out) >= limit:
            return out[:limit]
    for m in _STATE_ASSIGN_RE.finditer(html):
        i = m.end()
        while i < len(html) and html[i] in " \t\r\n":
            i += 1
        blob = _balanced_json(html, i)
        if blob:
            _add(blob)
        if len(out) >= limit:
            break
    return out[:limit]


def _pluck_next_link(raw_html: str, base_url: str) -> Optional[str]:
    m = _NEXT_LINK_RE.search(raw_html or "")
    if not m:
        return None
    href = m.group(1) or m.group(2) or ""
    return urljoin(base_url, href) if href else None


def _pluck_videos(raw_html: str, base_url: str, limit: int = 8) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for m in _OG_VIDEO_RE.finditer(raw_html or ""):
        u = urljoin(base_url, (m.group(1) or m.group(2) or "").strip())
        if u.lower().startswith("http") and u not in seen:
            seen.add(u); out.append(u)
    for m in _VIDEO_SRC_RE.findall(raw_html or ""):
        u = urljoin(base_url, m.strip())
        if u.lower().startswith("http") and not u.lower().startswith("blob:") and u not in seen:
            seen.add(u); out.append(u)
    return out[:limit]


async def _plain_fetch(url: str, timeout: float = 15.0) -> str:
    """One plain GET of the whole document (2MB cap) through crawl_policy: robots.txt, the site's
    pace, our User-Agent, every redirect hop checked. '' on refusal, error or a 4xx/5xx."""
    try:
        r = await crawl_policy.fetch(url, timeout=timeout, max_bytes=2_000_000,
                                     extra_headers={"Accept": "text/html,application/xhtml+xml"},
                                     max_wait=max(1.0, timeout / 2))
    except crawl_policy.Refused as e:
        logger.info(f"crawler: not fetching {url}: {e}")
        return ""
    except Exception as e:
        logger.info(f"firecrawl raw fetch fallback failed for {url}: {type(e).__name__}")
        return ""
    return r.text if r.status < 400 else ""


_raw_fetch = _plain_fetch


async def _fc_structured(url: str, timeout: float, fast: bool,
                         wait_ms: int = 3500) -> Optional[dict[str, Any]]:
    """One whole-document Firecrawl scrape (onlyMainContent:False, rawHtml requested with a
    400-retry for builds that reject the format). fast=True = fetch engine; fast=False = browser
    render. `wait_ms` is the browser-render settle time. Admitted by crawl_policy first."""
    payloads = []
    for formats in (["markdown", "html", "rawHtml"], ["markdown", "html"]):
        if fast:
            # fast tier MUST omit waitFor: any browser-only option steers Firecrawl's engine
            # selection to playwright, silently spending a render.
            payloads.append({"url": url, "formats": formats, "fastMode": True,
                             "onlyMainContent": False, "headers": crawl_policy.headers()})
        else:
            # settle time: client-rendered catalogs (Angular/React PLPs) hydrate their product
            # grid AFTER first paint — 2s often captured only the nav shell.
            payloads.append({"url": url, "formats": formats, "waitFor": max(1000, int(wait_ms)),
                             "onlyMainContent": False, "headers": crawl_policy.headers()})
    d = await _ask_firecrawl(url, payloads, timeout, {})
    if d is None:
        return None
    if not await _final_url_ok(url, d.get("metadata", {}) or {}):
        logger.info(f"crawler: {url} redirected to a page robots.txt disallows — dropped")
        return None
    return d


def _structured_blocked(d: Optional[dict[str, Any]]) -> bool:
    """A structured fetch that got nothing usable: nothing came back, or the text reads like a
    wall or a shell AND there's no JSON-LD to extract from anyway."""
    if not d:
        return True
    md = d.get("markdown") or ""
    raw = d.get("rawHtml") or ""
    return _looks_blocked(md) and "ld+json" not in raw


def _structured_refused(d: Optional[dict[str, Any]]) -> bool:
    """The site said no (refusing status or a wall) or the page is gone: not rendered, not retried."""
    if not d:
        return False
    meta = d.get("metadata", {}) or {}
    page = {"status": meta.get("statusCode") or meta.get("status_code"),
            "markdown": d.get("markdown") or ""}
    return _refused(page) or _status(page) in _GONE_STATUS


def answer_was_no(page: Optional[dict[str, Any]]) -> Optional[str]:
    """For a page dict from scrape_structured(): 'gone' (404/410), 'refused' (a refusing status
    or a wall), 'noindex' (the page asks not to be kept), else None."""
    if not page:
        return None
    if page.get("noindex"):
        return "noindex"
    if _status(page) in _GONE_STATUS:
        return "gone"
    return "refused" if _refused(page) else None


async def scrape_structured(url: str, timeout: float = 30.0,
                            prefer_render: bool = False) -> Optional[dict[str, Any]]:
    """Whole-document scrape for structured extraction → {url, title, markdown, html, raw_html,
    images, videos, jsonld_raw, next_link, status, via} or None.

    TWO TIERS, mirroring scrape():
      1. fastMode fetch — enough for most catalogs.
      2. Only when tier 1 got no usable content → a browser render, for pages that build
         themselves with JavaScript.
    A refusal (status or wall) ends it, and the refusal is returned as-is so the caller can say
    the site blocks extraction. prefer_render=True skips tier 1 (callers pass it for page 2+ of
    a site whose page 1 needed the render). `via` reports which tier served the page
    ('direct'|'render') so callers can carry that hint forward."""
    if not url:
        return None
    data: Optional[dict[str, Any]] = None
    via = "direct"
    if available():
        if not prefer_render:
            data = await _fc_structured(url, timeout, fast=True)
        if not _structured_refused(data) and _structured_blocked(data):
            if not prefer_render:
                logger.info(f"firecrawl structured: plain fetch got no content for {url} — rendering")
            rendered = await _fc_structured(url, timeout, fast=False)
            if rendered:
                data, via = rendered, "render"
    d = data or {}
    meta = d.get("metadata", {}) or {}
    raw_html = d.get("rawHtml") or ""
    if via == "direct" and d and not _structured_refused(d) and (not raw_html or "ld+json" not in raw_html):
        # Only on the plain fast-fetch tier: rawHtml may be unavailable (head stripped) — one plain
        # GET recovers the full document. Never after a render (it already carries the full
        # document) and never after a refusal.
        fetched = await _raw_fetch(url)
        if len(fetched) > len(raw_html):
            raw_html = fetched
    md = (d.get("markdown") or "")[:_MAX_CHARS]
    if d and not _structured_refused(d) and raw_html:
        directives = await asyncio.to_thread(crawl_links.robots_meta, raw_html)
        if "noindex" in directives:                # the page asks not to be kept: nothing is
            return {"url": url, "status": meta.get("statusCode") or meta.get("status_code"),
                    "markdown": "", "noindex": True, "via": via}
    html = (d.get("html") or "")[:_MAX_CHARS]
    jsonld_raw = _pluck_jsonld(raw_html)
    state_json_raw = _pluck_state_json(raw_html)
    if not md.strip() and not raw_html.strip():
        return None
    if _looks_blocked(md) and not jsonld_raw and not state_json_raw and not raw_html.strip():
        return None
    return {
        "url": url,
        "title": meta.get("title") or "",
        "markdown": md,
        "html": html,
        "raw_html": raw_html[:_RAW_HTML_MAX],
        "status": meta.get("statusCode") or meta.get("status_code"),
        "images": _collect_images(d, html or raw_html, url),
        "videos": _pluck_videos(raw_html, url),
        "jsonld_raw": jsonld_raw,
        "state_json_raw": state_json_raw,   # framework-state JSON (React/Next/Apollo) — hidden records
        "next_link": _pluck_next_link(raw_html, url),
        "published_date": _publish_date(meta, raw_html),   # original publish date (meta/JSON-LD)
        "via": via,   # 'direct' | 'render'
    }
