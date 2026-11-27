"""
Firecrawl scraper client — the crawler's raw-page engine.

Tavily DISCOVERS candidate URLs; Firecrawl SCRAPES each one's full page into clean
markdown (+ html + metadata) which we (a) archive raw in sb_sources/sb_source_chunks and
(b) feed to the LLM for Q&A extraction. Self-hosted Firecrawl (firecrawl-api:3002) needs
no key; a key is sent if configured (hosted firecrawl.dev). Mirrors the manager's
browser_utils._firecrawl_scrape request shape.
"""
from __future__ import annotations

import asyncio
import ipaddress
import re
import socket
from typing import Any, Optional
from urllib.parse import urlsplit, urljoin, quote

import httpx
from loguru import logger

import scraping_profiles as profiles
from config import get_settings

settings = get_settings()

# TLS/JA3 + HTTP2 browser impersonation for the direct-fetch tier. Many sites block plain HTTP
# clients purely on their transport fingerprint (before any HTML) — a JA3-matched client passes
# where httpx is blocked, with no browser/proxy cost. Guarded import: falls back to httpx if absent.
try:
    from curl_cffi.requests import AsyncSession as _CurlAsyncSession  # type: ignore
    _CURL_IMPERSONATE = "chrome"   # latest Chrome JA3/HTTP2 profile
except Exception:                  # pragma: no cover
    _CurlAsyncSession = None
    _CURL_IMPERSONATE = ""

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


# Markers that mean the fetch returned an anti-bot / block / consent wall, not the article — so we
# DON'T archive or reason over the garbage. Kept short and high-precision.
_BLOCK_MARKERS = (
    "access denied", "permission to access", "you don't have permission", "request blocked",
    "are you a robot", "verify you are human", "enable javascript", "captcha", "cloudflare",
    "403 forbidden", "attention required",
)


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
    produced good paragraph tiles. Escalating those would have burned proxy spend to re-fetch
    pages we already had. False positives here cost money, so the bar stays where the data is.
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

    Both callers do the right thing with the new case. After the fast tier it means ESCALATE
    to the proxied browser render (which is what carboncredits.com needed and never got);
    after the browser tier it means skip without archiving. Neither path strikes the domain —
    striking still requires real anti-bot vocabulary, so this cannot be used to suppress a
    legitimate site by pointing thin URLs at it.
    """
    t = (md or "").strip()
    if len(t) < 250:                       # too thin to be a real article
        return True
    head = t[:600].lower()
    if any(m in head for m in _BLOCK_MARKERS):
        return True
    return _contentless(t)


_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.I | re.S)


def _html_title(html: str) -> str:
    """Best-effort <title> from raw HTML (for the impersonated-fetch path, which has no metadata)."""
    m = _TITLE_RE.search(html or "")
    return re.sub(r"\s+", " ", m.group(1)).strip()[:200] if m else ""


# --- F9: per-domain RUNG MEMORY --------------------------------------------------------------
# The escalation ladder re-learns every domain from scratch on every URL: a hard site burns a free
# tier-1 attempt (1-6s) before escalating, and a HOPELESS site (both tiers fail) pays the
# residential-proxy render again on every retry. Remember the outcome per REGISTRABLE HOST:
#   'proxy'        → tier-1 is known-doomed here: skip straight to the proxied browser (latency +
#                    firecrawl-fetch capacity win; tier-1 was free). Re-probed after PROXY_TTL so a
#                    site that unblocks falls back to the free tier.
#   'hard_blocked' → BOTH tiers failed recently: short-circuit None for BLOCK_TTL — this is the
#                    actual money saver (no repeat proxy spend on hopeless domains).
# Small PG table (survives deploys) + bounded in-process cache (one PK lookup per scrape at most).
# ── Global scrape-load caps (incident 2026-07-27) ────────────────────────────────────────
# Concurrency was bounded INSIDE one grow (Semaphore(4) in web_growth_graph) but unbounded
# ACROSS grows: 15 concurrent grows ran ~60 simultaneous fetches and the playwright renderer
# thrashed at 99% of its memory ceiling — warm searches went 0.9s → 10.4s. These two gates
# bound the BOX, not the grow: however many grows are running, at most _SCRAPE_MAX fetches are
# in flight and at most _RENDER_MAX of them may hold a browser render. A single user-facing
# grow (≤4 concurrent fetches) never queues; a query storm becomes a queue instead of a
# brownout. Lazy init: the semaphores must bind to the serving event loop, not import time.
_SCRAPE_MAX = 8
_RENDER_MAX = 3
_SCRAPE_SEM: "asyncio.Semaphore | None" = None
_RENDER_SEM: "asyncio.Semaphore | None" = None


def _load_sems() -> tuple["asyncio.Semaphore", "asyncio.Semaphore"]:
    global _SCRAPE_SEM, _RENDER_SEM
    if _SCRAPE_SEM is None:
        _SCRAPE_SEM = asyncio.Semaphore(_SCRAPE_MAX)
        _RENDER_SEM = asyncio.Semaphore(_RENDER_MAX)
    return _SCRAPE_SEM, _RENDER_SEM


_RUNG_PROXY_TTL_S = 7 * 86400
_RUNG_BLOCK_TTL_S = 1 * 86400
_RUNG_CACHE: dict[str, tuple[float, str]] = {}   # domain -> (monotonic_at, rung)
_RUNG_CACHE_MAX = 5000
_RUNG_DDL = ("CREATE TABLE IF NOT EXISTS sb_domain_rungs ("
             "domain VARCHAR(255) PRIMARY KEY, rung VARCHAR(16) NOT NULL, "
             "ok_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), fail_count INT DEFAULT 0)")
_rung_schema_ready = False


def _rung_ttl(rung: str) -> int:
    return _RUNG_BLOCK_TTL_S if rung == "hard_blocked" else _RUNG_PROXY_TTL_S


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
        # transient proxy hiccup) must not 24h-block a whole domain.
        if row["rung"] == "hard_blocked" and int(row["fail_count"] or 0) < 2:
            return None
        if len(_RUNG_CACHE) > _RUNG_CACHE_MAX:
            _RUNG_CACHE.clear()
        _RUNG_CACHE[domain] = (_t.monotonic(), row["rung"])
        return row["rung"]
    except Exception:
        return None                                        # memory is an optimization, never a gate


async def _rung_set(domain: str, rung: str) -> None:
    if not domain or len(domain) > 255 or rung not in ("direct", "proxy", "hard_blocked"):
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


async def scrape(url: str, timeout: float = 30.0) -> Optional[dict[str, Any]]:
    """Scrape a URL → {url, title, markdown, html, content} or None. Self-hosted Firecrawl ONLY —
    completely free / in-house, no paid third-party proxy. Returns None when the page is empty or an
    anti-bot/block stub (so callers fall back to their own snippet instead of archiving garbage).

    TWO TIERS so the paid residential proxy is spent ONLY on pages that actually block us:
      1. fastMode → Firecrawl's fetch engine, plain HTTP straight from the box (free, ~1-3s) —
         enough for most article pages.
      2. Only when tier 1 is blocked/thin/failed → full browser render (playwright), which rides
         the residential STICKY proxy (docker-compose firecrawl-playwright PROXY_*): JS + a home
         IP — the maximum unblock.
    F9 rung-memory steers the ladder per domain: known-proxy domains skip tier 1; known-hopeless
    domains short-circuit inside their block TTL."""
    dom = _host(url)
    rung = await _rung_get(dom)
    if rung == "hard_blocked":
        logger.info(f"firecrawl: rung-memory says {dom} is hard-blocked (recent) — skipping {url}")
        return None
    scrape_sem, _ = _load_sems()
    async with scrape_sem:
        return await _scrape_ladder(url, dom, rung, timeout)


async def _scrape_ladder(url: str, dom: str, rung, timeout: float) -> Optional[dict[str, Any]]:
    if rung != "proxy":
        page = await _firecrawl_scrape(url, timeout, fast=True)
        if page and not _looks_blocked(page.get("markdown") or ""):
            logger.info(f"firecrawl scrape via=direct (datacenter) for {url}")
            if rung is not None:                     # was remembered as something else → correct it
                await _rung_set(dom, "direct")
            return page
        logger.info(f"firecrawl: direct fetch blocked/thin for {url} — escalating to proxied browser")
    else:
        logger.info(f"firecrawl: rung-memory routes {dom} straight to proxied browser")
    _, render_sem = _load_sems()
    async with render_sem:                     # playwright is the scarce resource — cap it hardest
        page = await _firecrawl_scrape(url, timeout, fast=False)
    if not page:
        return None       # fetch failure ≠ block (dead URL / timeout) — never strike the domain
    if _looks_blocked(page.get("markdown") or ""):
        logger.info(f"firecrawl: blocked/thin page for {url} — skipping")
        # SECURITY: a strike requires REAL anti-bot vocabulary, not mere thinness — _looks_blocked
        # is also true for any <250-char page (thin 404s), and extract-mode lets users submit
        # arbitrary URLs, so thin-page strikes would let two crafted dead links suppress a whole
        # legitimate domain's growth for 24h (censorship-DoS). Thin-but-markerless = dead/empty
        # page → skip WITHOUT striking the domain.
        _head = ((page.get("markdown") or "").strip()[:600]).lower()
        if any(m in _head for m in _BLOCK_MARKERS):
            await _rung_set(dom, "hard_blocked")   # genuine anti-bot stub through the proxy
        return None
    logger.info(f"firecrawl scrape via=proxy (residential render) for {url}")
    await _rung_set(dom, "proxy")
    return page


async def scrape_direct(url: str, timeout: float = 6.0) -> Optional[dict[str, Any]]:
    """Tier-1 ONLY (fetch engine, plain HTTP, no proxy/browser): the page, or None when
    blocked/thin/failed. For latency-bounded callers (grow's scrape-first window) — a hard-blocked
    site returns None in about a second instead of burning the window on a browser render; the
    caller falls back to its snippet and leaves the full two-tier scrape (browser + residential
    proxy) to its background deepen."""
    # F9 rung-memory: a domain KNOWN to need the proxy browser (or known-hopeless) can't succeed
    # on tier 1 — return None in ~0ms so the latency-bounded caller falls to its snippet instead
    # of burning its window on a doomed fetch.
    rung = await _rung_get(_host(url))
    if rung in ("proxy", "hard_blocked"):
        return None
    page = await _firecrawl_scrape(url, timeout, fast=True)
    if page and not _looks_blocked(page.get("markdown") or ""):
        return page
    return None


async def _firecrawl_scrape(url: str, timeout: float = 30.0, fast: bool = False) -> Optional[dict[str, Any]]:
    """Self-hosted Firecrawl scrape → {url, title, markdown, html, content} or None on failure/empty.
    fast=True sends fastMode (fetch engine, direct — no proxy) and MUST omit waitFor: any browser-only
    option steers Firecrawl's engine selection to playwright, defeating the cheap tier."""
    if not url or not available():
        return None
    headers = {}
    if settings.firecrawl_api_key and settings.firecrawl_api_key != "self-hosted":
        headers["Authorization"] = f"Bearer {settings.firecrawl_api_key}"
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(
                f"{settings.firecrawl_api_url}/v1/scrape",
                headers=headers,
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
                json=({"url": url, "formats": ["markdown", "html", "rawHtml"],
                       "fastMode": True, "onlyMainContent": True} if fast else
                      {"url": url, "formats": ["markdown", "html", "rawHtml"],
                       "waitFor": 2000, "onlyMainContent": True}),
            )
            resp.raise_for_status()
            data = resp.json()
    except Exception as e:
        logger.warning(f"firecrawl scrape failed for {url}: {e}")
        return None
    if not data.get("success"):
        return None
    d = data.get("data", {}) or {}
    md = (d.get("markdown") or "")[:_MAX_CHARS]
    if not md.strip():
        return None
    meta = d.get("metadata", {}) or {}
    html = (d.get("html") or "")[:_MAX_CHARS]
    # Fetch meter (cost audit 2026-07-25): renders are the line to price — the slow path rides
    # the residential sticky proxy, so `renders` × ~0.5–1.5 MB wire ≈ the proxy GB bill that was
    # previously invisible. Fire-and-forget; never in the fetch's critical path.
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
        "status": meta.get("statusCode") or meta.get("status_code"),   # final HTTP status → dead-link guard
        "images": _collect_images(d, html, url),   # real source-page images (lead first)
        "published_date": _publish_date(meta, d.get("rawHtml") or html),   # original publish date (workbench)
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


def _ssrf_ok(url: str) -> bool:
    """http(s) only, and the host must not resolve to a private/loopback/link-local address —
    guards the direct httpx fallback (Firecrawl runs in its own container with its own egress)."""
    try:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            return False
        for info in socket.getaddrinfo(parts.hostname, None):
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                return False
        return True
    except Exception:
        return False


def _proxy_login_base(username: str) -> str:
    """Bare proxy login — strip any env-baked per-request directives so ours are authoritative."""
    return re.sub(r"__(?:cr|country|sessid|sessttl)\.[^_]*", "", username or "")


def _dom_sessid(url: str) -> str:
    """Sticky per-domain session id (hostname hash) → one fetch keeps one residential exit IP."""
    try:
        h = (urlsplit(url).hostname or "").lower()
        if h.startswith("www."):
            h = h[4:]
    except Exception:
        h = ""
    x = 0
    for ch in h:
        x = (x * 31 + ord(ch)) & 0xFFFFFFFF
    return "d" + format(x, "x")


def _proxy_url_for(url: str, cc: Optional[str] = None) -> Optional[str]:
    """Residential proxy URL for curl_cffi's `proxies=`, or None when unconfigured (rung 4 dormant).
    Exactly one __cr. directive + a per-domain sticky session. Country is sanitised to 2 letters
    before it touches the auth string. NEVER logged (contains credentials)."""
    server = settings.firecrawl_proxy_server
    user = settings.firecrawl_proxy_username
    pw = settings.firecrawl_proxy_password
    if not (server and user and pw):
        return None
    country = (cc or settings.firecrawl_proxy_default_cc or "ca").lower()
    if not re.fullmatch(r"[a-z]{2}", country):
        country = "ca"
    full_user = f"{_proxy_login_base(user)}__cr.{country}__sessid.{_dom_sessid(url)}__sessttl.10"
    host = re.sub(r"^https?://", "", server)   # strip scheme; we re-add http://
    return f"http://{quote(full_user, safe='')}:{quote(pw, safe='')}@{host}"


async def _impersonate_fetch(url: str, timeout: float = 15.0, proxy_url: Optional[str] = None) -> str:
    """GET the raw document with a full BROWSER TLS/JA3 + HTTP2 fingerprint (curl_cffi). Passes the
    transport-layer gating that blocks plain HTTP clients. `proxy_url` (ladder rung 4) routes the
    impersonated fetch THROUGH a residential exit IP — beating IP-reputation gating for proxy
    bandwidth only, NO browser render. Returns '' on block/error; falls back to plain httpx (no proxy)
    when curl_cffi is absent."""
    if not _ssrf_ok(url):
        return ""
    if _CurlAsyncSession is None:
        return await _httpx_fetch(url, timeout)
    session_kwargs: dict[str, Any] = {}
    if proxy_url:
        session_kwargs["proxies"] = {"http": proxy_url, "https": proxy_url}
    try:
        async with _CurlAsyncSession(**session_kwargs) as s:
            cur = url
            for _ in range(_MAX_REDIRECTS + 1):
                # allow_redirects=False + manual follow so EVERY hop is re-validated by _ssrf_ok —
                # otherwise a public URL could 30x-redirect to 169.254.169.254 / an internal host (SSRF).
                resp = await s.get(cur, impersonate=_CURL_IMPERSONATE, timeout=timeout, allow_redirects=False)
                if 300 <= resp.status_code < 400 and resp.headers.get("location"):
                    nxt = urljoin(cur, resp.headers["location"])
                    if not _ssrf_ok(nxt):
                        return ""
                    cur = nxt
                    continue
                if resp.status_code >= 400:
                    return ""
                return (resp.text or "")[:2_000_000]
            return ""   # too many redirects
    except Exception as e:
        logger.info(f"firecrawl impersonate fetch failed for {url}: {e} — trying plain GET")
        return await _httpx_fetch(url, timeout)


async def _api_fetch(url: str, recipe: dict[str, Any], timeout: float = 15.0) -> str:
    """Ladder rung 3 — XHR/API replication. A protected site's frontend fetches its data from the
    site's OWN JSON endpoint, which is usually far less defended than the rendered page (often no
    anti-bot at all). This hits that endpoint directly with the TLS-impersonating client, skipping the
    whole render. Returns the raw JSON text (fed to the state-JSON record walker), or '' on miss.

    recipe = {"match": <regex vs the target URL>, "endpoint": <template with {0},{1}… for the regex
    groups>, "proxy": <bool, route through the residential exit IP>}. The endpoint template is
    SERVER-controlled config; only the regex captures from the (SSRF-checked) URL are interpolated, and
    the final endpoint is SSRF-guarded again before any fetch."""
    if not recipe or _CurlAsyncSession is None:
        return ""
    try:
        m = re.search(recipe.get("match") or "", url)
        if not m:
            return ""
        endpoint = str(recipe["endpoint"]).format(*m.groups())
    except Exception:
        return ""
    if not _ssrf_ok(endpoint):
        return ""
    purl = _proxy_url_for(url, None) if recipe.get("proxy") else None
    txt = await _impersonate_fetch(endpoint, timeout, proxy_url=purl)
    return txt if txt.lstrip()[:1] in ("{", "[") else ""   # only accept a JSON document


async def _httpx_fetch(url: str, timeout: float = 15.0) -> str:
    """Plain GET fallback (no TLS impersonation). Browser UA, 2MB cap."""
    if not _ssrf_ok(url):
        return ""
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True, headers={
            "User-Agent": ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                           "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"),
            "Accept": "text/html,application/xhtml+xml",
        }) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.text[:2_000_000]
    except Exception as e:
        logger.info(f"firecrawl raw fetch fallback failed for {url}: {e}")
        return ""


# back-compat alias — all callers get the impersonated fetch (falls back to httpx internally)
_raw_fetch = _impersonate_fetch


async def _fc_structured(url: str, timeout: float, fast: bool,
                         wait_ms: int = 3500, proxy_mode: str = "auto") -> Optional[dict[str, Any]]:
    """One whole-document Firecrawl scrape (onlyMainContent:False, rawHtml requested with a
    400-retry for builds that reject the format). fast=True = fetch engine straight from the box
    (datacenter IP, free); fast=False = full browser render. `wait_ms` is the browser-render settle
    time (per-site profiles raise it for late-hydrating catalogs).

    `proxy_mode` gates the PAID residential proxy on the render (fast=False), carried to the playwright
    service via a control header (stripped there before it reaches the target):
      'auto'   (default) — render on the datacenter IP first; the service escalates to the residential
                           proxy ONLY if that render is walled → the proxy is spent only on hard sites.
      'always'           — residential proxy from the first attempt (known-hard sites; datacenter doomed).
      'never'            — never use the proxy."""
    headers = {}
    if settings.firecrawl_api_key and settings.firecrawl_api_key != "self-hosted":
        headers["Authorization"] = f"Bearer {settings.firecrawl_api_key}"
    for formats in (["markdown", "html", "rawHtml"], ["markdown", "html"]):
        try:
            if fast:
                # fast tier MUST omit waitFor: any browser-only option steers Firecrawl's engine
                # selection to playwright, silently spending a render. No proxy is ever used here.
                payload: dict[str, Any] = {"url": url, "formats": formats, "fastMode": True,
                                           "onlyMainContent": False}
            else:
                # settle time: client-rendered catalogs (Angular/React PLPs) hydrate their product
                # grid AFTER first paint — 2s often captured only the nav shell.
                payload = {"url": url, "formats": formats, "waitFor": max(1000, int(wait_ms)),
                           "onlyMainContent": False}
                if proxy_mode and proxy_mode != "auto":
                    # Firecrawl forwards scrape-option `headers` to the playwright microservice, which
                    # reads + STRIPS X-Neura-Proxy-Mode (so it never reaches the target site).
                    payload["headers"] = {"X-Neura-Proxy-Mode": proxy_mode}
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(
                    f"{settings.firecrawl_api_url}/v1/scrape",
                    headers=headers,
                    json=payload,
                )
                if resp.status_code == 400 and "rawHtml" in formats:
                    continue   # this build rejects the format — retry without it
                resp.raise_for_status()
                body = resp.json()
                return (body.get("data", {}) or {}) if body.get("success") else None
        except Exception as e:
            logger.warning(f"firecrawl structured scrape ({'fast' if fast else 'browser'}) "
                           f"failed for {url}: {e}")
            return None
    return None


def _structured_blocked(d: Optional[dict[str, Any]]) -> bool:
    """A structured fetch that needs the proxy tier: nothing came back, or the text reads like an
    anti-bot wall AND there's no JSON-LD to extract from anyway."""
    if not d:
        return True
    md = d.get("markdown") or ""
    raw = d.get("rawHtml") or ""
    return _looks_blocked(md) and "ld+json" not in raw


async def scrape_structured(url: str, timeout: float = 30.0,
                            prefer_proxy: bool = False) -> Optional[dict[str, Any]]:
    """Whole-document scrape for structured extraction → {url, title, markdown, html, raw_html,
    images, videos, jsonld_raw, next_link, status, via} or None.

    TWO TIERS, mirroring scrape(): the residential proxy is spent ONLY on sites that actually
    block datacenter IPs —
      1. fastMode fetch, direct from the box (free, datacenter IP) — enough for most catalogs.
      2. Only when tier 1 is blocked/empty → full browser render on the residential sticky proxy.
    prefer_proxy=True skips tier 1 (callers pass it for page 2+ of a site that already needed the
    proxy on page 1 — no point re-burning a doomed direct attempt per page). `via` reports which
    tier served the page ('direct'|'proxy') so callers can carry that hint forward.

    A per-site profile (scraping_profiles.profile_for) tunes this per domain: `tier:'render'` /
    `prefer_proxy` skip the doomed direct fetch on client-rendered catalogs (faster); `render_wait_ms`
    raises the settle time; `render_retries` re-renders on a blocked/thin result (a fresh proxy
    exit IP each attempt); `tier:'blocked'` (known hard anti-bot like Yelp) never spends a proxy
    render — the cheap direct attempt returns the wall and the caller shows a clean block message."""
    if not url:
        return None
    prof = profiles.profile_for(url)
    tier = prof.get("tier") or "auto"
    prefer_proxy = prefer_proxy or bool(prof.get("prefer_proxy")) or tier == "render"
    wait_ms = int(prof.get("render_wait_ms") or 3500)
    retries = max(0, int(prof.get("render_retries") or 0))
    data: Optional[dict[str, Any]] = None
    via = "direct"
    # RUNG 3 — API replication (cheapest rung for a hard site). If this domain's profile knows the
    # site's own JSON endpoint, hit it directly (impersonated) and skip HTML/render entirely. The JSON
    # flows into the same state-JSON record walker the extractor already uses.
    api_recipe = prof.get("api")
    if api_recipe and _CurlAsyncSession is not None:
        api_json = await _api_fetch(url, api_recipe, timeout)
        if api_json:
            logger.info(f"firecrawl structured: API-replication won for {url} (no HTML/render)")
            return {
                "url": url, "title": "", "markdown": "", "html": "", "raw_html": "",
                "status": 200, "images": [], "videos": [], "jsonld_raw": [],
                "state_json_raw": [api_json[:_RAW_HTML_MAX]], "next_link": None, "via": "api",
            }
    if available():
        if not prefer_proxy or tier == "blocked":
            data = await _fc_structured(url, timeout, fast=True)
        # Known hard anti-bot: never spend a residential render (it won't win) — take the direct
        # result as-is; the caller detects the thin wall and shows "site blocks extraction".
        if tier != "blocked" and _structured_blocked(data):
            # CHEAP TLS-impersonation attempt BEFORE the expensive residential render (Finding 4):
            # a JA3/HTTP2-matched client often beats pure transport-layer gating with zero browser/
            # proxy cost. Only short-circuit when it clearly won (JSON-LD present, not a block wall).
            if not prefer_proxy and _CurlAsyncSession is not None:
                imp = await _impersonate_fetch(url, timeout)
                if imp and not _looks_blocked(imp[:2000]) and ("ld+json" in imp or _pluck_state_json(imp)):
                    data = {"rawHtml": imp, "html": imp, "markdown": "",
                            "metadata": {"title": _html_title(imp)}}
                    via = "impersonate"
                    logger.info(f"firecrawl structured: TLS-impersonated fetch won for {url} "
                                "(skipped the residential render)")
            # RUNG 4 — impersonate THROUGH the residential proxy (no browser). If the datacenter
            # impersonate didn't win, the block may be IP-reputation rather than TLS fingerprint: a
            # residential exit IP can pass it for PROXY BANDWIDTH ONLY, skipping the ~10-100× costlier
            # browser render. Dormant unless FIRECRAWL_PROXY_* is set for search_brain.
            if via != "impersonate" and tier != "blocked" and _CurlAsyncSession is not None:
                purl = _proxy_url_for(url, prof.get("proxy_country"))
                if purl:
                    imp2 = await _impersonate_fetch(url, timeout, proxy_url=purl)
                    if imp2 and not _looks_blocked(imp2[:2000]) and ("ld+json" in imp2 or _pluck_state_json(imp2)):
                        data = {"rawHtml": imp2, "html": imp2, "markdown": "",
                                "metadata": {"title": _html_title(imp2)}}
                        via = "impersonate"
                        logger.info(f"firecrawl structured: residential-impersonated fetch won for {url} "
                                    "(rung 4 — skipped the browser render)")
            if via != "impersonate":
                # COST GATE: the residential proxy is a PAID resource, spent ONLY on hard-blocked
                # sites. A non-hard site that reached here may just need JS (a DATACENTER render fixes
                # it for free), so try 'auto' first — the playwright service renders on the datacenter
                # IP and escalates to the proxy itself ONLY if that render walls. Known-hard profiles
                # (prefer_proxy) skip the doomed datacenter render and go straight to 'always'. Each
                # subsequent retry forces 'always' (a fresh proxy exit IP), bounded by render_retries.
                if not prefer_proxy:
                    logger.info(f"firecrawl structured: direct fetch blocked/thin for {url} — "
                                "datacenter render first, residential proxy only if it walls")
                modes = (["auto"] if not prefer_proxy else []) + ["always"] * (retries + 1)
                for mode in modes:
                    proxied = await _fc_structured(url, timeout, fast=False, wait_ms=wait_ms, proxy_mode=mode)
                    tag = "render" if mode == "auto" else "proxy"   # 'render'=datacenter, 'proxy'=residential
                    if proxied and not _structured_blocked(proxied):
                        data, via = proxied, tag
                        break
                    if proxied:
                        data, via = proxied, tag     # keep the best we got; a proxy retry may beat it
                if via not in ("proxy", "impersonate", "render") and prefer_proxy and data is None:
                    # proxy tier failed outright: one direct attempt as a last resort
                    data = await _fc_structured(url, timeout, fast=True)
    d = data or {}
    meta = d.get("metadata", {}) or {}
    raw_html = d.get("rawHtml") or ""
    if via == "direct" and (not raw_html or "ld+json" not in raw_html):
        # Only on the plain fast-fetch tier: rawHtml may be unavailable (head stripped) — one plain
        # GET recovers the full document. NEVER on impersonate/render/proxy: those already carry the
        # full doc, and a datacenter GET on a site that needed the proxy would fetch the block wall
        # and clobber good state-JSON/JSON-LD with it.
        fetched = await _raw_fetch(url)
        if len(fetched) > len(raw_html):
            raw_html = fetched
    md = (d.get("markdown") or "")[:_MAX_CHARS]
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
        "via": via,   # 'direct'|'impersonate'|'render' (all datacenter/free) | 'proxy' (residential, paid)
    }
