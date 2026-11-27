"""
Pasted-URL / bare-domain queries — the "show me THIS site" path.

A pasted link is not a keyword query, and treating it as one is what produced the
teacherscafeteria.ca failure (2026-07-25): discovery's lexical guard keys on `[a-z0-9]{4,}` terms,
so a CONCATENATED domain ("teacherscafeteria") matches a YouTube handle literally but never matches
the site's own pages (titled "Teachers Cafeteria", with a space) — the site itself was filtered out
of its own query, and the per-domain cap (2) meant it could never have led anyway.

This module makes a pasted link behave like a link:

  1. parse_url_query()  — is this query a URL / bare domain? (pure, no I/O, no DNS)
  2. profile()          — RESOLVE FIRST, then fetch the homepage once and return a site card:
                          title · description · lead image · its own pages · its social profiles.

Resolve-first is the honesty gate: teacherscafeteria.ca is a registered, PARKED domain with no
A/AAAA/CNAME record, so there is no site to show. Saying that in one second beats serving a page of
loosely-related drift — and it means we never fetch a name that doesn't exist.

SECURITY (this module takes a URL straight from the user and fetches it server-side):
  • Every URL passes ingest_guard.sanitize_source_url() — http(s) only, and REJECTED if any resolved
    address is private/loopback/link-local/reserved/metadata. Same guard as /brain/ingest and
    extract mode; single source of truth, no second implementation to drift.
  • Resolution happens HERE too (not only inside the guard) so a non-resolving name short-circuits
    before any fetch: no DNS-rebinding window, no request at all.
  • Everything plucked out of the fetched HTML is treated as hostile: schemes re-validated per link
    (a `javascript:` href never leaves this module), lengths capped, counts capped, HTML input
    truncated before any regex runs, and every regex bounded (no catastrophic backtracking).
  • Results are Redis-cached per URL so a hostile caller can't turn one query into N fetches.
Rendering is still escape-on-output in the viewer — this is defense in depth, not a substitute.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import socket
from datetime import datetime, timezone
from html import unescape
from typing import Any, Optional
from urllib.parse import urljoin, urlsplit, urlunsplit

from loguru import logger

import ingest_guard
from clients import firecrawl

# Cache: a site card is stable for hours; an unreachable name is re-checked sooner (DNS can land).
_CACHE_TTL_OK = 21_600      # 6h
_CACHE_TTL_DEAD = 3_600     # 1h
_HTML_CAP = 400_000         # bytes of HTML we will regex over — bounded work per profile
_MAX_PAGES = 12             # own-site links surfaced on the card
_MAX_SOCIALS = 8

# ---------------------------------------------------------------------------
# 1. Detection — is this query a pasted link?

_SCHEME = re.compile(r"^([a-z][a-z0-9+.\-]{0,15})://", re.I)
# host = one or more dot-separated DNS labels + an alphabetic TLD. Bounded per label (no nesting,
# no backtracking blowup) and length-capped by the caller.
_HOSTISH = re.compile(r"^(?:[a-z0-9](?:[a-z0-9\-]{0,61}[a-z0-9])?\.){1,8}[a-z]{2,24}$", re.I)
# "report.md", "main.py", "data.json" are filenames a user might paste into search — not sites.
_NOT_TLD = {
    "py", "js", "ts", "tsx", "jsx", "md", "txt", "json", "html", "htm", "xml", "yml", "yaml",
    "csv", "tsv", "pdf", "png", "jpg", "jpeg", "gif", "webp", "svg", "mp4", "mp3", "wav", "zip",
    "tar", "gz", "exe", "dll", "sh", "bat", "css", "scss", "sql", "log", "conf", "ini", "env",
    "doc", "docx", "xls", "xlsx", "ppt", "pptx", "lock", "toml", "cfg", "bak", "tmp",
}
# Multi-label public suffixes we care about for "is this the same site" — a full PSL is overkill
# here; getting .co.uk / .com.au right covers the realistic cases and a miss only makes the
# own-pages test STRICTER (never looser).
_TWO_LABEL_SUFFIXES = {
    "co.uk", "org.uk", "ac.uk", "gov.uk", "me.uk", "com.au", "net.au", "org.au", "gov.au",
    "co.nz", "co.za", "co.in", "com.br", "com.mx", "com.sg", "com.hk", "co.jp", "or.jp",
    "com.tr", "com.ar", "com.cn", "com.tw", "co.kr", "com.my", "co.il", "com.ua",
}


def parse_url_query(q: str) -> Optional[str]:
    """The normalized http(s) URL a query IS, or None when the query is ordinary text.

    Pure and side-effect free (no DNS, no network) — safe to call on every query in the hot path.
    Accepts `https://x.com/p`, `http://x.com`, `www.x.com`, `x.com/path`; rejects sentences (any
    internal whitespace), non-web schemes, and filename-shaped strings ("notes.md")."""
    s = (q or "").strip().strip("<>\"'")
    if not (4 <= len(s) <= 2048):
        return None
    if re.search(r"\s", s):                     # a URL query is ONE token; "site x.com" is text
        return None
    if any(ord(c) < 0x20 or c == "\x7f" for c in s):
        return None
    m = _SCHEME.match(s)
    if m:
        if m.group(1).lower() not in ("http", "https"):
            return None                          # javascript:, data:, file:, ftp: → not a site query
        rest = s[m.end():]
        scheme = m.group(1).lower()
    else:
        rest, scheme = s, "https"                # bare domain → assume https, fall back at fetch time
    host_part = re.split(r"[/?#]", rest, maxsplit=1)[0]
    # userinfo ("https://real-bank.com@evil.tld" — display spoofing) and explicit ports (SSRF at
    # internal services on odd ports) are never what a user pastes to look up a site. Decline both.
    if "@" in host_part or re.search(r":\d", host_part):
        return None
    host = host_part.lower().rstrip(".")
    if not host or len(host) > 253 or not _HOSTISH.match(host):
        return None
    if host.rsplit(".", 1)[-1] in _NOT_TLD:
        return None
    tail = rest[len(host_part):]
    return urlunsplit((scheme, host, "", "", "")) + tail if tail else f"{scheme}://{host}/"


def registrable(host: str) -> str:
    """Best-effort registrable domain ('shop.example.co.uk' → 'example.co.uk'), used only to decide
    whether a link belongs to the SAME site. A miss makes the test stricter, never looser."""
    h = (host or "").lower().strip(".")
    if h.startswith("www."):
        h = h[4:]
    parts = h.split(".")
    if len(parts) <= 2:
        return h
    if ".".join(parts[-2:]) in _TWO_LABEL_SUFFIXES:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def host_of(url: str) -> str:
    try:
        h = (urlsplit(url).hostname or "").lower()
        return h[4:] if h.startswith("www.") else h
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# 2. Reachability — resolve BEFORE fetching (honesty + no fetch of a name that doesn't exist)

async def resolve(host: str) -> list[str]:
    """Resolved IPs for a hostname, [] when the name doesn't resolve. Never raises."""
    if not host:
        return []
    try:
        infos = await asyncio.wait_for(
            asyncio.to_thread(socket.getaddrinfo, host, None, 0, socket.SOCK_STREAM), timeout=6.0)
    except Exception:
        return []
    out: list[str] = []
    for info in infos or []:
        try:
            ip = info[4][0]
            if ip not in out:
                out.append(ip)
        except Exception:
            continue
    return out[:8]


# ---------------------------------------------------------------------------
# 3. HTML plucking — every value below comes from a page we do not control

_META = re.compile(
    r"<meta\b[^>]{0,400}?(?:property|name)\s*=\s*[\"']([a-z0-9:_\-]{1,40})[\"'][^>]{0,400}?"
    r"content\s*=\s*[\"']([^\"']{0,600})[\"']", re.I)
_META_REV = re.compile(
    r"<meta\b[^>]{0,400}?content\s*=\s*[\"']([^\"']{0,600})[\"'][^>]{0,400}?"
    r"(?:property|name)\s*=\s*[\"']([a-z0-9:_\-]{1,40})[\"']", re.I)
_TITLE = re.compile(r"<title[^>]{0,200}>(.{0,300}?)</title>", re.I | re.S)
_ANCHOR = re.compile(r"<a\b[^>]{0,600}?href\s*=\s*[\"']([^\"']{1,2048})[\"'][^>]{0,600}?>(.{0,300}?)</a>",
                     re.I | re.S)
_TAGS = re.compile(r"<[^>]{0,400}>")
_ICON = re.compile(r"<link\b[^>]{0,400}?rel\s*=\s*[\"'][^\"']{0,60}icon[^\"']{0,20}[\"'][^>]{0,400}?"
                   r"href\s*=\s*[\"']([^\"']{1,1024})[\"']", re.I)

# Social networks a site links to from its own pages. Keyed by registrable domain so a locale
# subdomain (fr.linkedin.com) still classifies. Sector-agnostic: this is web plumbing, not a niche.
_SOCIAL = {
    "youtube.com": "youtube", "youtu.be": "youtube", "instagram.com": "instagram",
    "facebook.com": "facebook", "fb.com": "facebook", "twitter.com": "x", "x.com": "x",
    "linkedin.com": "linkedin", "tiktok.com": "tiktok", "pinterest.com": "pinterest",
    "threads.net": "threads", "github.com": "github", "reddit.com": "reddit",
    "medium.com": "medium", "substack.com": "substack", "bsky.app": "bluesky",
    "vimeo.com": "vimeo", "spotify.com": "spotify", "soundcloud.com": "soundcloud",
    "t.me": "telegram", "wa.me": "whatsapp", "whatsapp.com": "whatsapp", "snapchat.com": "snapchat",
    "yelp.com": "yelp", "tripadvisor.com": "tripadvisor",
}
# A SHARE widget is not a profile ("share this page on facebook" ≠ the site's facebook page).
_SHARE_MARKERS = ("sharer", "share?", "/share", "intent/tweet", "intent/post", "plugins/",
                  "shareartic", "share_url", "?url=", "&url=", "dialog/")
# Nav labels that carry no information on a site card.
_JUNK_LABEL = re.compile(r"^(skip to (main )?content|menu|toggle.*|open menu|close|back to top|"
                         r"search|home page|«|»|\.\.\.|read more|click here|next|previous)$", re.I)
_ASSET_EXT = re.compile(r"\.(png|jpe?g|gif|webp|svg|ico|css|js|pdf|zip|mp4|mp3|woff2?|ttf|xml|rss)$", re.I)


def _meta_map(html: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for key, val in _META.findall(html):
        k = key.lower()
        if k not in out:
            out[k] = unescape(val).strip()
    for val, key in _META_REV.findall(html):
        k = key.lower()
        if k not in out:
            out[k] = unescape(val).strip()
    return out


def _clean_text(s: str, limit: int) -> str:
    """Tag-stripped, entity-decoded, whitespace-collapsed, length-capped. Output is still escaped
    at render time — this only keeps markup out of a value that is supposed to be a label."""
    t = unescape(_TAGS.sub(" ", s or ""))
    t = re.sub(r"[\x00-\x1f\x7f]", " ", t)
    return " ".join(t.split())[:limit].strip()


def _safe_link(base: str, href: str) -> str:
    """Absolutize a page-supplied href and return it ONLY if it is a plain http(s) URL.
    This is the choke point that stops `javascript:`/`data:` ever reaching a client."""
    # Decode entities FIRST, the way a browser does: `java&#09;script:` and `&#106;avascript:` are
    # both `javascript:` to the parser that matters. Checking the raw attribute instead would let
    # an entity-obfuscated scheme past this gate (and leave junk pseudo-links on the card).
    h = unescape((href or "").strip())[:4096].strip()
    if not h or h.startswith("#"):
        return ""
    if any(ord(c) < 0x20 or c == "\x7f" for c in h):
        return ""
    low = h.lower().replace("\t", "").replace(" ", "")
    if low.startswith(("javascript:", "data:", "vbscript:", "file:", "blob:", "about:")):
        return ""
    try:
        u = urljoin(base, h)
        p = urlsplit(u)
    except Exception:
        return ""
    if p.scheme.lower() not in ("http", "https") or not p.hostname:
        return ""
    return urlunsplit((p.scheme.lower(), p.netloc, p.path, p.query, ""))[:2048]


def _pluck_socials(base: str, html: str) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for href, _label in _ANCHOR.findall(html):
        url = _safe_link(base, href)
        if not url:
            continue
        net = _SOCIAL.get(registrable(host_of(url)))
        if not net or net in seen:
            continue
        low = url.lower()
        if any(m in low for m in _SHARE_MARKERS):
            continue
        if not urlsplit(url).path.strip("/"):
            continue                       # a bare network root is a widget/badge, not a profile
        seen.add(net)
        out.append({"network": net, "url": url})
        if len(out) >= _MAX_SOCIALS:
            break
    return out


def _pluck_pages(base: str, html: str) -> list[dict[str, str]]:
    """The site's OWN pages, from its own navigation — what "show me this site" actually means."""
    reg = registrable(host_of(base))
    seen: set[str] = set()
    rows: list[dict[str, str]] = []
    for href, label in _ANCHOR.findall(html):
        url = _safe_link(base, href)
        if not url or registrable(host_of(url)) != reg:
            continue
        path = (urlsplit(url).path or "/").rstrip("/") or "/"
        if path == "/" or _ASSET_EXT.search(path) or path in seen or len(path) > 160:
            continue
        text = _clean_text(label, 80)
        if not text or _JUNK_LABEL.match(text):
            text = path.strip("/").split("/")[-1].replace("-", " ").replace("_", " ")[:80]
        if not text:
            continue
        seen.add(path)
        rows.append({"url": url, "title": text, "depth": path.count("/")})
    rows.sort(key=lambda r: (r["depth"], len(r["url"])))     # top-level pages first
    return [{"url": r["url"], "title": r["title"]} for r in rows[:_MAX_PAGES]]


# ---------------------------------------------------------------------------
# 3b. Sitemap fallback — a JS-rendered homepage often ships no nav links in its HTML, and "the
#     pages on this site" is half of what a pasted link is asking for. At most TWO extra requests,
#     both to the SAME site we already resolved and SSRF-checked, both size- and time-capped.

_LOC = re.compile(r"<loc>\s*([^<\s]{1,2048})\s*</loc>", re.I)
_SITEMAP_BYTES = 512_000
_SITEMAP_TIMEOUT = 8.0


async def _fetch_capped(url: str, timeout: float = _SITEMAP_TIMEOUT) -> str:
    """GET at most _SITEMAP_BYTES, following redirects but REFUSING to leave the site. Never raises."""
    try:
        import httpx
    except Exception:
        return ""
    want = registrable(host_of(url))
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True, max_redirects=3,
                                     headers={"User-Agent": "NeuraBrain/1.0 (+site-card)"}) as client:
            async with client.stream("GET", url) as r:
                if r.status_code >= 400 or registrable(host_of(str(r.url))) != want:
                    return ""      # a redirect off-site is not this site's sitemap
                buf = b""
                async for chunk in r.aiter_bytes():
                    buf += chunk
                    if len(buf) >= _SITEMAP_BYTES:
                        break
        return buf[:_SITEMAP_BYTES].decode("utf-8", "replace")
    except Exception as e:
        logger.info(f"site_lookup: sitemap fetch failed for {url}: {e}")
        return ""


def _slug_title(url: str) -> str:
    seg = (urlsplit(url).path or "").rstrip("/").split("/")[-1]
    seg = re.sub(r"\.(html?|php|aspx?)$", "", seg, flags=re.I)
    return _clean_text(seg.replace("-", " ").replace("_", " "), 80) or seg[:80]


def _locs_to_pages(base: str, xml: str) -> list[dict[str, str]]:
    reg = registrable(host_of(base))
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    for loc in _LOC.findall(xml or "")[:500]:
        url = _safe_link(base, unescape(loc))
        if not url or registrable(host_of(url)) != reg:
            continue
        path = (urlsplit(url).path or "/").rstrip("/") or "/"
        if path == "/" or _ASSET_EXT.search(path) or path in seen or len(path) > 160:
            continue
        seen.add(path)
        rows.append({"url": url, "title": _slug_title(url), "depth": path.count("/")})
    rows.sort(key=lambda r: (r["depth"], len(r["url"])))
    return [{"url": r["url"], "title": r["title"]} for r in rows[:_MAX_PAGES]]


async def _sitemap_pages(base: str) -> list[dict[str, str]]:
    """The site's own pages from its sitemap, when its homepage HTML carried no navigation."""
    p = urlsplit(base)
    xml = await _fetch_capped(f"{p.scheme}://{p.netloc}/sitemap.xml")
    if not xml or "<loc" not in xml.lower():
        return []
    pages = _locs_to_pages(base, xml)
    if pages:
        return pages
    if "<sitemapindex" in xml.lower():          # an index: follow exactly ONE child sitemap
        child = next((u for u in (_safe_link(base, unescape(l)) for l in _LOC.findall(xml)[:5]) if u), "")
        if child and registrable(host_of(child)) == registrable(host_of(base)):
            return _locs_to_pages(base, await _fetch_capped(child))
    return []


# ---------------------------------------------------------------------------
# 4. The site card

async def _cache_get(key: str) -> Optional[dict]:
    try:
        from clients.redis_client import get_client
        r = get_client()
        if r is None:
            return None
        raw = await r.get(key)
        return json.loads(raw) if raw else None
    except Exception:
        return None


async def _cache_put(key: str, val: dict, ttl: int) -> None:
    try:
        from clients.redis_client import get_client
        r = get_client()
        if r is not None:
            await r.setex(key, ttl, json.dumps(val)[:60_000])
    except Exception:
        pass


def _dead(url: str, host: str, reason: str, message: str) -> dict[str, Any]:
    return {"url": url, "host": host, "reachable": False, "reason": reason, "message": message,
            "title": "", "description": "", "image": "", "favicon": "", "pages": [], "socials": [],
            "checked_at": datetime.now(timezone.utc).isoformat()}


async def profile(url: str, *, timeout: float = 25.0, refresh: bool = False) -> Optional[dict[str, Any]]:
    """Site card for a pasted URL, or None when the input isn't a URL at all.

    Never raises. `reachable=False` is a RESULT, not an error: `reason` is one of
    dns (the name has no address record — a parked/expired domain), blocked (resolves to a
    non-public address — refused), or fetch (resolves, but the page couldn't be read)."""
    # ONE way in. parse_url_query is where userinfo, explicit ports, non-web schemes and IP
    # literals are refused — there is deliberately no "but it already starts with http" bypass.
    target = parse_url_query(url)
    if not target:
        return None
    host = host_of(target)
    if not host:
        return None
    key = "sb:site:" + hashlib.sha1(target.encode("utf-8", "ignore")).hexdigest()
    if not refresh:
        hit = await _cache_get(key)
        if hit:
            return hit

    # (a) RESOLVE FIRST — a name with no address record is answered without a single fetch.
    ips = await resolve(host)
    if not ips and not host.startswith("www."):
        ips = await resolve("www." + host)
        if ips:
            target = target.replace(f"//{host}", f"//www.{host}", 1)
    if not ips:
        out = _dead(target, host, "dns",
                    f"{host} doesn’t resolve — the domain is registered but has no live site "
                    f"(no address record).")
        await _cache_put(key, out, _CACHE_TTL_DEAD)
        return out

    # (b) SSRF gate — shared guard, so this can never drift from /brain/ingest and extract mode.
    #     It re-resolves and rejects private/loopback/link-local/reserved/metadata targets.
    safe = await asyncio.to_thread(ingest_guard.sanitize_source_url, target)
    if not safe:
        logger.info(f"site_lookup: refused non-public target host={host!r}")
        out = _dead(target, host, "blocked", "That address isn’t a public website.")
        await _cache_put(key, out, _CACHE_TTL_DEAD)
        return out
    target = safe

    # (c) One fetch of the homepage. scrape_structured keeps the WHOLE document (scrape() strips
    #     <head> and chrome via onlyMainContent — exactly where og: tags, nav and the social
    #     footer live), and it already ladders cheap → expensive internally.
    page = None
    try:
        page = await asyncio.wait_for(firecrawl.scrape_structured(target, timeout=timeout),
                                      timeout=timeout + 10)
    except Exception as e:
        logger.info(f"site_lookup: structured fetch failed for {target}: {e}")
    if not page:
        try:
            page = await asyncio.wait_for(firecrawl.scrape(target, timeout=timeout), timeout=timeout + 10)
        except Exception as e:
            logger.info(f"site_lookup: scrape failed for {target}: {e}")
    if not page:
        out = _dead(target, host, "fetch", f"{host} resolves, but the page couldn’t be read "
                                           "(blocked, empty, or down).")
        await _cache_put(key, out, _CACHE_TTL_DEAD)
        return out

    html = ((page.get("raw_html") or "") or (page.get("html") or ""))[:_HTML_CAP]
    final_url = page.get("url") or target
    meta = _meta_map(html)
    title = (meta.get("og:site_name") or meta.get("og:title") or meta.get("twitter:title")
             or (page.get("title") or ""))
    if not title:
        m = _TITLE.search(html)
        title = m.group(1) if m else ""
    desc = (meta.get("og:description") or meta.get("description") or meta.get("twitter:description") or "")
    image = _safe_link(final_url, meta.get("og:image") or meta.get("twitter:image") or "")
    icon_m = _ICON.search(html)
    favicon = _safe_link(final_url, icon_m.group(1)) if icon_m else ""
    body = (page.get("markdown") or page.get("content") or "")
    pages = _pluck_pages(final_url, html)
    if not pages:                     # JS-rendered homepage with no nav in the HTML → its sitemap
        pages = await _sitemap_pages(final_url)
    out = {
        "url": final_url,
        "host": host,
        "reachable": True,
        "reason": "",
        "message": "",
        "title": _clean_text(title, 160) or host,
        "description": _clean_text(desc, 400) or _clean_text(body[:1200], 400),
        "image": image,
        "favicon": favicon,
        "pages": pages,
        "socials": _pluck_socials(final_url, html),
        "status": page.get("status"),
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
    await _cache_put(key, out, _CACHE_TTL_OK)
    return out


def seed_sources(prof: dict[str, Any]) -> list[dict[str, Any]]:
    """The site card as DISCOVERY results: the site itself first, then its own pages. Scores are
    pinned above anything a search engine returns, because for a pasted link the site IS the
    answer — this is what stops the site being outranked on its own query."""
    if not prof or not prof.get("reachable"):
        return []
    host = prof.get("host") or ""
    name = prof.get("title") or host
    # `content` must be non-empty: the grow stream drops a source with neither snippet nor page
    # text before it ever becomes a node. This is the CARD text only — the background deepen
    # replaces it with the real scraped page (same node id), exactly like any other grow result.
    out = [{"url": prof["url"], "title": name,
            "content": prof.get("description") or f"{name} — {host}",
            "raw_content": "", "score": 1.0}]
    for i, p in enumerate(prof.get("pages") or []):
        label = p.get("title") or p["url"]
        out.append({"url": p["url"], "title": label,
                    "content": f"{label} — a page on {host}.",
                    "raw_content": "", "score": round(max(0.70, 0.98 - i * 0.02), 4)})
    return out
