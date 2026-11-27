"""
Links, for the bots: which addresses a page leads to, which of them a seed's reach allows, and
the pages a sitemap or feed lists. Pure functions, no network (crawler.py does the fetching).

  normalize      one canonical spelling per address, the one the request will really use, so the
                 to-do list never holds a page twice and robots.txt is checked against what is sent
  links_in_html  the links on a page, minus rel="nofollow"
  robots_meta    the page's own <meta name="robots"> (or "NeuraSearchBot") directives
  urls_in_text   every web address in text an operator pasted
  Reach          what "stay on these pages / sections / sites" means for a seed
  parse_list     the pages and nested sitemaps a sitemap, RSS or Atom feed lists

Every scanner here takes time in proportion to its input, whatever the input: other people's
pages are hostile input, and a pattern that backtracks would let one page stall the service.
"""
from __future__ import annotations

import bisect
import html as _html
import re
import zlib
from typing import Iterator, Optional
from urllib.parse import urljoin, urlsplit, urlunsplit

MAX_URL = 2048
HTML_SCAN = 2_000_000          # characters of a page scanned for links
TAG_MAX = 4096                 # a start tag longer than this is skipped
LINKS_PER_PAGE = 500
LIST_MAX_BYTES = 50_000_000     # the sitemap protocol's own limit, after decompression
LIST_MAX_ENTRIES = 50_000

SCOPES = ("page", "section", "site", "web")

# Not pages: what a link to these would fetch is a file, a script or a stylesheet.
_SKIP_EXT = (
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".avif", ".svg", ".ico", ".bmp", ".tif", ".tiff",
    ".mp3", ".wav", ".ogg", ".oga", ".m4a", ".flac", ".aac", ".mp4", ".m4v", ".mov", ".avi",
    ".mkv", ".webm", ".wmv", ".zip", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar", ".tar", ".dmg",
    ".exe", ".msi", ".apk", ".iso", ".bin", ".deb", ".rpm", ".css", ".js", ".mjs", ".map",
    ".woff", ".woff2", ".ttf", ".otf", ".eot", ".json", ".csv", ".xls", ".xlsx", ".ppt", ".pptx",
)
_LIST_EXT = (".xml", ".xml.gz", ".rss", ".atom")
_LIST_NAMES = ("feed", "rss", "atom")

_WS = " \t\n\r\f"
_TEXT_URL = re.compile(r"""https?://[^\s<>"'`{}|\\^\[\]]+""", re.I)
_TRAILING = ".,;:!?)]}>'\""
_HOST_OK = re.compile(r"[a-z0-9.-]+")
_IPV6_OK = re.compile(r"[0-9a-f:.]+")
_PCT = re.compile(r"%([0-9A-Fa-f]{2})")
_UNRESERVED = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")


# ------------------------------------------------------------------ addresses

def hostname(url: str) -> str:
    try:
        return (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""


def site_of(host: str) -> str:
    host = (host or "").lower().rstrip(".")
    return host[4:] if host.startswith("www.") else host


def _decode_unreserved(s: str) -> str:
    """%2e is ".", %41 is "A": escapes of unreserved characters mean the character itself
    (RFC 3986 6.2.2.2). Other escapes stay, in upper case."""
    def one(m: re.Match) -> str:
        ch = chr(int(m.group(1), 16))
        return ch if ch in _UNRESERVED else "%" + m.group(1).upper()
    return _PCT.sub(one, s)


def clean_path(path: str) -> str:
    """The path a server is really asked for: unreserved escapes decoded, then "." and ".."
    segments resolved (RFC 3986 5.2.4), as browsers, Firecrawl and httpx do before sending."""
    path = _decode_unreserved(path or "/")
    if not path.startswith("/"):
        path = "/" + path
    segments = path.split("/")[1:]
    kept: list[str] = []
    for seg in segments:
        if seg == "..":
            if kept:
                kept.pop()
        elif seg != ".":
            kept.append(seg)
    out = "/" + "/".join(kept)
    if segments and segments[-1] in (".", "..") and not out.endswith("/"):
        out += "/"
    return out


def normalize(url: str, base: Optional[str] = None) -> Optional[str]:
    """http(s) only, no user:password@, no fragment, lower-case host of plain characters,
    default port dropped, and the path as it will really be requested ("/a/../b" is "/b").
    None for anything that is not a fetchable web address."""
    raw = (url or "").strip()
    if not raw or any(ord(ch) < 0x21 or ch == "\x7f" for ch in raw):
        return None
    raw = raw.replace("\\", "/")                     # as browsers read it, for http and https
    try:
        joined = urljoin(base, raw) if base else raw
        p = urlsplit(joined)
        port = p.port
    except ValueError:
        return None
    scheme = (p.scheme or "").lower()
    if scheme not in ("http", "https") or p.username is not None or p.password is not None:
        return None
    host = (p.hostname or "").rstrip(".")
    if not host or len(host) > 253:
        return None
    if ":" in host:                                   # an IPv6 literal keeps its brackets
        if not _IPV6_OK.fullmatch(host.lower()):
            return None
        host = f"[{host.lower()}]"
    else:
        try:
            host = host.encode("idna").decode("ascii").lower()
        except UnicodeError:
            return None
        if not _HOST_OK.fullmatch(host) or ".." in host:
            return None
    default = 80 if scheme == "http" else 443
    netloc = host if port in (None, default) else f"{host}:{port}"
    out = urlunsplit((scheme, netloc, clean_path(p.path or "/"), p.query, ""))
    return out if len(out) <= MAX_URL else None


def looks_like_list(url: str) -> bool:
    """A sitemap or a feed, judged by its address."""
    try:
        path = (urlsplit(url).path or "").lower()
    except ValueError:
        return False
    if path.endswith(_LIST_EXT):
        return True
    last = path.rstrip("/").rsplit("/", 1)[-1]
    return last in _LIST_NAMES


def is_page_like(url: str) -> bool:
    try:
        path = (urlsplit(url).path or "").lower()
    except ValueError:
        return False
    return not path.endswith(_SKIP_EXT)


# ------------------------------------------------------------------ HTML, one pass

def _tags(text: str, names: tuple[str, ...], limit: int) -> Iterator[tuple[str, str]]:
    """(name, start tag) for each <name ...> in the text, in one pass. A tag with no ">" within
    TAG_MAX characters is skipped."""
    low = text.lower()
    n = len(low)
    i, gt, found = 0, -1, 0
    while found < limit:
        i = low.find("<", i)
        if i < 0:
            return
        hit = None
        for name in names:
            j = i + 1 + len(name)
            if low.startswith(name, i + 1) and (j >= n or low[j] in _WS or low[j] in "/>"):
                hit = name
                break
        if hit is None:
            i += 1
            continue
        if gt < i:
            gt = low.find(">", i)
            if gt < 0:
                return
        if gt - i <= TAG_MAX:
            yield hit, text[i:gt + 1]
            found += 1
            i = gt + 1
        else:
            i += 1


def _attrs(tag: str) -> dict[str, str]:
    """Attributes of one start tag, read left to right in one pass (first one of a name wins)."""
    out: dict[str, str] = {}
    n, i = len(tag), 1
    while i < n and tag[i] not in _WS and tag[i] not in "/>":
        i += 1
    while i < n:
        start = i
        while i < n and (tag[i] in _WS or tag[i] == "/"):
            i += 1
        if i >= n or tag[i] == ">":
            break
        k = i
        while i < n and tag[i] not in _WS and tag[i] not in "=/>":
            i += 1
        key = tag[k:i].lower()
        while i < n and tag[i] in _WS:
            i += 1
        value = ""
        if i < n and tag[i] == "=":
            i += 1
            while i < n and tag[i] in _WS:
                i += 1
            if i < n and tag[i] in "\"'":
                end = tag.find(tag[i], i + 1)
                end = n - 1 if end < 0 else end
                value, i = tag[i + 1:end], end + 1
            else:
                v = i
                while i < n and tag[i] not in _WS and tag[i] != ">":
                    i += 1
                value = tag[v:i]
        if key and key not in out:
            out[key] = value
        if i == start:
            i += 1
    return out


def robots_meta(raw_html: str) -> set[str]:
    """Directives from <meta name="robots"> and <meta name="NeuraSearchBot">: a subset of
    {"noindex", "nofollow"} ("none" means both)."""
    found: set[str] = set()
    for _name, tag in _tags((raw_html or "")[:HTML_SCAN], ("meta",), 400):
        a = _attrs(tag)
        if (a.get("name") or "").strip().lower() not in ("robots", "neurasearchbot"):
            continue
        for word in (a.get("content") or "").lower().replace(",", " ").split():
            if word == "none":
                found.update(("noindex", "nofollow"))
            elif word in ("noindex", "nofollow"):
                found.add(word)
    return found


def links_in_html(raw_html: str, page_url: str, limit: int = LINKS_PER_PAGE) -> list[str]:
    """The page's <a href> links, resolved against <base href> or the page, normalised and
    de-duplicated, without rel="nofollow" links or links to files that are not pages."""
    text = (raw_html or "")[:HTML_SCAN]
    base = page_url
    out: list[str] = []
    seen: set[str] = set()
    for name, tag in _tags(text, ("base", "a"), 20_000):
        a = _attrs(tag)
        href = a.get("href")
        if not href:
            continue
        if name == "base":
            if base == page_url:                    # the first <base href> counts
                base = normalize(_html.unescape(href), page_url) or page_url
            continue
        if "nofollow" in (a.get("rel") or "").lower().split():
            continue
        u = normalize(_html.unescape(href), base)
        if not u or u in seen or not is_page_like(u):
            continue
        seen.add(u)
        out.append(u)
        if len(out) >= limit:
            break
    return out


def urls_in_text(text: str, limit: int = 10_000) -> list[str]:
    """Every http(s) address in pasted text, in order, without trailing punctuation."""
    out: list[str] = []
    seen: set[str] = set()
    for m in _TEXT_URL.finditer(text or ""):
        u = normalize(m.group(0).rstrip(_TRAILING))
        if u and u not in seen:
            seen.add(u)
            out.append(u)
            if len(out) >= limit:
                break
    return out


# ------------------------------------------------------------------ reach

def _section(url: str) -> Optional[str]:
    """'site/path/' of the folder an address is in: the reach of a 'section' seed."""
    try:
        p = urlsplit(url)
    except ValueError:
        return None
    path = clean_path(p.path or "/")
    folder = path if path.endswith("/") else path.rsplit("/", 1)[0] + "/"
    return site_of(p.hostname or "") + folder


def _outermost(prefixes) -> list[str]:
    """Sorted prefixes, without any that another one already covers."""
    out: list[str] = []
    for s in sorted(set(prefixes)):
        if not out or not s.startswith(out[-1]):
            out.append(s)
    return out


def _parents(host: str) -> Iterator[str]:
    h = host
    while True:
        yield h
        dot = h.find(".")
        if dot < 0:
            return
        h = h[dot + 1:]


def reach_of(scope: str, start_urls: list[str]) -> list[str]:
    """What a seed's scope stays within, from its starting addresses."""
    if scope == "web":
        return []
    if scope == "section":
        return _outermost(s for s in (_section(u) for u in start_urls) if s)
    sites = {site_of(hostname(u)) for u in start_urls if hostname(u)}
    return sorted(s for s in sites if not any(p in sites for p in list(_parents(s))[1:]))


class Reach:
    """A seed's reach, ready for many lookups: page and site mean the starting sites and their
    subdomains; section means under the starting folders of the same site; web is anywhere.
    Each lookup takes time in proportion to the address, not to the size of the reach."""

    def __init__(self, scope: str, entries) -> None:
        self.scope = scope
        entries = list(entries or [])
        self.sections = _outermost(entries) if scope == "section" else []
        self.sites = frozenset(entries) if scope in ("page", "site") else frozenset()

    def allows(self, url: str) -> bool:
        if self.scope == "web":
            return True
        host = site_of(hostname(url))
        if not host:
            return False
        if self.scope == "section":
            try:
                key = host + clean_path(urlsplit(url).path or "/")
            except ValueError:
                return False
            i = bisect.bisect_right(self.sections, key) - 1
            return i >= 0 and key.startswith(self.sections[i])
        return any(p in self.sites for p in _parents(host))


_last_reach: tuple = (None, None, None)       # (key, the list itself, its Reach)


def in_reach(scope: str, reach: list[str], url: str) -> bool:
    """One lookup. Calls in a row with the same reach list reuse one Reach (the list is held, so
    its id cannot be handed to another list meanwhile)."""
    global _last_reach
    key = (scope, id(reach), len(reach))
    if _last_reach[0] != key:
        _last_reach = (key, reach, Reach(scope, reach))
    return _last_reach[2].allows(url)


# ------------------------------------------------------------------ sitemaps and feeds

def unpack(body: bytes, limit: int = LIST_MAX_BYTES) -> bytes:
    """A gzipped sitemap, decompressed no further than `limit` bytes (a bomb stops there)."""
    if body[:2] != b"\x1f\x8b":
        return body[:limit]
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
    try:
        return d.decompress(body, limit)
    except zlib.error:
        return b""


def _blocks(text: str, name: str, limit: int) -> Iterator[str]:
    """The inside of each <name ...>...</name>, in one pass; an unclosed one ends the scan."""
    close = f"</{name}>"
    i, found = 0, 0
    while found < limit:
        s = text.find("<" + name, i)
        if s < 0:
            return
        j = s + 1 + len(name)
        if j < len(text) and text[j] not in _WS and text[j] not in "/>":
            i = j
            continue
        gt = text.find(">", j)
        if gt < 0:
            return
        e = text.find(close, gt + 1)
        if e < 0:
            return
        yield text[gt + 1:e]
        found += 1
        i = e + len(close)


def _value(v: str) -> str:
    v = v.strip()
    if v.startswith("<![CDATA[") and v.endswith("]]>"):
        v = v[9:-3].strip()
    return _html.unescape(v)


def parse_list(text: str, list_url: str) -> tuple[list[str], list[str]]:
    """(pages, nested lists) named by a sitemap, sitemap index, RSS or Atom feed."""
    text = text or ""
    locs = (normalize(_value(v), list_url) for v in _blocks(text, "loc", LIST_MAX_ENTRIES))
    if "<sitemapindex" in text[:5000]:
        return [], [u for u in locs if u]
    pages = [u for u in locs if u]
    if not pages:
        for item in _blocks(text, "item", LIST_MAX_ENTRIES):
            for link in _blocks(item, "link", 1):
                u = normalize(_value(link), list_url)
                if u:
                    pages.append(u)
    if not pages:
        for entry in _blocks(text, "entry", LIST_MAX_ENTRIES):
            for _name, tag in _tags(entry, ("link",), 20):
                a = _attrs(tag)
                if (a.get("rel") or "alternate").lower() == "alternate" and a.get("href"):
                    u = normalize(_html.unescape(a["href"]), list_url)
                    if u:
                        pages.append(u)
                    break
    return pages[:LIST_MAX_ENTRIES], []
