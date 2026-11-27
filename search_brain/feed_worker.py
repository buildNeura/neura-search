"""
Push-signal feed worker (RSS / Atom / news-sitemap) — near-real-time freshness.

The adaptive re-crawler (refresh_worker) bottoms out at ~min_hours because it POLLS. For sources
that ANNOUNCE their changes — news sites, blogs, anything publishing a feed or a news sitemap —
we instead subscribe to the publisher's signal, which is how Google gets minute-level freshness:

  1. Poll each enabled feed CHEAPLY via a conditional GET (If-None-Match/If-Modified-Since). When
     nothing changed the server returns 304 and we do zero further work.
  2. For each fresh item URL the feed lists:
       • already a source we hold → mark it due-now (next_crawl_at=NOW()); refresh_worker then
         re-extracts + supersedes on its next wake (≈30s when its loop is enabled).
       • brand-new article → harvest+index it immediately (one scrape + extract), capped per cycle.
  3. Feeds are auto-discovered from existing source domains (robots.txt `Sitemap:` lines + homepage
     <link rel="alternate"> tags) or added by an admin.

Gated + paused-by-default via sb_settings("feeds") (admin Start/Pause). No new dependency: feeds
are parsed with stdlib xml.etree. Pairs with refresh_worker — feeds give immediacy, the adaptive
poller gives coverage for sources WITHOUT a feed.
"""
from __future__ import annotations

import asyncio
import re
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Optional
from urllib.parse import urljoin, urlsplit
from xml.etree import ElementTree as ET

import httpx
from loguru import logger

from config import crawler_user_agent as _settings_ua
from database import get_knowledge_pool
import billing as billing_mod
from graphs import crawl_graph

FEED_DEFAULTS = {
    "enabled": False,             # admin Start/Pause
    "interval_seconds": 300,      # poll feeds every 5 min while enabled (feeds are cheap → 304s)
    "max_items_per_feed": 50,     # newest items considered per feed per poll
    "max_new_per_cycle": 20,      # cap brand-new article ingests per cycle (LLM-cost guard)
    "fresh_only_hours": 168,      # ignore feed items older than this (don't backfill archives)
    "autodiscover": True,         # find feeds from existing source domains
    "autodiscover_every": 12,     # run discovery once per N poll cycles
    "max_discover_domains": 20,   # domains scanned per discovery pass
}

_UA = {"User-Agent": _settings_ua("feed-subscriber")}

_task: Optional[asyncio.Task] = None
_stop = asyncio.Event()
_cycle = 0
_last_status = {"running": False, "last_at": None, "feeds_polled": 0, "not_modified": 0,
                "marked_due": 0, "new_ingested": 0, "created": 0, "discovered": 0}

_SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS sb_feeds (
    feed_id        UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    url            TEXT UNIQUE NOT NULL,
    kind           VARCHAR(12) DEFAULT 'rss',
    source_domain  VARCHAR(255),
    enabled        BOOLEAN DEFAULT TRUE,
    etag           TEXT,
    last_modified  TEXT,
    last_polled_at TIMESTAMPTZ,
    last_status    VARCHAR(24),
    items_seen     INT DEFAULT 0,
    new_urls       INT DEFAULT 0,
    error          TEXT,
    added_by       VARCHAR(16) DEFAULT 'auto',
    created_at     TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_sb_feeds_enabled ON sb_feeds(enabled);
CREATE INDEX IF NOT EXISTS idx_sb_feeds_polled  ON sb_feeds(last_polled_at);
"""


async def ensure_schema() -> None:
    """Idempotently create sb_feeds (covers existing prod DBs). Safe to call repeatedly."""
    kpool = await get_knowledge_pool()
    async with kpool.acquire() as conn:
        await conn.execute(_SCHEMA_DDL)


async def _cfg() -> dict:
    c = await billing_mod.get_setting("feeds", {})
    return {**FEED_DEFAULTS, **(c or {})}


# ----------------------------- parsing ---------------------------------------

def _local(tag: str) -> str:
    """Strip an XML namespace → local tag name ('{ns}item' → 'item')."""
    return tag.rsplit("}", 1)[-1].lower() if tag else ""


def _parse_date(text: Optional[str]) -> Optional[datetime]:
    if not text:
        return None
    text = text.strip()
    try:                                              # RFC822 (RSS pubDate)
        dt = parsedate_to_datetime(text)
        if dt:
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        pass
    try:                                              # ISO8601 (Atom/sitemap)
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def parse_feed(content: bytes) -> tuple[list[tuple[str, Optional[datetime]]], list[str]]:
    """Parse RSS / Atom / sitemap bytes. Returns (items, child_sitemaps) where items is a list of
    (url, updated_dt|None) and child_sitemaps are nested sitemap URLs (from a <sitemapindex>)."""
    try:
        root = ET.fromstring(content)
    except Exception as e:
        logger.warning(f"feed parse failed: {e}")
        return [], []
    name = _local(root.tag)
    items: list[tuple[str, Optional[datetime]]] = []
    children: list[str] = []

    if name == "rss":
        for it in root.iter():
            if _local(it.tag) != "item":
                continue
            url = date = None
            for ch in it:
                lt = _local(ch.tag)
                if lt == "link" and (ch.text or "").strip():
                    url = ch.text.strip()
                elif lt in ("pubdate", "date", "updated") and not date:
                    date = _parse_date(ch.text)
            if url:
                items.append((url, date))
    elif name == "feed":                              # Atom
        for it in root.iter():
            if _local(it.tag) != "entry":
                continue
            url = date = None
            for ch in it:
                lt = _local(ch.tag)
                if lt == "link":
                    href = ch.attrib.get("href")
                    rel = (ch.attrib.get("rel") or "alternate").lower()
                    if href and rel == "alternate" and not url:
                        url = href.strip()
                    elif href and not url:
                        url = href.strip()
                elif lt in ("updated", "published") and not date:
                    date = _parse_date(ch.text)
            if url:
                items.append((url, date))
    elif name == "sitemapindex":
        for sm in root.iter():
            if _local(sm.tag) != "sitemap":
                continue
            for ch in sm:
                if _local(ch.tag) == "loc" and (ch.text or "").strip():
                    children.append(ch.text.strip())
    elif name == "urlset":                            # sitemap (incl. news sitemaps)
        for u in root.iter():
            if _local(u.tag) != "url":
                continue
            url = date = None
            for ch in u:
                lt = _local(ch.tag)
                if lt == "loc" and (ch.text or "").strip():
                    url = ch.text.strip()
                elif lt == "lastmod" and not date:
                    date = _parse_date(ch.text)
            if url:
                items.append((url, date))
    return items, children


# ----------------------------- fetch / poll ----------------------------------

async def _conditional_get(client: httpx.AsyncClient, url: str, etag: Optional[str],
                           last_modified: Optional[str]) -> httpx.Response:
    headers = dict(_UA)
    if etag:
        headers["If-None-Match"] = etag
    if last_modified:
        headers["If-Modified-Since"] = last_modified
    return await client.get(url, headers=headers)


async def poll_once(cfg: Optional[dict] = None) -> dict:
    """One poll over all enabled feeds. Marks known sources due + ingests brand-new article URLs.
    Returns counters."""
    cfg = cfg or await _cfg()
    kpool = await get_knowledge_pool()
    feeds = await kpool.fetch(
        "SELECT feed_id::text AS id, url, kind, etag, last_modified FROM sb_feeds "
        "WHERE enabled ORDER BY last_polled_at ASC NULLS FIRST LIMIT 200")
    if not feeds:
        return {"feeds_polled": 0, "not_modified": 0, "marked_due": 0, "new_ingested": 0, "created": 0}

    plan = await billing_mod.extraction_plan(None)            # admin extraction model (system)
    fresh_cut = datetime.now(timezone.utc) - timedelta(hours=float(cfg.get("fresh_only_hours", 168)))
    max_items = int(cfg.get("max_items_per_feed", 50))
    budget = int(cfg.get("max_new_per_cycle", 20))
    polled = not_modified = marked_due = new_ingested = 0
    new_pairs: list = []

    async with httpx.AsyncClient(timeout=20.0, follow_redirects=False) as client:  # SSRF: no redirect to internal
        for f in feeds:
            polled += 1
            try:
                resp = await _conditional_get(client, f["url"], f["etag"], f["last_modified"])
            except Exception as e:
                await kpool.execute(
                    "UPDATE sb_feeds SET last_polled_at=NOW(), last_status='error', error=$2 WHERE feed_id=$1::uuid",
                    f["id"], str(e)[:500])
                continue
            if resp.status_code == 304:               # nothing new — the cheap, common case
                not_modified += 1
                await kpool.execute(
                    "UPDATE sb_feeds SET last_polled_at=NOW(), last_status='not_modified', error=NULL "
                    "WHERE feed_id=$1::uuid", f["id"])
                continue
            if resp.status_code >= 400:
                await kpool.execute(
                    "UPDATE sb_feeds SET last_polled_at=NOW(), last_status='error', error=$2 WHERE feed_id=$1::uuid",
                    f["id"], f"HTTP {resp.status_code}")
                continue

            items, children = parse_feed(resp.content)
            # A sitemap index points at child sitemaps → enroll them as feeds, poll them next round.
            for c in children[:50]:
                await _add_feed(kpool, c, "sitemap", added_by="auto")
            # Newest first when dated; cap to the newest N.
            items.sort(key=lambda it: it[1] or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
            items = items[:max_items]

            for url, dt in items:
                if dt and dt < fresh_cut:
                    continue
                row = await kpool.fetchrow(
                    "SELECT source_id::text AS id, crawled_at FROM sb_sources "
                    "WHERE canonical_url=$1 ORDER BY crawled_at DESC LIMIT 1", url)
                if row:
                    # Known source: mark due-now if the feed says it's newer than our last crawl
                    # (or the date is unknown — a hash-diff in refresh_worker makes that cheap/safe).
                    if dt is None or row["crawled_at"] is None or dt > row["crawled_at"]:
                        await kpool.execute(
                            "UPDATE sb_sources SET next_crawl_at=NOW() WHERE source_id=$1::uuid", row["id"])
                        marked_due += 1
                elif new_ingested < budget:
                    try:
                        nodes, _u = await crawl_graph.harvest_url(url, "", plan)
                    except Exception as e:
                        logger.warning(f"feed: harvest {url} failed: {e}")
                        continue
                    if nodes:
                        new_pairs.extend(nodes)
                        new_ingested += 1

            etag = resp.headers.get("ETag")
            lastmod = resp.headers.get("Last-Modified")
            await kpool.execute(
                "UPDATE sb_feeds SET last_polled_at=NOW(), last_status=$2, etag=$3, last_modified=$4, "
                "items_seen=$5, new_urls=COALESCE(new_urls,0)+$6, error=NULL WHERE feed_id=$1::uuid",
                f["id"], ("ok" if items else "empty"), etag, lastmod, len(items), new_ingested)

    created = await crawl_graph.index_pairs(new_pairs, plan)
    _last_status.update(feeds_polled=polled, not_modified=not_modified, marked_due=marked_due,
                        new_ingested=new_ingested, created=len(created))
    logger.info(f"feeds poll: polled={polled} 304={not_modified} marked_due={marked_due} "
                f"new={new_ingested} created={len(created)}")
    return {"feeds_polled": polled, "not_modified": not_modified, "marked_due": marked_due,
            "new_ingested": new_ingested, "created": len(created)}


# ----------------------------- discovery -------------------------------------

_LINK_RE = re.compile(
    r"""<link[^>]+rel=["']?alternate["']?[^>]*>""", re.IGNORECASE)
_TYPE_RE = re.compile(r"""type=["']?application/(rss|atom)\+xml""", re.IGNORECASE)
_HREF_RE = re.compile(r"""href=["']([^"']+)["']""", re.IGNORECASE)


async def _add_feed(kpool, url: str, kind: str, added_by: str = "auto") -> bool:
    # SSRF guard at the single enrollment choke point: reject non-public URLs (internal IPs / metadata /
    # docker service names) before they're ever stored — so poll_once can never fetch them later. Covers
    # admin-added feeds, sitemapindex <loc> children, and discovered robots/homepage feeds.
    import ingest_guard
    if not url or not ingest_guard.sanitize_source_url(url):
        return False
    domain = (urlsplit(url).hostname or "").lower()
    res = await kpool.execute(
        "INSERT INTO sb_feeds (url, kind, source_domain, added_by) VALUES ($1,$2,$3,$4) "
        "ON CONFLICT (url) DO NOTHING", url, kind, domain, added_by)
    return res.endswith("1")


async def discover_feeds(max_domains: int = 20) -> int:
    """Find feeds for domains we already hold sources for: robots.txt `Sitemap:` lines + homepage
    <link rel="alternate" type="application/rss+xml|atom+xml">. Returns count of new feeds added."""
    kpool = await get_knowledge_pool()
    domains = await kpool.fetch(
        "SELECT source_domain, COUNT(*) AS n FROM sb_sources "
        "WHERE COALESCE(source_domain,'') <> '' AND COALESCE(index_status,'') <> 'dead' "
        "  AND source_domain NOT IN (SELECT DISTINCT source_domain FROM sb_feeds WHERE source_domain IS NOT NULL) "
        "GROUP BY source_domain ORDER BY n DESC LIMIT $1", int(max_domains))
    added = 0
    async with httpx.AsyncClient(timeout=15.0, follow_redirects=False, headers=_UA) as client:  # SSRF: no redirect to internal
        for d in domains:
            dom = d["source_domain"]
            base = f"https://{dom}"
            # robots.txt → Sitemap: lines
            try:
                r = await client.get(f"{base}/robots.txt")
                if r.status_code < 400:
                    for line in r.text.splitlines():
                        if line.strip().lower().startswith("sitemap:"):
                            sm = line.split(":", 1)[1].strip()
                            if await _add_feed(kpool, sm, "sitemap"):
                                added += 1
            except Exception:
                pass
            # homepage <link rel="alternate"> RSS/Atom autodiscovery
            try:
                r = await client.get(base)
                if r.status_code < 400:
                    for tag in _LINK_RE.findall(r.text):
                        m = _TYPE_RE.search(tag)
                        h = _HREF_RE.search(tag)
                        if m and h:
                            if await _add_feed(kpool, urljoin(base + "/", h.group(1)), m.group(1).lower()):
                                added += 1
            except Exception:
                pass
    if added:
        logger.info(f"feeds discovery: +{added} new feeds")
    _last_status["discovered"] = added
    return added


# ----------------------------- loop ------------------------------------------

async def _loop() -> None:
    global _cycle
    logger.info("📡 push-signal feed worker started (paused until admin enables)")
    _last_status["running"] = True
    while not _stop.is_set():
        try:
            cfg = await _cfg()
            if not cfg.get("enabled"):
                await asyncio.sleep(15)               # paused → poll the flag cheaply
                continue
            if cfg.get("autodiscover") and (_cycle % max(1, int(cfg.get("autodiscover_every", 12))) == 0):
                try:
                    await discover_feeds(int(cfg.get("max_discover_domains", 20)))
                except Exception as e:
                    logger.warning(f"feeds discovery failed: {e}")
            res = await poll_once(cfg)
            _last_status["last_at"] = datetime.now(timezone.utc).isoformat()
            logger.info(f"feeds: {res}")
            _cycle += 1
            await asyncio.sleep(int(cfg.get("interval_seconds", 300)))
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error(f"feed loop error: {e}")
            await asyncio.sleep(60)
    _last_status["running"] = False


def start() -> None:
    global _task
    if _task is not None and not _task.done():
        return
    _stop.clear()
    _task = asyncio.create_task(_loop())


async def stop() -> None:
    global _task
    _stop.set()
    if _task is not None:
        _task.cancel()
        try:
            await _task
        except (asyncio.CancelledError, Exception):
            pass
        _task = None


def status() -> dict:
    return dict(_last_status)
