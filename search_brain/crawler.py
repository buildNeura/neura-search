"""
The bots (docs/crawler.md). Each bot takes the next page from the shared to-do list
(crawl_frontier.py), reads it the polite way (crawl_policy, through firecrawl.scrape), keeps it
like any other page this install reads, and adds the page's links to the list within its seed's
reach.

Where the bots run, and how many, is the operator's choice:

  * Inside the search service: `service_bots` of the 'crawl' setting (default 4), next to the
    searches people run.
  * In dedicated crawler processes: `python crawler.py`, on this machine or on any other that
    reaches the same Postgres and Redis (docker compose --profile crawler). Each runs
    `crawler_bots` (default 16), or CRAWL_BOTS when that process sets its own number.

The numbers are read again every few seconds, so a change takes effect without a restart. All
processes share one to-do list and one per-site clock (crawl_clock.py), so more bots means more
sites at once, never more requests to one site.
"""
from __future__ import annotations

import asyncio
import os
import secrets
import signal
import socket
import time
from typing import Optional
from urllib.parse import urlsplit

from loguru import logger

import crawl_frontier as F
import crawl_links as L
import crawl_policy
from config import get_settings

CRAWL_DEFAULTS = {
    "enabled": True,            # the whole crawl; off stops every bot in every process
    "service_bots": 4,          # bots inside each search service (0: the service does not crawl)
    "crawler_bots": 16,         # bots in each dedicated crawler process
    "max_pages_per_day": 0,     # across all processes; 0 means no daily limit
}
BOTS_MAX = 256
LIST_FETCH_MAX = 20_000_000     # bytes of a sitemap or feed read off the wire
PAGE_TIMEOUT_S = 30.0
TURN_WAIT_S = 120.0             # the bots are in no hurry: they wait this long for a site's turn
HEARTBEAT_S = 15.0
SWEEP_S = 60.0
RECOUNT_S = 600.0


async def settings() -> dict:
    import billing as billing_mod
    cfg = await billing_mod.get_setting("crawl", {}) or {}
    return {**CRAWL_DEFAULTS, **{k: v for k, v in cfg.items() if k in CRAWL_DEFAULTS}}


def clean_settings(change: dict, current: dict) -> dict:
    """The operator's change, checked: bot counts 0 to 256, a daily limit of 0 or more."""
    out = dict(current)
    for k, v in change.items():
        if v is None or k not in CRAWL_DEFAULTS:
            continue
        if k == "enabled":
            out[k] = bool(v)
            continue
        try:
            n = int(v)
        except (TypeError, ValueError):
            raise ValueError(f"{k} must be a whole number")
        if k in ("service_bots", "crawler_bots") and not 0 <= n <= BOTS_MAX:
            raise ValueError(f"{k} must be between 0 and {BOTS_MAX}")
        if k == "max_pages_per_day" and n < 0:
            raise ValueError("max_pages_per_day must be 0 (no limit) or more")
        out[k] = n
    return out


def _mentions(text: str, words: list[str]) -> bool:
    low = " ".join((text or "").lower().split())
    return any(w in low for w in words)


async def _plan():
    import billing as billing_mod
    return await billing_mod.extraction_plan(None)


# ------------------------------------------------------------------ one page

async def _keep(url: str, page: dict) -> int:
    """Store a read page like every other (dedup, archive, split, index). Returns nodes made."""
    from graphs import crawl_graph
    plan = await _plan()
    nodes, _usage = await crawl_graph.harvest_page(url, page, plan)
    if nodes:
        await crawl_graph.index_pairs(nodes, plan)
    return len(nodes)


async def _keep_media(url: str) -> int:
    from graphs import crawl_graph
    plan = await _plan()
    nodes, _usage = await crawl_graph.harvest_url(url, "", plan)
    if nodes:
        await crawl_graph.index_pairs(nodes, plan)
    return len(nodes)


async def _hold_for(url: str) -> Optional[float]:
    """The site's pace (its Crawl-delay, when longer than the default), counted from now, when
    the answer is in, so the to-do list does not hand out its next page early."""
    try:
        rules = await crawl_policy.rules_for(url)
    except Exception:
        return None
    return crawl_policy.interval_for(rules)


def _same_site(a: str, b: str) -> bool:
    """b is on a's site or one of its subdomains (what a sitemap may list: sitemaps.org)."""
    sa, sb = L.site_of(L.hostname(a)), L.site_of(L.hostname(b))
    return bool(sa) and (sb == sa or sb.endswith("." + sa))


async def _not_read(pg: dict, report: dict) -> str:
    """Book a page that did not come back, by the reason it did not."""
    why, status = report.get("why"), report.get("status")
    pid, host = pg["page_id"], pg["host"]
    if why in (crawl_policy.PACE_NO, crawl_policy.CLOCK_NO):
        # Not asked at all: no try used. Asked once already (then refused a second request,
        # e.g. the render): that was a real request, so it counts.
        return await F.retry(pid, host, 60.0, count=bool(report.get("fetched")), note=why)
    if why in (crawl_policy.ROBOTS_NO, crawl_policy.NOT_PUBLIC):
        await F.finish(pid, host, "refused", note=why)
        return "refused"
    if why == "gone":
        await F.finish(pid, host, "gone", status=status, note="the page no longer exists")
        return "gone"
    if why in ("refused", "blocked"):
        await F.finish(pid, host, "refused", status=status, note="the site refused this bot")
        return "refused"
    if why == "thin":
        await F.finish(pid, host, "skipped", status=status, note="no readable text")
        return "skipped"
    if why == crawl_policy.NOT_WEB:
        await F.finish(pid, host, "skipped", note=why)
        return "skipped"
    return await F.retry(pid, host, 300.0 * max(1, int(pg.get("attempts") or 1)),
                         note="the page could not be read; trying again later")


async def read_page(pg: dict) -> str:
    """Read one page of the to-do list and book the outcome. Returns the page's new state."""
    from clients import firecrawl
    import media_handlers
    url, host, depth = pg["url"], pg["host"], int(pg["depth"])
    scope = pg["scope"]
    reach = L.Reach(scope, pg["reach"] or [])
    focus = list(pg["focus"] or [])
    if media_handlers.detect(url):
        n = await _keep_media(url)
        await F.finish(pg["page_id"], host, "done", note=f"kept, {n} passages")
        return "done"
    from clients import youtube
    if youtube.handles(url):                        # a video or channel: its own reader
        video = await youtube.fetch_page(url, timeout=PAGE_TIMEOUT_S)
        if video is None:
            await F.finish(pg["page_id"], host, "skipped", note="YouTube gave nothing readable here")
            return "skipped"
        n = await _keep(url, video)
        await F.finish(pg["page_id"], host, "done", note=f"kept, {n} passages")
        return "done"
    report: dict = {}
    page = await firecrawl.scrape(url, timeout=PAGE_TIMEOUT_S, report=report, keep_noindex=True,
                                  max_wait=TURN_WAIT_S)
    if page is None:
        return await _not_read(pg, report)

    keep, note = True, None
    if page.get("noindex"):
        keep, note = False, "the page asks not to be indexed"
        from graph.nodes import withdraw_source
        await withdraw_source(url)                  # what was kept from it before goes too
    elif depth > 0 and focus and not _mentions((page.get("title") or "") + " " +
                                               (page.get("markdown") or ""), focus):
        keep, note = False, "it does not mention the seed's focus words"
    n = await _keep(url, page) if keep else 0

    follow = depth < int(pg["max_depth"]) and not page.get("nofollow")
    if focus and depth > 0 and not keep:
        follow = False                             # off-topic pages lead nowhere new
    links = [u for u in (page.get("links") or []) if reach.allows(u)] if follow else []
    added = await F.enqueue(pg["seed_id"], [(u, "page") for u in links], depth + 1) if links else 0

    if scope == "site" and depth == 0:              # a site's own sitemaps list its pages
        maps = await crawl_policy.sitemaps(url)
        if not maps:
            parts = urlsplit(url)
            maps = [f"{parts.scheme}://{parts.netloc}/sitemap.xml"]
        lists = [u for u in (L.normalize(m) for m in maps[:50]) if u and reach.allows(u)]
        await F.enqueue(pg["seed_id"], [(u, "list") for u in lists], 0)

    if note is None:
        note = f"kept, {n} passages, {added} new links" if n else f"nothing new to keep, {added} new links"
    await F.finish(pg["page_id"], host, "done", status=page.get("status"), note=note,
                   hold_s=await _hold_for(url))
    return "done"


async def read_list(pg: dict) -> str:
    """Read a sitemap or feed: its pages join the list at its depth, nested sitemaps too."""
    url, host, depth = pg["url"], pg["host"], int(pg["depth"])
    pid = pg["page_id"]
    try:
        r = await crawl_policy.fetch(url, timeout=PAGE_TIMEOUT_S, max_bytes=LIST_FETCH_MAX,
                                     max_wait=TURN_WAIT_S)
    except crawl_policy.Refused as e:
        return await _not_read(pg, {"why": str(e) if str(e) in (
            crawl_policy.PACE_NO, crawl_policy.CLOCK_NO, crawl_policy.ROBOTS_NO,
            crawl_policy.NOT_PUBLIC) else "refused"})
    except Exception:
        return await _not_read(pg, {"why": "failed"})
    if r.status in (404, 410):
        return await _not_read(pg, {"why": "gone", "status": r.status})
    if r.status in (401, 403, 429, 503):
        return await _not_read(pg, {"why": "refused", "status": r.status})
    if r.status >= 300:
        await F.finish(pid, host, "skipped", status=r.status, note="no list at this address")
        return "skipped"
    pages, lists = await asyncio.to_thread(_read_list_body, r.content, r.url)
    # A sitemap lists its own site's pages (sitemaps.org), and the seed's reach still applies,
    # to the pages and to any further sitemaps it names. Its pages are one hop from the start,
    # so the seed's focus words apply to them.
    reach = L.Reach(pg["scope"], pg["reach"] or [])
    pages = [u for u in pages if _same_site(r.url, u) and reach.allows(u) and L.is_page_like(u)]
    lists = [u for u in lists if _same_site(r.url, u) and reach.allows(u)]
    added = await F.enqueue(pg["seed_id"], [(u, "page") for u in pages], depth + 1)
    added += await F.enqueue(pg["seed_id"], [(u, "list") for u in lists], depth)
    await F.finish(pid, host, "done", status=r.status,
                   note=f"listed {len(pages) + len(lists)} addresses, {added} new",
                   hold_s=await _hold_for(url))
    return "done"


def _read_list_body(body: bytes, url: str) -> tuple[list[str], list[str]]:
    return L.parse_list(L.unpack(body).decode("utf-8", "replace"), url)


async def handle(pg: dict) -> str:
    return await (read_list(pg) if pg["kind"] == "list" else read_page(pg))


# ------------------------------------------------------------------ the bots of one process

class Runner:
    """The bots of one process. role 'service' inside the search service, 'crawler' in a
    dedicated crawler process."""

    def __init__(self, role: str) -> None:
        if role not in ("service", "crawler"):
            raise ValueError(role)
        self.role = role
        self.machine = (socket.gethostname() or "unknown")[:200]
        self.worker_id = f"{self.machine[:60]}-{os.getpid()}-{secrets.token_hex(3)}"
        self.bots = 0
        self.busy = 0
        self.pages = 0
        self._wake: Optional[asyncio.Event] = None
        self._stop: Optional[asyncio.Event] = None
        self._tasks: set[asyncio.Task] = set()
        self._task: Optional[asyncio.Task] = None
        self._day_cache: tuple[float, int] = (0.0, 0)

    async def target(self) -> int:
        """How many bots this process should run right now."""
        cfg = await settings()
        if not cfg["enabled"]:
            return 0
        fixed = get_settings().crawl_bots
        n = fixed if fixed is not None else cfg["service_bots" if self.role == "service" else "crawler_bots"]
        n = max(0, min(int(n), BOTS_MAX))
        cap = int(cfg["max_pages_per_day"] or 0)
        if n and cap:
            at, done = self._day_cache
            if time.monotonic() - at > 60:
                done = await F.pages_done_since(24)
                self._day_cache = (time.monotonic(), done)
            if done >= cap:
                return 0
        return n

    async def _work(self, pg: dict) -> None:
        try:
            await asyncio.wait_for(handle(pg), timeout=F.LEASE_S - 60)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.warning(f"crawler: {pg.get('url')}: {type(e).__name__}: {e}")
            try:
                await F.retry(pg["page_id"], pg["host"], 300.0,
                              note="the bot hit an error; trying again later")
            except Exception:
                pass
        finally:
            self.busy -= 1
            self.pages += 1
            if self._wake is not None:
                self._wake.set()

    async def step(self) -> int:
        """Fill free bots with pages. Returns how many were started."""
        self.bots = await self.target()
        free = self.bots - self.busy
        if free <= 0:
            return 0
        pages = await F.claim(free)
        for pg in pages:
            self.busy += 1
            t = asyncio.create_task(self._work(pg))
            self._tasks.add(t)
            t.add_done_callback(self._tasks.discard)
        return len(pages)

    async def run(self) -> None:
        self._wake, self._stop = asyncio.Event(), asyncio.Event()
        logger.info(f"crawler: {self.role} {self.worker_id} started")
        last_beat = last_sweep = 0.0
        last_recount = time.monotonic()
        import crawl_clock
        clock_name = crawl_clock.choice()
        try:
            while not self._stop.is_set():
                started = 0
                try:
                    started = await self.step()
                    now = time.monotonic()
                    if now - last_sweep > SWEEP_S:
                        last_sweep = now
                        await F.sweep()
                        await _clock_sweep()
                    if now - last_recount > RECOUNT_S:
                        last_recount = now
                        await F.recount()
                    if now - last_beat > HEARTBEAT_S:
                        last_beat = now
                        await F.heartbeat(self.worker_id, self.machine, self.role,
                                          self.bots, self.busy, self.pages, clock_name)
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    logger.warning(f"crawler: {type(e).__name__}: {e}")
                    await asyncio.sleep(10)
                self._wake.clear()
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=1.0 if started else 3.0)
                except asyncio.TimeoutError:
                    pass
        finally:
            for t in list(self._tasks):
                t.cancel()
            if self._tasks:
                await asyncio.gather(*self._tasks, return_exceptions=True)
            try:
                await F.worker_gone(self.worker_id)
            except Exception:
                pass
            logger.info(f"crawler: {self.role} {self.worker_id} stopped")

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self.run())

    async def stop(self) -> None:
        if self._stop is not None:
            self._stop.set()
        if self._wake is not None:
            self._wake.set()
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=10)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._task.cancel()
            except Exception:
                pass
            self._task = None


async def _clock_sweep() -> None:
    import crawl_clock
    try:
        await crawl_clock.get().sweep()
    except Exception:
        pass


_service: Optional[Runner] = None


def start_in_service() -> None:
    """The search service's own bots (paused while service_bots is 0 or crawling is off)."""
    global _service
    if _service is None:
        _service = Runner("service")
    _service.start()


async def stop_in_service() -> None:
    if _service is not None:
        await _service.stop()


def this_process() -> Optional[dict]:
    if _service is None:
        return None
    return {"worker_id": _service.worker_id, "bots": _service.bots, "busy": _service.busy}


# ------------------------------------------------------------------ a dedicated crawler process

async def _main() -> None:
    from config import validate_startup
    import database
    import schema_migrations
    import crawl_clock
    validate_startup(get_settings())
    await database.init_db()
    await schema_migrations.apply_pending()
    crawl_clock.get()                              # a wrong CRAWL_CLOCK stops it here
    from clients import embeddings, qdrant_client
    await embeddings.check_index_model()
    await qdrant_client.ensure_collections()
    runner = Runner("crawler")
    running = asyncio.get_running_loop()
    for which in (signal.SIGINT, signal.SIGTERM):
        try:
            running.add_signal_handler(which, lambda: asyncio.ensure_future(runner.stop()))
        except NotImplementedError:
            pass
    runner.start()
    while runner._task is not None and not runner._task.done():
        await asyncio.sleep(1)
    await F.close()


if __name__ == "__main__":
    asyncio.run(_main())
