"""
Freshness routing gate (Query-Deserves-Freshness). Given a resolved QueryIntent, decide whether a
cached node is fresh ENOUGH for this query or the cache should be bypassed for a fresh web search.

This is the fix for "yesterday's FIFA game cached → today's FIFA game serves it stale": the two
queries resolve to DIFFERENT date windows (anchored to today), and a node confirmed before today's
window fails the gate, so today's query grows fresh instead of colliding with yesterday's node.

Two entry points:
  • should_bypass_cache(intent, top_qa_id) — for /brain/search: demote a stale-but-similar top hit
    to a miss so it falls into the existing grow-on-miss branch.
  • filter_fresh(ranked, intent) — for the viewer /graph/search: drop stale nodes from the result
    list for time-sensitive queries, so the viewer's empty-result path auto-grows from the web.

A node's freshness date = max(last_verified_at, valid_from, created_at) — when its content was last
confirmed. Reads timestamps only; the background refresh_worker/feeds keep those current, so a
well-tended cache rarely forces a grow. Best-effort: any error → don't bypass (serve cache as today).
"""
from __future__ import annotations

import datetime as _dt
import re
from typing import Optional

from loguru import logger

from database import get_knowledge_pool

# ---- CONTENT-date recency (event queries) --------------------------------------------------------
# Node-age freshness can't rank an EVENT query ("what happened to X", "X's downfall"): tiling a
# months-old article yesterday makes its paras NODE-fresh while the CONTENT is stale — verified
# live (a Dec-2024 piece beat July-2026 coverage on every node signal). Read the dates the content
# itself carries: news URLs date themselves (/2026/7/10/, slug-202607) even when the body only
# says "20 hours ago"; bodies carry absolute dates when the URL doesn't. Pure regex over data the
# caller already fetched — zero IO, zero LLM (latency charter).
_MONTHS3 = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
# "July 8, 2026" / "July 2026" (day optional) | "8 July 2026" | ISO "2026-07-08".
_TEXT_DATE_RE = re.compile(
    r"\b(?:(" + "|".join(_MONTHS3) + r")[a-z]*\.?\s+(?:(\d{1,2})(?:st|nd|rd|th)?,?\s+)?(20\d\d)"
    r"|(\d{1,2})\s+(" + "|".join(_MONTHS3) + r")[a-z]*\.?,?\s*(20\d\d)"
    r"|(20\d\d)-(\d\d)-(\d\d))\b", re.I)
# URL dates: /2026/7/10/, slug-202607, story-2026-07-08. Separator-bounded so numeric IDs
# (articleshow/116283356, epoch slugs) never read as years.
_URL_DATE_RE = re.compile(r"[/_.-](20\d\d)(?:[/_-]?(\d{1,2}))?(?:[/_-](\d{1,2}))?(?=[/_.-]|$)")
# Relative bylines ("Published 2 days ago") — resolvable against the node's CRAWL time.
_REL_DATE_RE = re.compile(r"\b(\d{1,3})\s+(minutes?|hours?|days?|weeks?)\s+ago\b", re.I)


def content_date(url: str, text: str, *, today: Optional[_dt.date] = None,
                 crawled: Optional[_dt.date] = None,
                 meta_date: Optional[str] = None) -> tuple[Optional[_dt.date], str]:
    """Best-effort publish/content date, Google-style: (date, precision) where precision is
    'day' | 'month' | '' (undated). Signals, most→least specific: an explicit machine-declared publish
    date from the page's HTML metadata / JSON-LD (``meta_date``, the AUTHORITATIVE signal, passed by
    the scraper); an absolute date in the first 4k chars of text; a date in the URL path; a relative
    byline ("2 days ago") anchored to the node's crawl time. Takes the NEWEST date not past the current
    month (fixture lists mention the future). Pure regex on data the caller already holds — zero IO/LLM."""
    _today = today or _dt.date.today()
    _cap = _today.replace(day=1) + _dt.timedelta(days=31)
    # Authoritative: the site's own machine-declared publish date (HTML <meta>/OpenGraph/JSON-LD).
    # Trust it over body-text regex when present and not implausibly future (clock skew).
    if meta_date:
        try:
            d = _dt.date.fromisoformat(str(meta_date)[:10])
            if d <= _cap:
                return d, "day"
        except (ValueError, TypeError):
            pass
    best: Optional[_dt.date] = None
    prec = ""
    def _take(d: Optional[_dt.date], p: str) -> None:
        nonlocal best, prec
        if d and d <= _cap and (best is None or d > best or (d == best and p == "day")):
            best, prec = d, p
    for m in _TEXT_DATE_RE.finditer((text or "")[:4000].lower()):
        try:
            if m.group(7):                                   # ISO yyyy-mm-dd
                _take(_dt.date(int(m.group(7)), int(m.group(8)), int(m.group(9))), "day")
            elif m.group(4):                                 # "8 July 2026"
                mo = _MONTHS3.index(m.group(5)[:3]) + 1
                _take(_dt.date(int(m.group(6)), mo, int(m.group(4))), "day")
            else:                                            # "July [8,] 2026"
                mo = _MONTHS3.index(m.group(1)[:3]) + 1
                day = m.group(2)
                _take(_dt.date(int(m.group(3)), mo, int(day) if day else 1),
                      "day" if day else "month")
        except (ValueError, IndexError):
            continue
    for m in _URL_DATE_RE.finditer((url or "").lower()):
        try:
            mo = int(m.group(2) or 0)
            day = int(m.group(3) or 0)
            if 1 <= mo <= 12 and 1 <= day <= 31:
                _take(_dt.date(int(m.group(1)), mo, day), "day")
            elif 1 <= mo <= 12:
                _take(_dt.date(int(m.group(1)), mo, 1), "month")
            else:
                _take(_dt.date(int(m.group(1)), 6, 1), "month")   # year-only → assume mid-year
        except ValueError:
            continue
    if best is None and crawled:
        m = _REL_DATE_RE.search((text or "")[:2000])
        if m:
            n, unit = int(m.group(1)), m.group(2).lower()
            back = n * (7 if unit.startswith("week") else 1 if unit.startswith("day") else 0)
            _take(crawled - _dt.timedelta(days=back), "day")
    return best, prec


def content_recent(url: str, text: str, *, days: int = 120,
                   today: Optional[_dt.date] = None) -> int:
    """1 when the newest date the content mentions falls within the last `days`; else 0. Callers
    use this as a STABLE sort key, so undated candidates keep their relative order."""
    _today = today or _dt.date.today()
    best, _p = content_date(url, text, today=_today)
    return 1 if best and (_today - best).days <= days else 0


def _passes(fresh_at: Optional[_dt.datetime], intent, now: _dt.datetime) -> bool:
    """True if a node confirmed at `fresh_at` is fresh enough for this time-sensitive intent."""
    if fresh_at is None:
        return False                      # never-verified node can't satisfy a freshness demand
    if fresh_at.tzinfo is None:
        fresh_at = fresh_at.replace(tzinfo=_dt.timezone.utc)
    if intent.window_start:
        try:
            ws = _dt.date.fromisoformat(intent.window_start)
            # A FUTURE window ("tomorrow", "this weekend") can never be satisfied by content confirmed in
            # the future — nothing is crawled ahead of time. Cap the bar at TODAY: the freshest possible
            # source for a near-future event is the most RECENT crawl, so require fresh_at >= today, not
            # >= the future event date (which would reject everything → empty results / stale grow churn).
            ws = min(ws, now.date())
            # Fresh enough only if confirmed on/after the (capped) window start.
            return fresh_at.date() >= ws
        except Exception:
            pass
    tol = intent.freshness_tolerance_days
    if tol is None:
        return True
    return (now - fresh_at).days <= float(tol)


async def _fresh_map(qa_ids: list[str]) -> dict[str, Optional[_dt.datetime]]:
    if not qa_ids:
        return {}
    pool = await get_knowledge_pool()
    rows = await pool.fetch(
        "SELECT qa_id::text AS id, "
        "GREATEST(last_verified_at, valid_from, created_at) AS fresh_at "
        "FROM sb_qa_nodes WHERE qa_id = ANY($1::uuid[])", qa_ids)
    return {r["id"]: r["fresh_at"] for r in rows}


def _engaged(intent, cfg_threshold: float) -> bool:
    return bool(intent) and (intent.is_time_sensitive or (intent.qdf or 0.0) >= cfg_threshold)


# A time-sensitive query ("yesterday's winners") needs a STRONG cached match to be worth serving —
# a barely-above-floor semantic hit (e.g. a nav/schedule scrap at ~0.49) is exactly what should grow
# fresh instead. So for time-sensitive queries we demand a higher confidence than the 0.45 gate.
TS_MIN_CONFIDENCE = 0.62


async def should_bypass_cache(intent, top_qa_id: Optional[str], conf: float = 1.0,
                              qdf_threshold: float = 0.6) -> bool:
    """/brain/search: True → treat the (otherwise matched) top hit as a miss so the grow path runs.
    Bypass when the query is time-sensitive AND either (a) the cached match is weak (low cosine — a
    fresh-intent query deserves a real answer, not a marginal scrap) or (b) the node is stale for the
    resolved date window."""
    if not top_qa_id or not _engaged(intent, qdf_threshold):
        return False
    if getattr(intent, "is_time_sensitive", False) and conf < TS_MIN_CONFIDENCE:
        return True                                    # weak match for a fresh-intent query → grow
    try:
        fm = await _fresh_map([top_qa_id])
        now = _dt.datetime.now(_dt.timezone.utc)
        return not _passes(fm.get(top_qa_id), intent, now)
    except Exception as e:
        logger.warning(f"freshness gate failed (serving cache): {e}")
        return False


async def filter_fresh(ranked: list[str], intent, qdf_threshold: float = 0.6) -> list[str]:
    """Viewer /graph/search: drop stale nodes for a time-sensitive query (order preserved). If this
    empties the list, the viewer's no-result path auto-grows from the web."""
    if not ranked or not _engaged(intent, qdf_threshold):
        return ranked
    try:
        fm = await _fresh_map(ranked)
        now = _dt.datetime.now(_dt.timezone.utc)
        return [qid for qid in ranked if _passes(fm.get(qid), intent, now)]
    except Exception as e:
        logger.warning(f"freshness filter failed (keeping all): {e}")
        return ranked
