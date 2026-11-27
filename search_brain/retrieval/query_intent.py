"""
Query understanding — temporal intent + relative-date resolution (the "not-dumb-about-time" layer).

This is what lets standard search tell "today's FIFA game" from "yesterday's FIFA game" and decide
whether a cached node is still fresh enough or a NEW search is needed (Google's Query-Deserves-
Freshness, QDF). It is FREE for everyone (anonymous included):

  • RULES FIRST (this is all that runs by default): pure-Python regex temporal markers + relative-date
    math anchored to TODAY (SUTime-style). Zero model cost, <1ms. Handles today/tomorrow/yesterday/
    this-week/latest/2026/explicit-dates — the cases that cause the stale-result bug.
  • LLM FALLBACK (built, DEFAULT OFF via sb_settings("query_intent").llm_fallback): for AMBIGUOUS
    implicit-recency queries ("FIFA game" with no time word), a server-funded cheap model
    (billing.query_intent_plan → Qwen3-235B by default) judges intent + resolves the date, with today's
    date injected as the anchor. Rules-gated (fires only on the minority), Redis-cached per-day, per-IP
    capped. Never the paid LLM gate — server-funded like grow.

Returns a QueryIntent the search path uses to (a) bias ranking toward fresh nodes, (b) bypass a stale
cache and force a fresh grow (retrieval/freshness.py), and (c) optionally write a date-aware answer.
Sector-agnostic: only universal temporal expressions, no domain/entity rules.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
from dataclasses import dataclass, asdict
from typing import Optional

from loguru import logger

import billing as billing_mod
from clients.llm_provider import generate_json

QUERY_INTENT_DEFAULTS = {
    "enabled": True,             # master switch for the whole layer (rules included)
    "llm_fallback": False,       # use the server-funded cheap model for ambiguous queries (default OFF)
    "model_provider": None,      # None → inherit query_intent_plan default (deepinfra)
    "model": None,               # None → Qwen/Qwen3-235B-A22B-Instruct-2507
    "qdf_grow_threshold": 0.6,   # qdf at/above which a stale cache is bypassed → fresh grow
    "tolerance_days": {"time_sensitive": 1, "informational": 30, "navigational": 365, "evergreen": None},
    "llm_fallback_daily_cap_per_ip": 50,
    "cache_ttl_seconds": 21600,  # 6h; the cache key includes today's date so relative dates roll over
}

_MONTHS = {m.lower(): i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"], 1)}
for _m, _i in list(_MONTHS.items()):
    _MONTHS[_m[:3]] = _i   # jan, feb, …

# Universal temporal markers (NO sector/entity words) with a QDF weight each.
_MARKERS = [
    # day words tolerate possessive/plural: today, today's, todays, tonight's, tomorrows, …
    (re.compile(r"\b(today|tonight|this (?:morning|afternoon|evening))'?s?\b", re.I), 1.0, "today"),
    (re.compile(r"\btomorrow'?s?\b", re.I), 1.0, "tomorrow"),
    (re.compile(r"\byesterday'?s?\b", re.I), 1.0, "yesterday"),
    (re.compile(r"\b(right now|currently|live|breaking)\b", re.I), 0.9, "now"),
    (re.compile(r"\b(latest|current|newest|now|recent(?:ly)?|up[- ]?to[- ]?date|so far)\b", re.I), 0.8, "latest"),
    (re.compile(r"\bthis (week|month|year)\b", re.I), 0.7, "this_period"),
    (re.compile(r"\b(last|past) (week|month|night|year|\d+\s+(?:days?|weeks?|months?))\b", re.I), 0.7, "last_period"),
    (re.compile(r"\b(next|upcoming|this) (week|month|game|match|episode|release)\b", re.I), 0.7, "next_period"),
    (re.compile(r"\bin (\d+)\s+(days?|weeks?)\b", re.I), 0.6, "in_n"),
    # EVENT language — "what happened to X", "X's downfall/collapse/slump" is implicitly
    # recency-seeking (Google treats these as news queries). Weighted 0.55: BELOW the 0.6
    # time-sensitive threshold, so it biases ranking toward fresh nodes (steep decay fires only
    # when the corpus also shows a recent ingest spike on the topic — see hybrid._curation_boosts)
    # without triggering the strict TS floors/date windows that would empty genuinely historical
    # queries ("what happened at pompeii"). Event vocabulary is sector-agnostic.
    (re.compile(r"\bwhat(?:'?s| is| has)? happen(?:ed|ing)\b", re.I), 0.55, "event"),
    (re.compile(r"\b(downfall|collapse|slump|crisis|meltdown|turmoil|debacle|downturn|freefall)\b", re.I),
     0.55, "event"),
    (re.compile(r"\bwhy (?:is|are|did|do|does|has|have)\b.{0,60}\b(?:los(?:e|ing|t)|fail(?:ed|ing)?|"
                r"strug(?:gle|gling)|declin(?:e|ing)|crash(?:ed|ing)?)", re.I), 0.55, "event"),
]
_YEAR = re.compile(r"\b(20\d{2})\b")
# "June 23", "23 June", "June 23 2026", "2026-06-23", "06/23/2026"
_DATE_MDY = re.compile(r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:,?\s+(20\d{2}))?\b")
_DATE_DMY = re.compile(r"\b(\d{1,2})\s+([A-Za-z]{3,9})\.?(?:,?\s+(20\d{2}))?\b")
_DATE_ISO = re.compile(r"\b(20\d{2})-(\d{1,2})-(\d{1,2})\b")
_DATE_SLASH = re.compile(r"\b(\d{1,2})/(\d{1,2})/(20\d{2})\b")


@dataclass
class QueryIntent:
    intent_type: str = "informational"        # time_sensitive | informational | navigational
    is_time_sensitive: bool = False
    qdf: float = 0.0                           # 0..1 Query-Deserves-Freshness
    freshness_tolerance_days: Optional[float] = None
    window_start: Optional[str] = None         # ISO date (resolved, anchored to today) or None
    window_end: Optional[str] = None
    normalized_terms: str = ""                 # query with relative phrases → absolute dates (for grow)
    source: str = "rules"                      # rules | llm | cache | off

    def to_dict(self) -> dict:
        return asdict(self)


def _week_bounds(d: _dt.date, offset_weeks: int = 0) -> tuple[_dt.date, _dt.date]:
    monday = d - _dt.timedelta(days=d.weekday()) + _dt.timedelta(weeks=offset_weeks)
    return monday, monday + _dt.timedelta(days=6)


def _month_bounds(d: _dt.date) -> tuple[_dt.date, _dt.date]:
    first = d.replace(day=1)
    nxt = (first.replace(day=28) + _dt.timedelta(days=4)).replace(day=1)
    return first, nxt - _dt.timedelta(days=1)


def _parse_explicit_date(q: str, today: _dt.date) -> Optional[tuple[_dt.date, _dt.date]]:
    """Absolute date in the query → (day, day). Year defaults to the current year."""
    m = _DATE_ISO.search(q)
    if m:
        try:
            return (_dt.date(int(m[1]), int(m[2]), int(m[3])),) * 2
        except ValueError:
            pass
    m = _DATE_SLASH.search(q)
    if m:
        try:
            return (_dt.date(int(m[3]), int(m[1]), int(m[2])),) * 2
        except ValueError:
            pass
    for rx, mo_i, day_i in ((_DATE_MDY, 1, 2), (_DATE_DMY, 2, 1)):
        m = rx.search(q)
        if m:
            mo = _MONTHS.get(m[mo_i].lower())
            if mo:
                try:
                    yr = int(m[3]) if m[3] else today.year
                    d = _dt.date(yr, mo, int(m[day_i]))
                    return (d, d)
                except (ValueError, IndexError):
                    pass
    return None


def _resolve_window(q: str, today: _dt.date) -> tuple[Optional[tuple[_dt.date, _dt.date]], Optional[str]]:
    """Return (window, kind) for the first temporal expression found, anchored to `today`."""
    ql = q.lower()
    if re.search(r"\btoday'?s?\b|\btonight'?s?\b|this (morning|afternoon|evening)", ql):
        return (today, today), "today"
    if re.search(r"\btomorrow'?s?\b", ql):
        d = today + _dt.timedelta(days=1); return (d, d), "tomorrow"
    if re.search(r"\byesterday'?s?\b", ql):
        d = today - _dt.timedelta(days=1); return (d, d), "yesterday"
    m = re.search(r"\b(last|past) (\d+)\s+(days?|weeks?|months?)\b", ql)
    if m:
        n = int(m[2]); unit = m[3]
        days = n * (7 if unit.startswith("week") else 30 if unit.startswith("month") else 1)
        return (today - _dt.timedelta(days=days), today), "last_n"
    if re.search(r"\bthis week\b", ql):
        return _week_bounds(today), "this_week"
    if re.search(r"\b(last|past) week\b", ql):
        return _week_bounds(today, -1), "last_week"
    if re.search(r"\bnext week\b", ql):
        return _week_bounds(today, 1), "next_week"
    if re.search(r"\bthis month\b", ql):
        return _month_bounds(today), "this_month"
    if re.search(r"\bthis year\b", ql):
        return (_dt.date(today.year, 1, 1), _dt.date(today.year, 12, 31)), "this_year"
    expl = _parse_explicit_date(q, today)
    if expl:
        return expl, "explicit"
    m = _YEAR.search(q)
    if m:
        y = int(m[1]); return (_dt.date(y, 1, 1), _dt.date(y, 12, 31)), "year"
    return None, None


def _rules(query: str, today: _dt.date, tol: dict) -> QueryIntent:
    qi = QueryIntent(source="rules")
    qdf = 0.0
    for rx, w, _kind in _MARKERS:
        if rx.search(query):
            qdf = max(qdf, w)
    window, _wk = _resolve_window(query, today)
    if window:
        qdf = max(qdf, 0.6)
    qi.qdf = qdf
    qi.is_time_sensitive = qdf >= 0.6
    qi.intent_type = "time_sensitive" if qi.is_time_sensitive else "informational"
    if window:
        qi.window_start, qi.window_end = window[0].isoformat(), window[1].isoformat()
        # normalized terms: drop the relative phrase, append the concrete anchor date(s) for grow discovery
        nt = re.sub(r"\b((today|tonight|tomorrow|yesterday)'?s?|this (week|month|year|morning|afternoon|evening)'?s?|"
                    r"(last|past|next) (week|month|year))\b", "", query, flags=re.I).strip()
        anchor = window[0].isoformat() if window[0] == window[1] else f"{window[0].isoformat()} to {window[1].isoformat()}"
        qi.normalized_terms = re.sub(r"\s{2,}", " ", f"{nt} {anchor}").strip()
    else:
        qi.normalized_terms = query.strip()
    cls = "time_sensitive" if qi.is_time_sensitive else "informational"
    qi.freshness_tolerance_days = tol.get(cls)
    return qi


_INTENT_SCHEMA = {
    "type": "object",
    "properties": {
        "is_time_sensitive": {"type": "boolean"},
        "qdf": {"type": "number"},
        "window_start": {"type": "string"},   # ISO date or ""
        "window_end": {"type": "string"},
        "normalized_terms": {"type": "string"},
    },
    "required": ["is_time_sensitive", "qdf"],
}
_LLM_SYSTEM = (
    "You classify a SEARCH QUERY's freshness needs. Decide if answering it well REQUIRES current/recent "
    "information (a sports fixture, news, prices, 'latest X', an evolving situation) vs an evergreen fact. "
    "Resolve any relative dates against the given TODAY. Return STRICT JSON: is_time_sensitive (bool), "
    "qdf (0..1 how much the query demands freshness), window_start/window_end (ISO yyyy-mm-dd or '' if none), "
    "normalized_terms (the query with relative dates replaced by absolute ones, for a web search).")


async def _llm(query: str, today: _dt.date, tenant_id: Optional[str], cfg: dict) -> Optional[QueryIntent]:
    try:
        plan = await billing_mod.query_intent_plan(tenant_id or "", cfg)
        user = (f"TODAY IS {today.isoformat()} ({today:%A}). Resolve relative dates against this anchor.\n\n"
                f"QUERY: {query}")
        obj, _usage = await generate_json(_LLM_SYSTEM, user, max_tokens=200, plan=plan,
                                          response_schema=_INTENT_SCHEMA)
        if not isinstance(obj, dict):
            return None
        qi = QueryIntent(source="llm")
        qi.qdf = max(0.0, min(1.0, float(obj.get("qdf") or 0.0)))
        qi.is_time_sensitive = bool(obj.get("is_time_sensitive")) or qi.qdf >= 0.6
        qi.intent_type = "time_sensitive" if qi.is_time_sensitive else "informational"
        ws, we = (obj.get("window_start") or "").strip(), (obj.get("window_end") or "").strip()
        qi.window_start = ws or None
        qi.window_end = we or ws or None
        qi.normalized_terms = (obj.get("normalized_terms") or query).strip()
        cls = "time_sensitive" if qi.is_time_sensitive else "informational"
        qi.freshness_tolerance_days = (cfg.get("tolerance_days") or {}).get(cls)
        return qi
    except Exception as e:
        logger.warning(f"query_intent LLM fallback failed: {e}")
        return None


async def _cap_ok(ip: str, cap: int) -> bool:
    if cap <= 0:
        return True
    try:
        from clients.redis_client import get_client
        r = get_client()
        if r is None:
            return True
        # No caller IP (background/grow paths never pass one) → a shared 'global' bucket at 10×
        # the per-IP cap. Before this, the empty-ip key silently turned the PER-IP daily cap into
        # a single global 50/day throttle for every caller combined (cost audit 2026-07-25 §9.1).
        bucket = ip or "global"
        limit = cap if ip else cap * 10
        key = f"sb:qicap:{bucket}:{_dt.datetime.utcnow():%Y%m%d}"
        n = await r.incr(key)
        if n == 1:
            await r.expire(key, 90000)
        return int(n) <= limit
    except Exception:
        return True


async def _cache_get(query: str, today: _dt.date) -> Optional[QueryIntent]:
    try:
        from clients.redis_client import get_client
        r = get_client()
        if r is None:
            return None
        raw = await r.get(_cache_key(query, today))
        if raw:
            d = json.loads(raw)
            qi = QueryIntent(**d); qi.source = "cache"
            return qi
    except Exception:
        return None
    return None


async def _cache_put(query: str, today: _dt.date, qi: QueryIntent, ttl: int) -> None:
    try:
        from clients.redis_client import get_client
        r = get_client()
        if r is None:
            return
        await r.set(_cache_key(query, today), json.dumps(qi.to_dict()), ex=max(60, int(ttl)))
    except Exception:
        pass


def _cache_key(query: str, today: _dt.date) -> str:
    h = hashlib.md5((query or "").strip().lower().encode()).hexdigest()[:16]
    return f"sb:qi:{h}:{today.isoformat()}"


async def understand(query: str, *, tenant_id: Optional[str] = None, ip: str = "",
                     now: Optional[_dt.datetime] = None, allow_llm: bool = True) -> QueryIntent:
    """Resolve a query's temporal intent. Rules first (free); server-funded LLM only for ambiguous
    queries when llm_fallback is enabled AND allow_llm is True. Never raises — fails open to a neutral
    (non-time-sensitive) intent so search behaves exactly as before on any error.

    allow_llm=False keeps this 100% rules-only (instant, no network) — used on the INTERACTIVE search
    hot path so a result is never blocked on a ~1-3s model call. The LLM judgement still runs where
    latency is acceptable (the grow path between search↔growth), so explicit temporal queries are
    caught by rules everywhere and ambiguous ones get the model only off the instant path."""
    today = (now or _dt.datetime.now(_dt.timezone.utc)).date()
    try:
        cfg = {**QUERY_INTENT_DEFAULTS, **(await billing_mod.get_setting("query_intent", {}) or {})}
    except Exception:
        cfg = dict(QUERY_INTENT_DEFAULTS)
    if not cfg.get("enabled"):
        return QueryIntent(source="off", normalized_terms=(query or "").strip())

    qi = _rules(query, today, cfg.get("tolerance_days") or {})
    if qi.is_time_sensitive:
        return qi   # rules nailed it — no model needed

    # Ambiguous (rules found no temporal signal) → optional server-funded LLM judgement (off the
    # instant path only — allow_llm gates it out of interactive retrieval).
    if allow_llm and cfg.get("llm_fallback"):
        cached = await _cache_get(query, today)
        if cached is not None:
            return cached
        if await _cap_ok(ip, int(cfg.get("llm_fallback_daily_cap_per_ip", 50))):
            llm = await _llm(query, today, tenant_id, cfg)
            if llm is not None:
                await _cache_put(query, today, llm, int(cfg.get("cache_ttl_seconds", 21600)))
                return llm
    return qi
