"""
Web discovery for query-driven growth (M-E). Provider-agnostic facade. Two providers,
admin-switchable at runtime via sb_settings("grow").search_provider (no redeploy):

  • (Tavily REMOVED from the pipeline — founder 2026-07-23; ledger fields elsewhere are historical.)
                full page text in one call (no separate scrape); =False returns links+snippets
                only and page text comes from Firecrawl (faster discovery, the current default).
  • "searxng" — self-hosted metasearch. FREE link discovery; returns links+snippets only
                (no raw page content), so page text always comes from Firecrawl.

Used only to POPULATE the index on a miss — serving is still from our own brain, not live federation.
"""
from __future__ import annotations

import asyncio
import re
from typing import Any
from urllib.parse import urlsplit

import httpx
from loguru import logger

from config import get_settings
from retrieval import site_lookup

settings = get_settings()

# Defaults mirror routers/billing.py _GROW_DEFAULTS; the live values come from sb_settings("grow").
_SEARCH_DEFAULTS = {"search_provider": settings.sb_search_provider,
                    "searxng_url": settings.searxng_url}


async def _search_cfg() -> dict:
    """Effective provider config from the admin grow settings, falling back to env defaults."""
    try:
        import billing as billing_mod
        return {**_SEARCH_DEFAULTS, **(await billing_mod.get_setting("grow", {}) or {})}
    except Exception:
        return dict(_SEARCH_DEFAULTS)


def available() -> bool:
    """A discovery provider is usable. Permissive gate — the actual provider is chosen per-call in
    discover() from the admin grow setting; if that provider is misconfigured discover() returns []."""
    return bool(settings.searxng_url)


def _host(url: str) -> str:
    try:
        h = (urlsplit(url).hostname or "").lower()
        return h[4:] if h.startswith("www.") else h
    except Exception:
        return ""


def _authority_filter(results: list[dict[str, Any]],
                      exempt_host: str = "") -> list[dict[str, Any]]:
    """Source hygiene applied at discovery, BEFORE any URL becomes a node. Sector-agnostic:
    (1) drop hosts on the admin denylist, (2) drop results below a provider-relevance floor,
    (3) cap results per host so one site can't monopolise a topic. All three are off/lenient by
    default and tuned via config — no sector-specific rules, just keeping junk out of the brain.

    ``exempt_host`` (set only when the QUERY IS a URL on that host) skips the per-domain cap for
    that one host: "one site can't monopolise a topic" is right for a keyword query and exactly
    wrong when the user pasted that site's own link. The denylist and score floor still apply."""
    deny = [d.strip().lower() for d in (settings.sb_discover_denylist or "").split(",") if d.strip()]
    floor = float(settings.sb_discover_min_score or 0.0)
    cap = int(settings.sb_discover_max_per_domain or 0)
    exempt = (exempt_host or "").lower().lstrip(".")
    # Highest-relevance first so the per-domain cap keeps each site's best pages.
    ordered = sorted(results, key=lambda r: float(r.get("score") or 0.0), reverse=True)
    seen: dict[str, int] = {}
    kept: list[dict[str, Any]] = []
    for r in ordered:
        host = _host(r.get("url") or "")
        if deny and host and any(d in host for d in deny):
            continue
        if floor > 0 and float(r.get("score") or 0.0) < floor:
            continue
        if exempt and host and (host == exempt or host.endswith("." + exempt)):
            kept.append(r)
            continue
        if cap > 0 and host:
            if seen.get(host, 0) >= cap:
                continue
            seen[host] = seen.get(host, 0) + 1
        kept.append(r)
    dropped = len(results) - len(kept)
    if dropped:
        logger.info(f"discover authority-filter: kept {len(kept)}/{len(results)} (dropped {dropped})")
    return kept


async def _semantic_rank(query: str, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank discovered results by embedding cosine against the QUERY (one batched call, ~0.5s) and
    drop semantic outliers. This is the sector-agnostic relevance filter lexical rules can't be:
    'good time to book flight tickets from canada to sri lanka' draws CAD→LKR currency-converter
    pages that legitimately share words (canada/lanka) with the query but are off-topic — a term
    guard passes them, an embedding doesn't. Results below 60% of the top score (with a 0.25
    absolute floor) are dropped; the cosine becomes each result's `score`, so downstream
    contribution ranking reflects real relevance instead of raw engine position. Best-effort:
    on any embedding failure the original provider order is returned untouched."""
    if len(results) < 3 or not (query or "").strip():
        return results
    try:
        import asyncio as _aio
        from clients import embeddings
        texts = [f"{(r.get('title') or '').strip()}. {(r.get('content') or '').strip()[:300]}"
                 for r in results]
        qv, vecs = await _aio.gather(embeddings.embed_query(query),      # LRU-cached → often instant
                                     embeddings.embed_documents(texts))
        if not qv or not vecs or len(vecs) != len(texts):
            return results
        qn = sum(x * x for x in qv) ** 0.5 or 1.0
        sims: list[float] = []
        for v in vecs:
            vn = sum(x * x for x in v) ** 0.5 or 1.0
            sims.append(sum(a * b for a, b in zip(qv, v)) / (qn * vn))
        top = max(sims)
        floor = max(0.25, 0.60 * top)
        ranked = sorted(zip(results, sims), key=lambda p: p[1], reverse=True)
        kept = [({**r, "score": round(s, 4)}) for r, s in ranked if s >= floor]
        if len(kept) < len(results):
            logger.info(f"discover semantic-rank: kept {len(kept)}/{len(results)} "
                        f"(top {top:.2f}, floor {floor:.2f})")
        return kept or results          # never return empty because of our own filter
    except Exception as e:
        logger.warning(f"discover semantic-rank skipped: {e}")
        return results


# value: (stored_at, results, k_requested). k is carried because the memo is shared across callers
# that want different counts — see _memo_ok.
_DISCOVER_MEMO: dict[tuple, tuple[float, list[dict[str, Any]], int]] = {}
_DISCOVER_INFLIGHT: dict[tuple, tuple[Any, int]] = {}
_DISCOVER_MEMO_TTL = 90.0

# How long the fan-out waits for ALL sources. SearXNG lands ~2s and google ~0.5s; the browser
# rung renders in ~5s, and a cold search should not be paced by its slowest optional source.
FANOUT_DEADLINE_S = 6.0

# Last-seen engine failures, keyed by query prefix. Small and best-effort — this exists to get
# the reasons into the log, not to be a data structure anyone depends on.
_LAST_UNRESPONSIVE: dict[str, list] = {}


def _memo_key(query: str, country: str, fast: bool, rank: bool = True) -> tuple:
    """max_results is deliberately NOT in the key — a caller wanting 20 should be served from a memo
    holding 30 rather than fetching again. The count is enforced separately by _memo_ok, so that
    sharing can never work the WRONG way round and hand a 30-result caller a 5-result fetch."""
    # `rank` is part of the key. An UNRANKED fetch must never be served to a caller that asked
    # for ranking: the research path depends on _semantic_rank both to order results and to drop
    # off-topic ones, so handing it spy's unranked set would silently degrade ingestion quality.
    return ((query or "").strip().lower(), (country or "").strip().lower(), bool(fast), bool(rank))


def _memo_ok(k_have: int, k_want: int | None) -> bool:
    """Is a cached/in-flight fetch of k_have URLs enough for a caller asking for k_want?

    This guard is here because its absence shipped: the early speculative call defaulted to the
    smaller `sb_growth_max_results`, the grow asked for `enriched_results` (30), the key matched,
    and the grow was handed 5 URLs. Discovery silently narrowed ~6x on every cold call and the
    only visible symptom was fewer results — which reads as a thin web, not a bug."""
    return k_want is None or k_have >= k_want


def start_speculative(query: str, country: str = "", fast: bool = False,
                      max_results: int | None = None, rank: bool = True) -> None:
    """Begin discovery WITHOUT waiting for it, so it overlaps corpus retrieval instead of queuing
    behind it. Fire-and-forget: the caller never awaits this task — whoever calls discover() next
    with the same key joins it. Free to call on a query that turns out to be warm; SearXNG is
    self-hosted, so the only cost of a discarded speculative call is its own bandwidth."""
    import asyncio as _aio
    try:
        loop = _aio.get_running_loop()
    except RuntimeError:
        return
    _k = _memo_key(query, country, fast, rank)
    _want = max(1, int(max_results)) if max_results else None
    _hit = _DISCOVER_MEMO.get(_k)
    if _hit and (loop.time() - _hit[0]) < _DISCOVER_MEMO_TTL and _memo_ok(_hit[2], _want):
        return
    _cur = _DISCOVER_INFLIGHT.get(_k)
    if _cur is not None and not _cur[0].done() and _memo_ok(_cur[1], _want):
        return
    # _discover_raw, NEVER discover(). The task must not re-enter the wrapper below, or it finds
    # ITSELF registered here and awaits its own completion — a deadlock that presents as discovery
    # simply never returning. The wrapper exists for callers joining this work; the task IS it.
    task = loop.create_task(_discover_raw(query, max_results=_want, country=country, fast=fast,
                                          rank=rank))
    _DISCOVER_INFLIGHT[_k] = (task, _want or 0)
    task.add_done_callback(lambda t: _DISCOVER_INFLIGHT.pop(_k, None))
    # Retrieve the exception if nobody joins, so a failed speculative call is not logged by the
    # loop as "exception was never retrieved".
    task.add_done_callback(lambda t: t.cancelled() or t.exception())


async def discover(query: str, max_results: int | None = None,
                   country: str = "", fast: bool = False,
                   rank: bool = True) -> list[dict[str, Any]]:
    """Return [{url, title, content, raw_content, score}] for a query, or [] if unavailable.
    Discovery is lean SearXNG — SAME for frontend and API. Tavily removed 2026-07-23, Serper
    removed 2026-08-08. `fast` is accepted for signature compat but ignored. `content` = short
    snippet; the grow path fetches full page text via Firecrawl downstream.

    Memoised for 90s and de-duplicated in flight: the cold path now starts discovery up front
    (see start_speculative) and the grow calls this again moments later. Both must be ONE fetch."""
    import asyncio as _aio
    _k = _memo_key(query, country, fast, rank)
    _loop = _aio.get_running_loop()
    _hit = _DISCOVER_MEMO.get(_k)
    if _hit and (_loop.time() - _hit[0]) < _DISCOVER_MEMO_TTL and _memo_ok(_hit[2], max_results):
        _r = _hit[1]
        logger.info(f"discover: memo hit ({len(_r)} results) '{query[:40]}'")
        return _r[:max_results] if max_results else _r
    _cur = _DISCOVER_INFLIGHT.get(_k)
    if _cur is not None and not _cur[0].done() and _memo_ok(_cur[1], max_results):
        _fut = _cur[0]
        logger.info(f"discover: joining discovery already in flight '{query[:40]}'")
        try:
            # shield: if THIS caller is cancelled (client hung up, timeout), the shared fetch must
            # survive for whoever else is waiting on it.
            _r = await _aio.shield(_fut)
            return _r[:max_results] if max_results else _r
        except Exception:
            pass                                   # fall through and fetch it ourselves
    return await _discover_raw(query, max_results=max_results, country=country, fast=fast,
                               rank=rank)


async def _discover_raw(query: str, max_results: int | None = None,
                        country: str = "", fast: bool = False,
                        rank: bool = True) -> list[dict[str, Any]]:
    """The actual discovery. No memo, no in-flight join — see discover() and start_speculative()."""
    import asyncio as _aio
    cfg = await _search_cfg()
    k = max_results or settings.sb_growth_max_results
    # PASTED LINK → the site IS the query (2026-07-25). A URL query goes down its own path: fetch
    # the site itself, seed its own pages ahead of anything an engine returns, and exempt its host
    # from the per-domain cap + the lexical guard. Without this the keyword pipeline filters a site
    # OUT OF ITS OWN QUERY whenever the domain is a concatenation ("teacherscafeteria" never
    # appears in a page titled "Teachers Cafeteria"), and the cap of 2 stops it leading regardless.
    site_url = site_lookup.parse_url_query(query)
    if site_url:
        return await _discover_site(site_url, k, cfg, country)
    # Discovery is SearXNG, and only SearXNG. Tavily was removed 2026-07-23; Serper is removed
    # here (founder 2026-08-08: "we no more using serper"). It had survived as a starved backstop
    # that fired only when SearXNG came back under a bad-window floor — but a backstop nobody
    # intends to pay for is just an unbilled surprise: measured live the day it was removed, a
    # single cold query spent 3982ms in the serper leg AND billed for it. The bad-window case
    # now degrades to thin discovery, which the grow already reports honestly, rather than to a
    # provider we are not on. (Google-via-headless-browser was tested and rejected 2026-07-23 —
    # it serves an anti-bot interstitial to our render tier too.)
    import time as _t
    _t0 = _t.monotonic()
    # FAN OUT TO EVERY SOURCE AT ONCE. SearXNG alone was the whole pool, and its own
    # `unresponsive_engines` shows brave rate-limited and startpage CAPTCHA'd on essentially
    # every call — so a "discovery" was usually DuckDuckGo by itself, ~15-20 candidates for 10
    # slots. That is why result tails were padding: there was nothing better to promote.
    #
    # Parallel, so wall time is the SLOWEST source rather than their sum, and each fails closed
    # independently — a dead source costs its own yield and nothing else.
    _srcs: dict[str, "_aio.Task"] = {
        "searxng": _aio.create_task(_discover_searxng(query, k, cfg, country=country, lean=True)),
    }
    try:
        from clients import serp_google as _sg
        _srcs["google"] = _aio.create_task(_sg.fetch(query, limit=max(10, k // 2)))
    except Exception:
        pass
    try:
        from clients import serp_browser as _sb
        _srcs["browser"] = _aio.create_task(_sb.fetch_all(query, limit_per_engine=max(10, k // 2)))
    except Exception:
        pass

    # A deadline, not a per-source timeout: the browser rung renders in ~5s and must not decide
    # how long a cold search takes. Whatever has landed is what we use; stragglers are cancelled.
    _done, _pending = await _aio.wait(set(_srcs.values()), timeout=FANOUT_DEADLINE_S)
    for _t_pending in _pending:
        _t_pending.cancel()

    out: list[dict[str, Any]] = []
    _seen_u: set[str] = set()
    _yield: dict[str, int] = {}
    for _name, _task in _srcs.items():
        if _task not in _done:
            _yield[_name] = -1              # -1 = did not finish inside the deadline
            continue
        try:
            _items = _task.result() or []
        except Exception as _e:
            _yield[_name] = -2              # -2 = failed
            logger.warning(f"discover: source {_name} failed: {type(_e).__name__}")
            continue
        _kept = 0
        for _it in _items:
            _u = (_it.get("url") or "").strip().rstrip("/")
            if not _u or _u in _seen_u:
                continue
            _seen_u.add(_u)
            out.append(_it)
            _kept += 1
        _yield[_name] = _kept
    _t_sx = _t.monotonic()
    # THE EXPENSIVE LEG. _semantic_rank embeds every discovery snippet through the provider —
    # measured at 5,572ms of a 7,314ms cold call while searxng itself took 1,741ms. Callers that
    # do their own relevance work (spy applies a mandatory-term gate and its own fusion straight
    # afterwards) are paying seconds for an ordering they then override.
    ranked = (await _semantic_rank(query, _authority_filter(out)) if rank
              else _authority_filter(out))
    # Per-source yield, always. Every source here fails SILENTLY — HTTP 200, zero results, no
    # error — which is how brave stayed dead for months unnoticed. This line is the only place
    # a dying source announces itself.
    logger.info(f"discover sources: {_yield} -> {len(out)} unique '{query[:40]}'")
    _unresp = _LAST_UNRESPONSIVE.get(query[:80])
    if _unresp:
        # Every engine that failed, by name and reason. This field is in every SearXNG response
        # and was never read — it is how brave ('too many requests') and startpage ('CAPTCHA')
        # stayed dead for months while discovery quietly ran on DuckDuckGo alone.
        logger.warning(f"searxng unresponsive: {_unresp}")
    logger.info(f"discover stages: fanout {(_t_sx-_t0)*1000:.0f}ms "
                f"+rank {(_t.monotonic()-_t_sx)*1000:.0f}ms = {(_t.monotonic()-_t0)*1000:.0f}ms "
                f"({len(ranked)} results) '{query[:40]}'")
    if ranked:
        # Only a non-empty result is worth memoising: caching a transient upstream failure for 90s
        # would turn one bad SearXNG window into a minute and a half of honest-but-wrong misses.
        _DISCOVER_MEMO[_memo_key(query, country, fast, rank)] = (
            _aio.get_running_loop().time(), ranked, int(k))
        if len(_DISCOVER_MEMO) > 512:
            for _old in sorted(_DISCOVER_MEMO, key=lambda x: _DISCOVER_MEMO[x][0])[:128]:
                _DISCOVER_MEMO.pop(_old, None)
    return ranked


async def _discover_site(site_url: str, k: int, cfg: dict, country: str = "") -> list[dict[str, Any]]:
    """Discovery for a PASTED LINK. Order: the site itself → its own pages → the rest of the web's
    coverage of that host (its socials, listings, reviews). The site's own results never go through
    the semantic re-rank: a homepage does not have to look 'relevant' to a URL string to be the
    answer to it. Web results still get the full hygiene pass, only with the target host exempted
    from the per-domain cap so its own pages aren't capped at 2 on their own query.

    A domain that doesn't resolve returns whatever the WEB knows about that name (its socials,
    directory listings) rather than nothing — the caller surfaces the dead-domain notice."""
    host = site_lookup.host_of(site_url)
    prof = await site_lookup.profile(site_url)
    own = site_lookup.seed_sources(prof or {})
    if own:
        logger.info(f"discover: pasted-link mode for {host} — {len(own)} own pages seeded")
    else:
        logger.info(f"discover: pasted-link mode for {host} — site unreachable "
                    f"({(prof or {}).get('reason') or 'unknown'}), falling back to web coverage")
    # What the web says about this host. The bare host string is the highest-signal query here
    # (it appears verbatim in directory listings, social bios and link pages), and the lexical
    # guard is relaxed because for THIS query a hit doesn't have to repeat the domain token.
    web: list[dict[str, Any]] = []
    try:
        web = await _discover_searxng(host, max(6, k), cfg, country=country, lean=True,
                                      relax_guard=True)
    except Exception as e:
        logger.warning(f"discover site: searxng leg failed for {host}: {e}")
    web = _authority_filter(web, exempt_host=host)
    seen = {(r.get("url") or "").rstrip("/") for r in own}
    merged = list(own)
    # Engine scores are POSITIONAL (top hit ≈ 1.0), which would tie the site's own homepage. Rescale
    # every web result strictly below the own-page floor (0.70) so the thing the user actually
    # pasted always leads the card list, with the web's coverage of it underneath. Relative order
    # within the web leg is preserved.
    for i, r in enumerate(web):
        u = (r.get("url") or "").rstrip("/")
        if not u or u in seen:
            continue
        seen.add(u)
        merged.append({**r, "score": round(max(0.10, 0.68 - i * 0.01), 4)})
    return merged[:max(k, len(own))]


# Country-targeted google variants defined in searxng/settings.yml (disabled there, invoked
# explicitly): each rides a mobile proxy pool exiting in that country, so Google's
# geo-bias matches the SEARCHING USER. Countries not listed fall back to the default mix, whose
# `google` engine is pinned to the CA pool (majority user base; the US pool exits on hosting ASNs
# that Google CAPTCHAs, so US rides CA too). Keep in sync with the settings.yml engine list.
# Hyphen names: the 2026.6 searxng image refuses engine names containing "_".
_PROXIED_GOOGLE_CC = {"gb": "google-gb", "in": "google-in",
                      "au": "google-au", "de": "google-de"}
# The default-mix engines, restated for explicit engines= calls (passing engines= disables the
# default mix, so the direct engines must be named alongside the country google).
_DIRECT_ENGINES = "brave,duckduckgo,bing"

# SearXNG `language` locale for the searching user's country — the engine-agnostic half of
# geo-bias (bing → mkt, ddg → kl, brave → country), and the ONLY one the lean path gets, since
# lean bypasses the country google variants. Without it every engine defaults US and "play
# schools in Findlay Creek" from Ottawa resolves to Findlay, Ohio (founder 2026-08-16). Majority
# non-English markets get their own locale (that IS the Google.de behaviour); everything else
# rides en-<CC>, which the engines treat as region-first ("English results for this country").
_CC_LOCALE = {"de": "de-DE", "fr": "fr-FR", "es": "es-ES", "it": "it-IT", "nl": "nl-NL",
              "br": "pt-BR", "pt": "pt-PT", "jp": "ja-JP", "kr": "ko-KR", "cn": "zh-CN",
              "tw": "zh-TW", "ru": "ru-RU", "tr": "tr-TR", "pl": "pl-PL", "mx": "es-MX",
              "ar": "es-AR", "cl": "es-CL", "co": "es-CO", "se": "sv-SE", "no": "nb-NO",
              "fi": "fi-FI", "dk": "da-DK", "gr": "el-GR", "th": "th-TH", "vn": "vi-VN",
              "id": "id-ID", "sa": "ar-SA"}


def _locale_for_cc(country: str) -> str:
    cc = (country or "").strip().lower()
    if not cc or len(cc) != 2 or not cc.isalpha():
        return ""
    return _CC_LOCALE.get(cc, f"en-{cc.upper()}")

# Function words excluded from the lexical guard's query terms: matching only "from"/"with" says
# nothing about relevance, and dictionary pages match them for free.
_GUARD_STOP = {"from", "with", "what", "when", "where", "which", "this", "that", "your",
               "their", "them", "then", "than", "have", "does", "been", "will", "would",
               "should", "could", "about", "into", "over", "near", "some", "much", "many"}


async def _searxng_page(client: httpx.AsyncClient, base: str, query: str, pageno: int,
                        engines: str = "", language: str = "") -> list[dict[str, Any]]:
    """One SearXNG results page as raw {url, title, content} dicts (no scoring — merged caller scores)."""
    params = {"q": query, "format": "json", "safesearch": "0"}
    if engines:
        # `categories` is a UNION with `engines`, not a filter (searx/webadapter.py: if an
        # explicit engine list AND query_categories are present, the category's engines are
        # ADDED). Sending both stopped SearXNG merging bing and duckduckgo agreement into single
        # results: measured on this instance, same query — with categories 20 results and
        # multi-engine agreement 0; without, 10 results with agreement 10. Cross-engine agreement
        # is the strongest free relevance signal there is and we were discarding it to receive
        # twice as many weaker rows.
        params["engines"] = engines
    else:
        params["categories"] = "general"
    if language:
        params["language"] = language
    if pageno > 1:
        params["pageno"] = str(pageno)
    r = await client.get(f"{base}/search", params=params, headers={"Accept": "application/json"})
    r.raise_for_status()
    _payload = r.json()
    _u = _payload.get("unresponsive_engines") or []
    if _u:
        _LAST_UNRESPONSIVE[query[:80]] = _u
        if len(_LAST_UNRESPONSIVE) > 256:
            _LAST_UNRESPONSIVE.clear()
    out = []
    for it in (_payload.get("results") or []):
        url = (it.get("url") or "").strip()
        if url:
            out.append({"url": url, "title": (it.get("title") or "").strip(),
                        "content": (it.get("content") or "").strip()})
    return out


async def _discover_searxng(query: str, k: int, cfg: dict, country: str = "",
                            lean: bool = False, relax_guard: bool = False) -> list[dict[str, Any]]:
    """SearXNG JSON API. FREE metasearch over many engines; returns links + short snippets only (no
    raw page content — Firecrawl supplies page text downstream). Score is positional (best first), since
    engine scores aren't comparable across engines. A healthy call merges many engines into ~25-30
    de-duped hits — but when upstream engines flake (rate-limits/CAPTCHAs can leave a single engine
    responding), one page comes back with ~10 hits. THIN-RESULT RESILIENCE: pages 1 and 2 are
    fetched CONCURRENTLY and merged (URL-deduped), so a flaking-engine window costs the same wall
    clock as a healthy one; if discovery is still thin, discover() fires its Serper backstop.

    ``country`` (ISO code of the SEARCHING user, resolved from their IP) swaps the default-mix google
    (US proxy pool) for the matching country-pool variant, so Google's geo-bias follows the user."""
    base = (cfg.get("searxng_url") or settings.searxng_url or "").strip().rstrip("/")
    if not base:
        logger.warning("web_search.discover: searxng selected but no searxng_url configured")
        return []
    if lean:
        # Lean = the direct free engines only. (This branch used to exist because Serper supplied
        # google; with Serper gone, `lean` is simply the engine set discovery runs.)
        engines = _DIRECT_ENGINES
    else:
        variant = _PROXIED_GOOGLE_CC.get((country or "").strip().lower())
        engines = f"{_DIRECT_ENGINES},{variant}" if variant else ""   # "" → default mix (google via CA pool)
    results: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    # Relevance guard, applied to EVERY merged result: an engine under query relaxation returns
    # junk keyed on one token of a long query, or on a related concept — bing turns "what causes
    # bread dough to not rise" into "CAUSE Definition & Meaning" + flour-brand pages, mojeek turned
    # "…keep sourdough…" into Google Keep. Such junk always shares ≤1 term with the query, while a
    # genuine hit's title+snippet shares 2+ (for queries with 3+ meaningful terms). Filtering junk
    # ALSO shrinks a relaxed page 1 below the thin floors, so the page-2/Tavily fallbacks replace
    # it with real coverage instead of it silently becoming permanent nodes.
    qterms = {w for w in re.findall(r"[a-z0-9]{4,}", query.lower())} - _GUARD_STOP
    need = 2 if len(qterms) >= 3 else (1 if qterms else 0)
    # relax_guard: the query is a HOST, not a phrase. A page about that site legitimately never
    # repeats the concatenated domain token ("Teachers Cafeteria" vs "teacherscafeteria"), so the
    # guard would delete precisely the results we asked for. Hygiene still runs downstream.
    if relax_guard:
        need = 0

    def _merge(items: list[dict[str, Any]]) -> None:
        for it in items:
            u = (it.get("url") or "").rstrip("/")
            if not u or u in seen_urls:
                continue
            if need:
                hay = f"{it.get('title') or ''} {it.get('content') or ''}".lower()
                if sum(1 for t in qterms if t in hay) < need:
                    continue
            seen_urls.add(u)
            results.append(it)

    # Page 2 (free) tops up a thin page 1 — the brave-suspended case leaves bing+ddg ≈ 10-11 hits;
    # ddg/bing page 2 stays mostly on-topic and the guard drops the drift.
    thin_page = max(8, k // 2)
    # SPECULATIVE, NOT SEQUENTIAL (latency, founder 2026-08-08 "speed up enter → results"). The
    # old shape fetched page 1 (~2s), THEN decided, THEN fetched page 2 (~2s) — 3.7-4.2s on
    # exactly the rare/thin queries that need growth most. Firing page 2 unconditionally alongside
    # page 1 fixed those but cost ~1.5s on rich queries, because both pages hit the same three
    # engines through the same proxy pool and contend (measured: p1-only 1.8s → 3.7s with an
    # always-on p2). So: page 2 goes out WITH page 1 and is CANCELLED the moment page 1 proves
    # rich enough. Thin queries pay one round trip instead of two; rich queries pay nothing but a
    # few aborted engine fetches. Deciding first and fetching second is the one option that can
    # never be fast.
    # Region bias for EVERY engine, lean included: the searching user's country becomes the
    # SearXNG locale, so each engine applies its own geo-bias the way Google does for its users.
    # Soft signal only — it re-weights results, it never rewrites the query text (no Paris,
    # Ontario trap from appending "Canada" to "restaurants in paris").
    language = _locale_for_cc(country)
    try:
        async with httpx.AsyncClient(timeout=20.0, follow_redirects=True) as client:
            p2 = asyncio.create_task(_searxng_page(client, base, query, 2, engines=engines,
                                                   language=language))
            try:
                _merge(await _searxng_page(client, base, query, 1, engines=engines,
                                           language=language))
            except Exception as e:
                logger.error(f"searxng page 1 failed: {e}")
                # An unrecognized locale makes SearXNG 400 the whole request — retry once
                # unlocalized so a bad/unsupported country code degrades to global results,
                # never to zero discovery.
                if language:
                    p2.cancel()
                    try:
                        await p2            # reap the abort inside the client's lifetime
                    except (asyncio.CancelledError, Exception):   # CancelledError is a BaseException
                        pass
                    language = ""
                    p2 = asyncio.create_task(_searxng_page(client, base, query, 2, engines=engines))
                    try:
                        _merge(await _searxng_page(client, base, query, 1, engines=engines))
                    except Exception as e2:
                        logger.error(f"searxng page 1 retry (no locale) failed: {e2}")
            _n1 = len(results)
            if _n1 >= thin_page:
                p2.cancel()                            # page 1 carried it — stop paying for page 2
            try:
                # Awaited either way, INSIDE the client's lifetime: a still-in-flight request
                # whose client has closed under it is how you get spurious transport errors.
                # On the cancel path this returns as soon as the abort lands (no wall clock).
                _merge(await p2)
            except asyncio.CancelledError:
                pass
            except Exception as e:
                logger.warning(f"searxng page 2 failed: {e}")
            logger.info(f"searxng pages: p1 {_n1} +p2 {len(results)-_n1} = {len(results)}")
    except Exception as e:
        logger.error(f"searxng discover failed: {e}")
    n = max(1, min(len(results), k))
    return [{"url": it["url"], "title": it.get("title") or "",
             "content": it.get("content") or "",
             "raw_content": (it.get("raw_content") or ""),          # SearXNG never returns page text
             "score": round((n - i) / n, 4)}                        # positional: best result → highest
            for i, it in enumerate(results[:k])]
