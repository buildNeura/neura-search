"""Tool implementations shared by the MCP server (routers/mcp.py) and the REST twins
(routers/dev_api.py). One function per tool; every read path is ZERO-LLM.

Reads run under an ANONYMOUS-STYLE Principal (user_id=None) carrying the key's full
Viewer — permissions scope correctly, but billing.resolve_llm_access can never resolve a
plan, so no server-side LLM is reachable even if the tenant also holds a consumer sub.

`search` (founder capture #43, run-4 P1-2 serving shape): serves through the SAME pipeline
as the workspace viewer (graph_view.graph_search called in-process — coverage-first
ordering, precision/phrase/missing-facet gates, freshness, URL dedup, ≤3-per-domain
diversity, opinion tiers) and returns EVERY result above the relevance threshold by default
(workspace parity, bounded by the plan's api_max_results ceiling) — or exactly top_k when the
developer sets it (suggested dials: 10/20/30/50/75/100), all
under an optional max_context_tokens budget. On a thin result set it GROWS from the web
exactly like the workspace does (same growth graph, same per-tenant daily caps, bounded
wall-clock), then re-serves — grown pages are partitioned and registered as permanent
nodes, so the next caller hits them at near-zero cost. `extractive_answer` serves through
the same search+grow path and composes a zero-LLM cited answer — one call, one cited
answer, never a blank on a merely-new topic. `match` runs the per-facet fan-out PLUS a
combined-clue search, and when the top candidate leaves clues unmatched it grows the web
for exactly those clues (ONE bounded round, same engine + caps as search) before the
unchanged honesty floor — full-coverage warm matches stay deterministic and never grow.
Writes go through graph/contrib.py (explicit, quota-gated, zero-LLM).
"""
from __future__ import annotations

import base64
import binascii
import re
from typing import Any, Optional

from loguru import logger

from auth import Principal
from models import SearchRequest, Viewer
from retrieval import authority as _authority_mod


def _read_principal(viewer: Viewer) -> Principal:
    return Principal(user_id=None, viewer=viewer, is_platform_admin=False)


# Strong refs for early-serve background grows (asyncio tasks with no ref get garbage-collected
# mid-flight); discarded on completion via done-callback.
_BG_GROWS: set = set()

# Serving cache: same query -> same answer is the product's replay guarantee, which makes identical
# repeats CACHEABLE. Key = query|tenant|shape; short TTL so growth-driven changes surface quickly.
# Only successful non-grow responses are cached; grow-on-miss always recomputes.
_SERVE_CACHE: dict = {}
_SERVE_TTL = 120.0
_SERVE_MAX = 512

# Coverage-miss grow cooldown: a query whose top results can't cover every informative term
# fires ONE foreground grow per 30 min (bounded map, same pattern as graph_view._EVENT_REGROW) —
# a term the web genuinely lacks must not re-grow on every call.
_COV_GROWS: dict = {}

# Per-query cooldown for the answer path's thin-topic background fill (API twin of the viewer's
# /graph/grow 30-min cooldown): a topic that settles under 10 results must not re-spend a web
# discovery on EVERY repeat ask. Key = normalized query|tenant; bounded map.
_FILL_COOLDOWN: dict = {}
_FILL_COOLDOWN_S = 1800.0
_FILL_MAX = 500


def _evict_oldest(d: dict, keep: int) -> None:
    """Drop the oldest entries (value[0] = monotonic ts) down to `keep`, instead of clearing the
    whole map. A blanket .clear() let one tenant churning >MAX distinct queries wipe every OTHER
    tenant's cached results — a cross-tenant latency-DoS (2026-07-18 audit LOW). Oldest-first
    eviction bounds memory without that collateral."""
    if len(d) <= keep:
        return
    for k, _v in sorted(d.items(), key=lambda kv: kv[1][0])[:len(d) - keep]:
        d.pop(k, None)


def _ids(args: dict, key: str = "node_ids", cap: int = 300) -> list[str]:
    return [str(i) for i in (args.get(key) or args.get("ids") or []) if i][:cap]


# ---------------------------------------------------------------- reads

class _StubRequest:
    """Minimal Request stand-in for calling the viewer route function in-process. Carries the
    REAL API caller's IP (as the trusted cf-connecting-ip header _client_ip prefers), so the
    SHARED pipeline resolves the caller's local 'now' and location exactly as for a browser
    request — relative dates anchor to THEIR calendar day, local-intent queries get THEIR
    region. Workspace parity end-to-end, not just the ranking stages."""
    client = None

    def __init__(self, ip: str = ""):
        self.headers: dict = {"cf-connecting-ip": ip} if ip else {}


async def _citable(q: str, results: list[dict]) -> list[dict]:
    """Appropriateness filter for the COMPOSED answer only (founder 2026-07-18: never block on
    growth and never hide near-neighbor results — but never CITE an inappropriate one either;
    a 'French Open' ask once answered off a Wimbledon near-neighbor). A result is citable when
    two RELATIVE signals from the serve pipeline's own honesty toolkit (an absolute term-count
    bar breaks on stopwords/stemming — verified live: it silenced a perfectly-covered warm
    topic):

      1. missing_terms — MIXED coverage with an absent/scarce specific term ('womens' absent
         from an all-men's pool, 'giro' absent from a Tour pool) ⇒ the pool provably lacks the
         thing asked ⇒ NOTHING is citable (results still shown; growth brings the real pages);
      2. best-covering tier — among a pool that does cover the ask, only the results tied for
         MAX term coverage may be cited: a French Open page outranks a Wimbledon near-neighbor
         for a French Open ask, while equal-coverage seasoned neighbors (stage-12 pages for a
         stage-13 ask) all stay citable, exactly as the founder wants.

    Single-term/pure-semantic queries carry no signal → everything stays citable; any error
    fails OPEN (compose as before)."""
    try:
        from retrieval import term_coverage
        terms = term_coverage.informative_terms(q)
        if len(terms) < 2 or not results:
            return results
        pool = results[:12]
        ids = [r["node_id"] for r in pool]
        # Independent SQL probes — run concurrently (cold-path latency: sum → max).
        import asyncio as _asyncio
        missing, cover = await _asyncio.gather(term_coverage.missing_terms(q, ids),
                                               term_coverage.per_result_coverage(q, ids))
        if missing:
            return []                     # the pool provably lacks the specific thing asked
        maxc = max(cover.values(), default=0)
        if maxc < 2:
            return results                # no usable lexical signal — cosine already decided
        return [r for r in pool if cover.get(r["node_id"], 0) >= maxc]
    except Exception:
        return results


# Framing words that MISDIRECT web discovery: first-person possessives + question openers +
# comparison chrome. They describe the META-question ("does OUR policy MEET…"), not the TOPIC, so a
# web search on the raw phrasing finds weak pages and the grown nodes never clear the relevance
# floor. Stripping them for the DISCOVERY + re-serve-ranking query aims the grow at the real topic
# ("EU 14-day refund rule"). Content words (entities, nouns) are always kept. Zero-LLM.
_GROW_CHROME = frozenset({
    "does", "do", "did", "is", "are", "was", "were", "how", "what", "which", "when", "where",
    "why", "who", "can", "could", "should", "would", "will", "shall", "may", "might", "must",
    "our", "my", "we", "us", "your", "yours", "their", "the", "an",
    "meet", "meets", "met", "comply", "complies", "compliant", "conform", "conforms",
    "compare", "compared", "compares", "comparison", "versus", "typical", "typically",
    "usual", "usually", "standard", "against", "regarding", "about", "please", "tell",
})


def _discovery_query(q: str) -> str:
    """Zero-LLM discovery-query reformulation (hot-path-safe: bounded, whitespace-split, set-membership
    — no regex backtracking, no IO). Strips first-person/question/comparison FRAMING so the grow's web
    search targets the TOPIC, not the meta-question. Conservative — falls back to the ORIGINAL query
    whenever stripping would leave too little signal (<2 content tokens or <half the tokens), so a
    plain query is never mangled and a short one is never over-reduced. Only affects the grow path
    (discovery + post-grow ranking); the full query still keys the cache + response."""
    if not q:
        return q
    toks = q[:400].split()                      # bounded before any work → no huge-input blowup
    if len(toks) < 3:                           # short queries carry no chrome worth stripping
        return q
    kept = [t for t in toks
            if "".join(ch for ch in t.lower() if ch.isalnum()) not in _GROW_CHROME]
    # Keep the original unless ≥2 content words survive (a 1-word grow finds junk; an all-chrome
    # query like "what is our" strips to nothing). Heavy framing SHOULD strip hard — the goal is
    # exactly to reduce "how does our policy compare to typical SaaS" down to "policy SaaS".
    if len(kept) < 2:
        return q
    disc = " ".join(kept)
    return disc if disc != q else q


async def _grow_prep(q: str, tenant_id, ip: str, cc: str = ""):
    """Mirror graph_grow's pre-flight EXACTLY (workspace parity): date-resolve a time-sensitive
    query against the CALLER's local day (so 'today's X' discovers the concrete date), derive a
    TTL so grown ephemera expire instead of misleading later queries, and resolve the caller's
    country so discovery uses the matching regional engine. Rules-only — no LLM, offline geo.
    ``cc``, when the caller already resolved the user's country (explicit `location` arg or the
    key owner's profile location), wins over the IP — an API key's IP is its SERVER's location.
    Returns (grow_q, ttl_days, country_code). Never raises — a prep hiccup must degrade to
    the raw query, never break the grow itself."""
    grow_q, ttl = q, None
    cc = (cc or "").strip()
    try:
        from clients import geo as _geo
        from retrieval import query_intent as query_intent_mod
        _unow = await _geo.local_now(ip or "unknown")
        intent = await query_intent_mod.understand(q, tenant_id=tenant_id, now=_unow,
                                                   allow_llm=False)
        if getattr(intent, "is_time_sensitive", False):
            grow_q = getattr(intent, "normalized_terms", None) or q
            ttl = max(1, int(getattr(intent, "freshness_tolerance_days", 1) or 1))
    except Exception:
        pass
    try:
        if not cc and ip:
            from clients import geo as _geo
            cc = ((await _geo.from_ip(ip)).get("country_code") or "").strip()
    except Exception:
        cc = ""
    return grow_q, ttl, cc


def _results_budget(results: list[dict], mct) -> list[dict]:
    """Same response-size contract as match._apply_context_budget: ~max_context_tokens bounds the
    RESPONSE TEXT (chars ≈ tokens×4, clamped [100, 24000]); trailing results drop first, then the
    `answer` bodies clip; the top result always survives with its identity fields."""
    if not mct or not results:
        return results
    try:
        budget = max(100, min(int(mct), 24000)) * 4
    except (TypeError, ValueError):
        return results
    spent, out = 0, []
    for r in results:
        base = sum(len(r.get(k) or "") for k in ("label", "snippet", "highlight", "source_url")) + 60
        if out and spent + base > budget:
            break
        body = r.get("answer") or ""
        room = budget - spent - base
        if body and len(body) > room:
            r = {**r, "answer": (body[:max(0, room)] or None)}
        spent += base + len(r.get("answer") or "")
        out.append(r)
    return out


def usable_discovery_text(s: str | None) -> bool:
    """Is this discovery snippet real prose, or a navigation dump?

    Provisional cards are built from discovery text rather than from a vetted node, and the
    only guard used to be `if not snippet` — which tests for EMPTY, not for JUNK. A page whose
    fetch returned the pre-hydration shell (nav bar only, no content) therefore sailed through
    and could rank first: the carboncredits.com lead card was the literal string '[NICKEL PR',
    the head of a markdown link list, served as though it were an answer.

    Three cheap signals, no model, no network:
      * too short to say anything;
      * mostly markdown-link syntax — a menu, not a sentence;
      * no sentence-like run of words at all.
    """
    t = (s or "").strip()
    if len(t) < 80:
        return False
    link_chars = sum(len(m) for m in _MD_LINK_RE.findall(t))
    if link_chars > 0.4 * len(t):
        return False
    return bool(_PROSE_RE.search(_MD_LINK_RE.sub(" ", t)))


_MD_LINK_RE = re.compile(r"\[[^\]]*\]\([^)]*\)")
# Six+ consecutive word-ish tokens — the cheapest "this is a sentence, not a menu" test.
_PROSE_RE = re.compile(r"(?:\b[\w'’-]+\b[ ,;:]+){5}\b[\w'’-]+\b")


def _canon_url(u: str) -> str:
    """Same-page key for serve-time dedup: scheme, www., trailing slash and fragment folded."""
    try:
        from growth_audit import canonical
        return canonical(u) if u else ""
    except Exception:
        return (u or "").strip().rstrip("/").lower()


def _ensure_quality(i: dict) -> dict:
    """Guarantee every card carries a quality block.

    Cards assembled outside the main serve — the provisional ones a cold call streams — were
    built from label/snippet/source_url alone and reached the caller with quality, match,
    canonical and endorsed all absent. Reported as "schema inconsistency… looks like the grow
    path appends results without going through the same enrichment", which is exactly right.
    A caller cannot apply a quality bar to a field that is sometimes missing, and since the
    `fresh` marker is no longer sent to models, nothing explained why those cards differed.
    """
    if isinstance(i.get("quality"), dict) or not i:
        return i
    try:
        from retrieval import quality as _q
        return {**i, "quality": _q.assess(source_url=i.get("source_url") or "",
                                          body=i.get("full") or i.get("snippet") or "",
                                          content_date=i.get("content_date"),
                                          item_url=i.get("item_url") or "")}
    except Exception:
        return i


def _card(qid: str, i: dict, score, rescued: bool) -> dict:
    """ONE result card. Both the streaming and the single-shot surface build every card here, so
    a field can never exist on one and not the other."""
    i = _ensure_quality(i)
    return {
        "node_id": qid,
        "label": i.get("label"),
        "score": score,
        # This result re-entered below the relevance floor (rescue/refill). Addressed to the
        # caller's model: treat as a hint, not evidence — and expect a re-ask to improve it.
        **({"rescued": True} if rescued else {}),
        **({"fresh": True} if i.get("fresh") else {}),   # provisional: straight from discovery
        # 'gov' (government/intergovernmental/academic) | 'reference' (wire/data/journal) |
        # absent. Hostname-anchored, spoof-hardened (retrieval.authority) — lets agents
        # filter or weight sources by institutional authority without re-deriving it.
        **({"authority": _auth_cls} if (_auth_cls := _authority_mod.authority_class(
            i.get("source_url") or "")) else {}),
        # Superseded content is SERVED, flagged, never hidden — the caller can then say "as of
        # March this was reported as X, superseded in May by Y" instead of silently losing either.
        **({"superseded_by": str(i["superseded_by"])} if i.get("superseded_by") else {}),
        "snippet": i.get("snippet"),
        "highlight": i.get("highlight"),
        "answer": i.get("full"),
        "source_url": i.get("source_url"),
        "item_url": i.get("item_url"),
        "tag": i.get("tag"),
        "content_date": i.get("content_date"),
        # Transparent per-result quality: {score 0-1, authority, doorway, thin, fresh,
        # reasons} — computed server-side from trusted node signals (host/url/body/date),
        # never the query. Agents can filter/weight by it (retrieval.quality).
        **({"quality": i["quality"]} if isinstance(i.get("quality"), dict) else {}),
        # Same-site near-duplicate pages this result stands in for (entity resolution) —
        # collapsed from the list so the panel shows distinct sources; the folded pages ride
        # here. Same-host only, so it can never hide a competitor (retrieval.entity).
        **({"variants": i["variants"]} if i.get("variants") else {}),
        "match": i.get("match"),
        "canonical": i.get("canonical"),
        "endorsed": i.get("endorsed"),
        "stale": i.get("stale"),
    }


def _panel_cards(view: dict, top_k: int, mct, min_results: int = 0) -> list[dict]:
    """The RESULTS PANEL of a served view, as cards. `results_ranked` is the panel list
    (qualifier-filtered when warranted); `ranked` is the graph and only stands in when the panel
    is empty.

    TOP-UP TO min_results. The floor used to drive the grow trigger and the grow's stop
    condition but never the SERVE, so a call holding 22 ranked candidates could hand back 5 —
    the qualifier had filtered the panel and nothing put the near-misses back. Short panels are
    now topped up from `ranked`, in rank order, and every added card is flagged `rescued` so the
    caller's model reads it as a hint rather than evidence.

    SUB-FLOOR IDS ARE NEVER USED AS PADDING. That is the whole reason the top-up is written here
    and not as a wider net upstream: resurrecting sub-floor junk after the honesty gates is
    exactly the 2026-07-29 regression (junk served with matched=true, and the grow suppressed
    because the junk satisfied the count detector). Padding pulls only from candidates that
    cleared the floors and lost on the panel qualifier — near-misses, not rejects. If there are
    not enough of those, the panel stays short, because an honest miss is the correct answer.
    """
    scores, info = view.get("scores") or {}, view.get("info") or {}
    _sf = set(view.get("subfloor") or ())        # sub-floor fallbacks, flagged not hidden
    panel = list(view.get("results_ranked") or (view.get("ranked") or []))
    if min_results and len(panel) < min(min_results, top_k):
        seen = set(panel)
        for qid in (view.get("ranked") or []):
            if len(panel) >= min(min_results, top_k):
                break
            if qid in seen or qid in _sf:        # never pad with a sub-floor result
                continue
            panel.append(qid)
            seen.add(qid)
    # ONE PAGE, ONE SLOT. Dedup is by canonical URL over the WHOLE assembled panel, not by node
    # id — reported live with roxyapi.com at rank 1 AND rank 11 of the same response, two node
    # ids for one page, while the tool description promises URL dedup. The id-keyed set above
    # cannot catch that, and neither can upstream storage dedup: these are distinct nodes that
    # legitimately exist, they simply must not BOTH be served.
    _seen_url, deduped, _dropped = set(), [], 0
    for qid in panel:
        _i = info.get(qid) or {}
        # item_url as a fallback: a node whose source_url is missing from `info` used to skip the
        # check entirely, which is the likeliest route by which the same page reached ranks 2 and
        # 10 of one response during a grow — nodes minted mid-call arrive with a thinner info row.
        u = _canon_url(_i.get("source_url") or _i.get("item_url") or "")
        if u and u in _seen_url:
            _dropped += 1
            continue
        if u:
            _seen_url.add(u)
        deduped.append(qid)
    if _dropped:
        logger.info(f"panel dedup: dropped {_dropped} same-URL duplicate(s)")
    _qualified = set(view.get("results_ranked") or ())
    return _results_budget(
        [_card(qid, info.get(qid) or {}, scores.get(qid),
               # rescued = sub-floor OR a top-up that did not make the qualified panel
               (qid in _sf) or bool(_qualified) and qid not in _qualified)
         for qid in deduped[:top_k]],
        mct)


# Notes that only say "more is coming". Kept in one place so the MCP layer can drop them
# without pattern-matching prose that will drift the moment someone rewords a message.
PROGRESS_NOTES = frozenset({
    "more results are on the way — ask again shortly for a fuller set",
    "serving what was ready in time — ask again shortly for a fuller set",
})

# How long to keep collecting snippets after the FIRST one arrives. Long enough for the rest of
# that discovery round, short enough that a later round cannot hold the caller hostage.
LINK_GRACE_SECONDS = 0.4


def _loop_time() -> float:
    import asyncio as _aa
    return _aa.get_running_loop().time()


FEATURED_MIN_QUALITY = 0.45

# A vendor call-to-action is not an answer. Reported live: the composed answer for a technical
# question ended "Ship a production MCP server with RoxyAPI." — we served a competitor's pitch
# as our own synthesised finding, which is the single most damaging thing this surface can do.
# Checked only on the TAIL, where CTAs live, and only for the node that gets to SPEAK: a
# promotional page stays in results[] for the caller to judge. A false positive costs nothing
# but the next candidate, so the pattern can afford to be broad.
_CTA_RE = re.compile(
    r"\b(?:get started with|start (?:building|your free)|sign up (?:for|today|now)|"
    r"try [\w .\-]{0,24} (?:free|today)|book a demo|request a demo|schedule a demo|"
    r"contact (?:us|sales)|ship [\w .\-]{0,40} with|build [\w .\-]{0,40} with \w+ today|"
    r"powered by [A-Z]|learn more about our|explore our (?:platform|products)|"
    r"start (?:your )?free trial|talk to (?:us|sales))\b", re.I)


def _promotional_tail(text: str) -> bool:
    """Does this end in a sales pitch? Only the last stretch is examined — a legitimate page can
    mention a product early and still be a real answer; what disqualifies it from speaking is
    closing on a CTA, which is what makes the quote read as an advertisement."""
    tail = (text or "")[-260:]
    return bool(_CTA_RE.search(tail))


def _evidence_recency(results: list[dict]) -> dict | None:
    """How OLD is the evidence behind this answer?

    `confidence` is topical relevance and nothing else. On a policy question that produced an
    answer superseded two months earlier, every firmness cue we exposed looked healthy — several
    sources, no internal contradiction, a strong score — because not one of them was about
    CURRENCY. Authority and freshness came apart and the payload tracked only one of them.

    Per-result content_date was already there; what was missing was the roll-up, so a model had
    to open every card and do the arithmetic to notice its best-supported claim rested on
    stale reporting. Reported as a summary the caller can weigh against `confidence` directly.

    No topic detection, no notion of which subjects decay fast — that is the caller's judgement
    and it varies by question, not by sector. We state the age; they decide what it means.
    """
    import datetime as _d
    dates = []
    for r in results or []:
        cd = r.get("content_date")
        if not cd:
            continue
        try:
            dates.append(_d.date.fromisoformat(str(cd)[:10]))
        except (ValueError, TypeError):
            continue
    if not dates:
        return {"dated_results": 0, "undated_results": len(results or []),
                "note": "no publication dates on the supporting sources — currency unknown"}
    today = _d.date.today()
    newest, oldest = max(dates), min(dates)
    return {
        "newest_source": newest.isoformat(),
        "oldest_source": oldest.isoformat(),
        "newest_age_days": (today - newest).days,
        "dated_results": len(dates),
        "undated_results": len(results or []) - len(dates),
    }


def _featured(results: list[dict]) -> tuple[dict, int]:
    """Which result gets to SPEAK for the query — (card, 1-based rank).

    The composed answer is the one thing a user reads as authoritative, so it is held to a
    higher bar than mere inclusion in the set. Reported live: the top-ranked node was a thin
    page the quality assessor had already flagged `lean content` at 0.4, and because the answer
    was simply results[0] it became the answer — a result our own signals had condemned,
    quoted as the finding. Relevance and quality disagreed and relevance won by default.

    So rank 1 no longer wins automatically. Disqualified from SPEAKING (never from the result
    set, which is the caller's to judge): anything the assessor marked thin or doorway, anything
    scoring below FEATURED_MIN_QUALITY, and any rescued/top-up card — those are explicitly hints
    rather than evidence and must never be quoted as the answer.

    0.45 is chosen off the assessor's own arithmetic: base 0.5, lean -0.10 -> 0.40 (excluded),
    merely older -0.05 -> 0.45 (still allowed). Age alone should not silence a source; being
    threadbare should.

    Falls back to results[0] when nothing qualifies — a weak answer clearly scored is more use
    than no answer at all, and the caller still sees the quality block on every card.
    """
    if not results:
        return {}, 0
    for idx, r in enumerate(results, 1):
        if r.get("rescued"):
            continue
        if not (r.get("answer") or r.get("snippet")):
            continue
        q = r.get("quality") if isinstance(r.get("quality"), dict) else {}
        if q.get("thin") or q.get("doorway"):
            continue
        score = q.get("score")
        if isinstance(score, (int, float)) and score < FEATURED_MIN_QUALITY:
            continue
        if _promotional_tail(r.get("answer") or r.get("snippet") or ""):
            continue
        return r, idx
    return results[0], 1


async def t_search(viewer: Viewer, args: dict, *, max_results: int = 50) -> dict:
    """Founder capture #43: the API/MCP search IS the workspace search — same pipeline function,
    same growth engine, same caps — returning a diversified result SET the agent picks from.

    Single-shot view of `search_events` — it drains the same generator the SSE surface streams
    and returns its final payload, so the two can never answer the same query differently.

    IT ALSO KEEPS THE LINKS. The stream emits `link` events the moment the web returns URLs and
    snippets, seconds before any of it is stored — that is why the playground feels alive on a
    cold topic and why a single-shot caller did not: this loop kept the final payload and threw
    every link away. On a subject the brain has not covered, storing and indexing does not finish
    inside one request, so the caller got an empty set while the content landed a minute later
    and a model reasonably concluded the tool was broken.

    So when the served set comes back empty, the links serve instead — titles, snippets and URLs,
    exactly what the web just handed us. They are marked `indexed: false` and carry no node_id,
    because they are not citable yet: nothing has been fetched, cleaned or verified, and the
    honesty contract does not bend for latency. The next call on the same query serves them
    properly, ranked and citable.
    """
    import asyncio as _a

    async def _link_payload(ls: list[dict], stored: list[dict] | None = None) -> dict:
        # SAME SHAPE as a warm response. The cold path used to omit confidence and mode entirely,
        # so a caller had to branch on which fields existed rather than on what they said.
        # confidence is explicitly None — nothing has been read or scored yet, and inventing a
        # number for unverified previews would be the opposite of what these flags are for.
        #
        # MIXED SETS (2026-08-13): a thin topic is no longer all-or-nothing. Whatever the corpus
        # held goes first — it is read, scored and citable — and the web previews fill the rest of
        # the page beneath it. Citable BEFORE unverified, deliberately not merged by score: a
        # discovery snippet's cosine and a stored node's rank are different scales, and blending
        # them would let an unread SERP line outrank a vetted node on a number that does not mean
        # the same thing on both sides.
        _st = list(stored or [])
        _have = {(r.get("source_url") or "").strip().rstrip("/") for r in _st}
        _prev = [{"node_id": None, "label": l.get("title"), "score": l.get("score"),
                  "snippet": l.get("snippet"), "answer": l.get("snippet"),
                  "source_url": l.get("url"), "indexed": False}
                 for l in ls if (l.get("url") or "").strip().rstrip("/") not in _have]
        _out = (_st + _prev)[:20]
        # CROSS-ENCODE THE MIXED SET (founder 2026-08-14). Until here the two halves were simply
        # concatenated — citable first, previews after — because a node's retrieval rank and a
        # preview's embedding cosine are different scales and comparing them directly would let an
        # unread SERP line outrank a vetted node on a number that does not mean the same thing.
        # A cross-encoder removes that objection: it scores every candidate against the query on
        # ONE scale, which is the only principled way to interleave them. It is also the only pass
        # that ever sees a preview at all — the corpus rerank needs >=3 STORED rows, so a cold call
        # (0 stored) was never reranked by anything but a bi-encoder cosine.
        # Fail-open: any timeout/error keeps the concatenated order.
        if len(_out) > 1:
            try:
                from retrieval import reranker as _rr
                _byk = {(r.get("node_id") or f"u:{r.get('source_url') or ''}"): r for r in _out}
                _items = [(k, f"{r.get('label') or ''}. "
                              f"{(r.get('snippet') or r.get('answer') or '')[:500]}".strip())
                          for k, r in _byk.items()]
                # The ORIGINAL question, not the reformulated discovery query: relevance is to
                # what the caller actually asked.
                _order = await _rr.rerank_texts(str(args.get("query") or ""), _items)
                if _order and len(_order) == len(_byk):
                    _out = [_byk[k] for k in _order if k in _byk]
            except Exception as _re:
                logger.warning(f"mixed-set rerank skipped: {_re}")
        _n_prev = sum(1 for r in _out if not r.get("node_id"))
        return {"matched": True, "count": len(_out), "indexing": True,
                "confidence": None, "mode": str(args.get("mode") or "replay"),
                # Order is the cross-encoder's, so it deliberately does NOT track `score` — each
                # result keeps its own retrieval score, which remains meaningful on its own but is
                # not what sorted the list. Saying so beats a caller inferring a broken sort.
                "ordering": ("cross-encoder relevance to the query, over stored results and live "
                             "web previews together; `score` is each result's own retrieval score "
                             "and is NOT the sort key"),
                "results": _out,
                "message": (f"{len(_out) - _n_prev} stored result(s) plus {_n_prev} unverified web "
                            "preview(s) — the previews are not stored or citable yet. Ask again "
                            "shortly for the read, ranked version."
                            if _n_prev and len(_out) > _n_prev else
                            "Serving what the web just returned — unverified previews, not yet "
                            "stored or citable. Ask again shortly for the read, ranked version.")}

    async def _finish(gen):
        """Keep the grow running after we have answered. The pages still get fetched, extracted
        and indexed; the caller simply is not made to wait for it."""
        try:
            async for _ in gen:
                pass
        except Exception as e:
            logger.debug(f"t_search: background grow ended: {e}")

    out: dict = {}
    links: list[dict] = []
    _link_urls: set[str] = set()
    stored: list[dict] = []
    # How many results make this call answered. Same figure search_events uses to decide the topic
    # is thin, so the two ends of the same request agree on what "enough" means.
    _want = max(1, min(int(args.get("min_results") or 10), int(args.get("top_k") or 20)))
    _link_deadline: float | None = None

    def _enough() -> bool:
        """Can this call be answered right now? Stored results plus the previews that are not
        duplicates of them — the same set _link_payload will actually return, so the decision to
        stop waiting and the payload that follows can never disagree about the count."""
        _su = {(r.get("source_url") or "").strip().rstrip("/") for r in stored}
        return len(stored) + sum(
            1 for l in links if (l.get("url") or "").strip().rstrip("/") not in _su) >= _want

    gen = search_events(viewer, args, max_results=max_results)
    _it = gen.__aiter__()
    while True:
        try:
            # Once links are arriving, stop waiting the moment the BURST goes quiet. Every link
            # from one discovery result is yielded back-to-back, so 250ms of silence means the
            # batch is complete — while the next real event (a fetched page) is seconds away.
            # COUNTING links instead of timing them is what produced a three-result answer: I
            # first returned on link #1, then "fixed" it by returning on link #3, discarding the
            # dozen arriving microseconds behind it. Same bug twice, both times shipped.
            # Gate was `not have_stored`, then `len(stored) < _want` — both asked the wrong
            # question. A repeat call holding EXACTLY min_results stored failed `10 < 10`, lost the
            # fast path, and absorbed the whole scrape-and-index cycle: 9.6s where the cold call
            # that preceded it took 2.6s. Having just enough corpus made the call slower than
            # having none. The question is whether the caller can be ANSWERED NOW — stored plus
            # previews — because the grow is background work by design once it can be.
            if links and _link_deadline is not None:
                # A HARD deadline from the first link, not a silence window. Discovery arrives in
                # ROUNDS, so waiting for quiet meant every new wave reset the timer and the call
                # sat until discovery had entirely finished: snippets were ready at 3.4s and the
                # caller got them at 7.7s. Whatever has arrived when the clock runs out is what
                # ships; the rest of the grow continues behind the response and the next call
                # serves it ranked and citable.
                _left = _link_deadline - _loop_time()
                if _left <= 0:
                    raise _a.TimeoutError
                ev = await _a.wait_for(_it.__anext__(), timeout=_left)
            else:
                ev = await _it.__anext__()
        except _a.TimeoutError:
            if not _enough():
                # Below the floor even counting previews. Keep draining the grow — a short answer
                # is the one failure the result floor exists to prevent — and stop re-arming the
                # deadline so we wait for grown nodes rather than spinning on an expired clock.
                _link_deadline = None
                continue
            # The rest of the grow — fetch, extract, index — runs on behind this response. That is
            # what turns the topic hot: the next call on it serves these same pages read and
            # citable, out of the corpus, with no web leg at all.
            _a.create_task(_finish(gen))          # burst over; the grow continues behind us
            return await _link_payload(links, stored)
        except StopAsyncIteration:
            break
        kind = ev.get("type")
        if kind == "result" and (ev.get("result") or {}).get("node_id"):
            stored.append(ev["result"])           # real stored content — citable, goes out first
        elif kind == "link" and ev.get("url"):
            # Dedup by URL. The same page now reaches us twice on a cold call — once from the
            # up-front discovery publish, once from the grow as it starts deepening that source —
            # and an undeduped list served the caller the same result twice.
            _lu = ev["url"].strip().rstrip("/")
            if _lu in _link_urls:
                continue
            _link_urls.add(_lu)
            links.append({"url": ev["url"], "title": ev.get("title"),
                          "snippet": ev.get("snippet"), "score": ev.get("score")})
            if _link_deadline is None:
                _link_deadline = _loop_time() + LINK_GRACE_SECONDS
        elif kind == "done":
            out = ev["response"]
            # Honour top_k for a SINGLE-SHOT caller. never-retract appends anything streamed
            # during the call so an SSE client never watches a card disappear — but this caller
            # saw no stream, so nothing is being retracted from them, and returning 29 results to
            # someone who asked for 20 is just the cap not meaning anything. Trim here, not in
            # search_events, so the streaming surface keeps its guarantee intact.
            _tk = args.get("top_k")
            if _tk and isinstance(out.get("results"), list) and len(out["results"]) > int(_tk):
                out = {**out, "results": out["results"][:int(_tk)], "count": int(_tk)}
    if links and len(out.get("results") or []) < _want:
        # The grow ran to completion but still did not fill the page. Top it up with the previews
        # rather than discard them — same rule as the deadline path above, so a caller cannot get
        # a THINNER answer merely because the grow happened to finish inside the request.
        out = {**out, **(await _link_payload(links, list(out.get("results") or [])))}
    return out


async def search_events(viewer: Viewer, args: dict, *, max_results: int = 50):
    """The ONE search implementation, as a stream of events (founder 2026-08-08: "show the links
    as soon as it is getting streamed… the user must not stare at an empty screen").

    Yields, in order:
      {"type":"meta",   ...}                  once, immediately — the call is alive
      {"type":"stage",  "stage": ...}         serving | growing | ranking
      {"type":"result", "result": card, ...}  each result the MOMENT it is known
      {"type":"done",   "response": {...}}    the complete single-shot payload

    NEVER RETRACTS: a card that has been streamed also appears in the final `response.results`.
    The post-grow re-serve deliberately runs a narrow pool (25) for speed, so it can miss a
    pre-existing result THIS SAME CALL already found and streamed — an artifact of the speed
    dial, not a judgement about the result, and not something to yank back off a caller's
    screen. Order can still change between the stream and `done`: the stream is arrival order,
    `done.results` is the ranked, deduped, budget-trimmed panel and is authoritative."""
    import asyncio as _asyncio
    import json as _json

    from loguru import logger

    q = str(args.get("query") or "").strip()
    if not q:
        yield {"type": "done", "response": {"error": "query is required"}}
        return
    # Workspace parity (founder 2026-07-12): DEFAULT = every result above the relevance floor —
    # the workspace has never truncated to an arbitrary N and neither does the API. `top_k` is the
    # DEVELOPER'S dial (suggested tiers 10/20/30/50/75/100), bounded by the plan tier's
    # api_max_results ceiling; smaller values also mean faster serves (fewer bodies/highlights).
    cap = max(1, min(100, int(max_results or 50)))
    try:
        top_k = max(1, min(int(args["top_k"]), cap)) if args.get("top_k") is not None else cap
    except (TypeError, ValueError):
        top_k = cap
    # RESULT FLOOR (founder 2026-08-08: "every API request must have at least 10 results").
    # This is BOTH the grow trigger (fewer honest results than this ⇒ fetch from the web) and the
    # early-serve target (keep reading the grow stream until this many pages have landed). The old
    # default of 7 let a 2-result panel stand as "enough" and, worse, the serve floor below was a
    # separate constant of 3 — so a cold query returned exactly 3 while a dozen more pages landed
    # in the next second. One number now drives both.
    min_results = max(1, min(int(args.get("min_results") or 10), top_k))
    grow_ok = args.get("grow") is not False           # default ON — the workspace never dead-ends
    # Answer pattern (founder 2026-07-12): "replay" (default) = the existing contract — same query,
    # same answer, served from the deterministic graph (and cacheable to milliseconds). "live" =
    # the Google pattern — never blocks, always serves the best of NOW instantly, and refreshes/
    # grows in the background so answers evolve call-to-call as the web changes. Same graph, same
    # ranking; the difference is blocking semantics + cache + background refresh.
    mode = "live" if str(args.get("mode") or "").lower() == "live" else "replay"
    # Corpus scope (free-internal-brain decision 2026-07-24). "all" (default) = today's behavior:
    # the tenant's private⋈web merged pool. "internal" = ONLY the tenant's own corpus (uploads,
    # tickets, forum, contributions) — visibility narrows fail-closed in permissions/visibility.py,
    # growth is meaningless (the web can't add company knowledge) so it never fires, and the call
    # bills the separate internal quota (limits.check_and_record kind="internal", gated by the
    # route). "web" = public web only — the viewer keeps NO tenant/role/account axis.
    scope = str(args.get("scope") or "all").lower()
    if scope not in ("all", "internal", "web"):
        scope = "all"
    if scope == "internal":
        viewer = viewer.model_copy(update={"internal_only": True})
        grow_ok = False
    elif scope == "web":
        viewer = Viewer()
    try:  # optional relevance bar: serve only results at/above this score; with grow on, a topic
          # that can't clear the bar triggers growth (the "always aim highest" dial). Cosine scale:
          # ~0.75+ = excellent, 1.0 = identical text (rare by construction).
        min_score = float(args["min_score"]) if args.get("min_score") is not None else None
        if min_score is not None:
            min_score = max(0.0, min(1.0, min_score))
    except (TypeError, ValueError):
        min_score = None
    try:
        grow_timeout = min(90.0, max(5.0, float(args.get("grow_timeout_seconds") or 45.0)))
    except (TypeError, ValueError):
        grow_timeout = 45.0
    try:
        mct = int(args["max_context_tokens"]) if args.get("max_context_tokens") is not None else None
    except (TypeError, ValueError):
        mct = None

    from routers import graph_view as _gv
    principal = _read_principal(viewer)
    filters = args.get("filters") if isinstance(args.get("filters"), dict) else None
    # Caller location, best signal first:
    #   1. explicit `location` arg (free text, geocoded + cached) — the agent's END-USER place;
    #      an API key's IP locates its server, so agents serving humans should pass this,
    #   2. the key owner's manually set profile location (users.loc_*),
    #   3. the request IP (injected by the REST/MCP routers — same trusted-hop extraction as the
    #      viewer, never read from client-supplied args upstream).
    # The resolved hints feed the shared pipeline's location-aware stages (locality ranking,
    # regional discovery bias, local-day anchoring) — same behaviour as a browser request.
    _ip = str(args.get("_ip") or "")
    _gcity = _gcountry = _gcc = _gsub = ""
    try:
        from clients import geo as _geo_mod
        _loc = None
        _loc_q = str(args.get("location") or "").strip()
        if _loc_q:
            _fwd = await _geo_mod.forward_geocode(_loc_q)
            if _fwd.get("source") != "none":
                _loc = _fwd
        if _loc is None and viewer.user_id:
            import user_geo as _user_geo
            _loc = await _user_geo.manual(viewer.user_id)
        if _loc is None and _ip:
            _loc = await _geo_mod.from_ip(_ip)
        if _loc:
            _gcity = _loc.get("city") or ""
            _gcountry = _loc.get("country") or ""
            _gcc = _loc.get("country_code") or ""
            _gsub = _loc.get("suburb") or ""
    except Exception:
        pass

    # Retrieval pool scales with the dial: a top_k=10 call re-ranks over 40 candidates, not 100
    # (coverage SQL, dedup, and fusion all scale with pool). Default-all keeps the full pool.
    _pool = min(100, max(40, top_k * 3)) if args.get("top_k") is not None else 100

    async def _serve(sq: str = "", light: bool = False) -> dict:
        # hl_precomputed_only=False (workspace parity): fresh nodes without precomputed sentence
        # vectors still get the instant LEXICAL highlight the viewer shows — allow_embed stays
        # False inside, so this can never add a query-time embed. `sq` overrides the ranking query
        # (used on the POST-GROW re-serve with the reformulated discovery query so the freshly-grown
        # topic pages actually surface); the initial serve always uses the caller's exact query.
        return await _gv.graph_search(
            request=_StubRequest(_ip), q=(sq or q),
            as_of=(str(args.get("as_of")) if args.get("as_of") else None),
            filters=(_json.dumps(filters) if filters else None),
            nl_filter=None, min_score=min_score, gcity=_gcity, gcountry=_gcountry, gcc=_gcc,
            gsub=_gsub,
            limit=top_k, pool=(25 if light else _pool),
            # light=True (post-grow re-serve): fresh nodes have no precomputed sentence vectors,
            # so a full re-serve pays a query-time embed PER fresh node (the hidden 1-6s of the
            # cold tail). Lexical highlights are instant and the sentence indexer upgrades the
            # nodes for the NEXT call.
            hl_precomputed_only=light,
            skip_rerank=light,   # tiny fresh pool — deterministic order suffices, saves ~0.5-1s
            skip_regrow=True,   # t_search owns growth for the API path — no duplicate background grow
            principal=principal)

    import time as _time
    # SECURITY (2026-07-18 audit HIGH): the key MUST fold every identity axis the visibility model
    # keys on, not just tenant. Within one tenant, different dev keys carry different user_id + roles
    # (viewer_for loads the key owner's real Viewer), and retrieval grants role/account/personal
    # nodes off those — so a tenant-only cache key let a roleless key hit a cached result that
    # included a role/account/personal node it must never see. user_id + sorted roles close it.
    # Resolved location is in the key too: a local-intent query ranks differently per region, and a
    # cached Toronto ordering must never serve a Sydney caller. Coarse city|cc keeps the hit rate.
    _who = f"{viewer.user_id or ''}|{','.join(sorted(viewer.roles or []))}"
    # grow_ok is part of the key (caught live 2026-07-23): a grow:false pre-check's response
    # was cached and a grow-enabled call seconds later served it verbatim — the miss detector
    # never ran and wrong-place neighbor results shipped for a cold topic.
    # scope is a visibility axis (internal narrows, web widens-to-anonymous) — it MUST be in the
    # key or an internal-scoped result could serve a later all-scope call and vice versa.
    # max_evidence_age_days belongs in the KEY. It changes what counts as an acceptable answer,
    # so a caller tightening the currency bar must not be handed the cached reply that the looser
    # bar produced — which is exactly what happened the first time this shipped: all three test
    # calls returned in 0.0s from one cache entry and the staleness trigger never executed.
    _ck = (f"{q}|{viewer.tenant_id}|{_who}|{top_k}|{mct}|{bool(filters)}|{args.get('as_of')}"
           f"|{min_score}|{_gcc}|{_gcity}|{_gsub}|{int(grow_ok)}|{scope}"
           f"|{args.get('max_evidence_age_days')}")
    # META first, before ANY awaited work: on the SSE surface this is the byte that proves the
    # call is alive, so a client can paint its shell instead of a spinner over nothing.
    yield {"type": "meta", "query": q, "mode": mode, "scope": scope, "top_k": top_k,
           "min_results": min_results}

    # Streamed cards, by node_id — the never-retract ledger. Everything in here is guaranteed a
    # place in the final payload. `_seqn` numbers the events 1..N in ARRIVAL order (not rank —
    # rank is settled only in `done`), so a client can key its rows without deduping itself.
    _sent: dict[str, dict] = {}
    _seqn = 0

    def _emit(cards: list[dict]) -> list[dict]:
        """Cards not streamed yet, marked sent."""
        out = [c for c in cards if c.get("node_id") and c["node_id"] not in _sent]
        for c in out:
            _sent[c["node_id"]] = c
        return out

    if mode == "replay":
        _hit = _SERVE_CACHE.get(_ck)
        if _hit and _time.monotonic() - _hit[0] < _SERVE_TTL:
            _cached = {**_hit[1], "cached": True}
            for _c in (_cached.get("results") or []):
                _seqn += 1
                yield {"type": "result", "result": _c, "seq": _seqn, "cached": True}
                _sent[_c.get("node_id") or f"_{_seqn}"] = _c
            yield {"type": "done", "response": _cached}
            return

    yield {"type": "stage", "stage": "serving"}
    _s0 = _time.monotonic()

    # DISCOVERY STARTS NOW, ALONGSIDE RETRIEVAL (founder 2026-08-13). It used to queue behind the
    # corpus read: retrieve 2.0s, THEN decide the topic is thin, THEN discover 2.8s — so the web
    # snippets a cold caller actually gets served did not exist until 4.8s. Nothing in the thinness
    # decision is an input to discovery, so the wait was pure ordering. Now they overlap and the
    # snippets are in hand at ~2.8s, roughly when retrieval finishes.
    # Fire-and-forget: the grow below joins this same fetch through the discovery memo, so a cold
    # call still performs exactly ONE discovery. On a warm query the result is simply unused —
    # SearXNG is self-hosted, so a discarded speculative call costs its own egress and nothing else.
    if grow_ok and _gv.web_search.available():
        async def _spec_discovery() -> None:
            try:
                # Must mirror the grow's own prep EXACTLY — same reformulated query, same country
                # — or the keys differ and we pay for discovery twice instead of sharing one.
                _sq, _stl, _scc = await _grow_prep(_discovery_query(q), viewer.tenant_id, _ip,
                                                   cc=_gcc)
                # Ask for exactly what the grow will ask for. Anything smaller and the grow joins
                # THIS undersized fetch (the memo shares by query, not by count) — which is how a
                # 30-URL discovery quietly became a 5-URL one.
                from graphs.web_growth_graph import planned_discovery_n as _pdn
                _gv.web_search.start_speculative(_sq, country=_scc, max_results=await _pdn())
            except Exception as _e:
                logger.debug(f"speculative discovery skipped for '{q[:40]}': {_e}")
        _spec_task = _asyncio.create_task(_spec_discovery())
        _BG_GROWS.add(_spec_task)                  # strong ref — a bare task can be GC'd mid-flight
        _spec_task.add_done_callback(_BG_GROWS.discard)

    view = await _serve()
    # The initial serve is the WHOLE latency of a warm call and the invisible head of a cold one
    # (the grow timings below start only after it returns). Logged at INFO so "enter → results"
    # is diagnosable from prod logs without a debug redeploy.
    logger.info(f"search timing: initial serve {_time.monotonic()-_s0:.1f}s for '{q[:40]}'")
    ranked = view.get("ranked") or []
    # What the brain ALREADY knows goes out now — before the grow decision, before any web call.
    # On a warm query this is the whole answer and the stream is done in ~1s; on a thin one it is
    # the difference between a populated screen and a spinner for the length of a web fetch.
    for _c in _emit(_panel_cards(view, top_k, mct)):
        _seqn += 1
        yield {"type": "result", "result": _c, "seq": _seqn}
    grew, grow_note, growing = False, None, False
    grown_ids: list[str] = []

    # COVERAGE MISS = MISS (founder 2026-07-22: "when the results are not matching it should
    # fire miss and grow"). 19 stored generic carbon nodes beat the count threshold while only
    # 3 mentioned "india" — count-based grow never fetched Indian pages. graph_search now flags
    # cov_uncovered (<3 of top-10 covering every informative term); treat it as a miss here so
    # the FIRST call grows and early-serves the matching pages, not just the next one.
    # 30-min per-query cooldown so a term the web genuinely can't cover doesn't re-grow on
    # every call (count-based misses are unaffected — they already dead-end without grow).
    import re as _re
    _cov_miss = False
    # grow_ok gate FIRST: a grow:false read must never claim the 30-min cooldown slot — the
    # pre-check pattern (read-then-grow within seconds) burned the slot and the real call
    # found it taken (caught live 2026-07-23).
    if grow_ok and view.get("cov_uncovered"):
        _ck_cov = _re.sub(r"\W+", " ", q.lower()).strip()[:120]
        _tnow_cov = _time.monotonic()
        if _tnow_cov - _COV_GROWS.get(_ck_cov, float("-inf")) > 1800:
            if len(_COV_GROWS) > 500:
                _COV_GROWS.clear()
            _COV_GROWS[_ck_cov] = _tnow_cov
            _cov_miss = True

    # Grow-on-miss — the workspace behaviour, server-side: same growth graph, same per-tenant
    # daily caps, bounded wall-clock. Grown pages are archived + partitioned into permanent
    # nodes, so this call's cost becomes every later caller's near-zero hit.
    # Sub-floor results (rescue/refill resurrections that never cleared the honesty gates) are
    # served as a degraded fallback but are NOT a healthy pool: on a cold query they satisfy both
    # the count and the term-coverage miss detectors — every "anuradhapura sri lanka" mango page
    # literally contains all three terms — which suppressed grow entirely (grew=false, junk with
    # matched=true, 2026-07-29). Only results that actually cleared the floors count.
    _subfloor_ids = set(view.get("subfloor") or ())
    _honest_n = sum(1 for qid in ranked if str(qid) not in _subfloor_ids)
    # STALENESS AS A MISS. The trigger above asks "do we have enough?" and "does it cover the
    # question?" — never "is it still true?". So a topic covered adequately once is treated as
    # known forever: a cold call in July stores twenty good nodes, the same query in August
    # clears both gates on those same nodes, no fetch happens, and a rule that changed in
    # between is invisible. That is not a crawl failure or a ranking failure; nothing ever
    # asked the question.
    #
    # No default threshold, and deliberately so. How fast an answer decays is a property of the
    # QUESTION, not of us — eight weeks is fatal for a policy answer and meaningless for a
    # historical one — and guessing it here would be the sector rule we do not write. The caller
    # states it; we honour it. evidence_recency in the response is the other half of the loop:
    # it reports the age so a caller can discover it needs the parameter.
    _stale_miss = False
    _max_age = args.get("max_evidence_age_days")
    if grow_ok and _max_age not in (None, ""):
        try:
            _newest = _evidence_recency(_panel_cards(view, top_k, mct)) or {}
            _age = _newest.get("newest_age_days")
            if _age is None or _age > max(0, int(_max_age)):
                _stale_miss = True
                logger.info(f"stale-miss: newest evidence {_age}d > max_evidence_age_days "
                            f"{_max_age} for '{q[:40]}' — refetching")
        except (TypeError, ValueError):
            pass
    if grow_ok and (_honest_n < min_results or _cov_miss or _stale_miss):
        import billing as billing_mod
        # Zero-LLM reformulation: aim the grow's web discovery (and the post-grow ranking) at the
        # TOPIC, not the meta-question, so cold complex/comparative queries ("does our refund policy
        # meet the EU 14-day rule") actually land + surface pages instead of dead-ending at 0.
        # disc_q == q for plain queries (no behaviour change).
        disc_q = _discovery_query(q)
        allowed, tid = True, viewer.tenant_id
        try:
            if tid:
                _cap = _gv._settings.sb_growth_daily_cap
                # Atomic Redis gate closes the check-then-log race (2026-07-18 audit MED):
                # concurrent thin-topic calls can't all pass a stale count<cap. DB count backstops.
                if not await billing_mod.rate_allow(f"apigrow:{tid}", per_day=_cap):
                    allowed, grow_note = False, "this account has reached its limit for new material today"
                elif await billing_mod.growth_count_today(tid) >= _cap:
                    allowed, grow_note = False, "this account has reached its limit for new material today"
                else:
                    await billing_mod.log_growth(tid, q)
        except Exception as e:
            allowed, grow_note = False, "temporarily limited to existing material"
            logger.warning(f"api grow cap check failed (fail-closed): {e}")
        if allowed and mode == "live" and _gv._grow_stream is not None and _gv.web_search.available():
            # LIVE pattern: never block on the web. Serve the best of the graph RIGHT NOW (ms-to-
            # seconds), let growth run detached, and the next call sees the fresh pages — exactly
            # how Google never blocks a query on crawling.
            try:
                eplan, (grow_q, grow_ttl, user_cc) = await _asyncio.gather(
                    billing_mod.extraction_plan(tid or ""), _grow_prep(disc_q, tid, _ip, cc=_gcc))

                async def _bg() -> None:
                    async for _ in _gv._grow_stream(grow_q, viewer, eplan,
                                                    ttl_days=grow_ttl, country=user_cc):
                        pass

                btask = _asyncio.create_task(_bg())
                _BG_GROWS.add(btask)
                btask.add_done_callback(_BG_GROWS.discard)
                grew, growing = True, True
                grow_note = "more results are on the way — ask again shortly for a fuller set"
            except Exception as e:
                grow_note = "could not expand coverage for this query"
                logger.warning(f"api live-grow failed for '{q[:50]}': {e}")
        elif allowed and _gv._grow_stream is not None and _gv.web_search.available():
            # EARLY-SERVE (workspace parity): the UI paints cards as pages land and never waits for
            # the whole grow — the API now does the same. Kick the grow, poll the serving pipeline,
            # and return as soon as min_results are indexed; the REST of the grow keeps running in
            # the background (strong ref below — a bare task would be GC'd) so the next caller gets
            # the full set. Worst case (nothing lands) we wait out grow_timeout and serve honestly.
            try:
                # Consume the stream and count node-created events (free — no polling serves):
                # the moment min_results nodes exist, stop reading and serve ONCE while the rest
                # of the grow keeps running. First-answer latency ≈ time for the growth graph to
                # create the first N nodes (discovery + bounded scrape window), not the whole grow
                # and not poll-cycle overhead. Plan lookup ∥ grow prep (independent IO) so
                # discovery starts sooner on the cold path.
                eplan, (grow_q, grow_ttl, user_cc) = await _asyncio.gather(
                    billing_mod.extraction_plan(tid or ""), _grow_prep(disc_q, tid, _ip, cc=_gcc))
                _gt0 = _time.monotonic()
                # The one gap a client cannot fill on its own: the brain was thin, so the next
                # results are coming off the live web and will take seconds. Say so, with the
                # target, instead of leaving the stream silent through the fetch.
                yield {"type": "stage", "stage": "growing", "target": min_results,
                       "have": len(_sent)}
                # PUBLISH THE WHOLE DISCOVERY SET AT ONCE (founder 2026-08-13: "the web discovery's
                # results displayed rightaway"). This awaits the speculative fetch started before
                # retrieval, so by here it is usually already done — and because it is memoised,
                # the grow below reuses it rather than searching a second time.
                # Why here and not left to the grow: the grow emits a link only as it begins
                # deepening that source, paced by scrape concurrency, so a caller reading a short
                # burst window saw four of twenty-three. Discovery is complete now; send it all now.
                try:
                    _disc = await _asyncio.wait_for(
                        _gv.web_search.discover(grow_q, country=user_cc), timeout=15)
                except Exception as _de:
                    _disc, _ = [], logger.warning(f"early discovery publish failed: {_de}")
                _seen_u = {(c.get("source_url") or "").strip().rstrip("/") for c in _sent.values()}
                _pub = 0
                for _d in (_disc or []):
                    _u = (_d.get("url") or "").strip()
                    if not _u or _u.rstrip("/") in _seen_u:
                        continue
                    # Same bar as every other provisional card: a nav dump is not evidence, and on
                    # a cold call these previews are the entire answer.
                    _txt = (_d.get("content") or "").strip()
                    if not usable_discovery_text(_txt):
                        continue
                    _seen_u.add(_u.rstrip("/"))
                    _pub += 1
                    yield {"type": "link", "url": _u, "title": _d.get("title"),
                           "snippet": _txt, "score": _d.get("score")}
                logger.info(f"early discovery publish: {_pub} previews at "
                            f"+{_time.monotonic()-_gt0:.1f}s for '{q[:40]}'")
                agen = _gv._grow_stream(grow_q, viewer, eplan, ttl_days=grow_ttl, country=user_cc)
                created = 0
                stream_done = False
                grown_ids: list[str] = []
                fresh_cards: dict[str, dict] = {}

                # A background PUMP owns the generator; this call reads its queue against
                # deadlines. Reading the async generator inline meant the only way to stop early
                # was to cancel mid-`__anext__` — which is why the exit rule could never be more
                # than one fixed node count. With the pump, "stop reading" costs nothing: the
                # pump simply keeps draining into the queue afterwards (it IS the background
                # drain), so the rest of the grow still lands for the next caller.
                _evq: _asyncio.Queue = _asyncio.Queue()

                async def _pump() -> None:
                    try:
                        async for _ev in agen:
                            _evq.put_nowait(_ev)
                    finally:
                        _evq.put_nowait(None)          # sentinel: stream exhausted
                ptask = _asyncio.create_task(_pump())
                _BG_GROWS.add(ptask)
                ptask.add_done_callback(_BG_GROWS.discard)

                # Serve when min_results pages have landed — NEVER wait out the whole grow
                # (founder 2026-07-18: existing well-seasoned nodes serve as usual; the compose
                # layer decides what's citable; the response FLAGS that growth is still arriving
                # so the caller knows to re-ask). Grown ids are collected so the caller can mark
                # which results are fresh-from-the-web this call.
                # Two escape hatches so a thin topic can't hold the call open: once the FLOOR
                # (3 — never 1: a lone fresh node gets outranked by old semantic neighbors on
                # first paint, tried and reverted 2026-07-23) is met, a _QUIET_GAP with no new
                # node means the burst is over and the web simply had no more; and grow_timeout
                # still bounds everything. Measured 2026-08-08 ('kizik…'): node #1 at +3.3s and
                # 17 nodes by +4.0s — pages land in ONE burst, so reading to 10 instead of 3
                # costs a few hundred ms, not seconds.
                _floor, _QUIET_GAP = min(3, min_results), 1.5
                _deadline = _gt0 + grow_timeout
                # The TARGET is capped by what discovery actually found. Without this, a topic the
                # web only has 7 pages for made every call sit through the full quiet gap waiting
                # for a tenth page that was never coming — up to +1.5s of pure dead air on exactly
                # the thin topics that are already the slowest. The `searching` event knows the
                # ceiling before the first node lands, so use it.
                _target = min_results
                while created < _target:
                    _left = _deadline - _time.monotonic()
                    if _left <= 0:
                        grow_note = "serving what was ready in time — ask again shortly for a fuller set"
                        break
                    try:
                        ev = await _asyncio.wait_for(
                            _evq.get(),
                            timeout=(min(_QUIET_GAP, _left) if created >= _floor else _left))
                    except _asyncio.TimeoutError:
                        break                          # burst over — the web had no more to give
                    if ev is None:
                        stream_done = True
                        break
                    if isinstance(ev, dict) and ev.get("type") == "searching":
                        try:                       # discovery's own ceiling — see _target above
                            _target = max(1, min(min_results, int(ev.get("count") or min_results)))
                        except (TypeError, ValueError):
                            pass
                        # The links exist a beat before the first node is indexed — emit them
                        # now. NOT citable yet (no node_id): the `result` carrying the same URL
                        # follows once the page is a permanent node.
                        _seen_l = {(c.get("source_url") or "") for c in _sent.values()}
                        for _l in (ev.get("links") or []):
                            if _l.get("url") and _l["url"] not in _seen_l:
                                yield {"type": "link", "url": _l["url"], "title": _l.get("title"),
                                       "snippet": _l.get("snippet"), "score": _l.get("score")}
                        continue
                    if isinstance(ev, dict) and ev.get("type") == "node":
                        created += 1
                        if created in (1, 3, 10):
                            logger.info(f"grow timing: node #{created} at +{_time.monotonic()-_gt0:.1f}s for '{q[:40]}'")
                        item = ev.get("item") or {}
                        nid = item.get("id")
                        if nid:
                            grown_ids.append(str(nid))
                            # Keep the discovery card (title/url/cleaned snippet) so a cold
                            # miss can serve THESE immediately if indexing lags the response
                            # (founder 2026-07-22: never return an empty results[] while the
                            # web snippets are literally in hand).
                            _snip_now = (item.get("snippet") or "").strip()
                            if not usable_discovery_text(_snip_now):
                                # Nav dump / pre-hydration shell. Skipping it costs one result on a
                                # cold call; serving it costs the caller's trust in every result.
                                logger.info(f"provisional card suppressed (unusable text) "
                                            f"{str(item.get('source_url'))[:70]}")
                                continue
                            fresh_cards[str(nid)] = item
                            # STREAM IT NOW — this is the link, one by one, the instant its page
                            # is indexed. Waiting for the re-serve to rank it would hold every
                            # link back until the LAST one lands, which is the empty screen.
                            _fc = _emit([_card(str(nid), {
                                "label": item.get("label"),
                                "snippet": _snip_now,
                                # A provisional card's evidence IS the discovery text. Carrying it
                                # in `full`/`highlight` too is what _card reads for answer/highlight;
                                # leaving them unset emitted answer:null on every fresh result, which
                                # reads as "found it, and it says nothing".
                                "full": _snip_now, "highlight": _snip_now,
                                "source_url": item.get("source_url"), "fresh": True,
                            }, float(item.get("score") or 0.0), False)])
                            for _c in _fc:
                                _seqn += 1
                                yield {"type": "result", "result": _c, "seq": _seqn}
                grew = True
                if not stream_done:
                    # more pages are still landing — the pump finishes them off-request
                    growing = True
                    if not grow_note:
                        grow_note = "more results are on the way — ask again shortly for a fuller set"
                _rs0 = _time.monotonic()
                view = await _serve(disc_q, light=True)
                logger.info(f"grow timing: re-serve {_time.monotonic()-_rs0:.1f}s, total +{_time.monotonic()-_gt0:.1f}s for '{q[:40]}'")
                ranked = view.get("ranked") or []
                # PROVISIONAL SERVE (founder 2026-07-22): fresh nodes exist but the re-serve can
                # miss them for a beat (embed/index lag) — the run-8 cold call returned results:[]
                # while holding 3 fresh_node_ids. If the ranked set still lacks a grown node, serve
                # its discovery card directly (label + url + query-relevant cleaned snippet — the
                # exact text SearXNG/Serper discovery returned, already chrome-gated). Flagged
                # fresh:true, score-ordered after ranked hits; the next call serves them ranked.
                _missing = [nid for nid in grown_ids if nid not in set(ranked)]
                if _missing and fresh_cards:
                    _info, _scores = view.setdefault("info", {}), view.setdefault("scores", {})
                    # Land them in the RESULTS PANEL, not only in `ranked`. The panel is built
                    # from results_ranked whenever that list is non-empty, so appending to
                    # `ranked` alone published a fresh page as a graph NEIGHBOR and left it out
                    # of results[] — invisible exactly when the re-serve ranked a few nodes but
                    # not all ten, which is the normal cold case now that we read to ten.
                    _panel_now = view.get("results_ranked")
                    _panel_now = _panel_now if isinstance(_panel_now, list) else None
                    _added: list[str] = []
                    for nid in _missing:
                        card = fresh_cards.get(nid)
                        if not card:
                            continue
                        _snip = (card.get("snippet") or "").strip()
                        # Same bar as the streaming emit — a snippet that is a nav dump is not
                        # evidence, and a provisional card is the ONLY thing a cold call shows.
                        if not usable_discovery_text(_snip):
                            continue
                        _scores[nid] = float(card.get("score") or 0.0)
                        # full/highlight so the card is not emitted with answer:null (see above).
                        _info[nid] = {"label": card.get("label"), "snippet": _snip,
                                      "full": _snip, "highlight": _snip,
                                      "source_url": card.get("source_url"), "fresh": True}
                        _added.append(nid)
                    if _added:
                        # MERGE BY SCORE, do not append. Appending put provisional cards after the
                        # ranked hits regardless of score, so the panel's order and the `score`
                        # field disagreed — rank 1 could show 0.61 above a rank 2 showing 0.70,
                        # and a caller reading the payload had no way to explain the ordering.
                        def _by_score(ids: list[str]) -> list[str]:
                            return sorted(ids, key=lambda n: float(_scores.get(n) or 0.0), reverse=True)
                        ranked = _by_score(list(ranked) + _added)
                        if _panel_now is not None:
                            _panel_now = _by_score(list(_panel_now) + _added)
                    view["ranked"] = ranked
                    if _panel_now is not None:
                        view["results_ranked"] = _panel_now
            except Exception as e:
                grow_note = "could not expand coverage for this query"
                logger.warning(f"api grow-on-miss failed for '{q[:50]}': {e}")
        elif allowed:
            grow_note = "limited to existing material for this query"

    scores, info = view.get("scores") or {}, view.get("info") or {}
    _panel = view.get("results_ranked") or ranked
    # include_neighbors=true → the qualifier-excluded near-neighbors ride along in a separate
    # `neighbors` field (same shape), so agents that want the graph's periphery get it in one
    # call; /v1/graph remains the full-graph surface.
    _want_nb = bool(args.get("include_neighbors"))
    _nb_ids = [i for i in ranked if i not in set(_panel)][:top_k] if _want_nb else []
    # min_results applies to the FINAL set only. The early pre-grow emit above deliberately does
    # NOT top up: that serve happens before the grow decision, and inflating its count is how you
    # end up looking satisfied on a thin topic instead of going to the web for it.
    results = _panel_cards(view, top_k, mct, min_results=min_results)
    # NEVER RETRACT (see the docstring): anything already streamed keeps its place in the set.
    # The post-grow re-serve runs a narrow pool for speed and can drop a pre-existing result this
    # same call already found — that is the speed dial talking, not a verdict on the result.
    # Dedup this merge by URL as well as by node_id. Keying on node_id alone is how the SAME PAGE
    # reached two ranks of one response — a card streamed during the grow and the panel's own card
    # for the same URL carry different ids, so neither saw the other. Reported three times from
    # live sessions (homelabstarter at ranks 2 and 10, xylentis at 4 and 15, github at 17 and 20),
    # and it is why a response could exceed top_k: this append never respected the cap either.
    # _panel_cards already dedups the panel; this is the other door into the same set.
    _final = {c["node_id"] for c in results if c.get("node_id")}
    _final_urls = {u for u in (_canon_url(c.get("source_url") or "") for c in results) if u}
    for nid, c in _sent.items():
        if nid in _final:
            continue
        _u = _canon_url(c.get("source_url") or "")
        if _u and _u in _final_urls:
            logger.info(f"never-retract merge: skipped same-URL duplicate {_u[:60]}")
            continue
        if _u:
            _final_urls.add(_u)
        results.append(c)
    for _i, _r in enumerate(results, 1):      # 1..N in served order
        _r["rank"] = _i
    for _c in _emit(results):                 # anything the panel added after the last stream
        _seqn += 1
        yield {"type": "result", "result": _c, "seq": _seqn}
    neighbors = []
    for qid in _nb_ids:
        i = info.get(qid) or {}
        neighbors.append({"node_id": qid, "label": i.get("label"), "score": scores.get(qid),
                          "snippet": i.get("snippet"), "source_url": i.get("source_url"),
                          "neighbor": True})
    top = results[0] if results else {}
    featured, featured_rank = _featured(results)
    # THE ANSWER IS COMPOSED, NOT COPIED. It used to be results[0]'s raw body, chosen by RANKING
    # — which answers "which page is most relevant", not "what is the answer". On a real query
    # that shipped a navigation menu as the answer ("Menu Our approach What we do Our strategy…")
    # while the decision-relevant sentence sat in a lower-ranked result, and no quality signal
    # could catch it: a nav bar is not thin, not a doorway, and scored 0.70.
    #
    # extractive_answer already solved this and search simply never used it. _citable keeps only
    # results that literally cover the question — the "answers what was asked" test, as opposed
    # to "is a good source" — and compose_extractive takes the single best sentence from each,
    # drops near-duplicates and stitches them with per-source citations. Zero-LLM, reusing the
    # query vector the search already computed, so the cost is a few string operations.
    #
    # Falls back to the featured node whenever composition finds nothing on-topic: a weak answer
    # from a named source beats an empty field, and the caller still has results[] either way.
    _composed: dict = {}
    if results:
        try:
            from retrieval import highlight as _hl
            _cit = await _citable(q, results)
            if _cit:
                _srcs = [{"qa_id": r.get("node_id"), "label": r.get("label"),
                          "source_link": r.get("source_url"),
                          "answer": r.get("answer") or r.get("snippet") or "",
                          "date": r.get("content_date")} for r in _cit[:6]]
                # No query vector and no sentence vectors: compose_extractive falls back to
                # lexical sentence selection, which costs nothing extra. The embed and the
                # per-node vector fetch belong to extractive_answer, which is the tool a caller
                # picks when they want the best possible composition.
                _composed = _hl.compose_extractive(q, _srcs) or {}
        except Exception as _ce:
            logger.warning(f"search: answer composition failed for '{q[:40]}': {_ce}")
            _composed = {}
    out = {
        "matched": bool(results),
        "mode": mode,
        # The BEST evidence in the set, not whatever sits at rank 1. Ordering is coverage-first
        # and `score` is explicitly not the sort key, so reading rank 1's score as "confidence"
        # reported an arbitrary item: measured live at 0.6893 on a set whose best member scored
        # 0.6965, and 0.7333 on one whose best was 0.7626. A caller reads this as "how good is
        # the strongest thing you found" and now that is what it is.
        "confidence": (max((r.get("score") or 0) for r in results) if results else None),
        "count": len(results),
        "grew": grew,
        # Growth visibility (founder 2026-07-18): growing=True → more pages are landing right
        # now, re-ask shortly; fresh_node_ids → the nodes that arrived from the web THIS call.
        "growing": growing or None,
        "fresh_node_ids": grown_ids or None,
        "results": results,
        # WHY THE ORDER IS NOT score-DESCENDING. Reported three times as a bug, and it is not a
        # ranking fault — it is a payload that shows one number and sorts by another. Ordering is
        # coverage-first: how much of the query a result actually covers, whether it is a real
        # page rather than a doorway, locality, then quality, and `score` only breaks ties inside
        # that. A caller comparing two adjacent scores cannot see any of it, so the payload now
        # says so outright instead of leaving them to infer a bug from 0.72 sitting above 0.73.
        **({"ordering": (
            "coverage-first: query coverage, then page quality and locality; `score` is "
            "topical relevance and is NOT the sort key — expect it to be non-monotonic "
            "down the list")} if results else {}),
        # Recency as its own axis, deliberately NOT folded into `confidence`. A well-supported
        # answer resting on old sources is exactly the dangerous case, and averaging the two
        # would hide it behind a single reassuring number.
        # Only when there ARE results. On an empty set the block used to read "no publication
        # dates on the supporting sources — currency unknown", which describes undated sources
        # rather than the absence of any, and a consuming agent could read a total miss as a
        # weak-currency signal. Same for `ordering`: describing the sort of nothing is noise.
        **({"evidence_recency": _er} if results and (_er := _evidence_recency(results)) else {}),
        "neighbors": neighbors or None,
        # Legacy single-answer fields. These are the words a user actually reads as the answer,
        # so they come from the best ELIGIBLE result (see _featured), not simply from rank 1.
        "answer": (_composed.get("answer")
                   or featured.get("answer") or featured.get("snippet")),
        # Which sources the composed answer actually quotes — the answer stops being an
        # unattributable blob the moment it is stitched from more than one result.
        **({"answer_citations": _composed["citations"]} if _composed.get("citations") else {}),
        **({"answer_composed": True} if _composed.get("answer") else {}),
        "snippet": featured.get("highlight") or featured.get("snippet"),
        "source_link": featured.get("source_url"),
        "label": featured.get("label"),
        # Transparent when the quote did not come from the top-ranked result, so a caller can
        # always trace which result spoke rather than having to assume it was the first.
        **({"answer_from_rank": featured_rank} if featured_rank > 1 else {}),
    }
    if grow_note:
        out["note"] = grow_note
        # Two kinds of note, and only one of them belongs in front of a model. A LIMIT note
        # changes what the caller should do or say ("this account has reached its limit").
        # A PROGRESS note only advertises that more is coming, which is our operational state
        # — a model repeats it to the end user, and it is exactly the "more on the way"
        # narration we do not want. The MCP layer drops progress notes on the founder's call;
        # REST keeps both, because an integrator polling for a fuller set does need it.
        out["note_kind"] = "progress" if grow_note in PROGRESS_NOTES else "limit"
    if not results:
        if scope == "internal":
            # SCOPE IS A PROMISE, and the old copy broke it: an internal-scope miss told the
            # caller to grow, i.e. to go outside the very boundary they had just asked us to
            # stay inside. Reported live. An empty internal result means one thing only — this
            # workspace holds nothing on the subject — and the remedy is theirs, not ours.
            out["message"] = ("Nothing in this workspace's own knowledge matches. Widen with "
                              "scope='all' to include public knowledge, or add the material to "
                              "the workspace.")
        elif not grow_ok:
            out["message"] = "Nothing held on this yet — call again with grow=true to have it researched."
        elif growing:
            # Growth IS running (run-8 found the old branch calling this state "unavailable" while
            # the same response carried fresh_node_ids) — say so, don't tell the caller to debug.
            out["message"] = "Nothing held on this yet — more is being gathered; re-ask in a few seconds."
        elif grow_note and any(w in grow_note for w in ("cap", "not configured", "unavailable", "failed")):
            out["message"] = ("Nothing held on this yet, and coverage could not be expanded — "
                              "retry, or raise grow_timeout_seconds.")
        else:
            out["message"] = "Nothing held on this yet — nothing became available in time; retry shortly."
    # Cache the SERVED payload, not the pre-filter dict. Caching `out` meant a cache hit answered
    # with explicit "growing": null / "neighbors": null / "fresh_node_ids": null keys that a fresh
    # serve of the same query omits — the same request shape changing on the second call, purely
    # because of where the cache write sat relative to the None-filter.
    payload = {k: v for k, v in out.items() if v is not None or k in ("matched", "results")}
    if results and not grew and mode == "replay":
        if len(_SERVE_CACHE) >= _SERVE_MAX:
            _evict_oldest(_SERVE_CACHE, _SERVE_MAX * 3 // 4)
        _SERVE_CACHE[_ck] = (_time.monotonic(), dict(payload))
    yield {"type": "done", "response": payload}


async def t_search_graph(viewer: Viewer, args: dict, *, max_results: int = 50) -> dict:
    """The SEARCH GRAPH — exactly what the workspace front-end paints after a search: the
    result nodes, the related near-neighbor nodes around them (the viewer's 0.25 exploration
    floor — context around the answers, same two layers as the front-end's cards + surrounding
    graph), and the edges among them all. One serve at the widened floor, split at the normal
    relevance threshold into 'result' vs 'related' roles. Zero-LLM cached read — run search/
    extractive_answer first when the topic may need web growth, then ask for its graph."""
    q = str(args.get("query") or "").strip()
    if not q:
        return {"error": "query is required"}
    cap = max(1, min(100, int(max_results or 50)))
    try:
        related_n = max(0, min(int(args.get("related", 8)), 30))
    except (TypeError, ValueError):
        related_n = 8
    from routers import graph_view as _gv
    principal = _read_principal(viewer)
    # Same location resolution as t_search: explicit `location` arg > key owner's profile > IP.
    _ip = str(args.get("_ip") or "")
    _gcity = _gcountry = _gcc = _gsub = ""
    try:
        from clients import geo as _geo_mod
        _loc = None
        _loc_q = str(args.get("location") or "").strip()
        if _loc_q:
            _fwd = await _geo_mod.forward_geocode(_loc_q)
            if _fwd.get("source") != "none":
                _loc = _fwd
        if _loc is None and viewer.user_id:
            import user_geo as _user_geo
            _loc = await _user_geo.manual(viewer.user_id)
        if _loc is None and _ip:
            _loc = await _geo_mod.from_ip(_ip)
        if _loc:
            _gcity = _loc.get("city") or ""
            _gcountry = _loc.get("country") or ""
            _gcc = _loc.get("country_code") or ""
            _gsub = _loc.get("suburb") or ""
    except Exception:
        pass
    view = await _gv.graph_search(
        request=_StubRequest(_ip), q=q, as_of=None, filters=None, nl_filter=None,
        min_score=0.25, gcity=_gcity, gcountry=_gcountry, gcc=_gcc, gsub=_gsub,
        limit=None, pool=None, hl_precomputed_only=True, principal=principal)
    scores = view.get("scores") or {}
    ranked = view.get("ranked") or []
    floor = float(_gv._settings.viewer_relevance_threshold)
    result_ids = [i for i in ranked if (scores.get(i) or 0.0) >= floor][:cap]
    rset = set(result_ids)
    related_ids = [i for i in ranked
                   if i not in rset and 0.0 < (scores.get(i) or 0.0) < floor][:related_n]
    from graph.edges import get_subgraph
    g = await get_subgraph(viewer, result_ids + related_ids)
    for n in g.get("nodes", []):
        n.pop("question", None)               # hidden match key — never exposed
        n["score"] = scores.get(n["id"])
        n["role"] = "result" if n["id"] in rset else "related"
    return {"query": q, "result_ids": result_ids, "related_ids": related_ids,
            "nodes": g.get("nodes", []), "edges": g.get("edges", [])}


async def t_match(viewer: Viewer, args: dict, *, max_results: int = 50,
                  user_id: str = "", max_mb: int = 8) -> dict:
    from retrieval import match as match_mod

    def _num(key, default, lo, hi, cast=int):
        # Hostile-input surface: every dial parses safely and clamps server-side — junk
        # falls back to the default, out-of-range narrows to the bound, never a 500.
        try:
            v = args.get(key)
            return cast(default) if v is None else max(cast(lo), min(cast(hi), cast(v)))
        except (TypeError, ValueError):
            return cast(default)

    try:  # optional response-size dial; non-numeric → ignored (server clamps the range)
        mct = int(args["max_context_tokens"]) if args.get("max_context_tokens") is not None else None
    except (TypeError, ValueError):
        mct = None

    # ── Perception (optional) ────────────────────────────────────────────────────────────
    # media[] → clues, on the CALLER'S model and the caller's tokens (dev_api/perception.py).
    # The retrieval core below stays zero-LLM: it only ever sees text facets, whether the
    # caller typed them or their own model derived them. Derived clues come back in the
    # response so the caller can reject them and re-call with explicit attributes.
    attributes = list(args.get("attributes") or [])
    derived_clues: list[dict] = []
    perception: dict = {}
    if args.get("media"):
        from dev_api import perception as perception_mod
        try:
            out = await perception_mod.derive_clues(
                args, user_id, reserved=len(attributes),
                max_total=match_mod.MAX_ATTRIBUTES, max_mb=max_mb)
        except perception_mod.PerceptionError as e:
            # Caller-fixable → an honest, actionable body, never a 500 and never a silent
            # fall-through to a text-only match that would quietly ignore the media they sent.
            return {"matched": False, "coverage": "low", "candidates": [],
                    "attributes_evaluated": 0, "error": "perception_failed", "message": str(e)}
        if out:
            attributes = attributes + out["clues"]
            derived_clues = out["derived"]
            perception = out["perception"]

    result = await match_mod.match(
        attributes, viewer,
        # match does NOT inherit the search result cap. Identification needs a wide candidate
        # set to choose between — the tenant's api_max_results is a search-payload dial, and on
        # the trial fallback it is 25, which silently truncated every identification to 25
        # candidates no matter what the caller asked for. Floor of 100 (founder, 2026-07-27);
        # a plan allowing more than 100 still gets more.
        top_k=_num("top_k", 25, 1, max(100, int(max_results or 0))),
        per_attribute_k=_num("per_attribute_k", 25, 5, 100),
        max_context_tokens=mct,
        grow=args.get("grow") is not False,        # default ON — clue-driven, one round
        min_pool=_num("min_pool", 25, 0, 100),
        grow_timeout_seconds=_num("grow_timeout_seconds", 30.0, 5.0, 60.0, float),
        max_grow_queries=_num("max_grow_queries", 5, 1, 5),
        min_coverage=_num("min_coverage", 0.0, 0.0, 1.0, float),
        # Server-injected by the REST/MCP routers (trusted-hop extraction) — never a
        # client-supplied value; meters anonymous growth + anchors grow-prep geo/dates.
        ip=str(args.get("_ip") or ""))
    if derived_clues:
        result["derived_clues"] = derived_clues
        result["perception"] = perception
    return result


async def t_get_node(viewer: Viewer, args: dict) -> dict:
    nid = str(args.get("node_id") or "").strip()
    if not nid:
        return {"error": "node_id is required"}
    from graph.nodes import get_node
    node = await get_node(nid, viewer)
    if not node:
        return {"error": "node not found or not visible"}
    node = dict(node)
    node["question"] = ""   # hidden match key — never exposed (same as GET /brain/nodes/{id})
    # Attribution: the whitelisted PUBLIC author block (byline + LinkedIn-verified/accredited
    # badges), never the raw created_by (which carries the internal user_id).
    from routers.nodes import public_author
    node["author"] = public_author(node)
    node.pop("created_by", None)
    # Metadata: keep it (api_contrib attributes live here) but scrub the contributing
    # client's id — another workspace's key id is not the reader's business.
    meta = node.get("metadata")
    if isinstance(meta, str):
        import json as _json
        try:
            meta = _json.loads(meta)
        except Exception:
            meta = None
    if isinstance(meta, dict):
        meta.pop("contributed_by", None)
        node["metadata"] = meta
    return node


async def t_node_context(viewer: Viewer, args: dict) -> dict:
    nid = str(args.get("node_id") or "").strip()
    if not nid:
        return {"error": "node_id is required"}
    from graph.edges import get_neighborhood
    g = await get_neighborhood(viewer, nid)
    for n in g.get("nodes", []):
        n.pop("question", None)   # hidden match key
    cluster = None
    cid = next((n.get("cluster_id") for n in g.get("nodes", []) if n["id"] == nid), None)
    if cid:
        from database import get_knowledge_pool
        row = await (await get_knowledge_pool()).fetchrow(
            "SELECT cluster_id::text AS cluster_id, label, summary, member_count "
            "FROM sb_clusters WHERE cluster_id=$1::uuid", cid)
        cluster = dict(row) if row else None
    return {"anchor": nid, "nodes": g.get("nodes", []), "edges": g.get("edges", []),
            "cluster": cluster}


async def t_conflicts(viewer: Viewer, args: dict) -> dict:
    nid = str(args.get("node_id") or "").strip()
    if not nid:
        return {"error": "node_id is required"}
    from graph.edges import get_conflicts
    return {"node_id": nid, "conflicts": await get_conflicts(nid, viewer)}


async def t_clusters(viewer: Viewer, args: dict) -> dict:
    from routers.graph_view import clusters as clusters_ep
    res = await clusters_ep(principal=_read_principal(viewer))
    items = res.get("clusters", [])
    cid = str(args.get("cluster_id") or "").strip()
    if cid:
        items = [c for c in items if c.get("cluster_id") == cid or c.get("parent_cluster_id") == cid]
    limit = max(1, min(int(args.get("limit") or 100), 500))
    return {"clusters": items[:limit], "total_visible": res.get("total_visible", 0)}


async def t_get_source_raw(viewer: Viewer, args: dict) -> dict:
    sid = str(args.get("source_id") or "").strip()
    if not sid:
        return {"error": "source_id is required"}
    from routers.sources import snapshot
    try:
        res = await snapshot(sid, principal=_read_principal(viewer))
    except Exception:
        return {"error": "source not found or not visible"}
    text = res.get("snapshot") or ""
    offset = max(0, int(args.get("offset") or 0))
    max_chars = max(200, min(int(args.get("max_chars") or 20000), 20000))
    return {"source_id": res.get("source_id"), "url": res.get("url"), "title": res.get("title"),
            "total_chars": len(text), "offset": offset,
            "text": text[offset:offset + max_chars],
            "truncated": offset + max_chars < len(text)}


async def _bg_fill(q: str, viewer: Viewer, ip: str = "") -> Optional[str]:
    """Cap-checked, DETACHED background grow — the API twin of the viewer's invisible
    'N from index · finding more…' supplement. Never blocks the caller; grown pages are
    archived + partitioned, so the next ask serves them instantly. Returns a response
    note, or None when growth is unavailable/capped (the caller's answer still serves)."""
    import asyncio as _asyncio

    from loguru import logger

    import billing as billing_mod
    from routers import graph_view as _gv
    if _gv._grow_stream is None or not _gv.web_search.available():
        return None
    tid = viewer.tenant_id
    try:
        if tid:
            _cap = _gv._settings.sb_growth_daily_cap
            # Atomic gate FIRST (2026-07-18 audit MED): growth_count_today→log_growth is
            # check-then-act, so N concurrent thin-topic calls all read count<cap before any
            # log lands and all overspend. rate_allow is an atomic Redis INCR-with-cap, so at
            # most `cap` grows/day pass even under burst; the DB count stays the backstop.
            if not await billing_mod.rate_allow(f"apigrow:{tid}", per_day=_cap):
                return None
            if await billing_mod.growth_count_today(tid) >= _cap:
                return None
            await billing_mod.log_growth(tid, q)
    except Exception as e:      # fail-closed, same as t_search's cap check
        logger.warning(f"api answer bg-fill cap check failed (fail-closed): {e}")
        return None
    try:
        eplan = await billing_mod.extraction_plan(tid or "")
        _cc = ""
        try:
            import user_geo as _user_geo
            _man = await _user_geo.manual(viewer.user_id)
            _cc = ((_man or {}).get("country_code") or "").strip()
        except Exception:
            _cc = ""
        grow_q, grow_ttl, user_cc = await _grow_prep(q, tid, ip, cc=_cc)

        async def _bg() -> None:
            async for _ in _gv._grow_stream(grow_q, viewer, eplan,
                                            ttl_days=grow_ttl, country=user_cc):
                pass

        task = _asyncio.create_task(_bg())
        _BG_GROWS.add(task)
        task.add_done_callback(_BG_GROWS.discard)
        return "topic is thin — backfilling from the live web in the background; the next call sees more sources"
    except Exception as e:
        logger.warning(f"api answer bg-fill failed for '{q[:50]}': {e}")
        return None


async def t_extractive_answer(viewer: Viewer, args: dict, *, max_results: int = 50) -> dict:
    """One call, one cited answer — the API's core promise, serving EXACTLY like the workspace
    front-end (its MIN_RESULTS=10 pattern):

      * topic already partitioned (ANY stored paras above the floor) → answer INSTANTLY from
        them — never block an answerable ask on the web;
      * under 10 results → additionally fire a cap-checked BACKGROUND grow to fill the topic
        (the viewer's invisible 'finding more…'), per-query cooldown so repeats don't re-spend
        discovery;
      * nothing stored at all → grow blocks only until the FIRST snippet-first node lands
        (min_results=1 → early-exit 1; the growth graph creates nodes from search-engine
        snippets BEFORE any page scrape) and answers directly on that snippet — the full
        scrape/tiling deepens in the background, same as the viewer.

    Composition is ZERO-LLM extractive (best on-topic sentences verbatim, per-source
    citations). Whenever ANY result serves, an answer serves (worst case: the top result's own
    highlight/snippet, cited) — the only empty answer left is a genuine web-wide miss, returned
    honestly so the calling agent doesn't invent one.

    NB: this used to delegate to graph_view.graph_answer, which went PAID-only (2026-07-14) and
    therefore returned {} for the dev principal on EVERY query — hit or miss. Composed here now."""
    from loguru import logger

    q = str(args.get("query") or "").strip()
    if len(q) < 3:
        return {"error": "query is required"}
    # Serve through t_search: same ranking gates, same grow + per-tenant caps, same replay
    # cache. min_results=1 = grow blocks ONLY on a true empty (the on-topic wait-gate then
    # decides when the pool is answer-worthy). top_k is deliberately NOT set: an unset dial
    # keeps the viewer's FULL retrieval pool and — workspace parity (founder 2026-07-18) —
    # EVERY result above the relevance threshold serves in the response (plan-ceiling bound),
    # never an arbitrary 10. The composed answer sits above the full result set, exactly like
    # the viewer's featured answer above its cards; max_context_tokens budgets the payload.
    sargs: dict = {"query": q, "min_results": 1}
    for k in ("grow", "grow_timeout_seconds", "min_score", "as_of", "mode", "scope",
              "max_context_tokens", "location", "_ip"):
        if args.get(k) is not None:
            sargs[k] = args[k]
    res = await t_search(viewer, sargs, max_results=max_results)
    if res.get("error"):
        return res
    results = res.get("results") or []
    fresh_ids = set(res.get("fresh_node_ids") or [])
    if fresh_ids:
        # Show WHEN the web grow arrived: flag the results that landed from the live web in
        # THIS call — the API's version of the viewer's cards streaming in.
        results = [({**r, "fresh": True} if r.get("node_id") in fresh_ids else r)
                   for r in results]
    growing = bool(res.get("growing"))
    base: dict = {"matched": bool(results), "grew": bool(res.get("grew")), "extractive": True,
                  "count": len(results)}
    if res.get("note"):
        base["note"] = res["note"]
    # Viewer parity (front-end MIN_RESULTS=10): answerable-but-thin topic → serve NOW, fill in
    # the BACKGROUND. Cooldown per query|tenant mirrors /graph/grow's churn guard (a query that
    # settles at 6-9 results must not re-grow on every ask).
    if results and len(results) < 10 and not base["grew"] and args.get("grow") is not False:
        import time as _time
        fkey = f"{' '.join(q.lower().split())[:120]}|{viewer.tenant_id}"
        _fnow = _time.monotonic()
        if _fnow - _FILL_COOLDOWN.get(fkey, float("-inf")) >= _FILL_COOLDOWN_S:
            if len(_FILL_COOLDOWN) > _FILL_MAX:
                _FILL_COOLDOWN.clear()
            _FILL_COOLDOWN[fkey] = _fnow
            fill_note = await _bg_fill(q, viewer, str(args.get("_ip") or ""))
            if fill_note:
                growing = True
                # Bust this query's replay-cache entries so the arriving pages surface on the
                # NEXT ask instead of after the full 120s TTL.
                for _k in [k for k in _SERVE_CACHE
                           if k.startswith(f"{q}|{viewer.tenant_id}|")]:
                    _SERVE_CACHE.pop(_k, None)
                if not base.get("note"):
                    base["note"] = fill_note
    if growing:
        # Growth visibility: fresh pages are landing right now — tell the caller when to re-ask.
        base["growing"] = True
        base["refresh_after_seconds"] = 20
    if not results:
        # Genuine miss even after (or without) growth. Explicit no-answer contract: the message
        # tells the calling agent NOT to fabricate — an honest empty beats a hallucinated fill.
        return {**base, "answer": None, "citations": [], "results": [],
                "message": res.get("message")
                or "No grounded answer found in the brain or on the live web — do not invent one."}

    # THE APPROPRIATENESS LINE (compose-side, never blocking): well-seasoned near-neighbor
    # results stay fully visible in results[], but only results that actually COVER the query
    # become the CITED answer — a near-topic page must never speak for a question it doesn't
    # answer. When nothing citable exists yet, say so honestly; if growth is in flight the
    # caller is told the right pages are arriving and when to re-ask.
    import asyncio as _asyncio

    from clients import embeddings
    from retrieval import highlight as highlight_mod, sentence_index

    async def _qvec_safe():
        try:  # LRU-cached: the serve above already embedded this exact query
            return await embeddings.embed_query(q)
        except Exception:
            return None

    async def _sv_safe(ids: list[str]) -> dict:
        try:
            return await sentence_index.get_sentences_bulk(ids)
        except Exception:
            return {}

    # Citability probe, query vector, and sentence vectors are independent IO — overlap them
    # (sv fetched for the results[:12] superset so it never has to wait on the citable split).
    citable, qvec, sv = await _asyncio.gather(
        _citable(q, results), _qvec_safe(),
        _sv_safe([r["node_id"] for r in results[:12]]))
    if not citable:
        msg = ("The stored results are related but none covers this exact question"
               + (" — fresh pages are arriving from the live web; ask again shortly."
                  if growing else " — try rephrasing, or read the results list directly."))
        return {**base, "answer": None, "citations": [], "results": results, "message": msg}
    top6 = citable[:6]
    srcs = [{"qa_id": r["node_id"], "label": r.get("label"),
             "source_link": r.get("source_url"),
             "answer": r.get("answer") or r.get("snippet") or "",
             "date": r.get("content_date"),
             "sentence_vectors": sv.get(r["node_id"]) or None} for r in top6]
    comp: dict = {}
    try:
        if highlight_mod.is_list_query(q):
            comp = highlight_mod.compose_list(q, srcs, qvec=qvec) or {}
        if not comp:
            comp = highlight_mod.compose_extractive(q, srcs, qvec=qvec) or {}
    except Exception as e:
        logger.warning(f"extractive_answer compose failed for '{q[:50]}': {e}")
        comp = {}
    if not comp.get("answer"):
        # Citable results exist but no sentence cleared the composer's bars — still never blank:
        # the top CITABLE result's own query-matched highlight (or snippet) answers, cited.
        top = citable[0]
        comp = {"answer": (top.get("highlight") or top.get("snippet")
                           or (top.get("answer") or "")[:400] or None),
                "citations": [{"id": top.get("node_id"), "label": top.get("label"),
                               "source_link": top.get("source_url")}]}
    return {**base, "answer": comp.get("answer"), "citations": comp.get("citations") or [],
            "confidence": res.get("confidence"),
            # The FULL above-threshold result set (workspace parity: featured answer above, every
            # card below) — the agent picks from the set, never limited to the composed sources.
            "results": results}


async def t_suggest(viewer: Viewer, args: dict) -> dict:
    q = str(args.get("q") or args.get("query") or "").strip()
    if not q:
        return {"error": "q is required"}
    from routers.search import suggest
    return await suggest(q=q, limit=max(1, min(int(args.get("limit") or 8), 20)),
                         principal=_read_principal(viewer))


async def t_site(viewer: Viewer, args: dict) -> dict:
    """Site card for a pasted link: what this URL's site IS, its own pages, and its social
    profiles — or an honest 'no live site' when the domain doesn't resolve.

    Zero-LLM. One cached fetch of the site's own homepage (6h server-side cache), rate-limited
    per tenant because it is the one read path that reaches out to a caller-chosen host. Every
    URL passes the shared SSRF guard: http(s) only, public addresses only, resolved before any
    request is made."""
    from retrieval import site_lookup
    raw = str(args.get("url") or args.get("q") or args.get("query") or "").strip()
    if not raw:
        return {"error": "url is required"}
    target = site_lookup.parse_url_query(raw)
    if not target:
        return {"error": "not a URL — pass a link or a bare domain (example.com)"}
    import billing as billing_mod
    ident = getattr(viewer, "tenant_id", "") or str(args.get("_ip") or "unknown")
    if not await billing_mod.fetch_rate_allow("site_api", ident, 120, 3600):
        return {"error": "rate limit: too many site lookups this hour"}
    prof = await site_lookup.profile(target)
    if prof is None:
        return {"error": "not a URL — pass a link or a bare domain (example.com)"}
    return prof


async def t_dataset_rows(viewer: Viewer, args: dict) -> dict:
    ids = _ids(args)
    if not ids:
        return {"error": "node_ids is required"}
    from analysis import dataset as ds
    ctx = await ds.load_context(viewer, ids,
                                derived=args.get("derived"), derived_meta=args.get("derived_meta"),
                                filter=args.get("filter"))
    limit = max(1, min(int(args.get("limit") or 500), 500))
    cols = args.get("columns") if isinstance(args.get("columns"), list) else None
    rows = []
    for r in ctx.recs[:limit]:
        row = dict(r)
        row["degree"] = int(ctx.deg.get(r["id"], 0))
        row["text"] = (row.get("text") or "")[:1200]
        if cols:
            keep = set(cols) | {"id"}
            row = {k: v for k, v in row.items() if k in keep}
        rows.append(row)
    return {"count": len(ctx.recs), "returned": len(rows), "rows": rows,
            "columns_available": ["id", "label", "topic", "cluster", "cluster_id", "domain",
                                  "origin", "centrality", "authority_tier", "score", "recency",
                                  "age_days", "entities", "modalities", "created_at",
                                  "source_url", "text", "degree"]}


_DEFAULT_WIDGETS = ["overview", "table", "distributions", "embedding", "clusters",
                    "keywords", "relationships", "correlations"]


async def t_analyze_dataset(viewer: Viewer, args: dict) -> dict:
    ids = _ids(args)
    if not ids:
        return {"error": "node_ids is required"}
    from analysis import dataset as ds
    want = [w for w in (args.get("widgets") or _DEFAULT_WIDGETS) if w in ds.WIDGETS][:28]
    params: dict[str, Any] = {}
    if isinstance(args.get("filter"), dict):
        params["filter"] = args["filter"]
    if isinstance(args.get("derived"), dict):
        params["_derived"] = args["derived"]
    if isinstance(args.get("derived_meta"), dict):
        params["_derived_meta"] = args["derived_meta"]
    out: dict[str, Any] = {}
    for key in want:
        out[key] = await ds.compute_widget(viewer, ids, key, dict(params))
    return {"widgets": out, "widgets_available": list(ds.WIDGETS.keys())}


async def t_analyze_widget(viewer: Viewer, args: dict) -> dict:
    ids = _ids(args)
    key = str(args.get("widget") or args.get("key") or "")
    from analysis import dataset as ds
    if key not in ds.WIDGETS:
        return {"error": f"unknown widget '{key}'", "widgets_available": list(ds.WIDGETS.keys())}
    params = args.get("params") if isinstance(args.get("params"), dict) else {}
    # Caller-LLM plug-in points: derived columns re-enter the numeric engine here.
    if isinstance(args.get("derived"), dict):
        params["_derived"] = args["derived"]
    if isinstance(args.get("derived_meta"), dict):
        params["_derived_meta"] = args["derived_meta"]
    if isinstance(args.get("filter"), dict):
        params["filter"] = args["filter"]
    payload = await ds.compute_widget(viewer, ids, key, params)
    return {"widget": key, "payload": payload}


async def t_analyze_expand(viewer: Viewer, args: dict) -> dict:
    ids = _ids(args)
    if not ids:
        return {"error": "node_ids is required"}
    from analysis import augment
    return await augment.related_existing(viewer, ids, int(args.get("count") or 0))


async def t_analyze_predict(viewer: Viewer, args: dict) -> dict:
    ids = _ids(args)
    labeled = args.get("labeled") if isinstance(args.get("labeled"), dict) else {}
    if not ids or not labeled:
        return {"error": "node_ids and labeled ({node_id: label}) are required"}
    from analysis import predict as pred
    return await pred.predict_labels(viewer, ids, labeled)


async def t_usage(tenant_id: str, args: dict) -> dict:
    from dev_api import limits
    return await limits.usage_summary(tenant_id)


# ---------------------------------------------------------------- writes

async def t_upload_media(viewer: Viewer, user_id: str, args: dict, *, max_mb: int = 8) -> dict:
    fname = str(args.get("filename") or "upload.bin")[:200]
    mime = str(args.get("mime") or "application/octet-stream")[:100]
    b64 = args.get("content_base64") or ""
    try:
        data = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError):
        return {"error": "content_base64 is not valid base64"}
    from graph import contrib
    return await contrib.upload_media(viewer=viewer, user_id=user_id, filename=fname,
                                      mime=mime, data=data,
                                      visibility=args.get("visibility"), max_mb=max_mb)


async def t_contribute_node(viewer: Viewer, user_id: str, client_id: str, args: dict) -> dict:
    from graph import contrib
    return await contrib.contribute_node(
        viewer=viewer, user_id=user_id, client_id=client_id,
        label=str(args.get("label") or ""), body=str(args.get("body") or ""),
        attributes=args.get("attributes"),
        media_ids=args.get("media_ids") if isinstance(args.get("media_ids"), list) else None,
        matched_node_ids=(args.get("matched_node_ids")
                          if isinstance(args.get("matched_node_ids"), list) else None),
        links=args.get("links") if isinstance(args.get("links"), list) else None,
        visibility=args.get("visibility"),
        allowed_roles=args.get("allowed_roles") if isinstance(args.get("allowed_roles"), list) else None,
        allowed_users=args.get("allowed_users") if isinstance(args.get("allowed_users"), list) else None,
        source_url=args.get("source_url"))


async def t_link_nodes(viewer: Viewer, args: dict) -> dict:
    from graph import contrib
    return await contrib.link_nodes(
        viewer=viewer, from_node=str(args.get("from_node") or ""),
        to_node=str(args.get("to_node") or ""),
        edge_type=str(args.get("edge_type") or "related"),
        score=float(args.get("score") or 0.9))


# ---------------------------------------------------------------- forum + feed (community layer)

def _pub_author(v: Any) -> Optional[dict]:
    """Author block for API readers: display fields only, never the internal user_id
    (same principle as t_get_node's created_by scrub)."""
    if isinstance(v, dict):
        out = {k: v[k] for k in ("name", "title", "headline") if v.get(k)}
        return out or None
    return None


async def t_forum_threads(viewer: Viewer, args: dict) -> dict:
    """Zero-LLM forum browse — the same viewer-scoped read the /forum UI uses: threads ranked
    hot|top|new with score/answer counts, plus the visible sections (categories) so the agent
    can navigate. Visibility is the node gate itself — public forum + the key's workspace."""
    import forum_store
    sort = str(args.get("sort") or "hot")
    try:
        limit = max(1, min(int(args.get("limit") or 30), 100))
    except (TypeError, ValueError):
        limit = 30
    scope = str(args.get("scope") or "")
    out = await forum_store.list_threads(
        viewer, category=str(args.get("category") or ""),
        scope=(scope if scope in ("public", "company") else ""), sort=sort, limit=limit)
    for t_ in out.get("threads", []):
        t_["author"] = _pub_author(t_.pop("created_by", None))
    out["categories"] = await forum_store.list_categories(viewer)
    return out


async def t_forum_thread(viewer: Viewer, args: dict) -> dict:
    """One thread + its answers (votes-ranked, accepted answer pinned first). Zero-LLM."""
    import forum_store
    tid = str(args.get("thread_id") or args.get("qa_id") or "").strip()
    if not tid:
        return {"error": "thread_id is required"}
    # Validate the id shape BEFORE it reaches the uuid-typed WHERE (a non-UUID raises asyncpg
    # DataError at bind → raw 500). Same guard the sibling node reads use.
    import uuid as _uuid
    try:
        _uuid.UUID(tid)
    except (ValueError, AttributeError, TypeError):
        return {"error": "thread not found"}
    try:
        out = await forum_store.get_thread(viewer, tid)
    except forum_store.ForumError as e:
        return {"error": str(e)}
    except Exception:
        return {"error": "thread not found"}
    out["author"] = _pub_author(out.pop("created_by", None))
    for a in out.get("answers", []):
        a.pop("user_id", None)
    return out


async def t_feed(viewer: Viewer, args: dict) -> dict:
    """The workspace's chronological post feed (posts=nodes; comment/reaction counts attached).
    Zero-LLM, one query — the same read the workspace feed UI runs."""
    from fastapi import HTTPException
    from routers.posts import feed as feed_ep
    try:
        out = await feed_ep(kind=str(args.get("kind") or ""),
                            limit=max(1, min(int(args.get("limit") or 30), 100)),
                            before=str(args.get("before") or ""),
                            principal=_read_principal(viewer))
    except HTTPException as e:
        return {"error": str(e.detail)}
    except (TypeError, ValueError):
        return {"error": "bad limit"}
    for p in out.get("posts", []):
        p["author"] = _pub_author(p.pop("created_by", None))
    return out


# ---------------------------------------------------------------- skills (company-brain layer)

async def t_list_skills(viewer: Viewer, args: dict) -> dict:
    """Zero-LLM: the workspace's compiled skills (name/version/status/freshness)."""
    import skills as skills_mod
    return await skills_mod.list_skills(viewer)


async def t_get_skill(viewer: Viewer, args: dict) -> dict:
    """Zero-LLM: full SKILL artifact (body_md + structured steps) + read-time staleness probe."""
    import skills as skills_mod
    try:
        version = int(args["version"]) if args.get("version") is not None else None
    except (TypeError, ValueError):
        version = None
    try:
        return await skills_mod.get_skill(viewer, str(args.get("name") or ""), version)
    except skills_mod.SkillError as e:
        return {"error": str(e)}


async def t_compile_skill(viewer: Viewer, user_id: str, args: dict) -> dict:
    """Enqueue an ASYNC skill compilation (uses the install's AI model, off the hot path).
    Returns immediately with {skill_id, status:'compiling'} — poll get_skill for the artifact."""
    import skills as skills_mod
    from auth import Principal
    principal = Principal(user_id=user_id, viewer=viewer, is_platform_admin=False)
    try:
        return await skills_mod.start_compile(
            principal, str(args.get("name") or ""), str(args.get("process_query") or ""),
            visibility=str(args.get("visibility") or "company"),
            allowed_roles=args.get("allowed_roles") if isinstance(args.get("allowed_roles"), list) else None,
            allowed_users=args.get("allowed_users") if isinstance(args.get("allowed_users"), list) else None)
    except skills_mod.SkillError as e:
        return {"error": str(e)}
