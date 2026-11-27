"""
Result quality scoring (sector-agnostic, spoof-hardened).

One transparent per-result score in [0,1] from signals a page CANNOT fake in its favour:
  • authority  — hostname class (gov/intergov/academic, or wire/data/journal). Hostname-anchored
                 (retrieval.authority): a URL path can never spoof it up.
  • doorway    — auto-generated directory/SEO-landing/on-site-search URLs (retrieval.graph_view
                 _is_doorway shape, mirrored here). URL-structure only.
  • thin       — a body with almost no prose (listing stub, nav-only page). Word count of the
                 STORED body — a spammer can pad, but padding a thin page doesn't make it a real
                 answer, and a genuine page already clears the bar; it only ever DEMOTES.
  • freshness  — content_date recency (server-captured at grow, never client-supplied).

SECURITY (founder: "safe against any hacks"):
  - Inputs are TRUSTED node fields — source_url / item_url (its own registrable host), the
    STORED body, content_date — with ONE query-derived exception: `first_party`, which says the
    query named the entity that publishes this page. That is caller-influenced by construction:
    someone can put a domain's name in their own query and lift that domain in their OWN result
    list. It is not an escalation — it changes nobody else's ranking, reveals nothing, and is
    the same thing typing a brand into any search engine does. It cannot be used to demote a
    rival: the signal only ever ADDS, and only to the host the query actually named.
  - authority + doorway are hostname/path-anchored (lookalike/path/IDN/credential spoofs
    rejected — see retrieval.authority + the dot-anchored patterns here).
  - The score only ever moves a result DOWN for low quality or UP for institutional authority;
    it is a soft tie-break UNDER the hard constraints (locality/coverage/geo) in the ranker, so
    even a maxed-out score can't pull an off-topic or wrong-place page to the top.
  - Bounded work: word count over the stored body (≤ node_chars), one date parse. No regex on
    unbounded attacker input.
  - Exposing the score/breakdown on the API leaks nothing exploitable — every signal is derivable
    from the public URL, so there is no secret to game.
"""
from __future__ import annotations

import datetime as _dt
import re

from retrieval.authority import authority_class

# Doorway/directory/SEO-landing + on-site-search URL structure (mirrors graph_view._is_doorway).
_DOORWAY_SEG = re.compile(r"/(?:landing|lp|whatsinstore|storefinder|find-?store|nearme|near-me)/")
_SEARCH_URL = re.compile(r"/search\b|[?&](?:q|find_desc|query|keyword)=")
_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-]{1,}")

_THIN_WORDS = 18          # a body under this many words is a stub/listing, not a real answer
_LEAN_WORDS = 60          # under this = lean (mild demote)
_FRESH_DAYS = 400         # content within ~13 months counts as fresh (mild boost)


def _is_doorway(url: str) -> bool:
    u = (url or "").lower()
    return bool(_DOORWAY_SEG.search(u) or _SEARCH_URL.search(u))


def _body_words(body: str) -> int:
    # Bounded: callers pass the stored excerpt (≤ node_chars); cap the scan defensively.
    return len(_WORD.findall((body or "")[:8000]))


def _fresh(content_date, today: "_dt.date | None") -> "bool | None":
    """True/False within the freshness window, or None when the node has no date (neutral)."""
    if not content_date:
        return None
    try:
        d = content_date if isinstance(content_date, _dt.date) else _dt.date.fromisoformat(str(content_date)[:10])
    except Exception:
        return None
    ref = today or _dt.date.today()
    return 0 <= (ref - d).days <= _FRESH_DAYS


def assess(source_url: str = "", body: str = "", content_date=None,
           item_url: str = "", today: "_dt.date | None" = None,
           first_party: bool = False, superseded: bool = False) -> dict:
    """A per-result quality assessment: {score, authority, doorway, thin, fresh, reasons}.
    score ∈ [0,1]; 0.5 is a neutral real page with no signals either way. Pure + total; never
    raises. `today` (caller's local date, IP-derived) anchors freshness; None → system date."""
    url = (item_url or source_url or "").strip()
    auth = authority_class(url)
    door = _is_doorway(url)
    words = _body_words(body)
    thin = words < _THIN_WORDS
    lean = (not thin) and words < _LEAN_WORDS
    fresh = _fresh(content_date, today)

    score = 0.5
    reasons: list[str] = []
    if auth == "gov":
        score += 0.30; reasons.append("authoritative source (gov/intergov/academic)")
    elif auth == "reference":
        score += 0.20; reasons.append("reference source (wire/data/journal)")
    # The subject's OWN site, when the query named it. Ranked between reference and gov: for
    # "what do YC partners look for", ycombinator.com is more authoritative than any commentary
    # about it, and the measured failure was that it scored identically to a content farm and
    # landed at rank 12. Query-dependent, so it is passed in rather than derived from the URL.
    if first_party:
        # ABOVE the gov/academic bonus on purpose. A .edu page about a DIFFERENT organisation
        # that happens to share a name scored 0.80 on institutional authority while the named
        # organisation's own site scored 0.75 — so the University of Washington's internal
        # "Global Innovation Fund" outranked globalinnovation.fund on a query about the latter,
        # and the composed answer quoted the wrong body's deadline. Being an institution is a
        # weaker claim than being THE SUBJECT: authority says "this source is generally
        # credible", first-party says "this source IS what you asked about".
        score += 0.35; reasons.append("the subject's own source")
    # A newer claim has replaced this one. Demoted, NOT excluded: it was true when written and
    # remains true about that time, which is what provenance and as_of time-travel rest on. Age
    # alone never triggers this — only an actual replacement does, so a history page nothing
    # supersedes is untouched.
    if superseded:
        score -= 0.25; reasons.append("superseded by a newer source")
    if door:
        score -= 0.40; reasons.append("directory/SEO-landing page")
    if thin:
        score -= 0.30; reasons.append("thin/stub content")
    elif lean:
        score -= 0.10; reasons.append("lean content")
    if fresh is True:
        score += 0.10; reasons.append("recent content")
    elif fresh is False:
        score -= 0.05; reasons.append("older content")

    score = max(0.0, min(1.0, round(score, 3)))
    return {"score": score, "authority": auth, "doorway": door,
            "thin": thin, "fresh": fresh, "superseded": bool(superseded), "reasons": reasons}


# Coarse ordinal for the ranker's lexicographic tuple: a stable soft tie-break UNDER the hard
# constraints. Buckets (not the raw float) so tiny score deltas never override coverage order.
def score_bucket(score: float) -> int:
    """0 (poor <0.35) · 1 (below-par) · 2 (neutral) · 3 (good) · 4 (excellent ≥0.8).

    The 'good' floor is 0.60, NOT 0.62, and the two hundredths matter. Base is 0.5, recency is
    +0.10 and staleness -0.05, so a plain page published today scored 0.60 and a plain page
    from 2022 scored 0.45 — and with the floor at 0.62 BOTH landed in bucket 2. Freshness was
    computed, attached to every card, and then arithmetically incapable of changing the order:
    2022 articles outranked same-day price data at equal coverage. 0.60 puts a fresh page in
    'good' and leaves a stale one in 'neutral', which is the one-bucket gap the tie-break needs.
    Nothing is pushed DOWN by this — no page changes bucket except upward across 0.60-0.62.
    """
    if score >= 0.80:
        return 4
    if score >= 0.60:
        return 3
    if score >= 0.45:
        return 2
    if score >= 0.35:
        return 1
    return 0
