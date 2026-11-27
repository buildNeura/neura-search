"""
Server-side content-type classification + opinion-intent detection (zero-IO, zero-LLM).

Mirrors the viewer's `nodeContentType` (graph_view._HTML) so RANKING can use the same signal the
badges already show: for a review-seeking query ("is X good", "X worth it?", "X reviews") a
retailer CATEGORY page or an engine's search-results container is a worse answer than a review,
forum thread, or article — even when its nav text cosine/coverage-matches the query. Verified
live: "Mark's shoe store good?" ranked nine marks.com catalog pages (socks, tops) above every
review because their chrome covered the query terms.

Sector-agnostic by construction: classification reads URL STRUCTURE (path segments every platform
uses: /product/, /search?, /forum/) and generic label shapes — never a domain list, never sector
vocabulary. Pure string functions on data the caller already fetched — nothing here may do IO
(latency charter: ranking must not add per-query work).
"""
from __future__ import annotations

import re
from urllib.parse import urlsplit

# Discussion/Q&A: thread-shaped paths (mirrors the viewer's forum test).
_FORUM_PATH = re.compile(r"/(r|comments?|thread|threads|forum|forums|questions?|topic|discussion|posts?)(/|$)", re.I)
# A place to BUY: business profile or retailer product/category page (checked before directory,
# so a /biz/ business page classifies as shop, not the directory site it lives on).
_SHOP_PATH = re.compile(r"/(biz|place|profile|pdp|product|products|dp|item|sku|buy|shop|cat|category|"
                        r"collections?)([/.\-?=]|$)", re.I)
# Search/listing CONTAINER pages — an engine's own results page saved as a node ("yelp.com/search?
# find_desc=…"). These enumerate other pages; for an opinion query they're the worst kind of hit.
_SEARCH_PATH = re.compile(r"/(search|find|directory|browse|listings?|maps)s?([/?]|$)", re.I)
_SEARCH_QS = re.compile(r"(^|&)(q|query|find_desc|find_loc|keywords?|osq|search)=", re.I)
_DIR_LABEL = re.compile(r"\b(top\s*\d+|best\b.{0,40}\b(in|near)\b|directory|listings?|"
                        r"stores?\s+(in|near)|locations?|near\s+(you|me)|store\s+locator|find a)\b", re.I)
_REVIEW_HINT = re.compile(r"\b(reviews?|ratings?|complaints?|testimonials?)\b", re.I)

# Review-seeking query shapes: "is/are X good", "…good?", "X worth it", "X reviews", "legit/scam".
# Deliberately NARROW — "buy nike pegasus good price" must not fire (that's shopping intent, where
# catalog pages are exactly right). Structure-only, sector-agnostic.
_OPINION_Q = re.compile(
    r"(?:\b(?:is|are|was|were)\b.{0,60}\b(?:good|great|bad|worth|decent|reliable|legit|trustworthy)\b"
    r"|\b(?:good|great|bad|worth(?:\s+it)?|decent|reliable|legit|trustworthy)\b\s*\?"
    r"|\b(?:reviews?|opinions?|experiences?|complaints?|testimonials?)\b"
    r"|\bworth\s+(?:it|buying|visiting|the\s+\w+)\b"
    r"|\b(?:scam|ripoff|rip-off)\b"
    r"|\bshould\s+i\b.{0,40}\b(?:buy|use|trust|visit|shop)\b)", re.I)


def classify(url: str, label: str = "") -> str:
    """'forum' | 'review' | 'shop' | 'search' | 'directory' | 'page' from URL structure + label
    shape. Cheap enough for a 100-candidate ranked list (pure regex; no IO)."""
    u = (url or "").strip()
    lab = label or ""
    try:
        parts = urlsplit(u if re.match(r"^https?://", u, re.I) else ("https://" + u) if u else "")
        path, qs = parts.path or "", parts.query or ""
    except ValueError:
        path, qs = u, ""
    if _FORUM_PATH.search(path) or re.search(r":\s*r/", lab):
        return "forum"
    # A review PAGE beats the shop test when the path itself says review ("/review/marks.com").
    if re.search(r"/reviews?(/|$|\.)", path, re.I) or (_REVIEW_HINT.search(lab) and not _DIR_LABEL.search(lab)):
        return "review"
    if _SHOP_PATH.search(path):
        return "shop"
    if (_SEARCH_PATH.search(path) and _SEARCH_QS.search(qs)) or _SEARCH_QS.search(qs) and "/search" in path.lower():
        return "search"
    if _SEARCH_PATH.search(path) or _DIR_LABEL.search(lab):
        return "directory"
    return "page"


def is_opinion_query(q: str) -> bool:
    """True for review/quality-seeking queries where enumerating catalogs is the wrong answer."""
    return bool(_OPINION_Q.search(q or ""))


# Rank order for opinion queries: what a reviewer would read first. Lower = better. 'page'
# (articles, blog posts) sits WITH review/forum — an editorial writeup answers "is X good".
_OPINION_TIER = {"review": 0, "forum": 0, "page": 0, "directory": 1, "shop": 2, "search": 3}


def opinion_tier(kind: str) -> int:
    return _OPINION_TIER.get(kind, 0)
