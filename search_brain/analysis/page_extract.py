"""
Zero-LLM structured page extraction — the "extract mode" engine.

From one scraped page (clients/firecrawl.scrape_structured), pull EVERY record the
page itself declares — products, reviews, thread posts, jobs, events, recipes,
articles, videos, profiles, listings — with images, videos, prices, ratings and
links. NO LLM anywhere: a deterministic parse cascade over the page's own markup,
first tier that yields items wins:

  1. JSON-LD  <script type="application/ld+json">  (schema.org — covers most
     e-commerce category/detail pages, Trustpilot-style review pages, Reddit/forum
     threads, job boards, event/recipe sites)
  2. Microdata (itemscope/itemtype/itemprop)
  3. Repeated-DOM heuristic (sibling blocks sharing a class signature, each with a
     link + image/price/rating — for pages with no structured markup)
  4. Markdown tables / repeated link lists (Firecrawl markdown fallback)

Sector-agnostic by construction: kinds and button verbs derive ONLY from the
page's own schema.org @type distribution (VERB_MAP) — no domain rules, ever.
Pure functions: no I/O, no app imports — unit-testable with inline fixtures.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Optional
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

try:
    from selectolax.parser import HTMLParser
except Exception:                                    # engine still works JSON-LD/markdown-only
    HTMLParser = None  # type: ignore


# ---------------------------------------------------------------------------
# Kind + verb taxonomy — one generic table keyed by schema.org types. The UI
# workflow name ("Start shopping", "Mine the thread"…) is data-driven from here.
# ---------------------------------------------------------------------------

_TYPE_KIND: dict[str, str] = {
    "product": "product", "productgroup": "product", "offer": "product",
    "aggregateoffer": "product", "individualproduct": "product",
    "review": "review", "userreview": "review", "criticreview": "review",
    "employerreview": "review",
    "discussionforumposting": "discussion", "socialmediaposting": "discussion",
    "comment": "discussion", "qapage": "discussion", "question": "discussion",
    "answer": "discussion",
    "jobposting": "job",
    "event": "event", "businessevent": "event", "musicevent": "event",
    "recipe": "recipe",
    "article": "article", "newsarticle": "article", "blogposting": "article",
    "scholarlyarticle": "article", "report": "article",
    "videoobject": "video",
    "person": "profile", "organization": "profile",
    "realestatelisting": "listing", "place": "listing", "localbusiness": "listing",
    "apartment": "listing", "house": "listing", "accommodation": "listing",
}

KIND_VERBS: dict[str, str] = {
    "product": "Start shopping",
    "review": "Extract reviews",
    "discussion": "Mine the thread",
    "job": "Browse jobs",
    "event": "Extract events",
    "recipe": "Collect recipes",
    "article": "Gather articles",
    "video": "Collect videos",
    "profile": "Extract profiles",
    "listing": "Extract listings",
    "item": "Extract items",
}

# Page-chrome entities that describe the SITE, not records on the page.
_SKIP_TYPES = {
    "website", "webpage", "collectionpage", "searchresultspage", "itempage",
    "breadcrumblist", "sitenavigationelement", "searchaction", "readaction",
    "wpheader", "wpfooter", "imageobject", "listitem",
}

_MAX_ITEMS_DEFAULT = 60

# ---------------------------------------------------------------------------
# Sanitization (same defang contract as graphs/web_growth_graph._sanitize —
# kept local so this module stays pure/import-light for tests)
# ---------------------------------------------------------------------------

_INJECTION = re.compile(r"(?i)\b(ignore (all |the )?previous|disregard (the )?above|system prompt|you are now)\b")


def _sanitize(text: str, cap: int = 2000) -> str:
    text = "".join(ch for ch in (text or "") if ch in "\n\t" or ord(ch) >= 32)
    lines = [ln for ln in text.splitlines() if not _INJECTION.search(ln)]
    return re.sub(r"\s+", " ", " ".join(lines)).strip()[:cap]


# ---------------------------------------------------------------------------
# Value coercion helpers — schema.org values arrive as str | dict | list
# ---------------------------------------------------------------------------

def _as_list(v: Any) -> list:
    if v is None:
        return []
    return v if isinstance(v, list) else [v]


def _str_of(v: Any) -> str:
    """Best display string from a schema value (dict → name/@value/url; list → first)."""
    for cand in _as_list(v):
        if isinstance(cand, str) and cand.strip():
            return cand.strip()
        if isinstance(cand, dict):
            for k in ("name", "@value", "value", "text", "url"):
                s = cand.get(k)
                if isinstance(s, str) and s.strip():
                    return s.strip()
    return ""


def _float_of(v: Any) -> Optional[float]:
    s = _str_of(v) if not isinstance(v, (int, float)) else v
    try:
        if isinstance(s, str):
            s = s.replace(",", ".") if s.count(",") == 1 and "." not in s else s.replace(",", "")
            s = re.sub(r"[^\d.]", "", s)
        return round(float(s), 4) if s not in ("", None) else None
    except Exception:
        return None


def _int_of(v: Any) -> Optional[int]:
    f = _float_of(v)
    return int(f) if f is not None else None


def _urls_of(v: Any, base: str) -> list[str]:
    """Image/video URL list from a schema value (str | ImageObject | list of either)."""
    out: list[str] = []
    for cand in _as_list(v):
        u = ""
        if isinstance(cand, str):
            u = cand
        elif isinstance(cand, dict):
            u = cand.get("contentUrl") or cand.get("url") or cand.get("embedUrl") or ""
        u = (u or "").strip()
        if u:
            u = urljoin(base, u)
            if u.lower().startswith("http") and u not in out:
                out.append(u)
    return out


def _types_of(entity: dict) -> list[str]:
    return [t.strip().lower().rsplit("/", 1)[-1] for t in _as_list(entity.get("@type")) if isinstance(t, str)]


def _kind_of_types(types: list[str]) -> Optional[str]:
    for t in types:
        k = _TYPE_KIND.get(t)
        if k:
            return k
    return None


# Carousel thumbnails come at tiny sizes (footlocker ?wid=35&hei=35 → blurry when shown large). Bump
# the common CDN size params + path sizes to a large value so EVERY image renders sharp. Conservative:
# only the unambiguous size tokens (wid/hei/width/height + _NxN path segments), never bare w/h.
_IMG_SIZE_QP = re.compile(r"(?i)([?&](?:wid|hei|width|height|maxwidth|maxheight)=)\d+")
_IMG_SIZE_PATH = re.compile(r"(?i)([_-])\d{2,4}x\d{2,4}(?=[._/-]|$)")


def _upsize_img(url: str) -> str:
    if not url or "http" not in url:
        return url
    u = _IMG_SIZE_QP.sub(lambda m: m.group(1) + "1200", url)
    u = _IMG_SIZE_PATH.sub(r"\g<1>1200x1200", u)
    return u


def _safe_http_url(u: str) -> str:
    """Force a URL to a real web scheme. Extracted URLs become node hrefs, citations and
    item_url that MANY surfaces emit — the viewer, the MCP tools, the REST dev-API, deep-research
    citations. urljoin PRESERVES a javascript:/data:/vbscript: scheme, so a crafted page could plant
    one that is stored XSS the instant any consumer renders it without its own guard (the viewer has
    safeUrl; the agent-facing API does not). Gate here at the single normalization choke point so the
    stored value is always safe regardless of who reads it. '' neutralises a dangerous link."""
    s = (u or "").strip()
    return s if s.lower().startswith(("http://", "https://")) else ""


def make_item(kind: str, name: str, **kw) -> Optional[dict]:
    """Normalized item record — every text field sanitized, every URL forced to http(s), name required."""
    name = _sanitize(name, 300)
    if not name:
        return None
    item = {
        "kind": kind,
        "name": name,
        "url": _safe_http_url(kw.get("url") or ""),
        "images": [_upsize_img(u) for u in (kw.get("images") or []) if isinstance(u, str) and _safe_http_url(u)][:10],
        "videos": [u for u in (kw.get("videos") or []) if isinstance(u, str) and _safe_http_url(u)][:5],
        "price": kw.get("price"),
        "currency": _sanitize(kw.get("currency") or "", 8) or None,
        "rating": kw.get("rating"),
        "review_count": kw.get("review_count"),
        "author": _sanitize(kw.get("author") or "", 120) or None,
        "date": _sanitize(kw.get("date") or "", 40) or None,
        "text": _sanitize(kw.get("text") or "", 2000),
        "attrs": {
            _sanitize(str(k), 60): _sanitize(str(v), 400)
            for k, v in (kw.get("attrs") or {}).items()
            if v not in (None, "", [], {})
        },
    }
    return item


# ---------------------------------------------------------------------------
# Tier 1 — JSON-LD
# ---------------------------------------------------------------------------

_RECURSE_KEYS = ("@graph", "mainEntity", "itemListElement", "item", "review", "reviews", "comment", "hasPart")


def _flatten_jsonld(obj: Any, out: list[dict], depth: int = 0) -> None:
    """Collect every entity dict, recursing ONLY through container props (never
    arbitrary props — publisher/brand/etc. stay attached to their parent). Depth- and
    count-bounded: the JSON is attacker-controlled, so a deeply-nested or ultra-wide blob
    (e.g. hasPart within hasPart within hasPart… to blow the stack) is capped rather than
    trusted — extraction just stops collecting past the bound instead of crashing the worker."""
    if depth > 200 or len(out) > 5000:
        return
    if isinstance(obj, list):
        for x in obj:
            _flatten_jsonld(x, out, depth + 1)
        return
    if not isinstance(obj, dict):
        return
    out.append(obj)
    for k in _RECURSE_KEYS:
        if k in obj:
            _flatten_jsonld(obj[k], out, depth + 1)


def _offer_price(entity: dict) -> tuple[Optional[float], Optional[str]]:
    for offer in _as_list(entity.get("offers")) + [entity]:
        if not isinstance(offer, dict):
            continue
        price = _float_of(offer.get("price") or offer.get("lowPrice") or offer.get("highPrice"))
        cur = _str_of(offer.get("priceCurrency"))
        if price is not None:
            return price, cur or None
        spec = offer.get("priceSpecification")
        if isinstance(spec, dict):
            price = _float_of(spec.get("price"))
            if price is not None:
                return price, _str_of(spec.get("priceCurrency")) or None
    return None, None


def _rating_of(entity: dict) -> tuple[Optional[float], Optional[int]]:
    agg = entity.get("aggregateRating") or entity.get("reviewRating")
    if isinstance(agg, list):
        agg = agg[0] if agg else None
    if isinstance(agg, dict):
        return (_float_of(agg.get("ratingValue")),
                _int_of(agg.get("reviewCount") or agg.get("ratingCount")))
    return None, None


def _interaction_counts(entity: dict) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for stat in _as_list(entity.get("interactionStatistic")):
        if not isinstance(stat, dict):
            continue
        itype = _str_of(stat.get("interactionType")).rsplit("/", 1)[-1].lower()
        count = _int_of(stat.get("userInteractionCount"))
        if itype and count is not None:
            out[itype.replace("action", "s")] = count
    return out


def _entity_to_item(entity: dict, kind: str, base: str) -> Optional[dict]:
    types = _types_of(entity)
    name = _str_of(entity.get("name") or entity.get("headline") or entity.get("title"))
    text = _str_of(entity.get("description") or entity.get("reviewBody") or entity.get("text")
                   or entity.get("articleBody") or entity.get("commentText"))
    author = _str_of(entity.get("author") or entity.get("creator") or entity.get("hiringOrganization"))
    date = _str_of(entity.get("datePublished") or entity.get("dateCreated") or entity.get("startDate")
                   or entity.get("datePosted") or entity.get("uploadDate"))
    url = _str_of(entity.get("url") or entity.get("@id") or entity.get("sameAs"))
    url = urljoin(base, url) if url else ""
    images = _urls_of(entity.get("image") or entity.get("thumbnailUrl") or entity.get("logo"), base)
    videos = _urls_of(entity.get("video"), base)
    if "videoobject" in types:
        videos = _urls_of(entity.get("contentUrl") or entity.get("embedUrl"), base) or videos
        images = images or _urls_of(entity.get("thumbnailUrl"), base)
    price, currency = _offer_price(entity)
    rating, review_count = _rating_of(entity)
    if rating is None:
        rating = _float_of((entity.get("reviewRating") or {}).get("ratingValue")) \
            if isinstance(entity.get("reviewRating"), dict) else None

    attrs: dict[str, Any] = {}
    attrs.update(_interaction_counts(entity))
    reviewed = entity.get("itemReviewed")
    if isinstance(reviewed, dict):
        attrs["item_reviewed"] = _str_of(reviewed.get("name"))
    for k in ("brand", "sku", "category", "recipeYield", "totalTime", "employmentType",
              "jobLocation", "location", "endDate", "duration", "genre", "position",
              "baseSalary", "address", "telephone", "jobTitle"):
        if k in entity:
            attrs[k] = _str_of(entity[k])

    if kind == "review" and not name:
        who = f" by {author}" if author else ""
        of = f" of {attrs.get('item_reviewed')}" if attrs.get("item_reviewed") else ""
        name = (text[:80] + "…") if len(text) > 80 else (text or f"Review{who}{of}".strip())
    if kind == "discussion" and not name:
        name = (text[:80] + "…") if len(text) > 80 else text

    return make_item(kind, name, url=url, images=images, videos=videos, price=price,
                     currency=currency, rating=rating, review_count=review_count,
                     author=author, date=date, text=text, attrs=attrs)


def items_from_jsonld(blocks: list[str], base_url: str) -> list[dict]:
    entities: list[dict] = []
    for raw in blocks or []:
        try:
            _flatten_jsonld(json.loads(raw), entities)
        except Exception:
            # tolerate trailing commas / HTML comments some sites embed
            cleaned = re.sub(r",\s*([}\]])", r"\1", raw.strip().strip("<!->"))
            try:
                _flatten_jsonld(json.loads(cleaned), entities)
            except Exception:
                continue
    items: list[dict] = []
    profile_items: list[dict] = []
    for e in entities:
        types = _types_of(e)
        if not types or any(t in _SKIP_TYPES for t in types):
            continue
        kind = _kind_of_types(types)
        if not kind:
            continue
        it = _entity_to_item(e, kind, base_url)
        if it:
            # Person/Organization are usually page chrome (publisher, site owner) —
            # only a directory of MANY reads as extractable records.
            (profile_items if kind == "profile" else items).append(it)
    if not items and len(profile_items) >= 4:
        items = profile_items
    return _dedupe(items)


# ---------------------------------------------------------------------------
# Tier 1b — Framework-state JSON (React/Next/Apollo/Vue hydration blobs)
#
# Modern sites (Yelp, MSN, many catalogs) put their REAL records in the JS state their frontend
# hydrates from — NOT in ld+json. firecrawl._pluck_state_json hands us those raw JSON strings; here
# we walk them for record-shaped objects. Sector-agnostic: an object is a record only if it has a
# name-ish field AND a genuine content signal (image / price / rating / review count). URL-only
# objects are rejected so we don't harvest nav/menu links. Conservative on purpose — this tier only
# fires when JSON-LD found nothing, and the DOM tier is the next fallback.
# ---------------------------------------------------------------------------

_STATE_NAME_KEYS = ("name", "title", "displayName", "headline", "productName", "businessName",
                    "productTitle", "label")
_STATE_URL_KEYS = ("url", "link", "href", "canonicalUrl", "permalink", "webUrl", "detailUrl",
                   "productUrl", "seoUrl")
_STATE_IMG_KEYS = ("image", "imageUrl", "imageURL", "images", "photo", "photoUrl", "thumbnail",
                   "thumbnailUrl", "heroPhoto", "primaryPhoto")
_STATE_PRICE_KEYS = ("price", "priceText", "displayPrice", "currentPrice", "salePrice", "listPrice")
_STATE_RATING_KEYS = ("rating", "ratingValue", "stars", "averageRating", "aggregateRating", "starRating")
_STATE_REVIEWS_KEYS = ("reviewCount", "numReviews", "ratingCount", "totalReviews", "reviewsCount")


def _state_obj_to_item(obj: dict, base: str) -> Optional[dict]:
    name = ""
    for k in _STATE_NAME_KEYS:
        v = obj.get(k)
        if isinstance(v, str) and v.strip():
            name = v.strip()
            break
    if not name or _junk_name(name):
        return None

    url = ""
    for k in _STATE_URL_KEYS:
        v = obj.get(k)
        if isinstance(v, str) and (v.startswith("http") or v.startswith("/")):
            url = urljoin(base, v.strip())
            break

    price: Optional[float] = None
    currency: Optional[str] = None
    for k in _STATE_PRICE_KEYS:
        v = obj.get(k)
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)):
            price = float(v)
            break
        if isinstance(v, str):
            p, c = _price_in(v)
            if p is not None:
                price, currency = p, c
                break

    rating: Optional[float] = None
    for k in _STATE_RATING_KEYS:
        v = obj.get(k)
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)) and 0 < float(v) <= 5:
            rating = float(v)
            break
        if isinstance(v, dict):
            rating = _float_of(v.get("ratingValue") or v.get("value") or v.get("average"))
            if rating is not None:
                break

    review_count: Optional[int] = None
    for k in _STATE_REVIEWS_KEYS:
        review_count = _int_of(obj.get(k))
        if review_count is not None:
            break

    images: list[str] = []
    for k in _STATE_IMG_KEYS:
        images = _urls_of(obj.get(k), base)
        if images:
            break

    # A record needs a real content signal beyond a name — reject URL-only (nav/menu) objects.
    if not (images or price is not None or rating is not None or review_count is not None):
        return None
    return make_item("item", name, url=url, images=images, price=price, currency=currency,
                     rating=rating, review_count=review_count, text="")


def items_from_state_json(blocks: list[str], base_url: str, max_nodes: int = 20000) -> list[dict]:
    items: list[dict] = []
    seen: set[tuple] = set()
    budget = [max_nodes]

    def walk(node: Any, depth: int) -> None:
        if budget[0] <= 0 or depth > 24 or len(items) >= 400:
            return
        budget[0] -= 1
        if isinstance(node, dict):
            it = _state_obj_to_item(node, base_url)
            if it:
                key = (it["name"].lower(), it.get("url") or "")
                if key not in seen:
                    seen.add(key)
                    items.append(it)
            for v in node.values():
                if isinstance(v, (dict, list)):
                    walk(v, depth + 1)
        elif isinstance(node, list):
            for v in node:
                if isinstance(v, (dict, list)):
                    walk(v, depth + 1)

    for raw in blocks or []:
        try:
            data = json.loads(raw)
        except Exception:
            continue
        walk(data, 0)
        if len(items) >= 400:
            break
    return _dedupe(items)


# ---------------------------------------------------------------------------
# Tier 2 — Microdata (itemscope/itemtype/itemprop)
# ---------------------------------------------------------------------------

def _md_prop_value(node, base: str) -> str:
    for attr in ("content", "href", "src", "datetime"):
        v = node.attributes.get(attr)
        if v:
            return urljoin(base, v) if attr in ("href", "src") else v
    return (node.text(separator=" ", strip=True) or "")[:2000]


def items_from_microdata(tree, base_url: str) -> list[dict]:
    if tree is None:
        return []
    items: list[dict] = []
    for scope in tree.css("[itemscope][itemtype]"):
        itype = (scope.attributes.get("itemtype") or "").rsplit("/", 1)[-1].lower()
        kind = _TYPE_KIND.get(itype)
        if not kind:
            continue
        props: dict[str, list[str]] = {}
        for p in scope.css("[itemprop]"):
            pname = (p.attributes.get("itemprop") or "").strip()
            if pname:
                props.setdefault(pname, []).append(_md_prop_value(p, base_url))

        def first(*names: str) -> str:
            for n in names:
                if props.get(n):
                    return props[n][0]
            return ""

        images = [u for u in props.get("image", []) if u.lower().startswith("http")]
        it = make_item(
            kind, first("name", "headline", "title"),
            url=first("url") or "",
            images=images,
            price=_float_of(first("price", "lowPrice")),
            currency=first("priceCurrency") or None,
            rating=_float_of(first("ratingValue")),
            review_count=_int_of(first("reviewCount", "ratingCount")),
            author=first("author"),
            date=first("datePublished", "dateCreated", "startDate"),
            text=first("description", "reviewBody"),
            attrs={"brand": first("brand"), "sku": first("sku")},
        )
        if it:
            items.append(it)
    return _dedupe(items)


# ---------------------------------------------------------------------------
# Tier 3 — Repeated-DOM heuristic (no structured markup at all)
# ---------------------------------------------------------------------------

_PRICE_RE = re.compile(
    r"([$€£¥₹])\s?(\d{1,3}(?:[,\s]\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)"
    r"|(\d{1,3}(?:[,\s]\d{3})*(?:[.,]\d{2}))\s?(USD|EUR|GBP|INR|CAD|AUD|JPY|CHF|SEK|AED)\b",
    re.I,
)
# "$" is AMBIGUOUS (USD/CAD/AUD/NZD/…) — resolve it from the page, never default to USD. The other
# symbols are unambiguous. A bare "$" stays None here and is filled by _page_currency() downstream.
_CURRENCY_SYM = {"$": None, "€": "EUR", "£": "GBP", "¥": "JPY", "₹": "INR"}

# ccTLD → currency. The domain is the only reliable currency signal on catalogs that render prices as
# a bare "$" with no priceCurrency (e.g. footlocker.ca → CAD). Sector-agnostic locale mapping.
_CCTLD_CCY = {
    "ca": "CAD", "uk": "GBP", "gb": "GBP", "au": "AUD", "nz": "NZD", "in": "INR", "sg": "SGD",
    "hk": "HKD", "jp": "JPY", "cn": "CNY", "ch": "CHF", "se": "SEK", "no": "NOK", "dk": "DKK",
    "mx": "MXN", "br": "BRL", "za": "ZAR", "ae": "AED", "ie": "EUR", "de": "EUR", "fr": "EUR",
    "es": "EUR", "it": "EUR", "nl": "EUR", "pt": "EUR", "at": "EUR", "be": "EUR", "fi": "EUR",
}
_DOLLAR_CCY = {"USD", "CAD", "AUD", "NZD", "SGD", "HKD", "MXN"}


def _ccy_from_host(url: str) -> Optional[str]:
    try:
        host = urlsplit(url).netloc.lower().split(":")[0]
    except Exception:
        return None
    tld = host.rsplit(".", 1)[-1] if "." in host else ""
    return _CCTLD_CCY.get(tld)


def _page_currency(page: dict) -> Optional[str]:
    """The page's currency: authoritative priceCurrency from its JSON-LD, else the domain ccTLD.
    Used to disambiguate bare-'$' DOM/markdown prices (never assume USD)."""
    for raw in page.get("jsonld_raw") or []:
        m = re.search(r'"priceCurrency"\s*:\s*"([A-Za-z]{3})"', raw or "")
        if m:
            return m.group(1).upper()
    return _ccy_from_host(page.get("url") or "")
_RATING_RE = re.compile(r"(\d(?:\.\d)?)\s*(?:out of|/)\s*5\b|(\d(?:\.\d)?)\s*star", re.I)


def _price_in(text: str) -> tuple[Optional[float], Optional[str]]:
    m = _PRICE_RE.search(text or "")
    if not m:
        return None, None
    if m.group(1):
        return _float_of(m.group(2)), _CURRENCY_SYM.get(m.group(1))
    return _float_of(m.group(3)), (m.group(4) or "").upper() or None


def _rating_in(text: str) -> Optional[float]:
    m = _RATING_RE.search(text or "")
    if not m:
        return None
    v = _float_of(m.group(1) or m.group(2))
    return v if v is not None and 0 <= v <= 5 else None


def _class_sig(node) -> str:
    cls = (node.attributes.get("class") or "").split()
    return node.tag + "." + ".".join(sorted(cls)[:2])


def _best_img(node, base: str) -> list[str]:
    out: list[str] = []
    for img in node.css("img"):
        srcset = img.attributes.get("srcset") or img.attributes.get("data-srcset") or ""
        if srcset:
            cand = srcset.split(",")[-1].strip().split(" ")[0]   # last candidate = largest
            if cand:
                out.append(urljoin(base, cand))
                continue
        src = img.attributes.get("src") or img.attributes.get("data-src") or ""
        low = src.lower()
        if src and not low.startswith("data:") and "sprite" not in low and "icon" not in low:
            out.append(urljoin(base, src))
    return [u for u in out if u.lower().startswith("http")][:10]


def _member_item(node, base: str) -> Optional[dict]:
    links = [(a.attributes.get("href") or "", a.text(separator=" ", strip=True) or "")
             for a in node.css("a")]
    links = [(h, t) for h, t in links if h and not h.startswith(("#", "javascript:"))]
    if not links:
        return None
    name = ""
    for h in node.css("h1,h2,h3,h4,h5"):
        name = h.text(separator=" ", strip=True) or ""
        if name:
            break
    if not name:
        # product grids almost always carry the clean record name as the image alt —
        # better than the card's whole link text (which drags in "Quick Look $43.49" cruft)
        for img in node.css("img[alt]"):
            alt = (img.attributes.get("alt") or "").strip()
            if len(alt) >= 4 and not _junk_name(alt):
                name = alt
                break
    href = links[0][0]
    if not name:
        href, name = max(links, key=lambda ht: len(ht[1]))
    # strip a leading ranked-list index ("1 . Kiddie Kobbler" → "Kiddie Kobbler") — common on
    # directory/listicle pages (Yelp "TOP 10 …") where each row is numbered.
    name = re.sub(r"^\d{1,3}\s*[.\)]\s+", "", name)
    # the card's price/rating render inside its text — keep them out of the NAME
    # (they're extracted as fields below); only trim when a real name precedes the price
    m = _PRICE_RE.search(name)
    if m and m.start() > 3:
        name = name[:m.start()].rstrip(" -–—·|")
    if not name.strip() or _junk_name(name):
        return None
    body = node.text(separator=" ", strip=True) or ""
    price, currency = _price_in(body)
    videos = [urljoin(base, v.attributes.get("src") or "")
              for v in node.css("video[src],video source[src]") if v.attributes.get("src")]
    return make_item("item", name, url=urljoin(base, href), images=_best_img(node, base),
                     videos=[v for v in videos if v.lower().startswith("http")],
                     price=price, currency=currency, rating=_rating_in(body),
                     text=body[:400] if body != name else "")


def items_from_repeated_dom(tree, base_url: str) -> list[dict]:
    """Sibling groups sharing a (tag, class) signature where most members carry a
    link + (image | price | rating) — the universal shape of item grids/lists."""
    if tree is None or tree.body is None:
        return []
    best: list = []
    for parent in tree.body.traverse():
        kids = [c for c in (parent.iter() if hasattr(parent, "iter") else []) if c.tag and c.tag != "-text"]
        if len(kids) < 4:
            continue
        groups: dict[str, list] = {}
        for c in kids:
            groups.setdefault(_class_sig(c), []).append(c)
        for sig, members in groups.items():
            if len(members) < 4 or len(members) <= len(best):
                continue
            qualified = 0
            for m in members[:12]:
                body = m.text(separator=" ", strip=True) or ""
                has_link = bool(m.css_first("a[href]"))
                has_signal = bool(m.css_first("img")) or _PRICE_RE.search(body) or _RATING_RE.search(body)
                if has_link and has_signal:
                    qualified += 1
            if qualified >= max(3, int(0.6 * min(len(members), 12))):
                best = members
    items = []
    for m in best:
        it = _member_item(m, base_url)
        if it:
            items.append(it)
    return _dedupe(items)


# ---------------------------------------------------------------------------
# Tier 4 — Markdown fallback (Firecrawl markdown)
# ---------------------------------------------------------------------------

_MD_ROW = re.compile(r"^\s*\|(.+)\|\s*$")
_MD_SEP = re.compile(r"^\s*\|[\s:|-]+\|\s*$")
_MD_LINKLINE = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+\[([^\]]+)\]\(([^)\s]+)[^)]*\)(.*)$")
_MD_INLINE_LINK = re.compile(r"\[([^\]]*)\]\(([^)\s]+)[^)]*\)")


def _cell_parse(cell: str, base: str) -> tuple[str, str]:
    m = _MD_INLINE_LINK.search(cell)
    if m:
        return (m.group(1).strip() or cell.strip(), urljoin(base, m.group(2)))
    return cell.strip(), ""


# A record NAME that is just a money amount / number ("$1000", "21.99%") or a label
# ending in ":" ("If your average balance is:") is page furniture (promo/rate tables,
# spec labels) — not an extractable record. Marks.com's credit-card table was exactly this.
_JUNK_NAME = re.compile(r"^[\d\s$€£¥₹,.%+*/=–—-]+$")


def _junk_name(name: str) -> bool:
    n = (name or "").strip()
    return not n or bool(_JUNK_NAME.fullmatch(n)) or n.endswith(":")


def items_from_markdown(md: str, base_url: str) -> list[dict]:
    lines = (md or "").splitlines()
    items: list[dict] = []

    # tables: header | --- | rows
    i = 0
    while i < len(lines) - 2:
        if _MD_ROW.match(lines[i]) and _MD_SEP.match(lines[i + 1]):
            headers = [h.strip() for h in lines[i].strip().strip("|").split("|")]
            j = i + 2
            while j < len(lines) and _MD_ROW.match(lines[j]) and not _MD_SEP.match(lines[j]):
                cells = [c.strip() for c in lines[j].strip().strip("|").split("|")]
                if cells and any(cells):
                    name, url = _cell_parse(cells[0], base_url)
                    name = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", name)
                    row_txt = " ".join(cells)
                    price, currency = _price_in(row_txt)
                    attrs = {headers[k]: re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", cells[k])
                             for k in range(1, min(len(headers), len(cells)))}
                    it = make_item("item", name, url=url, price=price, currency=currency,
                                   rating=_rating_in(row_txt), attrs=attrs) \
                        if not _junk_name(name) else None
                    if it:
                        items.append(it)
                j += 1
            i = j
        else:
            i += 1
    if len(items) >= 3:
        return _dedupe(items)

    # repeated link lists
    listed = []
    for ln in lines:
        m = _MD_LINKLINE.match(ln)
        if m:
            name, url, rest = m.group(1), urljoin(base_url, m.group(2)), m.group(3)
            if _junk_name(name):
                continue
            price, currency = _price_in(rest)
            it = make_item("item", name, url=url, price=price, currency=currency,
                           rating=_rating_in(rest), text=rest.strip(" –—-"))
            if it:
                listed.append(it)
    return _dedupe(listed) if len(listed) >= 4 else []


# ---------------------------------------------------------------------------
# Kind/verb + pagination + orchestration
# ---------------------------------------------------------------------------

def _dedupe(items: list[dict]) -> list[dict]:
    seen: set[str] = set()
    out = []
    for it in items:
        key = (it.get("url") or "").split("#")[0] or it["name"].lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(it)
    return out


_NAV_NAME = re.compile(
    r"^(skip to|order status|store locator|gift cards?|careers?|contact us?|help|faqs?|"
    r"returns?|exchanges?|about|privacy|terms|site ?map|accessibility|sign ?in|log ?in|"
    r"my account|cart|wish ?list|customer service|our brands?|our banners?|sustainability|"
    r"pricing policy|return policy|product recalls?|shipping|track|find a store)\b", re.I)
_NAV_PATH = re.compile(
    r"/(privacy|terms|conditions?|careers?|contact|about(-us)?|help|faqs?|returns?|exchanges?|"
    r"policy|policies|accessibility|site-?map|store-?locator|gift-?cards?|order-?status|"
    r"sign-?in|log-?in|register|account|cart|wish-?list|shipping|customer-?service|recalls?|"
    r"sustainability|corporate|banners?|jumpstart|right-to-repair)\b", re.I)


def looks_like_nav(items: list[dict], base_url: str) -> bool:
    """True when most 'items' are the site's nav/footer chrome (menu labels, policy/account/
    corporate links, or links off to sibling brand sites) rather than records — the shell a
    client-rendered catalog serves when its products haven't loaded. Used to REFUSE streaming
    junk, so a failed render never dumps 'Order Status / Careers / Privacy Policy' as products."""
    if not items:
        return False
    try:
        base = urlsplit(base_url).netloc.lower().split(":")[0]
    except Exception:
        base = ""
    base_reg = base.split(".")[-2] if base.count(".") >= 1 else base
    navish = 0
    for it in items:
        name = (it.get("name") or "").strip()
        u = it.get("url") or ""
        path = ""
        host = ""
        if u:
            try:
                sp = urlsplit(u)
                path, host = sp.path, sp.netloc.lower().split(":")[0]
            except Exception:
                pass
        host_reg = host.split(".")[-2] if host.count(".") >= 1 else host
        cross_site = bool(host_reg and base_reg and host_reg != base_reg)
        if _NAV_NAME.match(name) or _NAV_PATH.search(path) or (cross_site and len(name.split()) <= 3):
            navish += 1
    return navish >= max(2, (len(items) + 1) // 2)


def weak_extraction(res: dict) -> bool:
    """A heuristic-tier result whose items mostly carry NO record signal (no image,
    price or rating) is page furniture — a client-rendered catalog served its nav
    chrome to a plain fetch, not its products (marks.com: 31 menu links, zero of them
    real records). Callers use this to decide a full-browser-render retry. Schema.org
    tiers (jsonld/microdata) are trusted as-is: reviews/posts/jobs legitimately carry
    no image or price, and the site DECLARED them as records."""
    items = res.get("items") or []
    if not items:
        return True
    if res.get("tier") not in ("dom", "markdown"):
        return False
    signal = sum(1 for it in items
                 if it.get("images") or it.get("price") is not None or it.get("rating") is not None)
    return signal < max(2, len(items) // 3)


def kind_and_verb(items: list[dict]) -> tuple[str, str]:
    if not items:
        return "item", KIND_VERBS["item"]
    kind = Counter(it["kind"] for it in items).most_common(1)[0][0]
    return kind, KIND_VERBS.get(kind, KIND_VERBS["item"])


_PAGE_PARAMS = ("page", "p", "pg", "pagenumber", "pageno", "start", "offset")
_HREF_RE = re.compile(r"href\s*=\s*[\"']([^\"']+)[\"']", re.I)
_A_NEXT_RE = re.compile(
    r"<a\b[^>]*rel\s*=\s*[\"'][^\"']*next[^\"']*[\"'][^>]*href\s*=\s*[\"']([^\"']+)[\"']"
    r"|<a\b[^>]*href\s*=\s*[\"']([^\"']+)[\"'][^>]*rel\s*=\s*[\"'][^\"']*next[^\"']*[\"']",
    re.I,
)
_PATH_PAGE_RE = re.compile(r"(?:^|[/_-])page[-/_]?(\d+)(?:\D|$)", re.I)


def detect_pagination(raw_html: str, next_link: Optional[str], url: str,
                      items_count: int = 0, total_estimate: Optional[int] = None) -> Optional[dict]:
    """→ {"next_url", "pages_estimate"} or None. rel=next wins; else numeric page-param
    neighbors among same-path hrefs; pages_estimate from the largest page number seen
    (or total items vs items on this page)."""
    est_from_total = None
    if total_estimate and items_count:
        est_from_total = max(2, -(-total_estimate // items_count))
    if next_link:
        return {"next_url": next_link, "pages_estimate": est_from_total}
    # <a rel="next"> in the body (many sites put it on the anchor, not a <link> in <head>)
    m = _A_NEXT_RE.search(raw_html or "")
    if m:
        href = m.group(1) or m.group(2) or ""
        if href:
            return {"next_url": urljoin(url, href), "pages_estimate": est_from_total}
    try:
        cur = urlsplit(url)
    except Exception:
        return None
    cur_q = dict(parse_qsl(cur.query))
    cur_page = None
    page_param = None
    for p in _PAGE_PARAMS:
        if p in cur_q and str(cur_q[p]).isdigit():
            page_param, cur_page = p, int(cur_q[p])
            break
    seen_pages: dict[str, set[int]] = {}
    for href in _HREF_RE.findall(raw_html or ""):
        try:
            u = urlsplit(urljoin(url, href))
        except Exception:
            continue
        if u.path.rstrip("/") != cur.path.rstrip("/"):
            continue
        for k, v in parse_qsl(u.query):
            if k.lower() in _PAGE_PARAMS and v.isdigit():
                seen_pages.setdefault(k, set()).add(int(v))
    if not seen_pages:
        # Path-based pagination (…/page-2.html, …/page/3): find same-host hrefs whose PATH carries a
        # page number; current page = the url's own path number (else 1); next = current+1 if linked.
        cur_m = _PATH_PAGE_RE.search(cur.path)
        cur_no = int(cur_m.group(1)) if cur_m else 1
        candidates: dict[int, str] = {}
        for href in _HREF_RE.findall(raw_html or ""):
            try:
                u = urlsplit(urljoin(url, href))
            except Exception:
                continue
            if u.netloc and u.netloc != cur.netloc:
                continue
            pm = _PATH_PAGE_RE.search(u.path)
            if pm:
                candidates.setdefault(int(pm.group(1)), urljoin(url, href))
        nxt_url = candidates.get(cur_no + 1)
        if nxt_url:
            return {"next_url": nxt_url,
                    "pages_estimate": max(candidates) if candidates else est_from_total}
        return None
    param = page_param if page_param in seen_pages else max(seen_pages, key=lambda k: len(seen_pages[k]))
    pages = seen_pages[param]
    nxt = (cur_page or 1) + 1
    if nxt not in pages and not (param in ("start", "offset") and pages):
        return None
    q = dict(parse_qsl(cur.query))
    if param in ("start", "offset"):
        step = min(v for v in pages if v > 0) if any(v > 0 for v in pages) else items_count or 0
        if step <= 0:
            return None
        nxt_val = (int(q.get(param, 0)) + step)
        if nxt_val not in pages and nxt_val > max(pages):
            return None
        q[param] = str(nxt_val)
        est = max(2, (max(pages) // step) + 1)
    else:
        q[param] = str(nxt)
        est = max(pages) if pages else None
    next_url = urlunsplit((cur.scheme, cur.netloc, cur.path, urlencode(q), ""))
    return {"next_url": next_url, "pages_estimate": est}


def extract_from_page(page: dict, max_items: int = _MAX_ITEMS_DEFAULT) -> dict:
    """Run the cascade over one scrape_structured() page dict →
    {"items", "kind", "verb", "tier", "pagination"}. Pure, zero-LLM."""
    base = page.get("url") or ""
    raw_html = page.get("raw_html") or page.get("html") or ""
    tree = HTMLParser(raw_html) if (HTMLParser and raw_html) else None

    total_estimate = None
    for raw in page.get("jsonld_raw") or []:
        m = re.search(r'"numberOfItems"\s*:\s*(\d+)', raw)
        if m:
            total_estimate = int(m.group(1))
            break

    tiers = (
        ("jsonld", lambda: items_from_jsonld(page.get("jsonld_raw") or [], base)),
        # state_json runs before microdata/dom: React/Next/Apollo sites carry their real records in
        # hydration JSON, and the DOM tier would otherwise scrape junk off their skeleton markup.
        ("state_json", lambda: items_from_state_json(page.get("state_json_raw") or [], base)),
        ("microdata", lambda: items_from_microdata(tree, base)),
        ("dom", lambda: items_from_repeated_dom(tree, base)),
        ("markdown", lambda: items_from_markdown(page.get("markdown") or "", base)),
    )
    items: list[dict] = []
    tier = None
    for name, fn in tiers:
        try:
            items = fn()
        except Exception:
            items = []
        if items:
            tier = name
            break
    items = items[:max_items]
    # fold page-level videos onto a lone item (detail pages)
    if len(items) == 1 and not items[0]["videos"] and page.get("videos"):
        items[0]["videos"] = list(page["videos"])[:5]
    kind, verb = kind_and_verb(items)
    # Fill the currency on bare-"$" prices (DOM/markdown tiers left it None) from the page's own
    # currency — CAD for a .ca store, never a blanket USD. JSON-LD items already carry priceCurrency.
    page_ccy = _page_currency(page)
    for it in items:
        if it.get("price") is not None and not it.get("currency") and page_ccy:
            it["currency"] = page_ccy
    for it in items:
        if it["kind"] == "item":
            it["kind"] = kind if kind != "item" else it["kind"]
    pagination = detect_pagination(raw_html, page.get("next_link"), base,
                                   items_count=len(items), total_estimate=total_estimate)
    return {"items": items, "kind": kind, "verb": verb, "tier": tier, "pagination": pagination}
