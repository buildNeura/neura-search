"""Geolocation — resolve a request's location so the brain can serve region-aware results.

Two signals, hybrid by design (see docs/search-brain-chat-ux-and-grow-fallback-2026-06-29.md → IP feature):

  • COARSE (always-on, free, no prompt): client IP → city/country via an offline MaxMind-format DB.
    We use **DB-IP City Lite** (free, NO license key, CC-BY) lazily downloaded + cached; it's mmdb
    format so the standard `geoip2` reader opens it. Zero per-lookup cost, no external call, no rate
    limit. IP geolocation is CITY-LEVEL at best (often the ISP hub) — never road-level.

  • PRECISE (opt-in, road-level): the browser Geolocation API hands us exact lat/lon (with the user's
    permission); we reverse-geocode to a road/address via free OSM **Nominatim**. Only fires when a user
    taps "use my exact location", so volume is tiny and Nominatim's 1 req/s policy is comfortable.

Everything degrades gracefully: missing DB or failed lookup → a best-effort dict (never raises), so the
viewer always loads and serving falls back to no-location behaviour."""
from __future__ import annotations

import asyncio
import gzip
import os
import re
from typing import Any, Optional

import httpx
from loguru import logger

from config import get_settings

_settings = get_settings()

# Lazy singletons
_reader = None            # geoip2.database.Reader over the DB-IP City Lite mmdb
_reader_lock = asyncio.Lock()
_reader_tried = False     # don't retry the (slow) download every call once it's failed
_rev_cache: dict[str, dict] = {}   # reverse-geocode cache, keyed by rounded "lat,lon"
_fwd_cache: dict[str, dict] = {}   # forward-geocode cache, keyed by normalized place text


def _is_public_ip(ip: str) -> bool:
    """Skip private/loopback/link-local — they never geolocate."""
    if not ip or ip in ("unknown", "127.0.0.1", "::1", "localhost"):
        return False
    if ip.startswith(("10.", "192.168.", "169.254.", "172.16.", "172.17.", "172.18.", "172.19.",
                      "172.2", "172.30.", "172.31.", "fc", "fd")):
        return False
    return True


async def _ensure_db() -> Optional[str]:
    """Return a path to a usable DB-IP City Lite mmdb, downloading+caching it on first use. None if
    unavailable (the feature then no-ops)."""
    path = _settings.geo_db_path
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
        return path
    # Download the free DB-IP City Lite mmdb (gz). Try the configured URL, then recent months.
    urls = [_settings.geo_db_url] if _settings.geo_db_url else []
    # DB-IP publishes monthly files: dbip-city-lite-YYYY-MM.mmdb.gz. Try the last few months so we
    # don't hard-depend on a single date being live.
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc)
    for back in range(0, 4):
        y, m = now.year, now.month - back
        while m <= 0:
            m += 12; y -= 1
        urls.append(f"https://download.db-ip.com/free/dbip-city-lite-{y}-{m:02d}.mmdb.gz")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for url in urls:
        try:
            async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
                r = await client.get(url)
                if r.status_code != 200 or len(r.content) < 1_000_000:
                    continue
                raw = gzip.decompress(r.content) if url.endswith(".gz") else r.content
                with open(path, "wb") as f:
                    f.write(raw)
                logger.info(f"geo: downloaded city DB ({len(raw)//1_000_000}MB) from {url}")
                return path
        except Exception as e:
            logger.warning(f"geo: db download failed for {url}: {e}")
            continue
    logger.warning("geo: no city DB available — IP geolocation disabled")
    return None


async def _get_reader():
    global _reader, _reader_tried
    if _reader is not None:
        return _reader
    async with _reader_lock:
        if _reader is not None:
            return _reader
        if _reader_tried:
            return None
        _reader_tried = True
        path = await _ensure_db()
        if not path:
            return None
        try:
            import geoip2.database
            _reader = geoip2.database.Reader(path)
            return _reader
        except Exception as e:
            logger.warning(f"geo: could not open city DB: {e}")
            return None


async def local_now(ip: str):
    """The requester's LOCAL wall-clock now (tz-aware datetime), resolved from their IP (offline
    mmap lookup, ~free). Anchors relative-date queries ("tomorrow", "yesterday") to the USER's
    calendar day: the server's UTC date is one day AHEAD of every user west of Greenwich each
    evening (Ottawa 8pm-midnight → UTC has rolled over → 'tomorrow' skipped a day, verified live
    2026-07-15). Preference: the DB's IANA timezone when present; else a LONGITUDE-derived fixed
    offset (15°≈1h — the deployed city DB carries lat/lon but no time_zone field, verified: five
    ISP IPs all resolved city but tz=None). For DATE anchoring the coarse offset is ample: it can
    only mis-date within ~1-2h of local midnight (no-DST approximation), vs. 4h/evening when
    anchored to UTC. Falls back to UTC when geo is off/unknown — never raises."""
    from datetime import datetime, timezone, timedelta
    try:
        g = await from_ip(ip)
        tz_name = g.get("timezone")
        if tz_name:
            from zoneinfo import ZoneInfo
            return datetime.now(ZoneInfo(tz_name))
        lon = g.get("lon")
        if lon is not None:
            off = max(-12, min(14, round(float(lon) / 15.0)))
            return datetime.now(timezone(timedelta(hours=off)))
    except Exception:
        pass
    return datetime.now(timezone.utc)


async def from_ip(ip: str) -> dict[str, Any]:
    """Coarse city/country for an IP. Always returns a dict (source='ip' on success, else 'none')."""
    out: dict[str, Any] = {"source": "none", "ip": ip}
    if not _settings.geo_enabled or not _is_public_ip(ip):
        return out
    reader = await _get_reader()
    if reader is None:
        return out
    try:
        # geoip2 is sync + fast (mmap lookup) — fine to call inline.
        resp = reader.city(ip)
        out.update({
            "source": "ip",
            "country": resp.country.name,
            "country_code": resp.country.iso_code,
            "region": (resp.subdivisions.most_specific.name if resp.subdivisions else None),
            "city": resp.city.name,
            "postal": resp.postal.code,
            "lat": (float(resp.location.latitude) if resp.location.latitude is not None else None),
            "lon": (float(resp.location.longitude) if resp.location.longitude is not None else None),
            "timezone": resp.location.time_zone,
        })
    except Exception:
        pass   # address not in DB (common for the Lite tier) → leave source='none'
    return out


async def reverse_geocode(lat: float, lon: float) -> dict[str, Any]:
    """Precise lat/lon → road/address via OSM Nominatim (free). Cached by rounded coord. Returns a dict
    with source='gps' and as much address detail as Nominatim gives (road/suburb/city/country)."""
    key = f"{round(lat, 4)},{round(lon, 4)}"
    if key in _rev_cache:
        return _rev_cache[key]
    out: dict[str, Any] = {"source": "gps", "lat": float(lat), "lon": float(lon)}
    if not _settings.geo_enabled or not _settings.geo_nominatim_ua:
        return out   # OSM policy: no identifying User-Agent configured → do not call Nominatim
    try:
        async with httpx.AsyncClient(timeout=8.0, follow_redirects=True,
                                     headers={"User-Agent": _settings.geo_nominatim_ua}) as client:
            r = await client.get(_settings.geo_nominatim_url, params={
                "lat": lat, "lon": lon, "format": "jsonv2", "zoom": 18, "addressdetails": 1})
            if r.status_code == 200:
                d = r.json() or {}
                a = d.get("address") or {}
                out.update({
                    "display_name": d.get("display_name"),
                    "road": a.get("road") or a.get("pedestrian") or a.get("footway"),
                    "house_number": a.get("house_number"),
                    "suburb": a.get("suburb") or a.get("neighbourhood") or a.get("quarter"),
                    "city": a.get("city") or a.get("town") or a.get("village") or a.get("municipality"),
                    "region": a.get("state") or a.get("region"),
                    "postal": a.get("postcode"),
                    "country": a.get("country"),
                    "country_code": (a.get("country_code") or "").upper() or None,
                })
    except Exception as e:
        logger.warning(f"geo: reverse-geocode failed: {e}")
    _rev_cache[key] = out
    return out


async def forward_geocode(text: str) -> dict[str, Any]:
    """Free-text place ("Findlay Creek, Ottawa" / "Pune, India") → structured location via OSM
    Nominatim /search. Powers the profile "update location" flow and the dev API's `location`
    param. Suburb/neighbourhood queries resolve with `city` = the CONTAINING city — locality
    ranking matches page text against the city name, so a suburb dweller must rank as their city;
    the suburb survives in the display label. Cached per normalized text (the save path and the
    dev API both repeat the same strings); source='manual' on success, 'none' on any failure —
    never raises."""
    key = re.sub(r"\s+", " ", (text or "").strip().lower())
    out: dict[str, Any] = {"source": "none"}
    if not key or not _settings.geo_enabled or not _settings.geo_nominatim_ua:
        return out   # OSM policy: no identifying User-Agent configured → do not call Nominatim
    if key in _fwd_cache:
        return dict(_fwd_cache[key])
    url = (_settings.geo_nominatim_search_url
           or _settings.geo_nominatim_url.replace("/reverse", "/search"))
    try:
        async with httpx.AsyncClient(timeout=8.0, follow_redirects=True,
                                     headers={"User-Agent": _settings.geo_nominatim_ua}) as client:
            r = await client.get(url, params={
                "q": text.strip()[:200], "format": "jsonv2", "limit": 1, "addressdetails": 1})
            rows = r.json() if r.status_code == 200 else []
            if rows:
                d = rows[0]
                a = d.get("address") or {}
                out = {
                    "source": "manual",
                    "display_name": d.get("display_name"),
                    "suburb": a.get("suburb") or a.get("neighbourhood") or a.get("quarter"),
                    "city": a.get("city") or a.get("town") or a.get("village") or a.get("municipality"),
                    "region": a.get("state") or a.get("region"),
                    "country": a.get("country"),
                    "country_code": (a.get("country_code") or "").upper() or None,
                    "lat": (float(d["lat"]) if d.get("lat") is not None else None),
                    "lon": (float(d["lon"]) if d.get("lon") is not None else None),
                }
                # A bare-city/region/country query ("Ottawa") returns no `city` key in the address
                # block (the hit IS the city) — fall back through the hit's own name so we never
                # store an empty city for a place the geocoder actually found.
                if not out["city"]:
                    out["city"] = d.get("name") or a.get("county") or None
                # A neighbourhood hit ("Findlay Creek, Ottawa") often carries no suburb in its
                # address block — the hit's own name IS the neighbourhood. Keep it, so the label
                # shows the place the user typed, not just the containing city.
                elif not out["suburb"]:
                    nm = (d.get("name") or "").strip()
                    if nm and nm.lower() != (out["city"] or "").lower():
                        out["suburb"] = nm
    except Exception as e:
        logger.warning(f"geo: forward-geocode failed for '{text[:60]}': {e}")
    if out.get("source") != "none":
        if len(_fwd_cache) > 2048:
            _fwd_cache.clear()
        _fwd_cache[key] = dict(out)
    return out


def label(loc: dict[str, Any]) -> str:
    """Short human label for display/log, e.g. 'Pune, Maharashtra, India' or a road when precise."""
    if not loc or loc.get("source") in (None, "none"):
        return ""
    parts = []
    if loc.get("road"):
        parts.append((str(loc["house_number"]) + " " if loc.get("house_number") else "") + loc["road"])
    for k in ("suburb", "city", "region", "country"):
        v = loc.get(k)
        if v and v not in parts:
            parts.append(v)
    return ", ".join([p for p in parts if p][:4])


# Plain substrings that signal explicit proximity.
_LOCAL_INTENT = (
    "near me", "nearby", "near by", "around me", "around here", "in my area", "close to me",
    "closest", "near here", "local ", " local", "in my city", "in my town", "my area", "near my",
    "walking distance", "open now", "around my", "by me", "where can i", "directions to",
)

# Word-boundary categories that are inherently LOCAL — a bus route, the weather, a nearby clinic only
# make sense for the user's city, even without the words "near me". Word boundaries avoid false hits
# (e.g. "bus" must not match "business"). Generic words like "schedule/route/timetable" are NOT here on
# their own — they're caught via the transit pairing below — so "schedule a meeting" stays non-local.
_LOCAL_RE = re.compile(
    r"\b("
    r"bus|buses|busses|tram|trams|metro|subway|underground|train|trains|railway|ferry|"
    r"bus\s*stop|bus\s*station|train\s*station|transit|public\s*transport|"
    r"weather|forecast|temperature|rain|"
    r"restaurant|restaurants|cafe|cafes|coffee\s*shop|diner|bakery|takeaway|takeout|food\s*delivery|"
    r"school|schools|preschool|preschools|play\s*school|play\s*schools|playschool|playschools|"
    r"daycare|day\s*care|nursery|nurseries|kindergarten|kindergartens|montessori|childcare|child\s*care|creche|"
    r"tutor|tutors|tuition|lawyer|lawyers|attorney|attorneys|notary|accountant|accountants|realtor|realtors|"
    r"pharmacy|pharmacies|chemist|hospital|hospitals|clinic|clinics|doctor|dentist|vet|urgent\s*care|"
    r"atm|bank\s*branch|petrol|diesel|gas\s*station|fuel|charging\s*station|"
    r"post\s*office|supermarket|grocery|grocer|salon|barber|spa|gym|"
    r"hotel|hotels|motel|hostel|airport|parking|"
    r"plumber|electrician|locksmith|mechanic|dealership|"
    r"opening\s*hours|near\s*me|nearby"
    r")\b", re.I)

# Numeric transit routes: "93 bus", "bus 93", "route 12", "line 5", "tram 4".
_ROUTE_RE = re.compile(
    r"\b(\d{1,4}\s*(bus|tram|metro|train|route|line)|(bus|tram|metro|train|route|line)\s*\d{1,4})\b",
    re.I)


def wants_local(q: str) -> bool:
    """True when the query is about something tied to the user's place — explicit proximity ("near me"),
    an inherently-local category (transit, weather, nearby services), or a numbered transit route ("93
    bus"). Only then do we inject the user's region into the web-grow, so general queries stay unbiased."""
    s = (q or "").lower()
    if any(t in s for t in _LOCAL_INTENT):
        return True
    return bool(_LOCAL_RE.search(s) or _ROUTE_RE.search(s))


# Generic query chrome — temporal/quality/function words that never name a place or a subject.
# Used to decide whether a local-intent query carries its OWN qualifier ("ottawa weather") or is
# purely implicit ("weather", "tomorrow weather", "93 bus"). Sector-agnostic vocabulary.
_QUERY_CHROME = frozenset((
    "tomorrow", "today", "tonight", "yesterday", "now", "current", "currently", "this", "next",
    "last", "week", "weekend", "month", "year", "daily", "hourly", "morning", "evening", "night",
    "best", "top", "good", "great", "cheap", "cheapest", "open", "late", "hour", "hours",
    "near", "nearby", "nearest", "closest", "around", "close", "local",
    "the", "and", "for", "with", "from", "into", "about", "under", "over",
    "what", "whats", "which", "how", "where", "when", "will", "does", "can", "need", "find",
    "show", "give", "get", "are", "is", "was",
))

# Category/utility companions of local intent — words that PAIR with a local category but never
# name a place ("10 route bus TIMES", "train SCHEDULE", "pharmacy HOURS"). Without this list,
# query_place_terms mistook "route"/"times" for the query's own place and switched localization
# off for exactly the transit queries the local stage exists for (founder, 2026-07-22).
_LOCAL_AUX = frozenset((
    "route", "routes", "line", "lines", "stop", "stops", "station", "stations",
    "schedule", "schedules", "timetable", "timetables", "time", "times",
    "fare", "fares", "ticket", "tickets", "pass", "passes", "map", "maps", "app",
    "number", "numbers", "price", "prices", "cost", "costs", "rate", "rates",
    "menu", "menus", "branch", "branches", "location", "locations", "delivery", "booking",
))


def query_place_terms(q: str) -> list[str]:
    """The query's RESIDUAL terms — tokens that are neither local-category vocabulary (weather,
    bus, pharmacy…) nor generic query chrome (tomorrow, best, near…). When a local-intent query
    carries residual terms it names its OWN subject/place ("ottawa weather", "dentist
    mississauga") and the caller's IP city must never override it — a Toronto caller asking
    "tomorrow ottawa weather" must get Ottawa, not Toronto (2026-07-22 postmortem: the caller-city
    filter dropped every Ottawa node and starved the featured answer). Purely implicit queries
    ("weather", "93 bus", "pharmacy near me") return [] and keep the caller-city behaviour."""
    out: list[str] = []
    for tok in re.findall(r"[a-z]{3,}", (q or "").lower()):
        if tok in _QUERY_CHROME or tok in _LOCAL_AUX or _LOCAL_RE.search(tok):
            continue
        out.append(tok)
    return out


def place_rank(text: str, url: str, city: str, country: str, cc: str, suburb: str = "") -> int:
    """Ordinal locality tier for SERVING ORDER (never a drop): 3 = caller-SUBURB evidence
    (the precise address granularity — a "daycare near me" caller in Findlay Creek wants the
    Findlay Creek centre above generic Ottawa ones) · 2 = caller-city evidence in the text/url ·
    1 = same-country evidence (country name in text, or the domain's ccTLD) · 0 = neither.
    Suburb matches the text or the URL's space-stripped form (findlaycreek.ca). The text
    reranker can't see the caller's location — "10 route bus times" scores a London route-10
    page exactly like OC Transpo — so the serving layer sorts local-first with this tier and
    leaves relevance order intact within each tier. Road-level is deliberately NOT matched:
    street names rarely appear in page text and mostly collide (every city has a Main St)."""
    t = (text or "").lower()
    u = (url or "").lower()
    if suburb and len(suburb) >= 4:
        s = suburb.lower()
        if s in t or s in u or s.replace(" ", "") in u:
            return 3
    if city and len(city) >= 3 and (city.lower() in t or city.lower() in u):
        return 2
    if country and len(country) >= 3 and country.lower() in t:
        return 1
    dc = _domain_cc(url or "")
    if dc and cc and dc.upper() == cc.strip().upper():
        return 1
    return 0


def region_terms(loc: dict[str, Any]) -> str:
    """Compact region string to bias web-grow/search toward the user's area. Uses the FULL
    precision available: suburb first when the location carries one (GPS fix or a neighbourhood
    the user set), then city, then country — "Findlay Creek Ottawa Canada" finds the local
    centre where "Ottawa" alone finds the city's. Road-level is excluded on purpose (street
    names over-constrain a web query and add nothing a suburb doesn't)."""
    if not loc or loc.get("source") in (None, "none"):
        return ""
    bits = [loc.get("suburb"), loc.get("city"), loc.get("country") or loc.get("region")]
    seen, out = set(), []
    for b in bits:
        if b and b not in seen:
            seen.add(b); out.append(b)
    return " ".join(out[:3])


# Common ccTLDs → ISO country code, for inferring a page's country from its domain (one of Google's own
# localization signals). Not exhaustive — a miss just means "no ccTLD signal", we fall back to name match.
_CCTLD = {
    "in": "IN", "uk": "GB", "au": "AU", "ca": "CA", "us": "US", "de": "DE", "fr": "FR", "es": "ES",
    "it": "IT", "nl": "NL", "br": "BR", "jp": "JP", "cn": "CN", "ru": "RU", "za": "ZA", "ae": "AE",
    "sg": "SG", "my": "MY", "id": "ID", "ph": "PH", "pk": "PK", "bd": "BD", "lk": "LK", "np": "NP",
    "nz": "NZ", "ie": "IE", "se": "SE", "no": "NO", "fi": "FI", "dk": "DK", "pl": "PL", "pt": "PT",
    "gr": "GR", "tr": "TR", "mx": "MX", "ar": "AR", "cl": "CL", "co": "CO", "ke": "KE", "ng": "NG",
    "ch": "CH", "at": "AT", "be": "BE", "th": "TH", "vn": "VN", "kr": "KR", "sa": "SA", "il": "IL",
}


def _domain_cc(url: str) -> Optional[str]:
    """ISO country code implied by a URL's ccTLD (e.g. pmpml.org.in → IN, tfl.gov.uk → GB)."""
    try:
        host = re.sub(r"^https?://", "", url or "").split("/")[0].lower().strip(".")
        if not host:
            return None
        m = re.search(r"\.(?:co|com|org|net|gov|ac|edu|gob)\.([a-z]{2})$", host)
        if m:
            return _CCTLD.get(m.group(1))
        return _CCTLD.get(host.rsplit(".", 1)[-1])
    except Exception:
        return None


def place_matches(text: str, url: str, city: str, country: str, cc: str) -> bool:
    """Does this node's CONTENT appear to be about the user's location? Used to keep only locally-relevant
    stored results for a local-intent query; non-matches drop so the viewer grows fresh (Google-style).

    When the user's CITY is known, require CITY-level evidence (the city name in the text/url). A node
    that's merely same-country / same-ccTLD but a DIFFERENT city does NOT match — otherwise "93 bus" in
    Pune would accept a Mumbai page. Only when the city is unknown do we fall back to country/ccTLD."""
    t = (text or "").lower()
    u = (url or "").lower()
    if city and len(city) >= 3:
        c = city.lower()
        return c in t or c in u            # city known → must match the city, not just the country
    # city unknown → coarser country / ccTLD signal is the best we can do
    if country and len(country) >= 3 and country.lower() in t:
        return True
    dc = _domain_cc(url or "")
    return bool(dc and cc and dc.upper() == cc.strip().upper())
