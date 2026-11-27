"""Geolocation endpoints — pull the caller's location so the brain can serve region-aware results.

  GET  /brain/geo            → coarse location from the request IP (no prompt, free; city/country)
  POST /brain/geo  {lat,lon} → precise location from the browser Geolocation API (opt-in), reverse-geocoded

Both are open (work for anonymous viewers too) and cheap. The frontend caches the result and threads it
into grow/search so results are local-relevant; it also drives the "serving for {place}" display."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel

from fastapi import HTTPException

from auth import current_principal, require_admin, Principal
from clients import geo
import user_geo
import visits

router = APIRouter(prefix="/brain", tags=["geo"])


# Client IP: only a proxy header the operator trusts counts (TRUSTED_PROXY_HEADER).
from netutil import client_ip  # noqa: E402,F401

@router.get("/geo")
async def geo_from_ip(request: Request,
                      principal: Principal = Depends(current_principal)) -> dict:
    """The caller's serving location: their manually set profile location when they have one
    (source='profile'), else coarse city/country from the request IP (city-level; never road-level)."""
    loc = await user_geo.effective(principal.user_id, client_ip(request))
    loc["label"] = loc.get("label") or geo.label(loc)
    return loc


class SetLocation(BaseModel):
    q: str          # free-text place, e.g. "Findlay Creek, Ottawa" or "Pune, India"


@router.post("/geo/resolve")
async def geo_resolve(body: SetLocation, request: Request) -> dict:
    """Free-text place → structured location for ANONYMOUS/browser-local use: nothing is
    persisted server-side — the viewer stores the result in this browser and threads it into
    search/grow itself (source='manual'). Open to everyone (location is not a paid feature);
    per-IP rate-limited (Nominatim courtesy + abuse guard) on top of the in-process cache."""
    import billing as billing_mod
    text = (body.q or "").strip()
    if not text or len(text) < 2:
        raise HTTPException(status_code=400, detail="Type a place — a neighbourhood, city or 'City, Country'.")
    if not await billing_mod.fetch_rate_allow("geores", client_ip(request), 12, 3600):
        raise HTTPException(status_code=429, detail="Too many location lookups — try again shortly.")
    loc = await geo.forward_geocode(text)
    if loc.get("source") == "none":
        raise HTTPException(status_code=404,
                            detail="Couldn't find that place — try 'Neighbourhood, City' or 'City, Country'.")
    loc["label"] = geo.label(loc)
    return loc


@router.post("/me/location")
async def set_location(body: SetLocation, request: Request,
                       principal: Principal = Depends(current_principal)) -> dict:
    """Set the signed-in user's location (the profile badge's "update location", Google-style).
    Free text is geocoded to a structured place; the result then OVERRIDES IP geolocation for
    search ranking, web-grow discovery bias, and relative-date anchoring until cleared.
    Every plan including Free — location is serving correctness, never an upsell."""
    if principal.is_anonymous:
        raise HTTPException(status_code=401, detail="Sign in to set your location.")
    text = (body.q or "").strip()
    if not text or len(text) < 2:
        raise HTTPException(status_code=400, detail="Type a place — a neighbourhood, city or 'City, Country'.")
    import billing as billing_mod
    if not await billing_mod.fetch_rate_allow("geores", client_ip(request), 12, 3600):
        raise HTTPException(status_code=429, detail="Too many location lookups — try again shortly.")
    loc = await geo.forward_geocode(text)
    if loc.get("source") == "none":
        raise HTTPException(status_code=404,
                            detail="Couldn't find that place — try 'Neighbourhood, City' or 'City, Country'.")
    label = geo.label(loc) or text[:200]
    await user_geo.set_manual(principal.user_id, loc, label)
    out = {**loc, "source": "profile", "label": label}
    return out


@router.delete("/me/location")
async def clear_location(request: Request,
                         principal: Principal = Depends(current_principal)) -> dict:
    """Clear the manual location — serving falls back to the request IP. Returns the IP-based
    location so the client can refresh its cached copy immediately."""
    if principal.is_anonymous:
        raise HTTPException(status_code=401, detail="Sign in to update your location.")
    await user_geo.clear_manual(principal.user_id)
    loc = await geo.from_ip(client_ip(request))
    loc["label"] = geo.label(loc)
    return loc


class PreciseGeo(BaseModel):
    lat: float
    lon: float


@router.post("/geo")
async def geo_precise(body: PreciseGeo) -> dict:
    """Precise location from browser GPS coords (opt-in) → reverse-geocoded to a road/address."""
    loc = await geo.reverse_geocode(body.lat, body.lon)
    loc["label"] = geo.label(loc)
    return loc


class Track(BaseModel):
    vid: str                       # client-generated visitor id (stable per browser, anon-safe)
    path: str = ""                 # what they're viewing
    first: bool = False            # True on page load (→ append a visit row); False on heartbeat


@router.post("/track")
async def track(body: Track, request: Request,
                principal: Principal = Depends(current_principal)) -> dict:
    """Record a visit/heartbeat WITH the caller's coarse IP location, and return their SERVING
    location so the viewer reuses it for region-aware serving. The visit row always logs the IP
    location (analytics = where visitors actually are); the RESPONSE prefers a manually set
    profile location (that's what serving should use). Anonymous-OK (tracked by visitor id)."""
    ip = client_ip(request)
    loc = await geo.from_ip(ip)
    loc["label"] = geo.label(loc)
    await visits.record(
        visitor_id=(body.vid or "")[:80] or "anon",
        user_id=principal.user_id,
        tenant_id=getattr(principal.viewer, "tenant_id", None),
        is_admin=bool(principal.is_platform_admin),
        loc=loc, ip=ip, user_agent=request.headers.get("user-agent", ""),
        path=body.path, first=bool(body.first))
    try:
        manual = await user_geo.manual(principal.user_id)
        if manual:
            return manual
    except Exception:
        pass
    return loc


@router.get("/admin/visitors")
async def admin_visitors(minutes: int = 5, limit: int = 5000, days: int = 30,
                         _: Principal = Depends(require_admin)) -> dict:
    """Admin: who is viewing now (live presence) + who visited (history) + headline stats, with location.
    `days` bounds the recent-visitors history (default 30; 0 = full retained history)."""
    return {
        "stats": await visits.stats(),
        "active": await visits.active(minutes=minutes, limit=200),
        "recent": await visits.recent(limit=limit, days=days),
    }
