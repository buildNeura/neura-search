"""Per-user effective location: a manually set profile location beats IP geolocation.

One resolution rule, used by every localizing surface (viewer geo bootstrap, /brain/me,
graph_grow's discovery bias, the dev API/MCP search tools):

    manual profile location (users.loc_*)  >  coarse IP lookup (clients.geo.from_ip)

The manual location is city-granular on purpose: a user in a suburb ("Findlay Creek") is
stored with loc_city = the containing city ("Ottawa"), because locality ranking matches
page text against the CITY name — suburb names live only in the display label. Everything
fails open: missing columns (migration not yet applied), DB hiccups, or no row all resolve
to the IP path, never an error."""
from __future__ import annotations

from typing import Any, Optional

from loguru import logger

from clients import geo as geo_mod
from database import get_pool


async def manual(user_id: Optional[str]) -> Optional[dict[str, Any]]:
    """The user's manually set location (source='profile'), or None when unset/unavailable."""
    if not user_id:
        return None
    try:
        pool = await get_pool()
        row = await pool.fetchrow(
            "SELECT loc_label, loc_suburb, loc_city, loc_region, loc_country, loc_cc, loc_lat, loc_lon "
            "FROM users WHERE user_id=$1::uuid", user_id)
    except Exception as e:
        logger.debug(f"user_geo.manual failed (fail open to IP): {e}")
        return None
    if not row or not (row["loc_city"] or row["loc_cc"] or row["loc_label"]):
        return None
    return {
        "source": "profile",
        "label": row["loc_label"] or "",
        "suburb": row["loc_suburb"],
        "city": row["loc_city"],
        "region": row["loc_region"],
        "country": row["loc_country"],
        "country_code": row["loc_cc"],
        "lat": row["loc_lat"],
        "lon": row["loc_lon"],
    }


async def set_manual(user_id: str, loc: dict[str, Any], label: str) -> None:
    """Persist a geocoded location as the user's manual override."""
    pool = await get_pool()
    await pool.execute(
        "UPDATE users SET loc_label=$2, loc_suburb=$3, loc_city=$4, loc_region=$5, loc_country=$6, "
        "loc_cc=$7, loc_lat=$8, loc_lon=$9, loc_updated_at=NOW() WHERE user_id=$1::uuid",
        user_id, (label or "")[:200], loc.get("suburb"), loc.get("city"), loc.get("region"),
        loc.get("country"), loc.get("country_code"), loc.get("lat"), loc.get("lon"))


async def clear_manual(user_id: str) -> None:
    """Remove the manual override — serving falls back to the request IP."""
    pool = await get_pool()
    await pool.execute(
        "UPDATE users SET loc_label=NULL, loc_suburb=NULL, loc_city=NULL, loc_region=NULL, "
        "loc_country=NULL, loc_cc=NULL, loc_lat=NULL, loc_lon=NULL, loc_updated_at=NOW() "
        "WHERE user_id=$1::uuid", user_id)


async def effective(user_id: Optional[str], ip: str) -> dict[str, Any]:
    """The location serving should use for this request: manual profile else IP. Always a dict
    (source='none' when neither resolves), with `label` filled — never raises."""
    loc = await manual(user_id)
    if loc is None:
        loc = await geo_mod.from_ip(ip or "unknown")
    if not loc.get("label"):
        loc["label"] = geo_mod.label(loc)
    return loc
