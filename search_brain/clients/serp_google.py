"""
Google discovery via the legacy no-JS frontend — an EXPENDABLE extra source.

Google routes on User-Agent. A modern UA receives a ~92KB JavaScript shell with zero results
(SearchGuard, deployed Jan 2025); a feature-phone UA receives a ~21KB server-rendered SERP.
Measured on this box, same IP, same curl, same TLS — only the UA differing:

    Chrome/139 UA   91,627 bytes   0 organic links
    Nokia7610 UA    20,946 bytes  10 organic links   (pib.gov.in, icapcarbonaction.com, ...)

No proxy, no browser, no CAPTCHA, sub-second. Costs nothing per query.

⚠️ TREAT THIS AS TEMPORARY. It is the fifth such path in nineteen months; the previous four
survived a median of ~3 months, and one closed within a day of being discussed publicly. It
MUST NOT be the primary discovery source — SearXNG and the browser rung carry the load, so this
dying is a quality dip rather than an outage.

⚠️ OFF-TERMS. Google's robots.txt says `Disallow: /search`, and their ToS prohibit automated
access "in violation of the machine-readable instructions on our web pages". This is a business
decision the founder made explicitly, recorded here so nobody re-derives it as an oversight.
It is NOT the DMCA circumvention theory Google pleaded against SerpApi — no technological
measure is defeated; Google serves this frontend voluntarily to whoever asks with this UA.

SECURITY (charter):
  * SSRF — fixed host, verified after construction; the query is urlencoded into ONE parameter
    and never reaches scheme, host or path.
  * INJECTION — a SERP is attacker-influenceable; titles/URLs are returned raw and MUST pass the
    caller's existing _sanitize and _authority_filter before becoming nodes.
  * COST/DoS — process-wide semaphore and a hard timeout.
  * FAIL-CLOSED — every error path returns [].
  * SECRETS — only a short query prefix is ever logged, never the URL.

🔑 THE FAILURE MODE IS SILENT: when this path dies it returns HTTP 200 with zero parsed results
and no error. That is exactly the shape that hid Brave being rate-limited for months. Hence the
explicit zero-yield warning below — it is the only signal anyone will get.
"""
from __future__ import annotations

import asyncio
import html
import re
from typing import Any
from urllib.parse import urlencode, urlsplit, unquote

from loguru import logger

_BASE = "https://www.google.com/search"
_HOST = "www.google.com"

# The routing key. Not a disguise of our identity — a request for the frontend that renders
# without JavaScript, which Google still operates for devices that cannot run it.
_LEGACY_UA = ("Nokia7610/2.0 (5.0509.1) SymbianOS/7.0s Series60/2.1 "
              "Profile/MIDP-2.0 Configuration/CLDC-1.0")

_MAX_CONCURRENT = 3
_SEM: "asyncio.Semaphore | None" = None
TIMEOUT_S = 12.0
_MAX_BYTES = 2_000_000

# Results are <a ... href="/url?q=TARGET&sa=U&ved=...">…<span>TITLE</span>…</a>. The title is
# NESTED, not the anchor text — capturing anchor text alone yields nothing, which is how the
# first version of this parser silently returned 0 while the URLs were plainly present.
_RESULT = re.compile(r"<a[^>]+href=.?/url\?q=([^&\"]+)[^>]*>(.*?)</a>", re.S)
_TAGS = re.compile(r"<[^>]+>")


def _sem() -> "asyncio.Semaphore":
    global _SEM
    if _SEM is None:
        _SEM = asyncio.Semaphore(_MAX_CONCURRENT)
    return _SEM


def _url(query: str) -> str:
    url = f"{_BASE}?{urlencode({'q': query, 'sca_esv': '1'})}"
    parts = urlsplit(url)
    if parts.scheme != "https" or (parts.hostname or "").lower() != _HOST:
        raise ValueError("google serp url failed host check")
    return url


def _parse(body: str, limit: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw_url, inner in _RESULT.findall(body or ""):
        u = unquote(raw_url)
        host = (urlsplit(u).hostname or "").lower()
        if not host or "google." in host or u in seen:
            continue
        seen.add(u)
        title = html.unescape(_TAGS.sub(" ", inner))
        title = re.sub(r"\s+", " ", title).strip()
        # The rendered title carries a breadcrumb tail ("Title site.com › path"); keep the head,
        # which is the actual page title.
        title = re.split(r"\s+\S+\s+›", title)[0].strip() or host
        if len(title) < 4:
            continue
        out.append({"url": u, "title": title, "content": title})
        if len(out) >= limit:
            break
    return out


async def fetch(query: str, limit: int = 10) -> list[dict[str, Any]]:
    """Google's no-JS SERP as [{url, title, content}]. [] on any failure."""
    q = (query or "").strip()
    if not q:
        return []
    try:
        url = _url(q)
    except Exception as e:
        logger.warning(f"serp_google: refusing to fetch — {e}")
        return []
    try:
        import httpx
        async with _sem():
            async with httpx.AsyncClient(timeout=TIMEOUT_S, follow_redirects=True) as c:
                r = await c.get(url, headers={"User-Agent": _LEGACY_UA,
                                              "Accept-Language": "en-US,en;q=0.9"})
        body = (r.text or "")[:_MAX_BYTES]
    except Exception as e:
        logger.warning(f"serp_google: fetch failed for '{q[:40]}': {type(e).__name__}")
        return []
    if re.search(r"/sorry/|unusual traffic|captcha", body, re.I):
        logger.warning(f"serp_google: CHALLENGED — path may be closing ('{q[:40]}')")
        return []
    res = _parse(body, limit)
    if not res:
        # THE signal. HTTP 200 with nothing parsed is what this path looks like when Google
        # retires it, and it is indistinguishable from a genuinely empty result set unless
        # somebody says so out loud.
        logger.warning(f"serp_google: ZERO results from {len(body)} bytes for '{q[:40]}' — "
                       f"the legacy frontend may have been retired; check the other sources")
    else:
        logger.info(f"serp_google: {len(res)} results for '{q[:40]}'")
    return res
