"""
Per-site scraping profiles — the "customized scraper for sites like this" registry.

Anti-bot targets don't respond to one global recipe. Each hard domain gets its own profile the
scrape tiers consult BEFORE fetching. This is per-SITE operational config (proxy/session/wait/retry
policy), NOT sector logic — it does not encode anything about the site's industry, so it stays
consistent with the platform's no-sector-hardcoding rule.

Default profile == today's behaviour, so unlisted sites are unchanged. A new hard site is one new
row here — no code change. Fields (all optional; missing = default):

  tier            "auto"    auto = free direct → escalate to proxy render on block (current flow)
                            "render"  = always go straight to the browser render (skip direct)
                            "blocked" = known hard anti-bot (e.g. Yelp/PerimeterX) — do NOT spend a
                                        proxy render; the cheap direct attempt returns the wall and
                                        the caller shows a clean "site blocks extraction" message.
  prefer_proxy    False     skip the datacenter direct fetch, render immediately (client-rendered
                            catalogs: saves a doomed ~2-4s direct attempt = faster).
  render_wait_ms  None      override the browser-render settle time (heavy PLPs hydrate late).
  render_retries  0         extra render attempts on a blocked/thin result. A rotating proxy changes the
                            exit IP per new connection, so a retry is a fresh residential IP.
  proxy_country   None      desired exit-IP country (ISO-2). Consumed once per-request proxy geo is
                            wired (Increment 3c); recorded now so profiles are complete.
  api             None      XHR/API-replication recipe (ladder rung 3 — cheapest for a hard site). Hit
                            the site's OWN JSON endpoint (impersonated) and skip HTML/render entirely;
                            often no anti-bot on the API. Shape:
                              {"match": <regex vs the target URL>,        # e.g. r"/biz/([\\w-]+)"
                               "endpoint": <template, {0},{1}=regex groups>,# "https://api.site/biz/{0}"
                               "proxy": <bool, route via the residential exit IP>}
                            Discover the endpoint once via the browser Network tab (Fetch/XHR). The
                            JSON flows into the extractor's state-JSON record walker. Per-SITE config,
                            not sector logic. Left empty until a site's endpoint is captured.

Matching is by registrable domain (label + public suffix), with a fallback to the bare label so
`marks.com` also matches a hypothetical `marks.ca`.
"""
from __future__ import annotations

from typing import Any, Optional
from urllib.parse import urlsplit

DEFAULT_PROFILE: dict[str, Any] = {
    "tier": "auto",
    "prefer_proxy": False,
    "render_wait_ms": None,
    "render_retries": 0,
    "proxy_country": None,
    "api": None,
}

# Keyed by registrable domain. Seeded from what we've observed live; extend freely.
_PROFILES: dict[str, dict[str, Any]] = {
    # Client-rendered retail catalogs — always need the browser render; skipping the direct fetch
    # makes them faster, and a retry rides out the flaky render.
    "marks.com":     {"tier": "render", "prefer_proxy": True, "render_wait_ms": 4000, "render_retries": 1, "proxy_country": "ca"},
    "footlocker.ca": {"tier": "render", "prefer_proxy": True, "render_wait_ms": 3500, "render_retries": 1, "proxy_country": "ca"},
    "footlocker.com":{"tier": "render", "prefer_proxy": True, "render_wait_ms": 3500, "render_retries": 1, "proxy_country": "us"},
    # Yelp (PerimeterX/HUMAN) — BEATABLE now via the render tier + session warming: the cold deep-link
    # is walled, but warming through the homepage earns a passing token and the retry returns the real
    # /biz/ listings (mobile + desktop both verified). Straight to the browser render (skip the doomed
    # direct fetch); render_retries gives warming a second shot on a bad PerimeterX score.
    "yelp.ca":       {"tier": "render", "prefer_proxy": True, "render_wait_ms": 4000, "render_retries": 1, "proxy_country": "ca"},
    "yelp.com":      {"tier": "render", "prefer_proxy": True, "render_wait_ms": 4000, "render_retries": 1, "proxy_country": "us"},
    # Still-hard / login-walled — kept blocked (untested against warming; aggressive or auth-gated).
    "tripadvisor.com": {"tier": "blocked"},
    "instagram.com": {"tier": "blocked"},
    "facebook.com":  {"tier": "blocked"},
    "linkedin.com":  {"tier": "blocked"},
}

# Public-suffix fragments that take two labels (so co.uk → registrable is x.co.uk). Small, common set.
_TWO_LABEL_TLDS = {"co.uk", "com.au", "co.nz", "co.jp", "com.br", "co.za", "com.mx", "co.in", "com.sg"}


def _registrable(url: str) -> tuple[str, str]:
    """(registrable_domain, bare_label) for a URL. 'www.marks.com' → ('marks.com','marks')."""
    try:
        host = (urlsplit(url).hostname or "").lower()
    except Exception:
        return "", ""
    parts = [p for p in host.split(".") if p]
    if len(parts) >= 3 and ".".join(parts[-2:]) in _TWO_LABEL_TLDS:
        reg = ".".join(parts[-3:])
        label = parts[-3]
    elif len(parts) >= 2:
        reg = ".".join(parts[-2:])
        label = parts[-2]
    else:
        reg = host
        label = parts[0] if parts else host
    return reg, label


def profile_for(url: str) -> dict[str, Any]:
    """Merged profile for a URL (DEFAULT_PROFILE overlaid with the matching domain entry)."""
    reg, label = _registrable(url)
    match: Optional[dict[str, Any]] = _PROFILES.get(reg)
    if match is None and label:
        # fallback: same brand on a different TLD (marks.com entry also covers marks.ca)
        for dom, prof in _PROFILES.items():
            if dom.split(".")[0] == label:
                match = prof
                break
    return {**DEFAULT_PROFILE, **(match or {})}
