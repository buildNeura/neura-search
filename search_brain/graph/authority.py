"""
Domain-authority tier classifier (zero-LLM).

The brain's `authority_score` weights an origin TIER prior at 50%. But every web path (grow, crawl,
refresh, internal synthesis) creates nodes with origin="system" → a blanket tier 2, so ~99% of nodes
share the same prior and it can't discriminate. The fix: for web-sourced nodes, derive the tier from
the SOURCE DOMAIN's reputation instead of a flat label.

  tier 3 — authoritative: government, education, standards bodies / IGOs, peer-reviewed publishers
  tier 2 — reputable: major reference, established news/publishers, official vendor docs
  tier 1 — general web: blogs, forums, marketing, everything else (the default)

Curated defaults below; admins extend/override per-domain via sb_settings("authority_domains")
(`{"tier3": [...], "tier2": [...], "tier1": [...]}`, a downgrade list wins). Pure dict/suffix lookups,
cached, no model calls. Used by graph.nodes.create_node (web nodes only) and the reclassify backfill.
"""
from __future__ import annotations

import re
import time
from urllib.parse import urlsplit

from loguru import logger

# Content signals that a page is scholarly/authoritative regardless of its domain (e.g. a journal PDF
# hosted on a .com). A DOI is decisive; otherwise require several weaker markers to avoid false hits.
_DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+")
_SCHOLARLY_MARKERS = ("doi.org/10.", "doi:", "issn", "peer-reviewed", "peer reviewed", "et al.",
                      "references", "bibliography", "cited by", "journal of", "proceedings of",
                      "isbn", "abstract:")

# Tier-3 TLD signals (suffix or dotted-part match, so .gov.uk / .edu.au / .ac.uk all qualify).
_T3_SUFFIX = (".gov", ".mil", ".edu", ".int")
_T3_PART = (".gov.", ".edu.", ".ac.", ".mil.")
_T3_DOMAINS = {
    "who.int", "un.org", "europa.eu", "ec.europa.eu", "ecb.europa.eu", "oecd.org", "imf.org",
    "worldbank.org", "nih.gov", "ncbi.nlm.nih.gov", "pubmed.ncbi.nlm.nih.gov", "cdc.gov", "fda.gov",
    "nasa.gov", "nist.gov", "sec.gov", "irs.gov", "federalreserve.gov", "treasury.gov", "gov.uk",
    "canada.ca", "ietf.org", "w3.org", "iso.org", "iec.ch", "rfc-editor.org",
    "arxiv.org", "ssrn.com", "jstor.org", "nature.com", "science.org", "sciencedirect.com",
    "springer.com", "link.springer.com", "wiley.com", "acm.org", "dl.acm.org", "ieee.org",
    "ieeexplore.ieee.org", "plos.org", "bmj.com", "thelancet.com", "nejm.org",
}
# Tier-2 reputable: major reference, established press, official product/vendor docs.
_T2_DOMAINS = {
    "wikipedia.org", "britannica.com", "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk",
    "nytimes.com", "wsj.com", "washingtonpost.com", "economist.com", "ft.com", "bloomberg.com",
    "theguardian.com", "npr.org", "forbes.com", "hbr.org", "mayoclinic.org", "clevelandclinic.org",
    "healthline.com", "webmd.com", "investopedia.com", "mckinsey.com", "bcg.com", "deloitte.com",
    "pwc.com", "kpmg.com", "ey.com", "gartner.com", "statista.com", "morningstar.com",
    "github.com", "stackoverflow.com", "docs.python.org", "developer.mozilla.org", "learn.microsoft.com",
    "microsoft.com", "aws.amazon.com", "docs.aws.amazon.com", "cloud.google.com", "kubernetes.io",
}

_DEFAULTS = {"tier3": [], "tier2": [], "tier1": []}   # admin ADDITIONS / downgrades on top of the curated sets
_CACHE: dict = {"t": 0.0, "cfg": None}
_TTL = 60.0   # seconds — admin edits take effect within a minute, no per-create DB hit


def _norm(host: str) -> str:
    h = (host or "").lower().strip()
    return h[4:] if h.startswith("www.") else h


def host_of(url: str) -> str:
    try:
        return _norm(urlsplit(url or "").hostname or "")
    except Exception:
        return ""


def _match(host: str, domains) -> bool:
    """True if host equals a listed domain or is a subdomain of one."""
    return any(host == d or host.endswith("." + d) for d in domains)


def base_tier_for_host(host: str) -> int:
    """Curated-defaults classification, no admin overrides (pure, sync, testable)."""
    h = _norm(host)
    if not h:
        return 1
    padded = "." + h + "."
    if h.endswith(_T3_SUFFIX) or any(p in padded for p in _T3_PART) or _match(h, _T3_DOMAINS):
        return 3
    if _match(h, _T2_DOMAINS):
        return 2
    return 1


async def _cfg() -> dict:
    now = time.time()
    if _CACHE["cfg"] is not None and (now - _CACHE["t"]) < _TTL:
        return _CACHE["cfg"]
    cfg = dict(_DEFAULTS)
    try:
        import billing as billing_mod
        admin = await billing_mod.get_setting("authority_domains", {}) or {}
        for k in ("tier3", "tier2", "tier1"):
            cfg[k] = [str(d).strip().lower() for d in (admin.get(k) or []) if str(d).strip()]
    except Exception:
        pass
    _CACHE.update(t=now, cfg=cfg)
    return cfg


async def tier_for_host(host: str) -> int:
    """Effective tier for a host: admin downgrade list wins, then admin tier3/tier2 additions,
    then the curated defaults. Returns 1 for an empty/unknown host."""
    h = _norm(host)
    if not h:
        return 1
    cfg = await _cfg()
    if _match(h, cfg["tier1"]):          # explicit downgrade beats everything
        return 1
    if _match(h, cfg["tier3"]):
        return 3
    if _match(h, cfg["tier2"]):
        return 2
    return base_tier_for_host(h)


async def tier_for_url(url: str) -> int:
    return await tier_for_host(host_of(url))


def signal_tier(text: str) -> int:
    """Content-based authority FLOOR from the page text: a DOI (or several scholarly markers) →
    tier 3, regardless of domain. Returns 0 when there's no signal. Used as max(domain_tier, this)."""
    if not text:
        return 0
    t = text.lower()
    if _DOI_RE.search(text) or "doi.org/10." in t:
        return 3
    hits = sum(1 for m in _SCHOLARLY_MARKERS if m in t)
    return 3 if hits >= 3 else 0


def invalidate_cache() -> None:
    _CACHE.update(t=0.0, cfg=None)


_TIER_TO_ORIGIN = {3: 0.8, 1: 0.3}   # informational; the SQL prior lives in graph.analytics


async def reclassify_tiers(only_origin: str = "system") -> dict:
    """One-off backfill: re-derive authority_tier from each web node's source domain, then recompute
    authority_score. Bounded to origin='system' (the auto web-ingest paths) so curated company/
    scholarly/accredited tiers are left untouched. Returns counts per resulting tier."""
    from database import get_knowledge_pool
    from graph import analytics
    pool = await get_knowledge_pool()
    rows = await pool.fetch(
        "SELECT qa_id::text AS id, source_url FROM sb_qa_nodes "
        "WHERE status='active' AND origin=$1", only_origin)
    updates: list[tuple] = []
    counts = {1: 0, 2: 0, 3: 0}
    for r in rows:
        t = await tier_for_url(r["source_url"] or "")
        counts[t] += 1
        updates.append((r["id"], t))
    if updates:
        async with pool.acquire() as conn:
            await conn.executemany(
                "UPDATE sb_qa_nodes SET authority_tier=$2 WHERE qa_id=$1::uuid", updates)
        # recompute authority_score from the new tiers (full-table, admin one-off — billion-safe path
        # is the per-create classify; this is the migration)
        await analytics.refresh_incremental(full=True)
    logger.info(f"reclassify_tiers(origin={only_origin}): {len(updates)} nodes → "
                f"tier1={counts[1]} tier2={counts[2]} tier3={counts[3]}")
    return {"updated": len(updates), "by_tier": counts}
