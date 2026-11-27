"""
Structured facet filters (System A) + natural-language filter (System B).

System A: a `filters` dict on the search request narrows the ranked candidates server-side
(permission-respecting — applied AFTER the visibility-scoped retrieval, never widening it).
Supported facets: origin, author_type, min_authority, canonical, endorsed_only, cluster_id,
topic, source_domain, fresh_days, exclude_flagged.

System B: translate_nl() turns a natural-language request ("only verified professors, last 12
months, exclude flagged") into the same facet dict via the LLM, then System A runs unchanged.
"""
from __future__ import annotations

import json
from typing import Any, Optional
from urllib.parse import urlparse

from loguru import logger

from database import get_knowledge_pool
from clients.llm_provider import generate_json


def _domain(url: str) -> str:
    try:
        return urlparse(url or "").netloc.replace("www.", "")
    except Exception:
        return ""


async def apply(ranked: list[str], filters: dict[str, Any]) -> list[str]:
    """Return `ranked` keeping only nodes that satisfy the facet predicates (order preserved)."""
    if not ranked or not filters:
        return ranked
    pool = await get_knowledge_pool()
    rows = await pool.fetch(
        "SELECT qa_id::text AS id, origin, author_type, authority_tier, canonical, topic, "
        "source_url, cluster_id::text AS cluster_id, "
        "COALESCE(array_length(endorsed_by,1),0) AS endorsed, "
        "jsonb_array_length(COALESCE(flags,'[]'::jsonb)) AS nflags, "
        "last_verified_at, valid_from FROM sb_qa_nodes WHERE qa_id = ANY($1::uuid[])", ranked)
    meta = {r["id"]: r for r in rows}

    origin = set(filters.get("origin") or [])
    author_type = set(filters.get("author_type") or [])
    min_auth = filters.get("min_authority")
    canonical = filters.get("canonical")
    endorsed_only = filters.get("endorsed_only")
    cluster_id = filters.get("cluster_id")
    topic = (filters.get("topic") or "").lower().strip()
    domain = (filters.get("source_domain") or "").lower().strip()
    fresh_days = filters.get("fresh_days")
    exclude_flagged = filters.get("exclude_flagged")

    import datetime as _dt
    now = _dt.datetime.now(_dt.timezone.utc)
    as_of = None                                   # NH2 time-travel: only nodes that existed by this date
    if filters.get("as_of"):
        try:
            as_of = _dt.datetime.fromisoformat(str(filters["as_of"]).replace("Z", "+00:00"))
            if as_of.tzinfo is None:
                as_of = as_of.replace(tzinfo=_dt.timezone.utc)
        except Exception:
            as_of = None

    def ok(r) -> bool:
        if origin and r["origin"] not in origin:
            return False
        if author_type and r["author_type"] not in author_type:
            return False
        if min_auth is not None and int(r["authority_tier"] or 0) < int(min_auth):
            return False
        if canonical and not r["canonical"]:
            return False
        if endorsed_only and int(r["endorsed"] or 0) <= 0:
            return False
        if cluster_id and r["cluster_id"] != cluster_id:
            return False
        if topic and topic not in (r["topic"] or "").lower():
            return False
        if domain and _domain(r["source_url"]) != domain:
            return False
        if exclude_flagged and int(r["nflags"] or 0) > 0:
            return False
        if fresh_days is not None and r["last_verified_at"]:
            lv = r["last_verified_at"]
            if lv.tzinfo is None:
                lv = lv.replace(tzinfo=_dt.timezone.utc)
            if (now - lv).days > int(fresh_days):
                return False
        if as_of is not None and r["valid_from"]:
            vf = r["valid_from"]
            if vf.tzinfo is None:
                vf = vf.replace(tzinfo=_dt.timezone.utc)
            if vf > as_of:                          # node created after the as-of date → didn't exist then
                return False
        return True

    return [cid for cid in ranked if cid in meta and ok(meta[cid])]


_NL_SYSTEM = (
    "Translate a natural-language search filter into JSON facets. Keys (omit any not implied): "
    "origin (subset of [system,scholarly,user_public,user_accredited,company]), author_type (list), "
    "min_authority (1-3), canonical (bool), endorsed_only (bool), cluster_id (uuid), topic (string), "
    "source_domain (string), fresh_days (int), exclude_flagged (bool). "
    'Return STRICT JSON, e.g. {"origin":["user_accredited"],"fresh_days":365,"exclude_flagged":true}.')


async def translate_nl(text: str, plan=None) -> dict[str, Any]:
    """System B: NL → facet dict. Returns {} on failure (no filtering)."""
    if not (text or "").strip():
        return {}
    try:
        obj, _usage = await generate_json(_NL_SYSTEM, text, max_tokens=200, plan=plan)
        return obj if isinstance(obj, dict) else {}
    except Exception as e:
        logger.warning(f"NL filter translate failed: {e}")
        return {}
