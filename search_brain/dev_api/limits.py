"""Rate limiting + monthly quota metering for the developer API.

Caps come from the operator's limits (sb_settings "limits": api_requests_per_month,
api_requests_per_second) at REQUEST TIME with a 60s cache, so edits apply live. 0 = unlimited.
Every endpoint is available to every company on a self-hosted install.

  * per-key rps: Redis INCR+EXPIRE on a 2-second bucket (fail-OPEN, the
    billing.anon_grow_allow pattern) — cap = max(burst, 2*rps).
  * monthly: sb_api_usage row per (client_id, year, month); the TENANT total (sum over
    its keys) is what the cap bounds. 429 + Retry-After when exhausted.
"""
from __future__ import annotations

import datetime as _dt
import time
from typing import Any, Optional

from fastapi import HTTPException
from loguru import logger

from database import get_pool

TRIAL_FEATURES = {"api_requests_per_month": 1_000, "api_writes_per_month": 50,
                  "api_internal_per_month": 5_000,
                  "api_rps": 5, "api_burst": 10, "api_max_results": 25, "api_media_mb": 8,
                  "tier": "trial"}

_cache: dict[str, tuple[float, dict]] = {}
_CACHE_TTL = 60.0


async def tier_features(tenant_id: str) -> dict[str, Any]:
    """The developer-API caps in force for a company (60s cache): the operator's limits, every
    endpoint enabled. If the limits cannot be read, the conservative TRIAL caps apply."""
    hit = _cache.get(tenant_id)
    if hit and time.time() - hit[0] < _CACHE_TTL:
        return hit[1]
    feats: dict[str, Any] = dict(TRIAL_FEATURES)
    try:
        import billing as billing_mod
        lim = await billing_mod.limits()
        rps = int(lim.get("api_requests_per_second") or 10)
        feats = {
            "api_requests_per_month": int(lim.get("api_requests_per_month") or 0),   # 0 = unlimited
            "api_internal_per_month": 0,      # internal calls share the one monthly pool
            "api_writes_per_month": 0,
            "api_rps": rps,
            "api_burst": max(rps * 2, 20),
            "api_max_results": 50,
            "api_media_mb": 8,
            "api_match": True,
            "tier": "self-hosted",
        }
    except Exception as e:
        logger.warning(f"dev_api tier_features({tenant_id}) failed (trial caps): {e}")
    _cache[tenant_id] = (time.time(), feats)
    return feats


def _month_end_seconds() -> tuple[int, str]:
    now = _dt.datetime.now(_dt.timezone.utc)
    nxt = (_dt.datetime(now.year + 1, 1, 1, tzinfo=_dt.timezone.utc) if now.month == 12
           else _dt.datetime(now.year, now.month + 1, 1, tzinfo=_dt.timezone.utc))
    return max(1, int((nxt - now).total_seconds())), nxt.isoformat()


def _429(error: str, retry_after: int, extra: Optional[dict] = None) -> HTTPException:
    detail = {"error": error, **(extra or {})}
    return HTTPException(status_code=429, detail=detail, headers={"Retry-After": str(retry_after)})


_local_buckets: dict[tuple[str, int], int] = {}


def _check_local(client_id: str, cap: int) -> None:
    """In-process fallback bucket, used only when Redis cannot answer.

    Per-worker rather than per-cluster, so it is looser than the Redis limiter — but it is
    bounded, which is the whole point: the previous behaviour returned silently on any Redis
    error, meaning one dead cache handed the public internet an UNLIMITED request rate on a
    metered, money-spending surface. Charter §3: fail closed when the limiter is down.
    """
    bucket = int(time.time()) // 2
    for k in [k for k in _local_buckets if k[1] != bucket]:
        del _local_buckets[k]                       # single live bucket, no unbounded growth
    key = (client_id, bucket)
    n = _local_buckets[key] = _local_buckets.get(key, 0) + 1
    if n > cap:
        raise _429("rate_limited", 1, {"limit_rps": max(1, cap // 2), "burst": cap})


async def check_rps(client_id: str, feats: dict[str, Any]) -> None:
    """Per-key request-rate guard. Redis down → fall back to the in-process bucket, never
    to 'no limit at all'."""
    rps = int(feats.get("api_rps") or 10)
    burst = int(feats.get("api_burst") or 20)
    cap = max(burst, rps * 2)   # 2-second bucket
    try:
        from clients.redis_client import get_client
        r = get_client()
        if r is None:
            return _check_local(client_id, cap)
        bucket = int(time.time()) // 2
        key = f"sb:api:rps:{client_id}:{bucket}"
        n = await r.incr(key)
        if n == 1:
            await r.expire(key, 6)
        if int(n) > cap:
            raise _429("rate_limited", 1, {"limit_rps": rps, "burst": burst})
    except HTTPException:
        raise
    except Exception as e:
        logger.warning(f"dev_api rps check: Redis unavailable, using in-process bucket: {e}")
        _check_local(client_id, cap)


def require_feature(feats: dict, key: str, label: str) -> None:
    """Gate a premium endpoint on a tier feature. 403 with an upgrade path, never a silent pass.

    Deliberately DEFAULT-DENY: a tier that does not explicitly carry the flag does not get the
    feature. The opposite default is how `match` — N+1 retrievals per call, the most expensive
    read on the surface — ended up reachable from plans that were never sold it.
    """
    from fastapi import HTTPException
    if not feats.get(key):
        raise HTTPException(
            status_code=403,
            detail={"error": "feature_not_in_plan", "feature": key,
                    "message": f"{label} is not included in the '{feats.get('tier') or 'current'}' "
                               f"plan. Basic search is available on every plan; upgrade to a "
                               f"developer plan for {label}."})


async def check_and_record(client_id: str, tenant_id: str, *, is_write: bool = False,
                           kind: str = "web") -> dict[str, Any]:
    """Monthly-cap gate + usage record for ONE billable call. Returns the caps in force.
    The cap bounds the TENANT total (all its keys) — per the tier ladder.

    kind="internal" (scope:"internal" reads over the tenant's OWN corpus — free-internal-brain
    decision 2026-07-24) bills the SEPARATE api_internal_per_month pool: paired quotas per plan
    (e.g. dev = 50k web + 50k internal). Tiers without an internal quota keep legacy behavior —
    the call bills the ordinary request pool — so bespoke rows never break."""
    feats = await tier_features(tenant_id)
    internal = kind == "internal" and int(feats.get("api_internal_per_month") or 0) > 0
    now = _dt.datetime.utcnow()
    pool = await get_pool()
    row = await pool.fetchrow(
        """SELECT COALESCE(SUM(request_count),0) AS req, COALESCE(SUM(write_count),0) AS wr,
                  COALESCE(SUM(internal_count),0) AS itn
           FROM sb_api_usage WHERE tenant_id=$1::uuid AND period_year=$2 AND period_month=$3""",
        tenant_id, now.year, now.month)
    used_req, used_wr, used_itn = int(row["req"]), int(row["wr"]), int(row["itn"])
    cap_req = int(feats.get("api_requests_per_month") or 0)
    cap_itn = int(feats.get("api_internal_per_month") or 0)
    cap_wr = int(feats.get("api_writes_per_month") or 0)
    secs, resets_at = _month_end_seconds()
    if internal:
        if used_itn >= cap_itn:
            raise _429("internal_quota_exhausted", secs,
                       {"limit": cap_itn, "used": used_itn, "resets_at": resets_at,
                        "tier": feats.get("tier")})
    elif cap_req and used_req >= cap_req:
        raise _429("quota_exhausted", secs,
                   {"limit": cap_req, "used": used_req, "resets_at": resets_at, "tier": feats.get("tier")})
    if is_write and cap_wr and used_wr >= cap_wr:
        raise _429("write_quota_exhausted", secs,
                   {"limit": cap_wr, "used": used_wr, "resets_at": resets_at, "tier": feats.get("tier")})
    await pool.execute(
        """INSERT INTO sb_api_usage (client_id, tenant_id, period_year, period_month,
                                     request_count, write_count, internal_count)
           VALUES ($1, $2::uuid, $3, $4, $5, $6, $7)
           ON CONFLICT (client_id, period_year, period_month)
           DO UPDATE SET request_count  = sb_api_usage.request_count + EXCLUDED.request_count,
                         write_count    = sb_api_usage.write_count + EXCLUDED.write_count,
                         internal_count = sb_api_usage.internal_count + EXCLUDED.internal_count,
                         updated_at     = NOW()""",
        client_id, tenant_id, now.year, now.month,
        0 if internal else 1, 1 if is_write else 0, 1 if internal else 0)
    return feats


async def usage_summary(tenant_id: str) -> dict[str, Any]:
    """This month's usage + the caps in force (the `usage` tool / GET /brain/v1/usage)."""
    feats = await tier_features(tenant_id)
    now = _dt.datetime.utcnow()
    pool = await get_pool()
    rows = await pool.fetch(
        """SELECT client_id, request_count, write_count, internal_count FROM sb_api_usage
           WHERE tenant_id=$1::uuid AND period_year=$2 AND period_month=$3
           ORDER BY request_count DESC""", tenant_id, now.year, now.month)
    total_req = sum(int(r["request_count"]) for r in rows)
    total_wr = sum(int(r["write_count"]) for r in rows)
    total_itn = sum(int(r["internal_count"]) for r in rows)
    _secs, resets_at = _month_end_seconds()
    return {
        "tier": feats.get("tier"),
        "period": f"{now.year}-{now.month:02d}",
        "requests_used": total_req,
        "requests_limit": int(feats.get("api_requests_per_month") or 0),
        "internal_used": total_itn,
        "internal_limit": int(feats.get("api_internal_per_month") or 0),
        "writes_used": total_wr,
        "writes_limit": int(feats.get("api_writes_per_month") or 0),
        "rps": int(feats.get("api_rps") or 0),
        "burst": int(feats.get("api_burst") or 0),
        "max_results": int(feats.get("api_max_results") or 50),
        "resets_at": resets_at,
        "per_key": [{"client_id": r["client_id"], "requests": int(r["request_count"]),
                     "internal": int(r["internal_count"]),
                     "writes": int(r["write_count"])} for r in rows],
    }
