"""
Coverage analytics for the brain owner (MH7 / NH3).

Surfaces where the brain is weak so curation can be directed: most-missed queries (demand the
brain can't serve), most-used nodes, stale nodes, and thin/sparse clusters (gap signal, NH3).
Misses live in sb_events (shared DB); nodes/clusters live in the knowledge DB.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends

from database import get_pool, get_knowledge_pool
from auth import require_admin, Principal

router = APIRouter(prefix="/brain", tags=["analytics"])


@router.get("/admin/analytics")
async def analytics(days: int = 30, limit: int = 20, _: Principal = Depends(require_admin)) -> dict:
    """Owner coverage dashboard: top misses, top-used, stale, and thin clusters (gap heatmap)."""
    days = max(1, min(int(days), 365))
    limit = max(1, min(int(limit), 100))
    shared = await get_pool()
    kpool = await get_knowledge_pool()

    top_missed = await shared.fetch(
        f"""SELECT query, COUNT(*) AS misses, MAX(created_at) AS last_seen
            FROM sb_events
            WHERE event_type='miss' AND query IS NOT NULL AND length(trim(query)) > 2
              AND created_at > NOW() - INTERVAL '{days} days'
            GROUP BY query ORDER BY misses DESC, last_seen DESC LIMIT $1""", limit)

    top_used = await kpool.fetch(
        "SELECT qa_id::text, label, topic, usage_count FROM sb_qa_nodes "
        "WHERE status='active' AND usage_count > 0 ORDER BY usage_count DESC LIMIT $1", limit)

    stale = await kpool.fetch(
        "SELECT qa_id::text, label, topic, last_verified_at FROM sb_qa_nodes "
        "WHERE status='active' ORDER BY last_verified_at ASC NULLS FIRST LIMIT $1", limit)

    thin_clusters = await kpool.fetch(
        "SELECT cluster_id::text, label, member_count, level FROM sb_clusters "
        "WHERE member_count > 0 ORDER BY member_count ASC LIMIT $1", limit)

    totals = await kpool.fetchrow(
        "SELECT COUNT(*) FILTER (WHERE status='active') AS active_nodes, "
        "COUNT(*) FILTER (WHERE status='superseded') AS superseded_nodes, "
        "COALESCE(SUM(jsonb_array_length(flags)),0) AS open_flags FROM sb_qa_nodes")
    miss_total = await shared.fetchval(
        f"SELECT COUNT(*) FROM sb_events WHERE event_type='miss' AND created_at > NOW() - INTERVAL '{days} days'")

    return {
        "window_days": days,
        "totals": {**dict(totals), "misses": int(miss_total or 0)},
        "top_missed": [dict(r) for r in top_missed],
        "top_used": [dict(r) for r in top_used],
        "stale": [dict(r) for r in stale],
        "thin_clusters": [dict(r) for r in thin_clusters],
    }
