"""
LLM cluster naming + summaries (§7e).

Community detection (graph/analytics) is cheap + deterministic and runs on every rebuild.
NAMING a cluster (a themed label + 1-2 sentence summary) needs an LLM, so it must NOT run
inline on every rebuild. This module does it **cheaply, asynchronously, and debounced**:
analytics flags new / significantly-changed clusters by setting `summary = NULL`, and this
labeler names only those (`WHERE summary IS NULL`). A single drain runs at a time; concurrent
triggers coalesce. Uses the admin-configured extraction model (server-funded, cheap).
"""
from __future__ import annotations

import asyncio

from loguru import logger

from database import get_knowledge_pool
import billing as billing_mod
from clients import llm_provider

_SAMPLE = 12          # representative members shown to the LLM per cluster
_BATCH = 30           # clusters named per pass
_running = False


async def _sample_text(conn, cid: str, level: int) -> str:
    if level >= 1:
        # a parent theme has no direct nodes — sample its child clusters' names + summaries
        rows = await conn.fetch(
            "SELECT label, summary FROM sb_clusters WHERE parent_cluster_id=$1::uuid "
            "ORDER BY member_count DESC LIMIT $2", cid, _SAMPLE)
        lines = []
        for r in rows:
            line = f"- {(r['label'] or '').strip()}: {(r['summary'] or '').strip()}".strip(": ").strip()
            if line and line != "-":
                lines.append(line[:200])
        return "\n".join(lines)
    rows = await conn.fetch(
        "SELECT label, topic, hover_sentence FROM sb_qa_nodes "
        "WHERE cluster_id=$1::uuid AND status='active' "
        "ORDER BY pagerank_score DESC NULLS LAST LIMIT $2", cid, _SAMPLE)
    lines = []
    for r in rows:
        head = (r["label"] or r["topic"] or "").strip()
        body = (r["hover_sentence"] or "").strip()
        line = f"- {head}: {body}".strip(": ").strip()
        if line and line != "-":
            lines.append(line[:180])
    return "\n".join(lines)


async def label_pending(plan=None, limit: int = _BATCH) -> int:
    """Name + summarise up to `limit` clusters that need it (summary IS NULL). Returns count."""
    pool = await get_knowledge_pool()
    cids = await pool.fetch(
        "SELECT cluster_id::text AS id, level FROM sb_clusters "
        "WHERE summary IS NULL AND member_count > 0 ORDER BY level ASC, member_count DESC LIMIT $1", limit)
    if not cids:
        return 0
    if plan is None:
        plan = await billing_mod.extraction_plan(None)
    done = 0
    for c in cids:
        cid, level = c["id"], int(c["level"] or 0)
        async with pool.acquire() as conn:
            sample = await _sample_text(conn, cid, level)
        if not sample.strip():
            continue
        if level >= 1:
            system = ("You name and summarise a BROAD PARENT THEME that groups several related "
                      "sub-clusters. Be concise and factual — capture the umbrella topic.")
            user = (f"These sub-clusters belong to ONE parent theme:\n{sample}\n\n"
                    'Return JSON only: {"label": "<=4 word umbrella theme", '
                    '"summary": "1-2 sentence description of the overall theme"}.')
        else:
            system = ("You name and summarise a cluster of related knowledge items for a search index. "
                      "Be concise, factual, and specific — no marketing language.")
            user = (f"These items all belong to ONE cluster:\n{sample}\n\n"
                    'Return JSON only: {"label": "<=5 word theme name", '
                    '"summary": "1-2 sentence description of what this cluster covers"}.')
        try:
            obj, _usage = await llm_provider.generate_json(system, user, max_tokens=220, plan=plan)
        except Exception as e:
            logger.warning(f"cluster_labeler: LLM failed for {cid}: {e}")
            continue
        if not obj:
            continue
        label = str(obj.get("label") or "").strip()[:120]
        summary = str(obj.get("summary") or "").strip()[:1000]
        if not summary:
            continue
        async with pool.acquire() as conn:
            await conn.execute(
                "UPDATE sb_clusters SET label=COALESCE(NULLIF($2,''),label), summary=$3, "
                "labeled_at=NOW(), labeled_member_count=member_count, updated_at=NOW() "
                "WHERE cluster_id=$1::uuid", cid, label, summary)
        done += 1
    logger.info(f"cluster_labeler: named {done}/{len(cids)} clusters")
    return done


async def refresh_paths() -> None:
    """Recompute each node's cluster_path ("Parent / Child") from the CURRENT cluster labels,
    so LLM names show in the breadcrumb immediately (rebuild writes paths before naming runs)."""
    from graph.analytics import _REBUILD_LOCK
    pool = await get_knowledge_pool()
    async with pool.acquire() as conn:
        async with conn.transaction():
            # The same lock as the analytics rebuild: both rewrite every node, and at once they deadlock.
            await conn.execute("SELECT pg_advisory_xact_lock($1)", _REBUILD_LOCK)
            await conn.execute(
                """UPDATE sb_qa_nodes n
                   SET cluster_path = COALESCE(p.label || ' / ', '') || c.label
                   FROM sb_clusters c
                   LEFT JOIN sb_clusters p ON p.cluster_id = c.parent_cluster_id
                   WHERE n.cluster_id = c.cluster_id AND c.label IS NOT NULL""")


async def _drain() -> None:
    global _running
    _running = True
    try:
        while (await label_pending()) > 0:
            pass
        await refresh_paths()
    except Exception as e:
        logger.warning(f"cluster_labeler drain failed: {e}")
    finally:
        _running = False


def schedule() -> None:
    """Debounced trigger: ensure a labeling pass runs soon; coalesce concurrent triggers.
    Safe to call from any async context; a no-op if no event loop is running."""
    if _running:
        return
    try:
        asyncio.get_running_loop().create_task(_drain())
    except RuntimeError:
        pass  # no running loop — caller can `await label_pending()` directly
