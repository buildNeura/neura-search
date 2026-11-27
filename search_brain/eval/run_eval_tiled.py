"""
I6 go/no-go measurement: tile the REAL sources behind the eval queries, measure tiled serving,
then HARD-CLEAN every para so prod stays dark. Bounded + reversible — never a corpus backfill.

  docker exec neura-search-brain python3 /app/eval/run_eval_tiled.py

Per query: resolve the current top result's archived source; tile it (flag forced on in-proc only);
re-run hybrid.search; measure returned chars/tokens with the flood cap applied. Prints before/after
and the token-reduction factor (the YC "same answer, N× fewer tokens" number). Cleans up at the end.
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, "/app")

from models import Viewer
from retrieval import hybrid
from graph.nodes import fetch_nodes_by_ids
from database import get_knowledge_pool
from clients import qdrant_client
import tiling_ingest

HIT = 0.45
QUERIES = [q.strip() for q in (Path(__file__).parent / "queries-2026-07-09.txt").read_text().splitlines() if q.strip()]
CONF = {**tiling_ingest.TILING_DEFAULTS, "enabled": True, "max_paras_per_source": 400,
        "max_per_source_results": 2}


async def _measure(q):
    res = await hybrid.search(q, Viewer(), top_k=10)
    ranked = res.get("ranked") or []
    dense = res.get("dense") or {}
    bodies = await fetch_nodes_by_ids(ranked)
    chars = sum(len(((bodies.get(i) or {}).get("answer") or "").strip()) for i in ranked)
    top_cos = max((float(dense.get(i, 0.0)) for i in ranked), default=0.0)
    n_para = sum(1 for i in ranked if (bodies.get(i) or {}).get("node_kind") == "para")
    return {"n": len(ranked), "chars": chars, "top_cos": round(top_cos, 3), "n_para": n_para}


async def main():
    kpool = await get_knowledge_pool()
    # force the flood-cap cfg cache so serving collapses paras without touching sb_settings
    tiling_ingest._cfg_cache = {"at": 9e18, "v": CONF}
    tiled_sources = set()
    before_rows, after_rows = [], []
    try:
        for q in QUERIES:
            before = await _measure(q)
            before_rows.append(before)
            # resolve the top result's source and tile it (once)
            res = await hybrid.search(q, Viewer(), top_k=5)
            ranked = res.get("ranked") or []
            if not ranked:
                after_rows.append(before)
                continue
            bodies = await fetch_nodes_by_ids(ranked)
            for i in ranked[:3]:
                b = bodies.get(i) or {}
                sid = b.get("source_id")
                if not sid and b.get("source_url"):
                    sid = await kpool.fetchval(
                        "SELECT source_id::text FROM sb_sources WHERE (url=$1 OR canonical_url=$1) "
                        "AND (clean_text_ref IS NOT NULL OR source_id IN "
                        "(SELECT source_id FROM sb_source_chunks)) LIMIT 1", b.get("source_url"))
                if sid and sid not in tiled_sources:
                    try:
                        n = await tiling_ingest.tile_source(sid, origin="system", conf=CONF)
                        if n:
                            tiled_sources.add(sid)
                    except Exception as e:
                        print(f"  tile failed for {sid}: {e}")
            after = await _measure(q)
            after_rows.append(after)

        def summ(rows):
            hits = sum(1 for r in rows if r["top_cos"] >= HIT)
            avg = sum(r["chars"] for r in rows) / max(1, len(rows))
            return hits, round(avg), round(avg / 4)
        bh, bc, bt = summ(before_rows)
        ah, ac, at = summ(after_rows)
        paraq = sum(1 for r in after_rows if r["n_para"] > 0)
        print(f"\n=== I6 (bounded, {len(tiled_sources)} sources tiled) ===")
        print(f"BEFORE: hit {bh}/{len(before_rows)} · {bc} chars ≈ {bt} tokens/query")
        print(f"AFTER : hit {ah}/{len(after_rows)} · {ac} chars ≈ {at} tokens/query "
              f"({paraq} queries now served ≥1 para)")
        if at:
            print(f"token reduction: {bt/at:.1f}x  (hit-rate {'held' if ah >= bh else 'DROPPED'})")
    finally:
        # HARD CLEAN every para created (prod stays dark)
        cleaned = 0
        for sid in tiled_sources:
            rows = await kpool.fetch(
                "SELECT qa_id::text AS id FROM sb_qa_nodes WHERE source_id=$1::uuid AND node_kind='para'", sid)
            for r in rows:
                try:
                    await qdrant_client.delete_question(r["id"])
                except Exception:
                    pass
                await kpool.execute("DELETE FROM sb_qa_sentences WHERE qa_id=$1::uuid", r["id"])
                cleaned += 1
            await kpool.execute(
                "DELETE FROM sb_qa_nodes WHERE source_id=$1::uuid AND node_kind='para'", sid)
            # revert any anchor promotion this measurement caused
            await kpool.execute(
                "UPDATE sb_qa_nodes SET node_kind='node' WHERE source_id=$1::uuid AND node_kind='page'", sid)
        left = await kpool.fetchval("SELECT count(*) FROM sb_qa_nodes WHERE node_kind='para'")
        print(f"\ncleanup: removed {cleaned} para(s); residual paras in DB = {left}")


asyncio.run(main())
