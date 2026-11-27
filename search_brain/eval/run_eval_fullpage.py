import sys; sys.path.insert(0, "/app")
import asyncio, statistics
from pathlib import Path
from models import Viewer
from retrieval import hybrid
from database import get_knowledge_pool
from graph.nodes import fetch_nodes_by_ids

QUERIES = [q.strip() for q in Path("/app/eval/queries-2026-07-09.txt").read_text().splitlines() if q.strip()]

async def _page_chars(k, source_id):
    """Full-page text an agent would read WITHOUT tiling (deep-research/reason feeds this)."""
    ref = await k.fetchval("SELECT clean_text_ref FROM sb_sources WHERE source_id=$1::uuid", source_id)
    if ref:
        try:
            from clients import minio_client
            t = minio_client.get_text(ref) or ""
            if t.strip(): return len(t)
        except Exception: pass
    rows = await k.fetch("SELECT text FROM sb_source_chunks WHERE source_id=$1::uuid", source_id)
    return sum(len(r["text"] or "") for r in rows)

async def m():
    k = await get_knowledge_pool()
    rows = []
    for q in QUERIES:
        res = await hybrid.search(q, Viewer(), top_k=5)
        ranked = res["ranked"]; dense = res.get("dense") or {}
        if not ranked: continue
        bodies = await fetch_nodes_by_ids(ranked)
        # the top PARA result (the answering paragraph tiling surfaces)
        top_para = next((i for i in ranked if (bodies.get(i) or {}).get("node_kind") == "para"), None)
        if not top_para: continue
        b = bodies[top_para]
        para_chars = len((b.get("answer") or "").strip())
        page_chars = await _page_chars(k, b.get("source_id"))
        hit = dense.get(top_para, 0.0) >= 0.45
        if page_chars > 0:
            rows.append((q, page_chars, para_chars, hit, page_chars/max(1,para_chars)))
    if not rows:
        print("no para-topped queries"); return
    pages = [r[1] for r in rows]; paras = [r[2] for r in rows]; ratios = [r[4] for r in rows]
    hits = sum(1 for r in rows if r[3])
    print(f"queries where a paragraph answers: {len(rows)}/{len(QUERIES)}  (hit@0.45: {hits}/{len(rows)})")
    print(f"FULL PAGE  (what reason/deep-research feeds today): avg {round(sum(pages)/len(pages)):,} chars "
          f"~ {round(sum(pages)/len(pages)/4):,} tok  (median {round(statistics.median(pages)):,} chars)")
    print(f"PARAGRAPH  (what tiling feeds instead):             avg {round(sum(paras)/len(paras)):,} chars "
          f"~ {round(sum(paras)/len(paras)/4):,} tok  (median {round(statistics.median(paras)):,} chars)")
    print(f"TOKEN REDUCTION per answering result: {round(sum(pages)/max(1,sum(paras)),1)}x  "
          f"(median per-query {round(statistics.median(ratios),1)}x)")
    print("\nsample (query -> page_chars / para_chars = ratio):")
    for q, pg, pa, h, r in sorted(rows, key=lambda x:-x[4])[:6]:
        print(f"  {r:5.1f}x  {pg:6,} -> {pa:5,}  {'hit' if h else 'miss'}  {q[:44]}")
asyncio.run(m())
