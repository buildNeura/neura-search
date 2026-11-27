"""
I6 eval runner (Page Partitioning go/no-go). Reproduces the pre-tiling baseline measurement so
before/after are apples-to-apples: run the SAME public queries through the SAME serving path
(hybrid.search inside the prod container, zero-LLM, anonymous viewer, never grows), and measure
per query: top cosine (hit@0.45), returned answer chars, est tokens (chars/4).

  docker exec neura-search-brain python3 /app/eval/run_eval.py [--out /tmp/after.json]

Compare to eval/baseline-2026-07-09.json. Go criterion: hit-rate >= baseline AND tokens/query drop
materially. The "returned" text uses the SAME body the viewer would show a searcher — for a para
node that's the paragraph; for a legacy blob it's the whole answer (that's the whole point).
"""
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, "/app")

from models import Viewer
from retrieval import hybrid
from graph.nodes import fetch_nodes_by_ids

HIT_COS = 0.45
QUERIES = (Path(__file__).parent / "queries-2026-07-09.txt").read_text().splitlines()


async def _one(q: str) -> dict:
    q = q.strip()
    if not q:
        return {}
    res = await hybrid.search(q, Viewer(), top_k=10)   # anonymous, public-only, no grow
    ranked = res.get("ranked") or []
    dense = res.get("dense") or {}
    top_cos = max((float(dense.get(i, 0.0)) for i in ranked), default=0.0)
    bodies = await fetch_nodes_by_ids(ranked)          # anon path already scoped by hybrid
    # the text a searcher re-pays: each hit's shown answer body (para = the paragraph)
    chars = 0
    top_label = top_src = None
    top_answer_chars = 0
    for idx, i in enumerate(ranked):
        b = bodies.get(i) or {}
        ans = (b.get("answer") or b.get("context") or "").strip()
        chars += len(ans)
        if idx == 0:
            top_label = b.get("label")
            top_src = b.get("source_url")
            top_answer_chars = len(ans)
    return {"q": q, "n": len(ranked), "top_cos": round(top_cos, 3),
            "returned_chars": chars, "est_tokens": chars // 4,
            "top_label": top_label, "top_src": top_src, "top_answer_chars": top_answer_chars}


async def main():
    out_path = None
    if "--out" in sys.argv:
        out_path = sys.argv[sys.argv.index("--out") + 1]
    rows = [r for r in [await _one(q) for q in QUERIES] if r]
    hits = sum(1 for r in rows if r["top_cos"] >= HIT_COS)
    avg_chars = sum(r["returned_chars"] for r in rows) / max(1, len(rows))
    avg_tokens = sum(r["est_tokens"] for r in rows) / max(1, len(rows))
    summary = {"queries": len(rows), "hit_at_cos0.45": f"{hits}/{len(rows)}",
               "avg_returned_chars": round(avg_chars), "avg_est_tokens": round(avg_tokens)}
    print(json.dumps(summary, indent=1))
    if out_path:
        Path(out_path).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
        print(f"wrote {out_path}")


asyncio.run(main())
