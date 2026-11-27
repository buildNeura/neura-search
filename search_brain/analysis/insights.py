"""
Analysis Workbench — LLM map-reduce Insights report (P4).

Reads the WHOLE node set (no truncation) and produces a grounded analytical report — Overview,
Key themes, Agreements, Conflicts/contradictions, Gaps, Timeline, Recommendations — by map-reduce:
  MAP   : batch the nodes, summarise each batch in PARALLEL (one cheap LLM call each), stream progress.
  REDUCE: stream a Markdown report token-by-token from the batch summaries (generate_stream).
Streamed as SSE so the frontend shows the pipeline live and the report appears as it's written (R1).
Paid-gated (any LLM plan) at the router.
"""
from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator

from loguru import logger

from config import get_settings
from models import Viewer
from graph import edges as edges_mod
from graph import nodes as nodes_mod
from clients.llm_provider import generate_json, generate_stream

settings = get_settings()

_MAP_SYSTEM = (
    "You read a BATCH of knowledge nodes (documents) so a later step can synthesise across the whole "
    "set. Extract the substantive content relevant to the focus: the key claims/findings, the stance or "
    "position taken, and notable specifics (names, numbers, dates). Return STRICT JSON "
    "{\"summary\":\"4-8 sentences of concrete substance\",\"claims\":[\"short factual claim\", …≤6],"
    "\"theme\":\"<=6 words\"}. Use ONLY the given content; be specific; if a batch is thin, say so."
)
_REDUCE_SYSTEM = (
    "You are a research analyst. Given BATCH SUMMARIES that together cover a set of knowledge documents, "
    "write a thorough analytical report in GitHub-flavored Markdown with EXACTLY these sections (use ## "
    "headings): \n"
    "## Overview — 2-3 sentences on what this set covers.\n"
    "## Key themes — bullet list of the main themes with a one-line gloss each.\n"
    "## Agreements — where the sources converge / reinforce each other.\n"
    "## Conflicts & contradictions — where sources disagree; name the specific tension. If none, say so.\n"
    "## Gaps & open questions — what's missing or unresolved across the set.\n"
    "## Timeline / trend — any temporal signal or evolution (omit if none).\n"
    "## Recommendations — concrete, actionable next steps grounded in the above.\n"
    "Be specific and ground EVERY claim in the provided summaries. Note uncertainty. Do NOT invent "
    "sources or facts. Keep it tight and skimmable."
)


async def insights_stream(viewer: Viewer, ids: list[str], plan: Any = None,
                          focus: str = "", include_sources: bool = False) -> AsyncIterator[dict[str, Any]]:
    ids = [str(i) for i in (ids or []) if i]
    focus = (focus or "").strip()
    yield {"type": "start", "focus": focus}
    graph = await edges_mod.get_subgraph(viewer, ids)
    nbi = {n["id"]: n for n in graph["nodes"]}
    sub = [i for i in ids if i in nbi]
    if not sub:
        yield {"type": "token", "text": "No accessible nodes to analyse."}
        yield {"type": "done"}
        return
    bodies = await nodes_mod.fetch_nodes_by_ids(sub)
    # Opt-in: read each node's COMPLETE referenced page (archived snapshot first; live-scrape only when a
    # node has no stored text) so the report reasons over the full source, not just the terse answer.
    src_texts: dict[str, str] = {}
    if include_sources:
        yield {"type": "stage_start", "key": "sources", "label": f"Reading full referenced pages for {len(sub)} nodes"}
        try:
            src_texts = await nodes_mod.fetch_source_texts(
                sub, viewer, per_cap=6000, total_budget=200_000, max_nodes=len(sub), live_fetch=True)
        except Exception as e:
            logger.warning(f"insights: fetch_source_texts failed: {e}")
        yield {"type": "stage_done", "key": "sources", "ms": 0}
    bn = max(5, int(settings.analysis_mapreduce_batch))
    batches = [sub[i:i + bn] for i in range(0, len(sub), bn)]
    nb = len(batches)
    yield {"type": "stage_start", "key": "map", "label": f"Reading {len(sub)} nodes in {nb} batch(es)", "total": nb}

    async def _do(idx: int, bids: list[str]):
        lines = []
        cap = 2000 if include_sources else 500   # full page vs terse answer
        for i in bids:
            lbl = nbi.get(i, {}).get("label") or "node"
            ans = (src_texts.get(i) or bodies.get(i, {}).get("answer") or "")[:cap]
            lines.append(f"- {lbl}: {ans}")
        user = f"FOCUS: {focus or 'general analysis'}\n\nNODES IN THIS BATCH:\n" + "\n".join(lines)
        out, usage = await generate_json(_MAP_SYSTEM, user, max_tokens=620, plan=plan)
        return idx, out, usage

    tasks = [asyncio.create_task(_do(k, b)) for k, b in enumerate(batches)]
    summaries: list[dict | None] = [None] * nb
    total_usage, done = 0, 0
    for fut in asyncio.as_completed(tasks):
        try:
            idx, out, usage = await fut
        except Exception as e:
            logger.warning(f"insights map batch failed: {e}")
            done += 1
            continue
        done += 1
        total_usage += (usage or {}).get("total", 0)
        summaries[idx] = {"theme": (out.get("theme") if isinstance(out, dict) else "") or "",
                          "summary": (out.get("summary") if isinstance(out, dict) else "") or "",
                          "claims": (out.get("claims") if isinstance(out, dict) else []) or []}
        yield {"type": "stage_progress", "key": "map", "done": done, "total": nb}
    yield {"type": "stage_done", "key": "map"}

    blocks = []
    for j, s in enumerate(summaries):
        if not s:
            continue
        cl = "; ".join(s.get("claims") or [])
        blocks.append(f"[batch {j + 1}] theme: {s['theme']}\n{s['summary']}" + (f"\nclaims: {cl}" if cl else ""))
    if not blocks:
        yield {"type": "token", "text": "Could not extract any content from the selection."}
        yield {"type": "done"}
        return

    yield {"type": "stage_start", "key": "synth", "label": "Synthesising the report"}
    user = (f"FOCUS: {focus or 'general analysis of this document set'}\nNODE COUNT: {len(sub)}\n\n"
            f"BATCH SUMMARIES:\n" + "\n\n".join(blocks))
    got_token = False
    try:
        async for ev in generate_stream(_REDUCE_SYSTEM, [{"role": "user", "content": user}],
                                        max_tokens=1900, plan=plan):
            if ev.get("type") == "token":
                got_token = True
                yield {"type": "token", "text": ev["text"]}
            elif ev.get("type") == "usage":
                total_usage += int(ev.get("total", 0) or 0)
            elif ev.get("type") == "error":
                yield {"type": "token", "text": "\n\n_(synthesis interrupted)_"}
    except Exception as e:
        logger.warning(f"insights reduce failed: {e}")
        if not got_token:
            yield {"type": "token", "text": "Report synthesis failed. Try again."}
    yield {"type": "stage_done", "key": "synth"}

    if plan is not None and getattr(plan, "meter", False) and getattr(plan, "tenant_id", None) and total_usage:
        try:
            from billing import record_usage
            await record_usage(plan.tenant_id, total_usage)
        except Exception:
            pass
    yield {"type": "done", "count": len(sub)}
