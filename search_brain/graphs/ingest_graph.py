"""
Ingest flow as a LangGraph StateGraph (M-D): extract -> persist -> rebuild.
`run_ingest()` returns the same dict the original ingest._run_ingest did, so the
ingest endpoints/UI are unchanged. Metering happens in the rebuild node.
"""
from __future__ import annotations

from typing import Any

from loguru import logger
from langgraph.graph import StateGraph, START, END

from graphs.state import IngestState
from generation.extract import extract_qa, raw_extract
from graph.nodes import create_node
from graph import edges as edges_mod
from graph import analytics as analytics_mod
from models import CreateNodeRequest, CreatedBy
import billing as billing_mod


async def _extract(state: IngestState) -> dict:
    # RAW (zero-LLM, fast) by default; LLM Q&A-mining only when deep + a plan is present.
    if state.get("deep") and state.get("plan") is not None:
        pairs, truncated, _usage = await extract_qa(state["text"], state.get("title"), state.get("plan"))
    else:
        pairs, truncated, _usage = await raw_extract(state["text"], state.get("title"), state.get("plan"))
    return {"pairs": pairs, "truncated": truncated, "tokens": _usage.get("total", 0)}


async def _persist(state: IngestState) -> dict:
    created: list = []
    _plan = state.get("plan")
    _gm = getattr(_plan, "model", None); _gp = getattr(_plan, "provider", None)
    _cb = state.get("created_by")
    _cb = CreatedBy(**_cb) if isinstance(_cb, dict) else None
    for p in state.get("pairs", []):
        creq = CreateNodeRequest(
            origin=state["origin"], visibility=state["visibility"],
            source_url=state.get("source_url"), tenant_id=state.get("tenant_id"),
            allowed_roles=state.get("allowed_roles") or [],
            allowed_users=state.get("allowed_users") or [],
            source_id=state.get("source_id"), created_by=_cb,
            theme=(p.get("topic") or None), gen_model=_gm, gen_provider=_gp,
        )
        filled = {**p, "context": p["answer"],
                  "llm_completed_fields": p.get("llm_completed_fields",
                      ["question", "answer", "label", "hover_sentence", "topic", "entities"])}
        try:
            created.append(await create_node(creq, filled))
        except Exception as e:
            logger.error(f"ingest persist: create_node failed: {e}")
    return {"created": created}


async def _rebuild(state: IngestState) -> dict:
    communities = 0
    if state.get("created"):
        await edges_mod.build_edges()
        a = await analytics_mod.rebuild_analytics()
        communities = a.get("communities", 0)
        plan = state.get("plan")
        if plan is not None and getattr(plan, "meter", False) and getattr(plan, "tenant_id", None):
            try:
                await billing_mod.record_usage(plan.tenant_id, state.get("tokens", 0))
            except Exception:
                pass
    return {"communities": communities}


def _build():
    g = StateGraph(IngestState)
    g.add_node("extract", _extract)
    g.add_node("persist", _persist)
    g.add_node("rebuild", _rebuild)
    g.add_edge(START, "extract")
    g.add_edge("extract", "persist")
    g.add_edge("persist", "rebuild")
    g.add_edge("rebuild", END)
    return g.compile()


_GRAPH = _build()


async def run_ingest(text: str, title: Any, source_url: Any, origin: str,
                     visibility: str, tenant_id: Any, plan: Any = None,
                     allowed_roles: Any = None, allowed_users: Any = None,
                     source_id: Any = None, created_by: Any = None, deep: bool = False) -> dict:
    if not (text or "").strip():
        return {"created": 0, "communities": 0, "truncated": False, "nodes": []}
    final = await _GRAPH.ainvoke({
        "text": text, "title": title, "source_url": source_url, "origin": origin,
        "visibility": visibility, "tenant_id": tenant_id, "plan": plan,
        "allowed_roles": allowed_roles or [], "allowed_users": allowed_users or [],
        "source_id": source_id, "created_by": created_by, "deep": deep,
    })
    created = final.get("created", [])
    return {
        "created": len(created),
        "truncated": final.get("truncated", False),
        "communities": final.get("communities", 0),
        "nodes": [{"qa_id": c["qa_id"], "label": c.get("label"), "question": c["question"]} for c in created],
    }
