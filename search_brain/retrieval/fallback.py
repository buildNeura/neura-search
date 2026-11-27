"""
Lazy source-chunk fallback (I2) + internal growth (I3).

On a Q&A miss, if we already hold a relevant SOURCE (archived chunks), synthesise a cited answer
from those chunks instead of returning "not covered" — then permanently grow the Q&A layer with
a new node so the next identical query is a fast hit. Uses the LLM, so it runs ONLY for callers
with a plan/BYOM (standard anonymous search stays free + zero-LLM). No source chunks → caller
falls back to the honest miss (+ the logged miss feeds the background crawler = external growth I4).
"""
from __future__ import annotations

import math
from typing import Any, Optional

from loguru import logger

from config import get_settings
from database import get_knowledge_pool
from clients import embeddings
from clients.llm_provider import generate_json
from models import Viewer, CreateNodeRequest
from graph.nodes import create_node

settings = get_settings()


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


async def _relevant_chunks(query: str, rows: list, qvec: Optional[list[float]]) -> list:
    """Keep only chunks semantically close to the query (FTS alone matches common words across
    unrelated domains). Returns the in-threshold chunks (best first); [] if none clear the gate."""
    texts = [r["text"] for r in rows if r["text"]]
    if not texts:
        return []
    try:
        if qvec is None:
            qvec = await embeddings.embed_query(query)
        cvecs = await embeddings.embed_documents(texts)
    except Exception as e:
        logger.warning(f"fallback relevance embed failed ({e}); skipping synth to avoid off-topic answer")
        return []
    thr = settings.fallback_relevance_threshold
    scored = sorted(zip(rows, (_cosine(qvec, cv) for cv in cvecs)), key=lambda x: x[1], reverse=True)
    return [r for r, s in scored if s >= thr]

_SYNTH_SYSTEM = (
    "You answer a question using ONLY the provided source passages. Be accurate and concise; "
    "never invent facts. If the passages do not contain the answer, return an empty answer. "
    'Return STRICT JSON: {"answer": "", "label": "1-3 word label", "hover_sentence": "one sentence", '
    '"topic": "2-4 words"}.')


async def lazy_answer(query: str, viewer: Viewer, plan, qvec: Optional[list[float]] = None) -> Optional[dict[str, Any]]:
    """I2: find visible source chunks matching the query (FTS), synthesise a cited answer.
    Returns {answer,label,hover_sentence,topic,source_url,source_id,visibility,tenant_id,tokens} or None.
    `qvec` (the query embedding, reused from hybrid.search) gates chunks on semantic relevance so an
    out-of-domain query whose words happen to overlap unrelated content yields an honest miss, not a
    confident wrong answer with off-topic citations."""
    kpool = await get_knowledge_pool()
    tid = viewer.tenant_id
    rows = await kpool.fetch(
        """SELECT c.text, s.source_id::text AS source_id, s.url, s.title,
                  s.visibility, s.tenant_id::text AS tenant_id,
                  ts_rank(to_tsvector('english', c.text), plainto_tsquery('english', $1)) AS rank
           FROM sb_source_chunks c JOIN sb_sources s ON s.source_id = c.source_id
           WHERE to_tsvector('english', c.text) @@ plainto_tsquery('english', $1)
             AND COALESCE(s.index_status,'') <> 'dead'
             AND (s.visibility='public'
                  OR ($2::uuid IS NOT NULL AND s.tenant_id=$2::uuid AND s.visibility='company'))
           ORDER BY rank DESC LIMIT 12""",
        query, (tid if tid else None))
    if not rows:
        return None
    # Semantic gate: drop lexical-only (off-topic) chunks before spending an LLM call.
    rows = await _relevant_chunks(query, list(rows), qvec)
    if not rows:
        logger.debug(f"lazy_answer: no chunk cleared relevance gate for '{query[:50]}' -> honest miss")
        return None
    context = "\n\n".join(r["text"] for r in rows[:6])
    top = rows[0]
    user = f"QUESTION: {query}\n\nSOURCE PASSAGES:\n{context}"
    obj, usage = await generate_json(_SYNTH_SYSTEM, user, max_tokens=700, plan=plan)
    obj = obj or {}
    answer = (obj.get("answer") or "").strip()
    if not answer:
        return None
    return {"answer": answer, "label": (obj.get("label") or query[:60]).strip()[:120],
            "hover_sentence": (obj.get("hover_sentence") or "").strip(),
            "topic": (obj.get("topic") or "").strip()[:200],
            "source_url": top["url"], "source_id": top["source_id"],
            "visibility": top["visibility"] or "public", "tenant_id": top["tenant_id"],
            "gen_model": getattr(plan, "model", None), "gen_provider": getattr(plan, "provider", None),
            "tokens": (usage or {}).get("total", 0)}


async def lazy_answer_extractive(query: str, viewer: Viewer, qvec: Optional[list[float]] = None) -> Optional[dict[str, Any]]:
    """ZERO-LLM fallback: when no node matched but the answer sits in an archived source body, return
    the best-matching chunk VERBATIM (extractive) + heuristic label/topic. Runs for EVERYONE (free/anon
    included) so 'the answer is in the raw body' is served AND registered forever via grow_internal."""
    kpool = await get_knowledge_pool()
    tid = viewer.tenant_id
    rows = await kpool.fetch(
        """SELECT c.text, s.source_id::text AS source_id, s.url, s.title,
                  s.visibility, s.tenant_id::text AS tenant_id,
                  ts_rank(to_tsvector('english', c.text), plainto_tsquery('english', $1)) AS rank
           FROM sb_source_chunks c JOIN sb_sources s ON s.source_id = c.source_id
           WHERE to_tsvector('english', c.text) @@ plainto_tsquery('english', $1)
             AND COALESCE(s.index_status,'') <> 'dead'
             AND (s.visibility='public'
                  OR ($2::uuid IS NOT NULL AND s.tenant_id=$2::uuid AND s.visibility='company'))
           ORDER BY rank DESC LIMIT 12""",
        query, (tid if tid else None))
    if not rows:
        return None
    rows = await _relevant_chunks(query, list(rows), qvec)   # same semantic gate — no off-topic passages
    if not rows:
        return None
    top = rows[0]
    text = (top["text"] or "").strip()
    if len(text) < 40:
        return None
    from generation.extract import raw_keywords, clean_key
    _ents, topic = raw_keywords(text, top["title"] or "")
    return {"answer": clean_key(text)[:1200] or text[:1200],
            "label": (topic or (top["title"] or query)[:60]).strip()[:120],
            "hover_sentence": clean_key(text[:200])[:160], "topic": (topic or "")[:200],
            "source_url": top["url"], "source_id": top["source_id"],
            "visibility": top["visibility"] or "public", "tenant_id": top["tenant_id"],
            "gen_model": None, "gen_provider": None, "tokens": 0, "extractive": True}


async def spawn_passage_node(query: str, parent_qa_id: str, passage: str) -> None:
    """Demand-driven, ZERO-LLM node spawning: when a query matches INSIDE a large source PAGE node, promote
    the matched PASSAGE into its own focused node (answer = the passage) so the next identical query is a
    direct hit. The child inherits the parent's source_url + permissions, so 'refer to the link' still
    reaches the FULL raw page (parent node / source snapshot) for deeper analysis. Best-effort, non-blocking.
    Dedups against an existing same-question node so repeated/near-simultaneous queries don't pile up."""
    try:
        q = (query or "").strip()
        ans = (passage or "").strip()
        if len(q) < 3 or len(ans) < 40:
            return
        kpool = await get_knowledge_pool()
        p = await kpool.fetchrow(
            "SELECT source_url, visibility, tenant_id::text AS tid FROM sb_qa_nodes WHERE qa_id=$1::uuid",
            parent_qa_id)
        if not p:
            return
        dup = await kpool.fetchval(
            "SELECT 1 FROM sb_qa_nodes WHERE status='active' AND lower(question)=lower($1) LIMIT 1", q)
        if dup:
            return
        from generation.extract import raw_keywords, clean_key
        _ents, topic = raw_keywords(ans, "")
        req = CreateNodeRequest(question=q, answer=ans, origin="system",
                                visibility=p["visibility"] or "public",
                                source_url=p["source_url"], tenant_id=p["tid"],
                                why_created="passage promoted from a source page on query")
        filled = {"question": q, "answer": ans, "context": ans,
                  "label": (topic or q[:60]).strip()[:120],
                  "hover_sentence": clean_key(ans[:200])[:160], "topic": (topic or "")[:200],
                  "entities": [], "llm_completed_fields": []}
        await create_node(req, filled)
        logger.info(f"spawn_passage_node: promoted passage for '{q[:50]}' from {p['source_url']}")
    except Exception as e:
        logger.warning(f"spawn_passage_node failed: {e}")


async def source_passage(qa_id: str, query: str) -> Optional[dict[str, Any]]:
    """I5 high-stakes: return the verbatim source-of-record passage for a node (the chunk best
    matching the query, else the first chunk) so the caller can cite the original, not the
    generated answer. None if the node has no archived source."""
    kpool = await get_knowledge_pool()
    node = await kpool.fetchrow(
        "SELECT source_id::text AS sid, source_url FROM sb_qa_nodes WHERE qa_id=$1::uuid", qa_id)
    if not node or not node["sid"]:
        return None
    row = await kpool.fetchrow(
        """SELECT text FROM sb_source_chunks WHERE source_id=$1::uuid
           ORDER BY ts_rank(to_tsvector('english', text), plainto_tsquery('english', $2)) DESC,
                    ordinal ASC LIMIT 1""", node["sid"], query)
    if not row:
        return None
    return {"passage": row["text"], "source_url": node["source_url"], "source_id": node["sid"]}


async def grow_internal(query: str, synth: dict[str, Any]) -> None:
    """I3: persist the synthesised answer as a new Q&A node so the next identical query is a
    fast Q&A hit (coverage compounds). Best-effort, non-blocking."""
    try:
        req = CreateNodeRequest(question=query, answer=synth["answer"], origin="system",
                                visibility=synth.get("visibility") or "public",
                                source_url=synth.get("source_url"),
                                tenant_id=synth.get("tenant_id"),
                                gen_model=synth.get("gen_model"), gen_provider=synth.get("gen_provider"))
        # extractive (zero-LLM) promotions are RAW → empty llm_completed_fields; LLM synth marks its fields.
        llm_fields = [] if synth.get("extractive") else ["answer", "label", "hover_sentence", "topic"]
        filled = {"question": query, "answer": synth["answer"], "context": synth["answer"],
                  "label": synth.get("label") or query[:60], "hover_sentence": synth.get("hover_sentence") or "",
                  "topic": synth.get("topic") or "", "entities": [],
                  "llm_completed_fields": llm_fields}
        await create_node(req, filled)
        logger.info(f"grow_internal: indexed a new Q&A node for '{query[:50]}'")
    except Exception as e:
        logger.warning(f"grow_internal failed for '{query[:50]}': {e}")
