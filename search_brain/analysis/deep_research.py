"""
Deep Research — iterative, glass-box web research over a specific question.

The single-pass web-grow (chat / ask-the-data) answers a broad question but fails a specific factual
one ("how much does a Walmart Spark driver get paid per delivery in Canada?"): one search with the raw
sentence returns generic pages that outrank the niche answer, and nothing checks whether what came back
actually answers the question. This engine fixes that by REFORMULATING the question into several targeted
sub-queries, growing the web for each, GRADING whether the gathered evidence answers it, and RETRYING
once with a follow-up query when it doesn't — then producing an answer (or an honest "here's what I
searched and what's missing").

TIERED (one shared grow core, two ends):
  • PAID (a real `plan`)  → LLM reformulation + LLM grading + an LLM-synthesised cited answer.
  • FREE (`plan is None`) → rule-based reformulation + heuristic grading + a ZERO-LLM extractive answer
    (reuse retrieval.highlight.compose_extractive: the best verbatim sentence(s) from the grown pages,
    ranked by the precomputed Voyage sentence vectors — retrieval, not generation). Free users still get
    the real figure when it's on the web, with citations, and we never spend a generative token.

Reformulation/grading for PAID run on the server-funded query-intent model (billing.query_intent_plan) —
free for the tenant — so the tenant's paid token pool is spent only on the final synthesis.

Streamed as glass-box events consumed by the chat / analyze / search frontends:
  start · stage_start/stage_done · subqueries · status · searching · node · sources · token · answer · done
"""
from __future__ import annotations

import asyncio
import json
import re
from typing import Any, AsyncIterator, Optional

from loguru import logger

import billing as billing_mod
from clients import embeddings
from clients.llm_provider import generate_json, generate_stream
from config import get_settings
from graph.nodes import fetch_nodes_by_ids
from graphs import web_growth_graph
from retrieval import highlight as highlight_mod
from retrieval import sentence_index

_settings = get_settings()

# A sentence that likely CARRIES a quantitative answer (money / rate / per-unit). Used to (a) grade free
# coverage and (b) rescue the extractive answer toward the number-bearing line. Sector-agnostic.
_ANSWER_RE = re.compile(
    r"(\$\s?\d|\d+(?:\.\d+)?\s?(?:dollars|cad|usd|%|percent)|\bper\s+(?:delivery|order|trip|hour|mile|km|item|stop)\b"
    r"|\bearn\w*\b|\bpaid?\b|\baverage[sd]?\b|\bsalary\b|\brate[sd]?\b)", re.I)

_STOP = set(
    "the a an of to in on for and or is are be how much do does did what which who where when why "
    "can could would should will i you they them their there here get gets getting make makes made "
    "per about into over under with without from as at by it its this that these those your our".split())

_SITE_HINTS = ("reddit", "glassdoor", "indeed", "quora")

_DR_ANSWER_SYSTEM = (
    "You are a rigorous research analyst who has just searched and read fresh web pages to answer a "
    "SPECIFIC question. Answer it using ONLY the EVIDENCE below (freshly-grown web pages + any brain "
    "context). Lead with the concrete answer (the number/figure/fact) when the evidence supports it, "
    "then the supporting detail. Cite sources inline as [n]. Do NOT invent figures. If the exact answer "
    "isn't in the evidence, say plainly what IS known, what specific piece is missing, and which of the "
    "sub-queries were searched — but NEVER claim you cannot search or lack web access; you just did. "
    "Be concise, use compact GitHub-flavored Markdown.")

_PLAN_SYSTEM = (
    "You turn ONE research question into a few high-yield web-search queries that will surface the exact "
    "answer. Prefer specific entity + attribute phrasings, add a couple of variants (synonyms, the year, "
    "a likely source site like reddit/glassdoor), and keep each query short. Return STRICT JSON "
    '{"queries":["q1","q2","q3"]}. No more than the number requested.')

_GRADE_SYSTEM = (
    "You judge whether the EVIDENCE answers the QUESTION. Return STRICT JSON "
    '{"covered": true|false, "missing": "<what specific fact is still missing, <=12 words>", '
    '"followup_query": "<one targeted web query that would find the missing fact>"}. '
    "covered=true only if a reader could state the specific answer from the evidence.")


# --------------------------------------------------------------------------------------------------
# Reformulation
# --------------------------------------------------------------------------------------------------
async def _llm_subqueries(question: str, qi_plan: Any, n: int) -> list[str]:
    try:
        out, _u = await generate_json(
            _PLAN_SYSTEM, f"QUESTION: {question}\n\nReturn at most {n} queries.", max_tokens=220, plan=qi_plan)
        qs = [str(s).strip() for s in ((out or {}).get("queries") or []) if str(s).strip()]
        return _dedup_queries([question] + qs)[: n + 1]
    except Exception as e:
        logger.warning(f"deep_research LLM reformulation failed: {e}")
        return _rule_subqueries(question, n)


def _rule_subqueries(question: str, n: int) -> list[str]:
    """Zero-LLM expansion: keep the salient words (proper nouns + content words), then template a few
    high-yield variants (a source-site hint, a 'how much / per' rate phrasing)."""
    words = re.findall(r"[A-Za-z0-9$.%]+", question)
    keep = [w for w in words if w.lower() not in _STOP and len(w) > 1]
    proper = [w for w in keep if w[:1].isupper()]
    core = " ".join(keep) if keep else question
    ents = " ".join(proper) if proper else core
    cand = [
        question.strip(),
        core,
        f"{ents} pay per delivery" if "deliver" in question.lower() else f"{ents} how much",
        f"{core} {_SITE_HINTS[0]}",
    ]
    return _dedup_queries(cand)[: max(1, n)]


def _dedup_queries(qs: list[str]) -> list[str]:
    seen, out = set(), []
    for q in qs:
        q = re.sub(r"\s+", " ", (q or "").strip())
        k = q.lower()
        if q and k not in seen:
            seen.add(k)
            out.append(q)
    return out


# --------------------------------------------------------------------------------------------------
# Grading
# --------------------------------------------------------------------------------------------------
async def _grade_llm(question: str, evidence: str, qi_plan: Any) -> dict:
    try:
        out, _u = await generate_json(
            _GRADE_SYSTEM, f"QUESTION: {question}\n\nEVIDENCE:\n{evidence[:9000]}", max_tokens=160, plan=qi_plan)
        if isinstance(out, dict):
            return {"covered": bool(out.get("covered")),
                    "missing": str(out.get("missing") or "")[:160],
                    "followup_query": str(out.get("followup_query") or "")[:160]}
    except Exception as e:
        logger.warning(f"deep_research grading failed: {e}")
    return {"covered": True, "missing": "", "followup_query": ""}   # fail-open: don't loop forever


def _grade_heuristic(question: str, esrcs: list[dict]) -> bool:
    """Covered (free tier) when some source carries an answer-pattern sentence that shares vocabulary
    with the question — a cheap proxy for 'the number is in there'."""
    qwords = {w.lower() for w in re.findall(r"[A-Za-z]+", question) if w.lower() not in _STOP and len(w) > 2}
    for s in esrcs:
        for sent in re.split(r"(?<=[.!?])\s+", (s.get("answer") or s.get("context") or "")):
            if _ANSWER_RE.search(sent):
                sw = {w.lower() for w in re.findall(r"[A-Za-z]+", sent)}
                if len(qwords & sw) >= 2:
                    return True
    return False


# --------------------------------------------------------------------------------------------------
# Evidence gathering + answers
# --------------------------------------------------------------------------------------------------
async def _build_esrcs(ids: list[str], with_vectors: bool, viewer: Any = None) -> list[dict]:
    """Grounding sources for the answer: node body (label/answer/source) + optional precomputed sentence
    vectors (for the free extractive path). Reuses the exact shape /graph/answer builds.
    `viewer` is REQUIRED-in-practice here because `ids` can include client-supplied scope_ids —
    it enforces node visibility so deep-research can't read another tenant's private nodes (IDOR)."""
    if not ids:
        return []
    bodies = await fetch_nodes_by_ids(ids, viewer=viewer)
    presplit = {}
    if with_vectors:
        try:
            presplit = await sentence_index.get_sentences_bulk(ids)
        except Exception:
            presplit = {}
    out = []
    for i in ids:
        b = bodies.get(i)
        if not b:
            continue
        from retrieval.highlight import strip_para_tags
        out.append({"qa_id": i, "label": b.get("label") or "node",
                    # Tags stripped: this evidence feeds human-facing answers (extractive + LLM).
                    "answer": strip_para_tags(b.get("answer") or b.get("context") or ""),
                    "source_link": b.get("source_url") or "",
                    "sentence_vectors": presplit.get(i) or None})
    return out


def _evidence_block(esrcs: list[dict], per_node: int = 1200, total: int = 16000) -> str:
    out, used = [], 0
    for n, s in enumerate(esrcs, 1):
        body = (s.get("answer") or "")[:per_node]
        src = f' (source: {s["source_link"]})' if s.get("source_link") else ""
        line = f'[{n}] {s.get("label")}{src}\n{body}'
        if used + len(line) > total:
            break
        out.append(line)
        used += len(line)
    return "\n\n".join(out)


def _pattern_answer(question: str, esrcs: list[dict]) -> Optional[dict]:
    """Zero-LLM rescue: the answer-pattern sentence with the most question-word overlap, verbatim."""
    qwords = {w.lower() for w in re.findall(r"[A-Za-z]+", question) if w.lower() not in _STOP and len(w) > 2}
    best, best_score, best_src = None, 0, None
    for s in esrcs:
        for sent in re.split(r"(?<=[.!?])\s+", (s.get("answer") or s.get("context") or "")):
            sent = sent.strip()
            if len(sent) < 20 or not _ANSWER_RE.search(sent):
                continue
            sw = {w.lower() for w in re.findall(r"[A-Za-z]+", sent)}
            score = len(qwords & sw)
            if score > best_score:
                best, best_score, best_src = sent, score, s
    if best and best_score >= 2:
        return {"answer": best, "citations": [{"id": best_src.get("qa_id"), "label": best_src.get("label"),
                                               "source_link": best_src.get("source_link")}], "extractive": True}
    return None


async def _extractive_answer(question: str, esrcs: list[dict]) -> dict:
    """Free-tier answer: verbatim featured sentence(s) via compose_extractive (or a list for list-queries),
    with a number-bearing pattern rescue when the composite lacks a figure. No LLM."""
    try:
        qvec = await embeddings.embed_query(question)
    except Exception:
        qvec = None
    if highlight_mod.is_list_query(question):
        lst = highlight_mod.compose_list(question, esrcs, qvec=qvec)
        if lst:
            return lst
    res = highlight_mod.compose_extractive(question, esrcs, qvec=qvec) or {}
    # If a quantitative question came back without any number, prefer a pattern-matching sentence.
    if not res or not re.search(r"\d", res.get("answer", "")):
        pat = _pattern_answer(question, esrcs)
        if pat:
            return pat
    return res


# --------------------------------------------------------------------------------------------------
# Grow-only helper (used by the workbench "ask the data" deep mode to bring web evidence into the set)
# --------------------------------------------------------------------------------------------------
async def grow_evidence(question: str, viewer: Any, plan: Any = None, *,
                        near: str = "", country: str = "") -> AsyncIterator[dict[str, Any]]:
    """Reformulate the question into targeted sub-queries and multi-pass grow the web — NO grading /
    answer. Yields glass-box events; the final event is {"type":"grown","ids":[...]} with the new node
    ids. `plan` set → LLM reformulation; None → rule-based. Reuses the same grow core as deep_research."""
    question = (question or "").strip()
    mode = "llm" if plan else "extractive"
    tid = getattr(viewer, "tenant_id", None) or ""
    grow_plan = await billing_mod.extraction_plan(tid)
    subq_n = _settings.deep_research_subqueries if mode == "llm" else _settings.deep_research_free_subqueries
    if mode == "llm":
        qi_plan = await billing_mod.query_intent_plan(tid)
        queries = await _llm_subqueries(question, qi_plan, subq_n)
    else:
        queries = _rule_subqueries(question, subq_n)
    if near and near.strip():
        queries = _dedup_queries(queries + [f"{question} {near.strip()}"])
    queries = queries[: subq_n + 1]
    yield {"type": "subqueries", "items": queries}
    seen: set[str] = set()
    grown: list[str] = []
    per_query = _settings.deep_research_grow_results
    for i, sq in enumerate(queries):
        yield {"type": "stage_start", "key": f"searching:{i}", "label": f"Searching: {sq}"}
        try:
            async for ev in web_growth_graph.stream(sq, viewer, grow_plan, max_results=per_query, country=country):
                if ev.get("type") == "searching":
                    yield ev
                elif ev.get("type") == "node" and (ev.get("item") or {}).get("id"):
                    nid = ev["item"]["id"]
                    if nid not in seen:
                        seen.add(nid)
                        grown.append(nid)
                    yield ev
        except Exception as e:
            logger.warning(f"grow_evidence '{sq}' failed: {e}")
        yield {"type": "stage_done", "key": f"searching:{i}"}
    yield {"type": "grown", "ids": grown}


# --------------------------------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------------------------------
async def deep_research(question: str, viewer: Any, plan: Any = None, *, near: str = "",
                        country: str = "",
                        scope_ids: Optional[list[str]] = None,
                        today: str = "", location: str = "") -> AsyncIterator[dict[str, Any]]:
    """Iterative targeted web research. `plan` set → LLM tier; None → zero-LLM extractive tier."""
    question = (question or "").strip()
    mode = "llm" if plan else "extractive"
    yield {"type": "start", "question": question, "mode": mode}
    if len(question) < 4:
        yield {"type": "token", "text": "Ask a specific question to research."}
        yield {"type": "done"}
        return

    tid = getattr(viewer, "tenant_id", None) or ""
    grow_plan = await billing_mod.extraction_plan(tid)           # server-funded grow (all tiers)
    qi_plan = await billing_mod.query_intent_plan(tid)           # server-funded reformulation/grading
    if mode == "llm":
        subq_n, max_rounds = _settings.deep_research_subqueries, _settings.deep_research_max_rounds
    else:
        subq_n, max_rounds = _settings.deep_research_free_subqueries, _settings.deep_research_free_max_rounds

    # 1) reformulate ------------------------------------------------------------------------------
    yield {"type": "stage_start", "key": "planning", "label": "Planning sub-questions"}
    yield {"type": "status", "text": "Planning targeted sub-questions…"}
    queries = await (_llm_subqueries(question, qi_plan, subq_n) if mode == "llm"
                     else asyncio.sleep(0, result=_rule_subqueries(question, subq_n)))
    if near and near.strip():
        queries = _dedup_queries(queries + [f"{question} {near.strip()}"])
    queries = queries[: subq_n + 1]
    yield {"type": "subqueries", "items": queries}
    yield {"type": "stage_done", "key": "planning"}

    seen_ids: set[str] = set(scope_ids or [])
    grown_ids: list[str] = list(scope_ids or [])

    async def _grow(qs: list[str], per_query: int) -> None:
        for i, sq in enumerate(qs):
            yield {"type": "stage_start", "key": f"searching:{i}", "label": f"Searching: {sq}"}
            yield {"type": "growing", "query": sq}
            try:
                async for ev in web_growth_graph.stream(sq, viewer, grow_plan, max_results=per_query, country=country):
                    if ev.get("type") == "searching":
                        yield ev
                    elif ev.get("type") == "node" and (ev.get("item") or {}).get("id"):
                        nid = ev["item"]["id"]
                        if nid not in seen_ids:
                            seen_ids.add(nid)
                            grown_ids.append(nid)
                        yield ev
            except Exception as e:
                logger.warning(f"deep_research grow '{sq}' failed: {e}")
            yield {"type": "stage_done", "key": f"searching:{i}"}

    # 2) multi-pass grow --------------------------------------------------------------------------
    per_query = _settings.deep_research_grow_results
    async for ev in _grow(queries, per_query):
        yield ev

    # 3) grade + (maybe) one/more retry rounds ----------------------------------------------------
    rounds = 1
    while rounds < max_rounds:
        yield {"type": "stage_start", "key": "assessing", "label": "Checking coverage"}
        yield {"type": "status", "text": "Assessing whether the answer was found…"}
        esrcs = await _build_esrcs(grown_ids, with_vectors=(mode == "extractive"), viewer=viewer)
        followup = ""
        if mode == "llm":
            grade = await _grade_llm(question, _evidence_block(esrcs), qi_plan)
            covered, followup = grade["covered"], grade["followup_query"]
        else:
            covered = _grade_heuristic(question, esrcs)
        yield {"type": "stage_done", "key": "assessing"}
        if covered:
            break
        retry_q = _dedup_queries([followup] if followup else _rule_subqueries(question, 2))[:2]
        if not retry_q:
            break
        rounds += 1
        async for ev in _grow(retry_q, per_query):
            yield ev

    # 4) surface grounding nodes (frontends load + highlight these in the graph) -------------------
    esrcs = await _build_esrcs(grown_ids, with_vectors=(mode == "extractive"), viewer=viewer)
    client_items = [{"qa_id": s["qa_id"], "label": s["label"], "source_link": s.get("source_link")}
                    for s in esrcs]
    yield {"type": "sources", "items": client_items}

    # 5) answer -----------------------------------------------------------------------------------
    yield {"type": "stage_start", "key": "answering", "label": "Writing the answer"}
    if not esrcs:
        msg = ("I searched the web across several angles but couldn't retrieve pages that answer that. "
               "Try narrowing or rephrasing the question.")
        yield {"type": "token", "text": msg}
        yield {"type": "stage_done", "key": "answering"}
        yield {"type": "done", "count": 0}
        return

    if mode == "extractive":
        res = await _extractive_answer(question, esrcs)
        if res and res.get("answer"):
            # `answer` (not `token`) — the free search surface renders this verbatim block; no LLM ran.
            yield {"type": "answer", "text": res["answer"], "citations": res.get("citations", []),
                   "extractive": True}
        else:
            yield {"type": "token", "text": ("I searched the web and gathered pages, but couldn't extract a "
                                             "clear sentence that states the answer. The source cards may hold it.")}
        yield {"type": "stage_done", "key": "answering"}
        yield {"type": "done", "count": len(esrcs), "extractive": True}
        return

    # paid: synthesise a cited answer over all gathered evidence
    # Caller date + location header (founder 2026-07-22): same anchoring the featured answer
    # gets — the model needs WHERE and WHEN to resolve relative language; approximate, and it
    # never overrides a place the question names.
    _hdr = ((f"TODAY (user's local date): {today}\n" if today else "")
            + (f"USER LOCATION (IP-derived, approximate — never overrides a place the question "
               f"names explicitly): {location}\n" if location else ""))
    user = f"{_hdr}QUESTION: {question}\n\nEVIDENCE:\n{_evidence_block(esrcs)}"
    total_usage, got = 0, False
    try:
        async for ev in generate_stream(_DR_ANSWER_SYSTEM, [{"role": "user", "content": user}],
                                        max_tokens=1200, plan=plan):
            if ev.get("type") == "token":
                got = True
                yield {"type": "token", "text": ev["text"]}
            elif ev.get("type") == "usage":
                total_usage += int(ev.get("total", 0) or 0)
    except Exception as e:
        logger.warning(f"deep_research synthesis failed: {e}")
    if not got:
        yield {"type": "token", "text": "Could not compose the answer. The source cards hold what was found."}
    yield {"type": "stage_done", "key": "answering"}
    if total_usage and getattr(plan, "meter", False) and getattr(plan, "tenant_id", None):
        try:
            await billing_mod.record_usage(plan.tenant_id, total_usage)
        except Exception:
            pass
    yield {"type": "done", "count": len(esrcs), "usage": total_usage}
