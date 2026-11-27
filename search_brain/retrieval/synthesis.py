"""
Cross-node answer synthesis (answer-highlight step 3 — the PAID / LLM tier).

When a query is genuinely answered by SEVERAL nodes, fuse the top matches into ONE tailored
answer with per-claim attribution, instead of returning a single node's answer. Gated upstream
by billing.resolve_llm_access (active subscription or BYOM key) and metered against the tenant
token pool. Grounded ONLY in the matched answers — no outside knowledge; every claim cites its
source node inline as [n]. The valuable query-time LLM use is this cross-node fusion (it leverages
the graph we already built) — NOT re-chunking a single already-focused paragraph.
"""
from __future__ import annotations

from typing import Any, Optional

from loguru import logger

from clients.llm_provider import generate_json

_SYNTH_SYSTEM = (
    "You are given a user QUESTION and several SOURCE ANSWERS already retrieved from a trusted "
    "knowledge base, each numbered [1], [2], and so on. Write ONE concise, well-structured answer "
    "to the question by combining ONLY the facts in these sources. Rules: (a) use ONLY the source "
    "answers — never add outside knowledge and never invent facts; (b) attribute each claim inline "
    "with its source number(s) like [1] or [2][3]; (c) if the sources conflict, say so and cite "
    "both; (d) do not simply restate one source if several are relevant — integrate them; (e) if "
    "the sources do not actually answer the question, return an empty answer. "
    'Return STRICT JSON: {"answer": "the synthesized answer with inline [n] citations"}.'
)


_DATED_SYSTEM = (
    "You answer a time-sensitive SEARCH QUERY using ONLY the SOURCES provided (already retrieved "
    "from the live web). You are given TODAY's date and the TARGET date/timeframe the user asked "
    "about (relative dates like 'yesterday' are already resolved for you). Each source has a URL — "
    "a date in the URL or text (e.g. .../2026/6/23/...) tells you when that source's events happened, "
    "so USE IT to match sources to the target date. Write ONE direct answer (1-4 sentences) that "
    "actually answers the question (e.g. who won / advanced / the result). Rules: use ONLY the "
    "sources, never invent; lead with the answer, not a disclaimer; prefer sources whose date matches "
    "the target; only say information is unavailable if NONE of the sources are relevant. "
    "CRITICAL for results/scores: a result (winner + score) is only reportable when a SINGLE source "
    "states that pairing together — NEVER attach a score found in one source (or in a different "
    "match's line of the same source) to a matchup mentioned elsewhere, and never infer the winner "
    "from the order teams are listed in a fixture/preview ('A vs B' does not mean A won). If no "
    "source explicitly states the result, say the result is not yet in the sources. "
    'Return STRICT JSON: {"answer": "the dated answer"}.')


# The free read-path "featured snippet": a direct, helpful answer for ANY query. Unlike _SYNTH_SYSTEM
# (strict-grounded, returns empty when the sources don't literally contain the fact), this MAY apply
# well-established general knowledge to INTERPRET/CLASSIFY what the sources describe — so a query like
# "what NOC level is an assistant manager" is answered (role → standard code) even when the retrieved
# sources are job ads that describe the role without naming the code. Still cites sources where they apply.
_ANSWER_SYSTEM = (
    "You are a knowledge search engine answering a user's QUERY. You are given retrieved SOURCES from a "
    "knowledge base, each numbered [1], [2], …. Write ONE direct, helpful answer that actually answers "
    "the query. Rules: (a) LEAD with the answer, never with a disclaimer; (b) ground claims in the "
    "sources and cite them inline like [1] or [2][3] wherever a source supports the claim; (c) you MAY "
    "apply well-established, stable general knowledge to INTERPRET or CLASSIFY what the sources describe "
    "(e.g. map a described role to a standard occupational code/category) — but never invent specific "
    "facts that contradict the sources, and don't fabricate numbers/names you're unsure of; (d) be "
    "concise (1-5 sentences); (e) only if neither the sources nor well-established knowledge can answer, "
    "briefly say what IS known and what's uncertain; (f) when TODAY's date is provided, anchor ALL time "
    "reasoning to it: an event dated on or before TODAY is in the PAST — report its outcome in past "
    "tense as established fact when a source states it, and NEVER claim an event 'has not yet occurred' "
    "or 'is upcoming' unless its date is strictly after TODAY (sources written before the event may use "
    "future tense — TODAY, not the source's tense, decides); (g) NEVER stitch a fact pairing across sources: a "
    "specific pairing (a score with a matchup, a number with an entity, a date with an event) may only "
    "be asserted if a single source states that pairing itself — 'A vs B' in a schedule plus '6-4' "
    "elsewhere does NOT mean A beat B 6-4; when no source states the pairing, say the sources don't "
    "confirm it; (h) when CALLER LOCATION is provided, use it ONLY to resolve place-relative language "
    "('here', 'local', 'nearby'), pick locally-relevant units/currency, and disambiguate — it is "
    "IP-derived and approximate, and it NEVER overrides a place the query names explicitly. "
    'Return STRICT JSON: {"answer": "the answer, with inline [n] citations where sources apply"}.')


async def concise_dated(query: str, sources: list[dict[str, Any]], today: str, plan,
                        target: Optional[str] = None) -> Optional[dict[str, Any]]:
    """FREE (server-funded) date-aware concise answer for time-sensitive queries. Injects today's
    date + the resolved target date + each source's URL (dates often live in the URL) so the model
    can tie sources to 'yesterday/today'. Returns {answer, tokens} or None. Best-effort; never raises."""
    usable = [s for s in sources if (s.get("answer") or "").strip()][:6]
    if not usable:
        return None
    block = "\n\n".join(
        f"[{i + 1}] {(s.get('label') or 'Source').strip()} "
        f"(url: {(s.get('source_link') or s.get('source_url') or 'n/a')}): {s['answer'].strip()[:900]}"
        for i, s in enumerate(usable))
    tgt = f"TARGET DATE/TIMEFRAME: {target}\n" if target else ""
    user = f"TODAY: {today}\n{tgt}QUERY: {query}\n\nSOURCES:\n{block}"
    try:
        obj, usage = await generate_json(_DATED_SYSTEM, user, max_tokens=320, plan=plan)
    except Exception as e:
        logger.warning(f"concise_dated failed: {e}")
        return None
    answer = ((obj or {}).get("answer") or "").strip()
    if not answer:
        return None
    return {"answer": answer, "tokens": (usage or {}).get("total", 0)}


async def synthesize(query: str, sources: list[dict[str, Any]], plan,
                     max_sources: int = 4) -> Optional[dict[str, Any]]:
    """Fuse several matched nodes into one cited answer.

    ``sources`` is the ordered match list, each ``{qa_id,label,answer,source_link,snippet,
    evidence}``. Returns ``{answer, sources, tokens}`` (sources carry their citation number ``n``
    + highlight + provenance for display beneath the fused answer), or ``None`` when there aren't
    at least two usable sources or the model declines (keeps the single-node highlight as-is)."""
    usable = [s for s in sources if (s.get("answer") or "").strip()][:max_sources]
    if len(usable) < 2:
        return None  # one source → the free-tier highlight already covers it; no LLM needed
    block = "\n\n".join(
        f"[{i + 1}] {(s.get('label') or 'Source').strip()}: {s['answer'].strip()}"
        for i, s in enumerate(usable))
    user = f"QUESTION: {query}\n\nSOURCE ANSWERS:\n{block}"
    try:
        obj, usage = await generate_json(_SYNTH_SYSTEM, user, max_tokens=700, plan=plan)
    except Exception as e:
        logger.warning(f"synthesis.generate_json failed: {e}")
        return None
    answer = ((obj or {}).get("answer") or "").strip()
    if not answer:
        return None
    return {
        "answer": answer,
        "sources": [
            {"n": i + 1, "qa_id": s.get("qa_id"), "label": s.get("label"),
             "source_link": s.get("source_link"), "snippet": s.get("snippet"),
             "evidence": s.get("evidence")}
            for i, s in enumerate(usable)
        ],
        "tokens": (usage or {}).get("total", 0),
    }


async def answer_query(query: str, sources: list[dict[str, Any]], plan,
                       max_sources: int = 5, today: Optional[str] = None,
                       target: Optional[str] = None,
                       location: Optional[str] = None) -> Optional[dict[str, Any]]:
    """The free read-path "featured snippet": a direct, helpful answer to ANY query, grounded in +
    citing the retrieved sources, with well-established general knowledge allowed to interpret/classify
    what they describe (Perplexity-style — see _ANSWER_SYSTEM). Works with ≥1 source. `today` is the
    CALLER's local date (IP-resolved) — without it the model has no time anchor and echoes stale
    sources' future tense ("has not yet occurred") for events that already happened; `target` is the
    resolved timeframe the query asks about. Returns {answer, sources, tokens} or None. Best-effort;
    never raises."""
    usable = [s for s in sources if (s.get("answer") or "").strip()][:max_sources]
    if not usable:
        return None
    block = "\n\n".join(
        # 1200 (was 900): grow now appends dated data rows at the END of node bodies (forecast/
        # score/price lines) — a 900-char cut dropped exactly those for longer prose bodies.
        f"[{i + 1}] {(s.get('label') or 'Source').strip()}: {s['answer'].strip()[:1200]}"
        for i, s in enumerate(usable))
    hdr = (f"TODAY (the user's local date): {today}\n" if today else "") + \
          (f"TARGET TIMEFRAME the query asks about: {target}\n" if target else "") + \
          (f"CALLER LOCATION (IP-derived, approximate): {location}\n" if location else "")
    user = f"{hdr}QUERY: {query}\n\nSOURCES:\n{block}"
    try:
        obj, usage = await generate_json(_ANSWER_SYSTEM, user, max_tokens=500, plan=plan)
    except Exception as e:
        logger.warning(f"answer_query failed: {e}")
        return None
    answer = ((obj or {}).get("answer") or "").strip()
    if not answer:
        return None
    return {
        "answer": answer,
        "sources": [
            {"n": i + 1, "qa_id": s.get("qa_id"), "label": s.get("label"),
             "source_link": s.get("source_link")}
            for i, s in enumerate(usable)
        ],
        "tokens": (usage or {}).get("total", 0),
    }
