"""
Hybrid query->question retrieval, permission-filtered.
- Dense: Qdrant cosine over question embeddings (with the visibility Filter).
- Lexical: Postgres full-text over sb_qa_nodes.question (with the visibility SQL clause).
- Fused with RRF (ported from manager/inference_rag_retriever.py).
Confidence uses the dense cosine of the top candidate (RRF scores are tiny and only
order results) — see confidence.py.
"""
from __future__ import annotations

import asyncio
import re
from typing import Any

import asyncpg
from loguru import logger

from config import get_settings
from database import get_knowledge_pool as get_pool  # knowledge tables live in the dedicated brain DB
from clients import embeddings, qdrant_client
from permissions.visibility import qdrant_filter, sql_clause
from retrieval.term_coverage import PG_STOPWORDS
from models import Viewer

settings = get_settings()

# tsquery operators (& | ! ( ) : *) and quotes in a RAW user query would make to_tsquery raise
# "syntax error in tsquery" and silently kill the whole lexical channel (dense still works, so it
# fails quiet). Strip every term to word-characters before the ':*' prefix so any punctuation-bearing
# query ("TJC Mango (TomEJC)", "C&A", "ratio: 3:1") is lexically searchable. Unicode letters kept.
_TS_STRIP = re.compile(r"[^\w]+", re.UNICODE)


def _ts_terms(query: str, max_terms: int = 8) -> list[str]:
    # Stopwords are dropped BEFORE the cap: they'd be inert in the tsquery anyway (the english
    # dictionary erases them), but left in they consume cap slots — a long conversational query
    # kept "for/where/using" and truncated its actual subject ("Claude Code"), so the lexical
    # channels matched on generic vocabulary only (2026-08-05).
    terms = []
    for w in (query or "").split():
        w = _TS_STRIP.sub("", w)
        if len(w) > 2 and w.lower() not in PG_STOPWORDS:
            terms.append(f"{w}:*")
    return terms[:max_terms]


def _ts_or_prefix(query: str, max_terms: int = 8) -> str:
    """Safe OR-of-prefixes to_tsquery string from raw text ('foo:* | bar:*'), or '' if nothing usable."""
    return " | ".join(_ts_terms(query, max_terms))


def _ts_and_prefix(query: str, max_terms: int = 8) -> str:
    """AND-of-prefixes: selective (GIN intersects posting lists → ms) where the OR form can match
    tens of thousands of rows on common terms and force ts_rank over all of them (measured 1.0-1.8s
    per channel). Used FIRST; the OR net stays as the recall fallback."""
    return " & ".join(_ts_terms(query, max_terms))


async def _dense(vec: list[float] | None, viewer: Viewer, k: int) -> list[tuple[str, float]]:
    if not vec:
        return []
    try:
        # over-fetch: paraphrase-variant points share a node, so collapse to unique nodes
        hits = await qdrant_client.search_questions(vec, qdrant_filter(viewer), k * 2)
        best: dict[str, float] = {}
        for point_id, score, payload in hits:
            nid = (payload or {}).get("node_id") or point_id   # variants → their node
            if nid not in best or score > best[nid]:
                best[nid] = score
        return sorted(best.items(), key=lambda x: x[1], reverse=True)[:k]
    except Exception as e:
        logger.error(f"dense search failed: {e}")
        return []


async def _lexical(query: str, viewer: Viewer, k: int) -> list[str]:
    or_query = _ts_or_prefix(query)
    if not or_query:
        return []
    and_query = _ts_and_prefix(query)
    clause, params = sql_clause(viewer, next_param_idx=2)
    sql = f"""
        SELECT qa_id::text,
               ts_rank(question_tsv, to_tsquery('english', $1)) AS rank
        FROM sb_qa_nodes
        WHERE question_tsv @@ to_tsquery('english', $1)
          AND {clause}
        ORDER BY rank DESC
        LIMIT {k}
    """
    pool = await get_pool()
    try:
        # AND-first (Tier-1 latency): intersecting prefix posting lists is milliseconds and gives
        # the highest-precision lexical hits; the OR net only runs when AND under-fills, so the
        # measured 1-1.8s ts_rank-over-everything cost is paid rarely instead of every call.
        async with pool.acquire() as conn:
            rows = await conn.fetch(sql, and_query, *params) if and_query != or_query else []
            if len(rows) < min(k, 10):
                seen = {r["qa_id"] for r in rows}
                more = await conn.fetch(sql, or_query, *params)
                rows = list(rows) + [r for r in more if r["qa_id"] not in seen]
        return [r["qa_id"] for r in rows[:k]]
    except asyncpg.PostgresError as e:
        logger.error(f"lexical search failed: {e}")
        return []


async def _dense_answer(vec: list[float] | None, viewer: Viewer, k: int) -> list[tuple[str, float]]:
    """Answer-content dense channel: nearest ANSWER-SENTENCE points, collapsed to their node (best score
    per node). Lets a single multi-topic page surface for any facet semantically present in its body.
    Over-fetches more than _dense because a node contributes many sentence points."""
    if not vec:
        return []
    try:
        hits = await qdrant_client.search_sentences(vec, qdrant_filter(viewer), k * 4)
        best: dict[str, float] = {}
        for node_id, score, _payload in hits:
            if node_id not in best or score > best[node_id]:
                best[node_id] = score
        return sorted(best.items(), key=lambda x: x[1], reverse=True)[:k]
    except Exception as e:
        logger.error(f"dense-answer search failed: {e}")
        return []


async def _lexical_answer(query: str, viewer: Viewer, k: int) -> list[str]:
    """Answer-content lexical channel: FTS over the ANSWER body (idx_sb_qa_answer_fts), mirroring
    _lexical's question FTS. Catches exact terms (e.g. 'CAC') that live in the body, not the question."""
    or_query = _ts_or_prefix(query)
    if not or_query:
        return []
    and_query = _ts_and_prefix(query)
    clause, params = sql_clause(viewer, next_param_idx=2)
    sql = f"""
        SELECT qa_id::text,
               ts_rank(answer_tsv, to_tsquery('english', $1)) AS rank
        FROM sb_qa_nodes
        WHERE answer_tsv @@ to_tsquery('english', $1)
          AND {clause}
        ORDER BY rank DESC
        LIMIT {k}
    """
    pool = await get_pool()
    try:
        # AND-first (Tier-1 latency): intersecting prefix posting lists is milliseconds and gives
        # the highest-precision lexical hits; the OR net only runs when AND under-fills, so the
        # measured 1-1.8s ts_rank-over-everything cost is paid rarely instead of every call.
        async with pool.acquire() as conn:
            rows = await conn.fetch(sql, and_query, *params) if and_query != or_query else []
            if len(rows) < min(k, 10):
                seen = {r["qa_id"] for r in rows}
                more = await conn.fetch(sql, or_query, *params)
                rows = list(rows) + [r for r in more if r["qa_id"] not in seen]
        return [r["qa_id"] for r in rows[:k]]
    except asyncpg.PostgresError as e:
        logger.error(f"lexical-answer search failed: {e}")
        return []


async def _phrase(query: str, viewer: Viewer, k: int) -> set[str]:
    """Node ids whose question contains the query's significant terms as a CONTIGUOUS phrase
    (phraseto_tsquery — adjacency-aware + stemmed). Precision signal: 'assistant manager' should beat
    'grocery assistant department manager', which has both words but not the phrase. Empty for a
    single-term query (phrase == term, no signal) or when nothing matches (then callers don't tighten)."""
    if len([w for w in query.split() if len(w.strip()) > 1]) < 2:
        return set()
    clause, params = sql_clause(viewer, next_param_idx=2)
    sql = f"""
        SELECT qa_id::text FROM sb_qa_nodes
        WHERE question_tsv @@ phraseto_tsquery('english', $1)
          AND {clause}
        LIMIT {k}
    """
    pool = await get_pool()
    try:
        async with pool.acquire() as conn:
            rows = await conn.fetch(sql, query, *params)
        return {r["qa_id"] for r in rows}
    except asyncpg.PostgresError as e:
        logger.error(f"phrase search failed: {e}")
        return set()


def _rrf_scores(dense: list[tuple[str, float]], lexical: list[str],
                dense_ans: list[tuple[str, float]] | None = None,
                lexical_ans: list[str] | None = None) -> dict[str, float]:
    """Reciprocal-rank fusion across four channels: question-dense + question-FTS (primary), and
    answer-dense + answer-FTS (lower-weighted, so a direct question match still wins but a node also
    surfaces for any facet in its answer body)."""
    k = settings.rrf_k
    scores: dict[str, float] = {}
    for rank, (qa_id, _s) in enumerate(dense, 1):
        scores[qa_id] = scores.get(qa_id, 0.0) + settings.vector_weight / (k + rank)
    for rank, qa_id in enumerate(lexical, 1):
        scores[qa_id] = scores.get(qa_id, 0.0) + settings.keyword_weight / (k + rank)
    for rank, (qa_id, _s) in enumerate(dense_ans or [], 1):
        scores[qa_id] = scores.get(qa_id, 0.0) + settings.answer_vector_weight / (k + rank)
    for rank, qa_id in enumerate(lexical_ans or [], 1):
        scores[qa_id] = scores.get(qa_id, 0.0) + settings.answer_keyword_weight / (k + rank)
    return scores


async def _curation_boosts(qa_ids: list[str], qdf: float = 0.0) -> dict[str, float]:
    """Per-node ranking multiplier: curation (NH4 canonical / endorsements / authority) compounds
    quality UP; freshness decay (MH2) nudges long-unverified nodes DOWN. Returns {qa_id: factor}.
    For a time-sensitive query (qdf high) the freshness decay is STEEPER — fresh nodes rank well
    above stale ones (Query-Deserves-Freshness ranking bias)."""
    if not qa_ids:
        return {}
    pool = await get_pool()
    rows = await pool.fetch(
        "SELECT qa_id::text, authority_tier, canonical, COALESCE(array_length(endorsed_by,1),0) AS endorsed, "
        "EXTRACT(EPOCH FROM (NOW() - COALESCE(last_verified_at, valid_from, NOW()))) / 86400.0 AS days_stale, "
        "EXTRACT(EPOCH FROM (NOW() - COALESCE(valid_from, NOW()))) / 86400.0 AS days_old "
        "FROM sb_qa_nodes WHERE qa_id = ANY($1::uuid[])", qa_ids)
    # CORPUS-SPIKE freshness (Google-style implicit QDF): an EVENT-language query ("what happened
    # to X", "X's downfall") carries qdf 0.55 — below the explicit time-sensitive tier. Promote it
    # to the steep decay only when the corpus ITSELF shows the topic is hot: a meaningful share of
    # these candidates was ingested in the last 14 days (a news topic pulls fresh grows; a settled
    # historical topic doesn't). Zero extra queries — computed from the rows already fetched — and
    # sector-agnostic: the signal is our own ingest behavior, never a topic list.
    if 0.5 <= qdf < 0.6 and len(rows) >= 4:
        recent = sum(1 for r in rows if float(r["days_old"] or 1e9) <= 14.0)
        if recent >= max(3, len(rows) // 4):
            qdf = 0.6
    # qdf>0 → short full-weight window + sharper falloff to a lower floor (recency dominates).
    full_days, span, floor = (2.0, 58.0, 0.4) if qdf >= 0.6 else (30.0, 335.0, 0.7)
    drop = 1.0 - floor
    out: dict[str, float] = {}
    for r in rows:
        curation = (1.0
                    + (0.5 if r["canonical"] else 0.0)
                    + 0.08 * min(int(r["endorsed"] or 0), 5)
                    + 0.10 * max(0, int(r["authority_tier"] or 2) - 2))
        days = float(r["days_stale"] or 0.0)
        freshness = 1.0 if days <= full_days else max(floor, 1.0 - (days - full_days) / span * drop)
        out[r["qa_id"]] = curation * freshness
    return out


async def _para_pick_representative(ordered: list[str], para_src: dict[str, str], query: str) -> list[str]:
    """Within each source's sibling paras, put the para that LITERALLY covers the most of the query's
    own terms first — embeddings underweight numbers/specifics, so pure-cosine picks the wrong sibling
    ("Telus business $125,000" repped by the exec-quote para at cos 0.539 while the para that actually
    says "$125,000 in funding" sat at 0.501). Coverage is counted over the para's OWN text (answer_tsv,
    stored column — zero compute), never its question/embed key, which folds page context and would let
    every sibling vouch for itself. Stable permutation: siblings swap only among their own slots, ties
    keep rank order, non-para results never move. Fail-open to the original order."""
    sids = [s for s in {v for v in para_src.values()}
            if sum(1 for x in para_src.values() if x == s) >= 2]
    if not sids or not (query or "").strip():
        return ordered
    from retrieval import term_coverage
    terms = term_coverage.informative_terms(query)
    if len(terms) < 2:
        return ordered
    ids = [i for i in ordered if para_src.get(i) in sids]
    if len(ids) < 2:
        return ordered
    try:
        pool = await get_pool()
        rows = await pool.fetch(
            """SELECT qa_id::text AS id,
                      (SELECT count(*) FROM unnest($2::text[]) AS t(term)
                       WHERE numnode(to_tsquery('english', t.term || ':*')) > 0
                         AND answer_tsv @@ to_tsquery('english', t.term || ':*'))::int AS cov
               FROM sb_qa_nodes WHERE qa_id = ANY($1::uuid[])""", ids, terms)
    except Exception as e:
        logger.warning(f"para representative coverage failed (keeping order): {e}")
        return ordered
    cov = {r["id"]: int(r["cov"] or 0) for r in rows}
    out = list(ordered)
    pos = {qid: i for i, qid in enumerate(out)}
    for sid in sids:
        sib = [qid for qid in out if para_src.get(qid) == sid]
        if len(sib) < 2 or len({cov.get(q, 0) for q in sib}) <= 1:
            continue                                     # all equal → rank order already right
        slots = sorted(pos[q] for q in sib)
        best = sorted(sib, key=lambda q: (-cov.get(q, 0), pos[q]))   # coverage first, rank breaks ties
        for slot, qid in zip(slots, best):
            out[slot] = qid
        pos = {qid: i for i, qid in enumerate(out)}
    return out


async def _para_collapse(ordered: list[str], top_k: int, query: str = "") -> tuple[list[str], dict[str, int]]:
    """Page Partitioning flood cap (Phase 4): at most `tiling.max_per_source_results` PARA nodes
    per source in the final ranking; suppressed paras' slots backfill with the next-ranked
    candidates. Non-para nodes are untouched, so behavior is identical while no paras exist.
    SECURITY (charter): the 'N more from this page' counts are derived ONLY from the candidate
    list that already passed the viewer's permission filter in every channel — never from a raw
    per-source count — so the numbers can't leak the existence of another scope's paras on the
    same URL. Fail-open to the uncollapsed ranking on any error (collapse is UX, not authz)."""
    if not ordered:
        return ordered[:top_k], {}
    try:
        import tiling_ingest
        conf = await tiling_ingest.cfg_cached()
        cap = int(conf.get("max_per_source_results", 2))
    except Exception:
        conf, cap = {}, 2
    # Hot path (0.15-0.4s budget): while tiling is DARK no para nodes exist, so skip the probe
    # entirely — restores the pre-feature "zero per-query node-table lookups" invariant. Once a
    # backfill has run, paras exist independent of the flag, so also probe when disabled-but-tiled
    # is not a concern here (backfill only runs when an admin enables + starts it).
    if cap <= 0 or not conf.get("enabled"):
        return ordered[:top_k], {}
    probe = ordered[: max(top_k * 3, 60)]
    try:
        pool = await get_pool()
        rows = await pool.fetch(
            "SELECT qa_id::text AS id, source_id::text AS sid, node_kind FROM sb_qa_nodes "
            "WHERE qa_id = ANY($1::uuid[]) AND source_id IS NOT NULL",
            probe)
    except Exception as e:
        logger.warning(f"para collapse lookup failed (serving uncollapsed): {e}")
        return ordered[:top_k], {}
    para_src = {r["id"]: r["sid"] for r in rows if r["node_kind"] == "para"}
    if not para_src:
        return ordered[:top_k], {}
    # Representative pick: among a page's sibling paras, the one literally covering the query's own
    # terms leads (embeddings miss numbers/specifics) — the walk below then keeps it per source.
    try:
        ordered = await _para_pick_representative(ordered, para_src, query)
    except Exception:
        pass
    # Sources of NON-para results (legacy 'node' blob / promoted 'page' anchor) — used to suppress
    # a blob whose own paragraphs are already in the ranking (the para REPLACES the 10k blob; the
    # blob/anchor stays in the DB + graph, just not shown as a redundant second result).
    blob_src = {r["id"]: r["sid"] for r in rows if r["node_kind"] in ("node", "page")}
    out: list[str] = []
    kept_first: dict[str, str] = {}     # source -> first SHOWN para (owns the "N more" count)
    more: dict[str, int] = {}
    per_src: dict[str, int] = {}
    shown_para_src: set[str] = set()     # sources with a para ALREADY appended above this point
    for qid in ordered:
        sid = para_src.get(qid)
        if sid is None:                 # non-para result
            bsid = blob_src.get(qid)
            # Suppress a redundant blob ONLY when a paragraph of its source was already SHOWN above
            # it (para outranked the blob → para replaces it). If the blob outranks all its paras we
            # KEEP it — else a page whose paras all rank below top_k would vanish from results (the
            # blob dropped, its paras never reaching the shown window). Verified regression.
            if bsid is not None and bsid in shown_para_src:
                continue
            if len(out) < top_k:
                out.append(qid)
            continue
        n = per_src.get(sid, 0)
        if n < cap and len(out) < top_k:
            per_src[sid] = n + 1
            kept_first.setdefault(sid, qid)
            shown_para_src.add(sid)      # mark shown ONLY when actually appended
            out.append(qid)
        elif n >= cap:                   # over the per-source cap → count as "N more" (if shown)
            k = kept_first.get(sid)
            if k:
                more[k] = more.get(k, 0) + 1
    shown = set(out)
    return out, {k: v for k, v in more.items() if k in shown}


async def search(query: str, viewer: Viewer, top_k: int, qdf: float = 0.0) -> dict[str, Any]:
    """Return {ranked: [qa_id...], dense: {qa_id: cosine}, lexical: [qa_id...], qvec: [...]}
    (permission-filtered). `lexical` is the set of nodes whose question literally
    contains the query terms — callers use it to label exact vs semantic matches.
    `qvec` is the query embedding (reused by the read-path highlighter — avoids a
    redundant embed; None if embedding failed). Ranking applies curation boosts
    (canonical/endorsed/authority — NH4)."""
    fetch_k = max(settings.fetch_k, top_k * 3)
    # The three LEXICAL channels don't need the query VECTOR — only the raw text — so they start
    # NOW and run while the embedding provider is still answering. The search then pays
    # max(embed, lexical SQL) instead of embed + lexical SQL; on a novel query (no embed cache
    # hit) that is a few hundred ms off the head of every search, warm and cold alike.
    lex_t = asyncio.create_task(_lexical(query, viewer, fetch_k))
    phrase_t = asyncio.create_task(_phrase(query, viewer, fetch_k))
    lex_ans_t = asyncio.create_task(_lexical_answer(query, viewer, fetch_k))
    # Embed the query once; both dense retrieval and the answer highlighter reuse it.
    try:
        qvec = await embeddings.embed_query(query)
    except Exception as e:
        logger.error(f"query embed failed: {e}")
        qvec = None
    dense, lexical, phrase, dense_ans, lexical_ans = await asyncio.gather(
        _dense(qvec, viewer, fetch_k),
        lex_t,
        phrase_t,
        _dense_answer(qvec, viewer, fetch_k),
        lex_ans_t,
    )
    scores = _rrf_scores(dense, lexical, dense_ans, lexical_ans)
    boosts = await _curation_boosts(list(scores.keys()), qdf=qdf)
    for qa_id in scores:
        scores[qa_id] *= boosts.get(qa_id, 1.0)
    ranked_all = sorted(scores, key=lambda q: scores[q], reverse=True)
    ranked, more_from_source = await _para_collapse(ranked_all, top_k, query=query)
    # Confidence reads `dense` (top match's cosine). Merge both semantic channels, MAX per node, so a
    # node found via its answer body still carries a real cosine (else it'd look like a 0-confidence miss).
    dmap = dict(dense)
    for nid, sc in dense_ans:
        if sc > dmap.get(nid, 0.0):
            dmap[nid] = sc
    # `phrase` = candidates that contain the query as a contiguous phrase (precision signal for callers).
    # `more_from_source` (Phase 4): {kept_para_qa_id: n_suppressed_siblings} — viewer-scoped by
    # construction (counts come from the permission-filtered candidate list, see _para_collapse).
    return {"ranked": ranked, "dense": dmap, "lexical": lexical, "phrase": phrase, "qvec": qvec,
            "more_from_source": more_from_source}
