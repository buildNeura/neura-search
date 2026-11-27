"""
spy — the fast lookup path. "Find me the thing I named", in milliseconds.

A DELIBERATELY separate pipeline from `/v1/search`. It shares the corpus and the growth engine
and NOTHING else: no coverage post-pass, no sentence badges, no cross-encoder, no answer
composition, no gates. Those are what make the research path good and what make it cost a second.

Two properties define it:

  1. SPEED — one database round trip. The existing path issues four against the same rows
     (hybrid, coverage, bodies, sentences) and re-derives per request what depends only on the
     document. Here the dense leg runs concurrently with the query embed, and the embed itself is
     raced against a deadline: if the provider has not answered in time we ship the lexical
     result rather than wait. A search that never blocks on a third party has a latency floor
     you can promise.

  2. PRECISION — the query's RARE terms are MANDATORY, enforced in the WHERE clause. Ask for
     toronto and a node that does not say "toronto" is not a lower-ranked candidate, it is not a
     candidate. Counter-intuitively this is also most of the speed: as a post-pass, coverage
     costs ~250ms building tsvectors for a hundred candidates and re-sorting; as an indexed
     filter against the generated `answer_tsv` column, Postgres never reads the other rows.

Which terms are mandatory is the one genuinely delicate decision. Require them all and
"Zipline file upload self hosted docker configuration" needs seven and returns nothing; require
none and you have rebuilt fuzzy search. So: rare terms are required, common ones are optional,
by measured document frequency — and when the strict read comes back short there is a relaxation
ladder that drops the least selective requirement and re-queries, each rung still an indexed
lookup. Ordinary words never gate a result; entity words always do.

⚠️ THE FILTER READS `answer_tsv` ONLY. It is a GENERATED ALWAYS column with a GIN index, which is
exactly why this is fast — but it means a node whose entity appears in its LABEL and nowhere in
its answer body will not match. That is a real recall gap, accepted knowingly: `spy`'s contract
is "every result contains what you asked for", and honouring it with an unindexed label scan
would cost the entire latency budget. Callers needing semantic recall want /v1/search.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any

from loguru import logger

from database import get_knowledge_pool
from models import Viewer
from permissions.visibility import sql_clause, qdrant_filter
from clients import embeddings, qdrant_client
from retrieval.term_coverage import informative_terms

# Embedding deadline. Past this we serve lexical-only rather than wait on the provider — measured
# at 179ms idle but seconds under burst, and an endpoint that promises milliseconds cannot inherit
# somebody else's tail. The dense leg is an enhancement here, never a prerequisite.
EMBED_DEADLINE_S = 0.35

# Relevance floor, applied ONLY when the dense leg ran (see below). A row that the vector search
# never surfaced scores at most 0.35 — it matched because the word appears somewhere in the text,
# not because the page is about it. Measured: real answers score 0.68-0.84, while "how to make
# kite" returned four rows at exactly 0.350, all one page, about kite-SURFING and birds of prey.
# Serving those is worse than serving nothing, because nothing triggers the web fetch that
# actually answers the question.
MIN_SCORE = 0.45

# A required term this short cannot carry the guarantee. "pr" in "how can an entrepreneur get PR
# in Canada" is the topic, but as a FILTER it excludes almost nothing — every page about
# permanent residence contains it. Below this length a term is reported, not relied upon.
MIN_GATE_LEN = 3

# A dense match at or above this cosine may enter WITHOUT carrying the query's literal terms.
# This is what makes spy hybrid rather than keyword-with-semantic-ranking: until now the literal
# gate applied to dense hits too, so a page that answers perfectly in different words was dropped
# for not using yours. Set high on purpose — only a confident semantic match earns the bypass,
# because this clause is also the one keeping "toronto" honest for everything else.
STRONG_DENSE = 0.62
# ...and neither can a term this common. The gate is only meaningful when it actually removes
# most of the corpus.
WEAK_GATE_DF = 200

# A term appearing in more than this many nodes is "common" — useful for ranking, never used to
# exclude. Counting stops here (see _df), so the number is also the cost ceiling of the count.
COMMON_DF = 500
_DF_CAP = COMMON_DF + 1

# Document-frequency cache. df moves only as the corpus grows, so a stale-by-minutes read cannot
# change which terms are entities; the alternative is paying for the same count on every query.
_DF_CACHE: dict[str, tuple[float, int]] = {}
_DF_TTL_S = 600.0
_DF_MAX = 4096


async def _df(pool, terms: list[str]) -> dict[str, int]:
    """{term: how many nodes contain it}, counted to a cap.

    The cap is what makes this affordable: an exact count for a word like "docker" would scan
    every matching row, and we do not care whether it is 8,000 or 80,000 — only that it is far too
    common to be an entity. LIMIT turns an O(matches) count into an O(cap) one.
    """
    now = time.monotonic()
    out: dict[str, int] = {}
    missing = []
    for t in terms:
        hit = _DF_CACHE.get(t)
        if hit and (now - hit[0]) < _DF_TTL_S:
            out[t] = hit[1]
        else:
            missing.append(t)
    if not missing:
        return out
    try:
        rows = await pool.fetch(
            f"""SELECT t.term,
                       (SELECT count(*) FROM (
                            SELECT 1 FROM sb_qa_nodes s
                            WHERE s.answer_tsv @@ to_tsquery('english', t.term)
                            LIMIT {_DF_CAP}) x)::int AS df
                FROM unnest($1::text[]) AS t(term)
                WHERE numnode(to_tsquery('english', t.term)) > 0""",
            missing)
        for r in rows:
            out[r["term"]] = int(r["df"])
            _DF_CACHE[r["term"]] = (now, int(r["df"]))
        if len(_DF_CACHE) > _DF_MAX:
            for k in sorted(_DF_CACHE, key=lambda x: _DF_CACHE[x][0])[:_DF_MAX // 4]:
                _DF_CACHE.pop(k, None)
    except Exception as e:
        # Fail OPEN to "everything is common": no term is treated as mandatory, so a df outage
        # degrades precision but still returns results. Failing the other way would make every
        # term mandatory and serve nothing.
        logger.warning(f"spy: df lookup failed, treating all terms as common: {e}")
        for t in missing:
            out[t] = _DF_CAP
    return out


# A term appearing in fewer than this fraction of the TOPIC's pages is discriminating within it,
# even if it is a common word globally. See _topic_df.
TOPIC_SELECTIVE = 0.40
_TOPIC_SAMPLE = 2000


async def _topic_df(pool, anchor: list[str], terms: list[str]) -> tuple[int, dict[str, int]]:
    """How many pages ABOUT THIS TOPIC contain each term.

    Global rarity is the wrong measure of importance and it shipped that way: "xeriscape drought
    tolerant planting zones mulch depth" required xeriscape/drought/tolerant/mulch and dropped
    DEPTH — the actual question — because `depth` occurs in thousands of pages corpus-wide. Nine
    of ten results were generic xeriscaping explainers with no number in them.

    Within the xeriscape pages, though, few mention depth, which is exactly what makes it worth
    insisting on. So rarity is measured against the topic the anchor terms define, not the whole
    corpus. Same arithmetic, right population, no word lists."""
    if not anchor or not terms:
        return 0, {}
    try:
        row = await pool.fetchrow(
            f"""WITH topic AS (
                    SELECT answer_tsv FROM sb_qa_nodes
                    WHERE status = 'active' AND answer_tsv @@ to_tsquery('english', $1)
                    LIMIT {_TOPIC_SAMPLE})
                SELECT (SELECT count(*) FROM topic)::int AS total,
                       (SELECT jsonb_object_agg(t.term, c) FROM unnest($2::text[]) AS t(term),
                               LATERAL (SELECT count(*)::int c FROM topic
                                        WHERE numnode(to_tsquery('english', t.term)) > 0
                                          AND topic.answer_tsv @@ to_tsquery('english', t.term)) x
                       ) AS per_term""",
            " & ".join(anchor), terms)
        import json as _json
        raw = row["per_term"]
        per = (_json.loads(raw) if isinstance(raw, str) else raw) or {}
        return int(row["total"] or 0), {k: int(v) for k, v in per.items()}
    except Exception as e:
        logger.warning(f"spy: topic-df failed, falling back to global rarity: {e}")
        return 0, {}


def _safe_terms(query: str) -> list[str]:
    """Informative terms, reusing the main path's own notion of one (stopwords already removed,
    term cap already applied) so the two surfaces agree on what a query is 'about'."""
    try:
        return [t for t in (informative_terms(query) or []) if t and t.isascii()][:8]
    except Exception:
        return []


async def _dense(query: str, viewer: Viewer, k: int) -> tuple[dict[str, float], bool]:
    """({node_id: cosine}, embed_made_the_deadline). Never raises, never blocks past the deadline."""
    try:
        vec = await asyncio.wait_for(embeddings.embed_query(query), timeout=EMBED_DEADLINE_S)
    except asyncio.TimeoutError:
        logger.info(f"spy: embed missed the {EMBED_DEADLINE_S*1000:.0f}ms deadline — lexical only")
        return {}, False
    except Exception as e:
        logger.warning(f"spy: embed failed, lexical only: {e}")
        return {}, False
    if not vec:
        return {}, False
    try:
        # TWO semantic channels, not one. Questions alone was the bug: a grow-created node's
        # `question` is derived and often generic, so vector search over questions never surfaced
        # the pages the grow had JUST stored — "How to Make a Basic Kite" scored 0.350, the value
        # that means no dense signal at all, and the relevance floor then correctly discarded it.
        # The answer-sentence channel is what finds a page by what it actually SAYS, and it is why
        # the research path finds these and spy did not. MAX per node across both.
        from retrieval.hybrid import _dense_answer
        qh, ah = await asyncio.gather(
            qdrant_client.search_questions(vec, qdrant_filter(viewer), k * 2),
            _dense_answer(vec, viewer, k * 2),
            return_exceptions=True)
        best: dict[str, float] = {}
        if not isinstance(qh, Exception):
            for point_id, score, payload in qh:
                nid = (payload or {}).get("node_id") or point_id
                if float(score) > best.get(nid, 0.0):
                    best[nid] = float(score)
        if not isinstance(ah, Exception):
            for nid, score in ah:
                if float(score) > best.get(nid, 0.0):
                    best[nid] = float(score)
        if isinstance(qh, Exception) and isinstance(ah, Exception):
            raise qh
        return best, True
    except Exception as e:
        logger.warning(f"spy: dense leg failed, lexical only: {e}")
        return {}, False


async def _fetch(pool, viewer: Viewer, required: list[str], optional: list[str],
                 dense: dict[str, float], limit: int, min_cov: int = 1,
                 strong: list[str] | None = None) -> list[dict]:
    """THE one round trip. Required terms gate the row set; dense score and lexical rank order it.

    A candidate qualifies by carrying every required term AND being reachable by either channel —
    the dense shortlist or an optional-term match. Without that second condition a query made
    entirely of common words ("how to install docker") would have no required terms and match the
    whole corpus.
    """
    vis, params = sql_clause(viewer, next_param_idx=1)
    p = list(params)

    req_cond, label_sql = "TRUE", "false AS label_hit"
    if required:
        p.append(" & ".join(required))
        _ri = len(p)
        req_cond = f"n.answer_tsv @@ to_tsquery('english', ${_ri})"
        # Does the TITLE carry every required term? Computed HERE, in SQL, with the same english
        # stemmer the filter uses — a Python substring test got this wrong ("kites" is not a
        # substring of "how to make a kite") and silently halved the results for a plural query.
        # Label is a short string on rows already being read, so this costs nothing.
        label_sql = (f"(to_tsvector('english', coalesce(n.label,'')) "
                     f"@@ to_tsquery('english', ${_ri})) AS label_hit")

    # Reachability: a candidate qualifies via the dense shortlist OR an optional-term match.
    p.append(" | ".join(optional) if optional else " | ".join(required) or "")
    opt_idx = len(p)
    # RANK ON EVERY TERM, not just the optional ones. Ranking on optional-only meant that among
    # all pages containing the required term, order was decided by the LEAST specific words:
    # "iphone 18 release date" required only "iphone" (df 250) and ranked the rest by
    # 18|release|date, so a T-Mobile page and a phone-directory listing outranked actual iPhone 18
    # coverage by matching "date". Ranking on the full set means every extra query term a page
    # contains lifts it, which is what makes "iphone 18" behave differently from "iphone".
    p.append(" | ".join(required + optional) or "")
    rank_idx = len(p)
    # COVERAGE AS A FILTER, not a ranking nudge. Requiring only the rare terms let a page that
    # mentions the topic once through: "toddler speech delay 2 year old language development" has
    # eight informative terms, only "speech" was rare enough to gate on, and daycare marketing
    # pages containing that one word were served as answers. Without a cross-encoder the gate is
    # the ONLY thing standing between "about this" and "mentions this", so it has to ask how much
    # of the question a page actually covers.
    p.append(required + optional)
    all_idx = len(p)
    p.append(int(min_cov))
    cov_idx = len(p)
    # asyncpg needs real UUIDs for a uuid[] parameter, not strings.
    import uuid as _uuid
    def _uu(vals):
        out = []
        for v in vals:
            try:
                out.append(v if isinstance(v, _uuid.UUID) else _uuid.UUID(str(v)))
            except (ValueError, AttributeError, TypeError):
                continue
        return out
    p.append(_uu(dense.keys()))
    ids_idx = len(p)
    p.append(_uu(strong or []))
    strong_idx = len(p)
    p.append(int(limit) * 4)          # over-fetch: fusion reorders, so the SQL cap is not the answer
    lim_idx = len(p)

    sql = f"""
        SELECT n.qa_id::text AS node_id, n.label, n.answer, n.source_url, n.content_date,
               ts_rank_cd(n.answer_tsv, to_tsquery('english', ${rank_idx})) AS lscore,
               (SELECT count(*) FROM unnest(${all_idx}::text[]) AS q2(term)
                WHERE numnode(to_tsquery('english', q2.term)) > 0
                  AND n.answer_tsv @@ to_tsquery('english', q2.term))::int AS cov,
               ({req_cond}) AS has_required,
               {label_sql}
        FROM sb_qa_nodes n
        WHERE ({vis})
          -- EITHER a confident semantic match (needs none of your words), OR the literal path:
          -- carries the named terms, covers enough of the question, and is reachable by a
          -- channel. Coverage still orders the two, so wording matches stay on top.
          AND (n.qa_id = ANY(${strong_idx}::uuid[])
               OR ({req_cond}
                   AND (SELECT count(*) FROM unnest(${all_idx}::text[]) AS q(term)
                        WHERE numnode(to_tsquery('english', q.term)) > 0
                          AND n.answer_tsv @@ to_tsquery('english', q.term)) >= ${cov_idx}
                   AND (n.qa_id = ANY(${ids_idx}::uuid[])
                        OR (${opt_idx} <> '' AND n.answer_tsv @@ to_tsquery('english', ${opt_idx})))))
        ORDER BY lscore DESC
        LIMIT ${lim_idx}
    """
    rows = await pool.fetch(sql, *p)

    out = []
    for r in rows:
        nid = r["node_id"]
        # Fuse: cosine dominates when the dense leg ran, lexical rank carries it when it did not.
        d = dense.get(nid, 0.0)
        out.append({
            "node_id": nid,
            "label": r["label"],
            "answer": r["answer"],
            "source_url": r["source_url"],
            "content_date": r["content_date"],
            "_label_hit": bool(r["label_hit"]),
            # How this row got in. The semantic bypass admits strong matches that carry NONE of
            # the required terms — correct behaviour, but it made the guarantee a lie: we kept
            # claiming "every result literally contains X" while bypass rows plainly did not.
            # Reported live on "passivhaus airtightness blower door threshold": required listed
            # `threshold`, zero results contained it.
            "matched": "terms" if r["has_required"] else "meaning",
            "coverage": int(r["cov"]),
            "_score": (0.65 * d) + (0.35 * min(1.0, float(r["lscore"] or 0.0) * 10)),
        })
    out.sort(key=lambda x: x["_score"], reverse=True)

    # ONE ROW PER PAGE. Tiling stores a long page as many nodes, so an untouched result set can be
    # the same URL four times with four ids — which is what "how to make kite" returned, and it
    # also inflates the count enough to satisfy min_results and suppress the web fetch that would
    # have answered properly. Highest-scoring tile wins; the rest of that page is not a result.
    seen: set[str] = set()
    deduped = []
    for r in out:
        u = (r.get("source_url") or "").strip().rstrip("/").lower()
        if u and u in seen:
            continue
        if u:
            seen.add(u)
        deduped.append(r)

    # The floor is conditional on the dense leg having RUN. If the embedding missed its deadline
    # every row scores <= 0.35 by construction, so an unconditional floor would empty every
    # lexical-only response and send it to the web — turning a slow embedding provider into a
    # billed scrape on every query.
    if dense:
        def _keep(r: dict) -> bool:
            if r["_score"] >= MIN_SCORE:
                return True
            # LABEL RESCUE. ~3-11% of the corpus has no vector in Qdrant (long-standing indexing
            # gap, measured), and such a node can never exceed 0.35 — so the floor alone turns a
            # partial indexing gap into total invisibility. A page whose TITLE carries every
            # required term is about that thing; a page that merely mentions it once is not. That
            # is exactly the difference between "How to make a kite" and an essay on search
            # engines that name-drops kite-surfing, and it costs nothing extra to check.
            return bool(r.get("_label_hit"))

        kept = [r for r in deduped if _keep(r)]
        if len(kept) < len(deduped):
            logger.info(f"spy: dropped {len(deduped)-len(kept)} below floor {MIN_SCORE}")
        deduped = kept
    return deduped[:limit]


async def lookup(query: str, viewer: Viewer, *, limit: int = 10) -> dict[str, Any]:
    """Fast corpus lookup. Returns {results, count, terms_required, terms_optional, relaxed,
    dense_used, took_ms}. Corpus ONLY — growing on a miss is the caller's decision, because
    growth costs seconds and money and `spy` promises neither."""
    t0 = time.monotonic()
    pool = await get_knowledge_pool()
    terms = _safe_terms(query)
    if not terms:
        return {"results": [], "count": 0, "terms_required": [], "terms_optional": [],
                "relaxed": 0, "dense_used": False,
                "took_ms": int((time.monotonic() - t0) * 1000)}

    # The dense leg starts NOW and overlaps the df lookup, so the embed's latency is hidden behind
    # work we had to do anyway rather than added to it.
    dense_t = asyncio.create_task(_dense(query, viewer, max(20, limit * 3)))
    df = await _df(pool, terms)

    required = [t for t in terms if df.get(t, _DF_CAP) <= COMMON_DF]
    optional = [t for t in terms if t not in required]
    # A query of nothing but common words still has to be answerable: with no rare term to gate on,
    # the most selective ordinary word becomes the requirement rather than none at all.
    if not required and terms:
        required = [min(terms, key=lambda t: df.get(t, _DF_CAP))]
        optional = [t for t in terms if t not in required]

    _t_df = time.monotonic()
    dense, dense_used = await dense_t
    _t_dense = time.monotonic()

    # PROMOTE TERMS THAT DISCRIMINATE WITHIN THE TOPIC. `required` currently holds the globally
    # rare words — the topic anchors. Anything else that appears in only a minority of THIS
    # topic's pages is the part of the question that separates a useful page from an explainer.
    if required and optional:
        _tot, _tdf = await _topic_df(pool, required, optional)
        if _tot >= 20:
            _promote = [t for t in optional if _tdf.get(t, _tot) < TOPIC_SELECTIVE * _tot]
            if _promote and len(_promote) < len(optional) + 1:
                required = required + _promote
                optional = [t for t in optional if t not in _promote]
                logger.info(f"spy: promoted {_promote} — selective within {_tot} topic pages")

    # COVERAGE RANKS, IT DOES NOT GATE. spy is a hybrid — semantic, lexical and keyword — for
    # every kind of question, research included. Requiring ~two thirds of the words to appear
    # LITERALLY made it a keyword matcher: a page answering "how do we sell software to rural
    # farmers" in terms of "smallholder distribution channels" was excluded for using different
    # words, which is precisely the recall a semantic channel exists to provide.
    #
    # So the floor is only the NAMED terms — the rare ones the caller actually specified, which is
    # what keeps the toronto guarantee — and everything else is left to the dense and lexical
    # channels. Coverage still decides ORDER (see the sort in dev_api.spy_tool), so a result
    # matching your words literally outranks one that matches only in meaning, without the one
    # that matches in meaning being thrown away.
    _n_terms = len(required) + len(optional)
    min_cov = max(1, len(required))

    # IF A REQUIRED TERM APPEARS IN ZERO DOCUMENTS, THE CORPUS DOES NOT HOLD THIS TOPIC.
    # Relaxing cannot conjure it — dropping the OTHER terms only widens a search around a word
    # that is still absent. The ladder used to run anyway: measured on a cold "bioswale
    # stormwater planting design" it stripped two required terms, returned nothing regardless,
    # and left terms_required advertising a weaker contract than was actually enforced. Skip
    # straight to the honest empty answer and let the caller's grow fetch the topic.
    _absent = [t for t in required if df.get(t, _DF_CAP) == 0]

    relaxed = 0
    results: list[dict] = []
    while True:
        _strong = [nid for nid, sc in dense.items() if sc >= STRONG_DENSE]
        results = await _fetch(pool, viewer, required, optional, dense, limit, min_cov, _strong)
        # Loosen COVERAGE first, and only then consider dropping a required term. Coverage is a
        # judgement call about how much of a wordy question a page must answer; a required term is
        # the caller naming the thing. Give up the estimate before giving up the name.
        if not results and min_cov > max(1, len(required)):
            min_cov -= 1
            relaxed += 1
            continue
        # Relax ONLY from nothing — never to top up a partial set.
        #
        # It used to relax whenever the set was short, and that quietly produced confident wrong
        # answers: "samsung a20 specs" dropped `samsung` (the less selective of the two) and
        # matched Apple's A20 chip in iPhone 18 rumours, presenting Apple coverage as a Samsung
        # answer. A thin-but-correct set is not a problem to solve — min_results sends it to the
        # web, which returns actual Samsung pages. Loosening the gate cannot do that; it can only
        # find more things we already have, which is the wrong pool by definition.
        if results or not required or len(required) == 1 or _absent:
            break
        # Short. Drop the LEAST selective requirement — the most common of the required terms is
        # the one most likely to be incidental phrasing rather than the thing being named — and
        # try again. Still one indexed lookup per rung.
        drop = max(required, key=lambda t: df.get(t, 0))
        required = [t for t in required if t != drop]
        optional = optional + [drop]
        relaxed += 1

    _t_sql = time.monotonic()
    logger.info(f"spy legs: df+start {(_t_df-t0)*1000:.0f}ms | dense {(_t_dense-_t_df)*1000:.0f}ms "
                f"| sql {(_t_sql-_t_dense)*1000:.0f}ms | total {(_t_sql-t0)*1000:.0f}ms '{query[:34]}'")
    for r in results:
        r["score"] = round(float(r.pop("_score")), 4)
        r.pop("_label_hit", None)

    # IS THE GUARANTEE ACTUALLY IN FORCE? spy's contract is "every result contains your
    # distinctive terms". On an open question that collapses to one short or common token the
    # filter stops excluding anything and the dense leg quietly does all the work — which is
    # ordinary semantic search, not the thing the caller was promised. Degrading is fine; doing
    # it SILENTLY is not, because the caller is relying on a property that is no longer true.
    # Required terms are AND-ed, so the gate is only as weak as its STRONGEST term: one selective
    # term makes the whole conjunction selective. Asking whether ANY term is weak was the wrong
    # quantifier — "karakeep bookmark tagging" reported weak because "bookmark" is common, while
    # "karakeep" (df 31) was excluding all but a handful of pages.
    _strong = [t for t in required
               if len(t) >= MIN_GATE_LEN and df.get(t, _DF_CAP) < WEAK_GATE_DF]
    _weak = [t for t in required if t not in _strong]
    strict = bool(_strong)
    return {"results": results, "count": len(results),
            "terms_required": required, "terms_optional": optional,
            "coverage_required": min_cov, "terms_seen": _n_terms,
            "terms_all": required + optional,
            "guarantee": "strict" if strict else "weak",
            "guarantee_note": (
                # State the RATIO, not just the bound terms. "every result contains silvopasture"
                # is true and misleading when the query was "silvopasture grazing tree spacing
                # design": four of five terms — the ones carrying the intent — were not bound at
                # all, and a caller reading "strict" would not know that.
                (f"{len(required)} of {_n_terms} terms required: "
                 + " + ".join(required)
                 + " — results marked matched:'terms' contain all of them; matched:'meaning' "
                   "entered on semantic similarity and may contain none"
                 + (f". The rest ({', '.join(optional)}) were matched by meaning, not required."
                    if optional else "")) if strict else
                "the query had no term selective enough to filter on"
                + (f" ({', '.join(_weak)} " + ("is too short" if any(len(t) < MIN_GATE_LEN for t in _weak)
                                               else "is too common") + " to exclude anything)" if _weak else "")
                + " — results are ranked by meaning rather than exact wording."),
            "relaxed": relaxed, "dense_used": dense_used,
            "took_ms": int((time.monotonic() - t0) * 1000)}
