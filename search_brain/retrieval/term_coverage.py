"""
Missing-facet coverage gate (honesty, sector-agnostic).

Dense embeddings blur specific entities: "hyderabad to ottawa cheap flights" scores ~0.60
against a stored "ottawa to sri lanka cheap flights" node because "cheap flight ottawa"
dominates the vector — so wrong-specific matches clear the 0.45 relevance floor and the
no-result grow path never fires. The corpus-coverage signal catches exactly this shape:
the candidates cover SOME of the query's informative terms while another term appears in
NO candidate at all → the brain only knows a *different* specific thing that shares
vocabulary. Callers then hold those candidates to a higher cosine (missing_term_floor)
instead of the normal floor; true paraphrases (~0.7+) survive, word-overlap junk drops,
and an emptied list routes to grow-from-web.

Sector-agnostic by construction: the signal is term coverage over the retrieved
candidates themselves — never an entity/vocabulary/route list.
"""
from __future__ import annotations

import re

from loguru import logger

from database import get_knowledge_pool as get_pool

# words of 2+ chars; sanitized to alphanumerics so to_tsquery never sees syntax ("mark's" → "marks")
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-]{1,}")

# PG english dictionary's FULL stopword file, mirrored EXACTLY ($SHAREDIR/tsearch_data/
# english.stop — the snowball list, byte-identical across every PG release). Stopwords must be
# dropped BEFORE the 8-term cap in informative_terms: leaving them for the SQL side (numnode()=0)
# was correct for term COUNTS but let filler occupy cap slots, so a long conversational query
# ("I am developing a website for a tech site where I am using Claude Code…") spent its 8 slots
# on "am/for/where" + generic lead words and TRUNCATED the discriminative tail ("claude", "code")
# — every coverage gate, the missing-facet detector and the lexical channels then reasoned over
# purely generic vocabulary and ranked SEO word-overlap junk above the on-topic pages (found
# 2026-08-05). numnode() in the SQL stays as the backstop: if this mirror ever drifted, a wrongly
# KEPT term is inert there — and a wrongly DROPPED one can't happen while the file is static.
# 2-char tokens that are NOT stopwords ("uk", "eu", "ai", "un", "5g") are legitimate facets —
# a 3-char minimum made "carbon credits price per tonne in the UK" fully invisible to the
# coverage system: no miss, no grow, an answer citing India/DACH (founder, 2026-07-22). "us"
# (USA) IS an english stopword the index can't see — handled via _GEO_ALIAS below: its coverage
# is checked through the expansions (usa/america/united states) that the index DOES hold.
PG_STOPWORDS = frozenset((
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours",
    "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", "herself",
    "it", "its", "itself", "they", "them", "their", "theirs", "themselves", "what", "which",
    "who", "whom", "this", "that", "these", "those", "am", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "having", "do", "does", "did", "doing", "a", "an",
    "the", "and", "but", "if", "or", "because", "as", "until", "while", "of", "at", "by", "for",
    "with", "about", "against", "between", "into", "through", "during", "before", "after",
    "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under",
    "again", "further", "then", "once", "here", "there", "when", "where", "why", "how", "all",
    "any", "both", "each", "few", "more", "most", "other", "some", "such", "no", "nor", "not",
    "only", "own", "same", "so", "than", "too", "very", "s", "t", "can", "will", "just", "don",
    "should", "now",
))


# Geo-abbreviation aliases for the COVERAGE tsqueries (same precedent as clients.geo._CCTLD —
# generic geography, not sector vocabulary). Needed because "us" is a PG english STOPWORD (the
# pronoun): the index drops it from every tsvector, so no coverage/miss logic can ever see it
# directly — "carbon credits per tonne price in US" read as fully covered by India nodes
# (founder, 2026-07-22, an hour after the same bug with "uk"). The alias tsquery checks the
# EXPANSIONS the index does hold. "uk"/"eu" index fine; their aliases just add recall.
# EXACT lexemes for the abbreviation itself — prefix forms are traps: "eu:*" matched EUR/euro
# (every price page quoting euros "covered" the EU), "uk:*" would match Ukraine. Expansions
# use prefixes only where the stem family is safe (america→american, europe→european).
#
# SYMMETRIC. The table used to be keyed on the ABBREVIATION only, which made it a one-way
# street: "…price per ton in US" expanded and matched 22 nodes, while "…price per ton in usa"
# fell through to a bare "usa:*" and matched almost nothing — US pages say "United States",
# "U.S." or "American", they rarely write "usa" — so coverage missed on every node, the honesty
# gate fired, and the query returned ZERO on a topic holding hundreds of live nodes. Whichever
# spelling the user reaches for has to check the same group; a country is not more or less
# covered because of how it was abbreviated.
# Keys stay a CURATED list, not a derived reverse-map: the expansions include deliberately
# broad prefixes (america:*, europe:*, britain:*) that are safe to MATCH but would be wrong as
# entry points on their own — and the traps noted above ("eu:*" matching EUR/euro, "uk:*"
# matching Ukraine) are exactly what a clever automatic inversion would reintroduce.
_US = "(usa | america:* | united <-> states)"
_UK = "(uk | united <-> kingdom | britain:* | british:* | england)"
_EU = "(eu | europe:* | european <-> union)"
_UAE = "(uae | united <-> arab | emirates)"

_GEO_ALIAS: dict[str, str] = {
    "us": _US, "usa": _US, "america": _US, "american": _US,
    "uk": _UK, "britain": _UK, "british": _UK,
    "eu": _EU,
    "uae": _UAE, "emirates": _UAE,
}


def _term_expr(term: str) -> str:
    """The tsquery expression that checks coverage of one term: a plain prefix match, or the
    geo-alias OR-group for abbreviations the index can't (or barely) see."""
    return _GEO_ALIAS.get(term, f"{term}:*")


def informative_terms(query: str) -> list[str]:
    """The query's candidate facet terms: 2+ char words minus PG's own stopword file (the FULL
    english.stop mirror, see PG_STOPWORDS — filtering must happen BEFORE the cap so filler never
    eats a slot), deduped, order kept, capped at 8 (mirrors the lexical channels' term cap).
    Dotted acronyms collapse first ("u.s." → "us", "e.u." → "eu") — their letters otherwise
    tokenize to nothing. Geo-abbreviation stopword collisions ("us") stay IN the term list;
    their coverage checks run through _GEO_ALIAS expansions instead. Residual limit: past-the-cap
    truncation is still positional, so a >8-content-word query can lose late terms — but with
    stopwords gone the subject of a conversational query ("…using Claude Code…") makes the cut."""
    q = re.sub(r"\b([a-z])\.\s?([a-z])\.?(?=\s|$)", r"\1\2", (query or "").lower())
    seen: set[str] = set()
    out: list[str] = []
    for w in _WORD_RE.findall(q):
        w = re.sub(r"[^a-z0-9]", "", w)
        if len(w) >= 2 and (w in _GEO_ALIAS or w not in PG_STOPWORDS) and w not in seen:
            seen.add(w)
            out.append(w)
    return out[:8]


# "… in <Qualifier>" — the preposition marks the query's subject qualifier syntactically
# (sector-agnostic: "in Brazil", "in Ontario", "in kubernetes"). Run-10 (2026-07-23) found
# "carbon credit price per ton in Brazil" served 2/10 Brazil results with NO miss fired:
# 'brazil' has no _GEO_ALIAS entry, so the about-ness check never applied, and body mentions
# in generic carbon pages satisfied plain coverage. Adjacency is not coverage.
_IN_QUAL_RE = re.compile(r"\bin\s+(?:the\s+)?([a-z]{2,})\b")


def _qualifier_terms(query: str) -> list[str]:
    """The query's ABOUT-ness qualifier terms: any _GEO_ALIAS abbreviation present, plus any
    informative term introduced by 'in …'. Only terms that are already informative_terms
    (stopword-safe) qualify; chrome after 'in' ('in seconds') can slip through — bounded by the
    ≥2-of-top-10 label bar and the 30-min grow cooldown."""
    terms = set(informative_terms(query))
    quals = [t for t in informative_terms(query) if t in _GEO_ALIAS]
    for m in _IN_QUAL_RE.finditer((query or "").lower()):
        w = re.sub(r"[^a-z0-9]", "", m.group(1))
        if w in terms and w not in quals:
            quals.append(w)
    return quals


async def geo_label_hits(query: str, qa_ids: list[str]) -> "int | None":
    """ABOUT-ness check for qualified queries: how many of ``qa_ids`` carry EVERY qualifier
    term of the query in their LABEL (a label names what a page is ABOUT; a body mention is
    often just a comparison — Indian carbon articles cite 'EU ETS' in passing and, priced in
    euros, even body-match 'eu' aliases; founder 2026-07-22). Qualifiers = geo-alias terms +
    'in <X>' syntax terms (run-10 Brazil gap). None when the query has none (check does not
    apply). Fail-open to None on DB error."""
    geo_terms = _qualifier_terms(query)
    if not geo_terms or not qa_ids:
        return None
    expr = " & ".join(_term_expr(t) for t in geo_terms)
    try:
        pool = await get_pool()
        row = await pool.fetchrow(
            """SELECT count(*) AS n FROM sb_qa_nodes
               WHERE qa_id = ANY($1::uuid[])
                 AND to_tsvector('english', coalesce(label,'')) @@ to_tsquery('english', $2)""",
            qa_ids, expr)
        return int(row["n"] or 0)
    except Exception as e:
        logger.warning(f"geo_label_hits failed (fail open): {e}")
        return None


async def per_result_geo_tier(query: str, qa_ids: list[str]) -> dict[str, int]:
    """{qa_id: 2 = geo-alias term(s) in LABEL · 1 = in body · 0 = absent} — the HIERARCHICAL
    sort key for geo-qualified queries. Summed coverage treats the qualifier as one term among
    many, so a keyword-rich UK label outranked the EU-ETS pages sitting at ranks 8-10 (founder
    2026-07-22: 'in EU' cards led with a page containing no EU at all). The qualifier is
    non-negotiable: a page carrying it in any field beats every page that doesn't, and
    label-carriers (about-ness) beat body-carriers (mentions). Qualifiers = geo-alias terms +
    'in <X>' syntax terms (run-10 Brazil gap). Empty dict when the query has none — sorts then
    no-op on this key. Fail-open to empty."""
    geo_terms = _qualifier_terms(query)
    if not geo_terms or not qa_ids:
        return {}
    expr = " & ".join(_term_expr(t) for t in geo_terms)
    sql = """
        SELECT qa_id::text AS id,
               (to_tsvector('english', coalesce(label,'')) @@ to_tsquery('english', $2)) AS in_label,
               (to_tsvector('english',
                    coalesce(answer,'') || ' ' || coalesce(label,'') || ' ' ||
                    coalesce(context,'') || ' ' || coalesce(source_url,'')) @@
                to_tsquery('english', $2)) AS in_body
        FROM sb_qa_nodes WHERE qa_id = ANY($1::uuid[])
    """
    try:
        pool = await get_pool()
        rows = await pool.fetch(sql, qa_ids, expr)
        return {r["id"]: (2 if r["in_label"] else 1 if r["in_body"] else 0) for r in rows}
    except Exception as e:
        logger.warning(f"per_result_geo_tier failed (fail open): {e}")
        return {}


async def single_term_label_carriers(query: str, qa_ids: list[str]) -> set[str]:
    """For a ONE-informative-term query, the ids whose LABEL literally carries the term (stemmed +
    prefix, geo-aliases expanded). A label names what a page is ABOUT, so for a bare-word query the
    label carriers ARE the on-topic set — this is the recall evidence dense cosine can't provide:
    a 4-char acronym query sits 0.35-0.44 from every stored full-question embed, so 'oinp'
    returned 0 results over 33 OINP-labeled pages (founder verification, 2026-08-08). Callers
    still hold carriers to a sane dense floor. Empty set when the query has ≠1 informative terms,
    no candidates, or on DB error (fail closed: no rescue, never a flood)."""
    terms = informative_terms(query)
    if len(terms) != 1 or not qa_ids:
        return set()
    try:
        pool = await get_pool()
        rows = await pool.fetch(
            """SELECT qa_id::text AS id FROM sb_qa_nodes
               WHERE qa_id = ANY($1::uuid[])
                 AND to_tsvector('english', coalesce(label,'')) @@ to_tsquery('english', $2)""",
            qa_ids, _term_expr(terms[0]))
        return {r["id"] for r in rows}
    except Exception as e:
        logger.warning(f"single-term label carriers failed (no rescue): {e}")
        return set()


_STOPCHECK_CACHE: dict[str, bool] = {}   # term -> is a real (non-stopword) FTS term; small vocab


async def effective_term_count(query: str) -> int:
    """How many of the query's informative terms the FTS dictionary actually indexes — the count
    coverage numbers must be compared against. informative_terms keeps longer stopwords ('the',
    'how', 'does') for the SQL to drop via numnode(); counting THOSE in nterms made full
    coverage unreachable for any query containing one (nfull=0 → spurious coverage-miss grows —
    found 2026-07-22: 'how does raft…' grew despite full coverage). One cheap SELECT per unseen
    term, cached; fail-open to the raw count."""
    terms = informative_terms(query)
    unseen = [t for t in terms if t not in _STOPCHECK_CACHE]
    if unseen:
        try:
            pool = await get_pool()
            _expr_to_raw = {_term_expr(t): t for t in unseen}
            rows = await pool.fetch(
                "SELECT t.term, numnode(to_tsquery('english', t.term)) > 0 AS real "
                "FROM unnest($1::text[]) AS t(term)", list(_expr_to_raw.keys()))
            if len(_STOPCHECK_CACHE) > 5000:
                _STOPCHECK_CACHE.clear()
            for r in rows:
                _STOPCHECK_CACHE[_expr_to_raw.get(r["term"], r["term"])] = bool(r["real"])
        except Exception as e:
            logger.warning(f"effective_term_count failed (fail open): {e}")
            return len(terms)
    return sum(1 for t in terms if _STOPCHECK_CACHE.get(t, True))


async def per_result_coverage_weighted(query: str, qa_ids: list[str]) -> dict[str, int]:
    """Field-weighted coverage (run-4 P1b, BM25F-style): body coverage + 2× LABEL coverage.
    A term in the candidate's label is its declared SUBJECT; a term in the body may be a passing
    mention. Separates "a page ABOUT b200-vs-h200" (label carries both entities) from "an
    h200-vs-h100 page that mentions b200 once" — both cover all query terms in the flat count,
    only the first is about the asked pair. Classic title-field weighting; sector-agnostic, no
    entity lists. Same fail-open contract as per_result_coverage."""
    terms = informative_terms(query)
    if len(terms) < 2 or not qa_ids:
        return {}
    sql = """
        SELECT s.id,
            (SELECT count(*) FROM unnest($2::text[]) AS t(term)
             WHERE numnode(to_tsquery('english', t.term)) > 0
               AND s.tsv @@ to_tsquery('english', t.term))::int
          + 2 * (SELECT count(*) FROM unnest($2::text[]) AS t(term)
             WHERE numnode(to_tsquery('english', t.term)) > 0
               AND s.ltsv @@ to_tsquery('english', t.term))::int AS cov
        FROM (
            -- `question` is EXCLUDED here (unlike the flat variant): it's system-generated —
            -- often from the very query being served (I3 lazy nodes) — so counting it lets a
            -- node vouch for itself with the query's own words. Coverage must come from what
            -- the node can actually SHOW: answer, label, context.
            SELECT qa_id::text AS id,
                   to_tsvector('english',
                       coalesce(answer,'') || ' ' ||
                       coalesce(label,'')  || ' ' || coalesce(context,'')) AS tsv,
                   to_tsvector('english', coalesce(label,'')) AS ltsv
            FROM sb_qa_nodes WHERE qa_id = ANY($1::uuid[])
        ) s
    """
    try:
        pool = await get_pool()
        rows = await pool.fetch(sql, qa_ids, [_term_expr(t) for t in terms])
    except Exception as e:
        logger.warning(f"weighted per-result coverage failed (fail open): {e}")
        return {}
    return {r["id"]: int(r["cov"] or 0) for r in rows}


async def per_result_coverage(query: str, qa_ids: list[str]) -> dict[str, int]:
    """{qa_id: how many of the query's informative terms that result literally contains} (stemmed +
    prefix-matched, same tsvector the lexical channels use). Powers a coverage-FIRST re-rank so a
    result covering every query term ("toronto to ottawa flights" → a Toronto node) ranks above one
    covering only some ("hyderabad to ottawa flights" — same route shape, ~0.72 cosine, but missing
    'toronto'). Sector-agnostic: pure lexical coverage of the query's own words, no entity list.
    Empty dict when it can't discriminate (single-term query, no ids, DB error → fail open)."""
    terms = informative_terms(query)
    if len(terms) < 2 or not qa_ids:
        return {}
    sql = """
        SELECT s.id, (
            SELECT count(*) FROM unnest($2::text[]) AS t(term)
            WHERE numnode(to_tsquery('english', t.term)) > 0
              AND s.tsv @@ to_tsquery('english', t.term)
        )::int AS cov
        FROM (
            SELECT qa_id::text AS id,
                   to_tsvector('english',
                       coalesce(question,'') || ' ' || coalesce(answer,'') || ' ' ||
                       coalesce(label,'')    || ' ' || coalesce(context,'')) AS tsv
            FROM sb_qa_nodes WHERE qa_id = ANY($1::uuid[])
        ) s
    """
    try:
        pool = await get_pool()
        rows = await pool.fetch(sql, qa_ids, [_term_expr(t) for t in terms])
    except Exception as e:
        logger.warning(f"per-result coverage failed (fail open): {e}")
        return {}
    return {r["id"]: int(r["cov"] or 0) for r in rows}


# A term counts as effectively-missing when its coverage is too scarce to be knowledge — only in
# pools of ≥ _SCARCE_MIN_POOL, where a couple of stray mentions are noise. Verified live, twice:
# (1) "ottawa to chennai flights october" served 23 hyderabad→ottawa nodes because ONE body carried
# "…Popular International Routes Chennai to Reunion Flight" FOOTER CHROME; (2) "ottawa to kerala"
# served the chennai flood because "kerala" appeared in 2-5 bodies — flight-page footer destination
# lists — while appearing in ZERO labels. FIELD-AWARE rule: a term found in at least one LABEL is
# genuinely covered (the label is what a page is ABOUT — same title-field weighting as
# per_result_coverage_weighted); a term found only in BODIES is scarce unless a meaningful share of
# the pool carries it. True single-node answers survive downstream anyway: the gate only holds
# candidates to the higher cosine floor, and a real answer scores above it.
_SCARCE_MAX_COVER = 1     # body-only mentions ≤ max(this, pool//10) ⇒ scarce
_SCARCE_MIN_POOL = 8


async def missing_terms(query: str, qa_ids: list[str]) -> set[str]:
    """Query terms (stemmed + prefix-matched, like the lexical channels) present in NO candidate's
    question/answer/label/context — plus terms whose coverage is SCARCE (zero LABEL mentions and a
    body-mention count ≤ max(_SCARCE_MAX_COVER, pool//10) in a ≥ _SCARCE_MIN_POOL pool): almost
    certainly stray/footer mentions rather than knowledge. Returns the empty set whenever the gate
    should NOT apply: single-term query (semantic-only matches like "returns"→refunds are a feature),
    no candidates, zero terms covered anywhere (fully out-of-domain — the plain relevance floor
    already handles that), or DB error (fail open: never let the honesty gate take search down)."""
    terms = informative_terms(query)
    if len(terms) < 2 or not qa_ids:
        return set()
    sql = """
        WITH cand AS (
            SELECT to_tsvector('english',
                       coalesce(question,'') || ' ' || coalesce(answer,'') || ' ' ||
                       coalesce(label,'')    || ' ' || coalesce(context,'')) AS tsv,
                   to_tsvector('english', coalesce(label,'')) AS ltsv
            FROM sb_qa_nodes WHERE qa_id = ANY($1::uuid[])
        )
        SELECT t.term,
               (SELECT count(*) FROM cand c
                WHERE c.tsv @@ to_tsquery('english', t.term))::int AS n_cover,
               (SELECT count(*) FROM cand c
                WHERE c.ltsv @@ to_tsquery('english', t.term))::int AS n_label
        FROM unnest($2::text[]) AS t(term)
        WHERE numnode(to_tsquery('english', t.term)) > 0
    """
    try:
        pool = await get_pool()
        rows = await pool.fetch(sql, qa_ids, [_term_expr(t) for t in terms])
    except Exception as e:
        logger.warning(f"term-coverage check failed (fail open): {e}")
        return set()
    absent = {r["term"] for r in rows if int(r["n_cover"] or 0) == 0}
    scarce: set = set()
    if len(qa_ids) >= _SCARCE_MIN_POOL:
        # pool//20 (was //10): the wider bar over-fired on SYNONYM vocabulary — an EU-ETS pool
        # says "allowances/permits", so 'credits' read as label-scarce and the 0.72 floor
        # emptied a healthy result set to 2 (harness catch, 2026-07-22). Footer-chrome strays
        # (1-2 mentions) are still caught.
        bar = max(_SCARCE_MAX_COVER, len(qa_ids) // 20)
        # Geo-alias terms are EXEMPT from the scarce rule: pages about the US write "US"/"U.S."
        # — both index-invisible — so their measurable body/label counts are structurally low
        # and the gate floored every result for "…price in US" to zero (caught by the query
        # regression harness, first run, 2026-07-22). The absent rule above still applies when
        # not even the alias expansions match anything.
        _alias_exprs = set(_GEO_ALIAS.values())
        scarce = {r["term"] for r in rows
                  if r["term"] not in _alias_exprs
                  and int(r["n_label"] or 0) == 0 and 0 < int(r["n_cover"] or 0) <= bar}
    covered = {r["term"] for r in rows} - absent - scarce
    # Mixed coverage is the wrong-specific-match smell; all-or-nothing coverage isn't.
    if not covered or not (absent or scarce):
        return set()
    return absent | scarce
