"""Multi-facet entity matching for the developer API (the identify-from-clues primitive).

The caller's LLM decomposes whatever it knows into discrete free-form facets — visual
attributes, symptoms, specs, quotes, error messages; WHICH facets is the caller's call
(sector-agnostic: facets are just embedded strings here, zero schema). We run the
existing 4-channel hybrid retrieval once PER facet PLUS once over all facets joined (the
holistic combined-clue query), fuse across facets with RRF, blend graph quality signals
(authority_score / pagerank), and return ranked candidates with per-facet evidence so the
caller's LLM can verify and conclude. ZERO-LLM end to end. When the top candidate leaves
facets unmatched (or the fused pool is thin) and grow=true, match runs ONE bounded,
cap-metered web-grow round targeted at exactly those missing facets — the same growth
engine, caps and billing as /v1/search — then retrieves and scores once more. The honesty
floor runs AFTER growing, unchanged: a facet no source supports stays unmatched (reported
in unmatched_clues), and incoherent clues still abstain ('low' flag under the 0.45 floor).
"""
from __future__ import annotations

import asyncio
from typing import Any, Optional

from loguru import logger

from config import get_settings
from database import get_knowledge_pool
from models import Viewer
from retrieval import hybrid, highlight as highlight_mod, sentence_index

settings = get_settings()

MAX_ATTRIBUTES = 16
# Identification needs a wide set to choose between, so match carries its own ceiling
# rather than the per-plan search cap (founder, 2026-07-27: "only for match we need min 100").
MAX_TOP_K = 100
RRF_K = 60
# The combined-clue query is one coherent description of the entity, so its hits carry a
# little more fused weight than any single facet (facet weights are caller-set 0.1-5.0,
# default 1.0). It contributes to RRF fusion ONLY — never to per-facet hits/coverage/
# semantic evidence, so coverage stays a pure "how many facets have evidence" signal.
COMBINED_WEIGHT = 1.5
MAX_GROW_QUERIES_HARD = 5          # server ceiling — callers can lower, never raise

# Per-clue grow cooldown (the answer path's 30-min pattern): a clue the web stayed silent on
# must not re-spend discovery + ~20s latency on EVERY repeat of the same identification.
# Key = tenant|grow-query; bounded map, oldest evicted. Cost/abuse guard only — caps still gate.
_GROW_COOLDOWN: dict[str, float] = {}
_GROW_COOLDOWN_S = 1800.0
_GROW_COOLDOWN_MAX = 500


def _cooldown_filter(queries: list[str], tenant_id) -> list[str]:
    import time as _time
    now = _time.monotonic()
    out = []
    for q in queries:
        k = f"{tenant_id or 'anon'}|{q.lower()}"
        ts = _GROW_COOLDOWN.get(k)
        if ts is not None and now - ts < _GROW_COOLDOWN_S:
            continue
        out.append(q)
    return out


def _cooldown_mark(queries: list[str], tenant_id) -> None:
    import time as _time
    now = _time.monotonic()
    if len(_GROW_COOLDOWN) >= _GROW_COOLDOWN_MAX:
        for k in sorted(_GROW_COOLDOWN, key=_GROW_COOLDOWN.get)[:_GROW_COOLDOWN_MAX // 4]:
            _GROW_COOLDOWN.pop(k, None)
    for q in queries:
        _GROW_COOLDOWN[f"{tenant_id or 'anon'}|{q.lower()}"] = now


def _norm_attributes(attributes: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for a in attributes or []:
        if isinstance(a, str):
            text, w = a, 1.0
        elif isinstance(a, dict):
            try:
                text, w = str(a.get("text") or ""), float(a.get("weight") or 1.0)
            except (TypeError, ValueError):
                text, w = str(a.get("text") or ""), 1.0
        else:
            continue
        text = text.strip()
        if not text:
            continue
        out.append({"text": text[:400], "weight": min(5.0, max(0.1, w))})
    return out[:MAX_ATTRIBUTES]


def _doc_key(meta_row: dict) -> str:
    """Identity of the DOCUMENT a node came from, for collapsing duplicate candidates.

    The URL wins over source_id because one page can own several source rows (a re-crawl mints a
    new one), and both would otherwise surface as separate 'candidates' with byte-identical
    snippets. Normalised lightly — scheme, 'www.', trailing slash and the fragment carry no
    identity — but NEVER across hosts: two different sites describing the same thing are two
    real candidates, and merging them would let one site mask a rival.
    """
    url = (meta_row.get("source_url") or "").strip()
    if url:
        u = url.split("#", 1)[0].rstrip("/")
        for prefix in ("https://", "http://"):
            if u.startswith(prefix):
                u = u[len(prefix):]
                break
        return "u:" + (u[4:] if u.startswith("www.") else u).lower()
    sid = meta_row.get("source_id")
    return f"s:{sid}" if sid else ""


# Words that carry no discriminating power inside a clue.
_CLUE_STOP = {"the", "and", "with", "has", "have", "its", "that", "this", "for", "from", "are",
              "was", "were", "into", "onto", "over", "under", "very", "some", "each", "all",
              "any", "one", "two", "not", "but", "than", "then", "when", "where", "which"}


def _content_words(s: str) -> set[str]:
    import re as _re
    return {w for w in _re.findall(r"[a-z0-9]+", (s or "").lower())
            if len(w) > 2 and w not in _CLUE_STOP}


def _shared_kind_words(attrs: list[dict]) -> set[str]:
    """Words most clues share — the SUBJECT KIND, not a distinguishing feature.

    Perception is now told to name the kind in every clue ("mango with oblong shape…"), which is
    what makes a bare attribute searchable. The side effect: the kind word dominates the
    embedding, so ANY sentence mentioning mangoes clears a cosine floor. A YouTube transcript
    reading "Uh right so I don't know about the ripeness stage of these mangoes" was accepted as
    evidence for four separate visual clues on exactly that basis, and outranked the page that
    actually describes the skin. Whatever appears in most clues is context, and context alone is
    not corroboration.
    """
    if len(attrs) < 3:
        return set()
    counts: dict[str, int] = {}
    for a in attrs:
        for w in _content_words(a["text"]):
            counts[w] = counts.get(w, 0) + 1
    need = max(2, int(len(attrs) * 0.6))
    return {w for w, n in counts.items() if n >= need}


# Stock-photo and image-bank pages are the perfect trap for visual identification: their captions
# name every attribute the clues describe ("ripe yellow mango", "mango stem texture") while
# carrying NOTHING that identifies a variety. A live run ranked "Mango Stem Texture royalty-free
# images" first at 5/7, and the caller's model correctly reported that the evidence "only
# describes a generic photorealistic image".
#
# This is a page GENRE, not a sector — the same kind of signal as the doorway demotion on the
# search surface — so it stays sector-agnostic: no fruit knowledge, no domain rules. Demote
# rather than exclude, so these pages still surface when genuinely nothing better exists.
_IMAGE_BANK_HOSTS = (
    "shutterstock.", "istockphoto.", "gettyimages.", "alamy.", "dreamstime.", "depositphotos.",
    "123rf.", "freepik.", "vecteezy.", "stock.adobe.", "pexels.", "unsplash.", "pixabay.",
    "canstockphoto.", "bigstockphoto.", "agefotostock.", "picfair.", "vectorstock.",
)
_IMAGE_PAGE_MARKERS = (
    "royalty-free", "royalty free", "stock photo", "stock image", "stock vector",
    "clip art", "clipart", "photos and images", "images and photos", "pictures and images",
)
_MEDIA_LISTING_PENALTY = 0.45          # keeps them reachable, off the podium


def _media_listing_factor(meta_row: dict) -> float:
    """1.0 for ordinary pages; a demotion for image-bank / stock-photo listings."""
    url = (meta_row.get("source_url") or "").lower()
    if any(h in url for h in _IMAGE_BANK_HOSTS):
        return _MEDIA_LISTING_PENALTY
    blob = f"{meta_row.get('label') or ''} {meta_row.get('hover_sentence') or ''}".lower()
    if any(mk in blob for mk in _IMAGE_PAGE_MARKERS):
        return _MEDIA_LISTING_PENALTY
    return 1.0


def _apply_context_budget(candidates: list[dict], max_context_tokens) -> list[dict]:
    """Page Partitioning (Phase 4, YC token dial): bound the RESPONSE TEXT to ~max_context_tokens
    so an agent caller controls exactly how much context it re-pays per ReAct step. CLAMPED
    server-side ([100, 24000] tokens ≈ chars/4) — a client value can shrink the payload but never
    inflate work or bypass the cap. Truncation order: trailing candidates drop first, then
    evidence, then the snippet clips — the top candidate's identity fields always survive."""
    if not max_context_tokens or not candidates:
        return candidates
    try:
        budget = max(100, min(int(max_context_tokens), 24000)) * 4   # chars ≈ tokens*4
    except (TypeError, ValueError):
        return candidates
    spent = 0
    out: list[dict] = []
    for c in candidates:
        base = len(c.get("label") or "") + 80          # fixed per-candidate field overhead
        if out and spent + base > budget:
            break
        snip = c.get("snippet") or ""
        room = max(0, budget - spent - base)
        if len(snip) > room:
            c["snippet"] = snip[:room]
        spent += base + len(c.get("snippet") or "")
        pa = []
        for a in c.get("per_attribute") or []:
            ev = a.get("evidence") or ""
            if ev and spent + len(ev) > budget:
                a = {**a, "evidence": None}
            else:
                spent += len(ev)
            pa.append(a)
        c["per_attribute"] = pa
        out.append(c)
    return out


async def _retrieve(attrs: list[dict], combined: Optional[str], viewer: Viewer,
                    per_attribute_k: int) -> dict[str, Any]:
    """One hybrid retrieval per facet (each is already question/answer dense+FTS with RRF),
    plus ONE holistic retrieval over the combined-clue query. Combined hits strengthen RRF
    fusion only; per-facet hits/ranks/cosines stay facet-pure (they drive coverage/evidence)."""
    queries = [a["text"] for a in attrs] + ([combined] if combined else [])
    results = await asyncio.gather(
        *[hybrid.search(q, viewer, per_attribute_k) for q in queries],
        return_exceptions=True)

    fused: dict[str, float] = {}
    cos_sum: dict[str, float] = {}
    hits: dict[str, list[int]] = {}          # node -> facet indices it matched
    ranks: dict[str, dict[int, int]] = {}    # node -> {facet_idx: rank}
    qvecs: list[Optional[list[float]]] = []
    for i, res in enumerate(results):
        is_facet = i < len(attrs)
        if isinstance(res, Exception):
            qname = queries[i][:40]
            logger.warning(f"match: {'facet' if is_facet else 'combined'} retrieval failed ('{qname}'): {res}")
            if is_facet:
                qvecs.append(None)
            continue
        if is_facet:
            qvecs.append(res.get("qvec"))
        weight = attrs[i]["weight"] if is_facet else COMBINED_WEIGHT
        dense = res.get("dense") or {}
        for rank, nid in enumerate(res.get("ranked") or [], 1):
            fused[nid] = fused.get(nid, 0.0) + weight / (RRF_K + rank)
            if is_facet:
                cos_sum[nid] = cos_sum.get(nid, 0.0) + float(dense.get(nid, 0.0))
                hits.setdefault(nid, []).append(i)
                ranks.setdefault(nid, {})[i] = rank
    return {"fused": fused, "cos_sum": cos_sum, "hits": hits, "ranks": ranks, "qvecs": qvecs}


async def _score(attrs: list[dict], ret: dict[str, Any], top_k: int) -> list[dict[str, Any]]:
    """Blend RRF fusion with graph quality signals, then attach per-facet evidence (best
    sentence per matched facet, from PRECOMPUTED sentence vectors — cheap cosine, no
    per-call embedding beyond the facet queries themselves)."""
    fused, cos_sum, hits, ranks, qvecs = (ret["fused"], ret["cos_sum"], ret["hits"],
                                          ret["ranks"], ret["qvecs"])
    if not fused:
        return []
    max_fused = max(fused.values()) or 1.0
    # Quality signals for the candidate pool (already permission-filtered by hybrid.search).
    pool_ids = sorted(fused, key=lambda n: fused[n], reverse=True)[:max(top_k * 3, 30)]
    kpool = await get_knowledge_pool()
    rows = await kpool.fetch(
        """SELECT qa_id::text AS id, label, answer, hover_sentence, source_url,
                  source_id::text AS source_id, cluster_id::text AS cluster_id,
                  COALESCE(authority_score, 0) AS authority_score,
                  COALESCE(pagerank_score, 0) AS pagerank_score
           FROM sb_qa_nodes WHERE qa_id = ANY($1::uuid[]) AND status='active'""", pool_ids)
    meta = {r["id"]: dict(r) for r in rows}
    max_pr = max((float(m["pagerank_score"]) for m in meta.values()), default=0.0) or 1.0

    scored: list[tuple[float, str]] = []
    for nid in pool_ids:
        m = meta.get(nid)
        if not m:
            continue
        fused_n = fused[nid] / max_fused
        mean_cos = cos_sum.get(nid, 0.0) / max(1, len(hits.get(nid, [])))
        auth = min(1.0, max(0.0, float(m["authority_score"])))
        pr = float(m["pagerank_score"]) / max_pr
        final = 0.60 * fused_n + 0.15 * mean_cos + 0.125 * auth + 0.125 * pr
        scored.append((final, nid))
    scored.sort(reverse=True)

    # ONE CANDIDATE PER SOURCE. A page is tiled into many nodes, and they all answer the same
    # clues, so an undeduped top_k fills with the same page over and over — a live run returned
    # "Sri Lankan Fruits, Nuts, Yams and Vegetables" as candidates 1, 3, 4 and 5, burning the
    # whole list on one document and hiding every other entity the caller could have chosen.
    # Identification asks "WHICH THING is this", so the unit is the document, not the tile; keep
    # the best-scoring node per source and carry the count so the collapse is visible.
    # Same-source only — never cross-host, which would let one site mask a rival (see
    # retrieval/entity.py for the same rule on the search surface).
    # Key on the URL, not source_id: the SAME page can hold several source rows (re-crawls create
    # new ones), and a live run returned one URL under two different source_ids plus three tiles
    # of a third — five "candidates", one document. The URL is what identifies the document.
    best_by_doc: dict[str, tuple[float, str]] = {}
    order: list[str] = []
    loose: list[tuple[float, str]] = []
    tiles: dict[str, int] = {}
    for final, nid in scored:
        m = meta.get(nid) or {}
        key = _doc_key(m)
        if not key:                                   # no source (contributed node) → keep as-is
            loose.append((final, nid))
            continue
        tiles[key] = tiles.get(key, 0) + 1
        if key not in best_by_doc:
            best_by_doc[key] = (final, nid)
            order.append(key)
    deduped = [best_by_doc[k] for k in order] + loose
    deduped.sort(reverse=True)
    top = deduped[:top_k]

    sv_bulk = await sentence_index.get_sentences_bulk([nid for _, nid in top])
    n_attrs = len(attrs)
    kind_words = _shared_kind_words(attrs)
    candidates: list[dict[str, Any]] = []
    for final, nid in top:
        m = meta[nid]
        text = m.get("answer") or m.get("hover_sentence") or ""
        per_attr: list[dict[str, Any]] = []
        best_snippet = None
        for i, a in enumerate(attrs):
            # RANKING IS NOT EVIDENCE. A node reaching a facet's top-k means the retriever
            # thought it was in the neighbourhood; it does not mean the source SAYS anything
            # supporting that clue. Live failure: a YouTube transcript whose entire body is
            # "Uh right so I don't know about the ripeness stage of these mangoes" ranked 13th
            # to 24th on four visual clues, counted 4/7, and BEAT the page that actually
            # describes the skin ("thin, semi-glossy, smooth… small brown markings"). The
            # widened per-facet pool made this worse — deeper ranks are weaker matches.
            # A clue is matched only when the source yields a sentence genuinely on-topic
            # for it; the highlighter's own relevance floor is the arbiter.
            ranked_here = i in (ranks.get(nid) or {})
            matched_here = False
            ev = None
            if ranked_here and text:
                try:
                    # min_sim: the highlighter's display default is 0.30, deliberately lenient
                    # so a snippet always shows. EVIDENCE is a higher bar — reuse the same
                    # relevance floor the rest of the system abstains below, or a vaguely
                    # on-topic transcript line counts as proof of a specific visual attribute.
                    hl = await highlight_mod.highlight(a["text"], text, qvec=qvecs[i],
                                                       sentence_vectors=sv_bulk.get(nid) or None,
                                                       min_sim=settings.confidence_threshold)
                    # The sentence must carry something DISTINGUISHING from the clue — not just
                    # the shared kind word. Otherwise "…these mangoes" evidences every mango clue.
                    distinct = _content_words(a["text"]) - kind_words
                    overlap = (not distinct) or bool(distinct & _content_words(hl.get("snippet") or ""))
                    if hl.get("on_topic") and overlap:
                        matched_here = True
                        ev = hl.get("snippet")
                        if best_snippet is None:
                            best_snippet = ev
                except Exception:
                    matched_here, ev = ranked_here, None   # highlighter down → old behaviour
            per_attr.append({"attribute": a["text"], "matched": matched_here,
                             "rank": (ranks.get(nid) or {}).get(i), "evidence": ev})
        # Coverage counts EVIDENCED clues, so it must be recomputed from what survived above
        # rather than read off the raw hit map (which is rank-based).
        n_hit = sum(1 for pa in per_attr if pa["matched"])
        candidates.append({
            "node_id": nid,
            "label": m.get("label"),
            "snippet": best_snippet or (text[:280] if text else None),
            "final_score": round(final, 4),
            "semantic_score": round(cos_sum.get(nid, 0.0) / max(1, n_hit), 4),
            "coverage": round(n_hit / n_attrs, 3),
            "matched_attributes": n_hit,
            "authority_score": round(float(m["authority_score"]), 4),
            "pagerank_score": round(float(m["pagerank_score"]), 6),
            "cluster_id": m.get("cluster_id"),
            "source_url": m.get("source_url"),
            "source_id": m.get("source_id"),
            # How many nodes from this same page this candidate stands in for — so a caller can
            # see the collapse happened rather than wonder where the other tiles went.
            **({"from_tiles": tiles[m["source_id"]]}
               if m.get("source_id") and tiles.get(m["source_id"], 0) > 1 else {}),
            "per_attribute": per_attr,
            # Surfaced, not hidden: the caller can see WHY a stock-photo page sits low.
            **({"media_listing": True} if _media_listing_factor(m) < 1.0 else {}),
        })
    # ORDER BY WHAT WAS ACTUALLY EVIDENCED. final_score is retrieval fusion plus graph quality —
    # it is computed before we know which clues a source can really support, so on its own it
    # ranked a YouTube transcript that evidences NOTHING (0/7) above the page that describes the
    # skin (3/7). Identification is a question about corroboration, so corroboration orders the
    # list; final_score breaks ties within an equal-coverage band.
    # Sort on coverage DISCOUNTED for page genre. Penalising final_score alone did nothing once
    # coverage became the primary key: "Mango Stem royalty-free images" matched 6/7 clues — a
    # stock library captions every visual attribute — and still led a 4/7 page that actually
    # describes varieties. The reported `coverage` stays truthful; only the ordering is adjusted.
    candidates.sort(key=lambda c: (-(c["coverage"] * (0.45 if c.get("media_listing") else 1.0)),
                                   -c["final_score"]))
    return candidates


def _unmatched_clues(candidates: list[dict], attrs: list[dict]) -> list[dict]:
    """The clues the TOP candidate found no evidence for — the grow targets. Nothing found
    at all → every clue is missing."""
    if not candidates:
        return list(attrs)
    top = candidates[0]
    return [attrs[i] for i, pa in enumerate(top.get("per_attribute") or [])
            if not pa.get("matched")]


async def _grow_for_clues(queries: list[str], viewer: Viewer, ip: str,
                          timeout_s: float) -> tuple[bool, bool, set[str], Optional[str]]:
    """ONE bounded, synchronous grow round targeted at the missing clues. Reuses the exact
    /v1/search growth engine and metering — graph_view._grow_stream + the atomic Redis cap
    gate + DB backstop + log_growth per grow query (each query is one discovery spend);
    anonymous callers meter per-IP via anon_grow_allow. Cap-check errors FAIL CLOSED (no
    free growth on infrastructure hiccups). Streams that outlive the window are handed to
    strong-ref background tasks — never cancelled mid-scrape, never blocking the caller
    past timeout_s. Returns (grew, still_growing, fresh_node_ids, note)."""
    import billing as billing_mod
    from routers import graph_view as _gv
    from dev_api.tools import _grow_prep, _BG_GROWS
    if _gv._grow_stream is None or not _gv.web_search.available():
        return False, False, set(), "web growth not configured"

    tid = viewer.tenant_id
    allowed: list[str] = []
    note: Optional[str] = None
    for q in queries:
        try:
            if tid:
                _cap = _gv._settings.sb_growth_daily_cap
                # Atomic gate FIRST (2026-07-18 audit MED): the Redis INCR-with-cap closes
                # the check-then-log race under concurrent calls; the DB count backstops.
                if not await billing_mod.rate_allow(f"apigrow:{tid}", per_day=_cap):
                    note = "growth daily cap reached for this account"
                    break
                if await billing_mod.growth_count_today(tid) >= _cap:
                    note = "growth daily cap reached for this account"
                    break
                await billing_mod.log_growth(tid, q)
            elif not await billing_mod.anon_grow_allow(ip or "unknown"):
                note = "anonymous growth cap reached for this address"
                break
        except Exception as e:      # fail-closed, same as t_search's cap check
            logger.warning(f"match grow cap check failed (fail-closed): {e}")
            note = "growth cap check unavailable"
            break
        allowed.append(q)
    if not allowed:
        return False, False, set(), note

    fresh: set[str] = set()
    try:
        eplan = await billing_mod.extraction_plan(tid or "")

        async def _run(q: str) -> None:
            grow_q, grow_ttl, user_cc = await _grow_prep(q, tid, ip)
            async for ev in _gv._grow_stream(grow_q, viewer, eplan,
                                             ttl_days=grow_ttl, country=user_cc):
                if isinstance(ev, dict) and ev.get("type") == "node":
                    nid = (ev.get("item") or {}).get("id")
                    if nid:
                        fresh.add(str(nid))

        tasks = [asyncio.create_task(_run(q)) for q in allowed]
        done, pending = await asyncio.wait(tasks, timeout=timeout_s)
        for tsk in done:
            exc = tsk.exception()
            if exc:
                logger.warning(f"match clue-grow failed: {exc}")
        for tsk in pending:          # finish off-request; strong ref or the task is GC'd
            _BG_GROWS.add(tsk)
            tsk.add_done_callback(_BG_GROWS.discard)
        growing = bool(pending)
        if growing and not note:
            note = "growth continuing in background — coverage may improve on the next call"
        return True, growing, fresh, note
    except Exception as e:
        logger.warning(f"match grow round failed for {len(allowed)} clue(s): {e}")
        return False, False, fresh, "growth attempt failed"


async def match(attributes: list[Any], viewer: Viewer, *, top_k: int = 10,
                per_attribute_k: int = 25, max_context_tokens=None,
                grow: bool = True, min_pool: int = 25,
                grow_timeout_seconds: float = 30.0, max_grow_queries: int = 5,
                min_coverage: float = 0.0, ip: str = "") -> dict[str, Any]:
    attrs = _norm_attributes(attributes)
    if not attrs:
        return {"matched": False, "coverage": "low", "candidates": [],
                "attributes_evaluated": 0, "message": "No usable attributes given."}
    # Every dial is clamped server-side — client values can narrow work, never inflate it.
    # 100 to match the search surface. Candidates are now one-per-document, so a caller asking
    # for 100 gets 100 distinct sources to choose from rather than 100 tiles of a few pages.
    top_k = max(1, min(int(top_k), MAX_TOP_K))
    # The per-facet pool has to keep up: after the document collapse, N raw hits yield far fewer
    # candidates, so a large top_k with a small per-facet pool silently returns a short list.
    per_attribute_k = max(5, min(int(per_attribute_k), 100))
    if per_attribute_k < top_k:
        per_attribute_k = min(100, top_k)
    min_pool = max(0, min(int(min_pool), 100))
    grow_timeout_seconds = max(5.0, min(float(grow_timeout_seconds), 60.0))
    max_grow_queries = max(1, min(int(max_grow_queries), MAX_GROW_QUERIES_HARD))
    min_coverage = max(0.0, min(float(min_coverage), 1.0))
    n_attrs = len(attrs)
    # The holistic query: all clues together describe ONE entity. Skip when there is only
    # one clue (it would duplicate the facet search).
    combined = " ".join(a["text"] for a in attrs)[:1000] if n_attrs > 1 else None

    ret = await _retrieve(attrs, combined, viewer, per_attribute_k)
    candidates = await _score(attrs, ret, top_k)

    grew = growing = False
    fresh_ids: set[str] = set()
    grow_note: Optional[str] = None
    missing = _unmatched_clues(candidates, attrs)
    pool_thin = len(ret["fused"]) < min_pool
    # Warm, fully-matched identifications never grow (deterministic/replayable fast path);
    # everything else gets ONE targeted round so each clue has a fair chance at evidence.
    # A thin fused pool additionally puts the holistic combined query at the head of the
    # grow list — the whole topic is cold, not just individual clues.
    if grow and missing:
        # ANCHOR each missing clue to the entity being identified — the top candidate's
        # label (data-derived, sector-agnostic). A bare clue like "sweet rich flavour" is
        # contextless and discovers generic pages that can never evidence THIS entity;
        # "TJC Mango sweet rich flavour" fetches the pages that push coverage toward 5/5.
        #
        # ONLY when the top candidate is actually credible. Anchoring to a weak leader is a
        # feedback loop that entrenches the mistake: a photo of a mango led with "Lesser-known
        # Fruit Varieties from Sri Lanka" on 1/7 coverage (it matched the single generic clue),
        # so every grow query became "Lesser-known Fruit Varieties from Sri Lanka <visual clue>"
        # and fetched yet more Sri-Lankan-produce listings — growth made the answer worse. Below
        # the same half-coverage bar the honesty floor uses, we do not trust the leader enough
        # to anchor to it, and grow the bare clues alongside the holistic query instead.
        top_credible = bool(candidates) and (candidates[0].get("coverage") or 0) >= 0.5
        anchor = (candidates[0].get("label") or "").strip()[:120] if top_credible else ""
        grow_queries = [f"{anchor} {m['text']}"[:400] if anchor else m["text"]
                        for m in missing]
        if (pool_thin or not top_credible) and combined:
            # Discovery-friendly bound: clue texts are already ≤400 chars; hold the
            # holistic query to the same cap so an engine query can't balloon.
            grow_queries = [combined[:400]] + grow_queries
        grow_queries = _cooldown_filter(grow_queries, viewer.tenant_id)[:max_grow_queries]
        if not grow_queries:
            grow_note = ("recently grew for these clues — serving current coverage; "
                         "retry after the cooldown for another web pass")
        else:
            grew, growing, fresh_ids, grow_note = await _grow_for_clues(
                grow_queries, viewer, ip, grow_timeout_seconds)
            if grew:
                _cooldown_mark(grow_queries, viewer.tenant_id)
                # Re-run the fan-out ONCE on the now-larger brain, re-score. One round only —
                # bounded latency/cost; anything still landing is flagged via `growing`.
                ret = await _retrieve(attrs, combined, viewer, per_attribute_k)
                candidates = await _score(attrs, ret, top_k)
                still = _unmatched_clues(candidates, attrs)
                logger.info(f"match: grew for {len(grow_queries)} clue(s); "
                            f"{len(still)}/{n_attrs} still unmatched after grow")

    # unmatched_clues reports against the BEST real candidate (pre-filter): "these clues
    # still have no evidence anywhere" — strict filtering below must not distort that.
    unmatched = [m["text"] for m in _unmatched_clues(candidates, attrs)]

    # Strict-mode filter (soft default min_coverage=0 keeps everything): candidates below
    # the caller's coverage bar drop BEFORE the honesty floor. Grow already ran, so a clue
    # the web genuinely can't evidence yields an honest partial/abstention — never a forced
    # match. 1e-9 absorbs the round(…, 3) representation of thresholds like 2/3.
    if min_coverage > 0:
        candidates = [c for c in candidates if c["coverage"] >= min_coverage - 1e-9]

    if fresh_ids:
        for c in candidates:
            if c["node_id"] in fresh_ids:
                c["fresh"] = True     # arrived from the web THIS call

    if not candidates:
        out = {"matched": False, "coverage": "low", "candidates": [],
               "attributes_evaluated": n_attrs, "unmatched_clues": unmatched,
               "message": ("No candidate covered the required fraction of attributes "
                           f"(min_coverage={min_coverage:g}) — lower it or verify the clues."
                           if min_coverage > 0 else
                           "Nothing in the brain matched these attributes.")}
        if grew:
            out["grew"] = True
        if growing:
            out["growing"] = True
        if grow_note:
            out["note"] = grow_note
        return out

    top_cov = candidates[0]["coverage"]
    top_score = candidates[0]["final_score"]
    top_sem = candidates[0].get("semantic_score", 0.0)
    # Honesty floor (run-4 P1a), applied AFTER growing: final_score is normalized within THIS
    # pool (top fused ≈ 1.0 by construction), so garbage nearest-neighbors on absent topics
    # score 0.82+ and 'ok' overclaims. Two ABSOLUTE guards fix it: (1) an entity match must
    # cover AT LEAST HALF its facets — a candidate matching only the generic facet ("2026
    # prices") while missing the distinctive one ("zanzibar spice farm tours") is a different
    # thing sharing vocabulary; (2) the matched facets must clear the same dense-cosine
    # relevance floor the search surface uses. Guard (2) is what actually stops the fake
    # positives — it rejected a synthetic image at semantic 0.39 even with coverage at 0.6 —
    # so relaxing (1) from "more than half" to "at least half" removes a parity artefact
    # without weakening the real defence. Growing adds coverage; it never lowers the match bar.
    # HALF COUNTS (founder, 2026-07-27). This guard used to demand strictly MORE than half,
    # which made the pass mark depend on the PARITY of the clue count: 5 clues needed 3
    # (60%), 6 needed 4 (67%), and an exact tie always lost. Live runs abstained on correct
    # identifications at precisely 2/4 and 3/6 while 3/5 sailed through on the same entity and the
    # same evidence. Half of the clues corroborated is corroboration; the caller's model still
    # receives every candidate and its per-clue evidence either way, and decides for itself.
    low = (top_cov < 0.5) or (top_score < settings.confidence_threshold) \
        or (top_sem < settings.confidence_threshold)
    candidates = _apply_context_budget(candidates, max_context_tokens)
    # Number what actually ships, 1..N, AFTER the budget trim so the sequence is contiguous.
    # Distinct from per_attribute[].rank, which is that node's position within ONE facet's
    # retrieval — this is the candidate's place in the answer.
    for _i, _c in enumerate(candidates, 1):
        _c["rank"] = _i
    out = {
        "matched": bool(candidates) and not low,
        "coverage": "low" if low else "ok",
        "attributes_evaluated": n_attrs,
        "candidates": candidates,
        "message": ("Coverage is thin for these attributes — treat candidates as hints, "
                    "verify via node_context/get_source_raw before concluding.") if low else None,
    }
    if unmatched:
        out["unmatched_clues"] = unmatched
    if grew:
        out["grew"] = True
    if growing:
        out["growing"] = True
    if grow_note:
        out["note"] = grow_note
    return out
