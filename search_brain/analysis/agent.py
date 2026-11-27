"""
Analysis Workbench — LLM RESEARCH layer (paid).

The free workbench (analysis/dataset.py) MEASURES a document set with numpy. This module is the
qualitative + directive half a research analyst adds on top — paid-gated, streamed (glass-box R1),
and always GROUNDED in the actual nodes. Three capabilities, all reusing the numpy widget registry:

  • derive_columns  — "code each document by study-type / stance / region". The LLM reads every node
                      and emits NEW structured columns that re-enter the free engine (cluster / box-plot
                      / pivot BY the coded field). This is the research wedge: LLM as qualitative coder,
                      numpy as the statistician.
  • ask_data        — a research question over the whole set. The LLM PLANS which numeric analyses
                      answer it, runs them (compute_widget), reads the relevant sources, and writes a
                      cited answer. Turns 20 disconnected charts into one analyst.
  • interpret_widget — explain ONE widget's current output in plain research terms, with evidence and
                      explicit uncertainty (names clusters, explains an outlier, reads a correlation).

Everything streams SSE dicts (same shapes as dataset.py) so the frontend paints progress live. Usage is
metered against the plan at the end of each call.
"""
from __future__ import annotations

import asyncio
import json
import re as _re
from typing import Any, AsyncIterator, Optional

from loguru import logger

from models import Viewer
from clients.llm_provider import generate_json, generate_stream
from analysis import dataset as ds
from analysis import ml


async def _meter(plan: Any, total_usage: int) -> None:
    if plan is not None and getattr(plan, "meter", False) and getattr(plan, "tenant_id", None) and total_usage:
        try:
            from billing import record_usage
            await record_usage(plan.tenant_id, total_usage)
        except Exception:
            pass


def _node_lines(ctx: ds.WbContext, ids: list[str], cap: int) -> list[str]:
    rmap = {r["id"]: r for r in ctx.recs}
    out = []
    for i in ids:
        r = rmap.get(i)
        if not r:
            continue
        out.append(f"[{i[:8]}] {r['label']}: {(r['text'] or '')[:cap]}")
    return out


# ===================================================================================================
# 1) Derive columns — LLM qualitative coding → new structured columns that feed the numpy engine
# ===================================================================================================
_DESIGN_SYSTEM = (
    "You design a small CODING SCHEME for a research document set. Given the researcher's request and a "
    "sample of documents, return STRICT JSON {\"columns\":[{\"name\":\"snake_case\",\"description\":\"what "
    "to code\",\"kind\":\"categorical|numeric\",\"allowed_values\":[\"...\"]}]}. Rules: 1-4 columns; "
    "categorical columns MUST list 2-8 mutually-exclusive allowed_values (include \"unknown\"); numeric "
    "columns omit allowed_values. Names short and analysis-friendly. Code only what the documents can "
    "actually support."
)
_CODE_SYSTEM = (
    "You are a careful research coder. For EACH document, assign a value for every column in the SCHEME, "
    "using ONLY the document's content. Categorical values MUST be one of the column's allowed_values "
    "(use \"unknown\" when the text doesn't say). Numeric values are plain numbers (or null). Return "
    "STRICT JSON {\"rows\":[{\"id\":\"<the 8-char id>\",\"values\":{\"<col>\":<value>, ...}}]}. Do not "
    "invent facts; do not skip documents."
)


async def derive_columns(viewer: Viewer, ids: list[str], request: str, plan: Any = None,
                         filter: Optional[dict] = None) -> AsyncIterator[dict[str, Any]]:
    request = (request or "").strip()
    yield {"type": "start", "request": request}
    ctx = await ds.load_context(viewer, ids, filter=filter)
    if not ctx.recs:
        yield {"type": "error", "message": "No accessible nodes to code."}
        yield {"type": "done", "count": 0}
        return
    rec_ids = [r["id"] for r in ctx.recs]
    total_usage = 0

    # --- design the coding scheme ---
    yield {"type": "stage_start", "key": "design", "label": "Designing the coding scheme"}
    sample = _node_lines(ctx, rec_ids[:24], 320)
    schema, u = await generate_json(
        _DESIGN_SYSTEM, f"REQUEST: {request}\n\nSAMPLE DOCUMENTS:\n" + "\n".join(sample),
        max_tokens=500, plan=plan)
    total_usage += (u or {}).get("total", 0)
    columns = (schema or {}).get("columns") if isinstance(schema, dict) else None
    if not columns:
        yield {"type": "error", "message": "Could not design a coding scheme from that request."}
        yield {"type": "done", "count": 0}
        return
    columns = columns[:4]
    col_names = [c.get("name") for c in columns if c.get("name")]
    yield {"type": "schema", "columns": columns}
    yield {"type": "stage_done", "key": "design"}

    # --- code every document in parallel batches ---
    bn = 14
    batches = [rec_ids[i:i + bn] for i in range(0, len(rec_ids), bn)]
    nb = len(batches)
    yield {"type": "stage_start", "key": "code", "label": f"Coding {len(rec_ids)} documents in {nb} batch(es)", "total": nb}
    scheme_txt = json.dumps({"columns": columns})

    async def _do(bids: list[str]):
        lines = _node_lines(ctx, bids, 700)
        user = f"SCHEME:\n{scheme_txt}\n\nDOCUMENTS:\n" + "\n".join(lines)
        out, usage = await generate_json(_CODE_SYSTEM, user, max_tokens=1400, plan=plan)
        return out, usage

    tasks = [asyncio.create_task(_do(b)) for b in batches]
    derived: dict[str, dict[str, Any]] = {c: {} for c in col_names}
    id8 = {i[:8]: i for i in rec_ids}        # map the short id the LLM echoes back → full id
    done = 0
    for fut in asyncio.as_completed(tasks):
        try:
            out, usage = await fut
        except Exception as e:
            logger.warning(f"derive_columns batch failed: {e}")
            done += 1
            yield {"type": "stage_progress", "key": "code", "done": done, "total": nb}
            continue
        total_usage += (usage or {}).get("total", 0)
        for row in (out or {}).get("rows", []) if isinstance(out, dict) else []:
            fid = id8.get(str(row.get("id", ""))[:8])
            if not fid:
                continue
            for col, val in (row.get("values") or {}).items():
                if col in derived and val is not None:
                    derived[col][fid] = val
        done += 1
        yield {"type": "stage_progress", "key": "code", "done": done, "total": nb}
    yield {"type": "stage_done", "key": "code"}

    # --- build metadata (observed values / numeric) + a quick distribution so the UI can chart it now ---
    meta: dict[str, dict] = {}
    coverage: dict[str, int] = {}
    for c in columns:
        name = c.get("name")
        if name not in derived:
            continue
        vals = list(derived[name].values())
        coverage[name] = len(vals)
        kind = c.get("kind") or ("numeric" if all(isinstance(v, (int, float)) for v in vals if v is not None) and vals else "categorical")
        m = {"kind": kind, "description": c.get("description") or ""}
        if kind == "categorical":
            from collections import Counter
            m["values"] = [v for v, _ in Counter(str(v) for v in vals).most_common()]
            m["dist"] = [{"name": v, "count": n} for v, n in Counter(str(v) for v in vals).most_common(12)]
        meta[name] = m

    yield {"type": "columns", "derived": derived, "meta": meta, "coverage": coverage, "total": len(rec_ids)}
    await _meter(plan, total_usage)
    yield {"type": "done", "count": len(rec_ids), "columns": col_names}


# ===================================================================================================
# 2) Ask-the-data — plan which analyses answer the question, run them, then write a cited answer
# ===================================================================================================
# The widget keys the planner may request, with a one-line gloss so it can choose well.
_ASKABLE = {
    "overview": "set size, top domains/clusters, date range",
    "clusters": "k-means clusters of the documents (embeddings) + names + silhouette",
    "keywords": "top TF-IDF terms and entities across the set",
    "topics": "NMF topics with their top words and per-document assignment",
    "relationships": "cluster×cluster link-strength matrix",
    "correlations": "correlations among numeric features (authority, centrality, recency, length, entities, degree)",
    "outliers": "documents far from their cluster centroid (z-scored)",
    "neighbors": "nearest-neighbour documents in embedding space",
    "sentiment": "lexicon sentiment distribution + per-cluster average",
    "communities": "graph communities (label propagation)",
    "distributions": "domain/cluster/origin/modality counts + score histograms + timeline",
    "feature_rank": "which numeric features best separate the clusters (ANOVA F + p-value)",
    "forecast": "trend + short-horizon forecast of document volume over time (Theil-Sen + Holt)",
    "regression": "OLS/logistic regression of one feature on others, with coefficients + p-values",
    "signif": "significance test (t-test / ANOVA / chi-square / correlation) with p-value + effect size",
    "causal": "estimated treatment effect (IPW / matching / diff-in-diff) with balance + assumptions",
    "abtest": "compare two groups (A vs B) across all features, FDR-corrected mean/proportion tests",
}
_PLAN_SYSTEM = (
    "You are a research-analysis planner. Given a QUESTION about a set of documents and the ANALYSES "
    "available, choose the few that actually help answer it. Return STRICT JSON "
    "{\"analyses\":[\"key\", ...],\"read_sources\":true|false,\"rationale\":\"<=1 sentence\"}. Pick at "
    "most 4 analyses. Set read_sources true only when the question needs the documents' actual content "
    "(claims, positions, specifics) rather than structure/statistics."
)
_ANSWER_SYSTEM = (
    "You are a rigorous research analyst. Answer the QUESTION using ONLY the EVIDENCE provided (numeric "
    "analysis results computed over the set + document excerpts). Ground every claim; cite documents by "
    "their [id] label inline. Prefer specifics (names, numbers, clusters) over generalities. State "
    "uncertainty and note when the evidence is thin or the analysis is inconclusive. Never invent "
    "sources or numbers. Use compact GitHub-flavored Markdown."
)


def _summarise_payload(key: str, payload: dict) -> str:
    """Compact, token-cheap serialization of a widget payload for the answer prompt."""
    try:
        if not payload or payload.get("available") is False:
            return f"{key}: (not available for this set)"
        if key == "overview":
            return (f"overview: {payload.get('count')} docs, {payload.get('edges')} edges, "
                    f"{payload.get('clusters')} clusters; top_domains={payload.get('top_domains')}; "
                    f"top_clusters={payload.get('top_clusters')}; dates {payload.get('date_min')}..{payload.get('date_max')}")
        if key == "clusters":
            return f"clusters: k={payload.get('k')} silhouette={payload.get('silhouette')} names={payload.get('names')} sizes={[(s['name'], s['count']) for s in payload.get('sizes', [])]}"
        if key == "keywords":
            return f"keywords: {[t['term'] for t in payload.get('terms', [])[:20]]}; entities={[e['name'] for e in payload.get('entities', [])[:15]]}"
        if key == "topics":
            return "topics: " + " | ".join(f"T{t.get('topic', i)}: {', '.join(t.get('words', [])[:6])}" for i, t in enumerate(payload.get("topics", [])))
        if key == "relationships":
            return f"relationship matrix clusters={payload.get('clusters')} matrix={payload.get('matrix')}"
        if key == "correlations":
            return f"correlations fields={payload.get('fields')} matrix={payload.get('matrix')}"
        if key == "outliers":
            return "outliers (z desc): " + "; ".join(f"{o['label']}[{o['id'][:8]}] z={o['z']} cl={o['cluster']}" for o in payload.get("items", [])[:10])
        if key == "neighbors":
            return f"neighbors available (k={payload.get('k')}, {len(payload.get('nodes', []))} nodes)"
        if key == "sentiment":
            return f"sentiment dist={[(d['name'], d['count']) for d in payload.get('dist', [])]} by_cluster={[(b['name'], b['avg']) for b in payload.get('by_cluster', [])]}"
        if key == "communities":
            return f"communities k={payload.get('k')} sizes={[(s['name'], s['count']) for s in payload.get('sizes', [])]}"
        if key == "distributions":
            return f"distributions domains={payload.get('domain')} clusters={payload.get('cluster')} timeline={payload.get('timeline')}"
        if key == "feature_rank":
            return f"feature_rank grouped_by={payload.get('grouped_by')} items={payload.get('items')}"
        # Statistics & Inference layer — lead with the payload's own honest `interp` one-liner, then the
        # load-bearing numbers, so the answer LLM reads significance/effect/assumptions correctly.
        if key in ("forecast", "regression", "signif", "causal", "abtest"):
            base = f"{key}: {payload.get('interp', '')}"
            if key == "regression":
                base += " coefs=" + json.dumps([{c["name"]: [c["coef"], c["p"], c["sig"]]}
                                                for c in payload.get("coefficients", [])])[:900]
                base += f" fit={payload.get('fit')} warnings={payload.get('diagnostics', {}).get('warnings')}"
            elif key == "signif":
                base += f" result={json.dumps(payload.get('result', {}))[:500]} effect={payload.get('effect')}"
            elif key == "causal":
                base += (f" estimate={payload.get('estimate')} naive={payload.get('naive')} "
                         f"overlap={payload.get('overlap')} warnings={payload.get('assumptions', {}).get('warnings')}")
            elif key == "forecast":
                base += f" trend={payload.get('trend')} forecast={json.dumps(payload.get('forecast', []))[:400]}"
            elif key == "abtest":
                base += (f" numeric_diffs=" + json.dumps([{r["feature"]: [r["diff"], r.get("q"), r.get("sig")]}
                                                          for r in payload.get("numeric", [])])[:800])
            return base[:2000]
        if key == "table":
            # The table IS the whole node set — summarise EVERY row (shape + per-column digest + a sample),
            # never dump+truncate raw JSON (that clipped 88 rows to ~1, so 'interpret' saw a single node).
            from collections import Counter
            rows = payload.get("rows") or []
            cols = payload.get("columns") or (list(rows[0].keys()) if rows else [])
            lines = [f"table: {len(rows)} rows × {len(cols)} columns [{', '.join(map(str, cols))}]"]
            for c in cols:
                vals = [r.get(c) for r in rows if r.get(c) not in (None, "")]
                if not vals:
                    continue
                nums = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
                if nums and len(nums) >= max(3, len(vals) // 2):
                    lines.append(f"  {c}: numeric min={round(min(nums), 3)} mean={round(sum(nums) / len(nums), 3)} "
                                 f"max={round(max(nums), 3)} (n={len(nums)})")
                else:
                    top = Counter(str(v) for v in vals).most_common(6)
                    lines.append(f"  {c}: top={top} (distinct≈{len(set(map(str, vals)))})")
            lc = "label" if "label" in cols else (cols[0] if cols else None)
            if lc:
                lines.append("  sample: " + " | ".join(str(r.get(lc)) for r in rows[:12] if r.get(lc)))
            return "\n".join(lines)[:4000]
    except Exception:
        pass
    return f"{key}: " + json.dumps(payload)[:1600]


async def ask_data(viewer: Viewer, ids: list[str], question: str, plan: Any = None,
                   filter: Optional[dict] = None, derived: Optional[dict] = None,
                   derived_meta: Optional[dict] = None, deep: bool = False) -> AsyncIterator[dict[str, Any]]:
    question = (question or "").strip()
    yield {"type": "start", "question": question}
    # DEEP mode: before analysing, grow the web across targeted sub-queries for THIS question and fold the
    # fresh pages into the set — so ask-the-data can answer questions the selection doesn't already cover
    # (it otherwise only ever reasons over the selected nodes). Glass-box: stream the search stages.
    if deep and question:
        try:
            from analysis import deep_research as dr
            async for ev in dr.grow_evidence(question, viewer, plan):
                if ev.get("type") == "grown":
                    ids = list(dict.fromkeys([str(i) for i in ids] + [str(i) for i in ev.get("ids", [])]))
                else:
                    yield ev
        except Exception as e:
            logger.warning(f"ask_data deep grow failed: {e}")
    ctx = await ds.load_context(viewer, ids, derived=derived, derived_meta=derived_meta, filter=filter)
    if not ctx.recs:
        yield {"type": "token", "text": "No accessible nodes to analyse."}
        yield {"type": "done"}
        return
    rec_ids = [r["id"] for r in ctx.recs]
    total_usage = 0

    # --- plan: which analyses + whether to read sources ---
    yield {"type": "stage_start", "key": "plan", "label": "Choosing analyses"}
    catalog = "\n".join(f"- {k}: {v}" for k, v in _ASKABLE.items())
    plan_out, u = await generate_json(
        _PLAN_SYSTEM, f"QUESTION: {question}\n\nSET SIZE: {len(rec_ids)} documents\n\nAVAILABLE ANALYSES:\n{catalog}",
        max_tokens=300, plan=plan)
    total_usage += (u or {}).get("total", 0)
    chosen = [k for k in ((plan_out or {}).get("analyses") or []) if k in ds.WIDGETS][:4]
    if not chosen:
        chosen = ["overview", "keywords", "clusters"]
    read_sources = bool((plan_out or {}).get("read_sources"))
    yield {"type": "plan", "analyses": chosen, "read_sources": read_sources,
           "rationale": (plan_out or {}).get("rationale", "")}
    yield {"type": "stage_done", "key": "plan"}

    # --- run the chosen numpy analyses over the SAME context (glass-box: announce each) ---
    if key_needs := [k for k in chosen if k in ("relationships", "outliers", "feature_rank", "sentiment")]:
        ds._ensure_km_names(ctx)
    evidence: list[str] = []
    for k in chosen:
        yield {"type": "stage_start", "key": f"run:{k}", "label": f"Running {k}"}
        try:
            payload = ds.WIDGETS[k](ctx, {})
        except Exception as e:
            logger.warning(f"ask_data run '{k}' failed: {e}")
            payload = {"available": False}
        evidence.append(_summarise_payload(k, payload))
        yield {"type": "stage_done", "key": f"run:{k}"}

    # --- optional: read the actual source content for the most relevant documents ---
    if read_sources:
        yield {"type": "stage_start", "key": "read", "label": "Reading the most relevant documents"}
        try:
            picks = rec_ids[:min(len(rec_ids), 18)]
            evidence.append("DOCUMENT EXCERPTS:\n" + "\n".join(_node_lines(ctx, picks, 600)))
        except Exception as e:
            logger.warning(f"ask_data read sources failed: {e}")
        yield {"type": "stage_done", "key": "read"}

    # --- synthesise a cited answer ---
    yield {"type": "stage_start", "key": "answer", "label": "Writing the answer"}
    user = (f"QUESTION: {question}\nSET SIZE: {len(rec_ids)} documents\n\nEVIDENCE:\n" + "\n\n".join(evidence))
    got = False
    try:
        async for ev in generate_stream(_ANSWER_SYSTEM, [{"role": "user", "content": user}],
                                        max_tokens=1400, plan=plan):
            if ev.get("type") == "token":
                got = True
                yield {"type": "token", "text": ev["text"]}
            elif ev.get("type") == "usage":
                total_usage += int(ev.get("total", 0) or 0)
    except Exception as e:
        logger.warning(f"ask_data answer failed: {e}")
    if not got:
        yield {"type": "token", "text": "Could not generate an answer. Try rephrasing."}
    yield {"type": "stage_done", "key": "answer"}
    await _meter(plan, total_usage)
    yield {"type": "done", "count": len(rec_ids)}


# ===================================================================================================
# 3) Interpret one widget — explain its current output in research terms, grounded + uncertainty-aware
# ===================================================================================================
_INTERPRET_SYSTEM = (
    "You explain ONE analysis widget's output to a researcher. Be concrete and useful: say what the "
    "result shows, what stands out (the dominant cluster, the strongest correlation, the clearest "
    "outlier, the notable gap), what it likely MEANS for the research, and one caveat. Ground every "
    "statement in the numbers given; do NOT invent values. 4-8 sentences, plain GitHub-flavored "
    "Markdown, no preamble. If the result is empty/degenerate, say so and why. "
    "When the widget reports STATISTICS (p-values, confidence intervals, effect sizes, coefficients, a "
    "causal estimate), read them HONESTLY: a p-value is about statistical significance, not effect size "
    "or importance; a non-significant result is not proof of no effect; report the effect size and its "
    "magnitude, not just significance; a regression coefficient is association, not proof of cause. For "
    "CAUSAL estimates, state the assumptions and any balance/overlap/parallel-trends warnings in the "
    "payload — the estimate holds ONLY under those assumptions and is not proven causation from "
    "observational documents. Flag low power (small n, wide CIs) when present."
)

_WIDGET_NAME = {
    "overview": "Overview", "clusters": "k-means clusters", "keywords": "TF-IDF keywords & entities",
    "topics": "NMF topics", "relationships": "cluster relationship matrix", "correlations": "feature correlations",
    "outliers": "outliers", "neighbors": "nearest neighbours", "sentiment": "sentiment", "communities": "graph communities",
    "distributions": "distributions", "feature_rank": "feature ranking", "embedding": "embedding map (PCA)",
    "distances": "distance matrix", "hierarchical": "dendrogram", "dbscan": "DBSCAN density clusters",
    "box": "box plots", "violin": "violin plots", "radviz": "radviz", "gmm": "Gaussian mixture",
    "som": "self-organising map", "correspondence": "correspondence analysis",
    # Statistics & Inference layer.
    "forecast": "trend & forecast", "regression": "regression", "signif": "significance test",
    "causal": "causal effect estimate", "abtest": "A/B comparison",
    # Client-computed widgets — the viewer sends a compact payload; these names ground the prompt.
    "scatter": "scatter plot", "pivot": "pivot table (cross-counts)",
    "mosaic": "mosaic plot (100% stacked composition)",
    "sieve": "sieve diagram (observed vs expected under independence)",
    "venn": "Venn overlap diagram",
}


_SELECTION_SYSTEM = (
    "You are a research analyst describing a SPECIFIC SUBSET of documents a user lassoed on an "
    "embedding / PCA scatter — points that sit close together tend to share meaning. Using ONLY the "
    "documents below: (1) EXPLAIN what this group has in COMMON (shared topic, entities, stance, "
    "source/domain) and what makes it distinct from the rest of the set; (2) ANALYSE the structure — "
    "sub-themes, outliers, anything that doesn't belong; (3) EVALUATE the selection — how coherent it "
    "is, how credible and diverse the sources look, and what it's good evidence FOR (and not). End "
    "with one useful next step for the research. 4-7 sentences, plain GitHub-flavored Markdown, no "
    "preamble. If the points have little in common, say so plainly.")
_POINT_SYSTEM = (
    "You are a research analyst. In 1-2 short sentences, say what THIS single document is about and, if "
    "evident, why it might sit where it does on an embedding map (its theme / stance / source). Ground "
    "strictly in the text; do not invent. No preamble, no markdown headers.")


async def interpret_points(viewer: Viewer, ids: list[str], plan: Any = None, *, single: bool = False,
                           question: str = "") -> AsyncIterator[dict[str, Any]]:
    """Interpret a lassoed SUBSET of scatter points (single=False) or ONE hovered point (single=True).
    Grounds strictly on the selected nodes' text — the 'talk specifically about these points' box and
    the always-on hover informer. Paid (LLM)."""
    ids = [str(i) for i in (ids or []) if i]
    ids = ids[:1] if single else ids[:60]
    yield {"type": "start", "key": "point" if single else "selection", "n": len(ids)}
    if not ids:
        yield {"type": "token", "text": "No points selected."}
        yield {"type": "done"}
        return
    try:
        ctx = await ds.load_context(viewer, ids)
    except Exception as e:
        logger.warning(f"interpret_points load failed: {e}")
        ctx = None
    lines = _node_lines(ctx, ids, 480 if single else 220) if ctx else []
    if not lines:
        yield {"type": "token", "text": "Could not read the selected node(s)."}
        yield {"type": "done"}
        return
    kw = ""
    if not single:
        try:
            terms = ml.tfidf_keywords([(r["text"] or "") for r in ctx.recs], top=10)
            if terms:
                kw = "\n\nShared keywords: " + ", ".join(t["term"] for t in terms)
        except Exception:
            kw = ""
    q = f"\n\nThe researcher asks: {question.strip()}" if question.strip() else ""
    head = "DOCUMENT:\n" if single else f"{len(lines)} SELECTED DOCUMENTS (lassoed on the map):\n"
    user = head + "\n".join(lines) + kw + q
    total_usage, got = 0, False
    yield {"type": "stage_start", "key": "interpret",
           "label": "Reading point" if single else "Interpreting selection"}
    try:
        async for ev in generate_stream(_POINT_SYSTEM if single else _SELECTION_SYSTEM,
                                        [{"role": "user", "content": user}],
                                        max_tokens=150 if single else 520, plan=plan):
            if ev.get("type") == "token":
                got = True
                yield {"type": "token", "text": ev["text"]}
            elif ev.get("type") == "usage":
                total_usage += int(ev.get("total", 0) or 0)
    except Exception as e:
        logger.warning(f"interpret_points failed: {e}")
    if not got:
        yield {"type": "token", "text": "Could not interpret right now."}
    yield {"type": "stage_done", "key": "interpret"}
    await _meter(plan, total_usage)
    yield {"type": "done"}


async def interpret_widget(viewer: Viewer, ids: list[str], key: str, payload: dict, plan: Any = None,
                           question: str = "") -> AsyncIterator[dict[str, Any]]:
    # Point / lasso-selection interpretation grounds on the node text directly (no widget payload).
    if key in ("selection", "point"):
        async for ev in interpret_points(viewer, ids, plan, single=(key == "point"), question=question):
            yield ev
        return
    name = _WIDGET_NAME.get(key, key)
    yield {"type": "start", "key": key}
    # If the caller didn't pass the widget payload, recompute it server-side so we always have evidence.
    if not payload:
        try:
            payload = await ds.compute_widget(viewer, ids, key, {})
        except Exception:
            payload = {}
    summary = _summarise_payload(key, payload or {})
    total_usage = 0
    yield {"type": "stage_start", "key": "interpret", "label": f"Interpreting {name}"}
    q = f"\n\nThe researcher specifically asks: {question.strip()}" if question.strip() else ""
    user = f"WIDGET: {name}\n\nRESULT:\n{summary}{q}"
    got = False
    try:
        async for ev in generate_stream(_INTERPRET_SYSTEM, [{"role": "user", "content": user}],
                                        max_tokens=650, plan=plan):
            if ev.get("type") == "token":
                got = True
                yield {"type": "token", "text": ev["text"]}
            elif ev.get("type") == "usage":
                total_usage += int(ev.get("total", 0) or 0)
    except Exception as e:
        logger.warning(f"interpret_widget failed: {e}")
    if not got:
        yield {"type": "token", "text": "Could not interpret this widget right now."}
    yield {"type": "stage_done", "key": "interpret"}
    await _meter(plan, total_usage)
    yield {"type": "done"}


_ADJUST_SYSTEM = (
    "You convert a researcher's natural-language request about recomputing an analysis chart into STRICT JSON "
    "recompute parameters. Return ONLY a JSON object. Allowed keys are listed per request — never invent other "
    "keys; return {} if the request does not map onto them. Meanings: k = number of clusters/groups/topics "
    "(2-30); top = how many terms/words to show (3-200); group_by = one of domain, topic, origin, cluster "
    "(map wordings like 'by website/site/source' to domain, 'by subject/theme' to topic, 'by where it came "
    "from / upload vs web' to origin). For cross-tab charts: rows/cols (pivot & sieve axes), split/by "
    "(mosaic: split = bar categories, by = the colour composition), field (venn: which field's top values "
    "to compare) — each takes ONE categorical field name such as cluster, domain, origin, topic, entities, "
    "or a derived column the user names. For chart SETTINGS (embedding map / scatter): color = what colours "
    "the points, one of cluster, km, comm, topic, dbscan, gmm, sent (map 'k-means'→km, 'communities'→comm, "
    "'sentiment'→sent); proj = the 2-D projection, one of pca, mds, tsne, isomap, lle, spectral; "
    "size = point/dot size in pixels (4-32); x and y = scatter axis fields, one of authority, centrality, "
    "degree, text_len, ent_count, recency, age_days, sentiment (map 'text length'→text_len, 'how recent'→"
    "recency, 'entities count'→ent_count, 'age'→age_days). "
    "For the STATISTICS & INFERENCE charts: outcome = the variable to explain/regress/test (one field "
    "name); predictors = the list of variables to regress ON (array of field names); method = for "
    "regression one of ols, logistic ('logistic/logit/classify'→logistic), for causal one of ipw, match, "
    "did, backdoor ('match/matching'→match, 'diff in diff/difference in differences'→did, 'weighting/ipw'→"
    "ipw); test = for significance one of ttest, anova, chisq, corr ('t test/compare two groups'→ttest, "
    "'compare groups/across groups'→anova, 'chi square/contingency/association'→chisq, 'correlate/relate "
    "x and y'→corr); treatment = the variable that defines the two groups for a causal effect; covariates "
    "= array of variables to adjust for; row_field/col_field = the two categorical fields for a chi-square "
    "table; x/y also serve as the two numeric fields for a correlation; series = what to forecast (the word "
    "'timeline'/'volume' for document counts, else a numeric field name); horizon = how many periods ahead "
    "to forecast (1-24). Field names may be any numeric/metadata/derived column the user names."
)


async def adjust_widget_params(text: str, key: str, allowed: list[str], plan: Any = None) -> dict[str, Any]:
    """LLM fallback for the workbench Adjust bar (paid): map free-form wording onto the widget's
    recompute params. The zero-LLM grammar runs first client-side; this only sees what it rejected."""
    user = f"WIDGET: {key}\nALLOWED PARAMS: {', '.join(allowed)}\nREQUEST: {(text or '').strip()}"
    out, u = await generate_json(_ADJUST_SYSTEM, user, max_tokens=120, plan=plan)
    await _meter(plan, (u or {}).get("total", 0))
    params: dict[str, Any] = {}
    if isinstance(out, dict):
        if "k" in allowed and isinstance(out.get("k"), (int, float)) and not isinstance(out.get("k"), bool):
            params["k"] = max(2, min(30, int(out["k"])))
        if "top" in allowed and isinstance(out.get("top"), (int, float)) and not isinstance(out.get("top"), bool):
            params["top"] = max(3, min(200, int(out["top"])))
        if "group_by" in allowed and str(out.get("group_by") or "").lower() in ("domain", "topic", "origin", "cluster"):
            params["group_by"] = str(out["group_by"]).lower()
        # Cross-tab field params (pivot/sieve rows+cols, mosaic split+by, venn field): a single safe
        # field token — the CLIENT validates it against the widget's actual field list (incl. derived
        # columns, which only the browser knows).
        for _f in ("rows", "cols", "split", "by", "field"):
            if _f in allowed:
                _v = str(out.get(_f) or "").strip().lower()
                if _re.fullmatch(r"[a-z0-9_]{2,24}", _v):
                    params[_f] = _v
        # Chart settings (embedding map / scatter). Enums clamped server-side; the client
        # re-validates against what is actually computed for the dataset.
        if "color" in allowed and str(out.get("color") or "").lower() in (
                "cluster", "km", "comm", "topic", "dbscan", "gmm", "sent"):
            params["color"] = str(out["color"]).lower()
        if "proj" in allowed and str(out.get("proj") or "").lower() in (
                "pca", "mds", "tsne", "isomap", "lle", "spectral"):
            params["proj"] = str(out["proj"]).lower()
        if "size" in allowed and isinstance(out.get("size"), (int, float)) and not isinstance(out.get("size"), bool):
            params["size"] = max(4, min(32, int(out["size"])))
        for _ax in ("x", "y"):
            if _ax in allowed:
                _v = str(out.get(_ax) or "").strip().lower()
                if _re.fullmatch(r"[a-z0-9_]{2,24}", _v):
                    params[_ax] = _v
        # Statistics & Inference params. Field names are single safe tokens (or a small list) — the
        # widget re-validates every one against the numeric/categorical MANIFEST and drops anything
        # out of scope, so the LLM can only ever propose a variable, never reach an arbitrary column.
        for _fld in ("outcome", "treatment", "series", "row_field", "col_field", "time_field"):
            if _fld in allowed:
                _v = str(out.get(_fld) or "").strip().lower()
                if _re.fullmatch(r"[a-z0-9_]{2,32}", _v):
                    params[_fld] = _v
        for _lst in ("predictors", "covariates"):
            if _lst in allowed and isinstance(out.get(_lst), list):
                vals = [str(v).strip().lower() for v in out[_lst]]
                vals = [v for v in vals if _re.fullmatch(r"[a-z0-9_]{2,32}", v)][:12]
                if vals:
                    params[_lst] = vals
        if "method" in allowed and str(out.get("method") or "").lower() in (
                "ols", "logistic", "ipw", "match", "did", "backdoor"):
            params["method"] = str(out["method"]).lower()
        if "test" in allowed and str(out.get("test") or "").lower() in ("ttest", "anova", "chisq", "corr"):
            params["test"] = str(out["test"]).lower()
        if "agg" in allowed and str(out.get("agg") or "").lower() in ("count", "mean", "sum"):
            params["agg"] = str(out["agg"]).lower()
        if "horizon" in allowed and isinstance(out.get("horizon"), (int, float)) and not isinstance(out.get("horizon"), bool):
            params["horizon"] = max(1, min(24, int(out["horizon"])))
        if "date_mode" in allowed and str(out.get("date_mode") or "").lower() in ("content_only", "any"):
            params["date_mode"] = str(out["date_mode"]).lower()
    return params


# ===================================================================================================
# 6) Date recovery (paid) — the LLM reads undated nodes' text and extracts a REAL publication date.
#    Free-tier trends honestly exclude undated nodes; this heals them permanently (persists to
#    sb_qa_nodes + same-source siblings + sb_sources, mirroring scripts/backfill_publish_dates.py).
# ===================================================================================================
_DATE_SYSTEM = (
    "You extract the PUBLICATION date of a document from its text and URL. Return STRICT JSON "
    '{"date":"YYYY-MM-DD"|null,"precision":"day"|"month"}. Rules: only report a date the text/URL '
    "actually states or clearly implies (a dateline, 'published on', a URL like /2024/03/, a "
    "copyright-with-article date). If only month+year are known use day 01 and precision 'month'. "
    'NEVER guess or infer from the topic; when unsure return {"date":null}. No prose.'
)
_ISO_RE = _re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _valid_recovered_date(out: dict) -> Optional[tuple[str, str]]:
    """Strictly validate an LLM-proposed date: ISO shape, real calendar date, sane range, enum
    precision. None = rejected (the node stays honestly undated)."""
    if not isinstance(out, dict):
        return None
    d = str(out.get("date") or "").strip()[:10]
    if not _ISO_RE.match(d):
        return None
    try:
        from datetime import date as _date
        parsed = _date(int(d[:4]), int(d[5:7]), int(d[8:10]))
        if parsed.year < 1900 or parsed > _date.today():
            return None
    except ValueError:
        return None
    prec = str(out.get("precision") or "day").lower()
    return d, ("month" if prec == "month" else "day")


async def recover_dates(viewer: Viewer, ids: list[str], plan: Any = None,
                        cap: int = 30) -> AsyncIterator[dict[str, Any]]:
    """For each undated node in the (permission-scoped) selection, ask the LLM for the publication
    date from the node's own text + URL; persist strictly-validated hits. Streams progress; metered."""
    yield {"type": "start"}
    ctx = await ds.load_context(viewer, ids)
    undated = [r for r in ctx.recs if not r.get("content_date")][:max(1, int(cap))]
    if not undated:
        yield {"type": "done", "recovered": 0, "checked": 0, "still_undated": 0}
        return
    yield {"type": "stage_start", "key": "dates", "label": f"Reading {len(undated)} undated documents",
           "total": len(undated)}
    from database import get_knowledge_pool
    pool = await get_knowledge_pool()
    total_usage = 0
    recovered = 0
    done_n = 0

    async def _one(r: dict):
        nonlocal total_usage, recovered, done_n
        user = f"URL: {r.get('source_url') or '(unknown)'}\n\nTEXT:\n{(r.get('text') or '')[:1800]}"
        try:
            out, u = await generate_json(_DATE_SYSTEM, user, max_tokens=60, plan=plan)
            total_usage += (u or {}).get("total", 0)
        except Exception:
            out = None
        got = _valid_recovered_date(out or {})
        done_n += 1
        if not got:
            return None
        d, prec = got
        try:
            await pool.execute(
                "UPDATE sb_qa_nodes SET content_date=$2::date, content_date_p=$3 "
                "WHERE qa_id=$1::uuid AND content_date IS NULL", r["id"], d, prec)
            await pool.execute(
                """UPDATE sb_qa_nodes SET content_date=$2::date, content_date_p=$3
                   WHERE source_id = (SELECT source_id FROM sb_qa_nodes WHERE qa_id=$1::uuid)
                     AND source_id IS NOT NULL AND content_date IS NULL AND status='active'""",
                r["id"], d, prec)
            await pool.execute(
                """UPDATE sb_sources SET published_date=$2::date
                   WHERE source_id = (SELECT source_id FROM sb_qa_nodes WHERE qa_id=$1::uuid)
                     AND published_date IS NULL""", r["id"], d)
            recovered += 1
            return {"id": r["id"], "date": d, "precision": prec}
        except Exception as e:
            logger.warning(f"recover_dates persist failed for {r['id']}: {e}")
            return None

    bn = 8
    for i in range(0, len(undated), bn):
        results = await asyncio.gather(*[_one(r) for r in undated[i:i + bn]], return_exceptions=True)
        for res in results:
            if isinstance(res, dict):
                yield {"type": "recovered", **res}
        yield {"type": "stage_progress", "key": "dates", "done": done_n, "total": len(undated)}
    await _meter(plan, total_usage)
    yield {"type": "done", "recovered": recovered, "checked": len(undated),
           "still_undated": len(undated) - recovered}


# ===================================================================================================
# 7) AI Present (paid) — a natural-language request becomes a VALIDATED chart spec; the numbers are
#    computed zero-LLM from the columns; the viewer renders the spec dynamically. The LLM only ever
#    PROPOSES {chart, fields, agg}; every name is checked against the manifest before any math runs.
# ===================================================================================================
_PRESENT_SYSTEM = (
    "You are a data-visualisation planner. Given a REQUEST about a dataset and its COLUMNS, choose the "
    "most meaningful single presentation. Return STRICT JSON: "
    '{"chart":"bar"|"line"|"scatter"|"pie"|"heatmap"|"stat"|"table",'
    '"x":"<column|null>","y":"<numeric column|null>","group_by":"<categorical column|null>",'
    '"agg":"count"|"mean"|"sum"|"min"|"max","top":12,"title":"<short title>",'
    '"reason":"<=1 sentence why this form fits"}. '
    "Guidance: totals/comparisons across categories→bar (x=the categorical); change over time→line "
    "(x=a datetime column); relationship between two numerics→scatter; share-of-whole with ≤6 "
    "slices→pie (x=the categorical); two categoricals→heatmap (x + group_by); a single number "
    "('how many…', 'average…')→stat; 'show the rows'→table. Only use column names given. No prose."
)


def _present_compute(ctx: "ds.WbContext", spec: dict) -> dict:
    """Zero-LLM data for a validated spec: group-by aggregation over the shared column helpers — the
    same math whether the rows are nodes or an uploaded table."""
    import numpy as _np
    from collections import Counter as _Counter
    numcols = ds._numeric_columns(ctx)
    catcols = ds._categorical_columns(ctx)
    dtset = set(ds._datetime_columns(ctx)) | (set() if ctx.tabular else {"created_at", "content_date"})
    chart, x, y = spec["chart"], spec.get("x"), spec.get("y")
    gb, agg, top = spec.get("group_by"), spec["agg"], spec["top"]
    n = len(ctx.recs)

    if chart == "stat":
        if y in numcols:
            col = numcols[y]
            val = {"count": float(n), "sum": float(_np.nansum(col)), "min": float(_np.nanmin(col)),
                   "max": float(_np.nanmax(col))}.get(agg, float(_np.nanmean(col)))
            return {"value": round(val, 4), "label": f"{agg} {y}", "n": n}
        return {"value": n, "label": "rows", "n": n}
    if chart == "table":
        return {"rows_hint": True}                      # viewer switches to the existing table pane
    if chart == "scatter" and x in numcols and y in numcols:
        pts = [{"x": round(float(numcols[x][i]), 4), "y": round(float(numcols[y][i]), 4),
                "label": (ctx.recs[i].get("label") or "")[:40]} for i in range(n)]
        return {"points": pts[:2000], "x": x, "y": y}
    if chart == "line" and x in dtset:
        if ctx.tabular and ctx.table:
            dates = ctx.table["dt"].get(x, [])
        else:
            dates = [r.get(x) for r in ctx.recs]
        pairs = [(d, i) for i, d in enumerate(dates) if d]
        if len(pairs) >= 3:
            buckets, gran = ds._bucket_timeline([d for d, _ in pairs])
            keyfn = {"month": lambda d: d[:7], "day": lambda d: d[:10],
                     "hour": lambda d: d[:13].replace("T", " ") + ":00"}[gran]
            if y in numcols:
                agg_map: dict = {}
                for d, i in pairs:
                    agg_map.setdefault(keyfn(d), []).append(float(numcols[y][i]))
                series = [{"period": k, "value": round(sum(v) / len(v) if agg == "mean" else sum(v), 4)}
                          for k, v in sorted(agg_map.items())]
            else:
                series = [{"period": k, "value": float(v)} for k, v in buckets]
            return {"series": series, "granularity": gran, "n_undated": n - len(pairs)}
    if chart == "heatmap" and x in catcols and gb in catcols and x != gb:
        xl, gl = ds._cat_labels(ctx, x), ds._cat_labels(ctx, gb)
        xs = [k for k, _ in _Counter(xl).most_common(12) if k != "—"]
        gs = [k for k, _ in _Counter(gl).most_common(12) if k != "—"]
        xi, gi = {k: i for i, k in enumerate(xs)}, {k: i for i, k in enumerate(gs)}
        M = [[0] * len(xs) for _ in gs]
        for a, b in zip(xl, gl):
            if a in xi and b in gi:
                M[gi[b]][xi[a]] += 1
        return {"rows": gs, "cols": xs, "matrix": M}
    # bar / pie (and any fall-through): aggregate a measure over the best categorical axis
    axis = x if x in catcols else (gb if gb in catcols else None)
    if axis is None and catcols:
        axis = catcols[0]
    if axis:
        labels = ds._cat_labels(ctx, axis)
        vals = numcols.get(y) if y in numcols else None
        buckets: dict = {}
        for i, lab in enumerate(labels):
            if lab in (None, "", "—"):
                continue
            buckets.setdefault(str(lab), []).append(1.0 if vals is None else float(vals[i]))
        rows = []
        for k, vs in buckets.items():
            v = (len(vs) if agg == "count" else sum(vs) if agg == "sum" else min(vs) if agg == "min"
                 else max(vs) if agg == "max" else (sum(vs) / len(vs) if vs else 0.0))
            rows.append({"name": k, "value": round(float(v), 4), "n": len(vs)})
        rows.sort(key=lambda r: r["value"], reverse=True)
        return {"items": rows[:top], "axis": axis, "measure": (y if y in numcols else "count")}
    return {"error": "could not compute a meaningful series from the chosen fields"}


async def present(viewer: Viewer, ids: list[str], question: str, plan: Any = None,
                  dataset_ctx: Optional["ds.WbContext"] = None) -> dict[str, Any]:
    """AI Present: NL request → LLM proposes a chart spec → spec validated against the manifest →
    data computed zero-LLM → the viewer renders the spec dynamically. One small metered call."""
    ctx = dataset_ctx if dataset_ctx is not None else await ds.load_context(viewer, ids)
    if not ctx.recs:
        return {"ok": False, "error": "no accessible rows"}
    numcols = ds._numeric_column_names(ctx)
    catcols = ds._categorical_columns(ctx)
    dtcols = ds._datetime_columns(ctx) or ["content_date", "created_at"]
    cols_desc = (f"numeric: {', '.join(numcols)}\ncategorical: {', '.join(catcols)}\n"
                 f"datetime: {', '.join(dtcols)}\nrows: {len(ctx.recs)}")
    out, u = await generate_json(_PRESENT_SYSTEM,
                                 f"REQUEST: {(question or '').strip()[:400]}\n\nCOLUMNS:\n{cols_desc}",
                                 max_tokens=220, plan=plan)
    await _meter(plan, (u or {}).get("total", 0))
    out = out if isinstance(out, dict) else {}
    # STRICT validation — the LLM proposes, we clamp: enum chart/agg, manifest-checked field names.
    chart = str(out.get("chart") or "bar").lower()
    if chart not in ("bar", "line", "scatter", "pie", "heatmap", "stat", "table"):
        chart = "bar"
    allowed_fields = set(numcols) | set(catcols) | set(dtcols)
    def _fld(k):
        v = out.get(k)
        return str(v) if v in allowed_fields else None
    try:
        top = max(5, min(50, int(out.get("top") or 12)))
    except (TypeError, ValueError):
        top = 12
    agg = str(out.get("agg") or "count").lower()
    spec = {"chart": chart, "x": _fld("x"),
            "y": (str(out.get("y")) if out.get("y") in set(numcols) else None),
            "group_by": _fld("group_by"),
            "agg": (agg if agg in ("count", "mean", "sum", "min", "max") else "count"),
            "title": str(out.get("title") or question or "Presentation")[:90],
            "reason": str(out.get("reason") or "")[:200], "top": top}
    data = _present_compute(ctx, spec)
    return {"ok": "error" not in data, "spec": spec, "data": data}
