"""
Analysis Workbench — dataset builder (Phase 2) + widget registry (LLM-research refactor).

Turns a SET of knowledge-graph nodes (a user's selection / Research Collection) into an analytic
dataset + chart-ready aggregates, computed SERVER-SIDE with numpy (NO LLM). Streamed as SSE so the
frontend renders a LIVE pipeline and paints each chart the instant its block lands (requirement R1 —
never a loading screen). This is the numeric/visualisation half of the Orange replication (R2); the
LLM Insights report is a separate endpoint.

REFACTOR (LLM research layer): the load + every widget's math are now reusable pure functions hung
off a registry, so the paid LLM agent (analysis/agent.py) can:
  • RECOMPUTE one widget with custom params (k, top, eps, group_by, …) — `compute_widget`
  • RE-RUN on a FILTERED subset of the set (authority/date/domain/cluster/entity) — `load_context(filter=)`
  • RE-GROUP / colour by an LLM-DERIVED column it just coded onto the nodes — `load_context(derived=)`
The free streamed pass (`build_dataset_stream`) loads the context ONCE and loops the registry with
default params, so its output is byte-for-byte what it always was — only the plumbing changed.

Stream event shapes (superset, all JSON over SSE `data:`):
  {"type":"stage_start","key":..,"label":..,"total":N?}
  {"type":"stage_progress","key":..,"done":n,"total":N}
  {"type":"result","key":..,"payload":{...}}      # a chart-ready block, emitted mid-run
  {"type":"stage_done","key":..,"ms":ms}
  {"type":"done","count":N}  |  {"type":"error","message":..}
"""
from __future__ import annotations

import asyncio
import math
import time
import uuid as _uuid
from collections import Counter, defaultdict
from datetime import datetime
from typing import Any, AsyncIterator, Callable, Optional
from urllib.parse import urlsplit

import numpy as np
from loguru import logger

from models import Viewer
from graph import edges as edges_mod
from database import get_knowledge_pool
from clients import qdrant_client
from analysis import ml
from analysis import stats


def _host(url: str) -> str:
    try:
        h = (urlsplit(url or "").hostname or "").lower()
        return h[4:] if h.startswith("www.") else h
    except Exception:
        return ""


# Live authority blend — same formula as graph.analytics (origin tier prior + centrality + recency).
# Computed here too so the workbench shows a REAL authority even on freshly-grown nodes the analytics
# worker hasn't persisted yet (the column would still read its 0.5 default). Tier is INVERTED:
# 3=scholarly/accredited (highest), 1=user_public (lowest), 2/NULL=middle. ZERO-LLM.
_AUTH_TIER_PRIOR = {3: 0.8, 1: 0.3}


def _authority(tier: Any, centrality: float, age_days: float) -> float:
    prior = _AUTH_TIER_PRIOR.get(int(tier) if tier is not None else 2, 0.5)
    rec = math.exp(-0.6931 * max(0.0, age_days) / 180.0)
    return round(max(0.0, min(1.0, 0.50 * prior + 0.35 * max(0.0, min(1.0, centrality)) + 0.15 * rec)), 4)


def _age_days(ca: Any) -> float:
    if not isinstance(ca, datetime):
        return 3650.0
    now = datetime.now(ca.tzinfo) if ca.tzinfo else datetime.now()
    return max(0.0, (now - ca).total_seconds() / 86400.0)


def _histogram(values: list[float], bins: int = 10) -> list[dict]:
    vals = [v for v in values if v is not None]
    if not vals:
        return []
    arr = np.asarray(vals, dtype=float)
    counts, edges = np.histogram(arr, bins=bins)
    return [{"x0": round(float(edges[i]), 3), "x1": round(float(edges[i + 1]), 3),
             "count": int(counts[i])} for i in range(len(counts))]


# ===================================================================================================
# Context — the shared per-run state every widget reads. Loaded ONCE, then reused across the registry.
# ===================================================================================================
class WbContext:
    """Everything the widgets need, resolved once: permission-scoped nodes/edges, the per-node feature
    records, node degree, embedding vectors, plus optional LLM-derived columns and an active filter.
    `derived` maps a column name → {node_id: value}; `derived_meta` records its kind (categorical /
    numeric) so the frontend and the group-by logic know how to treat it."""

    def __init__(self, viewer: Viewer, requested_ids: list[str]):
        self.viewer = viewer
        self.requested_ids = requested_ids
        self.nodes: list[dict] = []
        self.edges: list[dict] = []
        self.recs: list[dict] = []
        self.deg: Counter = Counter()
        self.vis_ids: list[str] = []
        self.vecs: dict[str, list[float]] = {}
        self.pts_ids: list[str] = []
        self.dom_c: Counter = Counter()
        self.clu_c: Counter = Counter()
        self.ori_c: Counter = Counter()
        self.mod_c: Counter = Counter()
        self.derived: dict[str, dict[str, Any]] = {}
        self.derived_meta: dict[str, dict] = {}
        self.source_mode: str = "nodes"                   # "nodes" summary text | "full" raw page text
        self.full_text_count: int = 0                     # #nodes whose full page text was loaded (full mode)
        self._km_names: Optional[dict[str, str]] = None   # node → k-means cluster name (lazy, cached)
        # DATA-ANALYSIS mode: the same widgets run over an uploaded TABLE instead of a corpus. When
        # `tabular` is set, the column helpers below read `table` (typed columns) instead of node
        # metadata, and `vecs` holds each ROW's standardized numeric vector (so k-means/PCA/outliers/…
        # cluster rows by their values, exactly as they cluster nodes by embeddings). Built by
        # analysis/tabular.py; the corpus math is untouched. `table` = {num:{name:np}, cat:{name:[str]},
        # dt:{name:[iso]}, n:int, order:[names]}.
        self.tabular: bool = False
        self.table: Optional[dict] = None
        self.n_requested: int = 0     # ids the caller POSTED (incl. dupes/invalid) — the honest "selected"
        self.n_invalid: int = 0       # non-uuid ids dropped at the door (e.g. lasso-caught hull bubbles)

    @property
    def n_total(self) -> int:
        return len(self.recs)

    def Xvecs(self) -> np.ndarray:
        return np.asarray([self.vecs[i] for i in self.pts_ids], dtype=float)


def _matches_filter(r: dict, f: dict, ctx_derived: dict) -> bool:
    """Does a feature record survive the active filter? Filter keys (all optional, AND-combined):
    authority_min/max, recency_min, age_max_days, centrality_min, domains[], clusters[], origins[],
    entities[] (any-of, case-insensitive substring), date_from/date_to (ISO yyyy-mm-dd), ids[],
    col {name,values[]} (match an LLM-derived OR base categorical column)."""
    if not f:
        return True
    if (v := f.get("authority_min")) is not None and r["score"] < float(v):
        return False
    if (v := f.get("authority_max")) is not None and r["score"] > float(v):
        return False
    if (v := f.get("recency_min")) is not None and r["recency"] < float(v):
        return False
    if (v := f.get("age_max_days")) is not None and r["age_days"] > float(v):
        return False
    if (v := f.get("centrality_min")) is not None and r["centrality"] < float(v):
        return False
    if (doms := f.get("domains")):
        if r["domain"] not in set(doms):
            return False
    if (cls := f.get("clusters")):
        if (r["cluster"] or "—") not in set(cls):
            return False
    if (ors := f.get("origins")):
        if (r["origin"] or "—") not in set(ors):
            return False
    if (ents := f.get("entities")):
        hay = " | ".join(r["entities"]).lower()
        if not any(str(e).lower() in hay for e in ents):
            return False
    if (df := f.get("date_from")) and (r["created_at"] or "") < str(df):
        return False
    if (dt := f.get("date_to")) and (r["created_at"] or "9999") > str(dt) + "~":
        return False
    if (ids := f.get("ids")):
        if r["id"] not in set(str(i) for i in ids):
            return False
    if (col := f.get("col")) and isinstance(col, dict) and col.get("name"):
        name, want = col["name"], set(str(x) for x in (col.get("values") or []))
        val = ctx_derived.get(name, {}).get(r["id"])
        if val is None:
            val = r.get(name)
        if want and str(val) not in want:
            return False
    return True


async def load_context(viewer: Viewer, ids: list[str], *, derived: Optional[dict] = None,
                       derived_meta: Optional[dict] = None, filter: Optional[dict] = None,
                       source_mode: str = "nodes") -> WbContext:
    """Resolve the shared analytic context for a node set. Permission-scoped. Optionally attach
    LLM-derived columns (`derived`) and/or restrict to a subset (`filter`) — both let the paid agent
    re-run the whole numeric engine on manipulated data without touching any widget's math.

    `source_mode` chooses the TEXT each node contributes to the text-mining widgets (keywords, topics,
    word-cloud, concordance, text_len, correlations):
      • "nodes" (default) — the terse node summary (answer / hover_sentence). Fast, one row per node.
      • "full"  — the FULL RAW source-page text (fetch_source_texts), so the corpus is the real
        articles/materials behind the nodes, like Orange loading scholarly PDFs. Embeddings stay the
        node-level Voyage vectors either way (the map/cluster geometry is unchanged)."""
    # COUNT HONESTY: dedup (merge/augment paths can repeat ids — SQL ANY() collapses them silently)
    # and drop non-uuid ids (a lasso can catch cluster-hull pseudo-nodes like 'cl:<uuid>', which would
    # otherwise crash the whole run on the ::uuid cast). n_requested = what the user believes selected.
    raw = [str(i) for i in (ids or []) if i]
    ids, n_invalid = [], 0
    for i in dict.fromkeys(raw):
        try:
            _uuid.UUID(i)
            ids.append(i)
        except (ValueError, AttributeError, TypeError):
            n_invalid += 1
    ctx = WbContext(viewer, ids)
    ctx.n_requested = len(raw)
    ctx.n_invalid = n_invalid
    ctx.source_mode = source_mode if source_mode in ("nodes", "full") else "nodes"

    graph = await edges_mod.get_subgraph(viewer, ids)
    nodes, edges = graph["nodes"], graph["edges"]
    vis_ids_all = [n["id"] for n in nodes]
    if not vis_ids_all:
        return ctx

    pool = await get_knowledge_pool()
    rows = await pool.fetch(
        """SELECT qa_id::text AS id, entities, modalities, authority_tier, authority_score,
                  origin, created_at, content_date, content_date_p, answer, hover_sentence
           FROM sb_qa_nodes WHERE qa_id = ANY($1::uuid[])""", vis_ids_all)
    meta = {r["id"]: dict(r) for r in rows}

    derived = derived or {}
    recs_all: list[dict] = []
    for n in nodes:
        m = meta.get(n["id"], {})
        ca = m.get("created_at")
        cen = float(n.get("centrality") or 0.0)
        age = _age_days(ca)
        # Meaningful names everywhere — never surface a bare "—" in charts/legends/tables. A node with
        # no graph cluster falls back to its topic (every node has one), then its domain; labels fall
        # back to topic/domain too. Grouping widgets read these same fields, so groups stay named.
        _topic = (n.get("topic") or "").strip()
        _domain = _host(n.get("source_url") or "")
        r = {
            "id": n["id"], "label": (n.get("label") or "").strip() or _topic or _domain or "untitled",
            "topic": _topic,
            "cluster": (n.get("cluster") or "").strip() or _topic or _domain or "unclustered",
            "cluster_id": n.get("cluster_id") or "",
            "domain": _domain,
            "origin": (m.get("origin") or n.get("origin") or "—"),
            "centrality": cen, "authority_tier": (m.get("authority_tier") or "—"),
            "score": _authority(m.get("authority_tier"), cen, age),
            "recency": round(math.exp(-0.6931 * age / 180.0), 4), "age_days": round(age, 1),
            "entities": list(m.get("entities") or []), "modalities": list(m.get("modalities") or []),
            "created_at": ca.isoformat() if ca else None,
            "content_date": (m.get("content_date").isoformat() if m.get("content_date") else None),
            "content_date_p": m.get("content_date_p"),
            "source_url": n.get("source_url") or "",
            "text": (m.get("answer") or m.get("hover_sentence") or n.get("topic") or n.get("label") or ""),
        }
        for col, mapping in derived.items():            # attach LLM-derived columns as first-class fields
            r[col] = mapping.get(n["id"])
        recs_all.append(r)

    # FULL-PAGE mode: swap each node's terse summary for its full RAW source-page text, so the
    # text-mining widgets analyse the real articles/materials (like Orange over scholarly PDFs). Bounded
    # for memory; nodes with no recoverable page keep their summary. Embeddings are untouched.
    if ctx.source_mode == "full" and vis_ids_all:
        try:
            from graph.nodes import fetch_source_texts
            # live_fetch=True: a node whose page was never archived gets scraped LIVE here and the text
            # is WRITTEN THROUGH to the archive (sb_sources + backfilled source_id) — so opening Full
            # pages actively heals the archive, and the next open is instant for everyone.
            full = await fetch_source_texts(
                vis_ids_all, viewer, per_cap=20000, total_budget=4_000_000,
                max_nodes=len(vis_ids_all), live_fetch=True, live_timeout=12.0)
            got = 0
            for r in recs_all:
                t = (full.get(r["id"]) or "").strip()
                if t:
                    r["text"] = t
                    got += 1
            ctx.full_text_count = got
        except Exception as e:
            logger.warning(f"workbench full-text load failed: {e}")

    # Apply the active filter (subset selection) — then drop edges whose endpoints didn't survive.
    if filter:
        keep = {r["id"] for r in recs_all if _matches_filter(r, filter, derived)}
        recs = [r for r in recs_all if r["id"] in keep]
        edges = [e for e in edges if e["source"] in keep and e["target"] in keep]
        nodes = [n for n in nodes if n["id"] in keep]
    else:
        recs = recs_all

    vis_ids = [r["id"] for r in recs]
    deg: Counter = Counter()
    for e in edges:
        deg[e["source"]] += 1
        deg[e["target"]] += 1

    vecs = await qdrant_client.retrieve_vectors(vis_ids) if vis_ids else {}
    pts_ids = [i for i in vis_ids if i in vecs]

    ctx.nodes, ctx.edges, ctx.recs, ctx.deg = nodes, edges, recs, deg
    ctx.vis_ids, ctx.vecs, ctx.pts_ids = vis_ids, vecs, pts_ids
    ctx.derived, ctx.derived_meta = derived, (derived_meta or {})
    ctx.dom_c = Counter(r["domain"] for r in recs if r["domain"])
    ctx.clu_c = Counter(r["cluster"] for r in recs)
    ctx.ori_c = Counter(r["origin"] for r in recs)
    ctx.mod_c = Counter(m for r in recs for m in (r["modalities"] or ["text"]))
    return ctx


def _group_of(ctx: WbContext, r: dict, params: dict) -> str:
    """The grouping dimension for group-based widgets (relationships / box / violin / sentiment /
    feature-rank). Defaults to the graph cluster; `group_by` can switch it to topic/domain/origin or
    ANY LLM-derived column — which is how a researcher box-plots authority by a stance they just coded."""
    gb = (params or {}).get("group_by") or "cluster"
    if gb == "cluster":
        return r["cluster"] or "—"
    if gb in ("topic", "domain", "origin"):
        return r.get(gb) or "—"
    val = ctx.derived.get(gb, {}).get(r["id"])
    if val is None:
        val = r.get(gb)
    return str(val) if val not in (None, "") else "—"


def _ensure_km_names(ctx: WbContext) -> dict[str, str]:
    """Node → k-means cluster NAME, computed once and cached on the context. Used as the fallback
    grouping for the relationship matrix when the selection has <2 real graph clusters."""
    if ctx._km_names is not None:
        return ctx._km_names
    km: dict[str, str] = {}
    if len(ctx.pts_ids) >= 6:
        try:
            X = ctx.Xvecs()
            k = ml.auto_k(len(ctx.pts_ids))
            labels, _ = ml.kmeans(X, k)
            rmap = {r["id"]: r for r in ctx.recs}
            names: dict[int, str] = {}
            for j in range(k):
                members = [ctx.pts_ids[i] for i in range(len(ctx.pts_ids)) if labels[i] == j]
                lc = Counter(c for m in members
                             if (c := (rmap.get(m, {}).get("cluster") or "").strip()) and c != "—")
                if lc:
                    names[j] = lc.most_common(1)[0][0]
                else:
                    kw = ml.tfidf_keywords([rmap.get(m, {}).get("text") or "" for m in members], top=3)
                    names[j] = ", ".join(t["term"] for t in kw[:3]) or f"cluster {j + 1}"
            km = {ctx.pts_ids[i]: names[int(labels[i])] for i in range(len(ctx.pts_ids))}
        except Exception as e:
            logger.warning(f"workbench kmeans (names) failed: {e}")
    ctx._km_names = km
    return km


# ===================================================================================================
# Widgets — each a pure function (ctx, params) -> payload. Math is verbatim from the original stream.
# ===================================================================================================
def compute_overview(ctx: WbContext, params: dict) -> dict:
    if ctx.tabular and ctx.table:
        t = ctx.table
        kinds = Counter(c["kind"] for c in t["types"])
        return {"tabular": True, "count": t["n"], "columns": len(t["order"]),
                "n_numeric": kinds.get("numeric", 0), "n_categorical": kinds.get("categorical", 0),
                "n_datetime": kinds.get("datetime", 0), "n_text": kinds.get("text", 0),
                "types": t["types"], "name": getattr(ctx, "name", "dataset"),
                "derived_columns": [{"name": k, **(ctx.derived_meta.get(k) or {})} for k in ctx.derived]}
    recs = ctx.recs
    dates = [r["created_at"] for r in recs if r["created_at"]]
    # COVERAGE ledger — the honest counts the header reconciles against: what was requested, what
    # survived permissions/status, what has a vector (geometry widgets), what has a real publish date.
    undated = sum(1 for r in recs if not r.get("content_date"))
    prec = Counter((r.get("content_date_p") or ("" if not r.get("content_date") else "day")) for r in recs)
    return {
        "count": ctx.n_total, "edges": len(ctx.edges), "domains": len(ctx.dom_c), "clusters": len(ctx.clu_c),
        "requested": ctx.n_requested or ctx.n_total, "invalid": ctx.n_invalid,
        "with_vectors": len(ctx.pts_ids), "undated": undated,
        "date_precision": {"day": prec.get("day", 0), "month": prec.get("month", 0), "undated": undated},
        "top_domains": ctx.dom_c.most_common(8), "top_clusters": ctx.clu_c.most_common(8),
        "modalities": ctx.mod_c.most_common(), "date_min": min(dates) if dates else None,
        "date_max": max(dates) if dates else None,
        "derived_columns": [{"name": k, **(ctx.derived_meta.get(k) or {})} for k in ctx.derived]}


def compute_table(ctx: WbContext, params: dict) -> dict:
    if ctx.tabular and ctx.table:
        t = ctx.table
        order = list(t["order"])
        colmap: dict = {}
        for grp in ("num", "cat", "dt", "text"):
            for k, v in (t.get(grp) or {}).items():
                colmap[k] = v
        n = t["n"]
        rows = []
        for i in range(n):
            rec = ctx.recs[i] if i < len(ctx.recs) else {}
            row = {"id": rec.get("id", f"row{i}"), "label": rec.get("label") or f"row {i + 1}"}
            for c in order:
                col = colmap.get(c) or []
                v = col[i] if i < len(col) else None
                row[c] = ("" if v is None or (isinstance(v, float) and v != v) else str(v)[:240])
            rows.append(row)
        return {"columns": ["label"] + order, "rows": rows, "tabular": True}
    recs, deg = ctx.recs, ctx.deg
    cols = ["label", "content", "domain", "cluster", "topic", "origin", "authority", "degree",
            "centrality", "created_at", "entities"]
    cols = cols + list(ctx.derived.keys())          # surface LLM-derived columns in the table too
    table_rows = []
    for r in recs:
        row = {
            "id": r["id"], "label": r["label"],
            "content": (r["text"] or "")[:240], "content_full": r["text"] or "",
            "domain": r["domain"], "cluster": r["cluster"],
            "topic": r["topic"], "origin": r["origin"],
            "authority": round(r["score"], 3), "degree": int(deg.get(r["id"], 0)),
            "centrality": round(r["centrality"], 4), "created_at": (r["created_at"] or "")[:10],
            "entities": ", ".join(r["entities"]),
            "text_len": len(r["text"] or ""), "ent_count": len(r["entities"]), "recency": r["recency"],
            "age_days": r["age_days"]}
        for col in ctx.derived:
            row[col] = r.get(col)
        table_rows.append(row)
    return {"columns": cols, "rows": table_rows}


def _bucket_timeline(dates: list, prefer: str = "month") -> tuple[list[tuple[str, int]], str]:
    """Auto-bucket a list of ISO date/datetime strings into (sorted [(period,count)], granularity).
    Coarsens to month, else day, else hour so a sparse set still yields ≥2 buckets. Shared by the
    Distributions timeline and the Forecast widget (single source of temporal truth)."""
    ds = [d for d in dates if d]
    months = Counter(d[:7] for d in ds)
    if len(months) >= 2:
        return sorted(months.items()), "month"
    days = Counter(d[:10] for d in ds)
    if len(days) >= 2:
        return sorted(days.items()), "day"
    hours = Counter(d[:13].replace("T", " ") + ":00" for d in ds)
    return sorted(hours.items()), "hour"


def compute_distributions(ctx: WbContext, params: dict) -> dict:
    if ctx.tabular and ctx.table:
        t = ctx.table
        num_hists = [{"name": name, "hist": _histogram([v for v in vals if v == v], 10)}
                     for name, vals in t["num"].items()]        # raw (drop NaN) → honest histograms
        cats = [{"name": name, "top": [{"name": k, "count": v} for k, v in Counter(labs).most_common(12)]}
                for name, labs in t["cat"].items()]
        dtcols = list(t["dt"].keys())
        timeline = []
        if dtcols:
            buckets, _g = _bucket_timeline(t["dt"][dtcols[0]])
            timeline = [{"period": k, "count": v} for k, v in buckets]
        return {"tabular": True, "numeric": num_hists, "categorical": cats,
                "timeline": timeline, "time_field": dtcols[0] if dtcols else None}
    recs = ctx.recs
    buckets, _gran = _bucket_timeline([r["created_at"] for r in recs])
    timeline = [{"period": k, "count": v} for k, v in buckets]
    # Published-date timeline (real article dates) alongside the first-seen one — undated counted, not faked.
    pub_dates = [r.get("content_date") for r in recs if r.get("content_date")]
    pub_buckets, _pg = _bucket_timeline(pub_dates) if pub_dates else ([], "month")
    return {
        "domain": [{"name": k, "count": v} for k, v in ctx.dom_c.most_common(12)],
        "cluster": [{"name": k, "count": v} for k, v in ctx.clu_c.most_common(12)],
        "origin": [{"name": k, "count": v} for k, v in ctx.ori_c.most_common()],
        "modality": [{"name": k, "count": v} for k, v in ctx.mod_c.most_common()],
        "score_hist": _histogram([r["score"] for r in recs], 10),
        "centrality_hist": _histogram([r["centrality"] for r in recs], 10),
        "timeline": timeline,
        "timeline_published": [{"period": k, "count": v} for k, v in pub_buckets],
        "n_undated": len(recs) - len(pub_dates)}


def compute_embedding(ctx: WbContext, params: dict) -> dict:
    recs, vecs, pts_ids, n_total = ctx.recs, ctx.vecs, ctx.pts_ids, ctx.n_total
    points: list[dict] = []
    variance: list[float] = []
    if len(pts_ids) >= 3:
        try:
            X = ctx.Xvecs()
            Xc = X - X.mean(axis=0)
            U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
            coords = U[:, :2] * S[:2]
            sv = S ** 2
            variance = [round(float(sv[0] / sv.sum()), 4), round(float(sv[1] / sv.sum()), 4)] if sv.sum() > 0 else []
            rmap = {r["id"]: r for r in recs}
            for idx, i in enumerate(pts_ids):
                r = rmap.get(i, {})
                points.append({"id": i, "label": r.get("label") or "node",
                               "x": round(float(coords[idx, 0]), 4), "y": round(float(coords[idx, 1]), 4),
                               "cluster": r.get("cluster") or "—", "domain": r.get("domain") or ""})
        except Exception as e:
            logger.warning(f"workbench PCA failed: {e}")
    return {"points": points, "variance": variance, "n": len(points), "missing": n_total - len(points)}


def compute_clusters(ctx: WbContext, params: dict) -> dict:
    """k-means over embeddings + silhouette. `params.k` overrides auto-k (LLM/researcher can set it)."""
    recs, vecs, pts_ids = ctx.recs, ctx.vecs, ctx.pts_ids
    payload: dict = {"available": False}
    if len(pts_ids) >= 6:
        try:
            X = ctx.Xvecs()
            k = int(params.get("k") or 0) or ml.auto_k(len(pts_ids))
            k = max(2, min(int(k), len(pts_ids) - 1))
            labels, _ = ml.kmeans(X, k)
            sil_arr = ml.silhouette_samples(X, labels) if len(pts_ids) <= 800 else None
            sil = float(sil_arr.mean()) if sil_arr is not None else None
            sizes = Counter(int(v) for v in labels)
            rmap = {r["id"]: r for r in recs}
            names: dict[int, str] = {}
            for j in range(k):
                members = [pts_ids[i] for i in range(len(pts_ids)) if labels[i] == j]
                lc = Counter(c for m in members
                             if (c := (rmap.get(m, {}).get("cluster") or "").strip()) and c != "—")
                if lc:
                    names[j] = lc.most_common(1)[0][0]
                else:
                    kw = ml.tfidf_keywords([rmap.get(m, {}).get("text") or "" for m in members], top=3)
                    names[j] = ", ".join(t["term"] for t in kw[:3]) or f"cluster {j + 1}"
            ctx._km_names = {pts_ids[i]: names[int(labels[i])] for i in range(len(pts_ids))}
            payload = {
                "available": True, "k": int(k),
                "silhouette": (round(sil, 3) if sil is not None else None),
                "names": [names.get(j, f"cluster {j + 1}") for j in range(k)],
                "sizes": [{"name": f"{names.get(j, 'cluster')} ({j + 1})", "count": int(sizes.get(j, 0))} for j in range(k)],
                "assign": [{"id": pts_ids[i], "km": int(labels[i])} for i in range(len(pts_ids))],
                "silhouette_samples": ([{"id": pts_ids[i], "km": int(labels[i]),
                                         "name": names.get(int(labels[i]), f"cluster {int(labels[i]) + 1}"),
                                         "s": round(float(sil_arr[i]), 3)} for i in range(len(pts_ids))]
                                       if sil_arr is not None else [])}
        except Exception as e:
            logger.warning(f"workbench kmeans failed: {e}")
    return payload


def compute_keywords(ctx: WbContext, params: dict) -> dict:
    recs = ctx.recs
    top = max(5, min(int(params.get("top") or 40), 100))
    ent_c = Counter(e for r in recs for e in (r["entities"] or []))
    return {"terms": ml.tfidf_keywords([r["text"] for r in recs], top=top),
            "entities": [{"name": k, "count": v} for k, v in ent_c.most_common(30)]}


def compute_relationships(ctx: WbContext, params: dict) -> dict:
    recs, edges = ctx.recs, ctx.edges
    gb = (params or {}).get("group_by")
    if gb and gb != "cluster":
        clab = {r["id"]: _group_of(ctx, r, params) for r in recs}
    else:
        graph_groups = {c for r in recs if (c := (r["cluster"] or "").strip()) and c != "—"}
        km = ctx._km_names if ctx._km_names is not None else _ensure_km_names(ctx)
        if len(graph_groups) >= 2 or not km:
            clab = {r["id"]: (r["cluster"] or "—") for r in recs}
        else:
            clab = {r["id"]: (km.get(r["id"]) or "—") for r in recs}
    cnames = [c for c, _ in Counter(clab.values()).most_common()]
    cidx = {c: i for i, c in enumerate(cnames)}
    M = [[0.0] * len(cnames) for _ in range(len(cnames))]
    for e in edges:
        cs, ct = clab.get(e["source"]), clab.get(e["target"])
        if cs in cidx and ct in cidx:
            w = float(e.get("score") or 0.0)
            M[cidx[cs]][cidx[ct]] += w
            if cs != ct:
                M[cidx[ct]][cidx[cs]] += w
    return {"clusters": cnames, "matrix": [[round(v, 3) for v in row] for row in M]}


def _feat_matrix(ctx: WbContext) -> tuple[list[str], np.ndarray]:
    if ctx.tabular and ctx.table:
        nc = _numeric_columns(ctx)                         # mean-imputed numerics (+ derived)
        names = list(nc.keys())
        if not names:
            return [], np.empty((len(ctx.recs), 0))
        return names, np.column_stack([nc[n] for n in names])
    recs, deg = ctx.recs, ctx.deg
    fnames = ["authority", "centrality", "recency", "text_len", "entities", "degree"]
    M = np.array([[r["score"], r["centrality"], r["recency"], len(r["text"]),
                   len(r["entities"]), deg.get(r["id"], 0)] for r in recs], dtype=float)
    return fnames, M


def _to_float(v) -> float:
    """Coerce an LLM-coded / metadata value to float, else NaN (kept out of the math cleanly)."""
    try:
        if v is None or v == "":
            return float("nan")
        return float(v)
    except Exception:
        return float("nan")


# ── Variable manifest — the SINGLE source of truth for what the inference widgets (regression /
# significance / causal / A-B / forecast) may read. Every widget echoes this manifest to the client so
# the pickers render straight from server capability and can never desync; LLM-derived columns appear
# automatically. SECURITY: a variable name is only ever a KEY into these dicts — never a SQL identifier,
# attribute, or eval target. Anything not in the manifest is dropped, so a caller/LLM can't reach an
# out-of-scope column.
_sentiment_cache: dict = {}


def _numeric_columns(ctx: WbContext) -> dict:
    """name → aligned float vector over ctx.recs. Base metadata numerics + any LLM-derived kind==numeric.
    In DATA mode the numerics are the uploaded table's numeric columns (+ any LLM-coded numeric column)."""
    if ctx.tabular and ctx.table:
        cols = {}
        for n, v in ctx.table["num"].items():
            a = np.asarray(v, dtype=float)                 # mean-impute missing so t-test/ANOVA/OLS stay clean
            finite = a[np.isfinite(a)]
            cols[n] = np.where(np.isfinite(a), a, float(finite.mean()) if finite.size else 0.0)
        for c, meta in (ctx.derived_meta or {}).items():
            if (meta or {}).get("kind") == "numeric" and c in (ctx.derived or {}):
                cols[c] = np.array([_to_float((ctx.derived.get(c) or {}).get(r["id"])) for r in ctx.recs], dtype=float)
        return cols
    recs, deg = ctx.recs, ctx.deg
    cols: dict = {
        "authority": np.array([r["score"] for r in recs], dtype=float),
        "centrality": np.array([r["centrality"] for r in recs], dtype=float),
        "recency": np.array([r["recency"] for r in recs], dtype=float),
        "text_len": np.array([float(len(r["text"])) for r in recs], dtype=float),
        "entities": np.array([float(len(r["entities"])) for r in recs], dtype=float),
        "degree": np.array([float(deg.get(r["id"], 0)) for r in recs], dtype=float),
        "age_days": np.array([float(r.get("age_days") or 0.0) for r in recs], dtype=float),
        "sentiment": np.array([ml.sentiment_score(r["text"]) for r in recs], dtype=float),
    }
    for c, meta in (ctx.derived_meta or {}).items():
        if (meta or {}).get("kind") == "numeric" and c in (ctx.derived or {}):
            cols[c] = np.array([_to_float((ctx.derived.get(c) or {}).get(r["id"])) for r in recs], dtype=float)
    return cols


def _categorical_columns(ctx: WbContext) -> list:
    if ctx.tabular and ctx.table:
        out = list(ctx.table["cat"].keys())
        for c, meta in (ctx.derived_meta or {}).items():
            if (meta or {}).get("kind") == "categorical" and c in (ctx.derived or {}):
                out.append(c)
        return out
    base = ["cluster", "domain", "origin", "topic", "authority_tier"]
    out = list(base)
    for c, meta in (ctx.derived_meta or {}).items():
        if (meta or {}).get("kind") == "categorical" and c in (ctx.derived or {}):
            out.append(c)
    return out


def _cat_labels(ctx: WbContext, name: str) -> list:
    """String labels for a categorical column, aligned to ctx.recs. Reuses derived columns."""
    if ctx.tabular and ctx.table and name in ctx.table["cat"]:
        return [str(v) if v not in (None, "") else "—" for v in ctx.table["cat"][name]]
    recs = ctx.recs
    if name in (ctx.derived or {}):
        return [(str(v) if (v := (ctx.derived.get(name) or {}).get(r["id"])) not in (None, "") else "—")
                for r in recs]
    return [str(r.get(name) or "—") for r in recs]


def _datetime_columns(ctx: WbContext) -> list:
    return list(ctx.table["dt"].keys()) if (ctx.tabular and ctx.table) else []


def _numeric_column_names(ctx: WbContext) -> list:
    """The numeric manifest KEYS only — cheap (no sentiment pass), so streamed widgets can echo the
    picker manifest without materializing every vector."""
    if ctx.tabular and ctx.table:
        names = list(ctx.table["num"].keys())
    else:
        names = ["authority", "centrality", "recency", "text_len", "entities", "degree", "age_days", "sentiment"]
    for c, meta in (ctx.derived_meta or {}).items():
        if (meta or {}).get("kind") == "numeric" and c in (ctx.derived or {}):
            names.append(c)
    return names


def _column_manifest(ctx: WbContext) -> dict:
    return {"numeric": _numeric_column_names(ctx), "categorical": _categorical_columns(ctx)}


def compute_correlations(ctx: WbContext, params: dict) -> dict:
    recs = ctx.recs
    fnames, Mraw = _feat_matrix(ctx)
    corr: list = []
    pvals: list = []
    n = len(recs)
    if n >= 3:
        try:
            with np.errstate(invalid="ignore", divide="ignore"):
                C = np.nan_to_num(np.corrcoef(Mraw, rowvar=False))
            C = np.atleast_2d(C)
            corr = [[round(float(x), 3) for x in row] for row in C]
            # Significance of each pairwise Pearson r: t = r·√((n−2)/(1−r²)), two-tailed. Self-reading —
            # the heatmap can now star the cells that actually clear a threshold (requirement: on-screen sig).
            df = n - 2
            for i in range(C.shape[0]):
                row = []
                for j in range(C.shape[1]):
                    r = max(-0.999999, min(0.999999, float(C[i, j])))
                    if i == j or df <= 0:
                        row.append(0.0 if i == j else None)
                    else:
                        t = r * math.sqrt(df / (1.0 - r * r))
                        row.append(round(stats.t_two_p(t, df), 5))
                pvals.append(row)
        except Exception as e:
            logger.warning(f"workbench corr failed: {e}")
    return {"fields": fnames, "matrix": corr, "pvalues": pvals, "n": n, "alpha": 0.05}


def compute_topics(ctx: WbContext, params: dict) -> dict:
    recs = ctx.recs
    k = params.get("k")
    k = int(k) if k else None
    tp, tassign = ml.topics([r["text"] for r in recs], k=k)
    tmap = [{"id": recs[i]["id"], "topic": tassign[i]} for i in range(len(recs))] if tassign else []
    return {"topics": tp, "assign": tmap}


def compute_communities(ctx: WbContext, params: dict) -> dict:
    vis_ids, edges = ctx.vis_ids, ctx.edges
    lab = ml.label_propagation(vis_ids, [(e["source"], e["target"], float(e.get("score") or 1.0)) for e in edges])
    csz = Counter(lab.values())
    return {"k": len(csz), "sizes": [{"name": f"community {c + 1}", "count": int(v)} for c, v in sorted(csz.items())],
            "assign": [{"id": i, "c": int(lab[i])} for i in vis_ids]}


def compute_distances(ctx: WbContext, params: dict) -> dict:
    recs, vecs, pts_ids = ctx.recs, ctx.vecs, ctx.pts_ids
    payload: dict = {"available": False}
    if len(pts_ids) >= 3:
        rmap2 = {r["id"]: r for r in recs}
        ordered = sorted(pts_ids, key=lambda i: (rmap2.get(i, {}).get("cluster") or ""))
        cap = min(len(ordered), 70)
        sids = ordered[:cap]
        Xs = np.asarray([vecs[i] for i in sids], dtype=float)
        Xn = Xs / (np.linalg.norm(Xs, axis=1, keepdims=True) + 1e-9)
        Dm = 1.0 - (Xn @ Xn.T)
        payload = {"available": True, "n": cap, "capped": len(pts_ids) > cap,
                   "labels": [(rmap2.get(i, {}).get("label") or "node")[:18] for i in sids],
                   "matrix": [[round(float(x), 3) for x in row] for row in Dm]}
    return payload


def compute_hierarchical(ctx: WbContext, params: dict) -> dict:
    recs, vecs, pts_ids = ctx.recs, ctx.vecs, ctx.pts_ids
    tree = None
    if 3 <= len(pts_ids) <= 110:
        try:
            rmap3 = {r["id"]: r for r in recs}
            Xh = ctx.Xvecs()
            tree = ml.dendrogram(Xh, [(rmap3.get(i, {}).get("label") or "node") for i in pts_ids])
        except Exception as e:
            logger.warning(f"workbench dendrogram failed: {e}")
    return {"tree": tree, "n": len(pts_ids), "capped": len(pts_ids) > 110}


def _proj(ctx: WbContext, fn: Callable, cap: int, **kw) -> dict:
    pts_ids = ctx.pts_ids
    pp: list = []
    if 4 <= len(pts_ids) <= cap:
        try:
            Y = fn(ctx.Xvecs(), **kw)
            pp = [{"id": pts_ids[i], "x": round(float(Y[i, 0]), 4), "y": round(float(Y[i, 1]), 4)}
                  for i in range(len(pts_ids))]
        except Exception as e:
            logger.warning(f"workbench projection failed: {e}")
    return {"points": pp}


def compute_proj_mds(ctx: WbContext, params: dict) -> dict:
    return _proj(ctx, ml.mds, 600)


def compute_proj_tsne(ctx: WbContext, params: dict) -> dict:
    return _proj(ctx, ml.tsne, 400)


def compute_dbscan(ctx: WbContext, params: dict) -> dict:
    pts_ids = ctx.pts_ids
    db: dict = {"available": False}
    if 4 <= len(pts_ids) <= 500:
        try:
            Xd = ctx.Xvecs()
            eps_in = params.get("eps")
            dl, eps = ml.dbscan(Xd, eps=float(eps_in) if eps_in else None)
            db = {"available": True, "k": len({int(x) for x in dl if x >= 0}),
                  "noise": int((dl < 0).sum()), "eps": round(eps, 3),
                  "assign": [{"id": pts_ids[i], "c": int(dl[i])} for i in range(len(pts_ids))]}
        except Exception as e:
            logger.warning(f"workbench dbscan failed: {e}")
    return db


def _grouped_feats(ctx: WbContext, params: dict, limit: int) -> tuple[list[str], dict]:
    """Group records by the active group dimension (cluster by default, or any column via group_by)."""
    grp: dict = defaultdict(list)
    for r in ctx.recs:
        grp[_group_of(ctx, r, params)].append(r)
    names = [c for c, _ in Counter(_group_of(ctx, r, params) for r in ctx.recs).most_common(limit)]
    return names, grp


def compute_box(ctx: WbContext, params: dict) -> dict:
    deg = ctx.deg
    bcn, grp = _grouped_feats(ctx, params, 12)
    feats = {"authority": lambda r: r["score"], "centrality": lambda r: r["centrality"],
             "recency": lambda r: r["recency"], "text_len": lambda r: float(len(r["text"])),
             "entities": lambda r: float(len(r["entities"])), "degree": lambda r: float(deg.get(r["id"], 0))}
    bx: dict = {}
    for fn, g in feats.items():
        rows = []
        for c in bcn:
            vals = [float(g(r)) for r in grp[c]]
            if vals:
                q = np.percentile(vals, [0, 25, 50, 75, 100])
                rows.append([round(float(x), 3) for x in q])
            else:
                rows.append([0, 0, 0, 0, 0])
        bx[fn] = rows
    return {"clusters": bcn, "features": list(feats.keys()), "data": bx}


def compute_outliers(ctx: WbContext, params: dict) -> dict:
    recs, vecs, pts_ids = ctx.recs, ctx.vecs, ctx.pts_ids
    payload: dict = {"available": False}
    if len(pts_ids) >= 5:
        try:
            Xo = ctx.Xvecs()
            rmo = {r["id"]: r for r in recs}
            ci = defaultdict(list)
            for idx, i in enumerate(pts_ids):
                ci[rmo.get(i, {}).get("cluster") or "—"].append(idx)
            dvec = np.zeros(len(pts_ids))
            for _c, idxs in ci.items():
                cen = Xo[idxs].mean(0)
                for idx in idxs:
                    dvec[idx] = float(np.linalg.norm(Xo[idx] - cen))
            mu, sd = float(dvec.mean()), float(dvec.std()) or 1.0
            z = (dvec - mu) / sd
            order = list(np.argsort(z)[::-1][:30])
            payload = {"available": True, "items": [{
                "id": pts_ids[idx], "label": rmo.get(pts_ids[idx], {}).get("label") or "node",
                "z": round(float(z[idx]), 2), "cluster": rmo.get(pts_ids[idx], {}).get("cluster") or "—",
                "domain": rmo.get(pts_ids[idx], {}).get("domain") or ""} for idx in order if z[idx] > 0]}
        except Exception as e:
            logger.warning(f"workbench outliers failed: {e}")
    return payload


def compute_neighbors(ctx: WbContext, params: dict) -> dict:
    recs, vecs, pts_ids = ctx.recs, ctx.vecs, ctx.pts_ids
    payload: dict = {"available": False}
    if 3 <= len(pts_ids) <= 400:
        try:
            Xk = ctx.Xvecs()
            Xn = Xk / (np.linalg.norm(Xk, axis=1, keepdims=True) + 1e-9)
            S = Xn @ Xn.T
            np.fill_diagonal(S, -1.0)
            rmk = {r["id"]: r for r in recs}
            K = min(8, len(pts_ids) - 1)
            nbr = {}
            for idx, i in enumerate(pts_ids):
                top = np.argsort(S[idx])[::-1][:K]
                nbr[i] = [{"id": pts_ids[j], "label": rmk.get(pts_ids[j], {}).get("label") or "node",
                           "sim": round(float(S[idx][j]), 3)} for j in top]
            payload = {"available": True, "k": K,
                       "nodes": [{"id": i, "label": rmk.get(i, {}).get("label") or "node"} for i in pts_ids],
                       "neighbors": nbr}
        except Exception as e:
            logger.warning(f"workbench neighbors failed: {e}")
    return payload


def compute_sentiment(ctx: WbContext, params: dict) -> dict:
    recs = ctx.recs
    pol = {r["id"]: ml.sentiment_score(r["text"]) for r in recs}
    pos = sum(1 for v in pol.values() if v > 0.05)
    neg = sum(1 for v in pol.values() if v < -0.05)
    neu = len(pol) - pos - neg
    cl_pol = defaultdict(list)
    for r in recs:
        cl_pol[_group_of(ctx, r, params)].append(pol[r["id"]])
    by_cluster = [{"name": c, "avg": round(float(np.mean(v)), 3)} for c, v in
                  sorted(cl_pol.items(), key=lambda kv: -len(kv[1]))[:12]]
    return {
        "dist": [{"name": "positive", "count": pos}, {"name": "neutral", "count": neu}, {"name": "negative", "count": neg}],
        "by_cluster": by_cluster, "assign": [{"id": i, "p": pol[i]} for i in pol]}


def compute_radviz(ctx: WbContext, params: dict) -> dict:
    recs, deg = ctx.recs, ctx.deg
    rv: dict = {"available": False}
    if len(recs) >= 4:
        try:
            rfn, Mr = _feat_matrix(ctx)
            P, anch = ml.radviz(Mr, rfn)
            rv = {"available": True,
                  "anchors": [{"name": rfn[i], "x": round(float(anch[i, 0]), 4), "y": round(float(anch[i, 1]), 4)} for i in range(len(rfn))],
                  "points": [{"id": recs[i]["id"], "label": recs[i]["label"],
                              "x": round(float(P[i, 0]), 4), "y": round(float(P[i, 1]), 4),
                              "cluster": recs[i]["cluster"] or "—"} for i in range(len(recs))]}
        except Exception as e:
            logger.warning(f"workbench radviz failed: {e}")
    return rv


def compute_proj_isomap(ctx: WbContext, params: dict) -> dict:
    kk = min(10, max(1, len(ctx.pts_ids) - 1))
    return _proj(ctx, ml.isomap, 400, dims=2, k=kk) if len(ctx.pts_ids) >= 6 else {"points": []}


def compute_proj_lle(ctx: WbContext, params: dict) -> dict:
    kk = min(10, max(1, len(ctx.pts_ids) - 1))
    return _proj(ctx, ml.lle, 600, dims=2, k=kk) if len(ctx.pts_ids) >= 6 else {"points": []}


def compute_proj_spectral(ctx: WbContext, params: dict) -> dict:
    kk = min(10, max(1, len(ctx.pts_ids) - 1))
    return _proj(ctx, ml.spectral_embed, 600, dims=2, k=kk) if len(ctx.pts_ids) >= 6 else {"points": []}


def compute_gmm(ctx: WbContext, params: dict) -> dict:
    pts_ids = ctx.pts_ids
    gm: dict = {"available": False}
    if len(pts_ids) >= 6:
        try:
            Xg = ctx.Xvecs()
            gk = int(params.get("k") or 0) or ml.auto_k(len(pts_ids))
            gk = max(2, min(gk, len(pts_ids) - 1))
            glabels, _ = ml.gmm(Xg, gk)
            gsz = Counter(int(v) for v in glabels)
            gm = {"available": True, "k": int(len({int(v) for v in glabels})),
                  "sizes": [{"name": f"mixture {c + 1}", "count": int(v)} for c, v in sorted(gsz.items())],
                  "assign": [{"id": pts_ids[i], "c": int(glabels[i])} for i in range(len(pts_ids))]}
        except Exception as e:
            logger.warning(f"workbench gmm failed: {e}")
    return gm


def compute_som(ctx: WbContext, params: dict) -> dict:
    recs, pts_ids = ctx.recs, ctx.pts_ids
    payload: dict = {"available": False}
    if 6 <= len(pts_ids) <= 600:
        try:
            Xs = ctx.Xvecs()
            g = max(3, min(8, int(round(len(pts_ids) ** 0.5 / 1.5))))
            bmu, g = ml.som(Xs, g=g)
            rms = {r["id"]: r for r in recs}
            cells: dict = {}
            for i in range(len(pts_ids)):
                cell = int(bmu[i]); gx, gy = divmod(cell, g)
                cells.setdefault(cell, {"gx": gx, "gy": gy, "count": 0, "labels": []})
                cells[cell]["count"] += 1
                if len(cells[cell]["labels"]) < 6:
                    cells[cell]["labels"].append((rms.get(pts_ids[i], {}).get("label") or "node")[:30])
            payload = {"available": True, "g": int(g), "cells": list(cells.values())}
        except Exception as e:
            logger.warning(f"workbench som failed: {e}")
    return payload


def compute_feature_rank(ctx: WbContext, params: dict) -> dict:
    recs = ctx.recs
    payload: dict = {"available": False}
    if len(recs) >= 4:
        try:
            ffn, Mf = _feat_matrix(ctx)
            flabels = [_group_of(ctx, r, params) for r in recs]
            ranks = ml.feature_rank(Mf, flabels, ffn)
            # Attach the ANOVA-F p-value + η² per feature (both derivable from F and the group dfs:
            # p = F_sf(F, dfb, dfw); η² = dfb·F / (dfb·F + dfw)). Turns the bare F ranking into an
            # inferential one — which separations are real, and how large.
            ug = sorted({l for l in flabels if l != "—"})
            grouped = len(ug) >= 2
            if grouped:
                dfb, dfw = len(ug) - 1, len(flabels) - len(ug)
                for it in ranks:
                    F = float(it.get("f") or 0.0)
                    if dfw > 0 and F > 0:
                        it["p"] = round(stats.f_sf(F, dfb, dfw), 5)
                        it["eta_sq"] = round(dfb * F / (dfb * F + dfw), 4)
                        it["sig"] = stats.stars(it["p"])
                    else:
                        it["p"], it["eta_sq"], it["sig"] = None, None, ""
            payload = {"available": True, "items": ranks, "n_groups": len(ug),
                       "grouped_by": ((params or {}).get("group_by") or "graph cluster")
                       if grouped else "variance", "inferential": grouped}
        except Exception as e:
            logger.warning(f"workbench feature_rank failed: {e}")
    return payload


def compute_correspondence(ctx: WbContext, params: dict) -> dict:
    recs = ctx.recs
    payload: dict = {"available": False}
    try:
        rdoms = [d for d, _ in ctx.dom_c.most_common(12) if d]
        rclus = [c for c, _ in ctx.clu_c.most_common(12) if c]
        if len(rdoms) >= 2 and len(rclus) >= 2:
            di = {d: i for i, d in enumerate(rdoms)}
            ci = {c: i for i, c in enumerate(rclus)}
            Cm = np.zeros((len(rdoms), len(rclus)))
            for r in recs:
                if r["domain"] in di and r["cluster"] in ci:
                    Cm[di[r["domain"]], ci[r["cluster"]]] += 1
            if Cm.sum() > 0:
                rp, cp = ml.correspondence(Cm)
                # Test whether the domain×cluster association is real (χ² of independence) — the biplot
                # shows structure; the test says whether that structure beats chance, with Cramér's V.
                chi = stats.chi2_independence(Cm.tolist())
                payload = {"available": True,
                           "rows": [{"name": rdoms[i], "x": round(float(rp[i, 0]), 4), "y": round(float(rp[i, 1]), 4)} for i in range(len(rdoms))],
                           "cols": [{"name": rclus[i], "x": round(float(cp[i, 0]), 4), "y": round(float(cp[i, 1]), 4)} for i in range(len(rclus))],
                           "test": {"chi2": chi.get("chi2"), "df": chi.get("df"), "p": chi.get("p"),
                                    "cramers_v": chi.get("cramers_v"), "low_expected": chi.get("low_expected")}
                           if chi.get("available") else None}
    except Exception as e:
        logger.warning(f"workbench correspondence failed: {e}")
    return payload


def compute_violin(ctx: WbContext, params: dict) -> dict:
    recs, deg = ctx.recs, ctx.deg
    vio: dict = {"available": False}
    try:
        vfeats = {"authority": lambda r: r["score"], "centrality": lambda r: r["centrality"],
                  "recency": lambda r: r["recency"], "text_len": lambda r: float(len(r["text"])),
                  "entities": lambda r: float(len(r["entities"])), "degree": lambda r: float(deg.get(r["id"], 0))}
        vcn, vgrp = _grouped_feats(ctx, params, 10)
        vdata: dict = {}
        for fn, g in vfeats.items():
            allv = [float(g(r)) for r in recs]
            lo, hi = (min(allv), max(allv)) if allv else (0.0, 1.0)
            if hi <= lo:
                hi = lo + 1.0
            grid = np.linspace(lo, hi, 24)
            series = []
            for c in vcn:
                vals = [float(g(r)) for r in vgrp.get(c, [])]
                dens = ml.kde_curve(vals, grid)
                mx = float(dens.max()) or 1.0
                series.append({"cluster": c, "x": [round(float(x), 4) for x in grid],
                               "y": [round(float(y / mx), 4) for y in dens]})
            vdata[fn] = series
        vio = {"available": True, "clusters": vcn, "features": list(vfeats.keys()), "data": vdata}
    except Exception as e:
        logger.warning(f"workbench violin failed: {e}")
    return vio


# ─────────────────────────────────────────────────────────────────────────────
# Inference widgets (Statistics & Inference layer) — regression / significance / causal / forecast /
# A-B. All pure numpy via analysis/stats.py. Recompute-only (need variable choice) EXCEPT forecast,
# which auto-streams on the document-volume timeline. Every payload echoes the column manifest (so the
# client renders pickers from server capability) and a self-reading `interp` one-liner. SECURITY: every
# outcome/predictor/group/treatment name is validated against the manifest before it reaches the math.
# ─────────────────────────────────────────────────────────────────────────────

def _sig(p, alpha: float = 0.05) -> bool:
    """True iff p is a real value below alpha. NB: a strong p rounds to 0.0, which is FALSY — so
    `p or 1` would wrongly read as non-significant. Always test None explicitly."""
    return p is not None and float(p) < alpha


def _vif(X: np.ndarray, names: list) -> list:
    """Variance-inflation factor per predictor (col 0 = intercept, skipped). Flags collinearity."""
    out = []
    for j in range(1, X.shape[1]):
        other = np.delete(X, j, axis=1)
        try:
            b, *_ = np.linalg.lstsq(other, X[:, j], rcond=None)
            resid = X[:, j] - other @ b
            ss = float((resid ** 2).sum())
            tot = float(((X[:, j] - X[:, j].mean()) ** 2).sum())
            r2 = 1.0 - ss / tot if tot > 0 else 0.0
            v = 1.0 / (1.0 - r2) if r2 < 0.9999 else 999.0
            out.append({"name": names[j], "vif": round(float(v), 2)})
        except Exception:
            out.append({"name": names[j], "vif": None})
    return out


def _binary_treatment(ctx: WbContext, name: str, numcols: dict, catcols: list) -> Optional[np.ndarray]:
    """Coerce a treatment variable to a 0/1 vector: a categorical's most-common level = treated; a
    numeric split at its median = treated above. Returns None if it can't form two non-empty arms."""
    if not name:
        return None
    if name in catcols:
        labs = _cat_labels(ctx, name)
        levels = [k for k, _ in Counter(labs).most_common() if k != "—"]
        if len(levels) < 2:
            return None
        top = levels[0]
        return np.array([1.0 if l == top else 0.0 for l in labs], dtype=float)
    if name in numcols:
        v = numcols[name]
        med = float(np.median(v))
        t = (v > med).astype(float)
        if t.sum() == 0 or t.sum() == t.size:
            return None
        return t
    return None


def compute_forecast(ctx: WbContext, params: dict) -> dict:
    """Trend + short-horizon forecast on the document timeline (volume) or a numeric column aggregated
    over time. Theil-Sen robust trend + Holt exponential smoothing with prediction intervals. Prefers
    each node's own content_date (the article's date) over created_at (scrape time)."""
    p = params or {}
    recs = ctx.recs
    manifest = _column_manifest(ctx)   # cheap (names only) — the streamed timeline path needs no vectors
    series = p.get("series") or "timeline"
    agg = p.get("agg") if p.get("agg") in ("count", "mean", "sum") else ("count" if series == "timeline" else "mean")
    horizon = max(1, min(24, int(p.get("horizon") or 3)))
    method = p.get("method") if p.get("method") in ("holt", "theil_sen") else "holt"
    # Time axis: a corpus forecasts over each node's date; a table forecasts over a chosen datetime column.
    dt_cols = _datetime_columns(ctx)
    if ctx.tabular:
        tf = p.get("time_field") if p.get("time_field") in dt_cols else (dt_cols[0] if dt_cols else None)
        manifest = {**manifest, "time_fields": dt_cols}
    else:
        tf = p.get("time_field") if p.get("time_field") in ("content_date", "created_at") else "content_date"
    # DATE HONESTY: "content_only" (default) trends over REAL publish dates — undated nodes are
    # EXCLUDED and counted, never silently plotted at their scrape date. "any" keeps the old fallback
    # (published-or-first-seen), for when the user explicitly wants everything on one axis.
    date_mode = p.get("date_mode") if p.get("date_mode") in ("content_only", "any") else "content_only"
    base = {"columns": manifest, "series": series, "agg": agg, "time_field": tf, "method": method,
            "horizon": horizon, "date_mode": date_mode}
    if ctx.tabular and not tf:
        return {**base, "available": False, "reason": "no date column in this table to forecast over"}

    def date_of(r):
        if ctx.tabular:
            return r.get(tf)
        if tf == "created_at":
            return r.get("created_at")
        if date_mode == "content_only":
            return r.get("content_date")               # no fallback — undated stays undated
        return (r.get("content_date") or r.get("created_at"))
    dated = [(date_of(r), r) for r in recs]
    dated = [(d, r) for d, r in dated if d]
    n_excluded = len(recs) - len(dated)
    base["n_excluded"] = n_excluded
    base["n_undated"] = (sum(1 for r in recs if not r.get("content_date")) if not ctx.tabular else n_excluded)
    if len(dated) < 4:
        reason = "need ≥4 dated documents"
        if not ctx.tabular and date_mode == "content_only" and base["n_undated"]:
            reason += f" ({base['n_undated']} of {len(recs)} have no publish date)"
        return {**base, "available": False, "reason": reason}
    buckets, gran = _bucket_timeline([d for d, _ in dated])
    if len(buckets) < 4:
        return {**base, "available": False, "reason": "need ≥4 distinct time buckets"}
    keyfn = {"month": lambda d: d[:7], "day": lambda d: d[:10],
             "hour": lambda d: d[:13].replace("T", " ") + ":00"}[gran]
    if series == "timeline":
        history = [{"period": k, "value": float(v)} for k, v in buckets]
    else:
        numcols = _numeric_columns(ctx)   # only now do we need the actual vectors
        if series not in numcols:
            return {**base, "available": False, "reason": f"unknown series '{series}'"}
        col = numcols[series]
        idx = {r["id"]: i for i, r in enumerate(recs)}
        agg_map = defaultdict(list)
        for d, r in dated:
            agg_map[keyfn(d)].append(float(col[idx[r["id"]]]))
        vals = {k: (float(np.mean(v)) if agg == "mean" else float(np.sum(v))) for k, v in agg_map.items()}
        history = [{"period": k, "value": round(vals.get(k, 0.0), 4)} for k, _ in buckets]
    xs = np.arange(len(history), dtype=float)
    ys = np.array([h["value"] for h in history], dtype=float)
    ts = stats.theil_sen(xs, ys)
    forecast: list = []
    if method == "theil_sen" and ts.get("available"):
        slope, intercept = ts["slope"], ts["intercept"]
        resid = ys - (intercept + slope * xs)
        sigma = float(resid.std(ddof=1)) if ys.size > 1 else 0.0
        for h in range(1, horizon + 1):
            val = intercept + slope * (len(history) - 1 + h)
            band = 1.959964 * sigma * math.sqrt(h)
            forecast.append({"h": h, "period": f"+{h}", "value": round(val, 4),
                             "lo": round(val - band, 4), "hi": round(val + band, 4)})
    else:
        hl = stats.holt(list(ys), horizon=horizon)
        if hl.get("available"):
            for f in hl["forecast"]:
                forecast.append({**f, "period": f"+{f['h']}"})
    slope = ts.get("slope") if ts.get("available") else None
    direction = "flat"
    if slope is not None:
        direction = "up" if slope > 1e-9 else "down" if slope < -1e-9 else "flat"
    sig = bool(ts.get("available") and (ts["slope_lo"] > 0 or ts["slope_hi"] < 0))
    what = "document volume" if series == "timeline" else f"{agg} {series}"
    axis_note = ""
    if not ctx.tabular:
        if date_mode == "content_only" and tf == "content_date" and n_excluded:
            axis_note = f" Trend over {len(dated)} dated nodes; {n_excluded} without a publish date excluded."
        elif tf == "created_at":
            axis_note = " Axis = first-seen (scrape) date."
        elif date_mode == "any" and base["n_undated"]:
            axis_note = f" {base['n_undated']} undated nodes plotted at their first-seen date."
    interp = (f"{what} is {direction}"
              + (f" (~{slope:+.2f}/{gran}, Theil-Sen 95% CI {ts['slope_lo']}–{ts['slope_hi']}{'*' if sig else ''})"
                 if slope is not None else "")
              + f"; {horizon}-step forecast attached." + axis_note)
    return {**base, "available": True, "granularity": gran, "n_points": len(history),
            "history": history, "forecast": forecast,
            "trend": {"slope": ts.get("slope"), "intercept": ts.get("intercept"),
                      "slope_lo": ts.get("slope_lo"), "slope_hi": ts.get("slope_hi"),
                      "direction": direction, "significant": sig},
            "interp": interp}


def compute_regression(ctx: WbContext, params: dict) -> dict:
    """OLS or logistic regression over the numeric manifest + one-hot categoricals. Coefficients with
    se / t|z / p / 95% CI, R²|pseudo-R², and collinearity diagnostics."""
    p = params or {}
    numcols = _numeric_columns(ctx)
    catcols = _categorical_columns(ctx)
    manifest = {"numeric": list(numcols.keys()), "categorical": catcols}
    method = p.get("method") if p.get("method") in ("ols", "logistic") else "ols"
    outcome = p.get("outcome")
    if outcome not in numcols and outcome not in catcols:
        outcome = "authority" if "authority" in numcols else (list(numcols)[0] if numcols else None)
    preds = p.get("predictors") or []
    num_preds = [n for n in preds if n in numcols and n != outcome]
    cat_preds = [n for n in preds if n in catcols and n != outcome]
    if not num_preds and not cat_preds:
        num_preds = [n for n in numcols if n != outcome][:5]
    base = {"columns": manifest, "method": method, "outcome": outcome,
            "predictors": num_preds + cat_preds}
    if outcome is None:
        return {**base, "available": False, "reason": "no numeric columns available"}
    if len(ctx.recs) < 8:
        return {**base, "available": False, "reason": "need ≥8 documents"}
    Xcols = {n: numcols[n] for n in num_preds}
    cats = {c: _cat_labels(ctx, c) for c in cat_preds}
    X, names, _, _ = stats.design_matrix(Xcols, cats, intercept=True, standardize=bool(p.get("standardize")))
    if X.size == 0 or X.shape[1] < 2:
        return {**base, "available": False, "reason": "choose ≥1 predictor"}
    mask = np.ones(X.shape[0], dtype=bool)
    if method == "ols":
        if outcome not in numcols:
            return {**base, "available": False, "reason": "OLS outcome must be numeric"}
        y = numcols[outcome]
        res = stats.ols(y, X, names)
    else:
        if outcome in catcols:
            labs = _cat_labels(ctx, outcome)
            top2 = [k for k, _ in Counter(labs).most_common(2) if k != "—"]
            if len(top2) < 2:
                return {**base, "available": False, "reason": "logistic outcome needs 2 classes"}
            mask = np.array([l in top2 for l in labs])
            y = np.array([1.0 if l == top2[0] else 0.0 for l in labs], dtype=float)[mask]
            res = stats.logistic(y, X[mask], names)
            base["classes"] = top2
        else:
            y = numcols[outcome]
            res = stats.logistic(y, X, names)
    if not res.get("available"):
        return {**base, **res}
    ids = [r["id"] for r in ctx.recs]
    labels = [r["label"] for r in ctx.recs]
    keep_ids = [ids[i] for i in range(len(ids)) if mask[i]]
    keep_lab = [labels[i] for i in range(len(labels)) if mask[i]]
    fitted, actual = res.get("fitted") or [], res.get("actual") or []
    scatter = [{"id": keep_ids[i], "label": keep_lab[i][:40], "actual": actual[i], "fitted": fitted[i]}
               for i in range(min(len(fitted), len(keep_ids)))]
    warnings = []
    if res.get("condition_number") and res["condition_number"] > 1000:
        warnings.append("high multicollinearity (condition number > 1000)")
    if res.get("separated"):
        warnings.append("logistic model near-separated — coefficients unstable")
    if res["n"] < 15:
        warnings.append("small sample — estimates are noisy")
    sig_terms = [c["name"] for c in res["coefficients"] if c["name"] != "intercept" and _sig(c["p"])]
    interp = (f"{method.upper()} of {outcome} on {len(base['predictors'])} predictor(s), n={res['n']}. "
              + (f"Significant: {', '.join(sig_terms)}. " if sig_terms else "No predictor reached p<.05. ")
              + (f"R²={res['fit'].get('r2')}." if method == "ols" else
                 f"accuracy={res['fit'].get('accuracy')}, AUC={res['fit'].get('auc')}."))
    return {**base, "available": True, "kind": res["kind"], "n": res["n"],
            "coefficients": res["coefficients"], "fit": res["fit"], "scatter": scatter,
            "diagnostics": {"warnings": warnings, "vif": _vif(X[mask] if method == "logistic" else X, names),
                            "condition_number": res.get("condition_number")},
            "interp": interp}


def compute_signif(ctx: WbContext, params: dict) -> dict:
    """Significance testing: Welch t-test, one-way ANOVA, chi-square independence, or correlation —
    each with p-value, effect size, and a chart-ready block. `test` picks the mode."""
    p = params or {}
    numcols = _numeric_columns(ctx)
    catcols = _categorical_columns(ctx)
    manifest = {"numeric": list(numcols.keys()), "categorical": catcols}
    test = p.get("test") if p.get("test") in ("ttest", "anova", "chisq", "corr") else "anova"
    base = {"columns": manifest, "test": test}
    recs = ctx.recs
    if test in ("ttest", "anova"):
        outcome = p.get("outcome") if p.get("outcome") in numcols else \
            ("authority" if "authority" in numcols else list(numcols)[0])
        gb = p.get("group_by") if p.get("group_by") in catcols else "cluster"
        labels = _cat_labels(ctx, gb)
        y = numcols[outcome]
        groups: dict = defaultdict(list)
        for i, l in enumerate(labels):
            if l != "—":
                groups[l].append(float(y[i]))
        base.update({"outcome": outcome, "group_by": gb})
        if test == "ttest":
            top = [k for k, _ in Counter(labels).most_common() if k != "—"][:2]
            if len(top) < 2:
                return {**base, "available": False, "reason": "need ≥2 groups to compare"}
            res = stats.ttest_welch(groups[top[0]], groups[top[1]])
            if not res.get("available"):
                return {**base, **res}
            eff = {"name": "Cohen's d", "value": res["cohens_d"], "magnitude": stats._mag_d(res["cohens_d"] or 0)}
            chart = {"kind": "group_means", "series": [
                {"name": top[0], "mean": res["mean_a"], "n": res["n_a"]},
                {"name": top[1], "mean": res["mean_b"], "n": res["n_b"]}], "ci": [res["ci_lo"], res["ci_hi"]]}
            interp = (f"{top[0]} vs {top[1]} on {outcome}: Welch t={res['t']} (df={res['df']}), "
                      f"p={res['p']} — {'differ' if _sig(res['p']) else 'no significant difference'} "
                      f"(d={res['cohens_d']}, {eff['magnitude']}).")
            return {**base, "available": True, "groups": top, "result": res, "effect": eff,
                    "chart": chart, "interp": interp}
        res = stats.anova_oneway(groups)
        if not res.get("available"):
            return {**base, **res}
        eff = {"name": "η²", "value": res["eta_sq"], "magnitude": stats._mag_eta(res["eta_sq"] or 0)}
        chart = {"kind": "group_means", "series": [
            {"name": g["name"], "mean": g["mean"], "n": g["n"], "sd": g["sd"]} for g in res["groups"]]}
        interp = (f"{outcome} across {len(res['groups'])} groups of {gb}: F={res['f']} "
                  f"(df {res['df_b']},{res['df_w']}), p={res['p']} — "
                  f"{'groups differ' if _sig(res['p']) else 'no significant difference'} "
                  f"(η²={res['eta_sq']}, {eff['magnitude']}).")
        return {**base, "available": True, "result": res, "effect": eff, "chart": chart, "interp": interp}
    if test == "chisq":
        rowf = p.get("row_field") if p.get("row_field") in catcols else "domain"
        colf = p.get("col_field") if p.get("col_field") in catcols else "cluster"
        rl, cl = _cat_labels(ctx, rowf), _cat_labels(ctx, colf)
        rcats = [k for k, _ in Counter(rl).most_common(12) if k != "—"]
        ccats = [k for k, _ in Counter(cl).most_common(12) if k != "—"]
        base.update({"row_field": rowf, "col_field": colf})
        if len(rcats) < 2 or len(ccats) < 2:
            return {**base, "available": False, "reason": "need ≥2×2 categories"}
        ri = {k: i for i, k in enumerate(rcats)}
        ci2 = {k: i for i, k in enumerate(ccats)}
        T = np.zeros((len(rcats), len(ccats)))
        for a, b in zip(rl, cl):
            if a in ri and b in ci2:
                T[ri[a], ci2[b]] += 1
        res = stats.chi2_independence(T.tolist())
        if not res.get("available"):
            return {**base, **res}
        eff = {"name": "Cramér's V", "value": res["cramers_v"], "magnitude": stats._mag_v(res["cramers_v"] or 0)}
        chart = {"kind": "contingency", "rows": rcats, "cols": ccats,
                 "observed": T.tolist(), "residuals": res["residuals"]}
        interp = (f"{rowf} × {colf}: χ²={res['chi2']} (df={res['df']}), p={res['p']} — "
                  f"{'associated' if _sig(res['p']) else 'independent'} "
                  f"(Cramér's V={res['cramers_v']}, {eff['magnitude']})"
                  + ("; some expected counts <5, treat p cautiously." if res.get("low_expected") else "."))
        return {**base, "available": True, "result": res, "effect": eff, "chart": chart, "interp": interp}
    # corr
    x = p.get("x") if p.get("x") in numcols else "centrality"
    yv = p.get("y") if p.get("y") in numcols else "authority"
    base.update({"x": x, "y": yv})
    res = stats.pearson(numcols[x], numcols[yv])
    if not res.get("available"):
        return {**base, **res}
    eff = {"name": "r", "value": res["r"], "magnitude": stats._mag_v(abs(res["r"]))}
    chart = {"kind": "scatter", "x": x, "y": yv,
             "points": [{"x": round(float(numcols[x][i]), 4), "y": round(float(numcols[yv][i]), 4)}
                        for i in range(len(recs))]}
    interp = (f"{x} vs {yv}: r={res['r']} (n={res['n']}), p={res['p']} — "
              f"{'significant' if _sig(res['p']) else 'not significant'} "
              f"correlation (95% CI {res['ci_lo']}–{res['ci_hi']}).")
    return {**base, "available": True, "result": res, "effect": eff, "chart": chart, "interp": interp}


def compute_causal(ctx: WbContext, params: dict) -> dict:
    """Estimate a treatment effect from observational corpus data — IPW, propensity matching, or
    difference-in-differences. Reports the naive (unadjusted) contrast alongside the adjusted estimate,
    covariate balance (love plot), overlap/common-support, and assumption warnings. Estimates are
    labelled 'under assumptions' — never asserted as proven causation on scraped documents."""
    p = params or {}
    numcols = _numeric_columns(ctx)
    catcols = _categorical_columns(ctx)
    manifest = {"numeric": list(numcols.keys()), "categorical": catcols}
    method = p.get("method") if p.get("method") in ("ipw", "match", "did", "backdoor") else "ipw"
    outcome = p.get("outcome") if p.get("outcome") in numcols else \
        ("authority" if "authority" in numcols else (list(numcols)[0] if numcols else None))
    treatment = p.get("treatment")
    covs = [c for c in (p.get("covariates") or []) if c in numcols and c != outcome]
    base = {"columns": manifest, "method": method, "outcome": outcome, "treatment": treatment,
            "covariates": covs}
    if outcome is None:
        return {**base, "available": False, "reason": "no numeric outcome available"}
    tvec = _binary_treatment(ctx, treatment, numcols, catcols)
    if tvec is None:
        return {**base, "available": False, "reason": "pick a binary treatment (a 2-level category or a numeric to split at its median)"}
    y = numcols[outcome]
    yt, yc = y[tvec == 1], y[tvec == 0]
    if yt.size < 10 or yc.size < 10:
        return {**base, "available": False, "reason": "need ≥10 documents in each treatment arm"}
    naive = float(yt.mean() - yc.mean())
    if not covs:
        covs = [c for c in numcols if c not in (outcome,)][:5]
        base["covariates"] = covs

    if method == "did":
        # Same date honesty as forecast: content_only (default) never substitutes scrape dates.
        dmode = p.get("date_mode") if p.get("date_mode") in ("content_only", "any") else "content_only"
        if dmode == "content_only":
            dates = [r.get("content_date") for r in ctx.recs]
        else:
            dates = [(r.get("content_date") or r.get("created_at")) for r in ctx.recs]
        dd = sorted([d for d in dates if d])
        base["date_mode"] = dmode
        base["n_undated"] = sum(1 for r in ctx.recs if not r.get("content_date"))
        if len(dd) < 8:
            reason = "difference-in-differences needs ≥8 dated documents"
            if dmode == "content_only" and base["n_undated"]:
                reason += f" ({base['n_undated']} have no publish date — try date mode 'any')"
            return {**base, "available": False, "reason": reason}
        cutoff = p.get("cutoff") if isinstance(p.get("cutoff"), str) else dd[len(dd) // 2]
        pre_t, post_t, pre_c, post_c = [], [], [], []
        for i, d in enumerate(dates):
            if not d:
                continue
            (pre_t if d < cutoff else post_t).append(float(y[i])) if tvec[i] == 1 else \
                (pre_c if d < cutoff else post_c).append(float(y[i]))
        if min(len(pre_t), len(post_t), len(pre_c), len(post_c)) < 1:
            return {**base, "available": False, "reason": "need pre- and post-cutoff periods in both arms"}
        did = stats.did(pre_t, post_t, pre_c, post_c)
        if not did.get("available"):
            return {**base, **did}
        warnings = ["parallel-trends assumption is untested with a single pre/post split"]
        interp = (f"Difference-in-differences around {cutoff}: estimated effect {did['estimate']} "
                  f"(95% CI {did['ci_lo']}–{did['ci_hi']}) under the parallel-trends assumption.")
        return {**base, "available": True, "cutoff": cutoff,
                "estimate": {"value": did["estimate"], "se": did["se"], "ci_lo": did["ci_lo"],
                             "ci_hi": did["ci_hi"], "label": "DiD effect (under parallel trends)"},
                "naive": {"value": round(naive, 4)},
                "did_series": {"pre_t": round(float(np.mean(pre_t)), 4), "post_t": round(float(np.mean(post_t)), 4),
                               "pre_c": round(float(np.mean(pre_c)), 4), "post_c": round(float(np.mean(post_c)), 4),
                               "group_a": "treated", "group_b": "control"},
                "assumptions": {"warnings": warnings}, "interp": interp}

    Xc = {c: numcols[c] for c in covs}
    Xdes, dnames, _, _ = stats.design_matrix(Xc, {}, intercept=True, standardize=True)
    ps_res = stats.propensity(tvec, Xdes)
    if not ps_res.get("available"):
        return {**base, "available": False, "reason": "could not fit the propensity model on these covariates"}
    ps = np.array(ps_res["ps"], dtype=float)
    ps_t, ps_c = ps[tvec == 1], ps[tvec == 0]
    lo, hi = max(ps_t.min(), ps_c.min()), min(ps_t.max(), ps_c.max())
    support = bool(lo < hi)
    bal = stats.smd(Xc, tvec)
    est = stats.nn_match_att(y, tvec, ps) if method == "match" else stats.ipw_att(y, tvec, ps)
    if not est.get("available"):
        return {**base, "available": False, "reason": est.get("reason")}
    warnings = []
    if any((b.get("smd_before") or 0) > 0.25 for b in bal):
        warnings.append("covariate imbalance remains (some |SMD| > 0.25)")
    if not support:
        warnings.append("weak overlap / common support — extrapolating beyond the data")
    if ps_res.get("separated"):
        warnings.append("propensity model near-separated — estimate unstable")
    warnings.append("assumes no unmeasured confounding — not proven causation from observational text")
    interp = (f"Estimated effect of {treatment} on {outcome}: {est['att']} "
              f"(95% CI {est['ci_lo']}–{est['ci_hi']}) via {'matching' if method == 'match' else 'IPW'}, "
              f"vs naive {round(naive, 4)}. Under overlap + no-unmeasured-confounding.")
    return {**base, "available": True,
            "estimate": {"value": est["att"], "se": est["se"], "ci_lo": est["ci_lo"],
                         "ci_hi": est["ci_hi"], "label": "ATT (under overlap + no-unmeasured-confounding)"},
            "naive": {"value": round(naive, 4)}, "balance": bal,
            "overlap": {"common_support": support, "ps_min_t": round(float(ps_t.min()), 3),
                        "ps_max_c": round(float(ps_c.max()), 3), "n_t": int((tvec == 1).sum()),
                        "n_c": int((tvec == 0).sum())},
            "assumptions": {"warnings": warnings}, "interp": interp}


def compute_abtest(ctx: WbContext, params: dict) -> dict:
    """Compare two groups (A vs B) across every numeric + categorical feature — mean differences with
    CIs and Welch p-values, proportion tests, effect sizes, all FDR-corrected. Groups come from the
    dual-mode selection (`groups`) or a split of the set by any categorical (`group_by`)."""
    p = params or {}
    numcols = _numeric_columns(ctx)
    catcols = _categorical_columns(ctx)
    manifest = {"numeric": list(numcols.keys()), "categorical": catcols}
    recs = ctx.recs
    ids = [r["id"] for r in recs]
    groups = p.get("groups")
    name_a, name_b = "A", "B"
    if isinstance(groups, dict) and groups.get("A") and groups.get("B"):
        A, B = groups["A"], groups["B"]
        aids = {str(x) for x in (A.get("ids") or [])}
        bids = {str(x) for x in (B.get("ids") or [])}
        name_a = A.get("name") or "A"
        name_b = B.get("name") or "B"
        a_mask = np.array([rid in aids for rid in ids])
        b_mask = np.array([rid in bids for rid in ids])
    else:
        gb = p.get("group_by") if p.get("group_by") in catcols else "cluster"
        labs = _cat_labels(ctx, gb)
        top = [k for k, _ in Counter(labs).most_common() if k != "—"][:2]
        if len(top) < 2:
            return {"columns": manifest, "available": False, "reason": "need ≥2 groups to compare"}
        name_a, name_b = top[0], top[1]
        a_mask = np.array([l == name_a for l in labs])
        b_mask = np.array([l == name_b for l in labs])
    na, nb = int(a_mask.sum()), int(b_mask.sum())
    base = {"columns": manifest, "group_a": {"name": name_a, "n": na}, "group_b": {"name": name_b, "n": nb}}
    if na < 3 or nb < 3:
        return {**base, "available": False, "reason": "need ≥3 documents in each group"}
    num_rows, pvals = [], []
    for f, vec in numcols.items():
        res = stats.ttest_welch(vec[a_mask], vec[b_mask])
        if res.get("available"):
            num_rows.append({"feature": f, "mean_a": res["mean_a"], "mean_b": res["mean_b"],
                             "diff": res["diff"], "ci_lo": res["ci_lo"], "ci_hi": res["ci_hi"],
                             "t": res["t"], "p": res["p"], "cohens_d": res["cohens_d"]})
            pvals.append(res["p"])
    for row, q in zip(num_rows, stats.bh_fdr(pvals)):
        row["q"] = q
        row["sig"] = stats.stars(q)
    cat_rows, cpv = [], []
    for cf in catcols:
        labs = _cat_labels(ctx, cf)
        common = Counter(labs).most_common(1)
        if not common or common[0][0] == "—":
            continue
        lvl = common[0][0]
        k1 = int(sum(1 for i in range(len(ids)) if a_mask[i] and labs[i] == lvl))
        k2 = int(sum(1 for i in range(len(ids)) if b_mask[i] and labs[i] == lvl))
        res = stats.proportion_ztest(k1, na, k2, nb)
        if res.get("available"):
            cat_rows.append({"field": cf, "level": lvl, "p1": res["p1"], "p2": res["p2"],
                             "diff": res["diff"], "z": res["z"], "p": res["p"]})
            cpv.append(res["p"])
    for row, q in zip(cat_rows, stats.bh_fdr(cpv)):
        row["q"] = q
        row["sig"] = stats.stars(q)
    winners = [r["feature"] for r in num_rows if _sig(r.get("q"))]
    interp = (f"{name_a} (n={na}) vs {name_b} (n={nb}): "
              + (f"{', '.join(winners)} differ after FDR correction." if winners
                 else "no feature differs significantly after FDR correction.")
              + f" {len(pvals) + len(cpv)} tests, Benjamini-Hochberg q.")
    return {**base, "available": True, "numeric": num_rows, "categorical": cat_rows,
            "multiple_comparison": f"Benjamini-Hochberg FDR over {len(pvals) + len(cpv)} tests",
            "interp": interp}


# Registry: key → (label, compute fn, min-points gate for the streamed pass). The label/total mirror the
# original stream so the live pipeline reads identically.
WIDGETS: dict[str, Callable[[WbContext, dict], dict]] = {
    "overview": compute_overview, "table": compute_table, "distributions": compute_distributions,
    "embedding": compute_embedding, "clusters": compute_clusters, "keywords": compute_keywords,
    "relationships": compute_relationships, "correlations": compute_correlations, "topics": compute_topics,
    "communities": compute_communities, "distances": compute_distances, "hierarchical": compute_hierarchical,
    "proj_mds": compute_proj_mds, "proj_tsne": compute_proj_tsne, "dbscan": compute_dbscan,
    "box": compute_box, "outliers": compute_outliers, "neighbors": compute_neighbors,
    "sentiment": compute_sentiment, "radviz": compute_radviz, "proj_isomap": compute_proj_isomap,
    "proj_lle": compute_proj_lle, "proj_spectral": compute_proj_spectral, "gmm": compute_gmm,
    "som": compute_som, "feature_rank": compute_feature_rank, "correspondence": compute_correspondence,
    "violin": compute_violin,
    # Statistics & Inference layer (recompute-only except forecast).
    "forecast": compute_forecast, "regression": compute_regression, "signif": compute_signif,
    "causal": compute_causal, "abtest": compute_abtest,
}


async def compute_widget(viewer: Viewer, ids: list[str], key: str, params: Optional[dict] = None) -> dict:
    """Recompute ONE widget with custom params — the paid agent's recalculate path. Loads a fresh
    context honouring `params.filter` (subset) and `params._derived` (LLM-coded columns)."""
    params = params or {}
    fn = WIDGETS.get(key)
    if not fn:
        return {"available": False, "error": f"unknown widget '{key}'"}
    ctx = await load_context(viewer, ids, derived=params.get("_derived"),
                             derived_meta=params.get("_derived_meta"), filter=params.get("filter"))
    if not ctx.vis_ids:
        return {"available": False, "count": 0}
    if key in ("relationships", "box", "violin", "sentiment", "feature_rank", "outliers", "distances"):
        _ensure_km_names(ctx)   # so cluster-fallback grouping is available without the full stream order
    try:
        return fn(ctx, params)
    except Exception as e:
        logger.warning(f"compute_widget '{key}' failed: {e}")
        return {"available": False, "error": str(e)}


# Streamed pass order + per-stage label/total, faithful to the original single-pass stream.
def _stage_label(key: str, ctx: WbContext) -> tuple[str, Optional[int]]:
    n, p = ctx.n_total, len(ctx.pts_ids)
    return {
        "overview": ("Overview", None), "table": ("Building table", n),
        "distributions": ("Distributions", None), "embedding": ("Embedding map (PCA)", n),
        "clusters": ("Clustering (k-means)", p), "keywords": ("Keywords & entities", None),
        "relationships": ("Relationship matrix", None), "correlations": ("Feature correlations", None),
        "topics": ("Topic modelling (NMF)", None), "communities": ("Communities (graph)", None),
        "distances": ("Distance matrix", None), "hierarchical": ("Hierarchical (dendrogram)", None),
        "proj_mds": ("Projection (MDS)", p), "proj_tsne": ("Projection (t-SNE)", p),
        "dbscan": ("DBSCAN", p), "box": ("Box-plot stats", None), "outliers": ("Outliers", None),
        "neighbors": ("Nearest neighbors", None), "sentiment": ("Sentiment", None),
        "radviz": ("Radviz", None), "proj_isomap": ("Projection (Isomap)", p),
        "proj_lle": ("Projection (LLE)", p), "proj_spectral": ("Projection (Spectral)", p),
        "gmm": ("Gaussian mixture", p), "som": ("Self-organising map", p),
        "feature_rank": ("Feature ranking", None), "correspondence": ("Correspondence analysis", None),
        "violin": ("Violin (density by cluster)", None), "forecast": ("Trend & forecast", None),
    }.get(key, (key, None))


_STREAM_ORDER = ["overview", "table", "distributions", "embedding", "clusters", "keywords",
                 "relationships", "correlations", "topics", "communities", "distances", "hierarchical",
                 "proj_mds", "proj_tsne", "dbscan", "box", "outliers", "neighbors", "sentiment",
                 "radviz", "proj_isomap", "proj_lle", "proj_spectral", "gmm", "som", "feature_rank",
                 "correspondence", "violin", "forecast"]


async def build_dataset_stream(viewer: Viewer, ids: list[str], *, derived: Optional[dict] = None,
                               derived_meta: Optional[dict] = None,
                               filter: Optional[dict] = None,
                               source_mode: str = "nodes") -> AsyncIterator[dict[str, Any]]:
    """Stream every widget for the node set, loading the shared context once and looping the registry.
    `derived`/`filter` let the paid agent re-run the whole engine on LLM-manipulated data. `source_mode`
    "full" analyses the full raw source-page text instead of the node summaries."""
    ids = [str(i) for i in (ids or []) if i]
    t0 = time.time()
    load_lbl = f"Loading full pages for {len(ids)} nodes" if source_mode == "full" else f"Loading {len(ids)} nodes"
    yield {"type": "stage_start", "key": "load", "label": load_lbl, "total": len(ids)}
    ctx = await load_context(viewer, ids, derived=derived, derived_meta=derived_meta, filter=filter,
                             source_mode=source_mode)
    if not ctx.vis_ids:
        yield {"type": "result", "key": "overview", "payload": {"count": 0}}
        yield {"type": "done", "count": 0}
        return
    done_ev = {"type": "stage_done", "key": "load", "ms": int((time.time() - t0) * 1000)}
    if ctx.source_mode == "full":
        done_ev["source_mode"] = "full"
        done_ev["full_pages"] = ctx.full_text_count
    yield done_ev

    # SELF-HEAL: nodes that survived permissions but have no vector (freshly grown / index lag) get
    # queued for embedding in the background — fire-and-forget, capped, never blocks the stream. The
    # honest counts still report them as "awaiting embeddings" for THIS run; the next open includes them.
    missing_vec = [i for i in ctx.vis_ids if i not in ctx.vecs]
    if missing_vec and not filter:
        try:
            asyncio.create_task(_heal_missing_vectors(missing_vec[:40]))
        except Exception:
            pass

    async for ev in _stream_widgets(ctx, _STREAM_ORDER):
        yield ev
    yield {"type": "done", "count": ctx.n_total, "requested": ctx.n_requested or ctx.n_total,
           "with_vectors": len(ctx.pts_ids), "invalid": ctx.n_invalid,
           "ms": int((time.time() - t0) * 1000)}


async def _heal_missing_vectors(ids: list[str]) -> None:
    """Background repair: embed + upsert the main question vector for nodes missing from Qdrant
    (mirrors the update_completion re-embed path in graph/nodes.py). Bounded, best-effort, off the
    hot path — a failure only means the node stays 'awaiting embeddings' until the next ingest pass."""
    try:
        from clients import embeddings
        pool = await get_knowledge_pool()
        rows = await pool.fetch(
            """SELECT qa_id::text AS id, question, tenant_id::text AS tenant_id, visibility,
                      allowed_roles, origin, authority_tier
               FROM sb_qa_nodes
               WHERE qa_id = ANY($1::uuid[]) AND status='active'
                 AND COALESCE(node_kind,'node') IN ('node','page')
                 AND COALESCE(question,'') <> ''""", ids)
        if not rows:
            return
        vecs = await embeddings.embed_documents([r["question"] for r in rows])
        healed = 0
        for r, v in zip(rows, vecs):
            try:
                await qdrant_client.upsert_question(r["id"], v, {
                    "node_id": r["id"], "tenant_id": r["tenant_id"], "visibility": r["visibility"],
                    "allowed_roles": r["allowed_roles"] or [], "origin": r["origin"],
                    "authority_tier": r["authority_tier"], "status": "active"})
                healed += 1
            except Exception as e:
                logger.warning(f"vector heal upsert failed for {r['id']}: {e}")
        if healed:
            logger.info(f"workbench vector heal: embedded {healed}/{len(ids)} missing nodes")
    except Exception as e:
        logger.warning(f"workbench vector heal failed: {e}")


async def _stream_widgets(ctx: WbContext, order: list[str]) -> AsyncIterator[dict[str, Any]]:
    """Loop a widget order over an already-loaded context, emitting the SSE stage events. Shared by the
    corpus stream and the tabular (Data-mode) stream — the only difference is the context + the order."""
    for key in order:
        label, total = _stage_label(key, ctx)
        ts = time.time()
        start_ev = {"type": "stage_start", "key": key, "label": label}
        if total is not None:
            start_ev["total"] = total
        yield start_ev
        if key == "embedding" and ctx.pts_ids:
            yield {"type": "stage_progress", "key": "embedding", "done": len(ctx.pts_ids), "total": ctx.n_total}
        try:
            payload = WIDGETS[key](ctx, {})
        except Exception as e:
            logger.warning(f"workbench widget '{key}' failed: {e}")
            payload = {"available": False, "error": str(e)}
        yield {"type": "result", "key": key, "payload": payload}
        yield {"type": "stage_done", "key": key, "ms": int((time.time() - ts) * 1000)}


# ── Data-Analysis (tabular) mode: the widgets that make sense over an uploaded TABLE (no text/graph
# deps). Streamed profile + geometry; regression/signif/causal/abtest are recompute-only (need a
# variable choice), so they're allowed for /analyze/widget but not auto-streamed.
_TABULAR_STREAM = ["overview", "table", "distributions", "embedding", "clusters", "correlations",
                   "feature_rank", "outliers", "neighbors", "distances", "hierarchical", "proj_mds",
                   "proj_tsne", "proj_isomap", "proj_lle", "proj_spectral", "dbscan", "gmm", "som",
                   "radviz", "forecast"]
_TABULAR_ALLOWED = set(_TABULAR_STREAM) | {"regression", "signif", "causal", "abtest"}
# NODE-backed data mode (a node selection / full pages analysed as a table) is a SUPERSET: the rows have
# real embeddings AND text AND edges, so the text-mining and graph widgets work too.
_NODE_TABLE_STREAM = _TABULAR_STREAM + ["keywords", "topics", "sentiment", "relationships", "correspondence"]
_NODE_TABLE_ALLOWED = _TABULAR_ALLOWED | {"keywords", "topics", "sentiment", "relationships",
                                          "correspondence", "communities", "box", "violin"}


def compute_widget_on(ctx: WbContext, key: str, params: Optional[dict] = None,
                      allowed: Optional[set] = None) -> dict:
    """Dispatch ONE widget over a PREBUILT context (e.g. a tabular dataset). `allowed` restricts the
    keys (Data mode hides corpus-only widgets); None = no restriction."""
    params = params or {}
    if allowed is not None and key not in allowed:
        return {"available": False, "error": f"'{key}' is not available in this mode"}
    fn = WIDGETS.get(key)
    if not fn:
        return {"available": False, "error": f"unknown widget '{key}'"}
    if key in ("relationships", "box", "violin", "sentiment", "feature_rank", "outliers", "distances"):
        _ensure_km_names(ctx)
    try:
        return fn(ctx, params)
    except Exception as e:
        logger.warning(f"compute_widget_on '{key}' failed: {e}")
        return {"available": False, "error": str(e)}


async def build_tabular_stream(ctx: WbContext, order: Optional[list] = None) -> AsyncIterator[dict[str, Any]]:
    """Stream the Data-mode widget suite over a table context (uploaded table or node-backed). `order`
    defaults to the CSV widget set; node-backed passes the superset (adds text/graph widgets)."""
    t0 = time.time()
    n = ctx.n_total
    yield {"type": "stage_start", "key": "load", "label": f"Loading {n} rows", "total": n}
    if not ctx.recs:
        yield {"type": "result", "key": "overview", "payload": {"count": 0}}
        yield {"type": "done", "count": 0}
        return
    yield {"type": "stage_done", "key": "load", "ms": int((time.time() - t0) * 1000)}
    async for ev in _stream_widgets(ctx, order or _TABULAR_STREAM):
        yield ev
    yield {"type": "done", "count": n, "ms": int((time.time() - t0) * 1000)}
