"""
Data-Analysis mode — turn an uploaded TABLE (CSV / pasted rows) into the same WbContext the corpus
workbench uses, so the ENTIRE zero-LLM widget engine (clusters, PCA/projections, outliers, correlations,
feature-rank, regression, significance, causal, forecast, A/B, …) runs over arbitrary tabular data.

The corpus assumptions live in *ingestion*, not in the math: the widgets read numeric/categorical columns
via the shared helpers and cluster/project rows off `ctx.vecs`. Here we type-infer the columns and populate
a WbContext where `vecs` holds each ROW's standardized numeric vector (so k-means/PCA/… cluster rows by
their values, exactly as they cluster nodes by embeddings). The corpus path is untouched.

SECURITY / bounds (charter): every ingest is capped (rows/cols/cell size) to keep this off the retrieval
hot path and out of memory trouble; nothing is eval'd; column names are only ever dict keys.
"""
from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from typing import Optional

import numpy as np

from analysis.dataset import WbContext

# Bounds — free vs paid caps are enforced at the endpoint; these are the hard ceilings the parser will
# never exceed regardless of tier (memory + CPU safety).
MAX_ROWS = 50_000
MAX_COLS = 128
MAX_CELL = 4_000
_NUM_RE = re.compile(r"^[\s]*[-+]?[$£€]?\s*[\d,]*\.?\d+\s*%?\s*$")
_HDR_BAD = re.compile(r"""[<>"'`\x00-\x1f]""")   # chars that could break an HTML attribute/tag in a header
_DATE_FORMATS = [
    (re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})"), (1, 2, 3)),          # 2026-07-14 / ISO datetime
    (re.compile(r"^(\d{4})/(\d{1,2})/(\d{1,2})"), (1, 2, 3)),          # 2026/07/14
    (re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})"), (3, 1, 2)),          # 07/14/2026 (US)
    (re.compile(r"^(\d{1,2})-(\d{1,2})-(\d{4})"), (3, 1, 2)),          # 07-14-2026
]


def parse_csv(text: str) -> tuple[list[str], list[list[str]]]:
    """Parse CSV/TSV text into (headers, rows). Sniffs the delimiter; truncates to the bounds."""
    text = (text or "").strip("﻿\n\r ")
    if not text:
        return [], []
    sample = text[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",\t;|")
    except Exception:
        dialect = csv.excel
    reader = csv.reader(io.StringIO(text), dialect)
    rows = []
    for i, row in enumerate(reader):
        if i > MAX_ROWS:
            break
        rows.append([(c or "")[:MAX_CELL] for c in row[:MAX_COLS]])
    if not rows:
        return [], []
    # Sanitize header NAMES at ingest: strip control chars and HTML-dangerous chars so a header can
    # never break out of an attribute/tag anywhere it's rendered (defense-in-depth with esc() at render).
    headers = [(_HDR_BAD.sub("", h).strip() or f"col{i+1}") for i, h in enumerate(rows[0])]
    # de-dup header names (a table can ship two "amount" columns)
    seen: Counter = Counter()
    uniq = []
    for h in headers:
        seen[h] += 1
        uniq.append(h if seen[h] == 1 else f"{h}_{seen[h]}")
    return uniq, rows[1:]


def _num(v: str):
    """Parse a business-y numeric cell ('1,234.5', '$3.20', '45%') → float, else None."""
    if v is None:
        return None
    s = str(v).strip()
    if not s or len(s) > 40 or not _NUM_RE.match(s):   # length guard: a number is never 40+ chars, and
        return None                                    # it bounds the regex's worst-case backtracking
    s = s.replace(",", "").replace("$", "").replace("£", "").replace("€", "").replace("%", "").strip()
    try:
        return float(s)
    except Exception:
        return None


def _date(v: str) -> Optional[str]:
    """Normalize a date cell to ISO 'YYYY-MM-DD' (what _bucket_timeline expects), else None."""
    if v is None:
        return None
    s = str(v).strip()
    for rgx, (yi, mi, di) in _DATE_FORMATS:
        m = rgx.match(s)
        if m:
            try:
                y, mo, d = int(m.group(yi)), int(m.group(mi)), int(m.group(di))
                if 1900 <= y <= 2100 and 1 <= mo <= 12 and 1 <= d <= 31:
                    return f"{y:04d}-{mo:02d}-{d:02d}"
            except Exception:
                pass
    return None


def infer_types(headers: list[str], rows: list[list[str]]) -> list[dict]:
    """Per-column type inference over a sample: numeric | datetime | categorical | text.
    A column is numeric/datetime if ≥80% of its non-empty cells parse; else categorical if it has few
    distinct values, else free text (available only for LLM column-coding, not the numeric math)."""
    n = len(rows)
    sample = rows[: min(n, 500)]
    cols = []
    for j, name in enumerate(headers):
        vals = [(r[j] if j < len(r) else "") for r in sample]
        nonempty = [v for v in vals if str(v).strip() != ""]
        if not nonempty:
            cols.append({"name": name, "kind": "text", "missing": 1.0})
            continue
        num_hits = sum(1 for v in nonempty if _num(v) is not None)
        date_hits = sum(1 for v in nonempty if _date(v) is not None)
        distinct = len(set(str(v).strip().lower() for v in nonempty))
        missing = 1.0 - len(nonempty) / max(len(vals), 1)
        if date_hits >= 0.8 * len(nonempty):
            kind = "datetime"
        elif num_hits >= 0.8 * len(nonempty):
            kind = "numeric"
        elif distinct <= 50 and distinct / len(nonempty) < 0.6:
            kind = "categorical"
        else:
            kind = "text"
        cols.append({"name": name, "kind": kind, "distinct": distinct, "missing": round(missing, 3)})
    return cols


def build_table(headers: list[str], rows: list[list[str]], types: list[dict]) -> dict:
    """Materialize typed columns from the raw rows. Returns the `table` dict WbContext.table expects:
    {num:{name:list[float|nan]}, cat:{name:list[str]}, dt:{name:list[iso|None]}, text:{name:list[str]},
     n:int, order:[names], types:[...]}."""
    n = len(rows)
    num, cat, dt, txt = {}, {}, {}, {}
    for j, t in enumerate(types):
        name, kind = t["name"], t["kind"]
        col = [(rows[i][j] if j < len(rows[i]) else "") for i in range(n)]
        if kind == "numeric":
            num[name] = [(x if (x := _num(v)) is not None else float("nan")) for v in col]
        elif kind == "datetime":
            dt[name] = [_date(v) for v in col]
        elif kind == "categorical":
            cat[name] = [(str(v).strip() or "—") for v in col]
        else:
            txt[name] = [str(v)[:MAX_CELL] for v in col]
    return {"num": num, "cat": cat, "dt": dt, "text": txt, "n": n,
            "order": [t["name"] for t in types], "types": types}


def _standardize_matrix(table: dict) -> np.ndarray:
    """Rows × numeric-features, z-scored, NaN→column-mean→0. Feeds ctx.vecs (clustering/PCA geometry)."""
    names = list(table["num"].keys())
    n = table["n"]
    if not names or n == 0:
        return np.zeros((n, 0))
    M = np.column_stack([np.asarray(table["num"][k], dtype=float) for k in names])
    for c in range(M.shape[1]):
        col = M[:, c]
        finite = col[np.isfinite(col)]
        mean = float(finite.mean()) if finite.size else 0.0
        col = np.where(np.isfinite(col), col, mean)
        sd = float(col.std()) or 1.0
        M[:, c] = (col - mean) / sd
    return np.nan_to_num(M)


def build_tabular_context(viewer, name: str, headers: list[str], rows: list[list[str]],
                          derived: Optional[dict] = None, derived_meta: Optional[dict] = None) -> WbContext:
    """Assemble a WbContext over an uploaded table so every column/matrix widget runs unchanged."""
    types = infer_types(headers, rows)
    table = build_table(headers, rows, types)
    n = table["n"]
    ctx = WbContext(viewer, [])
    ctx.tabular = True
    ctx.table = table
    ctx.derived = derived or {}
    ctx.derived_meta = derived_meta or {}
    # One rec per row: id + label + every column value under its own name (so _group_of / table read it).
    label_col = next((c["name"] for c in types if c["kind"] == "categorical"), None) \
        or next((c["name"] for c in types if c["kind"] == "text"), None)
    recs = []
    for i in range(n):
        r = {"id": f"row{i}", "label": (str(rows[i][headers.index(label_col)])[:60]
                                        if label_col and headers.index(label_col) < len(rows[i]) else f"row {i+1}"),
             "text": "", "entities": [], "cluster": "—", "domain": "", "topic": "",
             "score": 0.0, "centrality": 0.0, "recency": 0.0, "age_days": 0.0}
        for j, t in enumerate(types):
            r[t["name"]] = (rows[i][j] if j < len(rows[i]) else "")
        recs.append(r)
    ctx.recs = recs
    ctx.vis_ids = [r["id"] for r in recs]
    # Standardized row vectors → the geometry widgets (k-means, PCA, t-SNE, outliers, …) cluster ROWS.
    M = _standardize_matrix(table)
    ctx.vecs = {recs[i]["id"]: M[i].tolist() for i in range(n)} if M.shape[1] else {}
    ctx.pts_ids = list(ctx.vis_ids) if M.shape[1] else []
    ctx.deg = Counter()
    ctx.name = name
    return ctx


def _f(v):
    try:
        return float(v)
    except Exception:
        return float("nan")


def node_records_to_table(recs: list, deg, derived=None, derived_meta=None) -> dict:
    """Convert a corpus node context's records into the tabular `table` dict — each row is a node, columns
    are its metadata + text. Pure (no I/O) so it's unit-testable. LLM-derived columns fold in."""
    from analysis import ml
    n = len(recs)
    derived = derived or {}
    derived_meta = derived_meta or {}
    num = {
        "authority": [_f(r.get("score") or 0.0) for r in recs],
        "centrality": [_f(r.get("centrality") or 0.0) for r in recs],
        "recency": [_f(r.get("recency") or 0.0) for r in recs],
        "age_days": [_f(r.get("age_days") or 0.0) for r in recs],
        "text_len": [float(len(r.get("text") or "")) for r in recs],
        "entities": [float(len(r.get("entities") or [])) for r in recs],
        "degree": [float((deg or {}).get(r["id"], 0)) for r in recs],
        "sentiment": [_f(ml.sentiment_score(r.get("text") or "")) for r in recs],
    }
    cat = {k: [str(r.get(k) if r.get(k) not in (None, "") else "—") for r in recs]
           for k in ("domain", "origin", "cluster", "topic", "authority_tier")}
    dt = {}
    ca = [((r.get("created_at") or "")[:10] or None) for r in recs]
    if any(ca):
        dt["created_at"] = ca
    cd = [r.get("content_date") for r in recs]
    if any(cd):
        dt["content_date"] = cd
    text = {"content": [(r.get("text") or "")[:MAX_CELL] for r in recs]}
    for c, meta in derived_meta.items():
        kind = (meta or {}).get("kind")
        m = derived.get(c) or {}
        if kind == "numeric":
            num[c] = [_f(m.get(r["id"])) for r in recs]
        elif kind == "categorical":
            cat[c] = [(str(m.get(r["id"])) if m.get(r["id"]) not in (None, "") else "—") for r in recs]
    order = list(num) + list(cat) + list(dt) + list(text)
    types = ([{"name": k, "kind": "numeric"} for k in num]
             + [{"name": k, "kind": "categorical"} for k in cat]
             + [{"name": k, "kind": "datetime"} for k in dt]
             + [{"name": k, "kind": "text"} for k in text])
    return {"num": num, "cat": cat, "dt": dt, "text": text, "n": n, "order": order, "types": types}


async def build_node_table_context(viewer, ids: list, source_mode: str = "nodes"):
    """DATA lens over the brain's OWN content: a permission-scoped node selection analysed as a table of
    its metadata + text, while KEEPING the real Voyage embeddings so clusters/PCA/projections stay
    semantic. `source_mode="full"` swaps each node's summary for its full raw page text (so text_len and
    the content column reflect the real article). Reuses load_context → inherits its permission scoping."""
    from analysis.dataset import load_context
    ctx = await load_context(viewer, ids, source_mode=source_mode)
    if not ctx.recs:
        ctx.tabular = True
        ctx.table = {"num": {}, "cat": {}, "dt": {}, "text": {}, "n": 0, "order": [], "types": []}
        return ctx
    ctx.table = node_records_to_table(ctx.recs, ctx.deg, ctx.derived, ctx.derived_meta)
    ctx.tabular = True
    ctx.name = "Nodes as data" + (" · full pages" if source_mode == "full" else "")
    return ctx   # ctx.vecs / pts_ids kept = real embeddings → semantic geometry widgets


# Widgets that make sense over a TABLE (no text/graph deps). The corpus-only widgets (keywords, topics,
# sentiment, communities, relationships, wordcloud, concordance) are hidden in CSV Data mode.
TABULAR_WIDGETS = [
    "overview", "table", "distributions", "embedding", "clusters", "correlations", "feature_rank",
    "outliers", "neighbors", "distances", "hierarchical", "proj_mds", "proj_tsne", "proj_isomap",
    "proj_lle", "proj_spectral", "dbscan", "gmm", "som", "radviz",
    "forecast", "regression", "signif", "causal", "abtest",
]
