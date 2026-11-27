"""
Analysis Workbench endpoints (Phase 2+).

`/brain/analyze/dataset` streams a chart-ready analytic dataset for a SET of nodes (selection /
Research Collection), computed server-side with numpy (no LLM). SSE so the frontend renders a LIVE
pipeline and paints each chart the instant its block arrives (requirement R1). POST (not EventSource)
because a selection can carry hundreds of ids — too long for a GET URL; the frontend reads the stream
via fetch()'s ReadableStream.
"""
from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from auth import current_principal, require_login, Principal, require_editor
from analysis import dataset as ds
from analysis import insights as ins
from analysis import predict as pred
from analysis import agent as wb_agent
from analysis import tabular as tb
import datasets_store as ds_store
import billing as billing_mod

router = APIRouter(prefix="/brain", tags=["analyze"])

_SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"}

# Data-Analysis (tabular) tier caps. numpy compute is free; the LLM layer is the paid part. Free users
# get real analysis, just smaller tables / fewer saved datasets. "paid" = has LLM access (subscription
# or BYOM key) — a good proxy for the higher-cap tier.
_CAPS_FREE = {"rows": 2000, "cols": 40, "datasets": 3}
_CAPS_PAID = {"rows": 50000, "cols": 80, "datasets": 50}
_MAX_CSV_CHARS = 30_000_000        # reject absurd uploads before we even parse (memory guard)


async def _caps_for(principal: Principal) -> dict:
    try:
        plan = await billing_mod.resolve_llm_access(principal.user_id, principal.viewer.tenant_id)
        return _CAPS_PAID if plan is not None else _CAPS_FREE
    except Exception:
        return _CAPS_FREE


async def _read_json_capped(req: Request, cap: int) -> dict:
    """Read the request body with a HARD byte cap (never trust Content-Length — chunked/absent bypasses
    it). Aborts before materializing more than `cap` bytes, so a huge upload can't exhaust memory."""
    total, chunks = 0, []
    async for chunk in req.stream():
        total += len(chunk)
        if total > cap:
            raise HTTPException(status_code=413, detail="File too large.")
        chunks.append(chunk)
    raw = b"".join(chunks)
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except Exception:
        return {}


# Single-slot cache so a user tweaking pickers on ONE dataset doesn't rebuild the whole numpy context on
# every recompute. Datasets are immutable once created, so caching by (user, id, derived) is safe; bounded
# to one context (memory-safe) and only returned on an EXACT key match incl. user_id (no cross-user reuse).
_CTX_CACHE: dict = {"key": None, "ctx": None}


async def _load_tabular_ctx(principal: Principal, dataset_id: str, params: dict | None = None):
    """Rebuild the numpy TabularContext for a dataset the caller OWNS (ownership enforced in the store).
    Returns None on a missing/foreign/malformed id — never raises (a bad UUID must not 500)."""
    if not principal.user_id:
        return None                                   # anon can't own a dataset
    params = params or {}
    try:
        dkey = json.dumps(params.get("_derived") or {}, sort_keys=True)[:200]
    except Exception:
        dkey = ""
    key = (principal.user_id, dataset_id, dkey)
    if _CTX_CACHE["key"] == key and _CTX_CACHE["ctx"] is not None:
        return _CTX_CACHE["ctx"]
    try:
        rec = await ds_store.get_dataset(dataset_id, principal.user_id)
    except Exception:
        return None                                   # e.g. a non-UUID id → clean "not found"
    if not rec:
        return None
    ctx = tb.build_tabular_context(principal.viewer, rec.get("name") or "dataset",
                                   rec["headers"], rec["rows"],
                                   derived=params.get("_derived"), derived_meta=params.get("_derived_meta"))
    _CTX_CACHE["key"], _CTX_CACHE["ctx"] = key, ctx
    return ctx


@router.post("/analyze/dataset")
async def analyze_dataset(req: Request, principal: Principal = Depends(current_principal)) -> StreamingResponse:
    """Stream the analytic dataset (overview, table, distributions, embedding map) for the posted node
    ids. Body: {"ids": [qa_id, ...]}. ANON-OK — every widget here is pure numpy (zero-LLM), so it's free
    for the public; build_dataset_stream permission-scopes the viewer so private nodes stay protected."""
    try:
        body = await req.json()
    except Exception:
        body = {}
    ids = [str(i) for i in (body.get("ids") or []) if i]
    dataset_id = str(body.get("dataset_id") or "").strip()   # DATA mode: analyze an uploaded table
    as_table = bool(body.get("as_table"))                    # DATA lens over a NODE selection / full pages
    # Optional: re-run the WHOLE engine on a manipulated dataset — a subset filter and/or LLM-derived
    # columns (produced by the paid /analyze/columns call) re-entering the numeric pipeline. Both are
    # pure numpy here, so this stays free; the LLM that produced the columns was the paid step.
    filt = body.get("filter") if isinstance(body.get("filter"), dict) else None
    derived = body.get("derived") if isinstance(body.get("derived"), dict) else None
    derived_meta = body.get("derived_meta") if isinstance(body.get("derived_meta"), dict) else None
    source_mode = "full" if str(body.get("source") or "").lower() == "full" else "nodes"
    viewer = principal.viewer

    async def gen():
        try:
            if as_table and ids:                         # node selection / full pages, analysed as a table
                ctx = await tb.build_node_table_context(viewer, ids, source_mode)
                if not ctx.recs:
                    yield "data: " + json.dumps({"type": "error", "message": "no accessible nodes"}) + "\n\n"
                    yield "data: " + json.dumps({"type": "done", "count": 0}) + "\n\n"
                    return
                async for ev in ds.build_tabular_stream(ctx, ds._NODE_TABLE_STREAM):
                    yield "data: " + json.dumps(ev) + "\n\n"
                return
            if dataset_id:
                ctx = await _load_tabular_ctx(principal, dataset_id,
                                              {"_derived": derived, "_derived_meta": derived_meta})
                if ctx is None:
                    yield "data: " + json.dumps({"type": "error", "message": "dataset not found"}) + "\n\n"
                    yield "data: " + json.dumps({"type": "done", "count": 0}) + "\n\n"
                    return
                async for ev in ds.build_tabular_stream(ctx):
                    yield "data: " + json.dumps(ev) + "\n\n"
                return
            async for ev in ds.build_dataset_stream(viewer, ids, derived=derived,
                                                    derived_meta=derived_meta, filter=filt,
                                                    source_mode=source_mode):
                yield "data: " + json.dumps(ev) + "\n\n"
        except Exception as e:  # never hang the stream open on an error
            yield "data: " + json.dumps({"type": "error", "message": str(e)}) + "\n\n"
            yield "data: " + json.dumps({"type": "done", "count": 0}) + "\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream", headers=_SSE_HEADERS)


def _sse(d: dict) -> str:
    return "data: " + json.dumps(d) + "\n\n"


@router.post("/analyze/widget")
async def analyze_widget(req: Request, principal: Principal = Depends(current_principal)) -> dict:
    """Recompute ONE widget with custom params — the agent's recalculate path. Body:
    {"ids":[...], "key":"clusters", "params":{...}}. params may carry `k`/`top`/`eps`/`group_by`,
    a `filter` subset, and `_derived`/`_derived_meta` (LLM-coded columns). Pure numpy → ANON-OK."""
    try:
        body = await req.json()
    except Exception:
        body = {}
    ids = [str(i) for i in (body.get("ids") or []) if i]
    key = str(body.get("key") or "")
    params = body.get("params") if isinstance(body.get("params"), dict) else {}
    dataset_id = str(body.get("dataset_id") or "").strip()
    if bool(body.get("as_table")) and ids:           # DATA lens over a node selection / full pages
        src = "full" if str(body.get("source") or "").lower() == "full" else "nodes"
        ctx = await tb.build_node_table_context(principal.viewer, ids, src)
        if not ctx.recs:
            return {"key": key, "payload": {"available": False, "error": "no accessible nodes"}}
        return {"key": key, "payload": ds.compute_widget_on(ctx, key, params, allowed=ds._NODE_TABLE_ALLOWED)}
    if dataset_id:                                   # DATA mode: recompute one widget over a table
        ctx = await _load_tabular_ctx(principal, dataset_id, params)
        if ctx is None:
            return {"key": key, "payload": {"available": False, "error": "dataset not found"}}
        return {"key": key, "payload": ds.compute_widget_on(ctx, key, params, allowed=ds._TABULAR_ALLOWED)}
    payload = await ds.compute_widget(principal.viewer, ids, key, params)
    return {"key": key, "payload": payload}


@router.post("/analyze/upload")
async def analyze_upload(req: Request, principal: Principal = Depends(require_login)) -> dict:
    """DATA mode: ingest a CSV/pasted table → a stored dataset the workbench can analyze (numpy, free).
    Body: {"name": "...", "csv": "<text>"} OR {"name","headers":[...],"rows":[[...]]}. Login required
    (datasets are per-user); tier caps bound rows/cols/#datasets. Returns {dataset_id, columns, ...}."""
    body = await _read_json_capped(req, _MAX_CSV_CHARS + 1_000_000)   # hard cap, ignores Content-Length
    caps = await _caps_for(principal)
    name = str(body.get("name") or "Dataset")[:80]
    headers = body.get("headers")
    rows = body.get("rows")
    if isinstance(headers, list) and isinstance(rows, list):
        headers = [str(h)[:200] for h in headers[:caps["cols"]]]
        rows = [[str(c)[:tb.MAX_CELL] for c in (r or [])[:caps["cols"]]] for r in rows[:caps["rows"]]
                if isinstance(r, list)]
    else:
        csv_text = body.get("csv")
        if not isinstance(csv_text, str) or not csv_text.strip():
            raise HTTPException(status_code=400, detail="Provide CSV text or headers+rows.")
        if len(csv_text) > _MAX_CSV_CHARS:
            raise HTTPException(status_code=413, detail="File too large.")
        headers, rows = tb.parse_csv(csv_text)
        headers = headers[:caps["cols"]]
        rows = [r[:caps["cols"]] for r in rows[:caps["rows"]]]
    if not headers or not rows:
        raise HTTPException(status_code=400, detail="Could not parse any rows.")
    types = tb.infer_types(headers, rows)
    try:
        rec = await ds_store.create_dataset(principal.user_id, principal.viewer.tenant_id, name,
                                            headers, rows, types, max_datasets=caps["datasets"])
    except ValueError:
        raise HTTPException(status_code=413, detail="Dataset too large for this install's limit.")
    manifest = {"numeric": [c["name"] for c in types if c["kind"] == "numeric"],
                "categorical": [c["name"] for c in types if c["kind"] == "categorical"],
                "datetime": [c["name"] for c in types if c["kind"] == "datetime"],
                "text": [c["name"] for c in types if c["kind"] == "text"]}
    return {"dataset_id": rec["dataset_id"], "name": rec["name"], "n_rows": rec["n_rows"],
            "n_cols": rec["n_cols"], "columns": types, "manifest": manifest, "caps": caps}


@router.get("/analyze/datasets")
async def analyze_datasets(principal: Principal = Depends(require_login)) -> dict:
    return {"datasets": await ds_store.list_datasets(principal.user_id)}


@router.delete("/analyze/datasets/{dataset_id}")
async def analyze_dataset_delete(dataset_id: str, principal: Principal = Depends(require_login)) -> dict:
    try:                                              # a non-UUID id must not 500
        return {"deleted": await ds_store.delete_dataset(dataset_id, principal.user_id)}
    except Exception:
        return {"deleted": False}


@router.post("/analyze/columns")
async def analyze_columns(req: Request, principal: Principal = Depends(require_login)) -> StreamingResponse:
    """LLM qualitative coding → new structured columns over the node set. Body:
    {"ids":[...], "request":"code by study type, stance, region", "filter":{...}?}. Paid (LLM).
    Streams the designed scheme, coding progress, then the {derived, meta} columns the frontend folds
    back into the free engine (cluster / box-plot / pivot BY the coded field)."""
    plan = await billing_mod.resolve_llm_access(principal.user_id, principal.viewer.tenant_id)
    if plan is None:
        raise HTTPException(status_code=402, detail="AI is not set up on this install. An admin connects a model (see docs/models.md).")
    try:
        body = await req.json()
    except Exception:
        body = {}
    ids = [str(i) for i in (body.get("ids") or []) if i]
    request = str(body.get("request") or "")
    filt = body.get("filter") if isinstance(body.get("filter"), dict) else None
    viewer = principal.viewer

    async def gen():
        try:
            async for ev in wb_agent.derive_columns(viewer, ids, request, plan, filter=filt):
                yield _sse(ev)
        except Exception as e:
            yield _sse({"type": "error", "message": str(e)})
            yield _sse({"type": "done", "count": 0})

    return StreamingResponse(gen(), media_type="text/event-stream", headers=_SSE_HEADERS)


@router.post("/analyze/recover_dates")
async def analyze_recover_dates(req: Request, principal: Principal = Depends(require_editor)) -> StreamingResponse:
    """Paid: LLM date recovery for undated nodes in the selection. The free tier honestly EXCLUDES
    undated nodes from publish-date trends; this reads each undated node's own text/URL and extracts a
    real publication date when one exists (strictly validated, never guessed), persisting it to the
    graph so trends improve permanently. Body: {"ids":[...], "cap": 30?}. Streams progress."""
    plan = await billing_mod.resolve_llm_access(principal.user_id, principal.viewer.tenant_id)
    if plan is None:
        raise HTTPException(status_code=402, detail="AI is not set up on this install. An admin connects a model (see docs/models.md).")
    try:
        body = await req.json()
    except Exception:
        body = {}
    ids = [str(i) for i in (body.get("ids") or []) if i]
    try:
        cap = max(1, min(60, int(body.get("cap") or 30)))
    except (TypeError, ValueError):
        cap = 30
    viewer = principal.viewer

    async def gen():
        try:
            async for ev in wb_agent.recover_dates(viewer, ids, plan, cap=cap):
                yield _sse(ev)
        except Exception as e:
            yield _sse({"type": "error", "message": str(e)})
            yield _sse({"type": "done", "recovered": 0})

    return StreamingResponse(gen(), media_type="text/event-stream", headers=_SSE_HEADERS)


@router.post("/analyze/present")
async def analyze_present(req: Request, principal: Principal = Depends(require_login)) -> dict:
    """Paid: AI Present — a natural-language request ("show revenue by region", "how are these trending")
    becomes a VALIDATED chart spec + zero-LLM-computed data the viewer renders dynamically. Works over a
    node selection, node-as-data (as_table+source), or an uploaded dataset (dataset_id)."""
    plan = await billing_mod.resolve_llm_access(principal.user_id, principal.viewer.tenant_id)
    if plan is None:
        raise HTTPException(status_code=402, detail="AI is not set up on this install. An admin connects a model (see docs/models.md).")
    try:
        body = await req.json()
    except Exception:
        body = {}
    ids = [str(i) for i in (body.get("ids") or []) if i]
    question = str(body.get("question") or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Ask what you want to see.")
    dataset_id = str(body.get("dataset_id") or "").strip()
    dctx = None
    if dataset_id:
        dctx = await _load_tabular_ctx(principal, dataset_id, {})
        if dctx is None:
            return {"ok": False, "error": "dataset not found"}
    elif bool(body.get("as_table")) and ids:
        src = "full" if str(body.get("source") or "").lower() == "full" else "nodes"
        dctx = await tb.build_node_table_context(principal.viewer, ids, src)
    try:
        return await wb_agent.present(principal.viewer, ids, question, plan, dataset_ctx=dctx)
    except Exception as e:
        return {"ok": False, "error": str(e)[:200]}


@router.post("/analyze/ask")
async def analyze_ask(req: Request, principal: Principal = Depends(require_login)) -> StreamingResponse:
    """Ask-the-data: a research question over the set. The LLM plans which numeric analyses answer it,
    runs them, reads the relevant sources, and writes a cited answer. Body:
    {"ids":[...], "question":"...", "filter":{...}?, "derived":{...}?, "derived_meta":{...}?}. Paid."""
    plan = await billing_mod.resolve_llm_access(principal.user_id, principal.viewer.tenant_id)
    if plan is None:
        raise HTTPException(status_code=402, detail="AI is not set up on this install. An admin connects a model (see docs/models.md).")
    try:
        body = await req.json()
    except Exception:
        body = {}
    ids = [str(i) for i in (body.get("ids") or []) if i]
    question = str(body.get("question") or "")
    filt = body.get("filter") if isinstance(body.get("filter"), dict) else None
    derived = body.get("derived") if isinstance(body.get("derived"), dict) else None
    derived_meta = body.get("derived_meta") if isinstance(body.get("derived_meta"), dict) else None
    deep = bool(body.get("deep"))   # also grow the web for the question before analysing the set
    viewer = principal.viewer

    async def gen():
        try:
            async for ev in wb_agent.ask_data(viewer, ids, question, plan, filter=filt,
                                               derived=derived, derived_meta=derived_meta, deep=deep):
                yield _sse(ev)
        except Exception as e:
            yield _sse({"type": "token", "text": f"Ask failed: {e}"})
            yield _sse({"type": "done", "count": 0})

    return StreamingResponse(gen(), media_type="text/event-stream", headers=_SSE_HEADERS)


@router.post("/analyze/interpret")
async def analyze_interpret(req: Request, principal: Principal = Depends(require_login)) -> StreamingResponse:
    """Interpret ONE widget's current output in plain research terms. Body:
    {"ids":[...], "key":"clusters", "payload":{...}?, "question":"..."?}. Paid (LLM). If `payload` is
    omitted the widget is recomputed server-side so there's always evidence to ground the explanation."""
    plan = await billing_mod.resolve_llm_access(principal.user_id, principal.viewer.tenant_id)
    if plan is None:
        raise HTTPException(status_code=402, detail="AI is not set up on this install. An admin connects a model (see docs/models.md).")
    try:
        body = await req.json()
    except Exception:
        body = {}
    ids = [str(i) for i in (body.get("ids") or []) if i]
    key = str(body.get("key") or "")
    payload = body.get("payload") if isinstance(body.get("payload"), dict) else None
    question = str(body.get("question") or "")
    viewer = principal.viewer

    async def gen():
        try:
            async for ev in wb_agent.interpret_widget(viewer, ids, key, payload, plan, question=question):
                yield _sse(ev)
        except Exception as e:
            yield _sse({"type": "token", "text": f"Interpretation failed: {e}"})
            yield _sse({"type": "done"})

    return StreamingResponse(gen(), media_type="text/event-stream", headers=_SSE_HEADERS)


@router.post("/analyze/adjust")
async def analyze_adjust(req: Request, principal: Principal = Depends(require_login)) -> dict:
    """LLM-powered Adjust (paid): turn free-form wording ("split this into ten groups by website")
    into widget recompute params. Body: {"key":"clusters","text":"...","allowed":["k"]}. Returns
    {"params": {...}} — {} when the request doesn't map. The zero-LLM grammar handles the strict
    forms client-side for everyone; this fallback only sees what that grammar rejected."""
    plan = await billing_mod.resolve_llm_access(principal.user_id, principal.viewer.tenant_id)
    if plan is None:
        raise HTTPException(status_code=402, detail="AI is not set up on this install. An admin connects a model (see docs/models.md).")
    try:
        body = await req.json()
    except Exception:
        body = {}
    key = str(body.get("key") or "")
    text = str(body.get("text") or "").strip()
    allowed = [str(a) for a in (body.get("allowed") or [])
               if str(a) in ("k", "top", "group_by", "rows", "cols", "split", "by", "field",
                             "color", "proj", "size", "x", "y",
                             # Statistics & Inference recompute params.
                             "outcome", "predictors", "method", "test", "treatment", "covariates",
                             "row_field", "col_field", "series", "time_field", "agg", "horizon",
                             "date_mode")]
    if not key or not text or not allowed:
        return {"params": {}}
    try:
        params = await wb_agent.adjust_widget_params(text, key, allowed, plan)
    except Exception:
        params = {}
    return {"params": params}


@router.post("/analyze/expand")
async def analyze_expand(req: Request, principal: Principal = Depends(current_principal)) -> dict:
    """Workbench engine A — gather EXISTING brain nodes relevant to the selection (mean-embedding ANN,
    permission-scoped). Body: {"ids":[...], "count": N|0}. count 0 = auto. ANON-OK (read-only)."""
    try:
        body = await req.json()
    except Exception:
        body = {}
    ids = [str(i) for i in (body.get("ids") or []) if i]
    count = int(body.get("count") or 0)
    from analysis import augment
    return await augment.related_existing(principal.viewer, ids, count)


@router.post("/analyze/grow_related")
async def analyze_grow_related(req: Request, principal: Principal = Depends(require_login)) -> StreamingResponse:
    """Workbench engine B — web-grow NEW nodes relevant to the selection and stream them so the caller
    can fold them into the analysis. Body: {"ids":[...], "count": N|0, "query": "optional override"}.
    Derives a search query from the selection (zero-LLM TF-IDF) then runs the normal grow pipeline."""
    try:
        body = await req.json()
    except Exception:
        body = {}
    ids = [str(i) for i in (body.get("ids") or []) if i]
    count = int(body.get("count") or 0)
    q_override = str(body.get("query") or "").strip()
    viewer = principal.viewer

    async def gen():
        try:
            from analysis import augment
            from graphs import web_growth_graph
            q = q_override or await augment.derive_query(viewer, ids)
            if not q or len(q) < 4:
                yield _sse({"type": "error", "message": "Could not derive a search query from the selection."})
                yield _sse({"type": "done", "ids": [], "count": 0})
                return
            yield _sse({"type": "query", "query": q})
            plan = await billing_mod.extraction_plan(getattr(viewer, "tenant_id", None) or "")
            mr = count if count > 0 else 12          # auto: a modest grow
            new_ids: list[str] = []
            async for ev in web_growth_graph.stream(q, viewer, plan, max_results=mr):
                t = ev.get("type")
                if t == "searching":
                    yield _sse(ev)
                elif t == "node" and ev.get("item"):
                    it = ev["item"]
                    if it.get("id"):
                        new_ids.append(it["id"])
                    yield _sse({"type": "node", "item": {"id": it.get("id"), "label": it.get("label"),
                                                         "snippet": (it.get("snippet") or "")[:160]}})
            yield _sse({"type": "done", "ids": new_ids, "count": len(new_ids)})
        except Exception as e:
            yield _sse({"type": "error", "message": str(e)})
            yield _sse({"type": "done", "ids": [], "count": 0})

    return StreamingResponse(gen(), media_type="text/event-stream", headers=_SSE_HEADERS)


@router.post("/analyze/predict")
async def analyze_predict(req: Request, principal: Principal = Depends(current_principal)) -> dict:
    """Supervised k-NN predict/tag over the selection's embeddings. Body: {"ids":[...],
    "labeled": {qa_id: label}}. ANON-OK — pure k-NN, no LLM, so it's free for the public."""
    try:
        body = await req.json()
    except Exception:
        body = {}
    ids = [str(i) for i in (body.get("ids") or []) if i]
    labeled = body.get("labeled") or {}
    return await pred.predict_labels(principal.viewer, ids, labeled)


@router.post("/analyze/insights")
async def analyze_insights(req: Request, principal: Principal = Depends(require_login)) -> StreamingResponse:
    """LLM map-reduce Insights report over the posted node ids. Body: {"ids": [...], "focus": "..."}.
    Needs the install's AI model (it is an LLM feature)."""
    plan = await billing_mod.resolve_llm_access(principal.user_id, principal.viewer.tenant_id)
    if plan is None:
        raise HTTPException(status_code=402, detail="AI is not set up on this install. An admin connects a model (see docs/models.md).")
    try:
        body = await req.json()
    except Exception:
        body = {}
    ids = [str(i) for i in (body.get("ids") or []) if i]
    focus = str(body.get("focus") or "")
    include_sources = bool(body.get("include_sources") or False)
    viewer = principal.viewer

    async def gen():
        try:
            async for ev in ins.insights_stream(viewer, ids, plan, focus=focus,
                                                 include_sources=include_sources):
                yield "data: " + json.dumps(ev) + "\n\n"
        except Exception as e:
            yield "data: " + json.dumps({"type": "token", "text": f"Insights failed: {e}"}) + "\n\n"
            yield "data: " + json.dumps({"type": "done", "count": 0}) + "\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream", headers=_SSE_HEADERS)
