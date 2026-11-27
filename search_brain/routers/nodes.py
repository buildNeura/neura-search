"""Node creation + read (community / accredited), the feedback/correction loop (MH3),
and a seed endpoint for demos."""
from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel
from loguru import logger

from models import CreateNodeRequest, NodeResponse, SeedRequest
from generation.qa_pipeline import fill_missing
from graph.nodes import (create_node, get_node, get_node_admin, add_flag,
                         set_node_status, update_completion, endorse, set_canonical,
                         set_visibility, verify_author)
from database import get_pool as get_shared_pool   # sb_events lives on the shared DB
from auth import current_principal, require_login, require_admin, Principal, require_editor
import billing as billing_mod

router = APIRouter(prefix="/brain", tags=["nodes"])


def _evidence_of(node: dict) -> str | None:
    """Verbatim source quote from a node's stored provenance (trust receipt). None if absent."""
    p = node.get("provenance")
    if isinstance(p, str):
        try:
            p = json.loads(p)
        except Exception:
            p = None
    if isinstance(p, dict):
        from retrieval.highlight import clean_quote
        return clean_quote(p.get("evidence") or "") or None
    return None


async def _log_event(event_type: str, qa_id: str, principal: Principal, payload: dict | None = None) -> None:
    """Record a feedback/correction event (MH3) on the shared DB. Best-effort."""
    import json
    try:
        pool = await get_shared_pool()
        tid = getattr(principal.viewer, "tenant_id", None)
        await pool.execute(
            "INSERT INTO sb_events (event_type, qa_id, tenant_id, payload) "
            "VALUES ($1,$2::uuid,$3::uuid,$4::jsonb)",
            event_type, qa_id, (tid or None), json.dumps(payload or {}))
    except Exception:
        pass


def _can_edit(node: dict, principal: Principal) -> bool:
    if principal.is_platform_admin:
        return True
    cb = node.get("created_by") or {}
    if isinstance(cb, str):
        import json
        try:
            cb = json.loads(cb)
        except Exception:
            cb = {}
    return bool(principal.user_id) and cb.get("user_id") == principal.user_id


async def _create(req: CreateNodeRequest, principal: Principal | None = None, plan=None) -> dict:
    if not (req.question or req.answer):
        raise HTTPException(status_code=400, detail="Provide at least a question or an answer.")
    # SECURITY (charter: never trust client-supplied ids/kind/order). Page-Partitioning fields
    # (node_kind/seq/page_no/para_no/tag_id/para_hash) and the raw-source linkage (source_id) are
    # SERVER-INTERNAL — only the tiler / ingest pipeline (which call create_node directly, bypassing
    # this client-facing wrapper) may set them. A hand-created node is always a plain 'node'. Forcing
    # them here stops a logged-in client from: claiming a 'page' anchor / 'para' identity, squatting or
    # colliding a citation tag_id (unique index → 500/DoS), or injecting a fake paragraph into another
    # page's reconstruction via a source_id it doesn't own.
    req.node_kind = "node"
    req.page_no = req.para_no = req.seq = None
    req.tag_id = req.para_hash = None
    req.source_id = None
    # image_urls render as <img src> in the viewer — apply the same http(s) allowlist + caps the
    # tiler enforces (tiling._media), so a client can't store javascript:/data: URIs or URL walls.
    req.image_urls = [u.strip() for u in (req.image_urls or [])
                      if isinstance(u, str) and len(u.strip()) < 1000
                      and u.strip().lower().startswith(("http://", "https://"))][:6] or None
    # Tenancy comes from the authenticated principal, never the client. Non-public nodes
    # scope to the creator's active tenant (solo = personal, company = org).
    if principal and not principal.is_anonymous:
        if req.visibility != "public":
            req.tenant_id = principal.viewer.tenant_id
        # Attribute the node to its creator so it's listable under "Saved" and editable by them
        # (the client never sends created_by — tenancy/identity always come from the principal).
        from models import CreatedBy
        if req.created_by is None:
            req.created_by = CreatedBy()
        if not req.created_by.user_id:
            req.created_by.user_id = principal.user_id
    filled = await fill_missing(req.question, req.answer, req.theme, plan)
    tokens = filled.pop("_tokens", 0)
    if not filled["question"] or not filled["answer"]:
        raise HTTPException(status_code=422, detail="Could not complete node (missing question/answer).")
    # Stamp provenance from the generating plan so the node records the model that produced it
    # (else create_node falls through to gen_model='unknown'). Don't clobber a value the caller set.
    if req.gen_model is None:
        req.gen_model = getattr(plan, "model", None)
        req.gen_provider = getattr(plan, "provider", None)
    node = await create_node(req, filled)
    if plan is not None and getattr(plan, "meter", False) and getattr(plan, "tenant_id", None):
        try:
            await billing_mod.record_usage(plan.tenant_id, tokens)
        except Exception:
            pass
    return node


@router.post("/nodes", response_model=NodeResponse)
async def create(req: CreateNodeRequest, principal: Principal = Depends(require_editor)) -> NodeResponse:
    # Node completion uses the LLM → require an active sub or BYOM (no free LLM). User-driven node
    # creation/synthesis runs on — and is stamped with — the INTERACTIVE tier model, not the
    # index-building extraction model (the crawler/ingest/growth paths keep extraction_plan).
    plan = await billing_mod.resolve_llm_access(principal.user_id, principal.viewer.tenant_id)
    if plan is None:
        raise HTTPException(status_code=402, detail="AI is not set up on this install. An admin connects a model (see docs/models.md).")
    return NodeResponse(**await _create(req, principal, plan))


@router.get("/nodes/mine")
async def my_nodes(principal: Principal = Depends(require_login)) -> dict:
    """The current user's saved/created nodes, newest first — backs the 'Saved' pane.
    (Declared before /nodes/{qa_id} so 'mine' isn't captured as an id.)"""
    from graph.nodes import list_my_nodes
    return {"nodes": await list_my_nodes(principal.user_id)}


# MH2: a node whose last verification is older than this is flagged "stale" in the UI.
_STALE_DAYS = 90


def _staleness(node: dict) -> tuple[str | None, bool]:
    """Return (ISO last_verified_at, is_stale) for the node-detail payload (MH2)."""
    import datetime as _dt
    lv = node.get("last_verified_at")
    if not lv:
        return None, False
    if lv.tzinfo is None:
        lv = lv.replace(tzinfo=_dt.timezone.utc)
    stale = (_dt.datetime.now(_dt.timezone.utc) - lv).days > _STALE_DAYS
    return lv.isoformat(), stale


def public_author(node: dict) -> dict | None:
    """Whitelisted PUBLIC attribution from created_by — byline + trust badges, never user_id.
    Returns None for anonymized/attribution-less nodes. Shared with the dev API (t_get_node)."""
    cb = node.get("created_by")
    if isinstance(cb, str):
        try:
            cb = json.loads(cb)
        except Exception:
            cb = None
    if not isinstance(cb, dict) or not (cb.get("name") or "").strip():
        return None
    return {
        "name": cb["name"],
        "credentials": cb.get("credentials") or None,       # "title · company" from the profile
        "profile_url": cb.get("profile_url") or None,       # LinkedIn URL
        "verified": cb.get("verification_status") == "verified",   # LinkedIn-verified identity
        "accredited": node.get("origin") == "user_accredited",     # admin-accredited (tier 3)
    }


@router.get("/authors/{user_id}")
async def author_profile(user_id: str) -> dict:
    """PUBLIC author profile — the LinkedIn-certified story behind a byline. Only exists for
    users with at least one PUBLIC, attributed node (publishing publicly with attribution IS
    the opt-in; anonymized nodes carry no author, and users with no public nodes 404). Serves
    name/credentials/LinkedIn/verified/accredited + recent public contributions — never email
    or any other account internals."""
    from database import get_pool, get_knowledge_pool
    kpool = await get_knowledge_pool()
    rows = await kpool.fetch(
        """SELECT qa_id::text AS qa_id, label, origin, created_at
           FROM sb_qa_nodes
           WHERE visibility='public' AND status='active' AND created_by->>'user_id' = $1
           ORDER BY created_at DESC LIMIT 12""", user_id)
    if not rows:
        raise HTTPException(status_code=404, detail="No public author profile.")
    total = await kpool.fetchval(
        "SELECT count(*) FROM sb_qa_nodes WHERE visibility='public' AND status='active' "
        "AND created_by->>'user_id' = $1", user_id)
    pool = await get_pool()
    u = await pool.fetchrow(
        "SELECT full_name, title, company, linkedin_url, COALESCE(linkedin_verified,FALSE) AS lv, "
        "avatar_url FROM users WHERE user_id=$1::uuid", user_id)
    if not u:
        raise HTTPException(status_code=404, detail="No public author profile.")
    import billing as billing_mod
    accredited = user_id in ((await billing_mod.get_setting("verified_authors", {})).get("ids") or [])
    creds = " · ".join(x for x in (u["title"], u["company"]) if x) or None
    return {
        "name": u["full_name"], "credentials": creds, "avatar_url": u["avatar_url"],
        "profile_url": u["linkedin_url"], "verified": bool(u["lv"]), "accredited": accredited,
        "public_nodes": int(total or 0),
        "recent": [{"qa_id": r["qa_id"], "label": r["label"],
                    "created_at": r["created_at"].isoformat() if r["created_at"] else None,
                    "accredited": r["origin"] == "user_accredited"} for r in rows],
    }


@router.get("/nodes/{qa_id}", response_model=NodeResponse)
async def read(qa_id: str, principal: Principal = Depends(current_principal)) -> NodeResponse:
    node = await get_node(qa_id, principal.viewer)
    if not node:
        raise HTTPException(status_code=404, detail="Node not found or not visible.")
    last_verified, stale = _staleness(node)
    # Extract-mode surface: whitelisted metadata keys only (never the raw JSONB) — the taught
    # page verb on launcher nodes, and the structured fields on extracted item nodes.
    meta = node.get("metadata") or {}
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except Exception:
            meta = {}
    _EXTRACT_KEYS = ("page_verb", "page_kind", "extract_kind", "item_url", "price", "currency",
                     "rating", "review_count", "author", "date", "videos", "attrs", "extracted_at")
    extract = {k: meta[k] for k in _EXTRACT_KEYS if meta.get(k) not in (None, "", [], {})}
    from retrieval.highlight import strip_para_tags
    return NodeResponse(
        qa_id=node["qa_id"],
        question="",  # secret sauce — the match-key question is never exposed to clients

        # Inline positional tags are machine provenance — stripped from the human node panel
        # (the developer API/MCP surfaces keep them).
        answer=strip_para_tags(node["answer"]),
        label=node.get("label"),
        hover_sentence=node.get("hover_sentence"),
        topic=node.get("topic"),
        entities=node.get("entities") or [],
        origin=node["origin"],
        visibility=node["visibility"],
        source_url=node.get("source_url"),
        why_created=node.get("why_created"),
        modalities=node.get("modalities") or ["text"],
        llm_completed_fields=node.get("llm_completed_fields") or [],
        evidence=_evidence_of(node),
        canonical=bool(node.get("canonical")),
        endorsed=int(node.get("endorsed") or 0) > 0,
        last_verified_at=last_verified,
        stale=stale,
        can_edit=_can_edit(node, principal),
        superseded_by=node.get("superseded_by"),
        image_urls=node.get("image_urls") or [],
        extract=extract or None,
        author=public_author(node),
    )


@router.post("/nodes/{qa_id}/enrich")
async def enrich_node(qa_id: str, request: Request,
                      principal: Principal = Depends(current_principal)) -> dict:
    """On-click enrichment: deepen a SHALLOW grow node into a rich Q&A node (scrape its source +
    extract), then supersede it. Server-funded extraction is SLOW (~tens of seconds/page), so this
    fires the work in the BACKGROUND and returns immediately with {"status":"enriching"}. The viewer
    polls GET /nodes/{id}; when `superseded_by` is set, it swaps in the rich node. Returns
    {"status":"ready"} when the node is already rich or has no external source (no work)."""
    node = await get_node(qa_id, principal.viewer)
    if not node:
        raise HTTPException(status_code=404, detail="Node not found or not visible.")
    if (node.get("llm_completed_fields") or []) or not node.get("source_url"):
        return {"status": "ready", "qa_id": qa_id}
    if node.get("superseded_by"):                       # already deepened by a prior/background pass
        return {"status": "ready", "qa_id": node["superseded_by"]}
    # Re-writing anything that is not public web knowledge is a change to shared company knowledge.
    if node.get("visibility") != "public":                 # unknown counts as private (fail closed)
        if principal.is_anonymous or "access:viewer" in principal.viewer.roles or not principal.viewer.tenant_id:
            raise HTTPException(status_code=403, detail="Refreshing this knowledge needs edit access.")
    # Abuse guard for anonymous callers (per-IP daily cap, shared with grow). Logged-in callers proceed.
    if principal.is_anonymous:
        from netutil import client_ip
        ip = client_ip(request)
        if not await billing_mod.anon_grow_allow(ip):
            raise HTTPException(status_code=429, detail="Too many requests today — please try again tomorrow.")
    tid = getattr(principal.viewer, "tenant_id", None)
    try:
        plan = await billing_mod.extraction_plan(tid or "")   # server-funded extraction model
    except Exception:
        plan = None
    from graphs.web_growth_graph import spawn_enrich_node
    spawn_enrich_node(qa_id, node.get("source_url") or "",
                      node.get("label") or node.get("topic") or "", plan,
                      raw_fallback=(node.get("answer") or node.get("context") or ""))
    return {"status": "enriching", "qa_id": qa_id}


# ---- Feedback & correction loop (MH3) ----
class FlagRequest(BaseModel):
    reason: str                       # e.g. "wrong" | "stale" | "duplicate" | "offensive"
    detail: str | None = None


@router.post("/nodes/{qa_id}/flag")
async def flag_node(qa_id: str, req: FlagRequest, principal: Principal = Depends(require_login)) -> dict:
    """Flag a node as wrong/stale/etc. Any logged-in member who can see it may flag (MH3)."""
    if not await get_node(qa_id, principal.viewer):     # permission-checked visibility
        raise HTTPException(status_code=404, detail="Node not found or not visible.")
    flag = {"reason": req.reason, "detail": req.detail, "by": principal.user_id}
    if not await add_flag(qa_id, flag):
        raise HTTPException(status_code=404, detail="Node not found.")
    await _log_event("flag", qa_id, principal, flag)
    return {"ok": True}


@router.post("/nodes/{qa_id}/regenerate", response_model=NodeResponse)
async def regenerate_node(qa_id: str, principal: Principal = Depends(require_editor)) -> NodeResponse:
    """Re-derive a node's generated fields from its existing answer/source (fix path, MH3).
    Owner or admin only; uses the LLM → requires a sub/BYOM."""
    node = await get_node_admin(qa_id)
    if not node or node.get("status") == "removed":
        raise HTTPException(status_code=404, detail="Node not found.")
    if not _can_edit(node, principal):
        raise HTTPException(status_code=403, detail="Only the author or an admin can regenerate this node.")
    if await billing_mod.resolve_llm_access(principal.user_id, principal.viewer.tenant_id) is None:
        raise HTTPException(status_code=402, detail="AI is not set up on this install. An admin connects a model (see docs/models.md).")
    eplan = await billing_mod.extraction_plan(principal.viewer.tenant_id)
    filled = await fill_missing(None, node["answer"], node.get("topic"), eplan)
    filled.pop("_tokens", 0)
    if not filled["question"] or not filled["answer"]:
        raise HTTPException(status_code=422, detail="Regeneration failed.")
    await update_completion(qa_id, filled)
    await _log_event("fix", qa_id, principal, {"action": "regenerate"})
    return NodeResponse(qa_id=qa_id, question="", answer=filled["answer"], label=filled.get("label"),
                        hover_sentence=filled.get("hover_sentence"), topic=filled.get("topic"),
                        entities=filled.get("entities") or [], origin=node["origin"],
                        visibility=node["visibility"], source_url=node.get("source_url"),
                        llm_completed_fields=filled.get("llm_completed_fields") or [])


@router.delete("/nodes/{qa_id}")
async def remove_node(qa_id: str, principal: Principal = Depends(require_editor)) -> dict:
    """Soft-remove a node (status='removed', kept in PG, dropped from retrieval). Owner/admin (MH3)."""
    node = await get_node_admin(qa_id)
    if not node:
        raise HTTPException(status_code=404, detail="Node not found.")
    if not _can_edit(node, principal):
        raise HTTPException(status_code=403, detail="Only the author or an admin can remove this node.")
    await set_node_status(qa_id, "removed")
    await _log_event("remove", qa_id, principal, {})
    return {"ok": True}


# ---- Publish / visibility toggle with provenance choice (MH1) ----
class VisibilityRequest(BaseModel):
    visibility: str                   # public | company | role
    anonymize: bool = False           # on make-public, strip company/author provenance


@router.patch("/nodes/{qa_id}/visibility")
async def change_visibility(qa_id: str, req: VisibilityRequest, principal: Principal = Depends(require_editor)) -> dict:
    """Make a node public/company/role, with a per-publish credited-vs-anonymized choice (MH1)."""
    if req.visibility not in ("public", "company", "role"):
        raise HTTPException(status_code=400, detail="visibility must be public|company|role")
    node = await get_node_admin(qa_id)
    if not node:
        raise HTTPException(status_code=404, detail="Node not found.")
    if not _can_edit(node, principal):
        raise HTTPException(status_code=403, detail="Only the author or an admin can change visibility.")
    await set_visibility(qa_id, req.visibility, principal.viewer.tenant_id, req.anonymize)
    await _log_event("publish", qa_id, principal, {"visibility": req.visibility, "anonymize": req.anonymize})
    return {"ok": True, "visibility": req.visibility, "anonymized": req.anonymize}


# ---- Accredited verification (admin) ----
class VerifyAuthorRequest(BaseModel):
    user_id: str


@router.post("/admin/verify_author")
async def verify_author_ep(req: VerifyAuthorRequest, _: Principal = Depends(require_admin)) -> dict:
    """Accredit a creator: their existing + future nodes rank as verified/accredited (authority boost)."""
    import billing as billing_mod
    cur = await billing_mod.get_setting("verified_authors", {})
    ids = list(set((cur.get("ids") or []) + [req.user_id]))
    await billing_mod.set_setting("verified_authors", {"ids": ids})
    n = await verify_author(req.user_id)
    return {"ok": True, "verified_user": req.user_id, "nodes_accredited": n}


# ---- Scholarly bulk ingest (admin) ----
class ScholarlyArticle(BaseModel):
    title: str
    text: str | None = None           # abstract/body to extract Q&A from (falls back to title)
    authors: list[str] | None = None
    venue: str | None = None
    year: int | None = None
    doi: str | None = None


@router.post("/admin/ingest_scholarly")
async def ingest_scholarly(articles: list[ScholarlyArticle], principal: Principal = Depends(require_admin)) -> dict:
    """Bulk-ingest scholarly articles as high-authority origin='scholarly' nodes with citation."""
    from generation.extract import extract_qa
    eplan = await billing_mod.extraction_plan(principal.viewer.tenant_id)
    created = 0
    for art in articles:
        citation = {"title": art.title, "authors": art.authors or [], "venue": art.venue,
                    "year": art.year, "doi": art.doi}
        body = (art.text or art.title or "").strip()
        if not body:
            continue
        pairs, _trunc, _u = await extract_qa(body, art.title, eplan)
        if not pairs:                 # no extractable facts → one node from title+abstract
            pairs = [{"question": art.title, "answer": body[:2000], "label": art.title[:60],
                      "hover_sentence": body[:200], "topic": "", "entities": []}]
        for p in pairs:
            req = CreateNodeRequest(origin="scholarly", visibility="public",
                                    citation=citation, source_url=(f"https://doi.org/{art.doi}" if art.doi else None),
                                    gen_model=getattr(eplan, "model", None), gen_provider=getattr(eplan, "provider", None))
            filled = {**p, "context": p.get("answer"),
                      "llm_completed_fields": ["question", "answer", "label", "hover_sentence", "topic", "entities"]}
            try:
                await create_node(req, filled)
                created += 1
            except Exception as e:
                logger.error(f"scholarly ingest: create_node failed: {e}")
    return {"ok": True, "created": created}


# ---- Expert endorsement / pin-as-canonical (NH4) ----
class CanonicalRequest(BaseModel):
    value: bool = True


@router.post("/nodes/{qa_id}/endorse")
async def endorse_node(qa_id: str, principal: Principal = Depends(require_admin)) -> dict:
    """Endorse a node as authoritative (NH4) — admin/curator action; boosts ranking."""
    if not await endorse(qa_id, principal.user_id or "admin"):
        raise HTTPException(status_code=404, detail="Node not found.")
    await _log_event("endorse", qa_id, principal, {})
    return {"ok": True}


@router.post("/nodes/{qa_id}/canonical")
async def canonical_node(qa_id: str, req: CanonicalRequest, principal: Principal = Depends(require_admin)) -> dict:
    """Pin/unpin a node as canonical (NH4) — boosts ranking weight."""
    if not await set_canonical(qa_id, req.value):
        raise HTTPException(status_code=404, detail="Node not found.")
    await _log_event("canonical", qa_id, principal, {"value": req.value})
    return {"ok": True, "canonical": req.value}


@router.get("/admin/flags")
async def list_flags(limit: int = 100, _: Principal = Depends(require_admin)) -> dict:
    """Admin review queue: nodes with open flags (MH3)."""
    from database import get_knowledge_pool
    limit = max(1, min(int(limit), 500))
    pool = await get_knowledge_pool()
    rows = await pool.fetch(
        "SELECT qa_id::text, label, topic, answer, flags, status, gen_model, gen_provider FROM sb_qa_nodes "
        "WHERE flags <> '[]'::jsonb ORDER BY jsonb_array_length(flags) DESC LIMIT $1", limit)
    return {"flagged": [dict(r) for r in rows], "count": len(rows)}


@router.get("/admin/model_provenance")
async def model_provenance(limit: int = 200, _: Principal = Depends(require_admin)) -> dict:
    """Admin-only: which model generated each node + a per-model rollup. INTERNAL — gen_model
    is never surfaced in any public payload; this endpoint is the way to inspect it."""
    from database import get_knowledge_pool
    limit = max(1, min(int(limit), 1000))
    pool = await get_knowledge_pool()
    rollup = await pool.fetch(
        "SELECT COALESCE(gen_model,'unknown') AS gen_model, COALESCE(gen_provider,'') AS gen_provider, "
        "COUNT(*) AS n FROM sb_qa_nodes GROUP BY 1,2 ORDER BY n DESC")
    # Per media-model rollup (vision/STT models that perceived raw image/audio/video nodes).
    by_media = await pool.fetch(
        "SELECT media_model, COALESCE(media_provider,'') AS media_provider, COUNT(*) AS n "
        "FROM sb_qa_nodes WHERE media_model IS NOT NULL GROUP BY 1,2 ORDER BY n DESC")
    recent = await pool.fetch(
        "SELECT qa_id::text, label, topic, gen_model, gen_provider, media_model, media_provider, "
        "modalities, created_at FROM sb_qa_nodes ORDER BY created_at DESC LIMIT $1", limit)
    return {"by_model": [dict(r) for r in rollup], "by_media_model": [dict(r) for r in by_media],
            "recent": [dict(r) for r in recent]}


@router.post("/admin/dedupe")
async def dedupe_nodes(_: Principal = Depends(require_admin)) -> dict:
    """Merge near-duplicate nodes (MH4): supersede the lower-authority/older of each near-dup pair."""
    from graph.dedup import dedupe
    return await dedupe()


@router.post("/admin/relabel_generic")
async def relabel_generic(limit: int = 5000, _: Principal = Depends(require_admin)) -> dict:
    """Backfill: re-derive meaningful, DISTINCT labels for already-grown nodes whose title is generic
    (bare site/nav names) or DUPLICATED (e.g. four nodes all named 'Y Combinator'). Zero-LLM — reuses
    the same heuristic + dedup as the grow path (topic + distinct entity / lead clause, then a unique
    suffix). Good labels are left untouched (and reserved so the relabelled ones don't collide)."""
    from collections import Counter
    from database import get_knowledge_pool
    from generation.extract import _is_generic_label, _specific_label, dedup_label
    pool = await get_knowledge_pool()
    rows = await pool.fetch(
        "SELECT qa_id::text AS id, label, topic, entities, answer, hover_sentence "
        "FROM sb_qa_nodes WHERE status='active' ORDER BY created_at DESC LIMIT $1",
        max(1, min(int(limit), 50000)))
    counts = Counter((r["label"] or "").strip().lower() for r in rows)
    seen: set[str] = set()
    targets = []
    for r in rows:
        cur = (r["label"] or "").strip()
        if counts[cur.lower()] > 1 or _is_generic_label(cur):
            targets.append(r)
        else:
            seen.add(cur.lower())          # reserve good unique labels so we never collide with them
    updates = []
    for r in targets:
        cur = (r["label"] or "").strip()
        ents = list(r["entities"] or [])
        topic = r["topic"] or ""
        if _is_generic_label(cur):
            # uninformative title → rebuild a meaningful one from topic/entities/lead
            base = _specific_label("", topic, ents, r["hover_sentence"] or r["answer"] or "", r["answer"] or "")
            if _is_generic_label(base):
                base = cur or "Result"
        else:
            base = cur                       # meaningful but DUPLICATED → keep it, just append a suffix
        new = dedup_label(base, seen, entities=ents, topic=topic)
        if new != cur:
            updates.append((r["id"], new))
    if updates:
        async with pool.acquire() as conn:
            await conn.executemany("UPDATE sb_qa_nodes SET label=$2 WHERE qa_id=$1::uuid", updates)
    return {"scanned": len(rows), "targeted": len(targets), "relabeled": len(updates)}


# ---- Page Partitioning Phase 6: all-at-once backfill (admin-gated, batched, resumable) ----
@router.post("/admin/tiling_backfill")
async def tiling_backfill_start(_: Principal = Depends(require_admin)) -> dict:
    """Start (or resume) the tiling backfill over existing sources, in the background.
    Resumable cursor + counters live in sb_settings('tiling_backfill'); POST .../stop halts it.
    Scope is per-source from the row (T1); re-runs are idempotent (unique-index skip)."""
    import asyncio
    import tiling_ingest
    state = await billing_mod.get_setting("tiling_backfill", {}) or {}
    if state.get("running"):
        return {"ok": False, "status": "already running", **{k: state.get(k) for k in
                ("cursor", "processed", "created")}}
    asyncio.create_task(tiling_ingest.backfill())
    return {"ok": True, "status": "started", "resumed_from": state.get("cursor")}


@router.get("/admin/tiling_backfill")
async def tiling_backfill_status(_: Principal = Depends(require_admin)) -> dict:
    return await billing_mod.get_setting("tiling_backfill", {}) or {"status": "never run"}


@router.post("/admin/tiling_backfill/stop")
async def tiling_backfill_stop(_: Principal = Depends(require_admin)) -> dict:
    state = await billing_mod.get_setting("tiling_backfill", {}) or {}
    state["stop"] = True
    await billing_mod.set_setting("tiling_backfill", state)
    return {"ok": True, "status": "stop requested (takes effect at the next batch boundary)"}


@router.post("/admin/seed")
async def seed(req: SeedRequest, principal: Principal = Depends(require_admin)) -> dict:
    created = [await _create(n) for n in req.nodes]
    return {"created": len(created), "qa_ids": [c["qa_id"] for c in created]}


@router.post("/admin/seed_samples")
async def seed_samples(principal: Principal = Depends(require_admin)) -> dict:
    """Load the built-in demo nodes so search returns hits on a fresh deploy. Admin only."""
    from pipeline.ingest import SAMPLE_NODES

    created = [await _create(n) for n in SAMPLE_NODES]
    return {"created": len(created), "qa_ids": [c["qa_id"] for c in created]}
