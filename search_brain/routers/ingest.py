"""
Ingestion (Phase 4): paste/import real text → extract Q&A nodes → persist (with
embeddings) → auto-rebuild edges + analytics so the graph, centrality and
communities refresh immediately. A self-served paste-and-ingest page lives at
/brain/ingest/view, ahead of full connectors (Slack/Drive/email) which feed the
same extract→node pipeline.
"""
from __future__ import annotations

import io

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.responses import HTMLResponse
from loguru import logger
from pydantic import BaseModel, Field

from models import CreateNodeRequest
from generation.extract import extract_qa, raw_extract
from graph.nodes import create_node
from graph import edges as edges_mod
from graph import analytics as analytics_mod
from auth import require_login, Principal, require_editor
import billing as billing_mod
import media_handlers
import ingest_guard
from fastapi import HTTPException, Request
from config import get_settings

settings = get_settings()

router = APIRouter(prefix="/brain", tags=["ingest"])


async def _require_llm_access(principal: Principal):
    """LLM Q&A-mining (deep extraction) requires a sub or BYOM. Returns the LlmPlan."""
    plan = await billing_mod.resolve_llm_access(principal.user_id, principal.viewer.tenant_id)
    if plan is None:
        raise HTTPException(status_code=402, detail="AI is not set up on this install. An admin connects a model (see docs/models.md).")
    return plan


# Default-fast doc/text ingestion: RAW mode stores the cleaned text straight into a node (NO LLM,
# milliseconds). `deep=True` opts into LLM Q&A-mining (extract_qa) for richer multi-node extraction.
LLM_FIELDS = ["question", "answer", "label", "hover_sentence", "topic", "entities"]


async def _extract_pairs(text: str, title: str | None, plan, deep: bool):
    """Pick the extractor: RAW (zero-LLM, fast) by default; LLM Q&A-mining when deep + a plan exists.
    Returns (pairs, truncated, usage)."""
    if deep and plan is not None:
        return await extract_qa(text, title, plan)
    return await raw_extract(text, title, plan)


class IngestRequest(BaseModel):
    text: str = Field(max_length=2_000_000)   # ~2MB cap: bounds the buffered/extracted body (memory-DoS guard)
    source_url: str | None = None
    title: str | None = None
    origin: str = "company"           # system|scholarly|user_public|user_accredited|company
    # scope is the preferred sharing control; `visibility` kept for backward-compat with the old page.
    scope: str | None = None          # public | personal | company | role | account
    visibility: str = "company"       # legacy: company (tenant-private, the default) | public (shared web brain)
    allowed_roles: list[str] = []     # role-scoped tokens when scope='role' (e.g. title:cto, dept:accounting)
    allowed_users: list[str] = []     # specific user_ids when scope='account'
    deep: bool = False                # opt-in LLM Q&A-mining (paid); default = fast RAW (no LLM)
    # tenant_id is NOT accepted from the client — it's derived from the authenticated principal.


# Ingest runs through the LangGraph (M-D); fall back to the plain flow if LangGraph
# is unavailable so a dependency hiccup never breaks ingestion.
try:
    from graphs import ingest_graph as _ingest_graph
    _GRAPH_INGEST = _ingest_graph.run_ingest
except Exception as _e:  # pragma: no cover
    logger.warning(f"LangGraph ingest unavailable, using plain flow: {_e}")
    _GRAPH_INGEST = None


async def _run_ingest(text: str, title: str | None, source_url: str | None,
                      origin: str, visibility: str, tenant_id: str | None, plan=None,
                      allowed_roles: list[str] | None = None, allowed_users: list[str] | None = None,
                      source_id: str | None = None, created_by: dict | None = None,
                      deep: bool = False) -> dict:
    if _GRAPH_INGEST is not None:
        return await _GRAPH_INGEST(text, title, source_url, origin, visibility, tenant_id, plan,
                                   allowed_roles, allowed_users, source_id, created_by, deep)
    return await _run_ingest_plain(text, title, source_url, origin, visibility, tenant_id, plan,
                                   allowed_roles, allowed_users, source_id, created_by, deep)


async def _run_ingest_plain(text: str, title: str | None, source_url: str | None,
                            origin: str, visibility: str, tenant_id: str | None, plan=None,
                            allowed_roles: list[str] | None = None, allowed_users: list[str] | None = None,
                            source_id: str | None = None, created_by: dict | None = None,
                            deep: bool = False) -> dict:
    """Extract nodes from text (RAW/no-LLM by default, LLM Q&A-mining when deep), persist them, then
    rebuild the graph. Plain (non-LangGraph) fallback."""
    if not (text or "").strip():
        return {"created": 0, "communities": 0, "truncated": False, "nodes": []}

    pairs, truncated, _usage = await _extract_pairs(text, title, plan, deep)
    if plan is not None and getattr(plan, "meter", False) and getattr(plan, "tenant_id", None):
        try:
            await billing_mod.record_usage(plan.tenant_id, _usage.get("total", 0))
        except Exception:
            pass
    created: list[dict] = []
    _gm = getattr(plan, "model", None); _gp = getattr(plan, "provider", None)
    for p in pairs:
        creq = CreateNodeRequest(
            origin=origin, visibility=visibility,
            source_url=source_url, tenant_id=tenant_id,
            allowed_roles=allowed_roles or [], allowed_users=allowed_users or [],
            source_id=source_id, created_by=created_by,
            theme=(p.get("topic") or None), gen_model=_gm, gen_provider=_gp,
        )
        filled = {
            **p,
            "context": p["answer"],
            # RAW nodes carry llm_completed_fields=[]; LLM-mined pairs get the full set.
            "llm_completed_fields": p.get("llm_completed_fields", LLM_FIELDS),
        }
        try:
            created.append(await create_node(creq, filled))
        except Exception as e:  # one bad node shouldn't sink the batch
            logger.error(f"ingest: create_node failed: {e}")

    rebuilt: dict = {}
    if created:
        await edges_mod.build_edges()
        rebuilt = await analytics_mod.rebuild_analytics()

    return {
        "created": len(created),
        "truncated": truncated,
        "communities": rebuilt.get("communities", 0),
        "nodes": [{"qa_id": c["qa_id"], "label": c.get("label"), "question": c["question"]} for c in created],
    }


def _file_to_text(filename: str, data: bytes) -> str:
    """Best-effort text extraction from an uploaded file by extension."""
    name = (filename or "").lower()
    try:
        if name.endswith(".pdf"):
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(data))
            # Bound pages processed (crafted PDFs can declare huge page counts → CPU/memory blowup).
            return "\n\n".join((pg.extract_text() or "") for pg in reader.pages[:2000])
        if name.endswith(".docx"):
            if not ingest_guard.docx_bomb_ok(data):   # zip decompression-bomb / not-a-valid-docx guard
                logger.warning(f"ingest: rejected docx (bomb guard / invalid zip): {filename}")
                return ""
            import docx
            d = docx.Document(io.BytesIO(data))
            return "\n\n".join(p.text for p in d.paragraphs if p.text.strip())
    except Exception as e:
        logger.error(f"ingest: failed to parse {filename}: {e}")
        return ""
    # .md / .txt / .csv / unknown → decode as text
    return data.decode("utf-8", errors="ignore")


async def _creator(principal: Principal) -> dict | None:
    """Build the node attribution (created_by) from the uploader's Neura profile (name + role/company
    + LinkedIn), so contributed knowledge carries who authored it."""
    if not principal.user_id:
        return None
    try:
        from database import get_pool
        pool = await get_pool()
        r = await pool.fetchrow(
            "SELECT full_name, title, company, linkedin_url, COALESCE(linkedin_verified,FALSE) AS lv "
            "FROM users WHERE user_id=$1::uuid", principal.user_id)
    except Exception:
        return None
    if not r:
        return {"user_id": principal.user_id}
    creds = " · ".join([x for x in (r["title"], r["company"]) if x]) or None
    return {"user_id": principal.user_id, "name": r["full_name"], "profile_url": r["linkedin_url"],
            "credentials": creds, "verification_status": "verified" if r["lv"] else None}


async def _solo_tenant(principal: Principal) -> str | None:
    """The caller's PERSONAL (solo) tenant — so 'personal' uploads stay private even when the
    user's active workspace is a company. One member ⇒ visibility='company' on it = 'only me'."""
    if not principal.user_id:
        return None
    try:
        from database import get_pool
        pool = await get_pool()
        return await pool.fetchval(
            "SELECT tenant_id::text FROM tenants WHERE owner_user_id=$1::uuid AND kind='solo' LIMIT 1",
            principal.user_id)
    except Exception:
        return None


async def _resolve_scope(principal: Principal, scope: str | None, visibility: str,
                         allowed_roles: list[str], allowed_users: list[str]) -> tuple:
    """Map a sharing scope → (visibility, tenant_id, allowed_roles, allowed_users).
    Falls back to the legacy `visibility` field when no scope is given, and to company-only when
    neither is: a company's knowledge is never public unless someone chose so. role/account require a
    company tenant + write access (gated by the caller). The uploader is always added to
    allowed_users on account scope so they keep access to their own upload."""
    v = (scope or visibility or "company").lower()
    tid = principal.viewer.tenant_id
    roles = [r for r in (allowed_roles or []) if r]
    users = [u for u in (allowed_users or []) if u]
    if v == "public":
        return "public", None, [], []
    if v == "personal":
        return "company", (await _solo_tenant(principal)) or tid, [], []
    if v == "company":
        return "company", tid, [], []
    if v == "role":
        return "role", tid, roles, []
    if v == "account":
        if principal.user_id and principal.user_id not in users:
            users.append(principal.user_id)
        return "account", tid, [], users
    return "company", tid, [], []   # safe default


@router.post("/ingest")
async def ingest(req: IngestRequest, principal: Principal = Depends(require_editor)) -> dict:
    # RAW (default) is free + instant — no LLM, no paywall. `deep` opts into LLM Q&A-mining (gated).
    # Free-tier daily ingest cap (same abuse guard as file upload; paste also creates public nodes).
    _tq = await billing_mod.tenant_quota(principal.viewer.tenant_id) if principal.viewer.tenant_id else {"premium": False}
    _ok, _why = await billing_mod.free_ingest_allow(principal.user_id, bool(_tq.get("premium")))
    if not _ok:
        raise HTTPException(status_code=429, detail=_why)
    eplan = None
    if req.deep:
        await _require_llm_access(principal)  # gate: deep AI extraction needs a sub/BYOM
        eplan = await billing_mod.extraction_plan(principal.viewer.tenant_id)
    vis, tid, roles, users = await _resolve_scope(
        principal, req.scope, req.visibility, req.allowed_roles, req.allowed_users)
    # Drop a non-public source_url (javascript:/data: → stored XSS; internal host → SSRF when the
    # node is later scraped server-side). Applies to the always-on paste path too, not just uploads.
    safe_src = ingest_guard.sanitize_source_url(req.source_url)
    return await _run_ingest(req.text, req.title, safe_src, req.origin, vis, tid, eplan,
                             allowed_roles=roles, allowed_users=users,
                             created_by=await _creator(principal), deep=req.deep)


def _split_csv(s: str | None) -> list[str]:
    """Parse a comma-separated multipart form field into a clean list."""
    return [x.strip() for x in (s or "").split(",") if x.strip()]


@router.post("/ingest/file")
async def ingest_file(
    request: Request,
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    source_url: str | None = Form(default=None),
    origin: str = Form(default="company"),
    scope: str | None = Form(default=None),          # public | personal | company | role | account
    visibility: str = Form(default="company"),       # legacy fallback when scope is unset
    allowed_roles: str | None = Form(default=None),  # comma-separated tokens for scope='role'
    allowed_users: str | None = Form(default=None),  # comma-separated user_ids for scope='account'
    deep: bool = Form(default=False),                 # opt-in LLM Q&A-mining (paid); default = fast RAW
    principal: Principal = Depends(require_editor),
) -> dict:
    """Upload a document (PDF/DOCX/MD/TXT/CSV) OR media (image/audio/video). Documents are parsed to
    text (pypdf/python-docx — NO LLM) and become nodes via fast RAW extraction by default (milliseconds,
    no model call); `deep=true` opts into LLM Q&A-mining. Media runs through the tiered extractors
    (free self-hosted neura-media, or paid vision/STT). The ORIGINAL file + clean text are archived as a
    distinct upload layer (sb_sources, source_kind='upload'), nodes linked to it. Login-required."""
    if not settings.file_uploads_enabled:   # kill switch (config.file_uploads_enabled)
        raise HTTPException(status_code=403, detail="File uploads are temporarily disabled.")
    fname = file.filename or ""
    # Server-side extension allow-list (the client `accept=` is advisory only — the server accepts
    # any extension otherwise, storing arbitrary files as junk text).
    if not ingest_guard.ext_allowed(fname):
        raise HTTPException(status_code=415, detail="Unsupported file type.")
    # Size guard (memory-DoS): reject early on the declared Content-Length, then hard-enforce on the
    # bytes actually read (Content-Length can be spoofed/absent). Whole file is buffered in memory.
    max_bytes = settings.max_upload_mb * 1024 * 1024
    try:
        clen = int(request.headers.get("content-length") or 0)
    except ValueError:
        clen = 0
    if clen > max_bytes:
        raise HTTPException(status_code=413, detail=f"File too large (max {settings.max_upload_mb} MB).")
    # Free-tier daily ingest cap (abuse/cost guard): a free account's media quota is unlimited (0=no cap),
    # so without this it could loop uploads to exhaust storage/CPU + spam the public brain. Paid seats are
    # governed by their plan's media quota instead. Checked before reading the bytes.
    _tq = await billing_mod.tenant_quota(principal.viewer.tenant_id) if principal.viewer.tenant_id else {"premium": False}
    _ok, _why = await billing_mod.free_ingest_allow(principal.user_id, bool(_tq.get("premium")))
    if not _ok:
        raise HTTPException(status_code=429, detail=_why)
    # Deep LLM mining is gated; RAW doc ingest is free. Media uses the admin-configured extraction plan
    # for the paid path (free seats route to neura-media regardless).
    if deep:
        await _require_llm_access(principal)
    eplan = await billing_mod.extraction_plan(principal.viewer.tenant_id)
    data = await file.read()
    if len(data) > max_bytes:
        raise HTTPException(status_code=413, detail=f"File too large (max {settings.max_upload_mb} MB).")
    media = media_handlers.detect(fname)
    # Media (image/audio/video) extraction — OCR / Whisper / vision — has real compute cost, so it is a
    # PAID feature; documents/text (pypdf/python-docx, no LLM) stay free for everyone. A free/no-plan
    # user gets a clear 402 here (docs still work). Paid seats fall through to the extractor + quota.
    if media:
        _mplan = await billing_mod.resolve_llm_access(principal.user_id, principal.viewer.tenant_id)
        if not _mplan:
            raise HTTPException(status_code=402,
                                detail="Media uploads (image, audio, video) need the AI model or the media service, which an admin sets up.")
    mtitle = None
    mmodel = mprov = None
    media_minutes = 0.0
    tquota_tenant = principal.viewer.tenant_id
    # Fair-use gate: soft-block a metered upload if the company plan's quota is exhausted (admin-editable).
    if tquota_tenant:
        ok, why = await billing_mod.media_quota_ok(tquota_tenant)
        if not ok:
            return {"created": 0, "communities": 0, "truncated": False, "nodes": [], "error": why}
    if media:
        # Non-premium seats route media to the self-hosted neura-media service (free tier); premium
        # (token-plan) seats use the DeepInfra Whisper/Qwen-VL path.
        q = await billing_mod.tenant_quota(tquota_tenant) if tquota_tenant else {"premium": False}
        text, mtitle, _u, mmodel, mprov = await media_handlers.extract_bytes(
            media, fname or "media", data, eplan, prefer_free=not q.get("premium"))
        media_minutes = float((_u or {}).get("minutes") or 0.0)
    else:
        text = _file_to_text(fname, data)
    if not text.strip():
        return {"created": 0, "communities": 0, "truncated": False, "nodes": [],
                "error": f"Could not extract text from {fname}"}
    vis, tid, roles, users = await _resolve_scope(
        principal, scope, visibility, _split_csv(allowed_roles), _split_csv(allowed_users))
    source_url = ingest_guard.sanitize_source_url(source_url)   # drop javascript:/data:/internal-host (XSS + SSRF)
    final_title = title or mtitle or fname
    # Archive the raw upload (original bytes + clean text) as a distinct upload layer, then link nodes.
    source_id = None
    try:
        import growth_audit
        source_id = await growth_audit.archive_source(
            f"upload://{fname or 'file'}", final_title, text,
            tenant_id=tid, visibility=vis, source_kind="upload", allowed_users=users,
            original_bytes=data, original_filename=fname, content_type=file.content_type)
    except Exception as e:
        logger.warning(f"ingest_file: archive_source failed for {fname}: {e}")
    creator = await _creator(principal)
    # Meter media minutes + stored bytes against the company plan's monthly fair-use pool.
    if tquota_tenant and (media_minutes > 0 or data):
        try:
            await billing_mod.record_media(tquota_tenant, minutes=media_minutes, bytes_stored=len(data))
        except Exception:
            pass

    if deep:
        # Opt-in LLM Q&A-mining: extract detailed Q&A nodes synchronously, linked to the archived source.
        result = await _run_ingest(text, final_title, source_url, origin, vis, tid, eplan,
                                   allowed_roles=roles, allowed_users=users, source_id=source_id,
                                   created_by=creator, deep=True)
        if media and result.get("nodes"):
            try:
                from database import get_knowledge_pool
                ids = [n["qa_id"] for n in result["nodes"]]
                await (await get_knowledge_pool()).execute(
                    "UPDATE sb_qa_nodes SET modalities=ARRAY[$2], media_model=$3, media_provider=$4 "
                    "WHERE qa_id = ANY($1::uuid[])", ids, media, mmodel, mprov)
            except Exception as e:
                logger.warning(f"ingest_file: modality tag failed: {e}")
        return result

    # DEFAULT (fast, zero-LLM): the raw doc lives in the separate store; excerpt nodes are DERIVED from
    # it automatically in the background (segment_source), and the on-query extractive fallback promotes
    # any excerpt a search matches. Upload returns instantly.
    if not source_id:
        return {"created": 0, "communities": 0, "truncated": False, "nodes": [],
                "error": "Could not archive the uploaded document."}
    import asyncio
    mods = [media] if media else ["text"]
    # Page Partitioning (Phase 2): when tiling is enabled, derive ORDERED para nodes (page/para tags,
    # media adopted) from the pristine snapshot; else the legacy zero-LLM passage segmenter. Both are
    # background + zero-LLM; scope for tiling is re-read from the source ROW (T1), not these args.
    import tiling_ingest
    if await tiling_ingest.enabled():
        asyncio.create_task(tiling_ingest.tile_source(
            source_id, allowed_roles=roles, origin=origin, created_by=creator,
            modalities=mods, media_model=mmodel, media_provider=mprov))
    else:
        from insight_worker import segment_source
        asyncio.create_task(segment_source(
            source_id, visibility=vis, tenant_id=tid, allowed_roles=roles, allowed_users=users,
            origin=origin, created_by=creator, source_url=f"upload://{fname or 'file'}",
            modalities=mods, media_model=mmodel, media_provider=mprov))
    return {"created": 0, "communities": 0, "truncated": False, "nodes": [], "source_id": source_id,
            "status": "indexing",
            "message": f"Saved “{final_title}”. Extracting excerpts into your brain — searchable in a moment."}


@router.get("/ingest/view", response_class=HTMLResponse)
async def ingest_view() -> str:
    if not settings.file_uploads_enabled:
        # Hide the drop zone (display:none keeps the JS listeners on #drop/#file harmless) and say why.
        return (_HTML
                .replace('<div id="drop" class="drop">', '<div id="drop" class="drop" style="display:none">')
                .replace('<div class="ordiv">— or paste text —</div>',
                         '<div class="dhint">File uploads are temporarily disabled — paste text below instead.</div>'))
    return _HTML


_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>Neura — Add Knowledge</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root{--ink:#0c111c;--muted:#6b7686;--line:#e6eaf2;--accent:#3b6cf6;--card:#fff}
  *{box-sizing:border-box} html,body{margin:0;min-height:100%}
  body{background:radial-gradient(1200px 800px at 70% -10%, #eaf0ff 0%, #eef2f9 45%, #f8fafc 100%);
    color:var(--ink);font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,sans-serif;
    -webkit-font-smoothing:antialiased;min-height:100vh;padding:34px 18px}
  .wrap{max-width:760px;margin:0 auto}
  .brand{font-weight:700;font-size:18px} .brand small{display:block;font-weight:500;color:var(--muted);font-size:13px}
  .card{margin-top:18px;background:rgba(255,255,255,.86);backdrop-filter:blur(26px) saturate(1.4);
    border:1px solid rgba(255,255,255,.75);border-radius:22px;padding:24px;
    box-shadow:0 1px 0 rgba(255,255,255,.7) inset,0 24px 64px rgba(20,30,60,.18)}
  h1{font-size:21px;margin:0 0 4px;letter-spacing:-.01em} .sub{color:var(--muted);margin:0 0 18px;font-size:14px}
  label{display:block;font-size:12px;font-weight:700;color:#46506a;letter-spacing:.02em;text-transform:uppercase;margin:14px 0 6px}
  textarea,input,select{width:100%;border:1px solid var(--line);border-radius:12px;padding:12px 14px;font:inherit;color:var(--ink);
    background:rgba(255,255,255,.7);outline:0;transition:.15s}
  textarea:focus,input:focus,select:focus{border-color:#7aa0ff;box-shadow:0 0 0 4px rgba(59,108,246,.12)}
  textarea{min-height:200px;resize:vertical;line-height:1.55}
  .drop{margin-top:6px;border:2px dashed #c7d2e6;border-radius:14px;padding:26px 18px;text-align:center;cursor:pointer;
    color:#5a6478;background:rgba(255,255,255,.5);transition:.15s}
  .drop:hover,.drop.over{border-color:var(--accent);background:rgba(59,108,246,.06);color:var(--accent)}
  .drop b{color:#0c111c} .drop .link{color:var(--accent);font-weight:600;text-decoration:underline}
  .dhint{font-size:12px;color:var(--muted);margin-top:5px}
  .ordiv{text-align:center;color:var(--muted);font-size:12px;margin:14px 0 2px;letter-spacing:.03em}
  .row{display:flex;gap:12px} .row>div{flex:1}
  .actions{margin-top:18px;display:flex;align-items:center;gap:14px}
  #go{border:0;cursor:pointer;background:linear-gradient(135deg,var(--accent),#5a7dff);color:#fff;font-weight:600;
    font-size:15px;padding:12px 22px;border-radius:999px;box-shadow:0 8px 20px rgba(59,108,246,.32)}
  #go:disabled{opacity:.55;cursor:default} #go:active{transform:translateY(1px)}
  .glink{color:var(--accent);text-decoration:none;font-weight:600} .glink:hover{text-decoration:underline}
  #stat{color:var(--muted);font-size:13.5px}
  .res{margin-top:18px;display:none} .res.show{display:block}
  .nrow{display:flex;gap:10px;align-items:flex-start;padding:11px 12px;border-radius:12px;background:rgba(247,249,253,.7);
    border:1px solid var(--line);margin-bottom:8px;animation:rin .3s ease both}
  @keyframes rin{from{opacity:0;transform:translateY(5px)}to{opacity:1;transform:none}}
  .nrow .dot{flex:none;width:24px;height:24px;border-radius:50%;display:flex;align-items:center;justify-content:center;
    background:linear-gradient(135deg,#16a06d,#22c084);color:#fff;font-weight:800;font-size:12px}
  .nrow b{color:#0c111c;font-size:14.5px} .nrow .q{color:#5a6478;font-size:12.5px;margin-top:2px}
</style></head>
<body><div class="wrap">
  <div class="brand">Neura <small>Search Brain · add knowledge</small></div>
  <div class="card">
    <h1>Add knowledge to the brain</h1>
    <p class="sub">Drop a file or paste text. Neura extracts self-contained Q&amp;A nodes, embeds them, and rebuilds the graph (centrality + communities) automatically.</p>
    <div id="drop" class="drop"><input id="file" type="file" accept=".pdf,.docx,.md,.txt,.csv,.png,.jpg,.jpeg,.gif,.webp,.bmp,.tiff,.mp3,.wav,.m4a,.ogg,.flac,.aac,.mp4,.mov,.webm,.mkv,.avi,.m4v" hidden>
      <b>Drop a file here</b> or <span class="link">browse</span><div class="dhint">PDF · Word · text · image · audio · video</div></div>
    <div class="ordiv">— or paste text —</div>
    <label for="text">Source text</label>
    <textarea id="text" placeholder="Paste the document or notes here…"></textarea>
    <div class="row">
      <div><label for="title">Title (optional)</label><input id="title" placeholder="e.g. Refund Policy 2026"></div>
      <div><label for="src">Source URL (optional)</label><input id="src" placeholder="https://…"></div>
    </div>
    <div class="row">
      <div><label for="origin">Origin</label>
        <select id="origin"><option value="company">company</option><option value="user_public">user_public</option>
        <option value="scholarly">scholarly</option><option value="system">system</option></select></div>
      <div><label for="vis">Who can see this</label>
        <select id="vis">
          <option value="company" selected>Company — everyone in my company</option>
          <option value="personal">Personal — only me</option>
          <option value="public">Public — the shared web brain</option>
        </select></div>
    </div>
    <div class="actions">
      <button id="go">Extract &amp; add</button>
      <span id="stat"></span>
      <a class="glink" href="/brain/graph/view" target="_blank" style="margin-left:auto">Open graph ↗</a>
    </div>
    <div id="res" class="res"></div>
  </div>
</div>
<script>
const $=id=>document.getElementById(id);
function esc(s){return (s||'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
// Ingest is login-required. Auth rides the same-origin HttpOnly `sb_session` cookie the graph view
// establishes at login (credentials:'same-origin' on every request) — no JS-readable token. A legacy
// localStorage JWT, if still present pre-migration, is sent as a Bearer fallback.
function authToken(){ return localStorage.getItem('sb_token')||''; }
function authHeaders(extra){ const h=Object.assign({}, extra||{}); const t=authToken(); if(t) h['Authorization']='Bearer '+t; return h; }
function need_login(r){ if(r&&r.status===401){ $('stat').innerHTML='Please <a class="glink" href="/brain/graph/view" target="_blank">sign in</a> to add knowledge.'; return true; } return false; }
function renderResult(d){
  if(d.error){ $('stat').textContent=d.error; return; }
  if(d.message){ $('stat').textContent=d.message; $('res').classList.remove('show'); return; }
  $('stat').textContent=d.created+' node'+(d.created===1?'':'s')+' added'
    +(d.communities?' · '+d.communities+' communities':'')+(d.truncated?' · long input truncated':'');
  const rows=(d.nodes||[]).map(n=>'<div class="nrow"><span class="dot">✓</span><div><b>'+esc(n.label||'node')+'</b>'
    +'<div class="q">'+esc(n.question)+'</div></div></div>').join('');
  $('res').innerHTML = rows || '<p class="sub">No extractable knowledge found.</p>';
  $('res').classList.add('show');
}
async function ingestText(){
  const text=$('text').value.trim(); if(!text){ $('stat').textContent='Drop a file or paste some text first.'; return; }
  $('go').disabled=true; $('stat').textContent='Extracting & rebuilding the graph…'; $('res').classList.remove('show');
  try{
    const r=await fetch('/brain/ingest',{method:'POST',credentials:'same-origin',headers:authHeaders({'Content-Type':'application/json'}),
      body:JSON.stringify({text, title:$('title').value.trim()||null, source_url:$('src').value.trim()||null,
        origin:$('origin').value, scope:$('vis').value})});
    if(!need_login(r)) renderResult(await r.json());
  }catch(e){ $('stat').textContent='Ingest failed: '+e; }
  $('go').disabled=false;
}
async function uploadFile(f){
  if(!f) return;
  $('go').disabled=true; $('stat').textContent='Reading “'+f.name+'” & rebuilding the graph…'; $('res').classList.remove('show');
  const fd=new FormData(); fd.append('file',f);
  fd.append('title',$('title').value.trim()||f.name); fd.append('source_url',$('src').value.trim()||'');
  fd.append('origin',$('origin').value); fd.append('scope',$('vis').value);
  try{ const r=await fetch('/brain/ingest/file',{method:'POST',credentials:'same-origin',headers:authHeaders(),body:fd});
    if(!need_login(r)) renderResult(await r.json()); }
  catch(e){ $('stat').textContent='Upload failed: '+e; }
  $('go').disabled=false;
}
$('go').addEventListener('click', ingestText);
$('drop').addEventListener('click', ()=>$('file').click());
$('file').addEventListener('change', e=>{ if(e.target.files[0]) uploadFile(e.target.files[0]); });
['dragenter','dragover'].forEach(ev=>$('drop').addEventListener(ev, e=>{ e.preventDefault(); $('drop').classList.add('over'); }));
['dragleave','drop'].forEach(ev=>$('drop').addEventListener(ev, e=>{ e.preventDefault(); $('drop').classList.remove('over'); }));
$('drop').addEventListener('drop', e=>{ const f=e.dataTransfer.files&&e.dataTransfer.files[0]; if(f) uploadFile(f); });
</script></body></html>"""
