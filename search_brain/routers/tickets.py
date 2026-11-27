"""
POST /brain/ingest/tickets — support-ticket import (GAP-2 MVP, YC RFS "support tickets" source).

Generic CSV/JSON import: Zendesk / Intercom / Freshdesk all export both. Each ticket becomes a
PAGE-anchor node + tiled paragraph children — the exact posts/forum recipe (archive_source →
create_node(node_kind='page') → maybe_tile) — so resolutions are instantly searchable in the
workspace AND over MCP/REST (workspace parity), and skill-compilable.

Security/PII charter (build report GAP-2 constraints):
  * Tenant-scoped ONLY — visibility is hard-locked to 'company'. Tickets can never be imported
    public, and they reach the website embed only if an admin later publishes a specific node.
  * Workspace ADMIN only: ticket exports carry customer PII; a member shouldn't bulk-load them.
  * Structured parse via analysis/tabular.parse_csv (bounded rows/cols/cells, sniffed delimiter) —
    never the flat-blob CSV path; JSON must be a list of objects.
  * Bounded end to end: 10MB file, 150 tickets/import (surplus reported, never silent), 64k chars
    per ticket, titles stripped of markup/control chars (the Gmail Subject XSS lesson — headers are
    render-adjacent). Bodies stay RAW by architecture; every sink escapes on output.
  * Dedup by canonical neura-ticket:// URL (external id when present, else content hash) — re-running
    the same export is idempotent, not duplicating.
  * Zero-LLM: RAW page+para nodes only; free-tier daily ingest cap metered per created ticket.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
import uuid
from typing import Any, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from loguru import logger

import billing as billing_mod
from auth import Principal, require_login, require_editor
from config import get_settings
from database import get_knowledge_pool
from graph.nodes import create_node
from models import CreatedBy, CreateNodeRequest

settings = get_settings()

router = APIRouter(prefix="/brain", tags=["tickets"])

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_TICKETS = 150
MAX_TICKET_CHARS = 64_000
MAX_TITLE = 200

_TAG_RE = re.compile(r"<[^>]*>")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ID_SAFE_RE = re.compile(r"[^A-Za-z0-9_-]")

# Header synonyms across the big three helpdesk exports (lower-cased, punctuation-collapsed).
_FIELD_SYNONYMS: dict[str, list[str]] = {
    "external_id": ["id", "ticket_id", "ticket id", "number", "ref", "#", "conversation id"],
    "subject": ["subject", "title", "summary", "name", "conversation subject"],
    "body": ["description", "body", "question", "message", "first_comment", "first comment",
             "content", "details", "problem", "conversation"],
    "resolution": ["resolution", "solution", "answer", "last_comment", "last comment",
                   "latest_comment", "resolution notes", "resolution_note", "reply",
                   "final_reply", "agent reply", "agent_reply"],
    "status": ["status", "state"],
    "priority": ["priority", "severity", "urgency"],
    "requester": ["requester", "requester name", "customer", "contact", "author", "from"],
    "created_at": ["created_at", "created at", "created", "date created", "created time",
                   "opened", "created_date"],
}


def _clean_line(v: Any, cap: int = MAX_TITLE) -> str:
    """Header-grade cleaner (the Gmail _clean_header lesson): strip markup + control chars from
    single-line fields that land in titles/metadata. Bodies stay raw (store-raw architecture)."""
    s = str(v or "")
    s = _TAG_RE.sub(" ", s)
    s = _CTRL_RE.sub("", s)
    return " ".join(s.split())[:cap]


def _norm_header(h: str) -> str:
    return " ".join(str(h or "").strip().lower().replace("-", " ").replace(".", " ").split())


def _map_headers(headers: list[str], override: Optional[dict[str, str]]) -> dict[str, int]:
    """field name → column index. An explicit `mapping` {field: column-header} wins; otherwise
    first synonym match. Unknown override columns are an error (silent misroute would quietly
    import garbage)."""
    norm = [_norm_header(h) for h in headers]
    out: dict[str, int] = {}
    if override:
        for field, col in override.items():
            if field not in _FIELD_SYNONYMS:
                raise HTTPException(status_code=400, detail=f"unknown mapping field '{field}'")
            try:
                out[field] = norm.index(_norm_header(col))
            except ValueError:
                raise HTTPException(status_code=400, detail=f"mapping column '{col}' not in the file")
    for field, syns in _FIELD_SYNONYMS.items():
        if field in out:
            continue
        for s in syns:
            if s in norm:
                out[field] = norm.index(s)
                break
    return out


def _rows_from_json(data: bytes) -> list[dict[str, Any]]:
    try:
        parsed = json.loads(data.decode("utf-8", errors="ignore"))
    except (ValueError, UnicodeDecodeError):
        raise HTTPException(status_code=400, detail="not valid JSON")
    if isinstance(parsed, dict):   # tolerate {"tickets": [...]} / {"results": [...]} wrappers
        for k in ("tickets", "results", "data", "conversations"):
            if isinstance(parsed.get(k), list):
                parsed = parsed[k]
                break
    if not isinstance(parsed, list) or not all(isinstance(r, dict) for r in parsed[:50]):
        raise HTTPException(status_code=400, detail="JSON must be a list of ticket objects")
    return parsed


def _ticket_from_dict(row: dict[str, Any]) -> dict[str, str]:
    flat = {_norm_header(k): v for k, v in row.items() if not isinstance(v, (dict, list))}
    out: dict[str, str] = {}
    for field, syns in _FIELD_SYNONYMS.items():
        for s in syns:
            if s in flat and str(flat[s] or "").strip():
                out[field] = str(flat[s])
                break
    return out


def _ticket_markdown(t: dict[str, str]) -> str:
    """Deterministic ticket page: metadata header, then Problem / Resolution sections that the
    tiler splits into paragraph nodes (resolution paras are what answer future queries)."""
    lines = []
    meta_bits = []
    if t.get("status"):
        meta_bits.append("Status: " + _clean_line(t["status"], 40))
    if t.get("priority"):
        meta_bits.append("Priority: " + _clean_line(t["priority"], 40))
    if t.get("created_at"):
        meta_bits.append("Opened: " + _clean_line(t["created_at"], 40))
    if t.get("requester"):
        meta_bits.append("Requester: " + _clean_line(t["requester"], 80))
    if meta_bits:
        lines.append(" · ".join(meta_bits))
        lines.append("")
    body = (t.get("body") or "").strip()
    if body:
        lines.append("## Problem")
        lines.append("")
        lines.append(body)
        lines.append("")
    res = (t.get("resolution") or "").strip()
    if res:
        lines.append("## Resolution")
        lines.append("")
        lines.append(res)
    return "\n".join(lines).strip()[:MAX_TICKET_CHARS]


@router.post("/ingest/tickets")
async def import_tickets(file: UploadFile = File(...),
                         mapping: Optional[str] = Form(default=None),
                         principal: Principal = Depends(require_editor)) -> dict:
    viewer = principal.viewer
    tid = viewer.tenant_id
    if not tid:
        raise HTTPException(status_code=403, detail="join or create a workspace first")
    if not ({"admin", "owner"} & set(viewer.roles or [])):
        raise HTTPException(status_code=403,
                            detail="workspace admin only — ticket exports carry customer data")
    if not settings.file_uploads_enabled:
        raise HTTPException(status_code=403, detail="uploads are disabled")

    fname = (file.filename or "").lower()
    if not (fname.endswith(".csv") or fname.endswith(".json")):
        raise HTTPException(status_code=415, detail="upload a .csv or .json helpdesk export")
    data = await file.read()
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="export too large (10MB max)")
    if not data.strip():
        raise HTTPException(status_code=400, detail="empty file")

    override: Optional[dict[str, str]] = None
    if mapping:
        try:
            override = {str(k): str(v) for k, v in json.loads(mapping).items()}
        except (ValueError, AttributeError):
            raise HTTPException(status_code=400, detail="mapping must be a JSON object")

    # --- parse → normalized ticket dicts ---
    tickets: list[dict[str, str]] = []
    dropped = 0
    if fname.endswith(".json"):
        rows = _rows_from_json(data)
        dropped = max(0, len(rows) - MAX_TICKETS)
        for row in rows[:MAX_TICKETS]:
            t = _ticket_from_dict(row)
            if t.get("subject") or t.get("body"):
                tickets.append(t)
    else:
        from analysis.tabular import parse_csv
        headers, rows = parse_csv(data.decode("utf-8", errors="ignore"))
        if not headers:
            raise HTTPException(status_code=400, detail="could not parse the CSV")
        fmap = _map_headers(headers, override)
        if "subject" not in fmap and "body" not in fmap:
            raise HTTPException(
                status_code=400,
                detail="no subject/description column found — pass mapping={\"subject\": \"YourColumn\"}")
        dropped = max(0, len(rows) - MAX_TICKETS)
        for row in rows[:MAX_TICKETS]:
            t = {f: row[i] for f, i in fmap.items() if i < len(row) and str(row[i] or "").strip()}
            if t.get("subject") or t.get("body"):
                tickets.append(t)
    if not tickets:
        raise HTTPException(status_code=400, detail="no importable tickets found in the file")

    premium = bool((await billing_mod.tenant_quota(tid)).get("premium"))

    from routers.ingest import _creator
    created_by_d = None
    try:
        created_by_d = await _creator(principal)
    except Exception:
        pass
    creator = (CreatedBy(**created_by_d) if created_by_d
               else CreatedBy(user_id=str(principal.user_id)))

    import growth_audit
    import tiling_ingest
    kpool = await get_knowledge_pool()

    imported: list[str] = []
    duplicates = 0
    errors = 0
    capped = False
    total_bytes = 0
    for t in tickets:
        subject = _clean_line(t.get("subject") or (t.get("body") or "")[:80]) or "Support ticket"
        title = f"Ticket: {subject}"
        body_md = _ticket_markdown(t)
        if not body_md:
            errors += 1
            continue
        ext = _ID_SAFE_RE.sub("", str(t.get("external_id") or ""))[:64]
        slug = ext or hashlib.sha256((subject + "\n" + body_md).encode()).hexdigest()[:16]
        url = f"neura-ticket://{tid}/{slug}"
        try:
            exists = await kpool.fetchval(
                "SELECT 1 FROM sb_sources WHERE canonical_url=$1 AND tenant_id=$2::uuid LIMIT 1",
                url, tid)
            if exists:
                duplicates += 1
                continue
            ok, warn = await billing_mod.free_ingest_allow(str(principal.user_id), premium)
            if not ok:
                capped = True
                logger.info(f"ticket import capped for user {principal.user_id}: {warn}")
                break
            source_id = await growth_audit.archive_source(
                url=url, title=title, markdown=body_md, tenant_id=tid,
                visibility="company", source_kind="ticket")
            creq = CreateNodeRequest(
                question=title, answer=body_md, origin="company", visibility="company",
                tenant_id=tid, created_by=creator, author_type="person",
                why_created="support-ticket import", source_id=source_id, node_kind="page")
            filled = {"question": title, "answer": body_md, "context": body_md,
                      "label": title[:80],
                      "hover_sentence": (t.get("body") or body_md).split(".")[0][:200],
                      "entities": [], "topic": None, "llm_completed_fields": []}
            node = await create_node(creq, filled)
            qa_id = node["qa_id"]
            meta = {"ticket": True, "ticket_ref": ext or slug,
                    "ticket_status": _clean_line(t.get("status") or "", 40) or None,
                    "ticket_priority": _clean_line(t.get("priority") or "", 40) or None}
            await kpool.execute(
                "UPDATE sb_qa_nodes SET metadata = COALESCE(metadata,'{}'::jsonb) || $2::jsonb "
                "WHERE qa_id=$1::uuid",
                qa_id, json.dumps({k: v for k, v in meta.items() if v is not None or k == "ticket"}))
            cb = created_by_d if isinstance(created_by_d, dict) else None
            asyncio.create_task(tiling_ingest.maybe_tile(source_id, origin="company", created_by=cb))
            total_bytes += len(body_md.encode())
            imported.append(qa_id)
        except Exception as e:
            errors += 1
            logger.warning(f"ticket import row failed: {e}")
    if total_bytes:
        try:
            await billing_mod.record_media(tid, bytes_stored=total_bytes)
        except Exception:
            pass

    out = {"imported": len(imported), "duplicates": duplicates, "errors": errors,
           "dropped_over_cap": dropped, "scope": "company",
           "note": "tickets are workspace-only; publish a node explicitly to serve it on your site"}
    if capped:
        out["note"] = "daily free-plan ingest cap reached — the rest of the file was not imported"
    return out
