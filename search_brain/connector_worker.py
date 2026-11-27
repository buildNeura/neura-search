"""Continuous connector-sync worker — the "keeps it current" loop for private sources.

Same discipline as refresh_worker (the adaptive web-freshness loop), applied to connected
accounts: each connector carries its OWN sync interval tuned to its observed activity —
new items HALVE the interval (an active mailbox converges to `min_hours`, near-real-time),
quiet syncs DOUBLE it (a dormant account backs off to `max_hours`). Selection is due-first
by next_sync_at, so sub-hour cadences are honored without busy-looping.

Every synced item flows through the SAME pipeline as uploads: growth_audit.archive_source
(original text archived, provenance) → RAW zero-LLM extraction → tenant-scoped nodes with
the item's real content date. NO LLM runs here (latency-first rule) — procedural mining
happens later, async, in the skills compiler.

Paused by default; admin Start/Pause via sb_settings("connectors").
"""
from __future__ import annotations

import asyncio
from email.utils import parsedate_to_datetime
from typing import Optional

import httpx
from loguru import logger

import billing as billing_mod
import connectors_store as store
import growth_audit

CONNECTOR_DEFAULTS = {
    "enabled": False,          # admin Start/Pause
    "interval_seconds": 300,   # MAX wake-up gap; wakes sooner when a connector is due
    "batch_size": 4,           # connectors synced per wake-up
    "per_sync_cap": 25,        # items ingested per connector per sync (bounded work)
    "min_hours": 0.083,        # ~5 min — hot mailboxes converge here (near-real-time)
    "max_hours": 24.0,         # dormant accounts back off to daily
    "base_hours": 0.5,         # starting cadence for a new connector
}

_task: Optional[asyncio.Task] = None
_stop = asyncio.Event()
_last_status = {"running": False, "last_at": None, "synced": 0, "items": 0}


async def _cfg() -> dict:
    c = await billing_mod.get_setting("connectors", {})
    return {**CONNECTOR_DEFAULTS, **(c or {})}


def _content_date(msg: dict) -> Optional[str]:
    try:
        if msg.get("date"):
            return parsedate_to_datetime(msg["date"]).date().isoformat()
        if msg.get("internal_ms"):
            from datetime import datetime, timezone
            return datetime.fromtimestamp(int(msg["internal_ms"]) / 1000, tz=timezone.utc).date().isoformat()
    except Exception:
        pass
    return None


async def _ingest_message(c: dict, msg: dict) -> int:
    """One email → archived source + RAW (zero-LLM) tenant-scoped nodes. Returns nodes created."""
    from routers.ingest import _run_ingest

    tenant_id = c["tid"]
    visibility = "company" if c.get("scope") != "account" else "account"
    allowed_users = [str(c["created_by"])] if visibility == "account" and c.get("created_by") else None
    title = f"Email: {msg['subject']}"
    header = (f"Subject: {msg['subject']}\nFrom: {msg['sender']}\n"
              f"Date: {msg.get('date') or ''}\n\n")
    text = header + msg["text"]
    pub = _content_date(msg)

    source_id = await growth_audit.archive_source(
        url=msg["link"], title=title, markdown=text,
        tenant_id=tenant_id, visibility=visibility, source_kind="connector",
        allowed_users=allowed_users, published_date=pub)
    created_by = {"name": f"Gmail connector · {c.get('account_label') or ''}".strip(),
                  "verification_status": "connector"}
    res = await _run_ingest(
        text, title, msg["link"], origin="company", visibility=visibility,
        tenant_id=tenant_id, plan=None,                    # RAW extraction — zero-LLM, free
        allowed_users=allowed_users, source_id=source_id, created_by=created_by)
    try:   # storage metering — same quota discipline as uploads
        await billing_mod.record_media(tenant_id, bytes_stored=len(text.encode()))
    except Exception:
        pass
    return int(res.get("created") or 0)


async def _sync_gmail(c: dict, cfg: dict) -> tuple[int, dict, Optional[str], bool]:
    """Returns (items_ingested, new_sync_state, error, fatal)."""
    from clients import google_connector as g

    if not g.enabled():
        return 0, dict(c.get("sync_state") or {}), "google connector env not configured", False
    try:
        auth = store.decrypt_auth(c["auth_enc"])
        token = await g.refresh_access_token(auth["refresh_token"])
    except httpx.HTTPStatusError as e:
        # 400 invalid_grant = the user revoked access / token dead → FATAL (needs re-consent).
        fatal = e.response.status_code in (400, 401)
        return 0, dict(c.get("sync_state") or {}), ("access revoked — reconnect the account"
                                                    if fatal else f"token refresh failed: {e.response.status_code}"), fatal
    except Exception as e:
        return 0, dict(c.get("sync_state") or {}), f"token refresh failed: {type(e).__name__}", False

    state = dict(c.get("sync_state") or {})
    ids, new_hist = await g.new_message_ids(token, state.get("history_id"),
                                            cap=int(cfg["per_sync_cap"]))
    seen = set(state.get("recent_ids") or [])
    items = 0
    for mid in ids:
        if mid in seen:
            continue
        try:
            msg = await g.fetch_message(token, mid)
            if msg:
                await _ingest_message(c, msg)
                items += 1
        except Exception as e:
            logger.warning(f"connector {c['cid'][:8]}: message {mid[:12]} skipped: {type(e).__name__}")
        seen.add(mid)
    from datetime import datetime, timezone
    state.update({"history_id": new_hist or state.get("history_id"),
                  "recent_ids": list(seen)[-200:],
                  "last_synced_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    return items, state, None, False


async def _sync_one(c: dict, cfg: dict) -> int:
    prev = float(c.get("interval_hours") or cfg["base_hours"])
    fatal = False
    try:
        if c["provider"] == "gmail":
            items, state, err, fatal = await _sync_gmail(c, cfg)
        else:
            items, state, err = 0, dict(c.get("sync_state") or {}), f"provider '{c['provider']}' not implemented"
    except Exception as e:
        logger.warning(f"connector sync failed ({c['provider']} {c['cid'][:8]}): {e}")
        items, state, err = 0, dict(c.get("sync_state") or {}), f"sync failed: {type(e).__name__}"

    # Adaptive cadence: active → halve toward min; quiet → double toward max; errors back off.
    if err:
        nxt = min(cfg["max_hours"], max(prev * 2, 1.0))
    elif items > 0:
        nxt = max(cfg["min_hours"], prev / 2)
    else:
        nxt = min(cfg["max_hours"], prev * 2)
    await store.record_sync(c["cid"], sync_state=state, items=items,
                            interval_hours=nxt, next_hours=nxt, error=err, fatal=fatal)
    return items


async def _loop() -> None:
    from datetime import datetime, timezone
    while not _stop.is_set():
        try:
            cfg = await _cfg()
            sleep_s = float(cfg["interval_seconds"])
            if cfg.get("enabled"):
                batch = await store.due(limit=int(cfg["batch_size"]))
                items = 0
                for c in batch:
                    if _stop.is_set():
                        break
                    items += await _sync_one(c, cfg)
                _last_status.update({"running": True,
                                     "last_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                     "synced": len(batch), "items": items})
                nxt = await store.next_due_at()
                if nxt is not None:
                    due_in = (nxt - datetime.now(timezone.utc)).total_seconds()
                    sleep_s = max(15.0, min(sleep_s, due_in))
        except Exception as e:
            logger.warning(f"connector worker tick failed: {e}")
            sleep_s = float(CONNECTOR_DEFAULTS["interval_seconds"])
        try:
            await asyncio.wait_for(_stop.wait(), timeout=sleep_s)
        except asyncio.TimeoutError:
            pass


def start() -> None:
    global _task
    if _task is None or _task.done():
        _stop.clear()
        _task = asyncio.get_event_loop().create_task(_loop())
        logger.info("connector worker started (paused until admin enables 'connectors')")


async def stop() -> None:
    _stop.set()
    if _task is not None:
        try:
            await asyncio.wait_for(_task, timeout=5.0)
        except Exception:
            _task.cancel()


def status() -> dict:
    return dict(_last_status)
