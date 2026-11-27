"""Gmail connector client — minimal, httpx-based, read-only.

Scope is gmail.readonly ONLY (least privilege: the brain reads knowledge, it never sends
or modifies mail). All egress is pinned to Google's hosts (no user-controllable URLs —
SSRF-immune by construction). Tokens never touch logs; refresh tokens are stored
Fernet-encrypted by connectors_store and only decrypted transiently per sync.
"""
from __future__ import annotations

import base64
import re
from typing import Any, Optional

import httpx

from config import get_settings

settings = get_settings()

_TOKEN_URL = "https://oauth2.googleapis.com/token"
_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
_API = "https://gmail.googleapis.com/gmail/v1/users/me"
SCOPE = "https://www.googleapis.com/auth/gmail.readonly"

_TIMEOUT = httpx.Timeout(20.0, connect=8.0)


def enabled() -> bool:
    return bool(settings.google_client_id and settings.google_client_secret)


def auth_url(state: str) -> str:
    from urllib.parse import urlencode
    return _AUTH_URL + "?" + urlencode({
        "client_id": settings.google_client_id,
        "redirect_uri": settings.gmail_redirect_url,
        "response_type": "code",
        "scope": SCOPE,
        "access_type": "offline",          # refresh token — standing sync, not one-shot
        "prompt": "consent",
        "state": state,
    })


async def exchange_code(code: str) -> dict:
    """Authorization code → {access_token, refresh_token, expires_in}."""
    async with httpx.AsyncClient(timeout=_TIMEOUT) as cx:
        r = await cx.post(_TOKEN_URL, data={
            "code": code, "client_id": settings.google_client_id,
            "client_secret": settings.google_client_secret,
            "redirect_uri": settings.gmail_redirect_url,
            "grant_type": "authorization_code"})
        r.raise_for_status()
        return r.json()


async def refresh_access_token(refresh_token: str) -> str:
    async with httpx.AsyncClient(timeout=_TIMEOUT) as cx:
        r = await cx.post(_TOKEN_URL, data={
            "refresh_token": refresh_token, "client_id": settings.google_client_id,
            "client_secret": settings.google_client_secret, "grant_type": "refresh_token"})
        r.raise_for_status()
        return r.json()["access_token"]


async def _get(cx: httpx.AsyncClient, path: str, token: str, **params) -> dict:
    r = await cx.get(f"{_API}{path}", params=params or None,
                     headers={"Authorization": f"Bearer {token}"})
    r.raise_for_status()
    return r.json()


async def profile(token: str) -> dict:
    """{emailAddress, historyId, ...} — account label + incremental-sync baseline."""
    async with httpx.AsyncClient(timeout=_TIMEOUT) as cx:
        return await _get(cx, "/profile", token)


_SKIP_LABELS = {"SPAM", "TRASH", "DRAFT", "CATEGORY_PROMOTIONS", "CATEGORY_SOCIAL"}


async def new_message_ids(token: str, history_id: Optional[str], cap: int = 25) -> tuple[list[str], str]:
    """Incremental: message ids added since history_id (or a recent-window seed on first
    run / expired history). Returns (ids, new_history_id)."""
    async with httpx.AsyncClient(timeout=_TIMEOUT) as cx:
        prof = await _get(cx, "/profile", token)
        latest = str(prof.get("historyId") or "")
        ids: list[str] = []
        if history_id:
            try:
                page = None
                for _ in range(10):   # bound the walk: a spam-flooded window of skip-labeled
                    if len(ids) >= cap:  # events must not make one sync page through all history
                        break
                    params: dict[str, Any] = {"startHistoryId": history_id,
                                              "historyTypes": "messageAdded", "maxResults": 100}
                    if page:
                        params["pageToken"] = page
                    h = await _get(cx, "/history", token, **params)
                    for ev in h.get("history") or []:
                        for m in ev.get("messagesAdded") or []:
                            msg = m.get("message") or {}
                            if _SKIP_LABELS.isdisjoint(set(msg.get("labelIds") or [])):
                                ids.append(msg["id"])
                    page = h.get("nextPageToken")
                    if not page:
                        break
                return ids[:cap], latest
            except httpx.HTTPStatusError as e:
                if e.response.status_code != 404:   # 404 = expired historyId → reseed below
                    raise
        lst = await _get(cx, "/messages", token, maxResults=min(cap, 50),
                         q="-in:spam -in:trash -category:promotions")
        return [m["id"] for m in (lst.get("messages") or [])], latest


def _b64url(data: str) -> bytes:
    pad = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + pad)


_TAG_RE = re.compile(r"<[^>]+>")


def _clean_header(s: str) -> str:
    """Neutralize HTML/script injection in email headers (subject/sender) at the source.

    The body is already tag-stripped; headers were not. An attacker can email a connected
    mailbox with `Subject: <img src=x onerror=...>` and (before this) that raw markup was
    stored as a node title and served by the feed/forum/search APIs. Drop control chars and
    strip any angle-bracketed span that isn't a bare <addr@domain> token (which From headers
    legitimately carry), so no live tag survives regardless of the downstream render surface.
    """
    s = re.sub(r"[\x00-\x1f\x7f]", " ", s or "")

    def _keep_email(m: "re.Match") -> str:
        span = m.group(0)
        return span if re.fullmatch(r"<[^<>\s]+@[^<>\s]+>", span) else " "

    s = re.sub(r"<[^>]*>", _keep_email, s)
    return re.sub(r"[ \t]+", " ", s).strip()


def _walk_body(payload: dict, want: str) -> str:
    if (payload.get("mimeType") or "").startswith(want) and payload.get("body", {}).get("data"):
        try:
            return _b64url(payload["body"]["data"]).decode("utf-8", "replace")
        except Exception:
            return ""
    for part in payload.get("parts") or []:
        t = _walk_body(part, want)
        if t:
            return t
    return ""


async def fetch_message(token: str, msg_id: str, max_chars: int = 200_000) -> Optional[dict]:
    """One message → {id, subject, sender, date, text, link}. HTML falls back to tag-strip."""
    async with httpx.AsyncClient(timeout=_TIMEOUT) as cx:
        m = await _get(cx, f"/messages/{msg_id}", token, format="full")
    payload = m.get("payload") or {}
    headers = {(h.get("name") or "").lower(): (h.get("value") or "")
               for h in payload.get("headers") or []}
    text = _walk_body(payload, "text/plain")
    if not text:
        html = _walk_body(payload, "text/html")
        text = _TAG_RE.sub(" ", html)
    text = re.sub(r"[ \t]+", " ", text).strip()[:max_chars]
    if not text:
        return None
    return {"id": msg_id,
            "subject": _clean_header(headers.get("subject") or "") or "(no subject)",
            "sender": _clean_header(headers.get("from") or ""),
            "date": _clean_header(headers.get("date") or ""),
            "internal_ms": m.get("internalDate"),
            "text": text,
            "link": f"https://mail.google.com/mail/u/0/#all/{msg_id}"}
