"""
Who is calling. Resolves the session (the HttpOnly `sb_session` cookie, or the same token as an
`Authorization: Bearer` header) into a Principal. Anonymous callers get a public-only Viewer.

Identity comes only from a verified token, never from a request parameter, and every request
re-checks the user in the database, so a disabled user or a session issued before a password
change is refused on its next request (threat model A5, docs/design/accounts-and-access.md).

The developer API and MCP use their own OAuth tokens; see oauth_server.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from fastapi import Cookie, Header, HTTPException, Request

import accounts
from identity import load_viewer
from models import Viewer

SESSION_COOKIE = accounts.SESSION_COOKIE


def decode_token(token: Optional[str]) -> Optional[str]:
    """The user id in a valid session token (signature and expiry only), else None."""
    session = accounts.read_session(token)
    return session[0] if session else None


@dataclass
class Principal:
    user_id: Optional[str]
    viewer: Viewer
    is_platform_admin: bool      # operator of this install (set only from the command line)

    @property
    def is_anonymous(self) -> bool:
        return self.user_id is None


def _anonymous() -> Principal:
    return Principal(user_id=None, viewer=Viewer(), is_platform_admin=False)


def _session_token(authorization: Optional[str], cookie: Optional[str]) -> Optional[str]:
    if authorization and authorization[:7].lower() == "bearer " and authorization[7:].strip():
        return authorization[7:].strip()
    return cookie or None


async def current_principal(
    authorization: Optional[str] = Header(default=None),
    sb_session: Optional[str] = Cookie(default=None),
) -> Principal:
    """Anonymous-OK: a missing, invalid, expired or revoked session is simply anonymous."""
    session = accounts.read_session(_session_token(authorization, sb_session))
    if not session:
        return _anonymous()
    user_id, token_version = session
    found = await load_viewer(user_id, token_version=token_version, session_id=session.jti)
    if found is None:
        return _anonymous()
    viewer, is_operator = found
    return Principal(user_id=user_id, viewer=viewer, is_platform_admin=is_operator)


async def require_login(
    authorization: Optional[str] = Header(default=None),
    sb_session: Optional[str] = Cookie(default=None),
) -> Principal:
    p = await current_principal(authorization, sb_session)
    if p.is_anonymous:
        raise HTTPException(status_code=401, detail="Sign in to use this feature.")
    return p


async def require_editor(
    authorization: Optional[str] = Header(default=None),
    sb_session: Optional[str] = Cookie(default=None),
) -> Principal:
    """Signed in, an active member of a company, and not view-only: needed to change the
    company's shared knowledge (add, edit, delete, upload, post, publish, connect sources)."""
    p = await require_login(authorization, sb_session)
    if not p.viewer.tenant_id:
        raise HTTPException(status_code=403, detail="You are not an active member of a company.")
    if "access:viewer" in p.viewer.roles:
        raise HTTPException(status_code=403,
                            detail="Your access is view-only. Ask an owner or admin for edit access.")
    return p


async def require_admin(
    request: Request,
    authorization: Optional[str] = Header(default=None),
    sb_session: Optional[str] = Cookie(default=None),
) -> Principal:
    """The operator of this install. A change (anything but GET, HEAD or OPTIONS) must also come
    from this site, not from a page elsewhere riding on the operator's cookie."""
    p = await require_login(authorization, sb_session)
    if not p.is_platform_admin:
        raise HTTPException(status_code=403, detail="Admin only.")
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        from netutil import same_origin
        if not same_origin(request):
            raise HTTPException(status_code=403, detail="This request did not come from this site.")
    return p
