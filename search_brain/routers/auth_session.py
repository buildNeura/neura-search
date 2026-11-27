"""
Sign-in endpoints (prefix /brain/auth). Design and threat model: docs/design/accounts-and-access.md.
People join by invitation (an owner or admin hands them a one-time link); there is no open
sign-up, because a self-hosted install cannot prove who owns an email address without mail.

  POST /brain/auth/login         {email, password} → session cookie
  POST /brain/auth/logout        ends this session (its token stops working everywhere)
  POST /brain/auth/logout-all    ends every session of the signed-in user
  POST /brain/auth/password      {current_password, new_password}
  GET  /brain/auth/set-password  page for invite and reset links (token in the URL fragment)
  POST /brain/auth/set-password  {token, password} → session cookie

State-changing calls accept JSON only and refuse a browser Origin other than PUBLIC_URL (A4).
The session token is only ever placed in the HttpOnly cookie, never in a response body (A12).
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from loguru import logger
from pydantic import BaseModel, Field

import accounts
from auth import Principal, require_login
from config import get_settings
from netutil import client_ip, same_origin

settings = get_settings()
router = APIRouter(prefix="/brain/auth", tags=["auth"])

_COOKIE_PATH = "/brain"


def _guard(request: Request) -> None:
    ctype = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    if ctype != "application/json":
        raise HTTPException(status_code=415, detail="Send JSON.")
    if not same_origin(request):
        raise HTTPException(status_code=403, detail="This request did not come from this site.")


def _secure_cookie() -> bool:
    # Browsers drop Secure cookies on plain http, which only a localhost try-out uses.
    return not settings.public_base.startswith("http://")


def _set_cookie(response: Response, token: str, max_age: int) -> None:
    response.set_cookie(key=accounts.SESSION_COOKIE, value=token, max_age=max_age, path=_COOKIE_PATH,
                        httponly=True, secure=_secure_cookie(), samesite="lax")


def _clear_cookie(response: Response) -> None:
    response.delete_cookie(key=accounts.SESSION_COOKIE, path=_COOKIE_PATH,
                           httponly=True, secure=_secure_cookie(), samesite="lax")


def _remember_device(request: Request, response: Response, email: str) -> None:
    """Mark this browser as one that signed in to this account (see accounts.sign_in_allowed)."""
    value = accounts.issue_device(email, request.cookies.get(accounts.DEVICE_COOKIE))
    response.set_cookie(key=accounts.DEVICE_COOKIE, value=value, max_age=accounts.DEVICE_TTL_S,
                        path="/brain/auth", httponly=True, secure=_secure_cookie(), samesite="lax")


async def _email_of(user_id: str) -> str:
    from database import get_pool
    return await (await get_pool()).fetchval("SELECT email FROM users WHERE user_id = $1::uuid", user_id) or ""


def _refuse(e: accounts.AccountError) -> HTTPException:
    return HTTPException(status_code=e.status, detail=str(e))


class LoginBody(BaseModel):
    email: str = Field(max_length=320)
    password: str = Field(max_length=accounts.PASSWORD_MAX)


class PasswordBody(BaseModel):
    current_password: str = Field(max_length=accounts.PASSWORD_MAX)
    new_password: str = Field(max_length=accounts.PASSWORD_MAX)


class SetPasswordBody(BaseModel):
    token: str = Field(max_length=200)
    password: str = Field(max_length=accounts.PASSWORD_MAX)


_WRONG = "That email and password do not match an account."


@router.post("/login")
async def login(body: LoginBody, request: Request, response: Response) -> dict:
    _guard(request)
    device = accounts.known_device(request.cookies.get(accounts.DEVICE_COOKIE), body.email)
    if not await accounts.sign_in_allowed(client_ip(request), body.email, known_device=device):
        raise HTTPException(status_code=429, detail="Too many attempts. Wait 15 minutes and try again.")
    signed = await accounts.authenticate(body.email, body.password)
    if not signed:
        raise HTTPException(status_code=401, detail=_WRONG)
    _set_cookie(response, signed.token, signed.max_age)
    _remember_device(request, response, body.email)
    logger.info(f"auth: sign-in user={signed.user_id}")
    return {"ok": True}


@router.post("/logout")
async def logout(request: Request, response: Response) -> dict:
    """End THIS session server-side, not just in this browser: a copied cookie stops working too."""
    session = accounts.read_session(request.cookies.get(accounts.SESSION_COOKIE))
    if session is not None:
        await accounts.end_session(session)
    _clear_cookie(response)
    return {"ok": True}


@router.post("/logout-all")
async def logout_all(request: Request, response: Response,
                     principal: Principal = Depends(require_login)) -> dict:
    _guard(request)
    await accounts.end_all_sessions(principal.user_id)        # sessions and approved apps
    from database import get_pool
    await (await get_pool()).execute(                         # and API keys: this is the "I may be
        "UPDATE sb_api_clients SET status = 'revoked' "       # compromised" button
        "WHERE user_id = $1::uuid AND status = 'active'", principal.user_id)
    _clear_cookie(response)
    return {"ok": True}


@router.post("/password")
async def change_password(body: PasswordBody, request: Request, response: Response,
                          principal: Principal = Depends(require_login)) -> dict:
    _guard(request)
    if not await accounts.sign_in_allowed(client_ip(request), f"pw:{principal.user_id}"):
        raise HTTPException(status_code=429, detail="Too many attempts. Wait 15 minutes and try again.")
    try:
        await accounts.change_password(principal.user_id, body.current_password, body.new_password)
    except accounts.AccountError as e:
        raise _refuse(e)
    # The change ended every session, this one included; start a fresh one for this browser.
    from database import get_pool
    tv = await (await get_pool()).fetchval(
        "SELECT token_version FROM users WHERE user_id = $1::uuid", principal.user_id)
    token, max_age = accounts.issue_session(principal.user_id, int(tv))
    _set_cookie(response, token, max_age)
    _remember_device(request, response, await _email_of(principal.user_id))
    return {"ok": True}


@router.post("/set-password")
async def set_password(body: SetPasswordBody, request: Request, response: Response) -> dict:
    _guard(request)
    ip = client_ip(request)
    if not await accounts.sign_in_allowed(ip, f"setpw:{ip}"):   # per IP; a shared bucket would let one person lock out every invitee
        raise HTTPException(status_code=429, detail="Too many attempts. Wait 15 minutes and try again.")
    try:
        user_id = await accounts.use_set_password_link(body.token, body.password)
    except accounts.AccountError as e:
        raise _refuse(e)
    from database import get_pool
    row = await (await get_pool()).fetchrow(
        "SELECT token_version, disabled_at FROM users WHERE user_id = $1::uuid", user_id)
    if row and row["disabled_at"] is None:
        token, max_age = accounts.issue_session(user_id, int(row["token_version"]))
        _set_cookie(response, token, max_age)
        _remember_device(request, response, await _email_of(user_id))
    return {"ok": True, "next": "/brain/graph/view"}


_SET_PASSWORD_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Set your password</title>
<style>
body{font:16px/1.5 system-ui,sans-serif;margin:0;display:grid;place-items:center;min-height:100vh;background:#f6f7f9;color:#14161a}
form{background:#fff;padding:28px;border-radius:12px;box-shadow:0 1px 3px rgba(0,0,0,.08);width:min(360px,90vw)}
h1{font-size:20px;margin:0 0 6px}p{margin:0 0 16px;color:#4b5160;font-size:14px}
label{display:block;font-size:14px;margin:12px 0 4px}input{width:100%;box-sizing:border-box;padding:10px;border:1px solid #c9ced8;border-radius:8px;font:inherit}
button{margin-top:18px;width:100%;padding:11px;border:0;border-radius:8px;background:#1f5eff;color:#fff;font:inherit;cursor:pointer}
#msg{margin-top:12px;font-size:14px;min-height:1.5em}.err{color:#b42318}
@media (prefers-color-scheme:dark){body{background:#0f1115;color:#e8eaef}form{background:#181b21;box-shadow:none}p{color:#a3a9b6}input{background:#0f1115;color:inherit;border-color:#353a45}}
</style></head><body>
<form id="f"><h1>Set your password</h1><p>Use at least __MIN__ characters.</p>
<label for="p1">New password</label><input id="p1" type="password" autocomplete="new-password" required>
<label for="p2">Type it again</label><input id="p2" type="password" autocomplete="new-password" required>
<button type="submit">Save and sign in</button><div id="msg" role="status"></div></form>
<script>
const t=new URLSearchParams(location.hash.slice(1)).get('t')||'';
history.replaceState(null,'',location.pathname);
const msg=document.getElementById('msg');
if(!t){msg.textContent='This link is incomplete. Ask an admin for a new one.';msg.className='err';}
document.getElementById('f').addEventListener('submit',async e=>{
  e.preventDefault();const a=document.getElementById('p1').value,b=document.getElementById('p2').value;
  if(a!==b){msg.textContent='The two passwords are different.';msg.className='err';return;}
  msg.textContent='Saving…';msg.className='';
  const r=await fetch('/brain/auth/set-password',{method:'POST',credentials:'same-origin',
    headers:{'Content-Type':'application/json'},body:JSON.stringify({token:t,password:a})});
  const d=await r.json().catch(()=>({}));
  if(r.ok){location.replace(d.next||'/brain/graph/view');return;}
  msg.textContent=(d&&d.detail)||'Could not save. Try again.';msg.className='err';
});
</script></body></html>"""


@router.get("/set-password", response_class=HTMLResponse)
async def set_password_page() -> HTMLResponse:
    html = _SET_PASSWORD_HTML.replace("__MIN__", str(accounts.PASSWORD_MIN))
    return HTMLResponse(html, headers={
        "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; "
                                   "style-src 'unsafe-inline'; connect-src 'self'; form-action 'self'; "
                                   "frame-ancestors 'none'; base-uri 'none'",
        "Referrer-Policy": "no-referrer", "Cache-Control": "no-store"})


# ---------------------------------------------------------------- connected apps and keys

class RevokeBody(BaseModel):
    grant_id: str | None = Field(default=None, max_length=64)
    key_id: str | None = Field(default=None, max_length=100)


@router.get("/connections")
async def my_connections(principal: Principal = Depends(require_login)) -> dict:
    """The apps you approved (MCP connectors and other OAuth clients) and your API keys."""
    from database import get_pool
    pool = await get_pool()
    apps = await pool.fetch(
        """SELECT g.grant_id::text AS grant_id, COALESCE(NULLIF(c.client_name, ''), g.client_id) AS app,
                  g.scope, to_char(g.created_at, 'YYYY-MM-DD') AS approved,
                  to_char(g.last_used_at, 'YYYY-MM-DD HH24:MI') AS last_used
           FROM sb_oauth_grants g LEFT JOIN sb_oauth_clients c ON c.client_id = g.client_id
           JOIN users u ON u.user_id = g.user_id
           WHERE g.user_id = $1::uuid AND g.revoked_at IS NULL
             AND g.token_version = u.token_version ORDER BY g.created_at DESC""",
        principal.user_id)
    keys = await pool.fetch(
        """SELECT client_id AS key_id, name, scopes, to_char(created_at, 'YYYY-MM-DD') AS created,
                  to_char(last_used_at, 'YYYY-MM-DD HH24:MI') AS last_used
           FROM sb_api_clients WHERE user_id = $1::uuid AND status = 'active' ORDER BY created_at DESC""",
        principal.user_id)
    return {"apps": [dict(r) for r in apps], "keys": [dict(r) for r in keys]}


@router.post("/connections/revoke")
async def revoke_connection(body: RevokeBody, request: Request,
                            principal: Principal = Depends(require_login)) -> dict:
    _guard(request)
    from database import get_pool
    if body.grant_id:
        import uuid as _uuid
        try:
            grant_id = str(_uuid.UUID(body.grant_id))
        except ValueError:
            raise HTTPException(status_code=404, detail="No such connection.")
        owner = await (await get_pool()).fetchval(
            "SELECT user_id::text FROM sb_oauth_grants WHERE grant_id = $1::uuid", grant_id)
        if owner != principal.user_id:
            raise HTTPException(status_code=404, detail="No such connection.")
        from dev_api import oauth as tokens
        await tokens.revoke_grant(grant_id, "revoked by the user")
        return {"ok": True}
    if body.key_id:
        from dev_api import keys as keys_mod
        if not await keys_mod.revoke_client(body.key_id, requester_user_id=principal.user_id, is_admin=False):
            raise HTTPException(status_code=404, detail="No such key.")
        return {"ok": True}
    raise HTTPException(status_code=400, detail="Say which connection or key to revoke.")
