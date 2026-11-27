"""
The OAuth authorization server for MCP connectors and the developer API.

Written from the specifications:
  * RFC 6749 + OAuth 2.1 draft — authorization code (PKCE S256 required, RFC 7636), refresh
    token (rotated on every use), client credentials (issued API key pairs).
  * RFC 7591 — open dynamic client registration, bounded by a global hourly ceiling.
  * RFC 8414 / RFC 9728 — metadata documents at path-inserted well-known URIs.
  * RFC 9207 — the authorization response carries `iss`.

  POST /brain/oauth/token               grants (form or JSON body; client auth Basic or in body)
  POST /brain/oauth/register            dynamic client registration
  GET  /brain/oauth/authorize           consent page (needs a signed-in member)
  POST /brain/oauth/authorize/decision  the member's allow / deny (session cookie)
  GET  /.well-known/oauth-authorization-server/brain
  GET  /.well-known/oauth-protected-resource/brain/mcp
  GET  /.well-known/oauth-protected-resource/brain/spy/mcp

Threat model A13-A15: docs/design/accounts-and-access.md.
"""
from __future__ import annotations

import base64
import binascii
import json
import secrets
import time
from typing import Optional
from urllib.parse import unquote_plus, urlencode, urlsplit

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from loguru import logger
from pydantic import BaseModel, Field

from auth import Principal, require_login
from database import get_pool
from dev_api import keys as keys_mod, oauth as tokens
from netutil import client_ip, same_origin

router = APIRouter(prefix="/brain/oauth", tags=["oauth"])
well_known = APIRouter(tags=["oauth"])

CODE_TTL_S = 120
REFRESH_TTL_DAYS = 30
REGISTRATIONS_PER_HOUR = 1000         # global backstop against storage growth; the per-address limit is the real gate
UNAPPROVED_CLIENT_TTL_DAYS = 1         # a registration nobody approves within a day is swept
CLIENT_SCOPES = ("brain:read", "brain:write")          # what a registered client may ever hold


# ---------------------------------------------------------------- helpers

def _oauth_error(code: str, description: str = "", status: int = 400) -> JSONResponse:
    """RFC 6749 §5.2 error body. invalid_client answers 401 with a Basic challenge (§5.2)."""
    payload = {"error": code}
    if description:
        payload["error_description"] = description
    headers = {"Cache-Control": "no-store", "Pragma": "no-cache"}
    if code == "invalid_client":
        status = 401
        headers["WWW-Authenticate"] = 'Basic realm="oauth"'
    return JSONResponse(payload, status_code=status, headers=headers)


def _token_response(payload: dict) -> JSONResponse:
    return JSONResponse(payload, headers={"Cache-Control": "no-store", "Pragma": "no-cache"})


async def _form(request: Request) -> dict[str, str]:
    """Token-endpoint parameters: application/x-www-form-urlencoded (the standard), or JSON."""
    ctype = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    out: dict[str, str] = {}
    if ctype == "application/json":
        try:
            body = await request.json()
        except ValueError:
            return {}
        if isinstance(body, dict):
            out = {str(k): str(v) for k, v in body.items() if isinstance(v, (str, int))}
    else:
        form = await request.form()
        out = {str(k): str(v) for k, v in form.items() if isinstance(v, str)}
    return out


def _basic_credentials(request: Request) -> Optional[tuple[str, str]]:
    """RFC 6749 §2.3.1: id and secret are form-urlencoded, then joined by ':' and base64'd."""
    header = request.headers.get("authorization") or ""
    scheme, _, value = header.partition(" ")
    if scheme.lower() != "basic" or not value:
        return None
    try:
        decoded = base64.b64decode(value.strip(), validate=True).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError):
        return None
    cid, sep, secret = decoded.partition(":")
    return (unquote_plus(cid), unquote_plus(secret)) if sep else None


def _client_credentials(request: Request, params: dict[str, str]) -> tuple[str, str]:
    """(client_id, client_secret) from Basic auth or the body — never a mix of both."""
    basic = _basic_credentials(request)
    if basic:
        if params.get("client_id") and params["client_id"] != basic[0]:
            return "", ""
        return basic
    return params.get("client_id", ""), params.get("client_secret", "")


async def _registered_client(client_id: str) -> Optional[dict]:
    if not client_id.startswith("sbo_"):
        return None
    row = await (await get_pool()).fetchrow(
        "SELECT client_id, client_secret_hash, client_name, redirect_uris, "
        "token_endpoint_auth_method, scope, status, to_char(created_at, 'YYYY-MM-DD') AS registered "
        "FROM sb_oauth_clients WHERE client_id = $1",
        client_id)
    return dict(row) if row and row["status"] == "active" else None


def _client_authenticates(client: dict, secret: str) -> bool:
    """A public client (method "none") proves itself with PKCE alone; a confidential client
    must present its secret on every token request, refresh included."""
    if client["token_endpoint_auth_method"] == "none":
        return True
    stored = client["client_secret_hash"] or ""
    return bool(secret) and bool(stored) and secrets.compare_digest(keys_mod.hash_secret(secret), stored)


async def _new_refresh_token(grant_id: str, client_id: str, user_id: str, tenant_id: str, scope: str) -> str:
    raw = "sbr_" + secrets.token_urlsafe(32)
    await (await get_pool()).execute(
        """INSERT INTO sb_oauth_refresh (token_hash, client_id, user_id, tenant_id, scope, expires_at, grant_id)
           VALUES ($1, $2, $3::uuid, $4::uuid, $5, now() + make_interval(days => $6), $7::uuid)""",
        keys_mod.hash_secret(raw), client_id, user_id, tenant_id, scope, REFRESH_TTL_DAYS, grant_id)
    return raw


async def _live_member(user_id: str, tenant_id: str):
    """The member's live Viewer when still an active member of THIS company, else None."""
    from identity import load_viewer
    found = await load_viewer(user_id)
    ok = bool(found and found[0].tenant_id and str(found[0].tenant_id) == str(tenant_id))
    return found[0] if ok else None


async def _current_token_version(user_id: str) -> Optional[int]:
    return await (await get_pool()).fetchval(
        "SELECT token_version FROM users WHERE user_id = $1::uuid AND disabled_at IS NULL", user_id)


# ---------------------------------------------------------------- token endpoint

@router.post("/token")
async def token_endpoint(request: Request):
    params = await _form(request)
    grant_type = params.get("grant_type", "")
    client_id, secret = _client_credentials(request, params)

    if grant_type == "client_credentials":
        key = await keys_mod.verify_client(client_id, secret)
        if not key:
            return _oauth_error("invalid_client")
        if not await _live_member(str(key["user_id"]), str(key["tenant_id"])):
            return _oauth_error("invalid_grant", "the key's owner no longer has access")
        return _token_response(tokens.mint_token(key))

    if grant_type not in ("authorization_code", "refresh_token"):
        return _oauth_error("unsupported_grant_type")
    client = await _registered_client(client_id)
    if not client or not _client_authenticates(client, secret):
        return _oauth_error("invalid_client")
    pool = await get_pool()

    if grant_type == "authorization_code":
        code_hash = keys_mod.hash_secret(params.get("code", "")) if params.get("code") else None
        if not code_hash:
            return _oauth_error("invalid_grant", "the code is unknown or was already used")
        failure: Optional[str] = None
        replayed_grant = None
        # One transaction holding the code's row lock: a second redemption (even at the same
        # instant) waits, then sees the first one's grant and revokes it (RFC 6749 §4.1.2).
        async with pool.acquire() as conn:
            async with conn.transaction():
                row = await conn.fetchrow("SELECT * FROM sb_oauth_codes WHERE code_hash = $1 FOR UPDATE",
                                          code_hash)
                if not row:
                    failure = "the code is unknown or was already used"
                elif row["used_at"] is not None:
                    failure = "the code is unknown or was already used"
                    # Only the client it was issued to can trigger the revocation; anyone else
                    # holding a leaked code must not be able to cut the user's connection.
                    if row["client_id"] == client_id and row["grant_id"]:
                        replayed_grant = str(row["grant_id"])
                else:
                    await conn.execute("UPDATE sb_oauth_codes SET used_at = now() WHERE code_hash = $1",
                                       code_hash)                    # spent whatever happens next
                    if row["client_id"] != client_id:
                        failure = "the code was issued to another client"
                    elif row["expires_at"].timestamp() < time.time():
                        failure = "the code has expired"
                    elif params.get("redirect_uri", "") != row["redirect_uri"]:
                        failure = "redirect_uri differs from the authorization request"
                    elif not tokens.verify_pkce_s256(params.get("code_verifier", ""), row["code_challenge"]):
                        failure = "PKCE verification failed"
                    elif row["token_version"] is None or \
                            await _current_token_version(str(row["user_id"])) != row["token_version"]:
                        failure = "the approval predates a password change or sign-out"
                    elif not await _live_member(str(row["user_id"]), str(row["tenant_id"])):
                        failure = "the user no longer has access"
                    else:
                        user_id, tenant_id, scope = str(row["user_id"]), str(row["tenant_id"]), row["scope"]
                        grant_id = str(await conn.fetchval(
                            """INSERT INTO sb_oauth_grants (client_id, user_id, tenant_id, scope, token_version)
                               VALUES ($1, $2::uuid, $3::uuid, $4, $5) RETURNING grant_id""",
                            client_id, user_id, tenant_id, scope, row["token_version"]))
                        await conn.execute("UPDATE sb_oauth_codes SET grant_id = $2::uuid WHERE code_hash = $1",
                                           code_hash, grant_id)
        if replayed_grant:
            await tokens.revoke_grant(replayed_grant, "authorization code replayed")
        if failure:
            return _oauth_error("invalid_grant", failure)
    else:
        token_hash = keys_mod.hash_secret(params.get("refresh_token", "")) if params.get("refresh_token") else None
        row = await pool.fetchrow("SELECT * FROM sb_oauth_refresh WHERE token_hash = $1 AND client_id = $2",
                                  token_hash, client_id) if token_hash else None
        if not row:
            return _oauth_error("invalid_grant", "the refresh token is unknown or was already used")
        if row["used_at"] is not None:
            # A rotated-out refresh token came back: someone holds a copy. Revoke the whole grant
            # (OAuth 2.1 refresh token rotation with reuse detection).
            if row["grant_id"]:
                await tokens.revoke_grant(str(row["grant_id"]), "refresh token replayed")
            return _oauth_error("invalid_grant", "the refresh token is unknown or was already used")
        if row["expires_at"].timestamp() < time.time():
            return _oauth_error("invalid_grant", "the refresh token has expired")
        grant = await pool.fetchrow(
            """SELECT g.grant_id::text AS grant_id, g.revoked_at, g.token_version, u.token_version AS current_tv
               FROM sb_oauth_grants g JOIN users u ON u.user_id = g.user_id
               WHERE g.grant_id = $1::uuid AND g.client_id = $2""", row["grant_id"], client_id)
        if not grant or grant["revoked_at"] is not None or grant["token_version"] != grant["current_tv"]:
            return _oauth_error("invalid_grant", "this connection was revoked or predates a password change")
        grant_id = grant["grant_id"]
        user_id, tenant_id, scope = str(row["user_id"]), str(row["tenant_id"]), row["scope"]
        asked = set(params.get("scope", "").split())
        if asked:                                    # RFC 6749 §6: may narrow, never widen
            if not asked <= set(scope.split()):
                return _oauth_error("invalid_scope", "a refresh cannot add scopes")
            scope = " ".join(sorted(asked))
        if not await _live_member(user_id, tenant_id):
            return _oauth_error("invalid_grant", "the user no longer has access")
        # Every check passed: only now is the token spent, atomically. Losing this race means
        # two parties presented the same token at once — treated as a replay.
        if not await pool.fetchval("UPDATE sb_oauth_refresh SET used_at = now() "
                                   "WHERE token_hash = $1 AND used_at IS NULL RETURNING 1", token_hash):
            await tokens.revoke_grant(grant_id, "refresh token used twice at once")
            return _oauth_error("invalid_grant", "the refresh token is unknown or was already used")
        await pool.execute("DELETE FROM sb_oauth_refresh WHERE grant_id = $1::uuid AND expires_at < now()",
                           grant_id)

    out = tokens.mint_user_token(client_id, tenant_id, user_id, scope, grant_id)
    out["refresh_token"] = await _new_refresh_token(grant_id, client_id, user_id, tenant_id, scope)
    return _token_response(out)


@router.post("/revoke")
async def revocation_endpoint(request: Request):
    """RFC 7009: a client gives back a refresh or access token; the grant behind it ends.
    Always 200 (the spec says not to reveal whether the token was valid)."""
    params = await _form(request)
    client_id, secret = _client_credentials(request, params)
    client = await _registered_client(client_id)
    if not client or not _client_authenticates(client, secret):
        return _oauth_error("invalid_client")
    raw = params.get("token", "")
    grant_id = None
    if raw.startswith("sbr_"):
        grant_id = await (await get_pool()).fetchval(
            "SELECT grant_id::text FROM sb_oauth_refresh WHERE token_hash = $1 AND client_id = $2",
            keys_mod.hash_secret(raw), client_id)
    elif raw:
        try:
            claims = tokens._verified_claims(raw)
            if claims.get("sub") == client_id:
                grant_id = claims.get("gid")
        except Exception:
            grant_id = None
    if grant_id:
        await tokens.revoke_grant(str(grant_id), "revoked by the client")
    return JSONResponse(content={}, headers={"Cache-Control": "no-store", "Pragma": "no-cache"})


# ---------------------------------------------------------------- dynamic registration

def redirect_uri_allowed(uri: str) -> bool:
    """https anywhere, or http only to a loopback host (native apps, RFC 8252 §7.3).
    No fragment (RFC 6749 §3.1.2), no embedded credentials."""
    if not isinstance(uri, str) or len(uri) > 2000:
        return False
    try:
        parts = urlsplit(uri)
    except ValueError:
        return False
    if parts.fragment or "#" in uri or parts.username or parts.password or not parts.hostname:
        return False
    if parts.scheme == "https":
        return True
    return parts.scheme == "http" and parts.hostname in ("localhost", "127.0.0.1", "::1")


REGISTRATIONS_PER_ADDRESS_PER_HOUR = 10


async def _registration_budget_left(request: Request) -> Optional[JSONResponse]:
    """Open registration is bounded twice per hour: per client address (so one caller cannot
    close registration for everyone) and a global ceiling (a backstop against many addresses).
    If the counter is unavailable, registration pauses (existing clients are unaffected)."""
    hour = int(time.time()) // 3600
    try:
        from clients.redis_client import get_client
        r = get_client()
        if r is None:
            raise RuntimeError("redis unavailable")
        counts = []
        # IPv6 counted per /48: a single site usually holds a whole /48 and could otherwise
        # rotate through its /64s to get round the per-address limit.
        from accounts import ip_bucket
        source = ip_bucket(client_ip(request), v6_prefix=48)
        for bucket in (f"sb:oauth:register:ip:{source}:{hour}", f"sb:oauth:register:{hour}"):
            n = int(await r.incr(bucket))
            if n == 1:
                await r.expire(bucket, 7200)
            counts.append(n)
    except Exception as e:
        logger.warning(f"oauth: registration paused, counter unavailable: {type(e).__name__}")
        return JSONResponse({"error": "temporarily_unavailable"}, status_code=503,
                            headers={"Retry-After": "60"})
    if counts[0] > REGISTRATIONS_PER_ADDRESS_PER_HOUR or counts[1] > REGISTRATIONS_PER_HOUR:
        return JSONResponse({"error": "temporarily_unavailable",
                             "error_description": "too many registrations this hour"},
                            status_code=429, headers={"Retry-After": "3600"})
    return None


@router.post("/register")
async def register_client(request: Request):
    refused = await _registration_budget_left(request)
    if refused is not None:
        return refused
    pool = await get_pool()
    try:   # clients nobody ever approved expire; an approved client is never collected
        await pool.execute(
            "DELETE FROM sb_oauth_clients WHERE last_authorized_at IS NULL "
            "AND created_at < now() - make_interval(days => $1)", UNAPPROVED_CLIENT_TTL_DAYS)
    except Exception as e:
        logger.warning(f"oauth: client sweep skipped: {type(e).__name__}")
    try:
        meta = await request.json()
    except ValueError:
        meta = None
    if not isinstance(meta, dict):
        return _oauth_error("invalid_client_metadata", "send the client metadata as a JSON object")
    uris = meta.get("redirect_uris")
    if not isinstance(uris, list) or not 1 <= len(uris) <= 10 or not all(redirect_uri_allowed(u) for u in uris):
        return _oauth_error("invalid_redirect_uri",
                            "1-10 redirect_uris, each https (or http to localhost), with no fragment")
    method = meta.get("token_endpoint_auth_method") or "none"
    if method not in ("none", "client_secret_basic", "client_secret_post"):
        return _oauth_error("invalid_client_metadata", "unsupported token_endpoint_auth_method")
    scope = " ".join(s for s in str(meta.get("scope") or "brain:read brain:write").split()
                     if s in CLIENT_SCOPES)
    if not scope:
        return _oauth_error("invalid_client_metadata", "scope must include brain:read and/or brain:write")
    name = str(meta.get("client_name") or "")[:120]
    client_id = "sbo_" + secrets.token_urlsafe(16)
    secret = None if method == "none" else "sbs_" + secrets.token_urlsafe(32)
    await pool.execute(
        """INSERT INTO sb_oauth_clients (client_id, client_secret_hash, client_name, redirect_uris,
                                          token_endpoint_auth_method, scope)
           VALUES ($1, $2, $3, $4::text[], $5, $6)""",
        client_id, keys_mod.hash_secret(secret) if secret else None, name, uris, method, scope)
    out = {"client_id": client_id, "client_id_issued_at": int(time.time()), "client_name": name,
           "redirect_uris": uris, "token_endpoint_auth_method": method, "scope": scope,
           "grant_types": ["authorization_code", "refresh_token"], "response_types": ["code"]}
    if secret:
        out["client_secret"] = secret
        out["client_secret_expires_at"] = 0
    return JSONResponse(out, status_code=201, headers={"Cache-Control": "no-store"})


# ---------------------------------------------------------------- consent

def _authorize_problem(client: Optional[dict], query) -> Optional[str]:
    """Why this authorization request cannot proceed, or None. When the client or redirect_uri
    is wrong we must NOT redirect (RFC 6749 §4.1.2.1), so these become an error page."""
    if not client:
        return "This application is not registered here."
    if query.get("redirect_uri", "") not in list(client["redirect_uris"]):
        return "This application asked to return to an address it did not register."
    if query.get("response_type") != "code":
        return "Only the authorization-code flow is supported."
    if not query.get("code_challenge") or query.get("code_challenge_method", "S256") != "S256":
        return "The request must use PKCE with S256."
    return None


_CONSENT_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Allow access</title>
<style>
body{font:15px/1.55 system-ui,sans-serif;margin:0;min-height:100vh;display:grid;place-items:center;background:#f6f7f9;color:#14161a;padding:16px;box-sizing:border-box}
.card{background:#fff;border-radius:12px;box-shadow:0 1px 3px rgba(0,0,0,.08);padding:26px;width:min(420px,100%);box-sizing:border-box}
h1{font-size:19px;margin:0 0 10px}p{margin:8px 0;color:#4b5160}.app{color:#14161a;font-weight:600}
ul{margin:8px 0 0;padding-left:20px;color:#14161a}.note{font-size:13px}label{display:block;font-size:14px;margin:12px 0 4px}
input{width:100%;box-sizing:border-box;padding:10px;border:1px solid #c9ced8;border-radius:8px;font:inherit}
.row{display:flex;gap:10px;margin-top:18px}button{flex:1;padding:11px;border-radius:8px;font:inherit;cursor:pointer;border:1px solid #c9ced8;background:#fff;color:inherit}
button.primary{background:#1f5eff;border-color:#1f5eff;color:#fff}#msg{min-height:1.4em;font-size:14px;margin-top:12px}.err{color:#b42318}
@media (prefers-color-scheme:dark){body{background:#0f1115;color:#e8eaef}.card{background:#181b21;box-shadow:none}p{color:#a3a9b6}.app,ul{color:#e8eaef}input,button{background:#0f1115;color:#e8eaef;border-color:#353a45}}
</style></head><body><main class="card" id="card"></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent);
const card=document.getElementById('card');
const SCOPE_TEXT={'brain:read':'Search and read the knowledge you can see','brain:write':'Add knowledge on your behalf'};
function el(tag,attrs,text){const e=document.createElement(tag);for(const k in (attrs||{}))e.setAttribute(k,attrs[k]);if(text!==undefined)e.textContent=text;return e;}
function clear(){while(card.firstChild)card.removeChild(card.firstChild);}
function status(t,bad){let m=document.getElementById('msg');if(!m){m=el('div',{id:'msg',role:'status'});card.appendChild(m);}m.textContent=t;m.className=bad?'err':'';}
function showError(t){clear();card.appendChild(el('h1',{},'Cannot continue'));card.appendChild(el('p',{class:'err'},t));}
function showSignIn(){
  clear();card.appendChild(el('h1',{},'Sign in to continue'));
  const p=el('p');p.appendChild(el('span',{class:'app'},D.client));p.appendChild(document.createTextNode(' wants to connect to your company search.'));card.appendChild(p);
  const f=el('form');f.appendChild(el('label',{for:'e'},'Email'));f.appendChild(el('input',{id:'e',type:'email',autocomplete:'username',required:''}));
  f.appendChild(el('label',{for:'pw'},'Password'));f.appendChild(el('input',{id:'pw',type:'password',autocomplete:'current-password',required:''}));
  const r=el('div',{class:'row'});r.appendChild(el('button',{type:'submit',class:'primary'},'Sign in'));f.appendChild(r);card.appendChild(f);
  f.addEventListener('submit',async ev=>{ev.preventDefault();status('Signing in…');
    const res=await fetch('/brain/auth/login',{method:'POST',credentials:'same-origin',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({email:document.getElementById('e').value,password:document.getElementById('pw').value})});
    if(res.ok){start();return;}const d=await res.json().catch(()=>({}));status(d.detail||'Could not sign in.',true);});
}
function showConsent(me){
  clear();card.appendChild(el('h1',{},'Allow access?'));
  const p=el('p');p.appendChild(el('span',{class:'app'},D.client));p.appendChild(document.createTextNode(' is asking to act for you ('+(me.email||'')+') in '+(me.tenant_name||'your company')+'. It will be able to:'));card.appendChild(p);
  const ul=el('ul');for(const s of D.scope.split(' ')){if(SCOPE_TEXT[s])ul.appendChild(el('li',{},SCOPE_TEXT[s]));}card.appendChild(ul);
  const dest=el('p');dest.appendChild(document.createTextNode('After you choose, you will be sent to '));dest.appendChild(el('span',{class:'app'},D.destination));
  dest.appendChild(document.createTextNode('. Allow only if that is the app you meant to connect.'));card.appendChild(dest);
  card.appendChild(el('p',{class:'note'},'The name \u201c'+D.client+'\u201d was chosen by the app itself and has not been checked'+(D.registered?' (it registered here on '+D.registered+')':'')+'.'));
  card.appendChild(el('p',{},'It sees only what you can see. You can revoke it any time from your account page.'));
  const r=el('div',{class:'row'});const no=el('button',{type:'button'},'Deny');const yes=el('button',{type:'button',class:'primary'},'Allow');r.appendChild(no);r.appendChild(yes);card.appendChild(r);
  no.onclick=()=>decide(false);yes.onclick=()=>decide(true);
}
async function decide(approve){
  status('…');
  const res=await fetch('/brain/oauth/authorize/decision',{method:'POST',credentials:'same-origin',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({client_id:D.client_id,redirect_uri:D.redirect_uri,code_challenge:D.code_challenge,scope:D.scope,state:D.state,approve:approve})});
  const d=await res.json().catch(()=>({}));
  if(res.ok&&d.redirect){location.assign(d.redirect);return;}
  if(res.status===401){showSignIn();return;}
  status(d.detail||'That did not work. Try again.',true);
}
async function start(){
  if(D.error){showError(D.error);return;}
  const res=await fetch('/brain/me',{credentials:'same-origin'});const me=await res.json().catch(()=>({anonymous:true}));
  if(me.anonymous){showSignIn();return;}showConsent(me);
}
start();
</script></body></html>"""

def _display_host(uri: str) -> str:
    """The host a code will be sent to, as the browser will really resolve it: international
    (Unicode) names are shown in their ASCII form, so a look-alike such as "аpple.com" (Cyrillic а)
    appears as "xn--pple-43d.com" and cannot pass for the real one."""
    try:
        parts = urlsplit(uri)
        host = parts.hostname or ""
        port = f":{parts.port}" if parts.port else ""
    except ValueError:
        return uri[:200]
    try:
        ascii_host = host.encode("idna").decode("ascii")
    except UnicodeError:
        ascii_host = host.encode("ascii", "backslashreplace").decode("ascii")
    return (ascii_host + port) if ascii_host == host else f"{ascii_host}{port} (written as {host})"


_PAGE_HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                               "connect-src 'self'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'",
    "X-Frame-Options": "DENY",          # nobody may frame the consent page (clickjacking)
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


def _page_data(values: dict) -> str:
    # JSON inside <script type="application/json">: escape "<" so no value can close the tag.
    return json.dumps(values).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


@router.get("/authorize", response_class=HTMLResponse)
async def authorize(request: Request) -> HTMLResponse:
    q = request.query_params
    client = await _registered_client(q.get("client_id", ""))
    problem = _authorize_problem(client, q)
    registered = set((client or {}).get("scope", "").split())
    scope = " ".join(s for s in (q.get("scope") or (client or {}).get("scope", "")).split() if s in registered)
    if not problem and not scope:
        problem = "This application asked for no permission it registered."
    destination = _display_host(q.get("redirect_uri", ""))
    data = {"error": problem, "client": ((client or {}).get("client_name") or q.get("client_id", ""))[:120],
            "client_id": q.get("client_id", ""), "redirect_uri": q.get("redirect_uri", ""),
            "destination": destination[:200], "registered": (client or {}).get("registered", ""),
            "code_challenge": q.get("code_challenge", ""), "state": q.get("state", "")[:500],
            "scope": scope}
    return HTMLResponse(_CONSENT_PAGE.replace("__DATA__", _page_data(data)), headers=_PAGE_HEADERS)


class Decision(BaseModel):
    client_id: str = Field(max_length=100)
    redirect_uri: str = Field(max_length=2000)
    code_challenge: str = Field(min_length=43, max_length=128)
    scope: str = Field(default="brain:read", max_length=200)
    state: str = Field(default="", max_length=500)
    approve: bool


@router.post("/authorize/decision")
async def decision(body: Decision, request: Request, principal: Principal = Depends(require_login)) -> dict:
    ctype = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    if ctype != "application/json" or not same_origin(request):
        raise HTTPException(status_code=403, detail="This request did not come from this site.")
    client = await _registered_client(body.client_id)
    if not client or body.redirect_uri not in list(client["redirect_uris"]):
        raise HTTPException(status_code=400, detail="Unknown application or return address.")
    tenant_id = principal.viewer.tenant_id
    if not tenant_id:
        raise HTTPException(status_code=403, detail="You are not an active member of a company.")
    joiner = "&" if "?" in body.redirect_uri else "?"
    reply = {"iss": tokens.issuer()}
    if body.state:
        reply["state"] = body.state
    if not body.approve:
        return {"redirect": body.redirect_uri + joiner + urlencode({"error": "access_denied", **reply})}
    # Granted = asked for ∩ registered ∩ what this member may hold (view-only → read only).
    registered = set((client["scope"] or "").split())
    allowed = tokens.scopes_allowed_for(principal.viewer)
    scope = " ".join(s for s in body.scope.split() if s in registered and s in allowed)
    if not scope:
        raise HTTPException(status_code=400, detail="This application asks for access you cannot grant.")
    pool = await get_pool()
    token_version = await _current_token_version(principal.user_id)
    if token_version is None:
        raise HTTPException(status_code=401, detail="Sign in again.")
    await pool.execute("UPDATE sb_oauth_clients SET last_authorized_at = now() WHERE client_id = $1",
                       body.client_id)
    code = "sbc_" + secrets.token_urlsafe(32)
    await pool.execute(
        """INSERT INTO sb_oauth_codes (code_hash, client_id, redirect_uri, code_challenge, user_id,
                                        tenant_id, scope, expires_at, token_version)
           VALUES ($1, $2, $3, $4, $5::uuid, $6::uuid, $7, now() + make_interval(secs => $8), $9)""",
        keys_mod.hash_secret(code), body.client_id, body.redirect_uri, body.code_challenge,
        principal.user_id, tenant_id, scope, CODE_TTL_S, token_version)
    logger.info(f"oauth: user {principal.user_id} approved client {body.client_id} scope={scope!r}")
    return {"redirect": body.redirect_uri + joiner + urlencode({"code": code, **reply})}


# ---------------------------------------------------------------- metadata

@well_known.get("/.well-known/oauth-authorization-server/brain")
async def authorization_server_metadata() -> dict:
    return tokens.authorization_server_metadata()


@well_known.get("/.well-known/oauth-protected-resource/brain/mcp")
async def research_resource_metadata() -> dict:
    return tokens.protected_resource_metadata(tokens.research_resource())


@well_known.get("/.well-known/oauth-protected-resource/brain/spy/mcp")
async def lookup_resource_metadata() -> dict:
    return tokens.protected_resource_metadata(tokens.lookup_resource())
