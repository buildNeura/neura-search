"""
Access tokens for the developer API and MCP: minting, and checking them on every call.

Written from the specifications:
  * RFC 6749 / OAuth 2.1 draft — bearer access tokens, short-lived, HS256-signed here.
  * RFC 8707 — every token names its audience: this install's MCP resource URIs. A token for
    any other audience is refused (threat model A14, docs/design/accounts-and-access.md).
  * RFC 9728 — protected-resource metadata; a 401 points the client at it through
    `WWW-Authenticate: Bearer resource_metadata="..."` so it can discover how to authorise.
  * RFC 6750 §3 — `error="invalid_token"` / `"insufficient_scope"` challenge parameters.

Two resources exist: the research server (/brain/mcp) and the quick-lookup server
(/brain/spy/mcp). Each advertises its own resource URI, as RFC 9728 requires clients to check,
and a token for either is accepted by both, so one consent covers both connectors.

Claims: iss, aud, sub (client_id), tenant, act (the user the client acts for), scope, iat, exp, jti.
Identity and tenancy come from verified claims only, then are re-checked against the live user
and credential rows on every call (A15).

The authorization-server endpoints (token, registration, consent) live in routers/oauth.py.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from fastapi import HTTPException, Request
from jose import JWTError, jwt
from loguru import logger

from config import get_settings

settings = get_settings()

SCOPES = ("brain:read", "brain:write", "brain:admin")
_SUPERSCOPE = "brain:admin"


# ---------------------------------------------------------------- identifiers and keys

def issuer() -> str:
    return settings.issuer_url


def research_resource() -> str:
    return settings.mcp_resource_url


def lookup_resource() -> str:
    """The quick-lookup server's resource URI: the research URI with /mcp → /spy/mcp."""
    base = research_resource()
    return (base[: -len("/mcp")] if base.endswith("/mcp") else base) + "/spy/mcp"


# Callers written against the older name keep working.
_spy_resource_uri = lookup_resource


def _accepted_audiences() -> frozenset[str]:
    return frozenset({research_resource(), lookup_resource()})


def _signing_key() -> str:
    return settings.api_token_secret or settings.derive_key("api-token")


# ---------------------------------------------------------------- minting

def _issue(client_id: str, tenant_id: str, user_id: str, scope: str,
           grant_id: Optional[str] = None) -> dict[str, Any]:
    lifetime = max(60, int(settings.api_token_ttl or 3600))
    issued = int(time.time())
    granted = " ".join(s for s in (scope or "").split() if s in SCOPES)
    claims = {
        "iss": issuer(), "aud": research_resource(), "sub": client_id,
        "tenant": tenant_id, "act": user_id, "scope": granted,
        "iat": issued, "exp": issued + lifetime, "jti": secrets.token_urlsafe(16),
    }
    if grant_id:
        claims["gid"] = grant_id
    return {"access_token": jwt.encode(claims, _signing_key(), algorithm="HS256"),
            "token_type": "Bearer", "expires_in": lifetime, "scope": granted}


def mint_token(client: dict[str, Any]) -> dict[str, Any]:
    """client_credentials: an issued API key pair acts for the user who created it."""
    return _issue(client["client_id"], str(client["tenant_id"]), str(client["user_id"]),
                  " ".join(client.get("scopes") or []))


def mint_user_token(client_id: str, tenant_id: str, user_id: str, scope: str,
                    grant_id: str) -> dict[str, Any]:
    """authorization_code / refresh_token: a registered client acting for a consenting user,
    under one recorded grant (revoking the grant ends this token's use)."""
    return _issue(client_id, tenant_id, user_id, scope, grant_id)


async def revoke_grant(grant_id: str, reason: str) -> None:
    """End a grant: its access tokens stop working on the next call and its refresh tokens die."""
    from database import get_pool
    pool = await get_pool()
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("UPDATE sb_oauth_grants SET revoked_at = COALESCE(revoked_at, now()) "
                               "WHERE grant_id = $1::uuid", grant_id)
            await conn.execute("DELETE FROM sb_oauth_refresh WHERE grant_id = $1::uuid", grant_id)
    logger.info(f"oauth: grant {grant_id} revoked ({reason})")


def scopes_allowed_for(viewer) -> set[str]:
    """What a member may hold right now: view-only members get read and nothing else."""
    return {"brain:read"} if "access:viewer" in (viewer.roles or []) else {"brain:read", "brain:write"}


def verify_pkce_s256(verifier: str, challenge: str) -> bool:
    """RFC 7636 §4.6: challenge == BASE64URL-NOPAD(SHA-256(ASCII(verifier))); verifier is
    43-128 characters from the unreserved set."""
    if not isinstance(verifier, str) or not isinstance(challenge, str) or not challenge:
        return False
    if not 43 <= len(verifier) <= 128 or any(c not in _PKCE_CHARS for c in verifier):
        return False
    expected = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest())
    return hmac.compare_digest(expected.rstrip(b"=").decode("ascii"), challenge)


_PKCE_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")


# ---------------------------------------------------------------- metadata documents

def authorization_server_metadata() -> dict:
    """RFC 8414, served at /.well-known/oauth-authorization-server/brain (path-inserted, because
    the issuer has the path /brain)."""
    base = issuer()
    return {
        "issuer": base,
        "authorization_endpoint": f"{base}/oauth/authorize",
        "token_endpoint": f"{base}/oauth/token",
        "registration_endpoint": f"{base}/oauth/register",
        "revocation_endpoint": f"{base}/oauth/revoke",
        "scopes_supported": list(SCOPES),
        "response_types_supported": ["code"],
        "grant_types_supported": ["authorization_code", "refresh_token", "client_credentials"],
        "code_challenge_methods_supported": ["S256"],
        "token_endpoint_auth_methods_supported": ["none", "client_secret_basic", "client_secret_post"],
    }


def protected_resource_metadata(resource: Optional[str] = None) -> dict:
    """RFC 9728 §2. `resource` must equal the URL the client is connecting to."""
    return {
        "resource": resource or research_resource(),
        "authorization_servers": [issuer()],
        "scopes_supported": list(SCOPES),
        "bearer_methods_supported": ["header"],
    }


def _metadata_location(request: Request) -> str:
    """Where this resource's RFC 9728 document lives (path-inserted well-known URI, §3.1).
    Built from PUBLIC_URL, never from request headers, so a forged Host cannot redirect
    discovery elsewhere."""
    path = request.url.path or ""
    suffix = "brain/spy/mcp" if path.rstrip("/").endswith("/spy/mcp") else "brain/mcp"
    return f"{settings.public_base}/.well-known/oauth-protected-resource/{suffix}"


# ---------------------------------------------------------------- checking a token

@dataclass
class TokenPrincipal:
    client_id: str
    tenant_id: str
    user_id: str
    scopes: set[str] = field(default_factory=set)   # granted scopes, space-split
    grant_id: Optional[str] = None                  # set for tokens a user approved (sbo_ clients)
    viewer: Any = None                              # the live permission Viewer, set by dev_principal

    def require(self, scope: str) -> None:
        if scope in self.scopes or _SUPERSCOPE in self.scopes:
            return
        challenge = f'Bearer error="insufficient_scope", scope="{scope}"'      # RFC 6750 §3.1
        raise HTTPException(status_code=403, detail=f"insufficient_scope: this call needs {scope}",
                            headers={"WWW-Authenticate": challenge})


def _unauthorized(request: Request, error: Optional[str], description: str = "") -> HTTPException:
    parts = [f'resource_metadata="{_metadata_location(request)}"']
    if error:
        parts.append(f'error="{error}"')
    if description:
        parts.append('error_description="' + description.replace('"', "'") + '"')
    return HTTPException(status_code=401, detail=description or error or "authorization required",
                         headers={"WWW-Authenticate": "Bearer " + ", ".join(parts)})


def _verified_claims(token: str) -> dict:
    """Signature, issuer and expiry by jose; audience checked here against BOTH resources
    (jose accepts a single expected audience). The aud claim is mandatory."""
    claims = jwt.decode(token, _signing_key(), algorithms=["HS256"], issuer=issuer(),
                        options={"verify_aud": False, "require_exp": True, "require_iss": True})
    aud = claims.get("aud")
    values = {aud} if isinstance(aud, str) else set(aud) if isinstance(aud, list) else set()
    if not values & _accepted_audiences():
        raise JWTError("audience")
    return claims


def read_bearer(request: Request) -> TokenPrincipal:
    """The verified claims of the request's bearer token (signature, issuer, expiry, audience)."""
    header = request.headers.get("authorization") or ""
    scheme, _, credentials = header.partition(" ")
    if scheme.lower() != "bearer" or not credentials.strip():
        # RFC 6750 §3.1: no error code when the request simply carried no token.
        raise _unauthorized(request, None, "a bearer token is required")
    try:
        claims = _verified_claims(credentials.strip())
    except JWTError as e:
        reason = str(e).lower()
        if "expired" in reason:
            raise _unauthorized(request, "invalid_token", "the token has expired")
        if "audience" in reason:
            raise _unauthorized(request, "invalid_token", "the token is for a different resource")
        raise _unauthorized(request, "invalid_token", "the token is not valid here")
    tenant, actor = claims.get("tenant"), claims.get("act")
    if not tenant or not actor:
        raise _unauthorized(request, "invalid_token", "the token names no user or company")
    gid = claims.get("gid")
    return TokenPrincipal(client_id=str(claims.get("sub") or ""), tenant_id=str(tenant),
                          user_id=str(actor), scopes=set(str(claims.get("scope") or "").split()),
                          grant_id=str(gid) if gid else None)


async def dev_principal(request: Request) -> TokenPrincipal:
    """FastAPI dependency for every developer-API and MCP call. On every call, not just at expiry:
      * the credential is still active (an API key not revoked; an app's grant not revoked and
        issued under the user's CURRENT password / sign-out version),
      * the user is still an active member of the company the token was issued in,
      * scopes are capped to the member's current access (view-only → read).
    Fails closed when any of this cannot be confirmed."""
    p = read_bearer(request)
    try:
        from database import get_pool
        pool = await get_pool()
        if p.client_id.startswith("sbo_"):
            row = await pool.fetchrow(
                """SELECT c.status, g.revoked_at, g.token_version AS granted_tv,
                          u.token_version AS current_tv,
                          (g.last_used_at IS NULL OR g.last_used_at < now() - interval '5 minutes') AS stale
                   FROM sb_oauth_grants g
                   JOIN sb_oauth_clients c ON c.client_id = g.client_id
                   JOIN users u ON u.user_id = g.user_id
                   WHERE g.grant_id = $1::uuid AND g.client_id = $2 AND g.user_id = $3::uuid
                     AND g.tenant_id = $4::uuid""",
                p.grant_id, p.client_id, p.user_id, p.tenant_id) if p.grant_id else None
            ok = bool(row and row["status"] == "active" and row["revoked_at"] is None
                      and row["granted_tv"] == row["current_tv"])
            if ok and row["stale"]:
                await pool.execute("UPDATE sb_oauth_grants SET last_used_at = now() WHERE grant_id = $1::uuid",
                                   p.grant_id)
        else:
            from dev_api import keys as keys_mod
            key = await keys_mod.get_client(p.client_id)
            ok = bool(key and key["status"] == "active" and str(key["user_id"]) == p.user_id
                      and str(key["tenant_id"]) == p.tenant_id)
        from identity import load_viewer
        found = await load_viewer(p.user_id) if ok else None
    except Exception as e:
        logger.warning(f"oauth: credential check failed, refusing: {type(e).__name__}")
        raise _unauthorized(request, "invalid_token", "the credential could not be checked; retry")
    if not ok:
        raise _unauthorized(request, "invalid_token", "this credential has been revoked")
    if found is None or not found[0].tenant_id or str(found[0].tenant_id) != str(p.tenant_id):
        raise _unauthorized(request, "invalid_token", "the user behind this token no longer has access")
    p.viewer = found[0]
    p.scopes = p.scopes & scopes_allowed_for(p.viewer)   # brain:admin is never issued to apps or keys
    return p


async def viewer_for(p: TokenPrincipal):
    """The live permission Viewer dev_principal checked for this call."""
    if p.viewer is None:
        challenge = 'Bearer error="invalid_token"'
        raise HTTPException(status_code=401, detail="the user behind this token could not be checked",
                            headers={"WWW-Authenticate": challenge})
    return p.viewer
