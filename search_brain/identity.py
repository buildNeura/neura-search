"""
Resolve a verified user_id into a permission Viewer (accounts tables: accounts.py).

Viewer.tenant_id = the user's ACTIVE company. Viewer.roles is the union of the member's role TOKENS:
  - the role ('owner'|'admin'|'member') + a bare 'admin' for owner/admin,
  - the access-capability token  'access:<owner|admin|editor|viewer>',
  - every catalog token for the member's title/department/group ids (e.g. 'title:cto',
    'dept:accounting') — the vocabulary that node.allowed_roles is matched against.
A deactivated membership (status<>'active') drops the user to public-only with no node rewrites.
Also returns the operator flag (users.is_admin) used to gate /brain/admin/*.
"""
from __future__ import annotations

from typing import Optional, Tuple

from database import get_pool
from models import Viewer


async def load_viewer(user_id: str, token_version: Optional[int] = None,
                      session_id: Optional[str] = None) -> Optional[Tuple[Viewer, bool]]:
    """Return (Viewer, is_operator) for a verified user_id, or None when the user does not exist,
    is disabled, (when token_version is given) the session predates a password change, role
    change or "sign out everywhere", or (when session_id is given) that session was signed out."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT u.active_tenant_id::text AS tenant_id,
                   COALESCE(u.is_admin, FALSE) AS is_admin,
                   u.disabled_at, u.token_version,
                   ($2::text IS NOT NULL AND EXISTS (SELECT 1 FROM sb_ended_sessions s
                                                      WHERE s.jti = $2::text)) AS ended,
                   tm.role        AS role,
                   tm.access_role AS access_role,
                   tm.status      AS status,
                   COALESCE(tm.title_ids,'{}') || COALESCE(tm.dept_ids,'{}') || COALESCE(tm.group_ids,'{}') AS cat_ids
            FROM users u
            LEFT JOIN tenant_members tm
                   ON tm.tenant_id = u.active_tenant_id AND tm.user_id = u.user_id
            WHERE u.user_id = $1::uuid
            """,
            user_id, session_id,
        )
        if not row or row["disabled_at"] is not None or row["ended"]:
            return None
        if token_version is not None and int(row["token_version"]) != int(token_version):
            return None
        # Fail CLOSED on tenant scope: only an explicitly-active membership row grants the
        # active tenant's company-visibility. `status` defaults to 'active' for every real
        # member (incl. solo owners, per migration 057 backfill), so a NULL status means the
        # LEFT JOIN found NO membership row — an orphaned active_tenant_id pointer (e.g. left
        # over after a membership was removed). Treat both that and an explicitly deactivated
        # membership as solo/public, never inheriting the tenant's private nodes.
        if (row["status"] or "") != "active":
            return Viewer(user_id=user_id), bool(row["is_admin"])
        roles: list[str] = []
        if row["role"]:
            roles.append(row["role"])               # owner | admin | member (legacy token)
            if row["role"] in ("owner", "admin"):
                roles.append("admin")               # company owner/admin → sees admin-scoped nodes
        access = row["access_role"] or ("owner" if row["role"] == "owner"
                                        else "admin" if row["role"] == "admin" else "editor")
        roles.append(f"access:{access}")
        if access in ("owner", "admin") and "admin" not in roles:
            roles.append("admin")
        # Resolve the member's title/department/group catalog ids → match tokens.
        cat_ids = [c for c in (row["cat_ids"] or [])]
        if cat_ids and row["tenant_id"]:
            crows = await conn.fetch(
                "SELECT token FROM tenant_role_catalog WHERE tenant_id=$1::uuid AND role_id = ANY($2::uuid[])",
                row["tenant_id"], cat_ids)
            roles.extend(c["token"] for c in crows if c["token"])
    # de-dup, preserve order
    seen: set[str] = set()
    roles = [r for r in roles if not (r in seen or seen.add(r))]
    return Viewer(tenant_id=row["tenant_id"], roles=roles, user_id=user_id), bool(row["is_admin"])
