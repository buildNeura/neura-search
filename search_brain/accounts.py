"""
Accounts owned by Search: users, the company (tenant), members, the role catalogue and one-time
set-password links. Design and threat model: docs/design/accounts-and-access.md (A1-A15).

Nothing here trusts a value from a request body for identity or tenancy: callers pass the actor
and tenant they got from a verified session.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import re
import secrets
import time
import uuid
from dataclasses import dataclass
from typing import Optional

import asyncpg
from jose import JWTError, jwt
from loguru import logger

from config import get_settings
from database import get_pool

settings = get_settings()

SCHEMA = """
CREATE TABLE IF NOT EXISTS tenants (
    tenant_id      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    kind           TEXT NOT NULL DEFAULT 'company' CHECK (kind IN ('company', 'solo')),
    name           TEXT NOT NULL,
    owner_user_id  UUID,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS users (
    user_id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    email            TEXT NOT NULL,
    full_name        TEXT NOT NULL DEFAULT '',
    password_hash    TEXT,
    is_admin         BOOLEAN NOT NULL DEFAULT FALSE,
    active_tenant_id UUID REFERENCES tenants(tenant_id) ON DELETE SET NULL,
    token_version    INTEGER NOT NULL DEFAULT 1,
    disabled_at      TIMESTAMPTZ,
    last_login_at    TIMESTAMPTZ,
    loc_label TEXT, loc_suburb TEXT, loc_city TEXT, loc_region TEXT, loc_country TEXT,
    loc_cc TEXT, loc_lat DOUBLE PRECISION, loc_lon DOUBLE PRECISION, loc_updated_at TIMESTAMPTZ,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX IF NOT EXISTS users_email_ci ON users (lower(email));
CREATE TABLE IF NOT EXISTS tenant_members (
    tenant_id   UUID NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    user_id     UUID NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    role        TEXT NOT NULL DEFAULT 'member' CHECK (role IN ('owner', 'admin', 'member')),
    access_role TEXT CHECK (access_role IN ('owner', 'admin', 'editor', 'viewer')),
    status      TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'deactivated')),
    title_ids   UUID[] NOT NULL DEFAULT '{}',
    dept_ids    UUID[] NOT NULL DEFAULT '{}',
    group_ids   UUID[] NOT NULL DEFAULT '{}',
    joined_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, user_id)
);
CREATE TABLE IF NOT EXISTS tenant_role_catalog (
    role_id    UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id  UUID NOT NULL REFERENCES tenants(tenant_id) ON DELETE CASCADE,
    kind       TEXT NOT NULL CHECK (kind IN ('title', 'dept', 'group')),
    label      TEXT NOT NULL,
    token      TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, token)
);
CREATE TABLE IF NOT EXISTS sb_account_tokens (
    token_hash TEXT PRIMARY KEY,
    user_id    UUID NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    purpose    TEXT NOT NULL CHECK (purpose IN ('set_password')),
    created_by UUID,
    expires_at TIMESTAMPTZ NOT NULL,
    used_at    TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
-- Sessions ended by "sign out" on one device (each session token has its own id). Rows can be
-- dropped once the token itself would have expired.
CREATE TABLE IF NOT EXISTS sb_ended_sessions (
    jti        TEXT PRIMARY KEY,
    expires_at TIMESTAMPTZ NOT NULL
);
-- Who changed whose access, and when: shown to owners and admins on the People page, so a
-- change made by any one admin is visible to the others.
CREATE TABLE IF NOT EXISTS sb_people_events (
    event_id   BIGSERIAL PRIMARY KEY,
    tenant_id  UUID NOT NULL,
    actor_id   UUID,
    target_id  UUID,
    change     TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS sb_people_events_tenant ON sb_people_events (tenant_id, created_at DESC);
"""


async def record_people_event(tenant_id: str, actor_id: Optional[str], target_id: Optional[str],
                              change: str) -> None:
    pool = await get_pool()
    await pool.execute(
        "INSERT INTO sb_people_events (tenant_id, actor_id, target_id, change) "
        "VALUES ($1::uuid, $2::uuid, $3::uuid, $4)", tenant_id, actor_id, target_id, change[:300])


async def people_events(tenant_id: str, actor_id: str, limit: int = 100) -> list[dict]:
    pool = await get_pool()
    async with pool.acquire() as conn:
        await _actor_role(conn, tenant_id, actor_id)
        rows = await conn.fetch(
            """SELECT to_char(e.created_at, 'YYYY-MM-DD HH24:MI') AS at, a.email AS actor,
                      t.email AS target, e.change
               FROM sb_people_events e LEFT JOIN users a ON a.user_id = e.actor_id
               LEFT JOIN users t ON t.user_id = e.target_id
               WHERE e.tenant_id = $1::uuid ORDER BY e.created_at DESC LIMIT $2""", tenant_id, limit)
    return [dict(r) for r in rows]


async def ensure_schema() -> None:
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(SCHEMA)


class AccountError(Exception):
    """A refusal that is safe to show the caller verbatim (never contains a secret)."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


# ------------------------------------------------------------------ passwords (A2, A3, A9)

_SCRYPT_N, _SCRYPT_R, _SCRYPT_P = 2 ** 17, 8, 1      # OWASP 2023 minimum for scrypt
_SCRYPT_MAXMEM = 256 * 1024 * 1024
_HASH_SLOTS = asyncio.Semaphore(2)                    # bounds peak memory to ~2 x 128 MiB
PASSWORD_MIN, PASSWORD_MAX = 12, 1024


def check_password_rules(password: str) -> None:
    if not isinstance(password, str) or len(password) < PASSWORD_MIN:
        raise AccountError(f"Use a password of at least {PASSWORD_MIN} characters.")
    if len(password) > PASSWORD_MAX:
        raise AccountError(f"Passwords are limited to {PASSWORD_MAX} characters.")


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=n, r=r, p=p,
                          maxmem=_SCRYPT_MAXMEM, dklen=32)


def _hash_sync(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = _scrypt(password, salt, _SCRYPT_N, _SCRYPT_R, _SCRYPT_P)
    b64 = lambda b: base64.b64encode(b).decode("ascii")  # noqa: E731
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${b64(salt)}${b64(digest)}"


def _verify_sync(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt_b64, digest_b64 = stored.split("$")
        if scheme != "scrypt":
            return False
        want = base64.b64decode(digest_b64)
        got = _scrypt(password, base64.b64decode(salt_b64), int(n), int(r), int(p))
        return hmac.compare_digest(got, want)
    except (ValueError, TypeError):
        return False


async def hash_password(password: str) -> str:
    check_password_rules(password)
    async with _HASH_SLOTS:
        return await asyncio.to_thread(_hash_sync, password)


_DUMMY_HASH: Optional[str] = None


async def verify_password(password: str, stored: Optional[str]) -> bool:
    """Constant-shape check: when there is no stored hash, a dummy hash is checked instead so an
    unknown email costs the same time as a wrong password (A3)."""
    global _DUMMY_HASH
    if not isinstance(password, str) or len(password) > PASSWORD_MAX:
        return False
    async with _HASH_SLOTS:
        if not stored:
            if _DUMMY_HASH is None:
                _DUMMY_HASH = await asyncio.to_thread(_hash_sync, secrets.token_urlsafe(24))
            await asyncio.to_thread(_verify_sync, password, _DUMMY_HASH)
            return False
        return await asyncio.to_thread(_verify_sync, password, stored)


# ------------------------------------------------------------------ sessions (A1, A5, A12)

SESSION_COOKIE = "sb_session"


def issue_session(user_id: str, token_version: int) -> tuple[str, int]:
    """A signed session token for the cookie. Returns (token, max_age_seconds)."""
    ttl = max(1, int(settings.session_ttl_hours)) * 3600
    now = int(time.time())
    claims = {"type": "access", "sub": str(user_id), "tv": int(token_version),
              "iat": now, "exp": now + ttl, "jti": secrets.token_urlsafe(12)}
    return jwt.encode(claims, settings.derive_key("session"), algorithm="HS256"), ttl


class Session(tuple):
    """(user_id, token_version) plus the session's own id and expiry, for ending one session."""

    def __new__(cls, user_id: str, token_version: int, jti: str, exp: int):
        self = super().__new__(cls, (user_id, token_version))
        self.jti, self.exp = jti, exp
        return self


def read_session(token: Optional[str]) -> Optional[Session]:
    """The session in a validly signed, unexpired token, else None. The caller still has to check
    the database (load_viewer does) so a disabled user, an old token_version or a session ended
    by sign-out is refused."""
    if not token:
        return None
    try:
        claims = jwt.decode(token, settings.derive_key("session"), algorithms=["HS256"],
                            options={"require_exp": True, "require_sub": True})
    except JWTError:
        return None
    if claims.get("type") != "access" or not isinstance(claims.get("jti"), str):
        return None
    try:
        return Session(str(uuid.UUID(str(claims["sub"]))), int(claims.get("tv")),
                       claims["jti"][:64], int(claims["exp"]))
    except (KeyError, TypeError, ValueError):
        return None


async def end_session(session: Session) -> None:
    """Sign out THIS session only: its token stops working even if it was copied elsewhere."""
    pool = await get_pool()
    await pool.execute(
        "INSERT INTO sb_ended_sessions (jti, expires_at) VALUES ($1, to_timestamp($2)) "
        "ON CONFLICT (jti) DO NOTHING", session.jti, session.exp)
    await pool.execute("DELETE FROM sb_ended_sessions WHERE expires_at < now()")


# ------------------------------------------------------------------ sign-in limits (A2, A10)

_mem_counts: dict[str, tuple[int, float]] = {}
_MEM_MAX_KEYS = 50_000
_FULL = 10 ** 9      # returned when the in-memory table is full: every limit reads as exceeded


async def _count(key: str, window_s: int) -> int:
    """Attempts in the current window. Uses Redis; if Redis is unavailable it counts in process
    memory instead of letting every attempt through. A live window is never evicted to make
    room (that would let a flood reset someone's counter); when the table is full of live
    windows, every new key counts as over the limit until windows expire."""
    try:
        from clients.redis_client import get_client
        r = get_client()
        if r is not None:
            n = await r.incr(key)
            if int(n) == 1:
                await r.expire(key, window_s)
            return int(n)
    except Exception as e:
        logger.warning(f"accounts: sign-in limiter using memory (redis unavailable): {type(e).__name__}")
    now = time.monotonic()
    if key not in _mem_counts and len(_mem_counts) >= _MEM_MAX_KEYS:
        for k in [k for k, (_n, started) in _mem_counts.items() if now - started > window_s]:
            del _mem_counts[k]
        if len(_mem_counts) >= _MEM_MAX_KEYS:
            return _FULL
    n, started = _mem_counts.get(key, (0, now))
    if now - started > window_s:
        n, started = 0, now
    _mem_counts[key] = (n + 1, started)
    return n + 1


def ip_bucket(ip: str, v6_prefix: int = 64) -> str:
    """The unit an address is counted as: an IPv4 address itself (also when written in IPv6
    form, ::ffff:a.b.c.d), an IPv6 address per /64 (what one subscriber usually controls)."""
    try:
        import ipaddress
        a = ipaddress.ip_address(ip)
        if a.version == 6 and a.ipv4_mapped is not None:
            return str(a.ipv4_mapped)
        if a.version == 6:
            return str(ipaddress.ip_network(f"{a}/{v6_prefix}", strict=False))
        return str(a)
    except ValueError:
        return ip or "unknown"


_ip_bucket = ip_bucket


LOGIN_PER_IP_AND_EMAIL_15MIN = 10   # one place guessing one account
LOGIN_PER_EMAIL_15MIN = 50          # one account, guessed from many places
LOGIN_PER_IP_15MIN = 60             # one place guessing many accounts


LOGIN_PER_DEVICE_15MIN = 10
_device_counts: dict[str, tuple[int, float]] = {}   # only ever holds devices that signed in before


async def sign_in_allowed(ip: str, email: str, known_device: Optional[str] = None) -> bool:
    """Three counters, so a stranger elsewhere cannot lock a person out with 10 wrong guesses
    (that needs 50 from many places), while guessing stays slow from any one place.

    A browser that already signed in to this account (known_device, from a signed cookie) is
    counted on its own instead, so nobody else's guessing can lock the person out of their
    usual browser (OWASP "device cookies"). Its counter lives apart from the shared table, so a
    flood of strangers cannot evict or fill it."""
    if known_device:
        now = time.monotonic()
        n, started = _device_counts.get(known_device, (0, now))
        if now - started > 900:
            n, started = 0, now
        _device_counts[known_device] = (n + 1, started)
        if len(_device_counts) > 100_000:                  # bounded by real past sign-ins
            for k in [k for k, (_n, s) in _device_counts.items() if now - s > 900]:
                del _device_counts[k]
        return n + 1 <= LOGIN_PER_DEVICE_15MIN
    window = int(time.time()) // 900
    bucket = _ip_bucket(ip)
    em = hashlib.sha256(normalize_email(email).encode()).hexdigest()[:32]
    pair = await _count(f"sb:login:pair:{bucket}:{em}:{window}", 900)
    per_email = await _count(f"sb:login:em:{em}:{window}", 900)
    per_ip = await _count(f"sb:login:ip:{bucket}:{window}", 900)
    return (pair <= LOGIN_PER_IP_AND_EMAIL_15MIN and per_email <= LOGIN_PER_EMAIL_15MIN
            and per_ip <= LOGIN_PER_IP_15MIN)


# ------------------------------------------------------------------ users

_EMAIL_RE = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,253}\.[^@\s]{2,63}$")


def normalize_email(email: str) -> str:
    return (email or "").strip().lower()


def check_email(email: str) -> str:
    e = normalize_email(email)
    if not _EMAIL_RE.match(e):
        raise AccountError("Enter a valid email address.")
    return e


@dataclass
class SignedIn:
    user_id: str
    token: str
    max_age: int


async def authenticate(email: str, password: str) -> Optional[SignedIn]:
    """Check credentials. Same result shape and similar timing for an unknown email, a wrong
    password or a disabled account (A3)."""
    e = normalize_email(email)
    pool = await get_pool()
    row = await pool.fetchrow(
        "SELECT user_id::text AS user_id, password_hash, token_version, disabled_at "
        "FROM users WHERE lower(email) = $1", e) if e else None
    ok = await verify_password(password, row["password_hash"] if row else None)
    if not ok or not row or row["disabled_at"] is not None:
        return None
    await pool.execute("UPDATE users SET last_login_at = now() WHERE user_id = $1::uuid", row["user_id"])
    token, max_age = issue_session(row["user_id"], row["token_version"])
    return SignedIn(user_id=row["user_id"], token=token, max_age=max_age)


# ------------------------------------------------------------------ recognised devices (A2)

DEVICE_COOKIE = "sb_device"
DEVICE_TTL_S = 365 * 24 * 3600


def _email_tag(email: str) -> str:
    return hashlib.sha256(("device|" + normalize_email(email)).encode()).hexdigest()[:24]


def issue_device(email: str, existing: Optional[str] = None) -> str:
    """A signed marker that this browser signed in to this account before. Keeps the browser's
    device id when it already has one."""
    device_id = None
    if existing:
        parsed = _read_device(existing)
        device_id = parsed[1] if parsed else None
    payload = f"{_email_tag(email)}.{device_id or secrets.token_urlsafe(16)}.{int(time.time()) + DEVICE_TTL_S}"
    mac = hmac.new(settings.derive_key("device").encode(), payload.encode(), hashlib.sha256).hexdigest()[:32]
    return f"{payload}.{mac}"


def _read_device(value: str) -> Optional[tuple[str, str]]:
    try:
        tag, device_id, exp, mac = value.split(".")
    except (AttributeError, ValueError):
        return None
    want = hmac.new(settings.derive_key("device").encode(), f"{tag}.{device_id}.{exp}".encode(),
                    hashlib.sha256).hexdigest()[:32]
    if not hmac.compare_digest(want, mac) or int(exp) < time.time():
        return None
    return tag, device_id


def known_device(cookie: Optional[str], email: str) -> Optional[str]:
    """The device id when the cookie is genuine, unexpired and was issued for THIS email."""
    parsed = _read_device(cookie or "")
    if not parsed or not hmac.compare_digest(parsed[0], _email_tag(email)):
        return None
    return parsed[1]


async def end_all_sessions(user_id: str) -> None:
    """Every session issued so far stops working on its next request (A5)."""
    pool = await get_pool()
    await pool.execute("UPDATE users SET token_version = token_version + 1 WHERE user_id = $1::uuid",
                       user_id)


async def create_company(name: str) -> str:
    name = (name or "").strip()[:200]
    if not name:
        raise AccountError("Give the company a name.")
    pool = await get_pool()
    return str(await pool.fetchval(
        "INSERT INTO tenants (kind, name) VALUES ('company', $1) RETURNING tenant_id", name))


_ACCESS_FOR_ROLE = {"owner": "owner", "admin": "admin"}


def _access_for(role: str, access_role: Optional[str]) -> str:
    if role in _ACCESS_FOR_ROLE:
        return _ACCESS_FOR_ROLE[role]
    if access_role not in (None, "", "editor", "viewer"):
        raise AccountError("A member's access must be 'editor' or 'viewer'.")
    return access_role or "editor"


async def create_user(*, email: str, full_name: str, tenant_id: str, role: str = "member",
                      access_role: Optional[str] = None, password: Optional[str] = None,
                      is_operator: bool = False) -> str:
    """Create a user and their membership in one transaction. Without a password the account
    cannot sign in until a set-password link is used."""
    e = check_email(email)
    if role not in ("owner", "admin", "member"):
        raise AccountError("Role must be owner, admin or member.")
    access = _access_for(role, access_role)
    pw_hash = await hash_password(password) if password else None
    pool = await get_pool()
    async with pool.acquire() as conn:
        async with conn.transaction():
            if await conn.fetchval("SELECT 1 FROM users WHERE lower(email) = $1", e):
                raise AccountError("An account with that email already exists.", status=409)
            try:
                uid = str(await conn.fetchval(
                    """INSERT INTO users (email, full_name, password_hash, is_admin, active_tenant_id)
                       VALUES ($1, $2, $3, $4, $5::uuid) RETURNING user_id""",
                    e, (full_name or "").strip()[:200], pw_hash, bool(is_operator), tenant_id))
            except asyncpg.UniqueViolationError:   # a concurrent create won the race
                raise AccountError("An account with that email already exists.", status=409)
            await conn.execute(
                """INSERT INTO tenant_members (tenant_id, user_id, role, access_role, status)
                   VALUES ($1::uuid, $2::uuid, $3, $4, 'active')""", tenant_id, uid, role, access)
            if role == "owner":
                await conn.execute(
                    "UPDATE tenants SET owner_user_id = COALESCE(owner_user_id, $2::uuid) "
                    "WHERE tenant_id = $1::uuid", tenant_id, uid)
    logger.info(f"accounts: created user {uid} role={role}")
    return uid


# ------------------------------------------------------------------ one-time links (A8)

LINK_TTL_HOURS = 72


def _link_hash(raw: str) -> str:
    return hmac.new(settings.derive_key("account-token").encode(), raw.encode(),
                    hashlib.sha256).hexdigest()


async def create_set_password_link(user_id: str, created_by: Optional[str]) -> str:
    """A fresh single-use token; every older unused link for this user stops working."""
    raw = secrets.token_urlsafe(32)
    pool = await get_pool()
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute(
                "UPDATE sb_account_tokens SET used_at = now() "
                "WHERE user_id = $1::uuid AND purpose = 'set_password' AND used_at IS NULL", user_id)
            await conn.execute(
                """INSERT INTO sb_account_tokens (token_hash, user_id, purpose, created_by, expires_at)
                   VALUES ($1, $2::uuid, 'set_password', $3::uuid, now() + make_interval(hours => $4))""",
                _link_hash(raw), user_id, created_by, LINK_TTL_HOURS)
    return raw


def set_password_url(raw: str) -> str:
    return f"{settings.public_base}/brain/auth/set-password#t={raw}"


async def use_set_password_link(raw: str, new_password: str) -> str:
    """Consume a link and set the password. Ends every existing session for the user."""
    check_password_rules(new_password)
    if not raw or len(raw) > 200:
        raise AccountError("This link is not valid. Ask an admin for a new one.")
    pool = await get_pool()
    # Check the link BEFORE the deliberately slow hash, so made-up links cost the server nothing.
    if not await pool.fetchval(
            "SELECT 1 FROM sb_account_tokens WHERE token_hash = $1 AND purpose = 'set_password' "
            "AND used_at IS NULL AND expires_at > now()", _link_hash(raw)):
        raise AccountError("This link is not valid or has expired. Ask an admin for a new one.")
    new_hash = await hash_password(new_password)
    async with pool.acquire() as conn:
        async with conn.transaction():
            row = await conn.fetchrow(
                """UPDATE sb_account_tokens SET used_at = now()
                   WHERE token_hash = $1 AND purpose = 'set_password'
                     AND used_at IS NULL AND expires_at > now()
                   RETURNING user_id::text AS user_id""", _link_hash(raw))
            if not row:
                raise AccountError("This link is not valid or has expired. Ask an admin for a new one.")
            await conn.execute(
                """UPDATE users SET password_hash = $2, token_version = token_version + 1
                   WHERE user_id = $1::uuid AND disabled_at IS NULL""", row["user_id"], new_hash)
    return row["user_id"]


async def change_password(user_id: str, current: str, new_password: str) -> None:
    check_password_rules(new_password)
    pool = await get_pool()
    stored = await pool.fetchval("SELECT password_hash FROM users WHERE user_id = $1::uuid", user_id)
    if not await verify_password(current, stored):
        raise AccountError("Your current password is not right.", status=403)
    new_hash = await hash_password(new_password)
    await pool.execute(
        "UPDATE users SET password_hash = $2, token_version = token_version + 1 WHERE user_id = $1::uuid",
        user_id, new_hash)


# ------------------------------------------------------------------ people admin (A6, A7)

async def _actor_role(conn, tenant_id: str, actor_id: str) -> str:
    role = await conn.fetchval(
        """SELECT m.role FROM tenant_members m JOIN users u ON u.user_id = m.user_id
           WHERE m.tenant_id = $1::uuid AND m.user_id = $2::uuid
             AND m.status = 'active' AND u.disabled_at IS NULL""", tenant_id, actor_id)
    if role not in ("owner", "admin"):
        raise AccountError("Only company owners and admins can manage people.", status=403)
    return role


async def list_members(tenant_id: str, actor_id: str) -> list[dict]:
    pool = await get_pool()
    async with pool.acquire() as conn:
        await _actor_role(conn, tenant_id, actor_id)
        rows = await conn.fetch(
            """SELECT u.user_id::text AS user_id, u.email, u.full_name, m.role, m.access_role,
                      m.status, (u.disabled_at IS NOT NULL) AS disabled,
                      (u.password_hash IS NOT NULL) AS has_password, u.last_login_at, m.joined_at,
                      m.title_ids::text[] AS title_ids, m.dept_ids::text[] AS dept_ids,
                      m.group_ids::text[] AS group_ids
               FROM tenant_members m JOIN users u ON u.user_id = m.user_id
               WHERE m.tenant_id = $1::uuid ORDER BY lower(u.email)""", tenant_id)
    out = []
    for r in rows:
        d = dict(r)
        for k in ("last_login_at", "joined_at"):
            d[k] = d[k].isoformat() if d[k] else None
        out.append(d)
    return out


async def invite(tenant_id: str, actor_id: str, *, email: str, full_name: str = "",
                 role: str = "member", access_role: Optional[str] = None) -> dict:
    pool = await get_pool()
    async with pool.acquire() as conn:
        actor_role = await _actor_role(conn, tenant_id, actor_id)
    if role == "owner" and actor_role != "owner":
        raise AccountError("Only an owner can add another owner.", status=403)
    uid = await create_user(email=email, full_name=full_name, tenant_id=tenant_id,
                            role=role, access_role=access_role)
    raw = await create_set_password_link(uid, actor_id)
    await record_people_event(tenant_id, actor_id, uid, f"added as {role}")
    return {"user_id": uid, "set_password_url": set_password_url(raw),
            "expires_in_hours": LINK_TTL_HOURS}


async def _catalog_ids(conn, tenant_id: str, kind: str, ids) -> list[str]:
    """Only catalogue ids that belong to THIS tenant and kind survive (A7)."""
    if ids is None:
        return None  # type: ignore[return-value]
    want = []
    for i in ids:
        try:
            want.append(str(uuid.UUID(str(i))))
        except ValueError:
            raise AccountError("Unknown title, department or group.")
    if not want:
        return []
    rows = await conn.fetch(
        "SELECT role_id::text FROM tenant_role_catalog WHERE tenant_id = $1::uuid AND kind = $2 "
        "AND role_id = ANY($3::uuid[])", tenant_id, kind, want)
    if len(rows) != len(set(want)):
        raise AccountError("Unknown title, department or group.")
    return [r[0] for r in rows]


async def update_member(tenant_id: str, actor_id: str, user_id: str, *, role: Optional[str] = None,
                        access_role: Optional[str] = None, status: Optional[str] = None,
                        title_ids=None, dept_ids=None, group_ids=None) -> None:
    if str(user_id).lower() == str(actor_id).lower() and any(
            v is not None for v in (role, status, access_role, title_ids, dept_ids, group_ids)):
        # Titles, departments and groups grant access to restricted knowledge, so they are
        # rights too: another owner or admin assigns them.
        raise AccountError("You cannot change your own role, access, status, titles, departments "
                           "or groups. Ask another owner or admin.", status=403)
    if role is not None and role not in ("owner", "admin", "member"):
        raise AccountError("Role must be owner, admin or member.")
    if status is not None and status not in ("active", "deactivated"):
        raise AccountError("Status must be active or deactivated.")
    pool = await get_pool()
    async with pool.acquire() as conn:
        async with conn.transaction():
            # Lock this company's owner rows FIRST (fixed order, so concurrent changes queue
            # instead of deadlocking), then read the actor's role: both reads then see the
            # latest committed state, so two owners demoting each other at once cannot leave
            # the company without an owner, and a just-demoted actor cannot act on stale rights.
            owners = await conn.fetch(
                "SELECT user_id::text FROM tenant_members WHERE tenant_id = $1::uuid "
                "AND role = 'owner' AND status = 'active' ORDER BY user_id FOR UPDATE", tenant_id)
            actor_role = await _actor_role(conn, tenant_id, actor_id)
            target = await conn.fetchrow(
                "SELECT role, access_role, status FROM tenant_members "
                "WHERE tenant_id = $1::uuid AND user_id = $2::uuid FOR UPDATE", tenant_id, user_id)
            if not target:
                raise AccountError("That person is not in this company.", status=404)
            touches_owner = target["role"] == "owner" or role == "owner"
            if touches_owner and actor_role != "owner":
                raise AccountError("Only an owner can change an owner, or make someone an owner.",
                                   status=403)
            new_role = role if role is not None else target["role"]
            new_status = status if status is not None else target["status"]
            if target["role"] == "owner" and target["status"] == "active" and \
                    (new_role != "owner" or new_status != "active"):
                if len([o for o in owners if o[0] != str(user_id)]) == 0:
                    raise AccountError("A company needs at least one active owner.", status=409)
            if access_role is not None:
                requested = access_role
            elif new_role == "member" and target["role"] == "member":
                requested = target["access_role"]      # unchanged member keeps their access
            else:
                requested = None                       # role changed: access follows the new role
            new_access = _access_for(new_role, requested)
            t_ids = await _catalog_ids(conn, tenant_id, "title", title_ids)
            d_ids = await _catalog_ids(conn, tenant_id, "dept", dept_ids)
            g_ids = await _catalog_ids(conn, tenant_id, "group", group_ids)
            await conn.execute(
                """UPDATE tenant_members SET role = $3, access_role = $4, status = $5,
                          title_ids = COALESCE($6::uuid[], title_ids),
                          dept_ids  = COALESCE($7::uuid[], dept_ids),
                          group_ids = COALESCE($8::uuid[], group_ids)
                   WHERE tenant_id = $1::uuid AND user_id = $2::uuid""",
                tenant_id, user_id, new_role, new_access, new_status, t_ids, d_ids, g_ids)
            if new_status != target["status"] or new_role != target["role"]:
                await conn.execute("UPDATE users SET token_version = token_version + 1 "
                                   "WHERE user_id = $1::uuid", user_id)
            changes = []
            if new_role != target["role"]:
                changes.append(f"role {target['role']} → {new_role}")
            if new_access != target["access_role"]:
                changes.append(f"access {target['access_role']} → {new_access}")
            if new_status != target["status"]:
                changes.append(f"status {target['status']} → {new_status}")
            for label, ids in (("titles", t_ids), ("departments", d_ids), ("groups", g_ids)):
                if ids is not None:
                    names = await conn.fetch(
                        "SELECT label FROM tenant_role_catalog WHERE role_id = ANY($1::uuid[]) ORDER BY label",
                        ids)
                    changes.append(f"{label} set to " + (", ".join(r[0] for r in names) or "none"))
            if changes:
                await conn.execute(
                    "INSERT INTO sb_people_events (tenant_id, actor_id, target_id, change) "
                    "VALUES ($1::uuid, $2::uuid, $3::uuid, $4)", tenant_id, actor_id, user_id,
                    "; ".join(changes)[:300])


_RANK = {"member": 1, "admin": 2, "owner": 3}


async def reset_link(tenant_id: str, actor_id: str, user_id: str) -> dict:
    """A fresh set-password link for someone of LOWER rank in the caller's own company.
    Whoever holds the link can sign in as that person, so: admins reset members, owners reset
    admins and members, nobody resets an equal or a higher rank, and the install's operator is
    reset only from the command line (python -m accounts_cli reset-link)."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        actor_role = await _actor_role(conn, tenant_id, actor_id)
        target = await conn.fetchrow(
            """SELECT m.role, u.is_admin, (u.password_hash IS NOT NULL) AS has_password
               FROM tenant_members m JOIN users u ON u.user_id = m.user_id
               WHERE m.tenant_id = $1::uuid AND m.user_id = $2::uuid""", tenant_id, user_id)
    if target is None:
        raise AccountError("That person is not in this company.", status=404)
    if target["is_admin"]:
        raise AccountError("The install's operator resets their password from the command line.",
                           status=403)
    if _RANK[target["role"]] >= _RANK[actor_role]:
        raise AccountError("You can issue sign-in links only for people below your role.", status=403)
    if target["has_password"]:
        # Whoever holds a set-password link can become that person, so a link for an account
        # already in use would let an admin take it over (also by demoting someone first).
        raise AccountError("This person has already set a password. The install's operator can issue "
                           "a reset link from the command line (accounts_cli reset-link).", status=403)
    raw = await create_set_password_link(user_id, actor_id)
    await record_people_event(tenant_id, actor_id, user_id, "issued a new sign-in link")
    return {"set_password_url": set_password_url(raw), "expires_in_hours": LINK_TTL_HOURS}


_SLUG = re.compile(r"[^a-z0-9]+")


async def catalog_list(tenant_id: str, actor_id: str) -> list[dict]:
    pool = await get_pool()
    async with pool.acquire() as conn:
        await _actor_role(conn, tenant_id, actor_id)
        rows = await conn.fetch(
            "SELECT role_id::text AS role_id, kind, label, token FROM tenant_role_catalog "
            "WHERE tenant_id = $1::uuid ORDER BY kind, lower(label)", tenant_id)
    return [dict(r) for r in rows]


async def catalog_add(tenant_id: str, actor_id: str, kind: str, label: str) -> dict:
    if kind not in ("title", "dept", "group"):
        raise AccountError("Kind must be title, dept or group.")
    label = (label or "").strip()[:120]
    slug = _SLUG.sub("-", label.lower()).strip("-")
    if not slug:
        raise AccountError("Give it a name.")
    token = f"{kind}:{slug}"
    pool = await get_pool()
    async with pool.acquire() as conn:
        await _actor_role(conn, tenant_id, actor_id)
        row = await conn.fetchrow(
            """INSERT INTO tenant_role_catalog (tenant_id, kind, label, token)
               VALUES ($1::uuid, $2, $3, $4) ON CONFLICT (tenant_id, token) DO NOTHING
               RETURNING role_id::text AS role_id, kind, label, token""", tenant_id, kind, label, token)
    if not row:
        raise AccountError("That one already exists.", status=409)
    await record_people_event(tenant_id, actor_id, None, f"created {kind} \"{label}\"")
    return dict(row)
