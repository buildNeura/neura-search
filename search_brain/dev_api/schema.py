"""Developer-API tables (API keys, usage, OAuth clients, codes and refresh tokens), created
idempotently at startup."""
from __future__ import annotations

from loguru import logger

from database import get_pool

_DDL = """
CREATE TABLE IF NOT EXISTS sb_api_clients (
  client_id     TEXT PRIMARY KEY,
  tenant_id     UUID NOT NULL,
  user_id       UUID NOT NULL,
  name          TEXT NOT NULL DEFAULT '',
  secret_hash   TEXT NOT NULL,
  scopes        TEXT[] NOT NULL DEFAULT ARRAY['brain:read','brain:write'],
  status        TEXT NOT NULL DEFAULT 'active',
  created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  last_used_at  TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS sb_api_clients_tenant ON sb_api_clients(tenant_id);
CREATE INDEX IF NOT EXISTS sb_api_clients_user   ON sb_api_clients(user_id);

CREATE TABLE IF NOT EXISTS sb_api_usage (
  client_id     TEXT NOT NULL,
  tenant_id     UUID NOT NULL,
  period_year   INT  NOT NULL,
  period_month  INT  NOT NULL,
  request_count BIGINT NOT NULL DEFAULT 0,
  write_count   BIGINT NOT NULL DEFAULT 0,
  internal_count BIGINT NOT NULL DEFAULT 0,
  updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  PRIMARY KEY (client_id, period_year, period_month)
);
CREATE INDEX IF NOT EXISTS sb_api_usage_tenant ON sb_api_usage(tenant_id, period_year, period_month);
-- 2026-07-24 free-internal-brain: separate pool for scope:"internal" reads (paired quotas per plan).
ALTER TABLE sb_api_usage ADD COLUMN IF NOT EXISTS internal_count BIGINT NOT NULL DEFAULT 0;

-- Phase 5: OAuth 2.1 authorization-code + PKCE + RFC 7591 DCR (connector directories).
CREATE TABLE IF NOT EXISTS sb_oauth_clients (
  client_id     TEXT PRIMARY KEY,                    -- 'sbo_...' (DCR-registered)
  client_secret_hash TEXT,                           -- NULL for public clients (PKCE-only)
  client_name   TEXT NOT NULL DEFAULT '',
  redirect_uris TEXT[] NOT NULL,
  token_endpoint_auth_method TEXT NOT NULL DEFAULT 'none',
  scope         TEXT NOT NULL DEFAULT 'brain:read brain:write',
  status        TEXT NOT NULL DEFAULT 'active',
  created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS sb_oauth_codes (
  code_hash     TEXT PRIMARY KEY,                    -- sha256(pepper||code); single-use
  client_id     TEXT NOT NULL,
  redirect_uri  TEXT NOT NULL,
  code_challenge TEXT NOT NULL,                      -- PKCE S256
  user_id       UUID NOT NULL,
  tenant_id     UUID NOT NULL,
  scope         TEXT NOT NULL,
  expires_at    TIMESTAMPTZ NOT NULL
);

CREATE TABLE IF NOT EXISTS sb_oauth_refresh (
  token_hash    TEXT PRIMARY KEY,                    -- sha256(pepper||token); rotated on use
  client_id     TEXT NOT NULL,
  user_id       UUID NOT NULL,
  tenant_id     UUID NOT NULL,
  scope         TEXT NOT NULL,
  expires_at    TIMESTAMPTZ NOT NULL,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS sb_oauth_refresh_client ON sb_oauth_refresh(client_id, user_id);

-- Stamped the first time a real signed-in user approves this client on the consent page.
-- NULL therefore means "registered but nobody ever consented" — the only rows the DCR
-- garbage collector is allowed to remove, so an approved client is never swept away.
ALTER TABLE sb_oauth_clients ADD COLUMN IF NOT EXISTS last_authorized_at TIMESTAMPTZ;
CREATE INDEX IF NOT EXISTS sb_oauth_clients_unapproved
  ON sb_oauth_clients (created_at) WHERE last_authorized_at IS NULL;

-- One row per approval: everything a client holds for a user hangs off its grant, so revoking
-- the grant (by the user, by a password change / "sign out everywhere", or on a replayed code
-- or refresh token) ends the access token's use and every refresh token at once.
CREATE TABLE IF NOT EXISTS sb_oauth_grants (
  grant_id      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  client_id     TEXT NOT NULL,
  user_id       UUID NOT NULL,
  tenant_id     UUID NOT NULL,
  scope         TEXT NOT NULL,
  token_version INTEGER NOT NULL,          -- the user's token_version when they approved
  created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  last_used_at  TIMESTAMPTZ,
  revoked_at    TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS sb_oauth_grants_user ON sb_oauth_grants (user_id) WHERE revoked_at IS NULL;
ALTER TABLE sb_oauth_codes   ADD COLUMN IF NOT EXISTS token_version INTEGER;
ALTER TABLE sb_oauth_codes   ADD COLUMN IF NOT EXISTS used_at TIMESTAMPTZ;
ALTER TABLE sb_oauth_codes   ADD COLUMN IF NOT EXISTS grant_id UUID;
ALTER TABLE sb_oauth_refresh ADD COLUMN IF NOT EXISTS grant_id UUID;
ALTER TABLE sb_oauth_refresh ADD COLUMN IF NOT EXISTS used_at TIMESTAMPTZ;
"""

async def ensure_schema() -> None:
    """Developer-API limits come from the operator's settings (billing.limits), not tiers."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(_DDL)
    logger.info("dev_api schema ready")
