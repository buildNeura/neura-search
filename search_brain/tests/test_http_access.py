"""End-to-end HTTP tests of sign-in, people admin, OAuth and the MCP transport. Each tries to
break one item of docs/design/accounts-and-access.md. Needs TEST_POSTGRES_URL and TEST_REDIS_URL."""
from __future__ import annotations

import base64
import functools
import hashlib
import os
import secrets
from urllib.parse import parse_qs, urlsplit

import pytest

pytestmark = pytest.mark.skipif(
    not (os.environ.get("TEST_POSTGRES_URL") and os.environ.get("TEST_REDIS_URL")),
    reason="needs TEST_POSTGRES_URL and TEST_REDIS_URL (disposable services)")

from fastapi import FastAPI, Request  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import accounts  # noqa: E402
import database  # noqa: E402

STRONG = "correct horse battery staple"
SITE = "http://localhost:8000"
EVIL = "https://evil.example"


def _app() -> FastAPI:
    from routers import auth_session, billing as billing_router, dev_api, mcp, mcp_spy, oauth, people
    app = FastAPI()
    for r in (auth_session.router, people.router, oauth.router, oauth.well_known,
              billing_router.router, mcp.router, mcp_spy.router, dev_api.router):
        app.include_router(r)
    return app


async def _reset():
    import billing
    import clients.redis_client as rc
    from dev_api import schema as dev_schema
    database._pool = None
    rc._client = None
    billing._setting_cache.clear()
    accounts._mem_counts.clear()
    accounts._DUMMY_HASH = None
    await accounts.ensure_schema()
    await dev_schema.ensure_schema()
    pool = await database.get_pool()
    await pool.execute("CREATE TABLE IF NOT EXISTS sb_settings (key TEXT PRIMARY KEY, value JSONB NOT NULL "
                       "DEFAULT '{}', updated_at TIMESTAMPTZ DEFAULT now())")
    await pool.execute("CREATE TABLE IF NOT EXISTS sb_usage (tenant_id UUID, period_year INT, period_month INT, "
                       "total_tokens BIGINT DEFAULT 0, request_count BIGINT DEFAULT 0, media_minutes INT DEFAULT 0, "
                       "bytes_stored BIGINT DEFAULT 0, updated_at TIMESTAMPTZ DEFAULT now(), "
                       "PRIMARY KEY (tenant_id, period_year, period_month))")
    await pool.execute("TRUNCATE sb_account_tokens, tenant_role_catalog, tenant_members, users, tenants, "
                       "sb_oauth_clients, sb_oauth_codes, sb_oauth_refresh, sb_oauth_grants, sb_api_clients, "
                       "sb_api_usage, sb_settings, sb_ended_sessions, sb_people_events CASCADE")
    await rc.get_client().flushdb()
    tid = await accounts.create_company("Acme")
    owner = await accounts.create_user(email="owner@acme.test", full_name="Olive", tenant_id=tid,
                                       role="owner", password=STRONG, is_operator=True)
    member = await accounts.create_user(email="member@acme.test", full_name="Mo", tenant_id=tid,
                                        role="member", password=STRONG)
    return {"tenant": tid, "owner": owner, "member": member}


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setattr(accounts, "_SCRYPT_N", 2 ** 12)
    with TestClient(_app(), base_url="http://testserver") as client:
        ids = client.portal.call(_reset)
        client.ids = ids
        client.run = lambda fn, *a, **kw: client.portal.call(functools.partial(fn, *a, **kw))
        yield client
        if database._pool is not None:
            client.portal.call(database._pool.close)
        database._pool = None


def _login(c, email="owner@acme.test", password=STRONG, **headers):
    return c.post("/brain/auth/login", json={"email": email, "password": password}, headers=headers)


# ---------------------------------------------------------------- sign-in

def test_login_sets_only_a_safe_cookie(env):
    r = _login(env)
    assert r.status_code == 200 and r.json() == {"ok": True}
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie and "path=/brain" in cookie
    assert env.cookies.get("sb_session") not in r.text                      # never in the body
    me = env.get("/brain/me").json()
    assert me["email"] == "owner@acme.test" and me["can_manage_people"] and me["is_admin"]


def test_login_refuses_forms_and_foreign_origins(env):                        # A4
    r = env.post("/brain/auth/login", data={"email": "owner@acme.test", "password": STRONG})
    assert r.status_code in (415, 422)
    assert _login(env, Origin=EVIL).status_code == 403
    assert _login(env, Origin="null").status_code == 403
    assert _login(env, Origin=SITE).status_code == 200


def test_wrong_and_unknown_get_the_same_answer(env):                          # A3
    a = _login(env, password="not the password at all")
    b = _login(env, email="ghost@acme.test")
    assert a.status_code == b.status_code == 401 and a.json() == b.json()


def test_password_guessing_is_capped(env):                                    # A2
    codes = [_login(env, password=f"guess number {i:04d}").status_code for i in range(12)]
    assert codes[:10] == [401] * 10 and codes[10:] == [429, 429]
    assert _login(env).status_code == 429                                     # even the right one, for now


def test_sign_out_everywhere_kills_the_session(env):                          # A5
    _login(env)
    stolen = env.cookies.get("sb_session")
    assert env.post("/brain/auth/logout-all", json={}).status_code == 200
    r = env.get("/brain/me", headers={"Authorization": f"Bearer {stolen}"})
    assert r.json() == {"anonymous": True}


def test_no_query_string_tokens(env):                                         # A12
    _login(env)
    token = env.cookies.get("sb_session")
    env.cookies.clear()
    assert env.get(f"/brain/me?token={token}").json() == {"anonymous": True}


def test_set_password_page_cannot_be_framed(env):
    r = env.get("/brain/auth/set-password")
    assert "frame-ancestors 'none'" in r.headers["content-security-policy"]
    assert r.headers["cache-control"] == "no-store"


# ---------------------------------------------------------------- people

def test_member_cannot_manage_people(env):                                    # A6
    _login(env, email="member@acme.test")
    assert env.get("/brain/people").status_code == 403
    assert env.post("/brain/people", json={"email": "x@acme.test"}).status_code == 403
    r = env.patch(f"/brain/people/{env.ids['member']}", json={"role": "admin"})
    assert r.status_code == 403


def test_invite_and_set_password_round_trip(env):                             # A8
    _login(env)
    r = env.post("/brain/people", json={"email": "new@acme.test", "full_name": "Nia"})
    assert r.status_code == 200
    link = r.json()["set_password_url"]
    assert link.startswith(SITE + "/brain/auth/set-password#t=")
    raw = link.split("#t=", 1)[1]
    env.cookies.clear()
    r = env.post("/brain/auth/set-password", json={"token": raw, "password": STRONG})
    assert r.status_code == 200 and env.get("/brain/me").json()["email"] == "new@acme.test"
    assert env.post("/brain/auth/set-password", json={"token": raw, "password": STRONG}).status_code == 400


def test_people_writes_refuse_foreign_origins(env):                           # A4
    _login(env)
    r = env.post("/brain/people", json={"email": "x@acme.test"}, headers={"Origin": EVIL})
    assert r.status_code == 403


def test_operator_settings_refuse_foreign_origins(env):                      # admin writes
    _login(env)                                                            # the operator
    assert env.post("/brain/admin/growth", json={"enabled": False},
                    headers={"Origin": EVIL}).status_code == 403
    assert env.get("/brain/admin/growth", headers={"Origin": EVIL}).status_code == 200   # reads stay
    assert env.post("/brain/admin/growth", json={"enabled": False},
                    headers={"Origin": SITE}).status_code == 200


# ---------------------------------------------------------------- OAuth + MCP

def _pkce():
    verifier = secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    return verifier, challenge


def _register(c, **extra):
    body = {"redirect_uris": ["https://client.example/cb"], "client_name": "<img src=x onerror=alert(1)>",
            "token_endpoint_auth_method": "none", **extra}
    r = c.post("/brain/oauth/register", json=body)
    assert r.status_code == 201, r.text
    return r.json()


def _authorize(c, client, challenge, scope="brain:read brain:write"):
    r = c.post("/brain/oauth/authorize/decision", json={
        "client_id": client["client_id"], "redirect_uri": "https://client.example/cb",
        "code_challenge": challenge, "scope": scope, "state": "s1", "approve": True})
    assert r.status_code == 200, r.text
    q = parse_qs(urlsplit(r.json()["redirect"]).query)
    assert q["state"] == ["s1"] and q["iss"] == [SITE + "/brain"]
    return q["code"][0]


def _exchange(c, client, code, verifier, **extra):
    return c.post("/brain/oauth/token", data={"grant_type": "authorization_code", "code": code,
                                              "redirect_uri": "https://client.example/cb",
                                              "client_id": client["client_id"], "code_verifier": verifier, **extra})


def _rpc(c, token, method, params=None, msg_id=1, path="/brain/mcp"):
    return c.post(path, json={"jsonrpc": "2.0", "id": msg_id, "method": method, "params": params or {}},
                  headers={"Authorization": f"Bearer {token}"})


def test_consent_page_is_safe(env):                                           # A13 + clickjacking
    client = _register(env)
    _, challenge = _pkce()
    r = env.get("/brain/oauth/authorize", params={
        "client_id": client["client_id"], "redirect_uri": "https://client.example/cb",
        "response_type": "code", "code_challenge": challenge, "code_challenge_method": "S256"})
    assert r.headers["x-frame-options"] == "DENY"
    assert "frame-ancestors 'none'" in r.headers["content-security-policy"]
    assert "<img src=x" not in r.text and "\\u003cimg" in r.text               # name is inert data
    bad = env.get("/brain/oauth/authorize", params={
        "client_id": client["client_id"], "redirect_uri": "https://evil.example/cb",
        "response_type": "code", "code_challenge": challenge})
    assert "did not register" in bad.text                                     # error page, no redirect


def test_full_flow_and_every_replay_fails(env):                               # A13, A14
    _login(env)
    client = _register(env)
    verifier, challenge = _pkce()
    code = _authorize(env, client, challenge)
    assert _exchange(env, client, code, "x" * 50).json()["error"] == "invalid_grant"   # wrong verifier burns it
    assert _exchange(env, client, code, verifier).json()["error"] == "invalid_grant"   # ...for good
    code = _authorize(env, client, challenge)
    r = _exchange(env, client, code, verifier)
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    tok = r.json()
    # the token works on both MCP servers
    assert _rpc(env, tok["access_token"], "tools/list").json()["result"]["tools"]
    assert _rpc(env, tok["access_token"], "tools/list", path="/brain/spy/mcp").json()["result"]["tools"]
    # refresh rotates; scope can narrow but never widen, and a refused widen does not spend the token
    r1 = env.post("/brain/oauth/token", data={"grant_type": "refresh_token", "client_id": client["client_id"],
                                              "refresh_token": tok["refresh_token"], "scope": "brain:read"})
    assert r1.status_code == 200 and r1.json()["scope"] == "brain:read"
    wider = env.post("/brain/oauth/token", data={"grant_type": "refresh_token", "client_id": client["client_id"],
                                                 "refresh_token": r1.json()["refresh_token"],
                                                 "scope": "brain:read brain:write"})
    assert wider.json()["error"] == "invalid_scope"
    r2 = env.post("/brain/oauth/token", data={"grant_type": "refresh_token", "client_id": client["client_id"],
                                              "refresh_token": r1.json()["refresh_token"]})
    assert r2.status_code == 200
    # replaying a rotated-out refresh token revokes the whole grant: every token from it dies
    again = env.post("/brain/oauth/token", data={"grant_type": "refresh_token", "client_id": client["client_id"],
                                                 "refresh_token": tok["refresh_token"]})
    assert again.json()["error"] == "invalid_grant"
    assert _rpc(env, r2.json()["access_token"], "tools/list").status_code == 401
    latest = env.post("/brain/oauth/token", data={"grant_type": "refresh_token", "client_id": client["client_id"],
                                                  "refresh_token": r2.json()["refresh_token"]})
    assert latest.json()["error"] == "invalid_grant"
    # and replaying the code itself would have done the same
    assert _exchange(env, client, code, verifier).json()["error"] == "invalid_grant"


def test_confidential_client_must_prove_its_secret_on_refresh(env):          # old gap: refresh without secret
    _login(env)
    client = _register(env, token_endpoint_auth_method="client_secret_post")
    verifier, challenge = _pkce()
    code = _authorize(env, client, challenge)
    assert _exchange(env, client, code, verifier).json()["error"] == "invalid_client"   # no secret
    code = _authorize(env, client, challenge)
    tok = _exchange(env, client, code, verifier, client_secret=client["client_secret"]).json()
    r = env.post("/brain/oauth/token", data={"grant_type": "refresh_token", "client_id": client["client_id"],
                                             "refresh_token": tok["refresh_token"]})
    assert r.status_code == 401 and r.json()["error"] == "invalid_client"
    basic = base64.b64encode(f"{client['client_id']}:{client['client_secret']}".encode()).decode()
    r = env.post("/brain/oauth/token", data={"grant_type": "refresh_token", "refresh_token": tok["refresh_token"]},
                 headers={"Authorization": f"Basic {basic}"})
    assert r.status_code == 200


def test_registration_rejects_unsafe_redirects(env):
    for uri in ("http://client.example/cb", "https://client.example/cb#frag", "https://u:p@client.example/cb",
                "javascript:alert(1)", "https:///nohost"):
        r = env.post("/brain/oauth/register", json={"redirect_uris": [uri]})
        assert r.status_code == 400, uri
    assert env.post("/brain/oauth/register", json={"redirect_uris": ["http://127.0.0.1:5173/cb"]}).status_code == 201


def test_tokens_die_with_the_user_and_the_client(env):                        # A15
    _login(env, email="member@acme.test")
    client = _register(env)
    verifier, challenge = _pkce()
    tok = _exchange(env, client, _authorize(env, client, challenge), verifier).json()["access_token"]
    call = {"name": "usage", "arguments": {}}
    assert _rpc(env, tok, "tools/call", call).json()["result"]["isError"] is False
    env.run(accounts.update_member, env.ids["tenant"], env.ids["owner"], env.ids["member"], status="deactivated")
    assert _rpc(env, tok, "tools/call", call).status_code == 401                # deactivated → refused
    env.run(accounts.update_member, env.ids["tenant"], env.ids["owner"], env.ids["member"], status="active")
    assert _rpc(env, tok, "tools/call", call).status_code == 401                # and the grant stays dead
    # a fresh approval works (the status change ended the member's session too); revoking the client kills it
    env.cookies.clear()
    _login(env, email="member@acme.test")
    tok2 = _exchange(env, client, _authorize(env, client, challenge), verifier).json()["access_token"]
    assert _rpc(env, tok2, "tools/list").status_code == 200

    async def revoke():
        await (await database.get_pool()).execute("UPDATE sb_oauth_clients SET status = 'revoked'")
    env.run(revoke)
    assert _rpc(env, tok2, "tools/list").status_code == 401


def test_foreign_and_forged_tokens_are_refused(env):                          # A1, A14
    from jose import jwt
    from config import get_settings
    s = get_settings()
    # A real, active, approved client: so the ONLY thing that can stop these tokens is the
    # property under test (audience, signature, key purpose), not an unknown-client check.
    _login(env)
    client = _register(env)
    verifier, challenge = _pkce()
    good = _exchange(env, client, _authorize(env, client, challenge), verifier).json()["access_token"]
    assert _rpc(env, good, "tools/list").status_code == 200
    claims = {"iss": SITE + "/brain", "sub": client["client_id"], "tenant": env.ids["tenant"],
              "act": env.ids["owner"], "scope": "brain:admin", "exp": 9999999999}
    other_aud = jwt.encode({**claims, "aud": "https://elsewhere.example/mcp"}, s.derive_key("api-token"), "HS256")
    forged = jwt.encode({**claims, "aud": SITE + "/brain/mcp"}, "guessed", "HS256")
    session_key = jwt.encode({**claims, "aud": SITE + "/brain/mcp"}, s.derive_key("session"), "HS256")
    for t in (other_aud, forged, session_key):
        assert _rpc(env, t, "tools/list").status_code == 401


def test_mcp_transport_rules(env):
    r = env.post("/brain/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert r.status_code == 401
    www = r.headers["www-authenticate"]
    assert 'resource_metadata="http://localhost:8000/.well-known/oauth-protected-resource/brain/mcp"' in www
    r = env.post("/brain/mcp", json={}, headers={"Host": "evil.example"})
    assert "evil.example" not in r.headers["www-authenticate"]                 # Host header cannot steer discovery
    _login(env)
    client = _register(env)
    verifier, challenge = _pkce()
    tok = _exchange(env, client, _authorize(env, client, challenge), verifier).json()["access_token"]
    h = {"Authorization": f"Bearer {tok}"}
    assert env.post("/brain/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
                    headers={**h, "MCP-Protocol-Version": "latest"}).status_code == 400
    assert env.post("/brain/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
                    headers={**h, "MCP-Protocol-Version": "2031-01-01"}).json()["result"] == {}
    assert env.post("/brain/mcp", json=[{"jsonrpc": "2.0", "id": 1, "method": "ping"}],
                    headers=h).json()["error"]["code"] == -32600
    assert env.post("/brain/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                    headers=h).status_code == 202
    assert _rpc(env, tok, "nope").json()["error"]["code"] == -32601
    assert _rpc(env, tok, "tools/call", {"name": "nope"}).json()["error"]["code"] == -32602
    init = _rpc(env, tok, "initialize", {"protocolVersion": "2025-06-18"}).json()["result"]
    assert init["protocolVersion"] == "2025-06-18" and init["serverInfo"]["name"] == "neura-search-brain"


def test_metadata_documents_name_this_install(env):
    asm = env.get("/.well-known/oauth-authorization-server/brain").json()
    assert asm["issuer"] == SITE + "/brain" and asm["code_challenge_methods_supported"] == ["S256"]
    assert env.get("/.well-known/oauth-protected-resource/brain/mcp").json()["resource"] == SITE + "/brain/mcp"
    assert env.get("/.well-known/oauth-protected-resource/brain/spy/mcp").json()["resource"] == SITE + "/brain/spy/mcp"


# ---------------------------------------------------------------- independent review findings
# Each test below reproduces one finding from the adversarial review and proves it is closed.

def _app_grant(env, email="owner@acme.test", scope="brain:read brain:write"):
    _login(env, email=email)
    client = _register(env)
    verifier, challenge = _pkce()
    tok = _exchange(env, client, _authorize(env, client, challenge, scope=scope), verifier).json()
    return client, tok


def test_password_change_and_sign_out_everywhere_disconnect_apps(env):       # finding 1
    client, tok = _app_grant(env)
    assert _rpc(env, tok["access_token"], "tools/list").status_code == 200
    r = env.post("/brain/auth/password", json={"current_password": STRONG, "new_password": STRONG + " 2"})
    assert r.status_code == 200
    assert _rpc(env, tok["access_token"], "tools/list").status_code == 401
    again = env.post("/brain/oauth/token", data={"grant_type": "refresh_token", "client_id": client["client_id"],
                                                 "refresh_token": tok["refresh_token"]})
    assert again.json()["error"] == "invalid_grant"
    env.cookies.clear()
    _login(env, password=STRONG + " 2")
    client2 = _register(env)
    verifier, challenge = _pkce()
    tok2 = _exchange(env, client2, _authorize(env, client2, challenge), verifier).json()
    assert env.post("/brain/auth/logout-all", json={}).status_code == 200
    assert _rpc(env, tok2["access_token"], "tools/list").status_code == 401


def test_a_user_can_list_and_revoke_their_connected_apps(env):                # finding 1
    client, tok = _app_grant(env)
    conns = env.get("/brain/auth/connections").json()
    assert len(conns["apps"]) == 1 and conns["apps"][0]["scope"] == "brain:read brain:write"
    gid = conns["apps"][0]["grant_id"]
    env.cookies.clear()
    _login(env, email="member@acme.test")                                     # someone else cannot revoke it
    assert env.post("/brain/auth/connections/revoke", json={"grant_id": gid}).status_code == 404
    env.cookies.clear()
    _login(env)
    assert env.post("/brain/auth/connections/revoke", json={"grant_id": gid}).status_code == 200
    assert _rpc(env, tok["access_token"], "tools/list").status_code == 401
    assert env.get("/brain/auth/connections").json()["apps"] == []


def test_a_replayed_code_revokes_what_it_issued(env):                         # finding 1 (RFC 6749 §4.1.2)
    _login(env)
    client = _register(env)
    verifier, challenge = _pkce()
    code = _authorize(env, client, challenge)
    tok = _exchange(env, client, code, verifier).json()
    assert _exchange(env, client, code, verifier).json()["error"] == "invalid_grant"
    assert _rpc(env, tok["access_token"], "tools/list").status_code == 401


def test_client_side_revocation_endpoint(env):                                # RFC 7009
    client, tok = _app_grant(env)
    r = env.post("/brain/oauth/revoke", data={"token": tok["refresh_token"], "client_id": client["client_id"]})
    assert r.status_code == 200
    assert _rpc(env, tok["access_token"], "tools/list").status_code == 401


def test_view_only_members_never_hold_write(env):                             # finding 3
    env.run(accounts.update_member, env.ids["tenant"], env.ids["owner"], env.ids["member"], access_role="viewer")
    client, tok = _app_grant(env, email="member@acme.test")
    assert tok["scope"] == "brain:read"                                        # consent capped
    key = env.post("/brain/api/keys", json={"name": "k", "scopes": ["brain:read", "brain:write"],
                                            "password": STRONG}).json()
    assert key["scopes"] == ["brain:read"]                                     # key capped
    assert env.post("/brain/api/keys", json={"name": "k2", "scopes": ["brain:write"],
                                             "password": STRONG}).status_code == 403
    res = _rpc(env, tok["access_token"], "tools/call", {"name": "link_nodes", "arguments": {}}).json()["result"]
    assert res["isError"] and "brain:write" in res["content"][0]["text"]


def test_a_downgrade_takes_write_away_from_existing_tokens(env):              # finding 3
    client, tok = _app_grant(env, email="member@acme.test")
    assert tok["scope"] == "brain:read brain:write"
    env.run(accounts.update_member, env.ids["tenant"], env.ids["owner"], env.ids["member"], access_role="viewer")
    # the token still reads, but every call re-checks the member's access, so write is gone
    assert _rpc(env, tok["access_token"], "tools/list").status_code == 200
    res = _rpc(env, tok["access_token"], "tools/call", {"name": "link_nodes", "arguments": {}}).json()["result"]
    assert res["isError"] and "brain:write" in res["content"][0]["text"]


def test_view_only_members_cannot_write_through_the_web():                   # finding 3
    import ast
    import pathlib
    must = {("ingest.py", "/ingest"), ("ingest.py", "/ingest/file"), ("tickets.py", "/ingest/tickets"),
            ("nodes.py", "/nodes"), ("nodes.py", "/nodes/{qa_id}"), ("nodes.py", "/nodes/{qa_id}/visibility"),
            ("nodes.py", "/nodes/{qa_id}/regenerate"), ("posts.py", "/posts"), ("posts.py", "/nodes/{qa_id}/comments"),
            ("forum.py", "/forum/threads"), ("forum.py", "/forum/threads/{qa_id}/answers"),
            ("forum.py", "/forum/categories"), ("forum.py", "/forum/threads/{qa_id}/accept"),
            ("skills.py", "/skills/compile"), ("embed.py", "/publish"), ("embed.py", "/keys"),
            ("connectors.py", "/connectors/{connector_id}/status"), ("analyze.py", "/analyze/recover_dates")}
    found = set()
    for fname, path in must:
        tree = ast.parse(pathlib.Path("routers", fname).read_text())
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.AsyncFunctionDef, ast.FunctionDef)):
                for d in fn.decorator_list:
                    if isinstance(d, ast.Call) and d.args and isinstance(d.args[0], ast.Constant) \
                       and d.args[0].value == path and getattr(d.func, "attr", "") in ("post", "delete", "patch", "put"):
                        deps = {getattr(a.args[0], "id", "") for a in ast.walk(fn.args)
                                if isinstance(a, ast.Call) and getattr(a.func, "id", "") == "Depends" and a.args}
                        assert "require_editor" in deps, (fname, path, deps)
                        found.add((fname, path))
    assert found == must


def test_require_editor_refuses_view_only(env):                               # finding 3
    from fastapi import Depends
    from auth import require_editor
    env.app.post("/brain/_editor_probe")(lambda p=Depends(require_editor): {"ok": True})
    _login(env, email="member@acme.test")
    assert env.post("/brain/_editor_probe").status_code == 200
    env.run(accounts.update_member, env.ids["tenant"], env.ids["owner"], env.ids["member"], access_role="viewer")
    env.cookies.clear()
    _login(env, email="member@acme.test")
    assert env.post("/brain/_editor_probe").status_code == 403


def test_tool_errors_never_log_their_arguments():                            # finding 5
    from loguru import logger
    import mcp_transport
    from dev_api import oauth as toks

    async def boom(name, args, principal, request):
        raise RuntimeError("leak " + args.get("api_key", ""))

    server = mcp_transport.McpServer("t", "1", "", [], boom)
    app = FastAPI()

    @app.post("/m")
    async def m(request: Request):
        return await mcp_transport.serve(server, request)

    seen = []
    hid = logger.add(lambda msg: seen.append(str(msg)), level="DEBUG")
    original = toks.dev_principal

    async def fake(request):
        return toks.TokenPrincipal("sbk_x", "t", "u", {"brain:read"})
    toks.dev_principal = fake
    try:
        r = TestClient(app).post("/m", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                             "params": {"name": "x", "arguments": {"api_key": "sk-SECRET-123"}}})
    finally:
        toks.dev_principal = original
        logger.remove(hid)
    assert r.json().get("error", {}).get("code") == -32603, r.text
    assert "SECRET" not in r.text
    assert seen and not any("SECRET" in s for s in seen)


def test_consent_page_names_where_the_code_goes(env):                        # finding 6
    client = _register(env)
    _, challenge = _pkce()
    r = env.get("/brain/oauth/authorize", params={
        "client_id": client["client_id"], "redirect_uri": "https://client.example/cb",
        "response_type": "code", "code_challenge": challenge, "code_challenge_method": "S256"})
    assert '"destination": "client.example"' in r.text and "has not been checked" in r.text


def test_forwarded_for_on_several_lines_uses_the_last(monkeypatch):           # finding 7
    import netutil
    from starlette.requests import Request
    monkeypatch.setattr(netutil.settings, "trusted_proxy_header", "x-forwarded-for")
    scope = {"type": "http", "headers": [(b"x-forwarded-for", b"6.6.6.6"), (b"x-forwarded-for", b"198.51.100.7")],
             "client": ("10.0.0.2", 1234)}
    assert netutil.client_ip(Request(scope)) == "198.51.100.7"


def test_one_caller_cannot_close_registration_for_everyone(env, monkeypatch):  # finding 8
    import routers.oauth as ro
    statuses = [env.post("/brain/oauth/register", json={"redirect_uris": ["https://a.example/cb"]}).status_code
                for _ in range(ro.REGISTRATIONS_PER_ADDRESS_PER_HOUR + 1)]
    assert statuses[-1] == 429
    monkeypatch.setattr(ro, "client_ip", lambda request: "198.51.100.200")     # a different caller
    assert env.post("/brain/oauth/register", json={"redirect_uris": ["https://b.example/cb"]}).status_code == 201


def test_bad_origin_port_is_refused_not_a_crash(env):                         # finding 12
    assert _login(env, Origin="https://evil.example:99999").status_code == 403


def test_a_client_gets_only_what_it_registered(env):                         # finding 13
    r = env.post("/brain/oauth/register", json={"redirect_uris": ["https://c.example/cb"], "scope": "brain:admin"})
    assert r.status_code == 400
    _login(env)
    w = _register(env, scope="brain:write")
    _, challenge = _pkce()
    r = env.post("/brain/oauth/authorize/decision", json={
        "client_id": w["client_id"], "redirect_uri": "https://client.example/cb",
        "code_challenge": challenge, "scope": "brain:read", "state": "", "approve": True})
    assert r.status_code == 400                                               # no silent read fallback


def test_logout_ends_the_session_everywhere(env):                             # review: logout
    _login(env)
    copied = env.cookies.get("sb_session")
    assert env.post("/brain/auth/logout").status_code == 200
    env.cookies.clear()
    assert env.get("/brain/me", headers={"Authorization": f"Bearer {copied}"}).json() == {"anonymous": True}


def test_weak_but_long_secrets_are_refused():                                # review: startup
    from config import Settings, startup_problems
    db_pw = secrets.token_urlsafe(18)
    base = dict(public_url="https://search.example.com", minio_access_key="search",
                minio_secret_key=secrets.token_urlsafe(18), postgres_url="postgresql://search:" + db_pw + "@db/search")
    good = startup_problems(Settings(jwt_secret_key=secrets.token_urlsafe(48), **base))
    assert good == []
    for weak in ("a" * 32, "passwordpassword" * 2, "minioadmin1234567890123456789012"):
        assert startup_problems(Settings(jwt_secret_key=weak, **base))
    assert startup_problems(Settings(jwt_secret_key=secrets.token_urlsafe(48),
                                     **{**base, "public_url": "https://search.example.com/?x=1"}))


# ---------------------------------------------------------------- second review pass

def test_a_session_alone_cannot_mint_an_api_key(env):                        # r2 finding 1
    _login(env)
    assert env.post("/brain/api/keys", json={"name": "k"}).status_code == 403
    assert env.post("/brain/api/keys", json={"name": "k", "password": "not my password at all"}).status_code == 403
    key = env.post("/brain/api/keys", json={"name": "k", "password": STRONG}).json()
    tok = env.post("/brain/oauth/token", data={"grant_type": "client_credentials", "client_id": key["client_id"],
                                               "client_secret": key["client_secret"]}).json()
    assert _rpc(env, tok["access_token"], "tools/list").status_code == 200
    assert env.post("/brain/auth/logout-all", json={}).status_code == 200      # "I may be compromised"
    assert _rpc(env, tok["access_token"], "tools/list").status_code == 401
    again = env.post("/brain/oauth/token", data={"grant_type": "client_credentials", "client_id": key["client_id"],
                                                 "client_secret": key["client_secret"]})
    assert again.status_code == 401


def test_sign_in_links_only_for_people_without_a_password(env):              # r2 finding 2
    _login(env)
    # the member has a password: no link, even after an owner demotes/promotes them
    r = env.post(f"/brain/people/{env.ids['member']}/reset-link")
    assert r.status_code == 403 and "command line" in r.json()["detail"]
    inv = env.post("/brain/people", json={"email": "fresh@acme.test"}).json()
    assert env.post(f"/brain/people/{inv['user_id']}/reset-link").status_code == 200


def test_ipv4_written_as_ipv6_keeps_its_own_bucket():                       # r2 finding 3
    assert accounts.ip_bucket("::ffff:203.0.113.9") == "203.0.113.9"
    assert accounts.ip_bucket("::ffff:198.51.100.1") != accounts.ip_bucket("::ffff:203.0.113.9")
    assert accounts.ip_bucket("2001:db8:1:2::5") == "2001:db8:1:2::/64"
    assert accounts.ip_bucket("2001:db8:1:2::5", v6_prefix=48) == "2001:db8:1::/48"


def test_registration_counts_ipv6_per_48(env, monkeypatch):                  # r2 finding 4
    import routers.oauth as ro
    addresses = iter(f"2001:db8:7:{i:x}::1" for i in range(100))
    monkeypatch.setattr(ro, "client_ip", lambda request: next(addresses))   # one site rotating /64s
    codes = [env.post("/brain/oauth/register", json={"redirect_uris": ["https://a.example/cb"]}).status_code
             for _ in range(ro.REGISTRATIONS_PER_ADDRESS_PER_HOUR + 1)]
    assert codes[-1] == 429
    monkeypatch.setattr(ro, "client_ip", lambda request: "2001:db8:9::1")  # a different site
    assert env.post("/brain/oauth/register", json={"redirect_uris": ["https://b.example/cb"]}).status_code == 201


def test_a_known_browser_is_not_locked_out_by_strangers(env):                # r2 finding 5
    assert _login(env).status_code == 200                                     # this browser is now known
    device = env.cookies.get("sb_device")
    env.cookies.clear()                                                       # a stranger (same address, even)
    for i in range(accounts.LOGIN_PER_EMAIL_15MIN + 5):                       # enough to trip every counter
        _login(env, password=f"guess {i:04d} xx")
    assert _login(env).status_code == 429                                     # unknown browsers are locked out
    env.cookies.set("sb_device", device, path="/brain/auth")
    assert _login(env).status_code == 200                                     # the owner's own browser still gets in
    env.cookies.clear()
    env.cookies.set("sb_device", accounts.issue_device("member@acme.test"), path="/brain/auth")
    assert _login(env).status_code == 429                                     # a cookie for another email does not help


def test_a_replayed_code_from_another_client_revokes_nothing(env):           # r2 finding 7
    _login(env)
    client = _register(env)
    verifier, challenge = _pkce()
    code = _authorize(env, client, challenge)
    tok = _exchange(env, client, code, verifier).json()
    intruder = _register(env)
    assert _exchange(env, intruder, code, verifier).json()["error"] == "invalid_grant"
    assert _rpc(env, tok["access_token"], "tools/list").status_code == 200   # the real grant survives


def test_concurrent_code_redemption_revokes_the_winner(env):                  # r2 finding 7
    import concurrent.futures
    _login(env)
    client = _register(env)
    verifier, challenge = _pkce()
    code = _authorize(env, client, challenge)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: _exchange(env, client, code, verifier).json(), range(2)))
    winners = [r for r in results if "access_token" in r]
    assert len(winners) == 1
    assert _rpc(env, winners[0]["access_token"], "tools/list").status_code == 401


def test_people_changes_are_visible_to_every_admin(env):                      # r2 finding 8
    _login(env)
    inv = env.post("/brain/people", json={"email": "alt@acme.test", "role": "admin"}).json()
    board = env.post("/brain/people/catalog", json={"kind": "group", "label": "Board"}).json()
    env.patch(f"/brain/people/{inv['user_id']}", json={"group_ids": [board["role_id"]]})
    events = env.get("/brain/people/events").json()["events"]
    text = " | ".join(e["change"] for e in events)
    assert "added as admin" in text and "groups set to Board" in text and 'created group "Board"' in text
    assert all(e["actor"] == "owner@acme.test" for e in events)


def test_consent_shows_the_real_host_of_a_lookalike(env):                     # r2 finding 9
    r = env.post("/brain/oauth/register", json={"redirect_uris": ["https://аpple.com/cb"]}).json()
    _, challenge = _pkce()
    page = env.get("/brain/oauth/authorize", params={
        "client_id": r["client_id"], "redirect_uri": "https://аpple.com/cb",
        "response_type": "code", "code_challenge": challenge, "code_challenge_method": "S256"})
    assert "xn--pple-43d.com" in page.text


def test_connections_list_drops_apps_a_password_change_ended(env):           # r2 finding 11
    _app_grant(env)
    assert len(env.get("/brain/auth/connections").json()["apps"]) == 1
    env.post("/brain/auth/password", json={"current_password": STRONG, "new_password": STRONG + " 2"})
    assert env.get("/brain/auth/connections").json()["apps"] == []
