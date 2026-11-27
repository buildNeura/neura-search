"""Accounts and sign-in: each test tries to break one item of the threat model in
docs/design/accounts-and-access.md (A1-A12). Needs TEST_POSTGRES_URL (a disposable database)."""
from __future__ import annotations

import asyncio
import os
import uuid

import pytest

pytestmark = pytest.mark.skipif(not os.environ.get("TEST_POSTGRES_URL"),
                                reason="needs TEST_POSTGRES_URL (disposable Postgres)")

import accounts  # noqa: E402
import database  # noqa: E402
from identity import load_viewer  # noqa: E402

STRONG = "correct horse battery staple"


@pytest.fixture(autouse=True)
def fast_hashing(monkeypatch):
    # Real cost is N=2^17; tests use a smaller N so the suite stays quick. One test below checks
    # the production parameters are what new hashes actually use.
    monkeypatch.setattr(accounts, "_SCRYPT_N", 2 ** 12)
    accounts._DUMMY_HASH = None
    accounts._mem_counts.clear()


@pytest.fixture
def run():
    """Run a coroutine on a fresh loop with fresh pools and empty account tables."""
    def _run(coro_fn):
        async def wrapper():
            database._pool = None
            database._knowledge_pool = None
            try:
                await accounts.ensure_schema()
                pool = await database.get_pool()
                await pool.execute("CREATE TABLE IF NOT EXISTS sb_settings (key TEXT PRIMARY KEY, "
                                   "value JSONB NOT NULL DEFAULT '{}', updated_at TIMESTAMPTZ DEFAULT now())")
                await pool.execute("TRUNCATE sb_account_tokens, tenant_role_catalog, tenant_members, "
                                   "users, tenants CASCADE")
                await pool.execute("DELETE FROM sb_settings WHERE key = 'signup'")
                import billing
                billing._setting_cache.clear()
                return await coro_fn()
            finally:
                if database._pool is not None:
                    await database._pool.close()
                database._pool = None
        return asyncio.run(wrapper())
    return _run


async def _company_with_owner(email="owner@acme.test"):
    tid = await accounts.create_company("Acme")
    uid = await accounts.create_user(email=email, full_name="Olive Owner", tenant_id=tid,
                                     role="owner", password=STRONG, is_operator=True)
    return tid, uid


def test_production_hash_parameters(monkeypatch):
    monkeypatch.undo()                              # drop the fast-hashing patch for this test
    assert (accounts._SCRYPT_N, accounts._SCRYPT_R, accounts._SCRYPT_P) == (2 ** 17, 8, 1)
    assert accounts._hash_sync(STRONG).split("$")[1:4] == ["131072", "8", "1"]


def test_password_rules_and_roundtrip(run):
    async def body():
        with pytest.raises(accounts.AccountError):
            await accounts.hash_password("short")
        with pytest.raises(accounts.AccountError):
            await accounts.hash_password("x" * (accounts.PASSWORD_MAX + 1))
        h = await accounts.hash_password(STRONG)
        assert h.startswith("scrypt$") and STRONG not in h
        assert await accounts.verify_password(STRONG, h)
        assert not await accounts.verify_password(STRONG + "!", h)
        assert not await accounts.verify_password(STRONG, None)          # dummy path, no crash
        assert not await accounts.verify_password(STRONG, "garbage$x")
    run(body)


def test_sign_in_same_answer_for_unknown_wrong_and_disabled(run):   # A3
    async def body():
        tid, uid = await _company_with_owner()
        assert await accounts.authenticate("owner@acme.test", STRONG)
        assert await accounts.authenticate("OWNER@ACME.TEST ", STRONG)  # case/space-insensitive
        assert await accounts.authenticate("owner@acme.test", "wrong password here") is None
        assert await accounts.authenticate("nobody@acme.test", STRONG) is None
        pool = await database.get_pool()
        await pool.execute("UPDATE users SET disabled_at = now() WHERE user_id = $1::uuid", uid)
        assert await accounts.authenticate("owner@acme.test", STRONG) is None
    run(body)


def test_session_dies_on_disable_password_change_and_sign_out_everywhere(run):   # A5
    async def body():
        tid, uid = await _company_with_owner()
        signed = await accounts.authenticate("owner@acme.test", STRONG)
        sid, tv = accounts.read_session(signed.token)
        assert sid == uid and await load_viewer(uid, token_version=tv) is not None

        await accounts.end_all_sessions(uid)
        assert await load_viewer(uid, token_version=tv) is None

        signed = await accounts.authenticate("owner@acme.test", STRONG)
        _, tv = accounts.read_session(signed.token)
        await accounts.change_password(uid, STRONG, STRONG + " two")
        assert await load_viewer(uid, token_version=tv) is None

        signed = await accounts.authenticate("owner@acme.test", STRONG + " two")
        _, tv = accounts.read_session(signed.token)
        pool = await database.get_pool()
        await pool.execute("UPDATE users SET disabled_at = now() WHERE user_id = $1::uuid", uid)
        assert await load_viewer(uid, token_version=tv) is None
    run(body)


def test_forged_and_tampered_sessions_are_rejected(run):   # A1
    async def body():
        tid, uid = await _company_with_owner()
        signed = await accounts.authenticate("owner@acme.test", STRONG)
        from jose import jwt
        forged = jwt.encode({"type": "access", "sub": uid, "tv": 1, "exp": 9999999999},
                            "not-the-key", algorithm="HS256")
        assert accounts.read_session(forged) is None
        none_alg = jwt.encode({"type": "access", "sub": uid, "tv": 1, "exp": 9999999999},
                              "", algorithm="HS256").rsplit(".", 1)[0] + "."
        assert accounts.read_session(none_alg) is None
        head, payload, sig = signed.token.split(".")
        assert accounts.read_session(f"{head}.{payload}x.{sig}") is None
        # a key derived for another purpose must not verify sessions
        from config import get_settings
        other = jwt.encode({"type": "access", "sub": uid, "tv": 1, "exp": 9999999999},
                           get_settings().derive_key("api-token"), algorithm="HS256")
        assert accounts.read_session(other) is None
    run(body)


def test_set_password_link_single_use_newest_only_and_expiry(run):   # A8
    async def body():
        tid, owner = await _company_with_owner()
        out = await accounts.invite(tid, owner, email="new@acme.test", full_name="New")
        raw1 = out["set_password_url"].split("#t=", 1)[1]
        assert await accounts.authenticate("new@acme.test", STRONG) is None   # no password yet
        again = await accounts.reset_link(tid, owner, out["user_id"])
        raw2 = again["set_password_url"].split("#t=", 1)[1]
        with pytest.raises(accounts.AccountError):
            await accounts.use_set_password_link(raw1, STRONG)                   # superseded
        await accounts.use_set_password_link(raw2, STRONG)
        with pytest.raises(accounts.AccountError):
            await accounts.use_set_password_link(raw2, STRONG + "x")             # used
        assert await accounts.authenticate("new@acme.test", STRONG)
        raw3 = await accounts.create_set_password_link(out["user_id"], owner)
        pool = await database.get_pool()
        await pool.execute("UPDATE sb_account_tokens SET expires_at = now() - interval '1 minute' "
                           "WHERE used_at IS NULL")
        with pytest.raises(accounts.AccountError):
            await accounts.use_set_password_link(raw3, STRONG)                   # expired
        stored = await pool.fetch("SELECT token_hash FROM sb_account_tokens")
        assert all(raw not in r[0] for r in stored for raw in (raw1, raw2, raw3))  # only hashes kept
    run(body)


def test_role_rules(run):   # A6
    async def body():
        tid, owner = await _company_with_owner()
        a = await accounts.invite(tid, owner, email="admin@acme.test", role="admin")
        m = await accounts.invite(tid, owner, email="member@acme.test")
        admin, member = a["user_id"], m["user_id"]
        # members cannot manage people at all
        with pytest.raises(accounts.AccountError) as e:
            await accounts.list_members(tid, member)
        assert e.value.status == 403
        with pytest.raises(accounts.AccountError):
            await accounts.update_member(tid, member, member, role="admin")
        # admins cannot make owners, touch owners, or change themselves
        with pytest.raises(accounts.AccountError):
            await accounts.update_member(tid, admin, member, role="owner")
        with pytest.raises(accounts.AccountError):
            await accounts.update_member(tid, admin, owner, status="deactivated")
        with pytest.raises(accounts.AccountError):
            await accounts.update_member(tid, admin, admin, role="member")
        with pytest.raises(accounts.AccountError):
            await accounts.invite(tid, admin, email="o2@acme.test", role="owner")
        with pytest.raises(accounts.AccountError):
            await accounts.reset_link(tid, admin, owner)
        a2 = (await accounts.invite(tid, owner, email="admin2@acme.test", role="admin"))["user_id"]
        with pytest.raises(accounts.AccountError):                      # review finding 4: admin → admin
            await accounts.reset_link(tid, admin, a2)
        with pytest.raises(accounts.AccountError):                      # review finding 9: own groups
            board = await accounts.catalog_add(tid, owner, "group", "Board")
            await accounts.update_member(tid, admin, admin, group_ids=[board["role_id"]])
        # admins can manage members
        await accounts.update_member(tid, admin, member, access_role="viewer")
        # an owner cannot demote themselves either (with "only an owner changes an owner", this is
        # what makes losing the last owner impossible; the last-owner check in update_member is a
        # second line of defence that the concurrency test below exercises)
        with pytest.raises(accounts.AccountError):
            await accounts.update_member(tid, owner, owner, role="member")
        o2 = (await accounts.invite(tid, owner, email="o2@acme.test", role="owner"))["user_id"]
        with pytest.raises(accounts.AccountError):                      # review finding 4: owner → operator
            await accounts.reset_link(tid, o2, owner)
        o3 = (await accounts.invite(tid, owner, email="o3@acme.test", role="owner"))["user_id"]
        with pytest.raises(accounts.AccountError):                      # owner → equal owner
            await accounts.reset_link(tid, o2, o3)
        assert (await accounts.reset_link(tid, o2, admin))["set_password_url"]   # owner → admin: fine
        await accounts.update_member(tid, o2, owner, role="admin")                # several owners: ok
        with pytest.raises(accounts.AccountError) as e:
            await accounts.update_member(tid, owner, o2, status="deactivated")    # owner is now admin
        assert e.value.status == 403
    run(body)


def test_concurrent_demotions_keep_one_owner(run):   # A6 under a race
    async def body():
        tid, o1 = await _company_with_owner()
        o2 = (await accounts.invite(tid, o1, email="o2@acme.test", role="owner"))["user_id"]
        results = await asyncio.gather(
            accounts.update_member(tid, o1, o2, role="admin"),
            accounts.update_member(tid, o2, o1, role="admin"),
            return_exceptions=True)
        pool = await database.get_pool()
        owners = await pool.fetchval("SELECT count(*) FROM tenant_members WHERE tenant_id = $1::uuid "
                                     "AND role = 'owner' AND status = 'active'", tid)
        assert owners >= 1, results
    run(body)


def test_no_cross_company_reach(run):   # A7
    async def body():
        ta, owner_a = await _company_with_owner("a@acme.test")
        tb = await accounts.create_company("Other")
        ub = await accounts.create_user(email="b@other.test", full_name="B", tenant_id=tb,
                                        role="owner", password=STRONG)
        with pytest.raises(accounts.AccountError) as e:
            await accounts.update_member(ta, owner_a, ub, status="deactivated")
        assert e.value.status == 404
        with pytest.raises(accounts.AccountError):
            await accounts.reset_link(ta, owner_a, ub)
        members = await accounts.list_members(ta, owner_a)
        assert {m["email"] for m in members} == {"a@acme.test"}
        # catalogue entries of another company cannot be assigned
        other_title = await accounts.catalog_add(tb, ub, "title", "CFO")
        m = await accounts.invite(ta, owner_a, email="m@acme.test")
        with pytest.raises(accounts.AccountError):
            await accounts.update_member(ta, owner_a, m["user_id"], title_ids=[other_title["role_id"]])
        # and acting in a company you are not in is refused
        with pytest.raises(accounts.AccountError):
            await accounts.list_members(tb, owner_a)
    run(body)


def test_catalog_tokens_reach_the_viewer(run):
    async def body():
        tid, owner = await _company_with_owner()
        cfo = await accounts.catalog_add(tid, owner, "title", "Chief Financial Officer")
        assert cfo["token"] == "title:chief-financial-officer"
        m = await accounts.invite(tid, owner, email="m@acme.test")
        await accounts.update_member(tid, owner, m["user_id"], title_ids=[cfo["role_id"]])
        viewer, is_op = await load_viewer(m["user_id"])
        assert viewer.tenant_id == tid and "title:chief-financial-officer" in viewer.roles
        assert "access:editor" in viewer.roles and not is_op
        await accounts.update_member(tid, owner, m["user_id"], status="deactivated")
        viewer, _ = await load_viewer(m["user_id"])
        assert viewer.tenant_id is None              # deactivated → public only
    run(body)


def test_duplicate_email_is_a_clean_refusal(run):
    async def body():
        tid, owner = await _company_with_owner()
        results = await asyncio.gather(
            *[accounts.create_user(email="dup@acme.test", full_name="D", tenant_id=tid)
              for _ in range(4)], return_exceptions=True)
        ok = [r for r in results if isinstance(r, str)]
        errs = [r for r in results if isinstance(r, accounts.AccountError)]
        assert len(ok) == 1 and len(errs) == 3, results
    run(body)


def test_sign_in_limit_holds_without_redis(run, monkeypatch):   # A2
    async def body():
        import clients.redis_client as rc
        monkeypatch.setattr(rc, "get_client", lambda: (_ for _ in ()).throw(RuntimeError("down")))
        allowed = [await accounts.sign_in_allowed("203.0.113.9", "victim@acme.test") for _ in range(40)]
        assert allowed.count(True) == accounts.LOGIN_PER_IP_AND_EMAIL_15MIN
        # one stranger's guesses do not lock the real person out from their own address...
        assert await accounts.sign_in_allowed("198.51.100.1", "victim@acme.test")
        # ...but guessing one account from many addresses still hits a ceiling
        for i in range(accounts.LOGIN_PER_EMAIL_15MIN):
            await accounts.sign_in_allowed(f"192.0.2.{i % 250}", "victim@acme.test")
        assert not await accounts.sign_in_allowed("198.51.100.77", "victim@acme.test")
    run(body)


def test_ipv6_is_counted_per_network(run, monkeypatch):   # review finding 10
    async def body():
        import clients.redis_client as rc
        monkeypatch.setattr(rc, "get_client", lambda: (_ for _ in ()).throw(RuntimeError("down")))
        results = [await accounts.sign_in_allowed(f"2001:db8:1:2::{i:x}", "v6@acme.test") for i in range(12)]
        assert results.count(True) == accounts.LOGIN_PER_IP_AND_EMAIL_15MIN    # rotating inside a /64 does not help
    run(body)


def test_memory_limiter_cannot_be_flushed(run, monkeypatch):   # review finding 11
    async def body():
        import clients.redis_client as rc
        monkeypatch.setattr(rc, "get_client", lambda: (_ for _ in ()).throw(RuntimeError("down")))
        monkeypatch.setattr(accounts, "_MEM_MAX_KEYS", 50)
        for _ in range(accounts.LOGIN_PER_IP_AND_EMAIL_15MIN):
            await accounts.sign_in_allowed("203.0.113.9", "victim@acme.test")
        assert not await accounts.sign_in_allowed("203.0.113.9", "victim@acme.test")
        for i in range(200):                                     # flood with fresh keys
            await accounts.sign_in_allowed(f"198.51.100.{i % 250}", f"junk{i}@x.test")
        assert not await accounts.sign_in_allowed("203.0.113.9", "victim@acme.test")   # still limited
    run(body)


def test_user_ids_are_uuids_not_guessable(run):
    async def body():
        tid, uid = await _company_with_owner()
        assert uuid.UUID(uid).version == 4
    run(body)
