"""
Account commands for the operator, run inside the service container:

  python -m accounts_cli create-admin --email you@company.com --company "Company name" [--name "Your name"] [--link]
  python -m accounts_cli reset-link   --email someone@company.com
  python -m accounts_cli disable      --email someone@company.com
  python -m accounts_cli enable       --email someone@company.com
  python -m accounts_cli list

create-admin makes the company, its first owner, and marks that person operator of the install
(the only way to become operator). It asks for the password on the terminal; with --link it
prints a one-time set-password link instead. Passwords are never taken as arguments, so they do
not end up in shell history.
"""
from __future__ import annotations

import argparse
import asyncio
import getpass
import sys

import accounts
from database import get_pool


async def _user_id(email: str) -> str:
    pool = await get_pool()
    uid = await pool.fetchval("SELECT user_id::text FROM users WHERE lower(email) = $1",
                              accounts.normalize_email(email))
    if not uid:
        raise SystemExit(f"no account for {email}")
    return uid


async def create_admin(email: str, company: str, name: str, link: bool) -> None:
    password = None
    if not link:
        password = getpass.getpass("Password for the admin: ")
        if password != getpass.getpass("Type it again: "):
            raise SystemExit("the two passwords are different")
        accounts.check_password_rules(password)
    tenant_id = await accounts.create_company(company)
    uid = await accounts.create_user(email=email, full_name=name, tenant_id=tenant_id, role="owner",
                                     password=password, is_operator=True)
    print(f"created owner {accounts.normalize_email(email)} of {company!r} (operator of this install)")
    if link:
        raw = await accounts.create_set_password_link(uid, None)
        print("set-password link (works once, for 72 hours):")
        print(accounts.set_password_url(raw))


async def reset(email: str) -> None:
    uid = await _user_id(email)
    raw = await accounts.create_set_password_link(uid, None)
    print("set-password link (works once, for 72 hours):")
    print(accounts.set_password_url(raw))


async def set_disabled(email: str, disabled: bool) -> None:
    uid = await _user_id(email)
    pool = await get_pool()
    await pool.execute(
        "UPDATE users SET disabled_at = CASE WHEN $2 THEN now() ELSE NULL END, "
        "token_version = token_version + 1 WHERE user_id = $1::uuid", uid, disabled)
    print(("disabled " if disabled else "enabled ") + accounts.normalize_email(email))


async def list_users() -> None:
    pool = await get_pool()
    rows = await pool.fetch(
        """SELECT u.email, u.is_admin, u.disabled_at IS NOT NULL AS disabled, t.name AS company, m.role
           FROM users u LEFT JOIN tenant_members m ON m.user_id = u.user_id AND m.tenant_id = u.active_tenant_id
           LEFT JOIN tenants t ON t.tenant_id = u.active_tenant_id ORDER BY lower(u.email)""")
    for r in rows:
        flags = ",".join(f for f, on in (("operator", r["is_admin"]), ("disabled", r["disabled"])) if on)
        print(f"{r['email']:40} {r['company'] or '-':24} {r['role'] or '-':8} {flags}")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="accounts_cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create-admin")
    c.add_argument("--email", required=True)
    c.add_argument("--company", required=True)
    c.add_argument("--name", default="")
    c.add_argument("--link", action="store_true", help="print a set-password link instead of asking")
    for name in ("reset-link", "disable", "enable"):
        sub.add_parser(name).add_argument("--email", required=True)
    sub.add_parser("list")
    a = ap.parse_args(argv)

    async def run() -> None:
        await accounts.ensure_schema()
        if a.cmd == "create-admin":
            await create_admin(a.email, a.company, a.name, a.link)
        elif a.cmd == "reset-link":
            await reset(a.email)
        elif a.cmd in ("disable", "enable"):
            await set_disabled(a.email, a.cmd == "disable")
        else:
            await list_users()

    try:
        asyncio.run(run())
    except accounts.AccountError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
