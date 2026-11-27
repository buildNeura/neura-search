# Accounts and access: design and threat model

Status: in progress. This document is written before the code, and every invariant below has a
test that tries to break it.

## What changes

Search used to run beside a hosted platform that owned sign-in, the user tables and paid plans.
A self-hosted install has none of that, so Search now owns all three:

1. **Accounts.** Users, the company (tenant), members, roles and the role catalogue live in
   Search's own database. Passwords are hashed with scrypt. The first admin is created from the
   command line, never from the web.
2. **Sessions.** Signing in sets one HttpOnly cookie for `/brain`. Disabling a user, changing their
   password or "sign out everywhere" ends every session at once, without waiting for expiry.
3. **Model access.** There are no plans. The operator configures the AI model once; every active
   member may use it, with optional limits the operator sets.
4. **OAuth for MCP and the API**, rewritten from the RFCs: authorization server (RFC 6749 with
   PKCE per RFC 7636, dynamic registration per RFC 7591, metadata per RFC 8414) and resource
   server (RFC 9728 metadata, RFC 8707 audience binding).
5. **Startup refuses unsafe settings.** Outside development, the service will not start with a
   default or short secret, a default database or storage password, or without a public URL.

## Data model

| Table | Holds |
|---|---|
| `tenants` | one row per company (an install normally has one) |
| `users` | email, name, scrypt hash, `is_admin` (operator of the whole install), `active_tenant_id`, `token_version`, `disabled_at` |
| `tenant_members` | a user's place in a company: `role` (owner, admin, member), `access_role` (owner, admin, editor, viewer), title, department and group ids, `status` |
| `tenant_role_catalog` | the titles, departments and groups a company defines; node permissions match against them |
| `sb_account_tokens` | one-time invite and password-reset tokens, stored as SHA-256 hashes |

## Flows

- **First admin:** `python -m accounts_cli create-admin --email … --company …` asks for a password
  on the terminal, or prints a one-time set-password link.
- **Sign in:** `POST /brain/auth/login` with JSON `{email, password}` sets the session cookie.
- **Invite:** an admin creates a member and gets a one-time link to hand over. No email is sent,
  because an install may have no mail server.
- **Self sign-up:** off by default. The operator can allow it for listed email domains only;
  new people join the operator's company with viewer access.
- **Single sign-on (OIDC):** planned next, on the same session model.
- **API keys and OAuth clients** act for the member who created or approved them, and stop
  working the moment that member is deactivated, moved to another company, or the credential
  is revoked.

## Gaps found in the earlier code and closed here

- The token-signing secret had a published default, so an install that forgot to set it
  accepted forged sessions. Startup now refuses it.
- Client IPs came from the `CF-Connecting-IP` header unconditionally, so on an install not behind
  Cloudflare anyone could forge their IP and dodge per-IP limits. Headers now count only when
  the operator names the one their proxy sets.
- A confidential OAuth client could use a stolen refresh token without its secret.
- The OAuth consent page could be framed by another site (clickjacking).
- When the user behind an API token could not be loaded, the token fell back to full company
  visibility; a disabled user's key kept working. It is now refused.
- Unexpected tool errors returned the raw exception text to MCP clients; they now get a
  generic message and the detail is logged.

## Threat model

Assets: the knowledge in the index (company-private), sessions, the signing secrets, the AI
model key, and the operator's machines (cost).

Actors: anonymous internet users, signed-in members trying to reach more than they should,
admins of one company trying to reach another, and anyone who has stolen a cookie or a link.

| # | Abuse case | Defence |
|---|---|---|
| A1 | Forge a session or API token with a guessed secret | Startup refuses default or short secrets; each purpose (sessions, API tokens, key hashing) uses its own key derived from the master secret |
| A2 | Guess passwords | Per-IP and per-email attempt limits; scrypt (N=2^17, r=8, p=1); a password cap of 1,024 characters |
| A3 | Learn which emails have accounts | The same answer and similar timing for an unknown email or a wrong password (a dummy hash runs when the user does not exist) |
| A4 | Log a victim into the attacker's account (login CSRF) | Login accepts JSON only and checks `Origin` against the public URL; the cookie is SameSite=Lax |
| A5 | Keep using a session after being disabled or after a password change | Every request rechecks `disabled_at` and `token_version` in the database |
| A6 | A member makes themselves admin | Only owners and admins change roles; nobody changes their own role; the last owner cannot be removed or demoted |
| A7 | An admin of one company touches another company's people | Every admin query is bound to the tenant in the verified token, never to a value in the request body |
| A8 | Reuse or steal an invite or reset link | 32 random bytes, stored hashed, single use, expiring in 72 hours, and only the newest link per user works |
| A9 | Exhaust memory with many sign-ins at once | Password hashing runs behind a small semaphore, off the event loop, after the rate limits |
| A10 | Spoof a client IP to dodge limits | IP headers are ignored unless the operator names the proxy header they trust |
| A11 | Become operator (`is_admin`) from the web | Only the command line sets it |
| A12 | Steal a session through script injection | The cookie is HttpOnly, Secure and scoped to `/brain`; the token never appears in a URL or in `localStorage` |
| A13 | An OAuth client gets more than the user approved | Granted scopes = requested ∩ registered; codes are single use, bound to client, redirect URI and PKCE; refresh tokens rotate |
| A14 | Replay a token minted for another service | Access tokens carry an audience equal to this install's resource URIs and are rejected otherwise |
| A15 | Use a revoked API key or OAuth client until its token expires | Every API call rechecks the client's status, and fails closed if it cannot |

## Invariants (each has a test)

1. No secret, password or token is ever logged or returned after creation.
2. Identity comes only from a verified token, never from the request body.
3. Every query an admin runs is filtered by the tenant from their verified token.
4. A disabled user, or a token issued before a password change, gets no access on the next request.
5. Outside development, a weak configuration stops the service at startup.

## Independent adversarial review (2026-11-26) and what changed

A reviewer who had only the code and this document tried to break it. Findings and fixes:

| # | Severity | Finding | Fix |
|---|---|---|---|
| 1 | High | An app a user approved kept working after a password change or "sign out everywhere", and the user had no way to revoke it; replaying a code or refresh token did not revoke what it had issued | Every approval is a recorded grant tied to the user's password/sign-out version, checked on every call; users list and revoke apps and keys on their account page; RFC 7009 revocation endpoint; a replayed code or rotated-out refresh token revokes the whole grant |
| 2 | High | Self sign-up never proved the person owns the email | Self sign-up removed: people join by invitation (later also by single sign-on, which verifies email) |
| 3 | Medium | "View only" was not enforced | View-only members cannot change shared knowledge on the web (`require_editor` on every such route); their apps and keys can only read; every API call caps scopes to the member's current access |
| 4 | Medium | A second owner could take over the operator's account through a reset link; admins could take over admins | Reset links only for people of lower rank; the operator only from the command line |
| 5 | Medium | Tool errors logged their arguments (including keys a caller passed) | Tracebacks never print variable values; tool errors log type and location only |
| 6 | Medium | The consent page showed only a self-chosen app name | It shows where the code will be sent, that the name is unverified, and when the app registered |
| 7 | Low | A proxy that adds a second `X-Forwarded-For` line was ignored | Every line is read; the right-most entry wins |
| 8 | Low | One caller could close dynamic registration for everyone | A per-address hourly limit plus a higher global backstop |
| 9 | Low | Admins could give themselves restricted titles or groups | Nobody changes their own titles, departments or groups |
| 10 | Low | Ten wrong guesses from anywhere locked a person out | Limits per address-and-email (10), per email (50), per address (60); IPv6 counted per /64; a warning when a proxy hides client addresses |
| 11 | Low | With Redis down, a flood could reset the in-memory counters | Live windows are never evicted; a full table refuses instead |
| 12 | Low | A malformed Origin port caused a 500 | Refused as foreign |
| 13 | Low | Assorted: read granted to a write-only client; usage readable by a deactivated member's token; low-entropy secrets accepted; development CORS in production; logout only cleared the cookie; set-password hashed before checking the link | All fixed; logout now ends that session server-side |

Each fix has a test in `tests/test_accounts.py` or `tests/test_http_access.py` that reproduces the
attack and shows it now fails.

## Second adversarial pass (2026-11-26), against the fixes

| # | Severity | Finding | Fix |
|---|---|---|---|
| 1 | Medium | A stolen session could still create an API key that outlived a password change | Creating a key needs the member's password; "sign out on every device" also revokes every API key |
| 2 | Low–Medium | An admin could demote an equal, issue a sign-in link, and take the account over | Sign-in links are issued only for people who have not set a password yet; any other reset is the operator's, from the command line |
| 3 | Low–Medium | IPv4 addresses written in IPv6 form all shared one rate-limit bucket | They are counted as the IPv4 address |
| 4 | Low | One site rotating IPv6 /64s could close registration for everyone | Registration counted per /48; unapproved registrations swept after a day; a high global backstop |
| 5 | Low | Fifty guesses from five places locked a person out | A browser that signed in to the account before (a signed, per-email device cookie) is counted on its own, so strangers cannot lock a person out of their usual browser |
| 7 | Low | A code redeemed twice at the same instant escaped replay detection; another client could trigger the revocation | Redemption holds the code's row lock; only the client the code was issued to triggers the revocation |
| 8 | Low | An admin can reach restricted groups through an account they invite | Accepted: admins are trusted to assign titles, departments and groups. Every change to people and access is now recorded and shown to all owners and admins |
| 9 | Low | The consent page showed Unicode look-alike domains as typed | It shows the ASCII (punycode) host the browser will really use |
| 10 | Low | Two routes rewrote shared nodes without edit access | Date recovery needs edit access; refreshing a non-public node needs edit access |
| 11 | Info | The account page listed apps a password change had already ended | It lists only live grants |

**Accepted residual risks.** With Redis down and a flood under way, sign-ins from browsers that
never signed in to the account before may be refused until the flood stops (known browsers are
unaffected). The registration backstop can be exhausted by an attacker controlling many IPv6
/48s; existing connections are unaffected and new ones resume within the hour. Admins are
trusted with group membership (see row 8).

**Invariant 4, as built:** a disabled user, or a session or approved app issued before a password
change or "sign out on every device", gets no access on its next request. API keys survive a
password change by design (they are listed and revocable on the account page) and are revoked by
"sign out on every device".
