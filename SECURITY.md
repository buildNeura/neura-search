# Security

Please report vulnerabilities privately through GitHub's **Report a vulnerability** button on
this repository's Security tab, not in a public issue. Include what you found, how to reproduce
it, and what an attacker could do with it. We aim to reply within a week.

What we consider in scope: anything that lets a person read or change knowledge they should
not see, act as another person, keep access after it was revoked, reach the machine or network
the service runs on, or run up cost or load they should not be able to.

The design, the threat model and the results of the independent review are in
[docs/design/accounts-and-access.md](docs/design/accounts-and-access.md).

## Running it safely

- Keep `.env` private; it holds every secret. The service will not start with default or weak
  ones outside `ENVIRONMENT=development`.
- Only Caddy should be reachable from the internet. Do not publish the database, Redis,
  Qdrant, the object store, SearXNG or Firecrawl ports.
- `TRUSTED_PROXY_HEADER` must name only a header your own proxy sets; the compose file sets it
  for Caddy. If you put another proxy in front, set it accordingly.
- Keep the images up to date: `git pull && docker compose up -d --build`.
