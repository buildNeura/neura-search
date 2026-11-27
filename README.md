# Neura Search

A search engine and company brain you run on your own machines. It indexes the public web
on demand and your company's own knowledge (documents, email, tickets, posts), keeps them in
one permission-aware graph, and serves them to people through a web interface and to AI agents
through MCP and a REST API.

Built by Karthik Ramalingam at Neura. Released under the AGPL-3.0.

## What it does

- **Search that grows.** A query the index cannot answer well is looked up on the live web
  (through your own SearXNG), the pages are read (through your own Firecrawl), and the result
  becomes permanent, cited knowledge.
- **A company brain.** Uploads, a Gmail connector, helpdesk exports and team posts go into the
  same graph. Every piece of knowledge carries who may see it: the whole company, a role, a
  title or department, or named people.
- **Answers with sources.** Hybrid retrieval (vectors, full-text, an optional reranker) with
  honest misses: when nothing relevant exists, it says so instead of guessing.
- **For agents.** Two MCP servers (research, and fast lookup) with OAuth 2.1, and REST twins of
  every tool, for Claude, ChatGPT or your own agents.
- **Analysis.** A statistical workbench over search results and uploaded datasets.
- **Skills.** Turns the procedural knowledge in the graph into versioned, cited step-by-step
  procedures.

## What runs

| Part | Runs as |
|---|---|
| Search service (this repo) | Python, FastAPI |
| Database | Postgres 16 with pgvector |
| Vector index | Qdrant |
| Cache and queues | Redis |
| Object storage | SeaweedFS (S3-compatible) |
| Web discovery | SearXNG |
| Page reading | Firecrawl, built from a pinned upstream commit plus two small patches of ours ([third_party/firecrawl](third_party/firecrawl/README.md)) |
| Crawler | NeuraSearchBot: names itself, obeys robots.txt, keeps each site's pace, and takes no for an answer ([docs/crawler.md](docs/crawler.md)) |
| Front door | Caddy, with automatic TLS |
| **Models** | **Yours.** Any embedding model (required), reranker and chat model over the OpenAI- and Cohere-style APIs, or the bundled open models. See [docs/models.md](docs/models.md) |

## Install

On a Linux machine with Docker and a domain pointing at it:

```bash
git clone https://github.com/buildNeura/neura-search.git
cd neura-search
./install.sh
```

The script asks for the address people will use and for your models: connect your own, or run
the bundled open ones on the same machine (BGE-M3 and a reranker; no account, ~4.5 GB download).
It generates every password and key, starts the stack, and creates the first admin (you type the
password). For a local try-out, give `http://localhost:8080` as the address.

## After installing

- **People:** add colleagues from the account menu (People). Each gets a one-time link to set a
  password. Roles are owner, admin and member; members can edit or only view. Forgotten
  passwords of people who already have one are reset by the operator:
  `docker compose exec search python -m accounts_cli reset-link --email ...`.
- **Models:** connect or change them in `.env` ([docs/models.md](docs/models.md)), then
  `docker compose up -d search`. The score cutoffs were tuned with Voyage's voyage-4 model;
  with any other model, the bundled one included, check them as described there.
- **Agents:** connect `https://your.domain/brain/mcp` in any MCP client; it walks you through
  sign-in and consent. Each member lists and revokes connected apps and API keys on their
  account page.
- **Crawler:** set `CRAWLER_CONTACT` in `.env` so site owners can reach you; it is shown on
  `https://your.domain/bot`. How the crawler behaves: [docs/crawler.md](docs/crawler.md).
- **Backups:** back up `.env` and the Docker volumes (`postgres_data` above all).
- **Growing:** [docs/scaling.md](docs/scaling.md) is our hardware plan from one machine to 10
  billion pages on rented Hetzner servers.

## Status

This is a working codebase released as-is, not a hosted product. What has been checked:

- A fresh install with `install.sh` on a clean machine: every service starts, the database
  builds itself, sign-in, invitations, the people page and search work in a real browser, and
  company-only knowledge is visible to colleagues and invisible to everyone else.
- Accounts, sessions, OAuth and the MCP transport: a written threat model and two rounds of
  independent adversarial review, with a test for every finding
  ([docs/design/accounts-and-access.md](docs/design/accounts-and-access.md)).
- The crawler's rules (robots.txt, pace, back-off, refusals, its own name on every request),
  with each safeguard broken on purpose once to prove a test catches it.
- About 230 automated tests, run on every change.

What has not: retuning the score cutoffs for models other than Voyage voyage-4, the bundled
BGE-M3 included (see [docs/models.md](docs/models.md)), and running at the sizes in
[docs/scaling.md](docs/scaling.md), which are estimates.

## Security

The service refuses to start with default or weak secrets. To report a vulnerability, see
[SECURITY.md](SECURITY.md).

## Licence

AGPL-3.0. If you run a modified version for others over a network, you must offer them its
source. Firecrawl, which the install builds, is also AGPL-3.0.

The Neura name and logo are trademarks of Neura and are not covered by the AGPL. You may use
them to refer to this project; a modified version offered to others should use its own name.
