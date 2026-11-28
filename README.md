# Neura Search

An open research library your organisation runs itself. Your crawlers read the public web, your
people add their research, and your company's own knowledge (documents, email, tickets, posts)
sits beside both, in one cited, permission-aware index. Every answer points to its sources, and
every finding someone confirms stays for the next person. People use it in the browser; AI
agents use it through MCP and a REST API.

It is two things in one install: a research library of the web and of your staff's research, and
a company brain that only your people can see.

Free software under the AGPL-3.0, built by Karthik Ramalingam. Nothing here is sold: you run it,
and the index is yours.

## What it does

- **Your own crawler.** Give the bots links, sitemaps or any text with links in it, and say how
  far to go. They read the sites politely (robots.txt obeyed, one request per site per second,
  however many bots run) and every page becomes cited knowledge. One machine or a fleet: you
  choose ([docs/crawler.md](docs/crawler.md)).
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
- **Research tools.** Reason over a set of results, chat with the brain, collect findings across
  searches, and analyse them in a statistical workbench with charts and generated insights.
- **Recordings.** Meetings, calls and videos you upload become searchable through the
  speech-to-text model you choose.
- **Skills.** Turns the procedural knowledge in the graph into versioned, cited step-by-step
  procedures.

## Screenshots

Taken on a test install on one laptop: ten Wikipedia articles on batteries, documents from a
made-up company, BGE-M3 for embeddings (through Ollama) and DeepSeek V4 Pro for chat and reasoning.
Every feature, with notes on how it was set up: [docs/screenshots.md](docs/screenshots.md).

**Search, then reason.** The question finds 14 results; highlighted, they form their own graph;
Reason walks that graph to an answer with its sources (the reasoning part sped up 2.5×;
[full quality](site/shots/workflow.mp4)).

![A recording: search, highlight the results as a graph, then Reason to a cited answer.](docs/images/workflow.webp)

| Reason: the steps it took, then the answer | Chat with numbered sources |
|---|---|
| ![Reason](docs/images/reason.webp) | ![Chat](docs/images/chat.webp) |
| **Compare: agreements and conflicts** | **Workbench: the embedding map** |
| ![Compare](docs/images/compare.webp) | ![Workbench embedding map](docs/images/workbench-map.webp) |
| **Insights written across a selection** | **Your own CSV: regression** |
| ![Insights](docs/images/workbench-insights.webp) | ![Regression](docs/images/data-regression.webp) |
| **Skills written from company documents** | **The crawler: where the bots start** |
| ![Skills](docs/images/skills.webp) | ![Crawler](docs/images/crawler.webp) |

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
| Crawler | NeuraSearchBot: goes where you send it, names itself, obeys robots.txt, keeps each site's pace however many bots run, and takes no for an answer ([docs/crawler.md](docs/crawler.md)) |
| Front door | Caddy, with automatic TLS |
| **Models** | **Yours.** By default BGE-M3 for embeddings and bge-reranker-v2-m3 for reranking, both on the same machine, and DeepSeek V4 Pro on DeepInfra for chat and reasoning once you add a key. Any embedding model (required), reranker, chat and speech-to-text model over the OpenAI- and Cohere-style APIs instead. [Where to change each one](docs/models.md#the-defaults-and-where-to-change-them) |

## Install

On a Linux machine with Docker and a domain pointing at it:

```bash
git clone https://github.com/buildNeura/neura-search.git
cd neura-search
./install.sh
```

The script asks for the address people will use and for your models: connect your own, or run
the bundled open ones on the same machine (BGE-M3 and a reranker; no account, ~4.5 GB download).
You can change either later, move them to a GPU, or swap in another model:
[docs/models.md](docs/models.md#the-defaults-and-where-to-change-them) has the settings and
snippets for each.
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
- **Crawler:** give the bots somewhere to start on the Crawler page
  (`https://your.domain/brain/crawl/manage`) or with
  `docker compose exec search python -m crawl_cli add https://www.example.com/`. You choose how
  far they go, how many bots run, and on which machines; more crawler processes:
  `docker compose --profile crawler up -d --scale crawler=3`. Set `CRAWLER_CONTACT` in `.env` so
  site owners can reach you; it is shown on `https://your.domain/bot`. Details:
  [docs/crawler.md](docs/crawler.md).
- **Backups:** back up `.env` and the Docker volumes (`postgres_data` above all).
- **Growing:** [docs/scaling.md](docs/scaling.md) is our hardware plan from one machine to 10
  billion pages on rented Hetzner servers.
- **Developers:** MCP, the REST API, API keys, the website search box and the operator API:
  [docs/developers.md](docs/developers.md).

## Example: 10 billion pages on about $7,500 a month

[docs/example-10b-pages.md](docs/example-10b-pages.md) works through one company running Neura
Search over 10 billion web pages and its own knowledge: 29 rented Hetzner machines, about $7,500
a month at Hetzner's prices of 27 November 2026, filled over two to three years, for a few
thousand staff making up to 5 million searches a month. (The same example came to about $4,500
at July 2026 prices; Hetzner's prices for these machines have risen since.) It shows where
every machine goes, what each saving costs you, and what is not included (the people who run
the machines, above all). It is an estimate: nobody has run Neura Search at that size, and it
depends on changes listed there that are not in this release yet.

How long it takes depends on how many crawler machines (and, past a point, GPUs) you add:

| Build time | Per month | Whole build |
|---|---|---|
| 3 years | about $7,400 | about $267,000 |
| 2 years | about $7,800 | about $188,000 |
| 1 year | about $10,200 | about $122,000 |
| 6 months | about $14,800 | about $89,000 |

A faster build costs less in all, because storage and the index are rented in full from the
first month. The embedding can also run on B200 or B300 GPUs rented by the hour: at this model
size that costs about the same as the plan's own GPUs, and the B300 does this work no faster
than the B200, for more. Six months on B200s comes to about $90,000 in all with BGE-M3, and about
$471,000 with Qwen3-Embedding-8B (B300: about $93,000 and $535,000).

The embedding model decides most of the bill at that size, because it reads every passage of
every page (about 20 trillion tokens for 10 billion pages):

| Embedding model | Right passage first, our test | GPU time for 10B pages | Whole stack, built over two years |
|---|---|---|---|
| BGE-M3 (bundled) or Qwen3-Embedding-0.6B | 22 / 20 of 30 | about $16,000 to $21,000 | about $7,500 a month |
| Qwen3-Embedding-4B | not tested | about $161,000 to $244,000 | about $13,900 to $18,800 a month |
| Qwen3-Embedding-8B | 24 of 30 | about $305,000 to $463,000 | about $19,900 to $26,700 a month |
| Qwen3-Embedding-8B in 8-bit (FP8) | | about $203,000 to $309,000 | about $15,500 to $22,700 a month |

GPU prices are November 2026 list prices, from RunPod's community cloud (RTX 6000 Ada, the
lowest) to Hetzner's GEX430 (four RTX PRO 6000 Blackwell). On B200s the 8B model needs about
four GPUs for a two-year build (about $23,500 a month on RunPod's community cloud); B300s cost
more for the same speed. Building in one year instead of two
roughly doubles the monthly figure without changing the total much. The 8B model is the most
accurate we tested and fits a company-sized install on one GPU server; at 10 billion pages a
0.6B-class model keeps the bill at about $7,500. The provider-by-provider workings, build times
from six months to two and a half years, and what is not included:
[docs/example-10b-pages.md](docs/example-10b-pages.md#using-qwen3-embedding-8b-instead). How the
models were tested: [docs/models.md](docs/models.md#which-embedding-model-for-which-size).

## Status

This is a working codebase released as-is, not a hosted product. What has been checked:

- A fresh install with `install.sh` on a clean machine: every service starts, the database
  builds itself, sign-in, invitations, the people page and search work in a real browser, and
  company-only knowledge is visible to colleagues and invisible to everyone else.
- Accounts, sessions, OAuth and the MCP transport: a written threat model and two rounds of
  independent adversarial review, with a test for every finding
  ([docs/design/accounts-and-access.md](docs/design/accounts-and-access.md)).
- The crawler's rules (robots.txt, pace, back-off, refusals, its own name on every request),
  with each safeguard broken on purpose once to prove a test catches it; and the shared to-do
  list and per-site clock, with two crawler processes run against one database to show each
  site still gets one request per interval. An independent adversarial review found 16
  problems in the crawler; all are fixed and pinned by tests
  ([docs/design/crawler-fleet.md](docs/design/crawler-fleet.md)).
- About 340 automated tests, run on every change.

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
