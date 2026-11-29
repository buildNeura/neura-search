# Scaling: from one machine to 10 billion pages

This is the hardware plan we drew up for growing Neura Search from a single machine to a
10-billion-page index, on rented Hetzner dedicated servers. It is a **design with estimates**,
built from measurements on our own index (tens of thousands of pages), drawn up in July 2026 and
priced here at Hetzner's list prices of 27 November 2026. It has **not** been run at these sizes.
Check current prices in Hetzner's configurator before you plan a budget.

## The idea: multiply boxes, do not redraw the system

The pipeline is the same at every size:

    discover → fetch → clean → split into passages → embed → check → serve

At one machine each step is one container. At 10B pages each step is a pool of identical workers.
The compose file in this repo is already the right diagram; growing means more copies of the
boxes, not a new architecture.

## What we measured on our own index

| Measure | Value |
|---|---|
| Stored size per page (text, chunks, vectors, snapshot) | ~670 KB as built today; ~150 KB with the trimming listed below |
| Vectors per page | ~33 (about 11 for questions and passages, about 22 for sentences) |
| Serving cost per search | ~0.4 CPU-seconds across the app and the database |
| Fetching | ~10–15 pages per second per scrape box, browser rendering being the slow part |

## The stages

Server names are Hetzner's dedicated lines: **GEX45** (one NVIDIA RTX PRO 4000 Blackwell 24 GB,
64 GB; €214), **SX135-2** (12 cores, 128 GB, 8 × 16 TB disks; €289), **AX102** (128 GB, 3.84 TB
NVMe; €259), **AX42** (64 GB, NVMe; €99), **BX11** (1 TB backup storage; €3.20). Prices are
monthly, before VAT, including each server's IPv4 address, as listed on 27 November 2026.

| Stage | Pages | Servers | Hardware per month | In July 2026 |
|---|---|---|---|---|
| 0 | ~10M fast (vector memory decides; ~25–50M with binary vectors) | 1 × GEX45 (embedding, reranking, media models) · 1 × SX135 (Postgres, Qdrant, object storage) · 1 × BX11 (off-box backup) | ~€506 | ~€390 |
| 1 | ~100M | Stage 0 + 2–3 × AX42 for serving | ~€704–803 | ~€510–560 |
| 2 | ~1B | 2 × SX135 · 4–6 × AX102 (vector and serving shards) · 2 × GEX45 · 3–4 × AX42 (fetching) · backup | ~€2,342–2,959 | ~€1,450–1,750 |
| 3 | ~10B | 16 × SX135 · 12–20 × AX102 · 6–10 × GEX45 · 10–15 × AX42 · load balancing, monitoring, spares | ~€10,400–13,800 | ~€5,900–7,900 |

Hetzner's prices for these machines rose by 16 to 112% between July and November 2026, and the
SX135 now comes with 16 TB disks (so stage 3 needs 16 of them, not 12). A design for one company
that trims these choices further comes to about $7,700 to $17,400 a month at 10 billion pages:
[example-10b-pages.md](example-10b-pages.md).

**Not included:** heavy media processing at scale (speech to text, OCR, image captions), which
could add a lot of GPU at stage 3; the people who run it (we expect stage 2 to need one
infrastructure engineer and stage 3 two to four). Sites that refuse the crawler stay out of the
index at every stage; the crawler never works around a refusal ([crawler.md](crawler.md)).

## What limits each stage

For the stage 0 pair:

| Resource | Capacity | Limits you? |
|---|---|---|
| Serving CPU | ~30–50 searches per second sustained; ~20–35M searches a month with real daily peaks | **Yes, first.** Add AX42 serving boxes |
| GPU: query embedding | thousands per second | No |
| GPU: reranking 20 results per search | ~50–150 searches per second | No |
| GPU: embedding new pages | ~2.5–7M pages a day | No |
| Fetching | ~25–40M pages a month | Second. Add fetch workers |
| Vector memory (128 GB, 8-bit vectors) | ~8–15M pages kept fully in memory | At ~10M pages. Move to the tiered index below |
| Disk (~132 TB usable) | ~1.6B pages | No, for years |

## What has to be built on the way (not in this release)

This release runs on one machine, or with extra crawler processes on as many machines as you
like. The code already keeps 8-bit vectors in memory with the full vectors on disk, and keeps one
pace per site across every bot of the install: the to-do list is shared in Postgres and the
per-site clock in Redis or Postgres ([crawler.md](crawler.md)). These are the changes the plan
needs as the index grows, in roughly the order you would meet them:

1. **Trim storage** (~670 KB → ~150 KB per page): compress archived snapshots, expire raw
   archives the web can give back, keep sentence vectors 8-bit.
2. **Sentence vectors only where needed.** They are two-thirds of all vectors but only matter for
   pages that show up in results; computing them on demand removes most of the vector footprint.
3. **A tiered vector index.** Binary vectors (32× smaller) in memory for a first pass, 8-bit
   vectors on NVMe to re-score the top candidates, and the long tail on disk. Search traffic is
   heavily skewed to a small popular slice, so the hot tier answers most queries.
4. **Shard the vector index and Postgres** (by page hash) across AX102-class boxes.
5. **A to-do list that outgrows one table.** The shared list keeps one row per page seen. Past
   a few hundred million pages, split it by site across databases and keep the "already seen"
   check in a compact set (a Bloom filter) instead of one row per page.
6. **Freshness as the main job.** At large sizes most fetching is revisiting known pages on a
   schedule by content type, not finding new ones.

The relevance checks, coverage rules and reranking work on the top ~100 candidates whatever the
index size, so they carry over unchanged.

## Backups at scale

- **Your own data** (uploads, connected mailboxes, people, settings): small, replicated, and
  copied off the machine. These are the only real backups.
- **Text and metadata of web pages:** can be rebuilt from the archives.
- **Raw web archives:** past ~100M pages, do not pay to store a second copy of what the web can
  give you again. Keep copies only of the slice you could not fetch again.

## Models

The plan sized the GPUs for a 0.6B-class embedding model (such as Qwen3-Embedding-0.6B) and a matching reranker on each GEX45.
You can run any models you like (see [models.md](models.md)); larger ones need more GPUs, and an
embedding model with more dimensions needs proportionally more vector memory.
