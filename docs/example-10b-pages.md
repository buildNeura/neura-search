# Example: a 10-billion-page search brain for about $17,400 a month

A worked example of what it takes for one company to run Neura Search over 10 billion web pages
plus its own knowledge: about **$17,366 a month** with the default models
(Qwen3-Embedding-8B and Qwen3-Reranker-8B), built in two years, and from about
**$7,661 a month** with the smallest embedding model on rented GPUs over three years.

**Read this first.** This is an estimate, built from measurements on our own index (tens of
thousands of pages), from Hetzner's list prices of 27 November 2026 and from DeepInfra's and
RunPod's list prices of 28 November 2026. Nobody has run Neura Search at this size. The release you
can install today runs on one machine, or one machine plus as many crawler machines as you like.
Reaching 10 billion pages also needs the six changes listed in
[What has to be built first](#what-has-to-be-built-first). The figures pay for machines and models,
not for the people who run them. Every model figure comes from
[`tools/cost_model.py`](../tools/cost_model.py); the price picker on the project's front page uses
the same numbers.

## The company in this example

- It wants its own index of the public web, up to 10 billion pages, next to its own documents,
  email, tickets and research.
- A few thousand staff use it for research: up to about **5 million searches a month**. This is
  the assumption that matters most. A public search engine serving millions of strangers needs
  far more serving machines; a company's own staff do not.
- The index fills in **two years** (see [Time](#time) for faster and slower builds).
- The machines are Hetzner dedicated servers in Germany or Finland; the models run on DeepInfra
  (see [The models](#the-models) for running them on your own GPUs instead). Prices are before
  VAT, converted at $1.10 per euro.

## What it costs a month

| Part | Per month |
|---|---|
| Machines: storage, vector index, serving, 13 crawlers, monitoring, backup | $6,897 |
| One GPU machine (Hetzner GEX45) for speech to text | $235 |
| Embedding 10 billion pages with Qwen3-Embedding-8B on DeepInfra ($200,000 over the two years) | $8,333 |
| Reranking 5 million searches a month with Qwen3-Reranker-8B on DeepInfra | $1,900 |
| **Total** | **$17,366**, $416,778 over the two years |

Plus one-time setup fees for the machines (about €3,800 for a set like this) and VAT.

## The machines

| Machines | Count | Each, per month | Per month | What they do |
|---|---|---|---|---|
| SX135-2 (12 cores, 128 GB, 8 × 16 TB disks, 2 × 1.92 TB NVMe) | 9 | €289.00 | €2,601 | Postgres, object storage, the stored text and the on-disk copy of the vectors |
| EX63-3 (20 cores, 192 GB, 4 × 3.84 TB NVMe) | 3 | €759.00 | €2,277 | The vector index on fast disk, and serving searches |
| AX42 (8 cores, 64 GB, NVMe) | 13 | €99.00 | €1,287 | The bots: Firecrawl and crawler processes |
| AX42, for monitoring and as a spare crawler | 1 | €99.00 | €99 | Monitoring and load balancing; takes over from a crawler that fails |
| GEX45 (one 24 GB NVIDIA RTX PRO 4000 Blackwell GPU, 64 GB) | 1 | €214.00 | €214 | Speech to text, and a spare GPU |
| BX11 (1 TB backup storage) | 2 | €3.20 | €6 | Off-machine copies of the company's own data |
| **Total** | **29** | | **€6,484 ≈ $7,133** | |

Prices like these move: check Hetzner's configurator before you budget, and see
[Ways to spend less](#ways-to-spend-less).

## How the numbers come out

### Storage: about 86 KB per page, 9 storage machines

Measured on our own index, a page costs about 670 KB as built today. Our July plan
([scaling.md](scaling.md)) trims that to about 151 KB. This example trims two more things:

| Per page | July plan | This example | How |
|---|---|---|---|
| Knowledge rows and their indexes | 50 KB | 50 KB | unchanged |
| Sentence vectors | 30 KB | about 3 KB | computed only for pages that appear in results |
| Raw page archives | 38 KB | 0 | not kept: the text chunks keep the words, and the web keeps the page |
| Question and passage vectors | 10 KB | 10 KB | unchanged |
| Text chunks | 13 KB | 13 KB | unchanged |
| Links between pieces of knowledge, caches | 10 KB | 10 KB | unchanged |
| **Total** | **151 KB** | **about 86 KB** | |

10 billion pages × 86 KB ≈ 860 TB. An SX135-2 holds about 96 TB once its disks are protected
against two failures (RAID 6), so 9 machines (about 864 TB) are needed; add a tenth as it fills.
Per usable terabyte this is the cheapest of Hetzner's storage servers today (the 22 TB version
holds 132 TB for €449). **What it costs you:**
with no raw archive, re-reading a page means fetching it again, and the original page is not
available from your index.

### The vector index: 3 machines

About 11 vectors per page (questions and passages; sentence vectors on demand) makes about 110
billion vectors. Stored as binary codes of 1024-number vectors (Qwen3-Embedding-8B cut to 1024), with the graph that links
them, that is roughly 30 TB. Three EX63-3 machines have 46 TB of NVMe between them, for less
than the ten AX102s (3.84 TB each, €259) the July plan used. The full vectors stay on the storage
machines, which is also how a failed index machine is rebuilt on a newly rented one. **What it
costs you:** a search reads part of the index from disk rather than memory, so expect a few
tenths of a second more per search than a fully in-memory index; and while a failed index
machine is rebuilt, a third of the index is missing. A model with 512-dimension vectors halves
this part.

### Serving: inside the same 3 machines

Measured: a search costs about 0.4 CPU-seconds. 5 million searches a month is about 2 million
CPU-seconds, under one CPU core on average; busy hours run ten times the average. The three index
machines (20 cores each) have room to spare. A public search engine would be a different budget.

### The bots: 13 machines

Measured: one machine reads about 10 to 15 pages a second, the browser renders being the slow
part. Thirteen machines read about 159 pages a second, some 14 million a day. Each site still gets at
most one request per interval ([crawler.md](crawler.md)), so the bots need at least 160 different
sites in flight at any moment: this needs broad seeds (`web` scope, or many sites). Sites that
refuse the crawler stay out of the index at any budget.

## The models

Search uses two models for every page and every search, and at this size they are a large part of
the bill:

- The **embedding model** turns each passage of each page into a vector: about 2,000 tokens a page,
  so **20 trillion tokens** for 10 billion pages, embedded once. Pages of 1,000 tokens halve this.
- The **reranker** re-reads the top 20 results of every search: about 7,600 tokens a search, so
  about 38 billion tokens a month for 5 million searches.

The default is **Qwen3-Embedding-8B**, the most accurate model in our small test
([models.md](models.md)), with its vectors cut to 1024 numbers (`EMBED_TRUNCATE`) so the vector
index stays the size planned above; cutting them cost one question of thirty in that test. With
its full 4096 numbers the index and its machines would be about four times larger.

### Embedding all 10 billion pages, by model and where it runs

| Embedding model | Right passage first, our test | DeepInfra API | RunPod RTX 6000 Ada | RunPod H100 | RunPod B200 | Hetzner GEX45 | Hetzner GEX430 |
|---|---|---|---|---|---|---|---|
| BGE-M3 | 22 of 30 right first | $200,000 | $21,033 | $28,141 | $27,498 | $39,547 | $95,014 |
| Qwen3-Embedding-0.6B | 20 of 30 right first | $200,000 | $21,033 | $28,141 | $27,498 | $39,547 | $95,014 |
| Qwen3-Embedding-4B | not tested | $400,000 | $147,231 | $196,985 | $192,484 | $248,582 | $285,041 |
| Qwen3-Embedding-8B | 23 of 30 right first (24 at full size) | $200,000 | $304,979 | $408,039 | $398,716 | $508,464 | $475,068 |

DeepInfra charges by the token: $0.01 a million tokens for Qwen3-Embedding-8B, for 0.6B and for
BGE-M3, and $0.02 for 4B (the price on each model's page, 28 November 2026). BGE-M3 (0.57B parameters, 1024 numbers) is taken as fast
as the 0.6B model on a GPU. On your own GPUs the cost is GPU time: for the smaller models a rented GPU is far
cheaper than the API, for 8B the API is cheaper than any GPU we priced. RunPod's prices are its
Community Cloud prices; its Secure Cloud costs about half as much again ($1.09, $4.39 and $8.99 an hour). Hetzner's GPU servers are
rented by the month, so their figures are whole machines for the whole build.

### Reranking 5 million searches, a month

| Reranker | DeepInfra API | RunPod RTX 6000 Ada | RunPod H100 | RunPod B200 | Hetzner GEX45 | Hetzner GEX430 |
|---|---|---|---|---|---|---|
| Qwen3-Reranker-0.6B | $380 | $540 | $1,964 | $4,365 | $706 | $3,959 |
| Qwen3-Reranker-4B | $950 | $3,241 | $3,927 | $4,365 | $4,708 | $7,918 |
| Qwen3-Reranker-8B | $1,900 | $5,942 | $7,855 | $8,731 | $9,651 | $11,877 |

A reranker on your own GPUs must be on all the time and sized for the busiest hour (taken as ten
times the average, the same as for serving), so at this many searches every reranker is cheapest on the API.
A search without a reranker still works; its results come in a good order, just not the best.

### How fast each GPU embeds

The one published measurement: **36,625 tokens a second on one H100** for Qwen3-Embedding-8B (vLLM,
BF16, 500-token inputs; Baseten, updated November 2026). Every other GPU is scaled from the H100 by
its BF16 compute: an estimate, within perhaps 30%. The 0.6B model and BGE-M3 are taken as about 14.5
times and the 4B model about 2 times faster than 8B, in proportion to their size; a reranker is taken to read
as fast as the embedding model of its size.

| Where | Price | Qwen3-Embedding-8B, tokens a second per machine |
|---|---|---|
| RunPod RTX 6000 Ada | $0.74 an hour | 13,480 (est.) |
| RunPod H100 | $2.69 an hour | 36,625 (measured) |
| RunPod B200 | $5.98 an hour | 83,323 (est.) |
| Hetzner GEX45 | €214 a month | 3,555 (est.) |
| Hetzner GEX430 | €3,599 a month | 65,029 (est.) |

### How long one machine takes on its own

Embedding all 10 billion pages on a single machine of each kind. Divide by the number of machines;
the build time you choose sets how many you need.

| Embedding model | RunPod RTX 6000 Ada | RunPod H100 | RunPod B200 | Hetzner GEX45 | Hetzner GEX430 |
|---|---|---|---|---|---|
| BGE-M3 | 3 years | 1.2 years | 6 months | 12 years | 8 months |
| Qwen3-Embedding-0.6B | 3 years | 1.2 years | 6 months | 12 years | 8 months |
| Qwen3-Embedding-4B | 23 years | 8 years | 4 years | 86 years | 5 years |
| Qwen3-Embedding-8B | 47 years | 17 years | 8 years | 178 years | 10 years |

Serving a model in 8-bit (FP8) on your own GPUs is about 1.5 times faster, with little loss in
accuracy; the tables above do not count on it. B300s are the same speed as B200s for this work
(the same 16- and 8-bit compute) at a higher price. Hetzner's GEX45 and GEX430 are sold in Helsinki
only, with a one-time setup fee of about a month's price.

## Time

At 159 pages a second, 10 billion pages take about **two years** to read once: about 100 million
pages in the first week or two, and a billion in about two and a half months.

### Building faster or slower

The crawlers set the pace (each reads 10 to 15 pages a second). With the embedding model and the
reranker of the same size (Qwen3-Reranker-0.6B with BGE-M3), both on DeepInfra:

| Build time | Pages a second | Crawler machines | Machines a month | With BGE-M3 | With Qwen3-Embedding-0.6B | With Qwen3-Embedding-4B | With Qwen3-Embedding-8B |
|---|---|---|---|---|---|---|---|
| 3 years | 106 | 9 | $6,696 | $12,632 a month | $12,632 a month | $18,758 a month | $14,152 a month |
| 2 years | 159 | 13 | $7,132 | $15,846 a month | $15,846 a month | $24,749 a month | $17,366 a month |
| 1 year | 317 | 26 | $8,548 | $25,595 a month | $25,595 a month | $42,832 a month | $27,115 a month |
| 6 months | 635 | 51 | $11,271 | $44,985 a month | $44,985 a month | $78,888 a month | $46,505 a month |

A faster build costs less in all, because storage and the index (most of the machines) are rented
in full from the first month. A faster build also needs broader seeds: at a year's pace the bots
need 300 or more different sites in flight at once, since each site still gets one request a
second. And it needs DeepInfra to keep up: two years means about 320,000 tokens a second, around
the clock; six months, about 1.3 million. Agree that with DeepInfra before you start, or move part
of the work to your own GPUs.

The same rate also limits freshness. Revisiting all 10 billion pages takes as long as reading
them the first time, so at this size the index is built once and refreshed selectively: feeds,
sitemaps that say what changed, pages that changed before, and pages people actually read. It is
not refreshed every few days the way a public search engine refreshes its popular pages.

## What has to be built first

The release runs on one machine or a crawler fleet today. These are the changes from
[scaling.md](scaling.md) this example depends on, none of which is in the release yet:

1. Raw archives expire (or are not kept at all), and sentence vectors are stored as 8-bit.
2. Sentence vectors computed only for pages that appear in results.
3. A tiered vector index: binary codes on NVMe for the first pass, full vectors on the storage
   machines for re-scoring.
4. The vector index and Postgres split across machines by page.
5. The crawler's to-do list split by site across databases, with a compact "already seen" check
   instead of one row per page.
6. Refresh scheduling by how often each kind of page changes.

## What these figures do not include

- **People.** Twenty-nine machines need someone who watches them and answers when one fails. Our
  July plan expected one infrastructure engineer from about a billion pages and two to four at
  10 billion.
- VAT, and the machines' one-time setup fees.
- **Keeping the index fresh.** After the build, pages that change are embedded again: 1% of the
  index a month is about 200 billion tokens, about $2,000 a month with Qwen3-Embedding-8B on
  DeepInfra.
- **Chat, reasoning and analysis** (DeepSeek V4 Pro on DeepInfra by default), billed by the token
  as people use them.
- Heavy media processing at scale (transcribing many hours of video, reading text in images).
- **Where the text goes.** With the models on DeepInfra, page text and the company's own documents
  are sent to DeepInfra to be embedded and reranked. Run the models on your own GPUs to keep them
  in your machines.

Electricity, cooling and the machines' network traffic are part of Hetzner's monthly price for
these servers; check their current terms.

## Ways to spend less

- **A smaller model.** Qwen3-Embedding-0.6B on RunPod RTX 6000 Ada GPUs and Qwen3-Reranker-0.6B on
  DeepInfra, built over three years, come to about **$7,661 a month**, at some cost
  in accuracy (20 of 30 right first in our test, against 23 for 8B cut to 1024). Qwen3-Embedding-4B
  sits in between and was not in our test.
- **Storage on SX65-2** (4 × 16 TB disks, €84): 27 of them hold the same 864 TB for €2,268, about
  €330 a month less, but three times as many machines and no NVMe for Postgres's write log.
- **Crawlers on EX44 or AX41** (€59): about €500 a month less for thirteen, when Hetzner has them.
  Both are sold in limited batches and were unavailable on 27 November 2026.
- **512-number vectors** (cut with `EMBED_TRUNCATE`): the index fits on two EX63-3, €759 a month
  less, at some cost in accuracy ([models.md](models.md)).
- **Hetzner's server auction**: refurbished servers from about €80 a month. Prices and stock
  change daily, so they cannot be planned for, but they suit storage and crawlers.

## Getting there

Nobody starts with 29 machines. The same software runs at every size, and the bill grows with the
index:

| Pages | Machines | Per month (27 November 2026 prices) |
|---|---|---|
| About 10 million | 1 GPU machine, 1 storage machine, 1 backup box | about €506 |
| About 100 million | the same, plus 2 or 3 serving machines | about €704 to €803 |
| About 1 billion | about 12 to 15 machines | about €2,342 to €2,959 |
| 10 billion (this example) | 29 machines, plus the models | about €6,484, plus about $10,233 for the models |

The first three rows are our July plan's machines ([scaling.md](scaling.md)) at today's prices.
Check current prices in Hetzner's configurator before you budget.

## How this compares with our July plan

The July plan's 10-billion-page design ([scaling.md](scaling.md)) comes to about €10,400 to
€13,800 a month in machines at today's prices (it was €5,900 to €7,900 in July). This example's
machines come to about €6,484 through three choices, each with the cost named above:

1. **Less stored per page** (no raw archives, sentence vectors on demand): 9 storage machines
   instead of 16.
2. **Serving sized for a company's own staff**, not the public: 3 index machines instead of 12
   to 20, and the models on DeepInfra instead of 6 to 10 GPU machines.
3. **A two-year build** with 13 crawler machines.
