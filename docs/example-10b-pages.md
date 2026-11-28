# Example: a 10-billion-page search brain on about $4,500 a month

A worked example of what it takes for one company to run Neura Search over 10 billion web pages
plus its own knowledge, on rented machines, for about $4,500 a month.

**Read this first.** This is an estimate, built from measurements on our own index (tens of
thousands of pages) and from Hetzner's list prices of July 2026. Nobody has run Neura Search at
this size. The release you can install today runs on one machine, or one machine plus as many
crawler machines as you like. Reaching 10 billion pages on this budget also needs the six changes
listed in [What has to be built first](#what-has-to-be-built-first). The $4,500 pays for machines,
not for the people who run them.

## The company in this example

- It wants its own index of the public web, up to 10 billion pages, next to its own documents,
  email, tickets and research.
- A few thousand staff use it for research: up to about **5 million searches a month**. This is
  the assumption that matters most. A public search engine serving millions of strangers needs
  far more serving machines; a company's own staff do not.
- It is in no hurry: the index fills over **two to three years** (see [Time](#time)).
- It runs on Hetzner dedicated servers in Germany or Finland. Prices exclude VAT and are converted
  at $1.09 per euro, the rate our July plan used.

## The machines

| Machines | Count | Each, per month | Per month | What they do |
|---|---|---|---|---|
| SX135 (12 cores, 128 GB, 8 × 22 TB disks) | 7 | €204.00 | €1,428 | Postgres, object storage, the stored text and the on-disk copy of the vectors |
| AX102 (128 GB, 3.84 TB NVMe) | 10 | €122.30 | €1,223 | The vector index on fast disk, and serving searches |
| GEX44 (one 20 GB NVIDIA GPU, 64 GB) | 4 | €184.00 | €736 | Embedding new pages, reranking, speech to text |
| AX42 (64 GB, NVMe) | 10 | €57.30 | €573 | The bots: Firecrawl and crawler processes |
| Spares and monitoring (1 × AX102, 1 × AX42) | 2 | | €180 | A machine ready when one fails; monitoring and load balancing |
| BX11 (1 TB backup storage) | 2 | €3.20 | €6 | Off-machine copies of the company's own data |
| **Total** | **35** | | **€4,146 ≈ $4,520** | |

Call it $4,500 a month. (Hetzner has since replaced the GEX44 with the GEX45, a 24 GB RTX PRO
4000 Blackwell card at €214 a month; four of those bring the total to about $4,650.) Keep some room beside it for price changes, one-time setup fees and the
next machine you will want.

## How the numbers come out

### Storage: about 86 KB per page, 7 storage machines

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

10 billion pages × 86 KB ≈ 860 TB. An SX135 holds about 132 TB once its disks are protected
against two failures (RAID 6), so 7 machines (about 924 TB) are needed. **What it costs you:**
with no raw archive, re-reading a page means fetching it again, and the original page is not
available from your index.

### The vector index: 10 machines

About 11 vectors per page (questions and passages; sentence vectors on demand) makes about 110
billion vectors. Stored as binary codes of a 1024-dimension model, with the graph that links
them, that is roughly 30 TB. Ten AX102 machines have 38 TB of NVMe between them. The full vectors
stay on the storage machines, which is also how a failed index machine is rebuilt. **What it
costs you:** a search reads part of the index from disk rather than memory, so expect a few
tenths of a second more per search than a fully in-memory index. A model with 512-dimension
vectors halves this part.

### Serving: inside the same 10 machines

Measured: a search costs about 0.4 CPU-seconds. 5 million searches a month is about 2 million
CPU-seconds, under one CPU core on average; busy hours run ten times the average. The ten index
machines (16 cores each) have room to spare. A public search engine would be a different budget.

### GPUs: 4 machines

One GEX44 embeds roughly 2.5 to 7 million pages a day. The crawl below brings in 9 to 13 million
pages a day, so four GPUs keep up, and reranking 5 million searches a month (about two a second)
fits in what is left. Heavy media work at scale (transcribing many hours of video, reading text
in images) needs more GPUs and is not included.

### Which embedding model these GPUs can run

The four GPUs assume a model of about 0.6 billion parameters: BGE-M3 (bundled) or
Qwen3-Embedding-0.6B. A larger model does more work for every passage of every page. At about
2,000 tokens to embed per page (some 11 passages), 10 billion pages are about 20 trillion tokens.

| Model | Work per page | GPU time for 10B pages | Whole stack, built over two years |
|---|---|---|---|
| BGE-M3 or Qwen3-Embedding-0.6B | 1× | about $21,000 | this example, about $4,500 a month |
| Qwen3-Embedding-4B | about 7× | about $160,000 to $240,000 | about $10,500 to $14,000 a month |
| Qwen3-Embedding-8B | about 14.5× | about $305,000 to $460,000 | about $17,000 to $23,500 a month |

How the 8B row was worked out (prices of November 2026, before VAT, $1.09 per euro):

- Speed: about 36,600 tokens a second on one H100 (vLLM, BF16, 500-token inputs, as published
  by Baseten). Other GPUs are scaled from it by their BF16 compute, an estimate within perhaps
  30%; an independent paper measured 29,300 on an H100, which would add a quarter to the costs.
- Cheapest GPU time: RunPod's community cloud with RTX 6000 Ada (48 GB, $0.74 an hour, about
  13,500 tokens a second each) or RTX 4090 ($0.34, about 6,100): about $305,000 for the whole
  index. Hetzner's GEX430 (four RTX PRO 6000 Blackwell Max-Q, €3,599 a month, Helsinki) comes to
  about $460,000, H100s on RunPod's secure cloud to about $665,000.
- Two years means about 24 RTX 6000 Ada (or 5 GEX430) running throughout, beside the rest of
  the stack. One year doubles the GPUs and needs about 26 crawler machines: about $30,500 to
  $44,000 a month. The total GPU time hardly changes with speed; only how many run at once.
- Serving the model in 8-bit (FP8) is about 1.5 times faster, so about a third cheaper.
- Not included: Hetzner setup fees (a month's price per GPU server), moving the page text to
  RunPod and the vectors back, and, after the build, re-embedding pages that change (re-embedding
  1% of the index a month is about six RTX 6000 Ada, some $3,000 a month).

So at 10 billion pages, choose a 0.6B-class model. Qwen3-Embedding-8B suits an install the size
of one company's knowledge plus a web slice of up to about ten million pages: one GPU server
(Hetzner GEX45 or GEX63) fills that in weeks and then keeps up. Its vectors can be cut to 1024
numbers (`EMBED_TRUNCATE`), so the index stays the size planned here. Measured speed and accuracy
of these models: [models.md](models.md).

### The bots: 10 machines

Measured: one machine reads about 10 to 15 pages a second, the browser renders being the slow
part. Ten machines read 100 to 150 pages a second, 9 to 13 million a day. Each site still gets at
most one request per interval ([crawler.md](crawler.md)), so the bots need at least 150 different
sites in flight at any moment: this needs broad seeds (`web` scope, or many sites). Sites that
refuse the crawler stay out of the index at any budget.

## Time

At 100 to 150 pages a second, 10 billion pages take about **2.1 to 3.2 years** to read once.
Twice the crawler machines halves that, as long as the GPUs keep up, for about $630 a month
more.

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

## What the $4,500 does not include

- **People.** Thirty-five machines need someone who watches them and answers when one fails. Our
  July plan expected one infrastructure engineer from about a billion pages and two to four at
  10 billion.
- VAT, and one-time setup fees for some machines.
- A large chat model of your own beyond what fits next to the other work on the GPUs. A hosted
  model is billed by its provider.
- Heavy media processing at scale (see above).

Electricity, cooling and the machines' network traffic are part of Hetzner's monthly price for
these servers; check their current terms.

## Getting there

Nobody starts with 35 machines. The same software runs at every size, and the bill grows with the
index:

| Pages | Machines | Per month (July 2026 prices) |
|---|---|---|
| About 10 million | 1 GPU machine, 1 storage machine, 1 backup box | about €391 |
| About 100 million | the same, plus 2 or 3 serving machines | about €510 to €560 |
| About 1 billion | about 12 to 15 machines | about €1,450 to €1,750 |
| 10 billion (this example) | 35 machines | about €4,146 |

The first three rows are our July plan ([scaling.md](scaling.md)). Check current prices in
Hetzner's configurator before you budget.

## How this compares with our July plan

The July plan put 10 billion pages at about €5,900 to €7,900 a month in machines. This example
comes in at about $4,500 through three choices, each with the cost named above:

1. **Less stored per page** (no raw archives, sentence vectors on demand): 7 storage machines
   instead of 12.
2. **Serving sized for a company's own staff**, not the public: 10 index machines instead of 12
   to 20, and 4 GPUs instead of 6 to 10.
3. **A slower build** with 10 crawler machines: two to three years to fill.
