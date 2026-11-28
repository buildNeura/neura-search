# Example: a 10-billion-page search brain on about $7,500 a month

A worked example of what it takes for one company to run Neura Search over 10 billion web pages
plus its own knowledge, on rented machines, for about $7,500 a month.

**Read this first.** This is an estimate, built from measurements on our own index (tens of
thousands of pages) and from Hetzner's list prices of 27 November 2026. Nobody has run Neura Search at
this size. The release you can install today runs on one machine, or one machine plus as many
crawler machines as you like. Reaching 10 billion pages on this budget also needs the six changes
listed in [What has to be built first](#what-has-to-be-built-first). The $7,500 pays for machines,
not for the people who run them.

## The company in this example

- It wants its own index of the public web, up to 10 billion pages, next to its own documents,
  email, tickets and research.
- A few thousand staff use it for research: up to about **5 million searches a month**. This is
  the assumption that matters most. A public search engine serving millions of strangers needs
  far more serving machines; a company's own staff do not.
- It is in no hurry: the index fills over **two to three years** (see [Time](#time)).
- It runs on Hetzner dedicated servers in Germany or Finland. Prices are Hetzner's list prices
  of 27 November 2026, read from its configurator pages: before VAT, including each server's
  IPv4 address, converted at $1.10 per euro.

## The machines

| Machines | Count | Each, per month | Per month | What they do |
|---|---|---|---|---|
| SX135-2 (12 cores, 128 GB, 8 × 16 TB disks, 2 × 1.92 TB NVMe) | 9 | €289.00 | €2,601 | Postgres, object storage, the stored text and the on-disk copy of the vectors |
| EX63-3 (20 cores, 192 GB, 4 × 3.84 TB NVMe) | 3 | €759.00 | €2,277 | The vector index on fast disk, and serving searches |
| GEX45 (one 24 GB NVIDIA RTX PRO 4000 Blackwell GPU, 64 GB) | 4 | €214.00 | €856 | Embedding new pages, reranking, speech to text |
| AX42 (8 cores, 64 GB, NVMe) | 10 | €99.00 | €990 | The bots: Firecrawl and crawler processes |
| AX42, for monitoring and as a spare crawler | 1 | €99.00 | €99 | Monitoring and load balancing; takes over from a crawler that fails |
| BX11 (1 TB backup storage) | 2 | €3.20 | €6 | Off-machine copies of the company's own data |
| **Total** | **29** | | **€6,829 ≈ $7,512** | |

Call it $7,500 a month, plus about €3,800 of one-time setup fees.

At Hetzner's July 2026 prices this example came to about $4,500 a month (with ten AX102 and seven
22 TB SX135, the cheapest choices then). Since then the AX102
went from €122.30 to €259, the AX42 from €57.30 to €99, and the SX135 from €204 with 22 TB disks
to €289 with 16 TB disks (€449 with 22 TB); the GEX44 GPU server was replaced by the GEX45 at
€214. Prices like these move: check Hetzner's configurator before you budget, and see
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
billion vectors. Stored as binary codes of a 1024-dimension model, with the graph that links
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

### GPUs: 4 machines

At about 2,000 tokens to embed per page (some 11 passages), the crawl below brings in 18 to 26
billion tokens a day. With the bundled BGE-M3, embedding costs about $0.78 per billion tokens on
a small GPU (RunPod's published benchmark), and four GPUs of this class keep up, with reranking 5
million searches a month (about two a second) in what is left. Qwen3-Embedding-0.6B is somewhat
heavier: one GPU of this class embeds about 2.2 million pages a day with it (estimate), so four
keep up with the slower end of the crawl and a fifth covers the faster end. Heavy media work at
scale (transcribing many hours of video, reading text in images) needs more GPUs and is not
included.

### Which embedding model these GPUs can run

The four GPUs assume a model of about 0.6 billion parameters: BGE-M3 (bundled) or
Qwen3-Embedding-0.6B. A larger model does more work for every passage of every page:

| Model | Work per page | GPU time for 10B pages | Whole stack, built over two years |
|---|---|---|---|
| BGE-M3 or Qwen3-Embedding-0.6B | 1× | about $16,000 to $21,000 | this example, about $7,500 a month |
| Qwen3-Embedding-4B | about 7× | about $161,000 to $244,000 | about $13,900 to $18,800 a month |
| Qwen3-Embedding-8B | about 14.5× | about $305,000 to $463,000 | about $19,900 to $26,700 a month |

Qwen3-Embedding-8B found the right passage most often in our small test ([models.md](models.md)).
What it costs at this size, provider by provider, is worked out in
[Using Qwen3-Embedding-8B instead](#using-qwen3-embedding-8b-instead).

### The bots: 10 machines

Measured: one machine reads about 10 to 15 pages a second, the browser renders being the slow
part. Ten machines read 100 to 150 pages a second, 9 to 13 million a day. Each site still gets at
most one request per interval ([crawler.md](crawler.md)), so the bots need at least 150 different
sites in flight at any moment: this needs broad seeds (`web` scope, or many sites). Sites that
refuse the crawler stay out of the index at any budget.

## Time

At 100 to 150 pages a second, 10 billion pages take about **2.1 to 3.2 years** to read once:
about 100 million pages in the first one to two weeks, and a billion in three to four months.

### Building faster

The crawlers set the pace (each reads 10 to 15 pages a second); past about 14 million pages a day
the four GPUs need help too (each embeds about 3.6 million pages a day with BGE-M3, an estimate).
Everything else stays as above:

| Build time | Pages a second | Crawler machines | GEX45 | Per month | Whole build |
|---|---|---|---|---|---|
| 3 years | 106 | 9 | 4 | $7,403 | $267k |
| 2½ years | 127 | 11 | 4 | $7,621 | $229k |
| 2 years | 159 | 13 | 4 | $7,839 | $188k |
| 18 months | 212 | 17 | 6 | $8,745 | $157k |
| 1 year | 317 | 26 | 8 | $10,196 | $122k |
| 6 months | 635 | 51 | 16 | $14,802 | $89k |

A faster build costs less in all, because storage and the index (about two-thirds of the bill)
are rented in full from the first month, so every extra month costs about $5,500 whatever the
speed. The slow build gets cheaper by renting storage and index machines as the index grows
instead of all at once. A faster build also needs broader seeds: at a year's pace the bots need
300 or more different sites in flight at once, since each site still gets one request a second.

### Big GPUs by the hour: B200 and B300

Embedding new pages is batch work, so it can run on a large GPU rented by the hour (RunPod bills
by the second), with one GEX45 kept on for searches and reranking. B200 and B300 have the same
16- and 8-bit compute (about 2,250 TFLOPS in BF16); the B300's extra speed is in 4-bit math,
which embedding does not use. Each embeds about 84 million pages a day with BGE-M3 (estimate).

| Build time | GPU hours a day | Per month, with a B200 | Per month, with a B300 | Per month, with GEX45s |
|---|---|---|---|---|
| 3 years | 2.6 | $7,170 | $7,246 | $7,403 |
| 2 years | 3.9 | $7,842 | $7,955 | $7,839 |
| 1 year | 7.8 | $9,966 | $10,194 | $10,196 |
| 6 months | 15.6 | $14,106 | $14,561 | $14,802 |

(RunPod community cloud: B200 $5.98 an hour, B300 $6.94.) At this model size the difference is
within the error of the estimates: the GEX45s keep everything with one provider at a fixed price,
the B200 hours need no extra machines when you speed up. The B300 costs more for the same work.
Big GPUs matter for big models: see [Using Qwen3-Embedding-8B instead](#using-qwen3-embedding-8b-instead).

### Six months, on B200 or B300

The whole index in six months means about 635 pages a second: 51 crawler machines, with the
storage, index, monitoring and backup machines above, about $11,000 a month for everything but
the GPUs. Totals include Hetzner's one-time setup fees (about $5,700).

With BGE-M3 (this example's model), embedding takes about 15.6 hours of one big GPU a day, plus
one GEX45 kept on for searches:

| GPU on RunPod | Per month | Six months in all |
|---|---|---|
| B200, community cloud | about $14,100 | about $90,000 |
| B300, community cloud | about $14,600 | about $93,000 |
| B200, secure cloud | about $15,500 | about $99,000 |
| B300, secure cloud | about $16,200 | about $103,000 |

With Qwen3-Embedding-8B, the GPUs become most of the bill: about 66,700 GPU-hours, so about 15
B200s or B300s running for the whole six months:

| GPU on RunPod | Per month | Six months in all | In FP8 |
|---|---|---|---|
| B200, community cloud | about $77,500 | about $471,000 | about $338,000 |
| B300, community cloud | about $88,200 | about $535,000 | about $380,000 |
| B200, secure cloud | about $111,000 | about $671,000 | about $472,000 |
| B300, secure cloud | about $128,000 | about $771,000 | about $538,000 |

In both cases the B300 costs 14 to 16% more for the same work. Fifteen B200s for half a year are
not guaranteed on the community cloud; ask RunPod about reserved capacity. At this pace the bots
need 640 or more different sites in flight at once.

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

## What the $7,500 does not include

- **People.** Twenty-nine machines need someone who watches them and answers when one fails. Our
  July plan expected one infrastructure engineer from about a billion pages and two to four at
  10 billion.
- VAT, and the one-time setup fees (about €3,800 for these machines).
- A large chat model of your own beyond what fits next to the other work on the GPUs. A hosted
  model is billed by its provider.
- Heavy media processing at scale (see above).

Electricity, cooling and the machines' network traffic are part of Hetzner's monthly price for
these servers; check their current terms.

## Ways to spend less

Each of these trades something away; together they come to about €1,500 a month (to about
€5,300, or $5,850):

- **Storage on SX65-2** (4 × 16 TB disks, €84): 27 of them hold the same 864 TB for €2,268, about
  €330 a month less, but three times as many machines and no NVMe for Postgres's write log.
- **Crawlers on EX44 or AX41** (€59): €400 a month less for ten, when Hetzner has them. Both are
  sold in limited batches and were unavailable on 27 November 2026.
- **512-number vectors** (Qwen3-Embedding-0.6B, cut with `EMBED_TRUNCATE`): the index fits on two
  EX63-3, €759 a month less, at some cost in accuracy ([models.md](models.md)).
- **Hetzner's server auction**: refurbished servers from about €80 a month. Prices and stock
  change daily, so they cannot be planned for, but they suit storage and crawlers.

## Using Qwen3-Embedding-8B instead

Qwen3-Embedding-8B was the most accurate model in our small test ([models.md](models.md)), and it
is about 14.5 times the work of a 0.6B model per page. At 10 billion pages, that turns embedding
from a small line into the largest cost of the whole install. This section works it out with the
GPU prices of November 2026 (Hetzner's GPU list and RunPod's pricing page, before VAT, $1.10 per
euro).

### The workload

- About 2,000 tokens to embed per page: some 11 passages of about 180 tokens (our measured
  passages average 258 tokens; titles and short passages bring the average down).
- 10 billion pages × 2,000 tokens = **20 trillion tokens**, embedded once. Costs move in step
  with this: pages of 1,000 tokens halve them, pages of 3,000 add half.
- Vectors cut to 1024 numbers (`EMBED_TRUNCATE`) keep the index the size planned above; cutting
  them does not make embedding cheaper.

### How fast each GPU embeds

The one published measurement: **36,625 tokens a second on one H100** (vLLM, BF16, 500-token
inputs; Baseten, updated November 2026). An independent paper measured 29,262 on an H100 at
512-token inputs. Every other GPU below is scaled from the H100 by its BF16 compute: an estimate,
within perhaps 30%. Serving the model in 8-bit (FP8) is about 1.5 times faster (Baseten measured
1.6 times with its own engine), with little loss in accuracy.

| Provider | Offer | GPU | Price | Tokens a second (per machine) | GPU time for 10B pages | With FP8 |
|---|---|---|---|---|---|---|
| RunPod | RTX 6000 Ada, community cloud | RTX 6000 Ada, 48 GB | $0.74 an hour | 13,480 (est.) | $305k | $203k |
| RunPod | RTX 4090, community cloud | RTX 4090, 24 GB | $0.34 an hour | 6,110 (est.) | $309k | $206k |
| RunPod | L40S, community cloud | L40S, 48 GB | $0.79 an hour | 13,406 (est.) | $327k | $218k |
| RunPod | B200, community cloud | B200, 180 GB | $5.98 an hour | 83,323 (est.) | $399k | $266k |
| RunPod | H100 SXM, community cloud | H100 SXM, 80 GB | $2.69 an hour | 36,625 | $408k | $272k |
| Hetzner | GEX430 | 4 × RTX PRO 6000 Blackwell Max-Q, 4 × 96 GB | €3,599 a month | 65,029 (est.) | $463k | $309k |
| RunPod | B300, community cloud | B300, 288 GB | $6.94 an hour | 83,323 (est.) | $463k | $308k |
| Hetzner | GEX45 | RTX PRO 4000 Blackwell SFF, 24 GB | €214 a month | 3,555 (est.) | $504k | $336k |
| Hetzner | GEX63 | RTX PRO 6000 Blackwell Max-Q, 96 GB | €999 a month | 16,257 (est.) | $514k | $343k |
| RunPod | B200, secure cloud | B200, 180 GB | $8.99 an hour | 83,323 (est.) | $599k | $400k |
| RunPod | H100 SXM, secure cloud | H100 SXM, 80 GB | $4.39 an hour | 36,625 | $666k | $444k |
| RunPod | B300, secure cloud | B300, 288 GB | $10.49 an hour | 83,323 (est.) | $699k | $466k |

"GPU time" is what the whole index costs to embed on that offer, however many machines share
the work. Hetzner's GEX45, GEX63 and GEX430 are sold in Helsinki only, and each Hetzner GPU server
has a one-time setup fee of about a month's price.

### Time and money a month

The total GPU time hardly changes with speed: building faster means more GPUs at once, and more
crawler machines to bring the pages in (each reads 10 to 15 pages a second). "Rest of the stack"
is the storage, index, spare and backup machines of this example plus the crawlers.

On RunPod's community cloud, RTX 6000 Ada (the lowest cost):

| Build time | Pages a second | Crawler machines | GPUs | GPUs a month | Rest of the stack a month | Total a month | Whole build |
|---|---|---|---|---|---|---|---|
| 30 months | 127 | 11 | 19 | $10,264 | $6,680 | **$16,943** | $508k |
| 24 months | 159 | 13 | 24 | $12,965 | $6,897 | **$19,862** | $477k |
| 12 months | 317 | 26 | 48 | $25,930 | $8,313 | **$34,243** | $411k |
| 6 months | 635 | 51 | 95 | $51,319 | $11,036 | **$62,355** | $374k |

All on Hetzner, with GEX430 servers (four GPUs each; setup fees included in the whole build):

| Build time | Pages a second | Crawler machines | GEX430 | GPUs a month | Rest of the stack a month | Total a month | Whole build |
|---|---|---|---|---|---|---|---|
| 30 months | 127 | 11 | 4 | $15,836 | $6,680 | **$22,515** | $691k |
| 24 months | 159 | 13 | 5 | $19,795 | $6,897 | **$26,692** | $660k |
| 12 months | 317 | 26 | 10 | $39,589 | $8,313 | **$47,902** | $614k |
| 6 months | 635 | 51 | 20 | $79,178 | $11,036 | **$90,214** | $620k |

On RunPod's secure cloud, H100 SXM (its own data centres):

| Build time | Pages a second | Crawler machines | GPUs | GPUs a month | Rest of the stack a month | Total a month | Whole build |
|---|---|---|---|---|---|---|---|
| 30 months | 127 | 11 | 7 | $22,433 | $6,680 | **$29,113** | $873k |
| 24 months | 159 | 13 | 9 | $28,842 | $6,897 | **$35,740** | $858k |
| 12 months | 317 | 26 | 18 | $57,685 | $8,313 | **$65,998** | $792k |
| 6 months | 635 | 51 | 35 | $112,164 | $11,036 | **$123,200** | $739k |

On B200 and B300 (RunPod, billed by the second, so the GPU count is an average; storage, index
and crawlers as above). Baseten measured 121,443 tokens a second on one B200 in FP8 with its own
engine, so the FP8 figures may be conservative:

| Offer | Price | GPU time for 10B pages | 2 years: GPUs, per month | 1 year: GPUs, per month | 6 months: GPUs, per month |
|---|---|---|---|---|---|
| B200, community cloud | $5.98 an hour | $399k (FP8 $266k) | 3.8, $23,511 | 7.6, $41,540 | 15.2, $77,488 |
| B300, community cloud | $6.94 an hour | $463k (FP8 $308k) | 3.8, $26,178 | 7.6, $46,874 | 15.2, $88,156 |
| B200, secure cloud | $8.99 an hour | $599k (FP8 $400k) | 3.8, $31,873 | 7.6, $58,264 | 15.2, $110,937 |
| B300, secure cloud | $10.49 an hour | $699k (FP8 $466k) | 3.8, $36,040 | 7.6, $66,598 | 15.2, $127,606 |

Four B200s do the work of about two dozen RTX 6000 Ada, which is simpler to run; per page they
cost about a third more on the community cloud. The B300 is the same speed for this work at a
higher price.

### Cheaper ways to use it

| Choice | GPU time for 10B pages | Total a month over two years |
|---|---|---|
| Qwen3-Embedding-8B | $305k to $463k | $19,862 to $26,692 |
| Qwen3-Embedding-8B in FP8 | $203k to $309k | $15,541 to $22,733 |
| Qwen3-Embedding-4B | $161k to $244k | $13,920 to $18,774 |
| BGE-M3 or Qwen3-Embedding-0.6B (this example) | about $16k to $21k | about $7,500 |

(Ranges: RunPod RTX 6000 Ada community cloud to Hetzner GEX430.)

The other way to use the 8B model is at a smaller size: a company's own knowledge plus a web
slice of up to about ten million pages. That is about 20 billion tokens, which one Hetzner GEX63
(€999 a month) embeds in about two weeks and one GEX45 (€214 a month) in about two months; after
that, one GPU keeps up.

### Not in these figures

- After the build, pages that change must be embedded again: re-embedding 1% of the index a month
  is about six RTX 6000 Ada, some $3,000 a month.
- With GPUs at RunPod and the index at Hetzner, page text goes out and vectors come back: about
  80 TB of text (a quarter of that compressed) and, at 1024 numbers in 16-bit, about 225 TB of
  vectors over the build. Hetzner does not charge for this traffic; check RunPod's terms.
- RunPod's community cloud runs on hosts RunPod does not own. Nothing guarantees two dozen
  identical GPUs for two years; for a job that long, ask RunPod about reserved capacity, or plan
  for the secure cloud's prices.
- People, VAT, and Hetzner setup fees beyond the GEX430 rows.

## Getting there

Nobody starts with 29 machines. The same software runs at every size, and the bill grows with the
index:

| Pages | Machines | Per month (27 November 2026 prices) |
|---|---|---|
| About 10 million | 1 GPU machine, 1 storage machine, 1 backup box | about €506 |
| About 100 million | the same, plus 2 or 3 serving machines | about €704 to €803 |
| About 1 billion | about 12 to 15 machines | about €2,342 to €2,959 |
| 10 billion (this example) | 29 machines | about €6,829 |

The first three rows are our July plan's machines ([scaling.md](scaling.md)) at today's prices.
Check current prices in Hetzner's configurator before you budget.

## How this compares with our July plan

The July plan's 10-billion-page design ([scaling.md](scaling.md)) comes to about €10,400 to
€13,800 a month at today's prices (it was €5,900 to €7,900 in July). This example comes in at about
€6,830 ($7,500) through three choices, each with the cost named above:

1. **Less stored per page** (no raw archives, sentence vectors on demand): 9 storage machines
   instead of 16.
2. **Serving sized for a company's own staff**, not the public: 3 index machines instead of 12
   to 20, and 4 GPUs instead of 6 to 10.
3. **A slower build** with 10 crawler machines: two to three years to fill.
