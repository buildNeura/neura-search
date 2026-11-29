"""What a 10-billion-page Neura Search costs, by embedding model, reranker, where they run and build time.

    python3 tools/cost_model.py            # the tables in docs/example-10b-pages.md
    python3 tools/cost_model.py --json     # the data the price picker on site/index.html uses

CONFIRMED: every price. Each is a list price read on 28 November 2026, before VAT: Hetzner's own dollar
price list (machine plus one IPv4 address), DeepInfra's price on each model's page, RunPod's Community
Cloud price. One GPU speed is a published measurement: Qwen3-Embedding-8B on an H100, 36,625 tokens a
second (vLLM, BF16, 500-token inputs; Baseten).

HYPOTHESIS: every other GPU speed. The other GPUs are scaled from the H100 by their BF16 compute; the
smaller models are taken as faster in proportion to their size (0.6B about 14.5 times, the ratio we
measured on one laptop; 4B about 2 times); BGE-M3 (0.57B) is taken as fast as the 0.6B model; a reranker
is taken to read as fast as the embedding model of its size. None of these was measured on the GPU named.
confirmed() says which choices rest only on confirmed prices and the one measurement.

ASSUMED, the example's own inputs: 2,000 tokens a page, 5 million searches a month, 380 tokens a
reranked passage, a busiest hour of ten times the average. Nobody has run an install of this size.
"""
from __future__ import annotations

import json
import math
import sys

PAGES = 10_000_000_000
TOKENS_PER_PAGE = 2_000
EMBED_TOKENS = PAGES * TOKENS_PER_PAGE                 # 20 trillion
SEARCHES_A_MONTH = 5_000_000
RERANK_TOKENS_PER_SEARCH = 20 * 380                    # top 20 passages, ~300 tokens each + the model's template
RERANK_TOKENS_A_MONTH = SEARCHES_A_MONTH * RERANK_TOKENS_PER_SEARCH
PEAK = 10                                              # searches at the busiest hour, against the average
HOURS_A_MONTH = 730
SECONDS_A_MONTH = HOURS_A_MONTH * 3600

# Hetzner, a month: (euros, dollars, one-time setup in euros), each with one IPv4 address, as listed.
HETZNER = {
    "SX135-2": (289.00, 339.00, 144),     # 8 x 16 TB disks, 2 x 1.92 TB NVMe, 128 GB
    "EX63-3": (759.00, 894.00, 379),      # 20 cores, 192 GB, 4 x 3.84 TB NVMe
    "AX42": (99.00, 119.00, 49),          # 8 cores, 64 GB
    "GEX45": (214.00, 249.00, 209),       # one 24 GB GPU
    "GEX430": (3_599.00, 4_199.00, 3_599),  # four 96 GB GPUs
    "BX11": (3.20, 4.00, 0),              # 1 TB backup storage
}
PAGE_KB = 86                                           # stored per page, in the design docs/example-10b-pages.md describes
STORAGE_TB_EACH = 96                                   # an SX135-2 in RAID 6
STORAGE_FILL = 0.9                                     # keep a tenth of the disks free
STORAGE_MACHINES = math.ceil(PAGES * PAGE_KB / 1e9 / (STORAGE_TB_EACH * STORAGE_FILL))   # 10
INDEX_MACHINES = 3
CRAWL_PAGES_A_SECOND_EACH = 12.2                       # measured 10 to 15 on one machine
CRAWLERS = {6: 51, 12: 26, 24: 13, 36: 9}              # crawler machines, by months to build
SPEECH_GPU = HETZNER["GEX45"][1]                       # one GEX45 kept on for speech to text


def machines(months: int) -> list[tuple[str, str, int]]:
    """Every rented machine but the model GPUs: (what it does, model, how many)."""
    return [("Postgres, object storage, stored text, the on-disk copy of the vectors", "SX135-2", STORAGE_MACHINES),
            ("The vector index on fast disk, and serving searches", "EX63-3", INDEX_MACHINES),
            ("The bots: Firecrawl and crawler processes", "AX42", CRAWLERS[months]),
            ("Monitoring and load balancing; a spare crawler", "AX42", 1),
            ("Speech to text", "GEX45", 1),
            ("Off-machine copies of the company's own data", "BX11", 2)]

MODELS = ["bge-m3", "0.6B", "4B", "8B"]                # embedding models; "bge-m3" is BAAI/bge-m3
RERANKERS = ["0.6B", "4B", "8B"]                       # Qwen3-Reranker sizes
SPEED = {"bge-m3": 14.5, "0.6B": 14.5, "4B": 14.5 / 7, "8B": 1.0}   # how much faster than 8B
ACCURACY = {"bge-m3": "22 of 30 right first", "0.6B": "20 of 30 right first", "4B": "not tested",
            "8B": "23 of 30 right first (24 at full size)"}
NAMES = {"bge-m3": "BGE-M3", "0.6B": "Qwen3-Embedding-0.6B", "4B": "Qwen3-Embedding-4B", "8B": "Qwen3-Embedding-8B"}

# Where a model runs. thr8b = Qwen3-Embedding-8B tokens a second on one machine; est = estimated.
OFFERS = {
    "deepinfra": {"name": "DeepInfra API", "kind": "api"},
    "rp-6000ada": {"name": "RunPod RTX 6000 Ada", "kind": "hourly", "price": 0.74, "thr8b": 13_480, "est": True},
    "rp-h100": {"name": "RunPod H100", "kind": "hourly", "price": 2.69, "thr8b": 36_625, "est": False},
    "rp-b200": {"name": "RunPod B200", "kind": "hourly", "price": 5.98, "thr8b": 83_323, "est": True},
    "gex45": {"name": "Hetzner GEX45", "kind": "monthly", "price": HETZNER["GEX45"][1], "thr8b": 3_555, "est": True},
    "gex430": {"name": "Hetzner GEX430", "kind": "monthly", "price": HETZNER["GEX430"][1], "thr8b": 65_029, "est": True},
}
# DeepInfra list prices on each model's page, dollars a million tokens, read 28 November 2026.
API_EMBED = {"bge-m3": 0.01, "0.6B": 0.01, "4B": 0.02, "8B": 0.01}
API_RERANK = {"0.6B": 0.01, "4B": 0.025, "8B": 0.05}

# Everything but the GPUs (storage, vector index, serving, bots, monitoring, backup), dollars a month, by build time.
BUILDS = {m: sum(HETZNER[k][1] * n for _w, k, n in machines(m) if k != "GEX45") for m in CRAWLERS}

DEFAULT = {"embed": "8B", "embed_on": "deepinfra", "rerank": "8B", "rerank_on": "deepinfra", "months": 24}


def confirmed(embed: str, embed_on: str, rerank: str | None, rerank_on: str) -> bool:
    """True when a plan rests only on confirmed list prices and the one published speed measurement."""
    e = OFFERS[embed_on]["kind"] == "api" or (embed == "8B" and not OFFERS[embed_on]["est"])
    r = (not rerank) or OFFERS[rerank_on]["kind"] == "api"
    return e and r


def embed_total(model: str, on: str, months: int) -> float:
    """Dollars to embed all 10 billion pages once."""
    o = OFFERS[on]
    if o["kind"] == "api":
        return EMBED_TOKENS / 1e6 * API_EMBED[model]
    thr = o["thr8b"] * SPEED[model]
    if o["kind"] == "hourly":
        return EMBED_TOKENS / thr / 3600 * o["price"]
    machines = math.ceil(EMBED_TOKENS / (thr * months * SECONDS_A_MONTH))
    return machines * o["price"] * months


def rerank_month(model: str | None, on: str) -> float:
    """Dollars a month to rerank 5 million searches."""
    if not model:
        return 0.0
    o = OFFERS[on]
    if o["kind"] == "api":
        return RERANK_TOKENS_A_MONTH / 1e6 * API_RERANK[model]
    need = RERANK_TOKENS_A_MONTH / SECONDS_A_MONTH * PEAK
    machines = math.ceil(need / (o["thr8b"] * SPEED[model]))
    return machines * (o["price"] * HOURS_A_MONTH if o["kind"] == "hourly" else o["price"])


def plan(embed: str, embed_on: str, rerank: str | None, rerank_on: str, months: int) -> dict:
    e = embed_total(embed, embed_on, months)
    parts = {"machines": BUILDS[months], "speech": SPEECH_GPU, "embedding": e / months,
             "reranking": rerank_month(rerank, rerank_on)}
    a_month = sum(parts.values())
    return {"parts": parts, "a_month": a_month, "in_all": a_month * months, "embed_in_all": e}


def usd(v: float) -> str:
    return f"${v:,.0f}"


def tables() -> str:
    out = []
    d = plan(**DEFAULT)
    out.append("| Machines | Count | Each, a month | A month | What they do |")
    out.append("|---|---|---|---|---|")
    te = tu = tn = ts = 0
    for what, k, n in machines(24):
        e, u, setup = HETZNER[k]
        te, tu, tn, ts = te + e * n, tu + u * n, tn + n, ts + setup * n
        out.append(f"| {k} | {n} | €{e:,.2f} / ${u:,.2f} | €{e * n:,.0f} / ${u * n:,.0f} | {what} |")
    out.append(f"| **Total** | **{tn}** | | **€{te:,.0f} / ${tu:,.0f}** | |")
    out.append(f"One-time setup fees: €{ts:,}.\n")
    out.append(f"Default (Qwen3-Embedding-8B and Qwen3-Reranker-8B on DeepInfra, built in two years): "
               f"{usd(d['a_month'])} a month, {usd(d['in_all'])} in all.\n")
    out.append("| Embedding model | " + " | ".join(OFFERS[k]["name"] for k in OFFERS) + " |")
    out.append("|---|" + "---|" * len(OFFERS))
    for m in MODELS:
        out.append(f"| {NAMES[m]} | " + " | ".join(usd(embed_total(m, k, 24)) for k in OFFERS) + " |")
    out.append("")
    rer = list(OFFERS)
    out.append("| Reranker | " + " | ".join(OFFERS[k]["name"] for k in rer) + " |")
    out.append("|---|" + "---|" * len(rer))
    for m in RERANKERS:
        out.append(f"| Qwen3-Reranker-{m} | " + " | ".join(usd(rerank_month(m, k)) for k in rer) + " |")
    out.append("")
    out.append("| Build time | " + " | ".join(NAMES[m] for m in MODELS) + " |")
    out.append("|---|" + "---|" * len(MODELS))
    for months in sorted(BUILDS, reverse=True):
        cells = []
        for m in MODELS:
            p = plan(m, "deepinfra", m if m in RERANKERS else "0.6B", "deepinfra", months)
            cells.append(f"{usd(p['a_month'])} a month, {usd(p['in_all'])} in all")
        out.append(f"| {months} months | " + " | ".join(cells) + " |")
    out.append("")
    cheap = plan("0.6B", "rp-6000ada", "0.6B", "deepinfra", 36)
    out.append(f"Least: Qwen3-Embedding-0.6B on RunPod RTX 6000 Ada, Qwen3-Reranker-0.6B on DeepInfra, three years: "
               f"{usd(cheap['a_month'])} a month.")
    return "\n".join(out)


def data() -> dict:
    return {"crawlers": CRAWLERS, "machine_count": {m: sum(n for _w, _k, n in machines(m)) for m in CRAWLERS},
            "measured": {"embed": "8B", "on": [k for k, o in OFFERS.items() if o["kind"] != "api" and not o["est"]]},
            "models": MODELS, "rerankers": RERANKERS, "names": NAMES, "speed": SPEED, "accuracy": ACCURACY, "offers": OFFERS, "api_embed": API_EMBED,
            "api_rerank": API_RERANK, "builds": BUILDS, "embed_tokens": EMBED_TOKENS,
            "rerank_tokens_a_month": RERANK_TOKENS_A_MONTH, "peak": PEAK, "hours_a_month": HOURS_A_MONTH,
            "speech_gpu": SPEECH_GPU, "default": DEFAULT,
            "check": {"default_a_month": round(plan(**DEFAULT)["a_month"], 2)}}


if __name__ == "__main__":
    print(json.dumps(data()) if "--json" in sys.argv else tables())
