"""What a 10-billion-page Neura Search costs, by embedding model, reranker, where they run and build time.

    python3 tools/cost_model.py            # the tables in docs/example-10b-pages.md
    python3 tools/cost_model.py --json     # the data the price picker on site/index.html uses

Every price is a list price of 27-28 November 2026, before VAT, euros at 1.10 dollars. GPU speeds for
Qwen3-Embedding-8B are measured on an H100 (36,625 tokens a second, vLLM, BF16) and estimated for the
other GPUs from their BF16 throughput; the smaller models are taken as faster in proportion to their size
(0.6B about 14.5 times, 4B about 2 times); BGE-M3 (0.57B) is taken as fast as the 0.6B model. A reranker is
taken to read as fast as the embedding model of its size. These are estimates, not measurements of a running 10-billion-page install.
"""
from __future__ import annotations

import json
import math
import sys

EUR = 1.10
PAGES = 10_000_000_000
TOKENS_PER_PAGE = 2_000
EMBED_TOKENS = PAGES * TOKENS_PER_PAGE                 # 20 trillion
SEARCHES_A_MONTH = 5_000_000
RERANK_TOKENS_PER_SEARCH = 20 * 380                    # top 20 passages, ~300 tokens each + the model's template
RERANK_TOKENS_A_MONTH = SEARCHES_A_MONTH * RERANK_TOKENS_PER_SEARCH
PEAK = 3                                               # searches at the busiest hour, against the average
HOURS_A_MONTH = 730
SECONDS_A_MONTH = HOURS_A_MONTH * 3600
SPEECH_GPU = 214 * EUR                                 # one GEX45 kept on for speech to text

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
    "gex45": {"name": "Hetzner GEX45", "kind": "monthly", "price": 214 * EUR, "thr8b": 3_555, "est": True},
    "gex430": {"name": "Hetzner GEX430", "kind": "monthly", "price": 3_599 * EUR, "thr8b": 65_029, "est": True},
}
# DeepInfra list prices, dollars a million tokens (the cheaper of its normal and batch tiers).
API_EMBED = {"bge-m3": 0.01, "0.6B": 0.005, "4B": 0.01, "8B": 0.01}
API_RERANK = {"0.6B": 0.01, "4B": 0.025, "8B": 0.05}

# Everything but the GPUs (storage, vector index, serving, bots, monitoring, backup), a month, by build time.
BUILDS = {6: 11_036, 12: 8_313, 24: 6_897, 36: 6_461}

DEFAULT = {"embed": "8B", "embed_on": "deepinfra", "rerank": "8B", "rerank_on": "deepinfra", "months": 24}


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
    out.append(f"Default (Qwen3-Embedding-8B and Qwen3-Reranker-8B on DeepInfra, built in two years): "
               f"{usd(d['a_month'])} a month, {usd(d['in_all'])} in all.\n")
    out.append("| Embedding model | " + " | ".join(OFFERS[k]["name"] for k in OFFERS) + " |")
    out.append("|---|" + "---|" * len(OFFERS))
    for m in MODELS:
        out.append(f"| {NAMES[m]} | " + " | ".join(usd(embed_total(m, k, 24)) for k in OFFERS) + " |")
    out.append("")
    rer = ["deepinfra", "gex45", "rp-h100", "rp-b200"]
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
    cheap = plan("0.6B", "rp-6000ada", "0.6B", "gex45", 36)
    out.append(f"Least: Qwen3-Embedding-0.6B on RunPod RTX 6000 Ada, Qwen3-Reranker-0.6B on one GEX45, three years: "
               f"{usd(cheap['a_month'])} a month.")
    return "\n".join(out)


def data() -> dict:
    return {"models": MODELS, "rerankers": RERANKERS, "names": NAMES, "speed": SPEED, "accuracy": ACCURACY, "offers": OFFERS, "api_embed": API_EMBED,
            "api_rerank": API_RERANK, "builds": BUILDS, "embed_tokens": EMBED_TOKENS,
            "rerank_tokens_a_month": RERANK_TOKENS_A_MONTH, "peak": PEAK, "hours_a_month": HOURS_A_MONTH,
            "speech_gpu": SPEECH_GPU, "default": DEFAULT,
            "check": {"default_a_month": round(plan(**DEFAULT)["a_month"], 2)}}


if __name__ == "__main__":
    print(json.dumps(data()) if "--json" in sys.argv else tables())
