# Page Partitioning — I6 eval set (plan v3)

- `queries-2026-07-09.txt` — 21 real PUBLIC queries from prod `sb_events` (miss/growth/high_stakes,
  tenant_id IS NULL only — no tenant queries leave prod).
- `baseline-2026-07-09.json` — PRE-tiling serving baseline, captured via `hybrid.search` (the real
  serving path, zero-LLM, never grows) inside the prod container on 2026-07-09.

**Baseline summary: 21 queries · hit@cos0.45 = 17/21 · avg returned = 5,284 chars ≈ 1,321 tokens/query.**

Go/no-go (Phase 4): re-run the same queries against tiled serving; require hit-rate >= baseline while
tokens-per-answer drop materially. This produces the YC number: "same answer, N× fewer tokens".
