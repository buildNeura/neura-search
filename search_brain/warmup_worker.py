"""
Keep-warm worker — the cheap path to "always warm".

DeepInfra (and serverless GPU providers in general) deploy a model on first request and
scale it back down when a route goes idle, so the FIRST user-facing call after a quiet
spell pays the full weight-load (~tens of seconds for a big MoE like DeepSeek-V4-Flash).
Warm DeepInfra TTFT is sub-1s — the latency the user feels is purely that scale-from-zero.

Rather than pay for an always-on dedicated endpoint or a pricier always-warm provider, we
keep the cheap serverless route resident by sending a tiny (1-token) completion on a cadence
shorter than the provider's scale-down window. Cost is a rounding error (a few tokens every
few minutes); the human-waiting paths (search synth, brain-chat, grow-on-miss) stay instant.

Same shape as analytics_worker / growth_worker: one asyncio task started (paused) at app
startup, gated on `sb_settings("warmup").enabled`, re-reading its config every cycle so
Start/Pause + interval changes take effect with no deploy.

What it warms:
  - the EXTRACTION model (always known from sb_settings("extraction")) when warm_extraction
  - any explicit `targets` ([{provider, model}]) — e.g. the interactive/subscription model(s)
    a human waits on, or a future always-warm provider you slot in by config alone.
"""
from __future__ import annotations

import asyncio
from typing import Optional

from loguru import logger

import billing as billing_mod
import growth_audit
from clients import llm_provider

WARMUP_DEFAULTS = {
    "enabled": False,           # admin Start/Pause
    "interval_seconds": 180,    # ping every 3 min while enabled (under typical scale-down windows)
    "warm_extraction": True,    # keep the extraction model (DeepSeek-V4-Flash) warm
    "targets": [],              # extra [{provider, model}] to warm (interactive/subscription models)
}

_task: Optional[asyncio.Task] = None
_stop = asyncio.Event()
_last_status: dict = {"running": False, "last_at": None, "last_results": [], "last_cost": 0.0}


async def _cfg() -> dict:
    c = await billing_mod.get_setting("warmup", {})
    return {**WARMUP_DEFAULTS, **(c or {})}


def _plans_to_warm(cfg: dict) -> list:
    """Resolve the explicit `targets` into concrete (no-meter) LlmPlans to ping. Deduped by
    (provider, model). The extraction model is resolved separately in _warm_once (it's async)."""
    plans, seen = [], set()
    for t in (cfg.get("targets") or []):
        if not isinstance(t, dict):
            continue
        prov, model = (t.get("provider") or "").lower(), (t.get("model") or "")
        if not prov or not model or (prov, model) in seen:
            continue
        p = billing_mod.warm_plan(prov, model)
        if p:
            plans.append(p)
            seen.add((prov, model))
    return plans


async def _warm_once(cfg: dict) -> list[dict]:
    plans = []
    if cfg.get("warm_extraction"):
        try:
            ep = await billing_mod.extraction_plan("")   # primary = configured extraction provider/model
            if ep:
                plans.append(ep)
        except Exception as e:
            logger.warning(f"warmup: extraction_plan unavailable: {e}")
    plans.extend(_plans_to_warm(cfg))
    if not plans:
        return []
    raw = await asyncio.gather(*(llm_provider.warm_ping(p) for p in plans), return_exceptions=True)
    out = []
    for r in raw:
        out.append(r if isinstance(r, dict) else {"ok": False, "error": str(r),
                                                  "input_tokens": 0, "output_tokens": 0})
    # Cost-audit every ping: real per-route $ from provider_model_pricing, then one rolled-up
    # audit row per cycle (trigger='warmup') so cumulative keep-warm spend is always accounted.
    await _audit_cycle(out)
    return out


async def _audit_cycle(results: list[dict]) -> None:
    """Compute the USD cost of this cycle's pings (per route, correct provider pricing) and write
    one rolled-up row to the cost-audit log. Best-effort — a logging failure never breaks warming."""
    total_in = total_out = ok_calls = 0
    total_cost = 0.0
    provs, models = set(), set()
    for r in results:
        ti, to = int(r.get("input_tokens") or 0), int(r.get("output_tokens") or 0)
        try:
            c = await growth_audit.llm_cost_usd(r.get("provider") or "", r.get("model") or "", ti, to)
        except Exception:
            c = 0.0
        r["cost"] = round(float(c), 8)              # surface per-route cost in the admin card
        total_in += ti
        total_out += to
        total_cost += float(c)
        if r.get("ok"):
            ok_calls += 1
        if r.get("provider"):
            provs.add(r["provider"])
        if r.get("model"):
            models.add(r["model"])
    _last_status["last_cost"] = round(total_cost, 8)
    try:
        await growth_audit.log_run(
            trigger="warmup", source="keepwarm", query="keep-warm ping",
            provider=",".join(sorted(provs))[:40], model=",".join(sorted(models))[:300],
            llm_calls=ok_calls, input_tokens=total_in, output_tokens=total_out,
            llm_cost=total_cost,
            status=("success" if ok_calls == len(results) else ("partial" if ok_calls else "error")))
    except Exception as e:
        logger.warning(f"warmup audit log failed: {e}")


async def _loop() -> None:
    logger.info("🔥 keep-warm loop started (paused until admin enables)")
    _last_status["running"] = True
    while not _stop.is_set():
        try:
            cfg = await _cfg()
            if not cfg.get("enabled"):
                await asyncio.sleep(15)              # paused → poll the flag cheaply
                continue
            results = await _warm_once(cfg)
            import datetime as _dt
            _last_status.update({
                "last_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
                "last_results": results,
            })
            ok = sum(1 for r in results if r.get("ok"))
            logger.debug(f"warmup: pinged {len(results)} route(s), {ok} ok")
            await asyncio.sleep(int(cfg.get("interval_seconds", 180)))
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error(f"warmup loop error: {e}")
            await asyncio.sleep(60)
    _last_status["running"] = False
    logger.info("🔥 keep-warm loop stopped")


def start() -> None:
    global _task
    if _task is not None and not _task.done():
        return
    _stop.clear()
    _task = asyncio.create_task(_loop())


async def stop() -> None:
    global _task
    _stop.set()
    if _task is not None:
        _task.cancel()
        try:
            await _task
        except (asyncio.CancelledError, Exception):
            pass
        _task = None


def status() -> dict:
    return dict(_last_status)
