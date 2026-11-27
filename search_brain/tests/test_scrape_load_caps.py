"""Global scrape-load caps (incident 2026-07-27).

Concurrency was bounded INSIDE one grow (Semaphore(4) in web_growth_graph) but unbounded
ACROSS grows: 15 concurrent grows ran ~60 simultaneous fetches, the playwright renderer
thrashed at 99% of its 768MB ceiling without ever OOM-killing, and warm searches went
0.9s → 10.4s. The daily growth cap never fired — it bounds spend, not instantaneous load.

These tests drive scrape() with 40 fake concurrent fetches and assert the box-level
invariants: at most _SCRAPE_MAX fetches in flight, at most _RENDER_MAX of them holding a
browser render, and no request lost while queueing.
"""
from __future__ import annotations

import asyncio

from clients import firecrawl as F


class _Meter:
    """Tracks concurrent entries to an async section and the high-water mark."""

    def __init__(self):
        self.now = 0
        self.peak = 0

    async def enter(self, hold_s: float):
        self.now += 1
        self.peak = max(self.peak, self.now)
        await asyncio.sleep(hold_s)
        self.now -= 1


def _fresh_sems():
    # The lazy singletons bind to whatever loop first touched them; reset per test.
    F._SCRAPE_SEM = None
    F._RENDER_SEM = None


def test_total_concurrent_scrapes_are_capped(monkeypatch):
    _fresh_sems()
    meter = _Meter()

    async def fake_fetch(url, timeout=30.0, fast=False, report=None):
        await meter.enter(0.02)
        return {"url": url, "markdown": "x" * 400, "title": "t", "html": "", "content": "x" * 400}

    async def no_rung(_dom):
        return None

    async def no_set(_d, _r):
        return None

    monkeypatch.setattr(F, "_firecrawl_scrape", fake_fetch)
    monkeypatch.setattr(F, "_rung_get", no_rung)
    monkeypatch.setattr(F, "_rung_set", no_set)
    monkeypatch.setattr(F, "_looks_blocked", lambda _md: False)

    async def storm():
        return await asyncio.gather(*[F.scrape(f"https://x{i}.example/p") for i in range(40)])

    results = asyncio.run(storm())
    assert len(results) == 40 and all(r for r in results), "queueing must not drop requests"
    assert meter.peak <= F._SCRAPE_MAX, (
        f"{meter.peak} concurrent fetches — the whole point is that a 40-query storm "
        f"holds at {F._SCRAPE_MAX}")


def test_browser_renders_are_capped_harder(monkeypatch):
    _fresh_sems()
    render = _Meter()

    async def fake_fetch(url, timeout=30.0, fast=False, report=None):
        if fast:
            return None                      # tier 1 "fails" → every request escalates to render
        await render.enter(0.02)
        return {"url": url, "markdown": "y" * 400, "title": "t", "html": "", "content": "y" * 400}

    async def no_rung(_dom):
        return None

    async def no_set(_d, _r):
        return None

    monkeypatch.setattr(F, "_firecrawl_scrape", fake_fetch)
    monkeypatch.setattr(F, "_rung_get", no_rung)
    monkeypatch.setattr(F, "_rung_set", no_set)
    monkeypatch.setattr(F, "_looks_blocked", lambda md: len(md or "") < 250)

    async def storm():
        return await asyncio.gather(*[F.scrape(f"https://y{i}.example/p") for i in range(24)])

    results = asyncio.run(storm())
    assert all(r for r in results)
    assert render.peak <= F._RENDER_MAX, (
        f"{render.peak} concurrent playwright renders — the renderer is the resource that "
        f"thrashed, it gets the tightest gate ({F._RENDER_MAX})")


def test_caps_are_sane():
    """The per-grow shaper is Semaphore(4): one user-facing grow must never queue behind the
    global gate, so the global cap must be at least that. And the render gate must be the
    tighter of the two — it guards the scarce resource."""
    assert F._SCRAPE_MAX >= 4
    assert F._RENDER_MAX < F._SCRAPE_MAX
