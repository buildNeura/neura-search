"""
The two rate limiters in billing.py must stay distinctly named.

Caught in production 2026-07-26: `billing.py` defined `rate_allow` twice — a positional
(bucket, ident, limit, ttl) fixed-window guard and, further down, a keyword-only
(bucket, *, per_minute, per_day) sliding-window one. Python keeps the last definition, so the
first silently vanished and every positional caller died with

    TypeError: rate_allow() takes 1 positional argument but 4 were given

which surfaced as a 500 on `GET /brain/graph/site` — an UNAUTHENTICATED route — and would have
hit `/v1/site` too. Nothing failed at import or in review; only a live request revealed it.

These tests fail loudly if either signature drifts back together.
"""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import billing


BILLING_SRC = Path(billing.__file__)


def test_no_duplicate_top_level_function_names():
    """The general guard: a module-level name defined twice means the first is dead code."""
    tree = ast.parse(BILLING_SRC.read_text())
    names = [n.name for n in tree.body
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    dupes = sorted({n for n in names if names.count(n) > 1})
    assert not dupes, f"billing.py defines these top-level functions more than once: {dupes}"


def test_both_limiters_exist():
    assert callable(billing.fetch_rate_allow), "the fetch-surface limiter went missing"
    assert callable(billing.rate_allow), "the per-minute/per-day limiter went missing"
    assert billing.fetch_rate_allow is not billing.rate_allow


def test_fetch_rate_allow_takes_the_positional_form():
    """graph_view/site_api call it as (bucket, ident, limit, ttl)."""
    params = list(inspect.signature(billing.fetch_rate_allow).parameters.values())
    assert [p.name for p in params] == ["bucket", "ident", "limit", "ttl"]
    assert all(p.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD for p in params)


def test_rate_allow_takes_the_keyword_form():
    """embed/posts/apigrow call it as (bucket, per_minute=…, per_day=…)."""
    params = inspect.signature(billing.rate_allow).parameters
    assert list(params) == ["bucket", "per_minute", "per_day"]
    assert params["per_minute"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["per_day"].kind is inspect.Parameter.KEYWORD_ONLY


def test_every_call_site_matches_the_limiter_it_names():
    """Walk the real call sites: positional args ⇒ fetch_rate_allow, keywords ⇒ rate_allow.

    This is the check that would have caught the outage — the bug was never in billing.py's
    own tests, it was in whether the CALLERS lined up with the surviving definition.
    """
    root = BILLING_SRC.parent
    problems = []
    for path in root.rglob("*.py"):
        if "__pycache__" in path.parts or path.parts[-2:-1] == ("tests",):
            continue
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            fn = node.func.attr
            if fn not in ("rate_allow", "fetch_rate_allow"):
                continue
            n_pos = len(node.args)
            kw = {k.arg for k in node.keywords if k.arg}
            where = f"{path.relative_to(root)}:{node.lineno}"
            if fn == "rate_allow" and n_pos > 1:
                problems.append(f"{where}: rate_allow() got {n_pos} positional args "
                                f"— did you mean fetch_rate_allow()?")
            if fn == "fetch_rate_allow" and (kw & {"per_minute", "per_day"}):
                problems.append(f"{where}: fetch_rate_allow() got {sorted(kw)} "
                                f"— did you mean rate_allow()?")
    assert not problems, "rate limiter call sites disagree with their signatures:\n" + "\n".join(problems)
