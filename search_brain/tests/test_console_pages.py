"""The console pages (/brain/console/*). Each is served with the strict page headers, never puts
server data into the page as HTML, and calls only endpoints the app really serves, with the method
the page uses. A page that calls a missing or renamed endpoint fails quietly in the browser (an
empty card, an error line), which nothing else would notice."""
from __future__ import annotations

import re

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

NAMES = ["skills", "feed", "forum", "sources", "admin"]

CSP = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
       "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")

# A request in a page script: call('GET','/brain/x'), call('POST',P('/brain/x/{id}',...)) or a
# panel description ['GET','/brain/x?limit=5']. The method sits right before the address.
REQUEST = re.compile(r"'(GET|POST|PUT|PATCH|DELETE)'\s*,\s*(?:P\(\s*)?'(/brain/[^'?]*)")
ADDRESS = re.compile(r"""['"](/brain/[^'"?#\s]*)""")
LINK = re.compile(r"""(?:href="|location\.(?:replace|assign)\(')(/brain/[^"'?#]*)""")


def _norm(path: str) -> str:
    return re.sub(r"\{[^}]+\}", "{}", path.rstrip("/") or "/")


@pytest.fixture(scope="module")
def routes() -> dict[str, set[str]]:
    from main import app
    out: dict[str, set[str]] = {}
    for r in app.routes:
        if isinstance(r, APIRoute):
            out.setdefault(_norm(r.path), set()).update(r.methods)
    return out


@pytest.fixture(scope="module")
def client():
    from routers import console
    app = FastAPI()
    app.include_router(console.router)
    with TestClient(app) as c:
        yield c


def _html(name: str) -> str:
    from routers import console
    return console.PAGES[name]


@pytest.mark.parametrize("name", NAMES)
def test_served_with_security_headers(name, client):
    r = client.get(f"/brain/console/{name}")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert r.headers["content-security-policy"] == CSP
    assert r.headers["x-frame-options"] == "DENY"
    assert r.headers["referrer-policy"] == "no-referrer"
    assert r.headers["cache-control"] == "no-store"
    assert r.text == _html(name)


@pytest.mark.parametrize("name", NAMES)
def test_no_html_from_data(name):
    html = _html(name)
    # Server values go in with textContent/createElement only.
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert sink not in html, f"{name} uses {sink}"
    # Nothing is loaded from elsewhere.
    assert not re.search(r"<script[^>]+src=|<link[^>]+href=|@import|https?://[^\s'\"<]*\.(js|css)\b", html)


@pytest.mark.parametrize("name", NAMES)
def test_calls_match_registered_routes(name, routes):
    html = _html(name)
    calls = REQUEST.findall(html)
    assert calls, f"{name} makes no requests"
    for method, path in calls:
        methods = routes.get(_norm(path))
        assert methods, f"{name} calls {path}, which the app does not serve"
        assert method in methods, f"{name} calls {method} {path}; the app serves {sorted(methods)}"
    for path in ADDRESS.findall(html):
        assert _norm(path) in routes, f"{name} names {path}, which the app does not serve"
    for path in LINK.findall(html):
        assert "GET" in routes.get(_norm(path), set()), f"{name} links to {path}, which is not a page"
    # Every request goes through call(); variable parts are P() templates, never string joins.
    assert html.count("fetch(") == 1
    assert not re.search(r"'/brain/[^']*'\s*\+", html), f"{name} builds an address by joining strings"


@pytest.mark.parametrize("name", NAMES)
def test_operator_links_hidden_until_checked(name):
    html = _html(name)
    assert 'href="/brain/crawl/manage" data-op hidden' in html
    assert 'href="/brain/console/admin" data-op hidden' in html
    assert "a.hidden=!me.is_admin" in html
    # Anonymous visitors go to the search page.
    assert "if(me.anonymous){location.replace('/brain/graph/view')" in html
