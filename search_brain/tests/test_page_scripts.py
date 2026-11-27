"""Every inline script in the server-rendered pages must parse. The pages are Python strings, so
an escape that is right in Python can break the JavaScript (a `\\'` inside a non-raw string ends
the JS string early and takes the whole viewer down). Needs `node` on PATH."""
from __future__ import annotations

import re
import shutil
import subprocess

import pytest

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs node")


def _pages() -> dict[str, str]:
    from routers import auth_session, console, crawl, graph_view, oauth, people
    return {"viewer": graph_view._HTML, "people": people._PAGE, "crawler": crawl._PAGE,
            "set-password": auth_session._SET_PASSWORD_HTML,
            "consent": oauth._CONSENT_PAGE.replace("__DATA__", "{}"),
            **{"console-" + k: v for k, v in console.PAGES.items()}}


@pytest.mark.parametrize("name", ["viewer", "people", "crawler", "set-password", "consent",
                                  "console-skills", "console-feed", "console-forum",
                                  "console-sources", "console-admin"])
def test_inline_scripts_parse(name, tmp_path):
    html = _pages()[name]
    scripts = re.findall(r'<script(?![^>]*type="application/json")[^>]*>(.*?)</script>', html, re.S)
    assert scripts, name
    for i, body in enumerate(scripts):
        f = tmp_path / f"{name}-{i}.js"
        f.write_text(body)
        r = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True)
        assert r.returncode == 0, f"{name} script {i}: {r.stderr.strip()[-300:]}"
