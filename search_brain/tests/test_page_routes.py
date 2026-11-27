"""Every /brain address the server-rendered pages call must exist. A page that calls a removed
endpoint fails quietly in the browser (an error toast, an empty card), which no unit test sees."""
from __future__ import annotations

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
# Router prefixes and documentation mentions that are not calls.
NOT_CALLS = {"/brain/auth", "/brain/embed", "/brain/oauth"}


def test_pages_call_only_existing_routes():
    from starlette.routing import Mount
    from main import app
    patterns = []
    for r in app.routes:
        path = getattr(r, "path", "")
        if path:
            tail = "(/.*)?$" if isinstance(r, Mount) else "$"
            patterns.append(re.compile("^" + re.sub(r"\{[^}]+\}", "[^/]+", path) + tail))

    def served(url: str) -> bool:
        return any(rx.match(url) or rx.match(url + "/X") for rx in patterns)

    missing = {}
    for p in (ROOT / "routers").glob("*.py"):
        for m in re.finditer(r"['\"`](/brain/[A-Za-z0-9_\-/{}$.]+)", p.read_text()):
            url = re.sub(r"\$\{[^}]*\}", "X", m.group(1).split("?")[0].rstrip("/"))
            if url not in NOT_CALLS and not served(url):
                missing.setdefault(url, set()).add(p.name)
    assert not missing, f"pages call addresses the app does not serve: {missing}"
