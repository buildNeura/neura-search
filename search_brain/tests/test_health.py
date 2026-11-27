"""Import-level smoke test (no infra): app builds and routes are registered."""


def test_app_and_routes():
    from main import app

    paths = {getattr(r, "path", None) for r in app.routes}
    assert "/health" in paths
    assert "/brain/search" in paths
    assert "/brain/nodes" in paths
