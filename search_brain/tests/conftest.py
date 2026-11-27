"""Test settings. Must run before anything imports config (its settings are cached).

Database tests run only when TEST_POSTGRES_URL points at a disposable Postgres (they create and
empty tables). TEST_REDIS_URL is optional.
"""
import os
import secrets

os.environ.setdefault("ENVIRONMENT", "development")
os.environ.setdefault("JWT_SECRET_KEY", "test-only-" + secrets.token_urlsafe(32))
os.environ.setdefault("PUBLIC_URL", "http://localhost:8000")
if os.environ.get("TEST_POSTGRES_URL"):
    os.environ["POSTGRES_URL"] = os.environ["TEST_POSTGRES_URL"]
    os.environ.pop("BRAIN_DATABASE_URL", None)
if os.environ.get("TEST_REDIS_URL"):
    os.environ["REDIS_URL"] = os.environ["TEST_REDIS_URL"]
