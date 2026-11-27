"""
Lazy shared Redis client — same pattern as manager/redis_job_state.py.
M0 uses it lightly (health/ping); the growth queue lands in M2.
"""
from __future__ import annotations

from typing import Optional

import redis.asyncio as redis
from loguru import logger

from config import get_settings

settings = get_settings()
_client: Optional[redis.Redis] = None


def get_client() -> Optional[redis.Redis]:
    global _client
    if _client is not None:
        return _client
    try:
        _client = redis.from_url(settings.redis_url, decode_responses=True)
        return _client
    except Exception as e:  # pragma: no cover
        logger.warning(f"redis: init failed: {e}")
        return None
