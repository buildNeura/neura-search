"""
The per-site clock: when each site may next be asked for a page, and how many times in a row it
has answered "slow down". crawl_policy asks it before every request the bot makes.

Where the clock lives is the operator's choice, set with CRAWL_CLOCK:

  local     In this process only. Right for one search service with nothing else fetching.
  redis     In Redis, shared by every process that uses the same REDIS_URL.
  postgres  In Postgres, shared by every process that uses the same database.
  auto      The default: redis when REDIS_URL is set, otherwise postgres.

The shared clocks keep time with the store's own clock, never the machine's, so workers on
machines whose clocks disagree still keep one pace per site between them. When the store cannot
be reached the answer is "not now": the bot never fetches without knowing it is its turn.
"""
from __future__ import annotations

import asyncio
import time
from typing import Optional

from loguru import logger

from config import get_settings

STORE_TIMEOUT_S = 2.0            # a clock that does not answer in this long counts as unreachable
_LOCAL_MAX = 50_000
_KEY = "nsb:crawl:"               # Redis key prefix
_REDIS_SLACK_MS = 3_600_000        # keys outlive their slot by an hour, then expire on their own


class Unavailable(Exception):
    """The shared clock could not be reached, so no request may start."""


class LocalClock:
    """The clock in this process's memory."""
    name = "local"
    shared = False

    def __init__(self) -> None:
        self.next_at: dict[str, float] = {}       # host -> monotonic time its next request may start
        self.strikes: dict[str, int] = {}         # host -> consecutive 429/503 answers
        self.hold_until: dict[str, float] = {}    # host -> no request at all before this (back-off)

    async def take_turn(self, host: str, interval: float, max_wait: float) -> Optional[float]:
        """Reserve the host's next slot: the wait before it, or None when it is further off than
        max_wait. Nothing awaits between the read and the write, so two callers never share a slot."""
        now = time.monotonic()
        start = max(now, self.next_at.get(host, 0.0))
        if start - now > max_wait:
            return None
        self.next_at[host] = start + interval
        if len(self.next_at) > _LOCAL_MAX:
            for k in [k for k, t in self.next_at.items() if t < now]:
                del self.next_at[k]
        return start - now

    async def push_back(self, host: str, delay: float) -> None:
        self.next_at[host] = max(self.next_at.get(host, 0.0), time.monotonic() + delay)

    def hold_now(self, host: str, delay: float) -> None:
        until = time.monotonic() + delay
        self.next_at[host] = max(self.next_at.get(host, 0.0), until)
        self.hold_until[host] = max(self.hold_until.get(host, 0.0), until)

    async def hold(self, host: str, delay: float) -> None:
        """The site asked us to stop for `delay` seconds: even requests already waiting for a
        turn must not go out before then."""
        self.hold_now(host, delay)

    async def held(self, host: str) -> float:
        return max(0.0, self.hold_until.get(host, 0.0) - time.monotonic())

    async def strike(self, host: str) -> int:
        n = self.strikes.get(host, 0) + 1
        self.strikes[host] = n
        return n

    async def clear(self, host: str) -> None:
        self.strikes.pop(host, None)

    async def sweep(self) -> None:
        return None


# Reserve the next slot in one step, on Redis's clock. KEYS[1] = the site's key.
# ARGV: interval (ms), max wait (ms). Returns the wait in ms, or -1 when it is too far off.
_TAKE_TURN = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local nxt = tonumber(redis.call('GET', KEYS[1]) or '0')
local start = math.max(now, nxt)
if start - now > tonumber(ARGV[2]) then return -1 end
local after = start + tonumber(ARGV[1])
redis.call('SET', KEYS[1], after, 'PX', after - now + tonumber(ARGV[3]))
return start - now
"""

# Push the site's next slot out to at least now + delay. ARGV: delay (ms).
_PUSH_BACK = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local want = now + tonumber(ARGV[1])
local nxt = tonumber(redis.call('GET', KEYS[1]) or '0')
if want > nxt then redis.call('SET', KEYS[1], want, 'PX', want - now + tonumber(ARGV[2])) end
return 1
"""

# How long the site's back-off still has to run, in ms (0 when none). KEYS[1] = its hold key.
_HELD = """
local t = redis.call('TIME')
local now = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local v = tonumber(redis.call('GET', KEYS[1]) or '0')
return math.max(0, v - now)
"""


class RedisClock:
    """The clock in Redis: one key per site holding when its next request may start."""
    name = "redis"
    shared = True

    def __init__(self, client=None) -> None:
        self._client = client
        self._take = self._push = self._held = None

    def _redis(self):
        if self._client is None:
            from clients import redis_client
            self._client = redis_client.get_client()
            if self._client is None:
                raise Unavailable("no Redis client")
        if self._take is None:
            self._take = self._client.register_script(_TAKE_TURN)
            self._push = self._client.register_script(_PUSH_BACK)
            self._held = self._client.register_script(_HELD)
        return self._client

    async def _call(self, coro_fn):
        try:
            self._redis()
            return await asyncio.wait_for(coro_fn(), STORE_TIMEOUT_S)
        except Unavailable:
            raise
        except Exception as e:
            raise Unavailable(f"Redis clock: {type(e).__name__}") from e

    async def take_turn(self, host: str, interval: float, max_wait: float) -> Optional[float]:
        ms = await self._call(lambda: self._take(
            keys=[_KEY + "next:" + host],
            args=[int(interval * 1000), int(max_wait * 1000), _REDIS_SLACK_MS]))
        ms = int(ms)
        return None if ms < 0 else ms / 1000.0

    async def push_back(self, host: str, delay: float) -> None:
        await self._call(lambda: self._push(keys=[_KEY + "next:" + host],
                                            args=[int(delay * 1000), _REDIS_SLACK_MS]))

    async def hold(self, host: str, delay: float) -> None:
        await self.push_back(host, delay)
        await self._call(lambda: self._push(keys=[_KEY + "hold:" + host],
                                            args=[int(delay * 1000), _REDIS_SLACK_MS]))

    async def held(self, host: str) -> float:
        ms = await self._call(lambda: self._held(keys=[_KEY + "hold:" + host]))
        return int(ms) / 1000.0

    async def strike(self, host: str) -> int:
        async def run():
            pipe = self._client.pipeline(transaction=True)
            pipe.incr(_KEY + "strikes:" + host)
            pipe.expire(_KEY + "strikes:" + host, 86400)
            n, _ok = await pipe.execute()
            return int(n)
        return await self._call(run)

    async def clear(self, host: str) -> None:
        await self._call(lambda: self._client.delete(_KEY + "strikes:" + host))

    async def sweep(self) -> None:
        return None                               # keys expire on their own


class PostgresClock:
    """The clock in Postgres (table sb_crawl_clock, sql/002): one row per site, reserved in a single
    statement on the database's clock."""
    name = "postgres"
    shared = True

    async def _pool(self):
        import crawl_frontier
        return await crawl_frontier.pool()

    async def _run(self, sql: str, *args, fetch: str = "val"):
        try:
            pool = await asyncio.wait_for(self._pool(), STORE_TIMEOUT_S)
            fn = pool.fetchval if fetch == "val" else pool.execute
            return await asyncio.wait_for(fn(sql, *args), STORE_TIMEOUT_S)
        except Exception as e:
            raise Unavailable(f"Postgres clock: {type(e).__name__}") from e

    async def take_turn(self, host: str, interval: float, max_wait: float) -> Optional[float]:
        # The conflict branch runs after the row lock is held, so clock_timestamp() there is the
        # time the slot is really taken. No row back means the next slot is too far off.
        wait = await self._run(
            """INSERT INTO sb_crawl_clock AS c (host, next_at)
               VALUES ($1, clock_timestamp() + make_interval(secs => $2::float8))
               ON CONFLICT (host) DO UPDATE
                  SET next_at = GREATEST(c.next_at, clock_timestamp()) + make_interval(secs => $2::float8)
                WHERE GREATEST(c.next_at, clock_timestamp())
                      <= clock_timestamp() + make_interval(secs => $3::float8)
               RETURNING EXTRACT(EPOCH FROM (c.next_at - clock_timestamp()))::float8 - $2::float8""",
            host, float(interval), float(max_wait))
        if wait is None:
            return None
        return max(0.0, float(wait))

    async def push_back(self, host: str, delay: float) -> None:
        await self._run(
            """INSERT INTO sb_crawl_clock AS c (host, next_at)
               VALUES ($1, clock_timestamp() + make_interval(secs => $2::float8))
               ON CONFLICT (host) DO UPDATE
                  SET next_at = GREATEST(c.next_at, clock_timestamp() + make_interval(secs => $2::float8))""",
            host, float(delay), fetch="exec")

    async def hold(self, host: str, delay: float) -> None:
        await self._run(
            """INSERT INTO sb_crawl_clock AS c (host, next_at, hold_until)
               VALUES ($1, clock_timestamp() + make_interval(secs => $2::float8),
                       clock_timestamp() + make_interval(secs => $2::float8))
               ON CONFLICT (host) DO UPDATE
                  SET next_at = GREATEST(c.next_at, EXCLUDED.next_at),
                      hold_until = GREATEST(c.hold_until, EXCLUDED.hold_until)""",
            host, float(delay), fetch="exec")

    async def held(self, host: str) -> float:
        left = await self._run(
            "SELECT GREATEST(0, EXTRACT(EPOCH FROM (hold_until - clock_timestamp())))::float8 "
            "FROM sb_crawl_clock WHERE host = $1", host)
        return float(left or 0.0)

    async def strike(self, host: str) -> int:
        n = await self._run(
            """INSERT INTO sb_crawl_clock AS c (host, next_at, strikes) VALUES ($1, clock_timestamp(), 1)
               ON CONFLICT (host) DO UPDATE SET strikes = c.strikes + 1
               RETURNING strikes""", host)
        return int(n or 1)

    async def clear(self, host: str) -> None:
        await self._run("UPDATE sb_crawl_clock SET strikes = 0 WHERE host = $1 AND strikes <> 0",
                        host, fetch="exec")

    async def sweep(self) -> None:
        """Forget sites whose next turn is a day past and that owe no back-off."""
        try:
            await self._run("DELETE FROM sb_crawl_clock WHERE strikes = 0 "
                            "AND next_at < clock_timestamp() - interval '1 day' "
                            "AND (hold_until IS NULL OR hold_until < clock_timestamp())", fetch="exec")
        except Unavailable:
            pass


_clock = None


def choice() -> str:
    """The store the operator chose, with auto resolved."""
    want = (get_settings().crawl_clock or "auto").strip().lower()
    if want == "auto":
        return "redis" if (get_settings().redis_url or "").strip() else "postgres"
    return want


def get():
    """The clock this process uses (made once)."""
    global _clock
    if _clock is None:
        kind = choice()
        if kind == "local":
            _clock = LocalClock()
        elif kind == "redis":
            _clock = RedisClock()
        elif kind == "postgres":
            _clock = PostgresClock()
        else:
            raise ValueError(f"CRAWL_CLOCK must be auto, local, redis or postgres, not {kind!r}")
        logger.info(f"crawler: per-site clock kept in {_clock.name}")
    return _clock


def use(clock) -> None:
    """Replace the clock (tests, and a process that wants to pin one)."""
    global _clock
    _clock = clock
