"""Speech to text with the operator's own model (clients/speech.py, docs/models.md), media read by
our own bot before any model sees it, and YouTube read only where its robots.txt allows: the watch
page, never the caption or audio addresses. No test touches the network."""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

import crawl_clock
import crawl_policy as C
from config import get_settings

ROBOTS_YT = ("User-agent: *\nDisallow: /api/\nDisallow: /youtubei/\nDisallow: /get_video\n"
             "Disallow: /watch_ajax\n")


@pytest.fixture(autouse=True)
def _polite(monkeypatch):
    C._robots.clear()
    C._robots_loading.clear()
    crawl_clock.use(crawl_clock.LocalClock())

    async def public(_url):
        return True
    monkeypatch.setattr(C, "_public", public)
    monkeypatch.setattr(C, "MIN_INTERVAL_FLOOR_S", 0.0)
    monkeypatch.setattr(get_settings(), "crawl_min_interval_seconds", 0.0)
    yield
    C._transport = None
    crawl_clock.use(None)


def _web(routes: dict, seen: list):
    def answer(req: httpx.Request) -> httpx.Response:
        seen.append(str(req.url))
        for prefix, (status, body, hdrs) in routes.items():
            if str(req.url).startswith(prefix):
                return httpx.Response(status, content=body if isinstance(body, bytes) else body.encode(),
                                      headers=hdrs)
        return httpx.Response(404)
    return httpx.MockTransport(answer)


def _stt_server(monkeypatch, calls: list, text="hello from the meeting", status=200):
    from clients import speech
    real = httpx.AsyncClient

    def answer(req: httpx.Request) -> httpx.Response:
        calls.append(req)
        return httpx.Response(status, json={"text": text})

    def client(*a, **kw):
        if kw.get("transport") is None:              # crawl_policy brings its own (the web)
            kw["transport"] = httpx.MockTransport(answer)
        return real(*a, **kw)
    monkeypatch.setattr(speech.httpx, "AsyncClient", client)


# ------------------------------------------------------------------ speech to text

def test_transcribe_uses_the_operators_server(monkeypatch):
    from clients import speech
    s = get_settings()
    monkeypatch.setattr(s, "stt_url", "http://stt.internal:8000/v1/")
    monkeypatch.setattr(s, "stt_model", "Systran/faster-whisper-large-v3")
    monkeypatch.setattr(s, "stt_api_key", "k-123")
    calls: list = []
    _stt_server(monkeypatch, calls)
    assert asyncio.run(speech.transcribe(b"ID3audio", "standup.mp3")) == "hello from the meeting"
    req = calls[0]
    assert str(req.url) == "http://stt.internal:8000/v1/audio/transcriptions"
    assert req.headers["authorization"] == "Bearer k-123"
    body = req.content.decode("latin-1")
    assert "Systran/faster-whisper-large-v3" in body and 'filename="standup.mp3"' in body


def test_transcribe_without_a_server_or_too_large(monkeypatch):
    from clients import speech
    s = get_settings()
    monkeypatch.setattr(s, "stt_url", "")
    assert asyncio.run(speech.transcribe(b"x", "a.mp3")) == ""
    monkeypatch.setattr(s, "stt_url", "http://stt.internal/v1")
    monkeypatch.setattr(s, "stt_max_mb", 1)
    calls: list = []
    _stt_server(monkeypatch, calls)
    assert asyncio.run(speech.transcribe(b"x" * (1024 * 1024 + 1), "big.mp3")) == ""
    assert calls == []


def test_media_on_the_web_is_read_by_our_bot_and_only_bytes_reach_the_model(monkeypatch):
    import media_handlers
    from clients import llm_provider
    s = get_settings()
    monkeypatch.setattr(s, "stt_url", "http://stt.internal/v1")
    seen: list = []
    C._transport = _web({"https://pod.example/robots.txt": (200, "User-agent: *\nDisallow: /private/\n", {}),
                         "https://pod.example/ep1.mp3": (200, b"ID3 episode one", {})}, seen)
    calls: list = []
    _stt_server(monkeypatch, calls, text="episode one transcript")

    async def media_cfg():
        return dict(media_handlers._MEDIA_DEFAULTS)
    monkeypatch.setattr(media_handlers, "_cfg", media_cfg)

    async def never(*a, **kw):
        raise AssertionError("another provider was used")
    monkeypatch.setattr(llm_provider, "transcribe_media", never)
    out = asyncio.run(media_handlers._audio("https://pod.example/ep1.mp3", None))
    assert out[0] == "episode one transcript" and out[4] == "stt.internal"
    assert any(u == "https://pod.example/ep1.mp3" for u in seen)
    assert b"ID3 episode one" in calls[0].content                 # the bytes our bot read
    calls.clear()
    assert asyncio.run(media_handlers._audio("https://pod.example/private/x.mp3", None))[0] == ""
    assert calls == [] and "https://pod.example/private/x.mp3" not in seen


def test_a_failing_stt_server_is_not_replaced_by_another_provider(monkeypatch):
    import media_handlers
    from clients import llm_provider, neura_media
    monkeypatch.setattr(get_settings(), "stt_url", "http://stt.internal/v1")
    calls: list = []
    _stt_server(monkeypatch, calls, status=500)

    async def never(*a, **kw):
        raise AssertionError("audio went to a provider the operator did not choose")
    monkeypatch.setattr(llm_provider, "transcribe_media", never)
    monkeypatch.setattr(neura_media, "transcribe", never)
    cfg = dict(media_handlers._MEDIA_DEFAULTS)
    assert asyncio.run(media_handlers._speech("audio", "a.mp3", b"ID3", cfg, None))[0] == ""
    assert len(calls) == 1


def test_images_are_fetched_politely_before_a_vision_model_sees_them(monkeypatch):
    import media_handlers
    from clients import llm_provider
    seen: list = []
    C._transport = _web({"https://img.example/robots.txt": (200, "User-agent: NeuraSearchBot\nDisallow: /\n", {})}, seen)
    got: list = []

    async def describe(image_url=None, plan=None, *, image_bytes=None, mime="image/png", **kw):
        got.append((image_url, image_bytes))
        return "a chart", {}
    monkeypatch.setattr(llm_provider, "describe_image", describe)

    async def media_cfg():
        return dict(media_handlers._MEDIA_DEFAULTS)
    monkeypatch.setattr(media_handlers, "_cfg", media_cfg)
    assert asyncio.run(media_handlers._image("https://img.example/chart.png", None))[0] == ""
    assert got == []                                               # robots.txt said no: no model call


def test_upload_transcription_uses_the_operators_model(monkeypatch):
    import media_handlers
    monkeypatch.setattr(get_settings(), "stt_url", "http://stt.internal/v1")
    calls: list = []
    _stt_server(monkeypatch, calls, text="board meeting notes")

    async def media_cfg():
        return dict(media_handlers._MEDIA_DEFAULTS)
    monkeypatch.setattr(media_handlers, "_cfg", media_cfg)
    out = asyncio.run(media_handlers.extract_bytes("video", "meeting.mp4", b"\x00\x00ftyp", None))
    assert out[0] == "board meeting notes" and out[1] == "Video: meeting.mp4"


# ------------------------------------------------------------------ YouTube

def _watch_html(desc: str, vid: str = "abcdefghijk") -> str:
    player = {"videoDetails": {"videoId": vid, "title": "How batteries age", "author": "Lab Channel",
                               "shortDescription": desc, "keywords": ["battery", "chemistry"]},
              "microformat": {"playerMicroformatRenderer": {"publishDate": "2026-03-04T08:00:00-07:00"}}}
    return f"<html><script>var ytInitialPlayerResponse = {json.dumps(player)};var meta = 1;</script></html>"


def test_a_video_is_read_from_its_watch_page_never_the_caption_api(monkeypatch):
    from clients import youtube
    desc = "Chapters:\n0:00 Intro\n1:20 Why cells lose capacity\n" + "We measure capacity fade over cycles. " * 10
    seen: list = []
    C._transport = _web({"https://www.youtube.com/robots.txt": (200, ROBOTS_YT, {}),
                         "https://www.youtube.com/watch?v=abcdefghijk": (200, _watch_html(desc), {}),
                         "https://www.youtube.com/oembed": (200, '{"title": "How batteries age"}', {})}, seen)
    page = asyncio.run(youtube.fetch_page("https://www.youtube.com/watch?v=abcdefghijk"))
    assert page and page["title"] == "How batteries age" and page["channel"] == "Lab Channel"
    assert "Why cells lose capacity" in page["markdown"] and page["published_date"] == "2026-03-04"
    assert page["transcript"] is False
    assert not any("/api/" in u or "/youtubei/" in u or "get_video" in u for u in seen)


def test_a_video_with_a_thin_description_keeps_its_snippet(monkeypatch):
    from clients import youtube
    seen: list = []
    C._transport = _web({"https://www.youtube.com/robots.txt": (200, ROBOTS_YT, {}),
                         "https://www.youtube.com/watch?v=abcdefghijk": (200, _watch_html("Short."), {})}, seen)
    assert asyncio.run(youtube.fetch_page("https://www.youtube.com/watch?v=abcdefghijk")) is None


def test_a_watch_page_for_another_video_is_not_trusted(monkeypatch):
    from clients import youtube
    seen: list = []
    C._transport = _web({"https://www.youtube.com/robots.txt": (200, ROBOTS_YT, {}),
                         "https://www.youtube.com/watch?v=abcdefghijk":
                             (200, _watch_html("x " * 200, vid="zzzzzzzzzzz"), {})}, seen)
    assert asyncio.run(youtube.watch_card("abcdefghijk")) is None


def test_the_bots_hand_youtube_links_to_the_youtube_reader(monkeypatch):
    import crawler
    from clients import youtube, firecrawl
    finished: list = []

    async def fetch_page(url, timeout=25.0):
        return {"url": url, "title": "t", "markdown": "d" * 300, "status": 200}

    async def scrape(*a, **kw):
        raise AssertionError("YouTube went to the generic reader")

    async def keep(url, page):
        return 2

    async def finish(page_id, host, state, **kw):
        finished.append((state, kw.get("note")))
    monkeypatch.setattr(youtube, "fetch_page", fetch_page)
    monkeypatch.setattr(firecrawl, "scrape", scrape)
    monkeypatch.setattr(crawler, "_keep", keep)
    monkeypatch.setattr(crawler.F, "finish", finish)
    pg = {"page_id": 1, "url": "https://www.youtube.com/watch?v=abcdefghijk", "host": "www.youtube.com",
          "depth": 0, "scope": "page", "reach": ["youtube.com"], "focus": [], "max_depth": 0,
          "seed_id": 1, "kind": "page"}
    assert asyncio.run(crawler.read_page(pg)) == "done" and finished == [("done", "kept, 2 passages")]
