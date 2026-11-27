"""
YouTube retrieval for query-driven growth — the transcript path.

A youtube.com/watch page is a JS shell: Firecrawl gets no prose from it, so the scrape ladder can
never turn a video into a node (which is why YouTube sat on the discover denylist). But videos DO
carry dense text — their caption track. This client fetches captions via youtube-transcript-api
(YouTube's timedtext endpoint: no video download, no STT, no LLM) plus title/channel/thumbnail from
the keyless oEmbed endpoint, and shapes the result like a firecrawl.scrape() page dict — so the
grow deepen/enrich paths treat a video exactly like any other page (sanitize → archive → tile →
re-embed) with zero downstream changes. Paragraphs are prefixed with a [mm:ss] timestamp, so cited
answers can deep-link to the moment in the video (watch?v=ID&t=SECONDS).

Cost: a few small HTTP requests per video — free. Every request goes through crawl_policy like
any other page: YouTube's robots.txt is obeyed for each address the caption library asks for,
YouTube's pace is kept, and our own User-Agent is sent. When YouTube says no (robots.txt, a block,
a rate limit), nothing retries another way.

In practice YouTube's robots.txt disallows the caption addresses (/api/ and /youtubei/), so a
video is read from its watch page instead, which robots.txt allows: title, channel, date and the
full description (chapters and links included). A video whose description is too thin keeps its
snippet node. Audio is never downloaded from YouTube: its terms forbid it. A company's own videos
are transcribed from the files themselves (upload them; speech to text is the operator's model,
clients/speech.py).
"""
from __future__ import annotations

import asyncio
import html as _html
import json as _json
import re
from typing import Any, Optional

from loguru import logger

# Guarded import: a container without the dep must not crash at import time — YouTube results
# simply keep their snippet nodes until the dependency lands.
try:
    import youtube_transcript_api as _yta_mod
    from youtube_transcript_api import YouTubeTranscriptApi
except Exception:                                          # dep missing entirely
    _yta_mod = None                                        # type: ignore[assignment]
    YouTubeTranscriptApi = None                            # type: ignore[assignment]

import crawl_policy


def _exc(*names: str) -> tuple:
    """Exception classes by name from the lib, tolerant of version differences. An empty tuple in
    an `except` clause matches nothing — safe fallback when a class doesn't exist in this version."""
    return tuple(t for t in (getattr(_yta_mod, n, None) for n in names) if isinstance(t, type))


# Preferred-language miss → fall back to ANY available track (below); give-up = no captions to get.
_NO_ENGLISH = _exc("NoTranscriptFound")
_GIVE_UP = _exc("TranscriptsDisabled", "NoTranscriptFound", "VideoUnavailable",
                "AgeRestricted", "VideoUnplayable", "InvalidVideoId")

_ID = r"[A-Za-z0-9_-]{8,20}"       # canonical ids are 11 chars; tolerate variants
_VID_RES = (
    re.compile(r"(?:youtube\.com|youtube-nocookie\.com)/watch\?(?:[^#\s]*&)?v=(" + _ID + ")"),
    re.compile(r"youtu\.be/(" + _ID + r")(?:[?&#]|$)"),
    re.compile(r"(?:youtube\.com|youtube-nocookie\.com)/(?:embed|shorts|live|v)/(" + _ID + r")(?:[?&#]|$)"),
)


def video_id(url: str) -> Optional[str]:
    """The 11-char video id from any YouTube video URL form (watch/short/embed/live/youtu.be),
    else None (channels, playlists, and search pages are NOT videos)."""
    u = (url or "").strip()
    for rx in _VID_RES:
        m = rx.search(u)
        if m:
            return m.group(1)
    return None


def is_video(url: str) -> bool:
    return video_id(url) is not None


# A CHANNEL page (/@handle, /channel/UC…, /c/Name, /user/Name) is the same JS shell as a watch page,
# but it isn't a video — so the transcript path doesn't apply and Firecrawl stores YouTube's footer
# chrome ("About Press Copyright Contact us Creators…") as if it were content. Found live
# 2026-07-25: the node for @teacherscafeteria5327 was 100% chrome and still ranked #1, purely
# because its LABEL carried the queried token. Channels get their own fetch: og: metadata for the
# channel's real name/description, plus the keyless uploads feed for what it actually publishes.
_CHANNEL_RES = (
    re.compile(r"youtube\.com/(@[A-Za-z0-9_.\-]{1,60})(?:[/?#]|$)"),
    re.compile(r"youtube\.com/channel/(UC[A-Za-z0-9_\-]{20,24})(?:[/?#]|$)"),
    re.compile(r"youtube\.com/c/([A-Za-z0-9_.\-]{1,60})(?:[/?#]|$)"),
    re.compile(r"youtube\.com/user/([A-Za-z0-9_.\-]{1,60})(?:[/?#]|$)"),
)
_EXTERNAL_ID = re.compile(r'"(?:externalId|channelId)"\s*:\s*"(UC[A-Za-z0-9_\-]{20,24})"')
_OG = re.compile(r'<meta\b[^>]{0,300}?property="og:(title|description|image)"[^>]{0,300}?'
                 r'content="([^"]{0,600})"', re.I)
_OG_REV = re.compile(r'<meta\b[^>]{0,300}?content="([^"]{0,600})"[^>]{0,300}?'
                     r'property="og:(title|description|image)"', re.I)
_FEED_TITLE = re.compile(r"<title>(.{0,300}?)</title>", re.S)
_FEED_LINK = re.compile(r"<link[^>]{0,200}?href=\"(https://www\.youtube\.com/watch\?v=[^\"]{1,60})\"")
_FEED_PUB = re.compile(r"<published>([0-9T:\-+.Z]{0,40})</published>")
_FEED_DESC = re.compile(r"<media:description>(.{0,1200}?)</media:description>", re.S)
_CHANNEL_HTML_CAP = 1_500_000
_FEED_CAP = 512_000


def channel_ref(url: str) -> Optional[str]:
    """The channel handle/id from any YouTube channel URL form, else None."""
    u = (url or "").strip()
    for rx in _CHANNEL_RES:
        m = rx.search(u)
        if m:
            return m.group(1)
    return None


def is_channel(url: str) -> bool:
    return video_id(url) is None and channel_ref(url) is not None


def handles(url: str) -> bool:
    """True when this client — not the generic scraper — should fetch the URL."""
    return is_video(url) or is_channel(url)


def available() -> bool:
    return YouTubeTranscriptApi is not None


# ---------------------------------------------------------------------------
# Transcript (sync lib → always called via asyncio.to_thread)

class NotAllowed(Exception):
    """crawl_policy said no to one of the caption library's requests."""


def _polite_session(loop: asyncio.AbstractEventLoop):
    """A requests.Session for the caption library (which runs in a worker thread) whose every
    request is first admitted by crawl_policy on the service's event loop — robots.txt and
    YouTube's pace — and carries our User-Agent."""
    import requests
    from requests.adapters import HTTPAdapter

    class _Polite(HTTPAdapter):
        def send(self, request, **kw):
            why = asyncio.run_coroutine_threadsafe(
                crawl_policy.admit(request.url, max_wait=20.0), loop).result(timeout=30)
            if why:
                raise NotAllowed(why)
            request.headers["User-Agent"] = crawl_policy.user_agent()
            resp = super().send(request, **kw)
            loop.call_soon_threadsafe(crawl_policy.note_status, request.url, resp.status_code,
                                      resp.headers.get("retry-after"))
            return resp

    s = requests.Session()
    s.headers["User-Agent"] = crawl_policy.user_agent()
    s.mount("https://", _Polite())
    s.mount("http://", _Polite())
    return s


def _pick_transcript(vid: str, session):
    """One fetch: English first, else the first available track of any language
    (TranscriptList iterates manually-created tracks before auto-generated ones)."""
    api = YouTubeTranscriptApi(http_client=session)
    try:
        return api.fetch(vid, languages=("en", "en-US", "en-GB"))
    except _NO_ENGLISH:
        tr = next(iter(api.list(vid)), None)
        return tr.fetch() if tr is not None else None


def _transcript(vid: str, session) -> tuple[list[tuple[float, str]], str]:
    """(segments [(start_sec, text)...], language_code). [] when the video simply has no usable
    captions; a refusal or block raises, and the caller keeps its snippet."""
    try:
        fetched = _pick_transcript(vid, session)
    except _GIVE_UP:
        return [], ""                                      # no captions
    if fetched is None:
        return [], ""
    segs = [(float(getattr(s, "start", 0.0) or 0.0), str(getattr(s, "text", "") or ""))
            for s in fetched]
    return segs, str(getattr(fetched, "language_code", "") or "")


# ---------------------------------------------------------------------------
# Formatting: caption snippets → timestamped paragraphs the tiler can work with

_BRACKET_ONLY = re.compile(r"^\s*[\[\(][^\])]{0,30}[\])]\s*$")   # "[Music]", "(Applause)"


def _ts(sec: float) -> str:
    s = max(0, int(sec))
    h, m, s = s // 3600, (s % 3600) // 60, s % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _format(segs: list[tuple[float, str]], title: str, channel: str) -> str:
    """Group caption snippets into ~550-char / ≤90s paragraphs, each opening with its [mm:ss]
    timestamp (deep-linkable via watch?v=ID&t=SECONDS). Auto-captions have no punctuation, so the
    paragraph breaks double as the sentence structure downstream cleaners split on."""
    paras: list[str] = []
    cur: list[str] = []
    cur_start, cur_len = 0.0, 0
    for start, text in segs:
        text = _html.unescape(" ".join(text.split()))
        if not text or _BRACKET_ONLY.match(text):
            continue
        if not cur:
            cur_start = start
        cur.append(text)
        cur_len += len(text) + 1
        if cur_len >= 550 or (start - cur_start) >= 90:
            paras.append(f"[{_ts(cur_start)}] " + " ".join(cur))
            cur, cur_len = [], 0
    if cur:
        paras.append(f"[{_ts(cur_start)}] " + " ".join(cur))
    lead = f'Transcript of the YouTube video "{title}"' + (f" by {channel}." if channel else ".")
    return "\n\n".join([lead] + paras)


# ---------------------------------------------------------------------------
# oEmbed metadata (keyless, not IP-gated): title + channel + thumbnail

async def _oembed(canonical: str) -> dict[str, str]:
    import json as _json
    from urllib.parse import urlencode
    try:
        r = await crawl_policy.fetch(
            "https://www.youtube.com/oembed?" + urlencode({"url": canonical, "format": "json"}),
            timeout=8.0, max_bytes=64_000, max_wait=8.0)
        if r.status >= 400:
            return {}
        d = _json.loads(r.text)
        return {"title": (d.get("title") or "").strip(),
                "channel": (d.get("author_name") or "").strip(),
                "thumbnail": (d.get("thumbnail_url") or "").strip()}
    except Exception as e:
        logger.info(f"youtube: oembed failed for {canonical}: {e}")
        return {}


async def _get_text(url: str, timeout: float, cap: int) -> str:
    """One polite bounded GET (crawl_policy) returning at most `cap` characters. Never raises."""
    try:
        r = await crawl_policy.fetch(url, timeout=timeout, max_bytes=cap * 4,
                                     extra_headers={"Accept-Language": "en-US,en;q=0.9"},
                                     max_wait=timeout / 2)
        return r.text[:cap] if r.status < 400 else ""
    except crawl_policy.Refused as e:
        logger.info(f"youtube: not fetching {url}: {e}")
        return ""
    except Exception as e:
        logger.info(f"youtube: fetch failed for {url}: {type(e).__name__}")
        return ""


def _og_map(html: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for key, val in _OG.findall(html):
        out.setdefault(key.lower(), _html.unescape(val).strip())
    for val, key in _OG_REV.findall(html):
        out.setdefault(key.lower(), _html.unescape(val).strip())
    return out


async def fetch_channel(url: str, timeout: float = 20.0) -> Optional[dict[str, Any]]:
    """A YouTube CHANNEL as a page dict, or None when it can't be read.

    Two keyless requests, no API key and no browser render: the channel page (for its real name,
    description and avatar via og: tags) and the public uploads feed (for what it actually
    publishes). The body is the channel's own description plus its recent upload titles — real
    content that answers "what is this channel", instead of YouTube's site-wide footer."""
    ref = channel_ref(url)
    if not ref:
        return None
    canonical = (f"https://www.youtube.com/channel/{ref}" if ref.startswith("UC")
                 else f"https://www.youtube.com/{ref}" if ref.startswith("@")
                 else url.split("?")[0])
    html = await _get_text(canonical, timeout, _CHANNEL_HTML_CAP)
    og = _og_map(html) if html else {}
    cid = ref if ref.startswith("UC") else ""
    if not cid and html:
        m = _EXTERNAL_ID.search(html)
        cid = m.group(1) if m else ""
    title = og.get("title") or (ref if not ref.startswith("UC") else "YouTube channel")
    desc = og.get("description") or ""
    image = og.get("image") or ""
    uploads: list[str] = []
    if cid:
        feed = await _get_text(f"https://www.youtube.com/feeds/videos.xml?channel_id={cid}",
                               timeout, _FEED_CAP)
        # Per-entry parsing (not one long regex): each field is independently optional, and a feed
        # with a missing field must not silently drop every entry after it.
        for chunk in (feed or "").split("<entry>")[1:16]:
            entry = chunk.split("</entry>")[0]
            tm, lm = _FEED_TITLE.search(entry), _FEED_LINK.search(entry)
            t = " ".join(_html.unescape(tm.group(1)).split())[:200] if tm else ""
            if not t:
                continue
            pm, dm = _FEED_PUB.search(entry), _FEED_DESC.search(entry)
            day = (pm.group(1)[:10] if pm else "")
            row = f"- {t}" + (f" ({day})" if len(day) == 10 else "")
            if lm:
                row += f" — {lm.group(1)}"
            if dm:
                d = " ".join(_html.unescape(dm.group(1)).split())[:500]
                if d:
                    row += f"\n  {d}"
            uploads.append(row)
    parts = [f'YouTube channel "{title}".']
    if desc:
        parts.append(desc[:4000])
    if uploads:
        parts.append(f"{len(uploads)} recent upload(s):\n" + "\n".join(uploads))
    md = "\n\n".join(parts)
    # Lower floor than the video path (200): a channel's own name + description + upload titles is
    # already more than the snippet it would otherwise keep, and infinitely more than YouTube chrome.
    if len(md) < 120:
        logger.info(f"youtube: channel {ref} has no readable description/uploads — keeping snippet")
        return None
    logger.info(f"youtube: channel page ok for {ref} ({len(uploads)} recent uploads)")
    return {"url": canonical, "title": f"{title} — YouTube channel", "markdown": md, "html": "",
            "content": md, "status": 200, "images": [image] if image.startswith("https://") else [],
            "published_date": None, "channel": title, "channel_id": cid}


_PLAYER = re.compile(r"ytInitialPlayerResponse\s*=\s*")
_WATCH_CAP = 3_000_000


def _player(html: str) -> dict:
    """The JSON the watch page carries about its video (ytInitialPlayerResponse), or {}."""
    m = _PLAYER.search(html or "")
    if not m:
        return {}
    try:
        obj, _end = _json.JSONDecoder().raw_decode(html, m.end())
    except ValueError:
        return {}
    return obj if isinstance(obj, dict) else {}


async def watch_card(vid: str, timeout: float = 20.0) -> Optional[dict[str, Any]]:
    """A video as described by its own watch page (which YouTube's robots.txt allows): title,
    channel, date and full description. None when the page cannot be read or says too little."""
    canonical = f"https://www.youtube.com/watch?v={vid}"
    pr = _player(await _get_text(canonical, timeout, _WATCH_CAP))
    vd = pr.get("videoDetails") or {}
    mf = (pr.get("microformat") or {}).get("playerMicroformatRenderer") or {}
    if str(vd.get("videoId") or vid) != vid:
        return None
    title = str(vd.get("title") or "").strip()
    channel = str(vd.get("author") or "").strip()
    desc = str(vd.get("shortDescription") or "").strip()
    if not title or len(desc) < 200:
        return None
    date = str(mf.get("publishDate") or mf.get("uploadDate") or "")[:10] or None
    words = [str(k) for k in (vd.get("keywords") or [])][:30]
    lines = [f'The YouTube video "{title}"' + (f" by {channel}." if channel else "."), "", desc]
    if words:
        lines += ["", "Keywords: " + ", ".join(words)]
    md = "\n".join(lines)[:80_000]
    thumb = f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg"
    logger.info(f"youtube: {vid} read from its watch page ({len(desc)} characters of description)")
    return {"url": canonical, "title": title, "markdown": md, "html": "", "content": md,
            "status": 200, "images": [thumb], "published_date": date,
            "channel": channel, "video_id": vid, "transcript": False}


async def fetch_page(url: str, timeout: float = 25.0) -> Optional[dict[str, Any]]:
    """YouTube 'scrape': captions + oEmbed → the same dict shape firecrawl.scrape() returns
    ({url,title,markdown,html,content,status,images,published_date}), or None when the video has
    no usable captions / is blocked (caller keeps its snippet node). The thumbnail rides `images`
    so the node gets a lead image like any scraped page."""
    vid = video_id(url)
    if not vid:
        # Not a video. A CHANNEL still has real text (description + uploads) and must never fall
        # through to the generic scraper, which only ever gets YouTube's chrome.
        return await fetch_channel(url, timeout=min(timeout, 20.0)) if is_channel(url) else None
    if not available():
        return await watch_card(vid, timeout=min(timeout, 20.0))
    canonical = f"https://www.youtube.com/watch?v={vid}"
    meta_task = asyncio.ensure_future(_oembed(canonical))
    try:
        session = _polite_session(asyncio.get_running_loop())
        segs, lang = await asyncio.wait_for(
            asyncio.to_thread(_transcript, vid, session), timeout=timeout)
    except Exception as e:
        meta_task.cancel()
        logger.info(f"youtube: transcript unavailable for {vid} ({type(e).__name__}: {e})")
        return await watch_card(vid, timeout=min(timeout, 20.0))
    if not segs:
        meta_task.cancel()
        logger.info(f"youtube: no captions for {vid}")
        return await watch_card(vid, timeout=min(timeout, 20.0))
    try:
        meta = await meta_task
    except Exception:
        meta = {}
    title = meta.get("title") or f"YouTube video {vid}"
    channel = meta.get("channel") or ""
    thumb = meta.get("thumbnail") or f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg"
    md = _format(segs, title, channel)[:80_000]            # match firecrawl's per-page raw cap
    if len(md) < 200:                                      # transcript too thin to beat the snippet
        return None
    logger.info(f"youtube: transcript ok for {vid} ({len(segs)} segments, lang={lang or 'en'})")
    return {"url": canonical, "title": title, "markdown": md, "html": "", "content": md,
            "status": 200, "images": [thumb], "published_date": None,
            "channel": channel, "video_id": vid}
