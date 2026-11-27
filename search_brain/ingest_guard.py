"""
Ingest hardening: input guards shared by the paste (`POST /brain/ingest`) and file-upload
(`POST /brain/ingest/file`) endpoints. Both let an authenticated user set `source_url` and push
bytes; these helpers stop that from becoming a stored XSS, an SSRF, or a memory-DoS.

Kept dependency-light (stdlib only) so it imports cleanly in the request path.
"""
from __future__ import annotations

import ipaddress
import re
import zipfile
from io import BytesIO
from urllib.parse import urlsplit

from loguru import logger

# --- URL sanitization (stored-XSS #4 + SSRF #5b) --------------------------------------------------
# Only real web links are ever a legitimate user-supplied source_url. Anything else is either an
# injection attempt (javascript:/data: → token theft from localStorage) or an internal target
# (SSRF, since source_url is later fetched server-side by the reason/refresh scraper).
_ALLOWED_SCHEMES = {"http", "https"}
# Hostnames that never belong in a user-supplied source_url — loopback/metadata/common service DNS.
_BLOCKED_HOST_RE = re.compile(
    r"^(localhost|.*\.local|.*\.internal|metadata|metadata\.google\.internal)$", re.I)


def _host_is_private(host: str) -> bool:
    """True if the host is an IP literal in a private/loopback/link-local/reserved range, or a
    hostname we never expect to reach the public web (docker service names, cloud metadata)."""
    if not host:
        return True
    h = host.strip("[]").lower()   # strip IPv6 brackets
    if _BLOCKED_HOST_RE.match(h):
        return True
    try:
        ip = ipaddress.ip_address(h)
        return _ip_blocked(ip)
    except ValueError:
        pass
    # not an IP literal. A bare single-label host ("minio", "firecrawl-api") is an internal
    # docker service name — the public web is always dotted (or an IP). Block single-label.
    if "." not in h:
        return True
    # RESOLVE the hostname and block if ANY resolved IP is internal — defeats the trivial bypass of
    # a public-looking name whose A/AAAA record points at 169.254.169.254 / 127.0.0.1 / 10.x
    # (DNS-rebinding-style). Best-effort: on resolution failure, allow (a dead name can't SSRF).
    try:
        import socket
        infos = socket.getaddrinfo(h, None)
        for fam, _t, _p, _c, sockaddr in infos:
            try:
                if _ip_blocked(ipaddress.ip_address(sockaddr[0])):
                    return True
            except ValueError:
                continue
    except Exception:
        return False
    return False


def _ip_blocked(ip) -> bool:
    return bool(ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_reserved or ip.is_multicast or ip.is_unspecified)


def sanitize_source_url(url: str | None) -> str | None:
    """Return the URL only if it's a safe public http(s) link; else None (caller drops it).
    Blocks non-http schemes (javascript:/data:/file:) and private/loopback/link-local/metadata
    hosts. Defense-in-depth: the viewer also scheme-checks before rendering, and the scraper
    should refuse internal targets — this stops the bad value from ever being stored."""
    if not url:
        return None
    u = url.strip()
    if not u or len(u) > 2048:
        return None
    # Reject embedded control chars / whitespace: urlsplit strips \n\r\t before parsing, so a
    # newline-bearing string would pass validation and be stored verbatim — a prompt-injection
    # seed when the URL is later interpolated into an LLM pack (skills compiler) and a
    # header/render-splitting seed. Any real URL percent-encodes these.
    if any(c in u for c in "\n\r\t\x00") or any(ord(c) < 0x20 for c in u):
        return None
    try:
        parts = urlsplit(u)
    except Exception:
        return None
    if parts.scheme.lower() not in _ALLOWED_SCHEMES:
        return None
    if not parts.hostname or _host_is_private(parts.hostname):
        logger.info(f"ingest_guard: rejected non-public source_url host={parts.hostname!r}")
        return None
    return u


# --- Upload size + decompression-bomb guards (DoS #1) ---------------------------------------------
# A .docx is a zip; a small file can declare gigabytes of uncompressed XML (zip bomb). Cap the
# TOTAL declared uncompressed size (read from the central directory — no extraction) before
# python-docx parses it. 300 MB is far above any real document, far below an OOM.
_MAX_DOCX_UNCOMPRESSED = 300 * 1024 * 1024


def docx_bomb_ok(data: bytes) -> bool:
    """False if the uploaded .docx declares an unreasonable uncompressed size (decompression bomb)
    or isn't a valid zip. Reads the zip directory only — never decompresses."""
    try:
        with zipfile.ZipFile(BytesIO(data)) as zf:
            total = sum(max(0, zi.file_size) for zi in zf.infolist())
    except Exception:
        return False   # not a valid zip / .docx → let the caller reject it
    if total > _MAX_DOCX_UNCOMPRESSED:
        logger.warning(f"ingest_guard: docx decompression-bomb guard tripped ({total} bytes declared)")
        return False
    return True


# Server-side extension allow-list (the client `accept=` is advisory only). Mirrors the documents +
# media the pipeline actually handles; anything else is rejected with a clear error rather than
# silently stored as junk text.
ALLOWED_EXTS = {
    # documents
    ".pdf", ".docx", ".md", ".txt", ".csv",
    # images
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tiff",
    # audio
    ".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac",
    # video
    ".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v",
}


def ext_allowed(filename: str) -> bool:
    name = (filename or "").lower()
    return any(name.endswith(e) for e in ALLOWED_EXTS)
