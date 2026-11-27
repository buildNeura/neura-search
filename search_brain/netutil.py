"""
Request facts that security decisions depend on: the client's IP and whether a browser request
came from this install's own pages.

Client IP: request headers are attacker-controlled unless your own proxy overwrites them, so a
header is used only when the operator names it in TRUSTED_PROXY_HEADER. Otherwise the socket
peer address is used. (Threat model A10, docs/design/accounts-and-access.md.)
"""
from __future__ import annotations

import ipaddress
from typing import Optional
from urllib.parse import urlsplit

from fastapi import Request

from config import get_settings

settings = get_settings()


def _valid_ip(value: str) -> Optional[str]:
    value = (value or "").strip()
    if value.startswith("[") and "]" in value:          # [v6]:port
        value = value[1:value.index("]")]
    elif value.count(":") == 1:                          # v4:port
        value = value.split(":", 1)[0]
    try:
        return str(ipaddress.ip_address(value))
    except ValueError:
        return None


def client_ip(request: Request) -> str:
    peer = request.client.host if request.client else ""
    header = (settings.trusted_proxy_header or "").strip().lower()
    if header == "x-forwarded-for":
        # Your proxy APPENDS the address it saw, so the right-most entry is the one it vouches for;
        # anything to its left came from the client and proves nothing. Some proxies add a
        # separate header LINE rather than appending, so every line is read, in order.
        hops = [h for line in request.headers.getlist("x-forwarded-for") for h in line.split(",") if h.strip()]
        if hops:
            ip = _valid_ip(hops[-1])
            if ip:
                return ip
    elif header in ("x-real-ip", "cf-connecting-ip"):
        lines = request.headers.getlist(header)
        ip = _valid_ip(lines[-1]) if lines else None      # the last line is the one the proxy set
        if ip:
            return ip
    elif not header:
        _warn_if_behind_proxy(request, peer)
    return _valid_ip(peer) or peer or "unknown"


_WARNED_PROXY = False


def _warn_if_behind_proxy(request: Request, peer: str) -> None:
    """Behind a reverse proxy with no trusted header, every visitor shares the proxy's address,
    so per-address limits lump everyone together. Say so once, in the log."""
    global _WARNED_PROXY
    if _WARNED_PROXY or not request.headers.get("x-forwarded-for"):
        return
    try:
        private = ipaddress.ip_address(peer).is_private
    except ValueError:
        return
    if private:
        _WARNED_PROXY = True
        from loguru import logger
        logger.warning("requests arrive through a proxy but TRUSTED_PROXY_HEADER is empty: every "
                       "visitor shares one address for rate limits. Set it to the header your proxy "
                       "sets (usually x-forwarded-for).")


def _origin_of(url: str) -> str:
    try:
        u = urlsplit(url)
        given_port = u.port                       # raises ValueError for a malformed port
    except ValueError:
        return ""
    if not u.scheme or not u.hostname:
        return ""
    default = {"https": 443, "http": 80}.get(u.scheme)
    port = f":{given_port}" if given_port and given_port != default else ""
    return f"{u.scheme}://{u.hostname.lower()}{port}"


def same_origin(request: Request) -> bool:
    """True when the request carries no Origin (not a browser cross-site request) or an Origin
    equal to this install's PUBLIC_URL. Development also accepts localhost origins."""
    origin = request.headers.get("origin")
    if origin is None:
        return True
    got = _origin_of(origin)
    if got and got == _origin_of(settings.public_base):
        return True
    if settings.is_development:
        host = urlsplit(got).hostname if got else None
        return host in ("localhost", "127.0.0.1")
    return False
