"""
One implementation of the MCP "Streamable HTTP" transport (JSON-RPC 2.0 over POST), shared by
the research server (/brain/mcp) and the quick-lookup server (/brain/spy/mcp).

Written from the MCP specification (revision 2025-06-18) and JSON-RPC 2.0:
  * A POST carries one JSON-RPC message. Batches (JSON arrays) were removed from MCP in
    2025-06-18 and are refused with -32600.
  * Notifications and client responses get 202 Accepted with no body.
  * `MCP-Protocol-Version`: a malformed value is a 400; any well-formed date stamp is served,
    including revisions newer than this code (nothing here depends on the version, and refusing
    an unknown stamp would break every call after `initialize`, which carries no header).
  * GET (a server-to-client event stream) is not offered; the route only accepts POST, so GET
    answers 405 as the specification allows.

The bearer token is checked BEFORE the body is read, so an anonymous caller cannot make this
process buffer or parse anything, and the 401 carries the RFC 9728 metadata pointer that lets a
client discover how to authorise. Browsers are not the clients here (auth is a bearer header,
not a cookie), so there is no cookie-borne request to forge across origins.

Error codes: -32700 parse error, -32600 invalid request, -32601 method not found,
-32602 invalid params (incl. unknown tool), -32603 internal error (details logged, not sent).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

from fastapi import Request, Response
from loguru import logger

from dev_api import oauth as tokens

LATEST_REVISION = "2025-06-18"
REVISIONS_SEEN = frozenset({"2024-11-05", "2025-03-26", "2025-06-18"})
MAX_BODY_BYTES = 16 * 1024 * 1024        # upload_media carries base64 media of up to ~8 MB
_DATE_STAMP = re.compile(r"\d{4}-\d{2}-\d{2}")


class InvalidParams(Exception):
    """Raise from a tool handler to answer -32602 with this message."""


@dataclass
class McpServer:
    name: str
    version: str
    instructions: str
    tools: list[dict]
    # (tool name, arguments, verified principal, request) -> an MCP CallToolResult dict
    call_tool: Callable[[str, dict, tokens.TokenPrincipal, Request], Awaitable[dict]]


def _reply(message: dict, status: int = 200) -> Response:
    return Response(content=json.dumps(message, default=str), status_code=status,
                    media_type="application/json")


def _failure(msg_id: Any, code: int, message: str, status: int = 200) -> Response:
    return _reply({"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}, status)


def tool_result(payload: Any, *, is_error: bool = False) -> dict:
    """A CallToolResult with the payload both as JSON text (for models) and structured content."""
    structured = payload if isinstance(payload, dict) else {"result": payload}
    return {"content": [{"type": "text", "text": json.dumps(payload, default=str)}],
            "structuredContent": structured, "isError": bool(is_error)}


async def serve(server: McpServer, request: Request) -> Response:
    revision = request.headers.get("mcp-protocol-version")
    if revision is not None:
        if not _DATE_STAMP.fullmatch(revision):
            return _failure(None, -32600, "MCP-Protocol-Version must be a YYYY-MM-DD revision", 400)
        if revision not in REVISIONS_SEEN:
            logger.info(f"mcp[{server.name}]: client uses revision {revision}; serving it")

    principal = await tokens.dev_principal(request)       # raises 401 before any body is read

    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > MAX_BODY_BYTES:
        return _failure(None, -32600, f"message larger than {MAX_BODY_BYTES} bytes", 413)
    raw = await request.body()
    if len(raw) > MAX_BODY_BYTES:
        return _failure(None, -32600, f"message larger than {MAX_BODY_BYTES} bytes", 413)
    try:
        message = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return _failure(None, -32700, "the body is not valid JSON")
    if isinstance(message, list):
        return _failure(None, -32600, "batched messages are not supported")
    if not isinstance(message, dict):
        return _failure(None, -32600, "a JSON-RPC message must be an object")

    msg_id = message.get("id")
    method = message.get("method")
    if method is None and ("result" in message or "error" in message):
        return Response(status_code=202)                   # a response from the client
    if not isinstance(method, str) or not method:
        return _failure(msg_id, -32600, "the message names no method")
    if "id" not in message:
        return Response(status_code=202)                   # a notification
    params = message.get("params")
    params = params if isinstance(params, dict) else {}

    def result(value: dict) -> Response:
        return _reply({"jsonrpc": "2.0", "id": msg_id, "result": value})

    if method == "initialize":
        asked = params.get("protocolVersion")
        agreed = asked if isinstance(asked, str) and _DATE_STAMP.fullmatch(asked) else LATEST_REVISION
        return result({"protocolVersion": agreed, "capabilities": {"tools": {}},
                       "serverInfo": {"name": server.name, "version": server.version},
                       "instructions": server.instructions})
    if method == "ping":
        return result({})
    if method == "tools/list":
        return result({"tools": server.tools})
    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments")
        if not isinstance(name, str) or not name:
            return _failure(msg_id, -32602, "tools/call needs a tool name")
        try:
            outcome = await server.call_tool(name, arguments if isinstance(arguments, dict) else {},
                                             principal, request)
        except InvalidParams as e:
            return _failure(msg_id, -32602, str(e) or "invalid parameters")
        except Exception as e:
            # Type and place only: the message or locals could carry the caller's arguments.
            tb = e.__traceback__
            while tb is not None and tb.tb_next is not None:
                tb = tb.tb_next
            where = f"{tb.tb_frame.f_code.co_filename.rsplit('/', 1)[-1]}:{tb.tb_lineno}" if tb else "?"
            logger.error(f"mcp[{server.name}]: tool {name!r} raised {type(e).__name__} at {where}")
            return _failure(msg_id, -32603, "the tool failed unexpectedly; try again")
        return result(outcome)
    return _failure(msg_id, -32601, f"unknown method {method!r}")


def refusal_result(text: str, structured: Optional[dict] = None) -> dict:
    """A refusal the calling model can read: delivered as a tool result with isError, because a
    JSON-RPC or HTTP error is swallowed by MCP clients and the model would see nothing."""
    return {"content": [{"type": "text", "text": text}],
            "structuredContent": structured or {"error": text}, "isError": True}
