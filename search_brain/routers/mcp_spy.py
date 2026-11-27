"""
spy MCP server — a SECOND, deliberately tiny MCP endpoint at /brain/spy/mcp.

Why a separate server rather than one more tool on the research one:

  • TOKEN COST. The research server ships ~7k tokens of tool definitions into every
    conversation. An agent that only does fast lookups should not carry 25 research tools it
    will never call. This server is one tool.
  • NO WRONG-TOOL RISK. A developer who connects only this cannot accidentally fire a
    multi-second research call inside a hot loop. That becomes a deployment-time guarantee
    instead of a per-call judgement the model might get wrong.
  • DIFFERENT PROMISE. spy promises latency and literal precision; the research server
    promises depth. Those should be separately connectable.

ITS OWN OAUTH RESOURCE, but tokens are accepted for either. The first cut shared one resource
identifier to avoid touching token validation — and claude.ai rejected it, because RFC 9728 has
the CLIENT verify that the metadata's `resource` matches the server it is addressing. So each
endpoint now advertises its own identifier, and validation accepts both audiences: whoever has
authorised Neura can still add this connector with no second consent.

Both servers share one transport (mcp_transport.py), so a fix lands in both at once: the
protocol-version rule, auth before body, and refusals as tool results with isError (JSON-RPC
errors never reach the model, so a rate-limited caller would otherwise see nothing at all).
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, Response

import mcp_transport
from dev_api import limits, oauth as oauth_mod
from dev_api import spy_tool
from routers.mcp import _for_model, _refusal_struct, _refusal_text

router = APIRouter(prefix="/brain", tags=["mcp-spy"])

SERVER_INSTRUCTIONS = (
    "Neura spy — fast lookup over a research corpus. One tool, one job: find the records that "
    "literally contain what you named.\n\n"
    "Reach for spy when you know WHAT you are looking for: a product, company, place, person, "
    "error string, standard, or any other named thing. Every result is guaranteed to contain the "
    "distinctive terms you searched for — ask about toronto and nothing lacking 'toronto' comes "
    "back. It returns records for you to read; it does not write an answer.\n\n"
    "spy returns records, not a written answer — read them and draw the conclusion yourself. "
    "It is strongest when the query names something; on broader questions it ranks by meaning "
    "and tells you so in the `guarantee` field.\n\n"
    "Results are usually stored and citable. When the corpus has nothing on a topic, spy returns "
    "live web previews instead, clearly marked indexed:false with no id — treat those as leads, "
    "not as established facts, and say so if you repeat them. The material is being stored as "
    "you read it, so the same lookup shortly afterwards returns it stored and citable."
)

TOOLS = [{
    "name": "spy",
    "description": (
        "Fast lookup of records that literally contain the terms you search for. "
        "Use for named things — a product, company, place, person, error message, standard. "
        "Every result contains the distinctive words of your query; nothing merely 'similar' is "
        "returned. Returns records to read, not a written answer. "
        "Strongest on named things; on broader questions it ranks by meaning and reports which "
        "terms it could guarantee. "
        "Results with indexed:false and no node_id are unverified live web previews, not stored "
        "facts; the same query moments later returns them stored and citable."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "query": {"type": "string",
                      "description": "What to look up. Include the distinctive name — those "
                                     "words are required to appear in every result."},
            "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10,
                      "description": "How many records to return. Default 10."},
            "grow": {"type": "boolean", "default": True,
                     "description": "When the corpus holds nothing, fetch live web previews from the "
                                    "web instead. Set false to search only stored material and "
                                    "accept an empty result."},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
}]
_TOOL_NAMES = {t["name"] for t in TOOLS}


async def call_tool(name: str, args: dict, p: oauth_mod.TokenPrincipal, request: Request) -> dict:
    if name not in _TOOL_NAMES:
        raise mcp_transport.InvalidParams(f"unknown tool: {name}")
    try:
        p.require("brain:read")
        await limits.check_rps(p.client_id, await limits.tier_features(p.tenant_id))
        feats = await limits.check_and_record(p.client_id, p.tenant_id, kind="web")
        viewer = await oauth_mod.viewer_for(p)
    except HTTPException as ex:
        return mcp_transport.refusal_result(_refusal_text(ex), _refusal_struct(ex))
    # The caller's IP feeds country-matched discovery on a miss; set on the server, overwriting
    # anything the client sent.
    from netutil import client_ip
    args = {**args, "_ip": client_ip(request)}
    try:
        result = await spy_tool.t_spy(viewer, args, max_results=int(feats.get("api_max_results") or 50))
    except HTTPException as ex:
        return mcp_transport.refusal_result(_refusal_text(ex), _refusal_struct(ex))
    except (KeyError, ValueError, TypeError) as ex:
        raise mcp_transport.InvalidParams(f"invalid arguments for spy: {ex}")
    return mcp_transport.tool_result(_for_model(result))


SERVER = mcp_transport.McpServer(name="neura-spy", version="1.0.0", instructions=SERVER_INSTRUCTIONS,
                                 tools=TOOLS, call_tool=call_tool)


@router.post("/spy/mcp")
async def spy_mcp(request: Request) -> Response:
    return await mcp_transport.serve(SERVER, request)
