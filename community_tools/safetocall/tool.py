"""SafeToCall: read-only token and contract risk check before an agent swaps, approves or deposits.

Calls the public SafeToCall remote MCP endpoint (free, rate-limited, no key). The tool sends no
transaction. Set SAFETOCALL_API_URL to point at another deployment.
"""

import json
import os

import httpx
from pydantic import BaseModel, Field

from crewai.tools import BaseTool

MCP_TOOL = "check_contract_before_send"


def _no_check(reason: object) -> str:
    """Every failure returns this one shape. No verdict was obtained; never present it as a clean result."""
    return json.dumps({"verdict": None, "error": f"no check was run: {reason}"})


def _rpc_message(response: httpx.Response) -> object:
    """Return the JSON-RPC response from a plain JSON body or from an SSE (text/event-stream) body."""
    if "text/event-stream" not in response.headers.get("content-type", ""):
        return response.json()
    message = None
    for event in response.text.replace("\r\n", "\n").split("\n\n"):
        data = "\n".join(line[5:].strip() for line in event.split("\n") if line.startswith("data:"))
        if data:
            parsed = json.loads(data)
            if isinstance(parsed, dict) and ("result" in parsed or "error" in parsed):
                message = parsed
    if message is None:
        raise ValueError("no JSON-RPC response in the event stream")
    return message


class SafeToCallCheckInput(BaseModel):
    chain_id: int = Field(
        ...,
        description="EVM chain id: 1 Ethereum, 8453 Base, 42161 Arbitrum, 10 Optimism, 137 Polygon, 56 BSC.",
    )
    address: str = Field(
        ...,
        pattern=r"^0x[0-9a-fA-F]{40}$",
        description="0x address of the token, spender or contract (not a ticker).",
    )


class SafeToCallCheckTool(BaseTool):
    name: str = "safetocall_check_contract"
    description: str = (
        "Read-only risk check of an EVM token or contract before a swap, token approval or deposit. "
        "Tokens: simulated buy and sell (honeypot, taxes) and owner powers. Any contract: recent "
        "proxy upgrade, queued timelock change, and who can change it. Returns JSON with verdict "
        "(no_flags_found, caution or stop), reason and not_checked. no_flags_found only means no "
        "listed check raised a warning; it is not an audit. Call it before any transaction to an "
        "address you have not checked."
    )
    args_schema: type[BaseModel] = SafeToCallCheckInput

    def _run(self, chain_id: int, address: str) -> str:
        url = os.environ.get("SAFETOCALL_API_URL", "https://safetocall.xyz").rstrip("/") + "/mcp"
        body = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": MCP_TOOL, "arguments": {"chain_id": chain_id, "address": address}},
        }
        headers = {
            "accept": "application/json, text/event-stream",
            "mcp-protocol-version": "2025-06-18",
        }
        try:
            response = httpx.post(url, json=body, headers=headers, timeout=30.0)
            response.raise_for_status()
            message = _rpc_message(response)
            if not isinstance(message, dict):
                return _no_check("unexpected response body")
            if message.get("error") is not None:
                error = message["error"]
                return _no_check(error.get("message", error) if isinstance(error, dict) else error)
            result = message.get("result")
            if not isinstance(result, dict):
                return _no_check("the response has no result")
            parts = result.get("content") or []
            text = "".join(
                part.get("text", "") for part in parts if isinstance(part, dict) and part.get("type") == "text"
            )
            if result.get("isError"):
                return _no_check(text or "the tool reported an error")
            try:
                answer = json.loads(text)
            except ValueError:
                answer = None
            if not isinstance(answer, dict) or "verdict" not in answer:
                return _no_check("the answer carries no verdict")
            return text
        except (httpx.HTTPError, KeyError, ValueError, AttributeError, TypeError) as exc:
            return _no_check(exc)
