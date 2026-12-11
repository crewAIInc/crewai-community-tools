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
            content = response.json()["result"]["content"]
            return "".join(part.get("text", "") for part in content if part.get("type") == "text")
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            # No verdict was obtained. Say so; never present this as a clean result.
            return json.dumps({"verdict": None, "error": f"no check was run: {exc}"})
