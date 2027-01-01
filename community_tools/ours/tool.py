from typing import Any, Literal, Optional, Type
import json
import os
import requests
from crewai.tools import BaseTool
from pydantic import BaseModel, Field


DEFAULT_MCP_URL = "https://api.ours.meme/api/mcp"
TESTNET_MCP_URL = "https://devapi.ours.meme/api/mcp"


class OursPerpInput(BaseModel):
    """Input schema for OursPerpTool."""

    action: Literal["get_markets", "get_loss_mining", "call_mcp"] = Field(
        default="get_markets",
        description=(
            "Action to run: 'get_markets' lists BNB Chain 50x Pyth perpetual markets "
            "(including 24/7 XAU Gold and XAG Silver), 'get_loss_mining' checks live T+1 "
            "LossMining pool status, and 'call_mcp' invokes a specific Ours MCP tool."
        ),
    )
    market_symbol: Optional[str] = Field(
        default=None,
        description="Optional market ticker such as BTC, ETH, BNB, SOL, XAU, or XAG.",
    )
    mcp_tool_name: Optional[str] = Field(
        default=None,
        description="MCP tool name when action='call_mcp' (e.g. 'get_markets', 'get_price').",
    )
    mcp_arguments: Optional[dict[str, Any]] = Field(
        default=None,
        description="JSON arguments passed to mcp_tool_name when action='call_mcp'.",
    )
    use_testnet: bool = Field(
        default=False,
        description="Set True to use the BNB Chain testnet sandbox MCP instead of mainnet.",
    )


class OursPerpTool(BaseTool):
    """CrewAI tool for Ours.meme BNB Chain 50x Pyth Perpetuals, T+1 LossMining, and 24/7 XAU Gold."""

    name: str = "ours_bnb_perp_tool"
    description: str = (
        "Query Ours.meme on BNB Chain (Chain ID 56): 50x Pyth-backed perpetual markets "
        "(BTC, ETH, BNB, SOL, 24/7 XAU Gold, XAG Silver), live T+1 LossMining pool status, "
        "and non-custodial MCP tool calls (default mainnet https://api.ours.meme/api/mcp; "
        "optional testnet sandbox https://devapi.ours.meme/api/mcp)."
    )
    args_schema: Type[BaseModel] = OursPerpInput
    mcp_url: str = Field(default_factory=lambda: os.getenv("OURS_MCP_URL", DEFAULT_MCP_URL))

    def _post_mcp(self, url: str, tool_name: str, arguments: dict[str, Any]) -> str:
        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        }
        resp = requests.post(
            url,
            json=payload,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            timeout=20,
        )
        resp.raise_for_status()
        return json.dumps(resp.json(), ensure_ascii=False, indent=2)

    def _run(
        self,
        action: Literal["get_markets", "get_loss_mining", "call_mcp"] = "get_markets",
        market_symbol: Optional[str] = None,
        mcp_tool_name: Optional[str] = None,
        mcp_arguments: Optional[dict[str, Any]] = None,
        use_testnet: bool = False,
    ) -> str:
        target_url = TESTNET_MCP_URL if use_testnet else self.mcp_url

        if action == "get_markets":
            args = {"symbol": market_symbol} if market_symbol else {}
            return self._post_mcp(target_url, "get_markets", args)

        if action == "get_loss_mining":
            args = {"symbol": market_symbol} if market_symbol else {}
            return self._post_mcp(target_url, "get_loss_mining_status", args)

        if not mcp_tool_name:
            raise ValueError("mcp_tool_name is required when action='call_mcp'")
        return self._post_mcp(target_url, mcp_tool_name, mcp_arguments or {})
