"""Floo community tool for CrewAI.

Calls the Floo MCP server over JSON-RPC. Reads the API key from the
FLOO_KEY environment variable.
"""

import json
import os

import httpx
from pydantic import BaseModel, Field

from crewai.tools import BaseTool

MCP_URL = "https://api.getfloo.com/mcp"


class FlooMCPCallInput(BaseModel):
    tool_name: str = Field(
        ...,
        description=(
            "Name of the Floo MCP tool to call, for example list_orgs, "
            "list_apps, create_app, plan_deploy, list_deploys, get_logs, "
            "or set_env_var."
        ),
    )
    arguments: str = Field(
        default="{}",
        description=(
            "Arguments for the Floo MCP tool as a JSON object string, "
            'for example "{}" or "{\\"app_id\\": \\"123\\"}".'
        ),
    )


def _parse_response(response: httpx.Response):
    """Parse a JSON or SSE (data: lines) MCP response body."""
    text = response.text.strip()
    if not text:
        return None
    if text.startswith("{"):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return None
    payload = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("data:"):
            data = line[len("data:"):].strip()
            if data and data != "[DONE]":
                try:
                    payload = json.loads(data)
                except json.JSONDecodeError:
                    continue
    return payload


def _extract_text(payload) -> str:
    if payload is None:
        return "Error: empty response from the Floo MCP server."
    if isinstance(payload, dict) and payload.get("error"):
        return f"Error from the Floo MCP server: {json.dumps(payload['error'])}"
    result = payload.get("result") if isinstance(payload, dict) else None
    if isinstance(result, dict):
        content = result.get("content")
        if isinstance(content, list):
            parts = [
                item.get("text", "")
                for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            ]
            if parts:
                return "\n".join(parts)
        if result.get("isError"):
            return f"Error from the Floo MCP tool: {json.dumps(result)}"
        return json.dumps(result)
    return json.dumps(payload)


class FlooMCPTool(BaseTool):
    name: str = "floo_mcp_call"
    description: str = (
        "Call a tool on the Floo MCP server. Use this when you need to run "
        "production web apps on Floo: Floo provides hosting, Postgres, auth, "
        "scheduled jobs, and storage for agents. Common tool_name values are "
        "list_orgs, list_apps, create_app, plan_deploy, list_deploys, "
        "get_logs, and set_env_var. Pass arguments as a JSON object string."
    )
    args_schema: type[BaseModel] = FlooMCPCallInput

    def _run(self, tool_name: str, arguments: str = "{}") -> str:
        api_key = os.environ.get("FLOO_KEY")
        if not api_key:
            return (
                "Error: FLOO_KEY is not set. Set the FLOO_KEY environment "
                "variable to your Floo API key and try again."
            )
        try:
            parsed_arguments = json.loads(arguments) if arguments else {}
        except json.JSONDecodeError as exc:
            return f"Error: arguments is not valid JSON: {exc}"
        if not isinstance(parsed_arguments, dict):
            return "Error: arguments must be a JSON object."

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }

        try:
            with httpx.Client(timeout=60.0) as client:
                init_response = client.post(
                    MCP_URL,
                    headers=headers,
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2024-11-05",
                            "capabilities": {},
                            "clientInfo": {"name": "crewai-floo-tool", "version": "0.1.0"},
                        },
                    },
                )
                session_id = init_response.headers.get("Mcp-Session-Id")
                if session_id:
                    headers["Mcp-Session-Id"] = session_id
                client.post(
                    MCP_URL,
                    headers=headers,
                    json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                )
                call_response = client.post(
                    MCP_URL,
                    headers=headers,
                    json={
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {"name": tool_name, "arguments": parsed_arguments},
                    },
                )
        except httpx.HTTPError as exc:
            return f"Error calling the Floo MCP server: {exc}"

        return _extract_text(_parse_response(call_response))
