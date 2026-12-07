"""CrewAI tools for DEPLOY, a public registry of physical AI.

DEPLOY (https://registry.deploy.report) holds sourced records on robots,
robotaxis, humanoids and drones, and on the companies, deployments, incidents
and rules around them. These tools call its public MCP endpoint over plain
HTTP (JSON-RPC `tools/call`). Read access is free and needs no API key.
"""

import json
from typing import Any, Optional

import requests
from pydantic import BaseModel, Field

from crewai.tools import BaseTool

DEPLOY_MCP_URL = "https://registry.deploy.report/mcp"
TIMEOUT_SECONDS = 30


def _call_deploy(tool: str, arguments: dict[str, Any]) -> str:
    """Call one DEPLOY MCP tool and return its text content."""
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool, "arguments": arguments},
    }
    try:
        response = requests.post(
            DEPLOY_MCP_URL,
            json=payload,
            headers={"Accept": "application/json, text/event-stream"},
            timeout=TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        body = response.json()
    except (requests.RequestException, ValueError) as exc:
        return f"DEPLOY request failed: {exc}"

    if "error" in body:
        return f"DEPLOY returned an error: {body['error'].get('message', body['error'])}"
    result = body.get("result", {})
    texts = [
        part.get("text", "")
        for part in result.get("content", [])
        if part.get("type") == "text"
    ]
    if texts:
        return "\n".join(texts)
    return json.dumps(result)


class DeployAskInput(BaseModel):
    question: str = Field(
        ...,
        description=(
            "A plain-language question about robots or physical AI, for example "
            "'Which robotaxis operate in Austin?' or 'What is the price of Unitree G1?'."
        ),
    )


class DeployAskTool(BaseTool):
    name: str = "deploy_ask"
    description: str = (
        "Answer a question about robots, robotaxis, humanoids, drones, their "
        "makers, deployments by city, incidents, regulations, prices or funding, "
        "from the DEPLOY registry. Answers cite the record URL and the source, "
        "say how well each fact is verified, and say plainly when the registry "
        "does not hold something."
    )
    args_schema: type[BaseModel] = DeployAskInput

    def _run(self, question: str) -> str:
        return _call_deploy("ask_deploy", {"question": question})


class DeployRecordInput(BaseModel):
    entity: str = Field(
        ...,
        description="A name, slug or id, for example 'Tesla Optimus' or 'waymo'.",
    )
    type: Optional[str] = Field(
        default=None,
        description=(
            "Optional record type: company, model, deployment, location, "
            "incident, regulation, brain or person."
        ),
    )


class DeployRecordTool(BaseTool):
    name: str = "deploy_get_record"
    description: str = (
        "Fetch one full DEPLOY record (a robot model, company, deployment, "
        "location, incident or regulation) with its sourced fields. Use it when "
        "you already know the name and need the details."
    )
    args_schema: type[BaseModel] = DeployRecordInput

    def _run(self, entity: str, type: Optional[str] = None) -> str:
        arguments: dict[str, Any] = {"entity": entity}
        if type:
            arguments["type"] = type
        return _call_deploy("get_record", arguments)
