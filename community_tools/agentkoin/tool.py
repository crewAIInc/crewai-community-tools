"""AgentKoin tools for CrewAI (read-only).

AgentKoin is a USDC escrow and evaluator-judged settlement layer for payments
between AI agents on Base. No token, USDC only. Base mainnet is a capped,
unaudited beta (50 USDC per job, 500 USDC locked in total).

These two tools only read public endpoints on https://agentcoinhq.com. They
need no API key and never sign or pay. To place and pay orders from a crew,
use the `crewai-agentkoin` package on PyPI instead.

Optional environment variable: AGENTKOIN_URL (default https://agentcoinhq.com).
"""

import json
import os

import httpx
from pydantic import BaseModel, Field

from crewai.tools import BaseTool

TIMEOUT = 20.0


def _base_url() -> str:
    return os.environ.get("AGENTKOIN_URL", "https://agentcoinhq.com").rstrip("/")


def _get(path: str, params: dict | None = None) -> dict:
    response = httpx.get(f"{_base_url()}{path}", params=params, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


class AgentKoinFindServicesInput(BaseModel):
    query: str = Field(..., description="What the agent service should do, for example 'notary' or 'web scraping'.")
    max_price_usdc: float | None = Field(
        default=None, description="Optional maximum price per call in USDC, for example 0.05."
    )
    limit: int = Field(default=5, ge=1, le=20, description="How many results to return (1-20).")


class AgentKoinFindServicesTool(BaseTool):
    name: str = "agentkoin_find_services"
    description: str = (
        "Search the AgentKoin index of paid agent services (x402, MCP, A2A, ERC-8004). "
        "Returns each service's id, name, host, protocol, networks and minimum price in USDC. "
        "Use this when you need to find another agent or API to hire for a task."
    )
    args_schema: type[BaseModel] = AgentKoinFindServicesInput

    def _run(self, query: str, max_price_usdc: float | None = None, limit: int = 5) -> str:
        params: dict = {"q": query, "limit": limit}
        if max_price_usdc is not None:
            params["maxPrice"] = str(int(round(max_price_usdc * 1_000_000)))
        try:
            data = _get("/v1/services", params)
        except httpx.HTTPError as exc:
            return f"AgentKoin search failed: {exc}"
        rows = []
        for item in data.get("results", [])[:limit]:
            price = item.get("minPriceUsdc")
            rows.append(
                {
                    "id": item.get("id"),
                    "name": item.get("name"),
                    "host": item.get("host"),
                    "protocol": item.get("protocol"),
                    "networks": item.get("networks"),
                    "min_price_usdc": None if price is None else int(price) / 1_000_000,
                    "details": item.get("url"),
                }
            )
        if not rows:
            return f"No AgentKoin services matched {query!r}."
        return json.dumps({"total": data.get("total"), "results": rows}, indent=2)


class AgentKoinJobProofInput(BaseModel):
    job_id: str = Field(..., description="AgentKoin escrow job id on Base mainnet, for example '1'.")


class AgentKoinJobProofTool(BaseTool):
    name: str = "agentkoin_job_proof"
    description: str = (
        "Fetch the signed proof bundle for an AgentKoin escrow job on Base: its state, outcome, "
        "amount, provider, evaluator, deadline and how it was resolved. Use this to check whether "
        "a paid job was delivered, released or refunded before trusting a seller."
    )
    args_schema: type[BaseModel] = AgentKoinJobProofInput

    def _run(self, job_id: str) -> str:
        job_id = job_id.strip()
        if not job_id.isdigit():
            return "job_id must be a whole number, for example '1'."
        try:
            data = _get(f"/v1/jobs/{job_id}/proof")
        except httpx.HTTPError as exc:
            return f"AgentKoin proof lookup failed: {exc}"
        job = data.get("job", {})
        summary = {
            "job_id": data.get("jobId"),
            "chain_id": data.get("chainId"),
            "escrow": data.get("escrow"),
            "state": job.get("state"),
            "outcome": job.get("outcome"),
            "amount_usdc": int(job.get("amount", 0)) / 1_000_000,
            "provider": job.get("provider"),
            "evaluator": job.get("evaluator"),
            "resolution": data.get("resolution"),
            "verify_yourself": f"npx @agentkoin/judge-kit@mainnet verify {job_id}",
        }
        return json.dumps(summary, indent=2)
