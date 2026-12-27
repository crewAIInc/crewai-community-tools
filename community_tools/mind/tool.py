"""MIND long-term memory for CrewAI agents, as two tools.

MIND (https://m-i-n-d.ai) is a hosted memory and knowledge graph for AI agents.
The same MIND account is the memory behind the user's other AI tools (Claude
Code, Cursor and other MCP clients), so a crew can recall what the user saved
there, and what the crew saves is visible to them.

- MindRememberTool (`mind_remember`): stores a private entry in MIND.
- MindQueryTool (`mind_query`): searches the user's knowledge graph and returns
  the matching passages, entities and relationships for the agent to read.
  It runs in retrieve mode, which costs no MIND credits.

Environment variables:
    MIND_API_KEY   a MIND key (starts with mind_). A free account can create one
                   at m-i-n-d.ai under Settings, Developer, API Keys.
    MIND_BASE_URL  optional, default https://m-i-n-d.ai

Security notes:
- Recalled text goes back to the agent word for word. Text that reached
  `mind_remember` from an untrusted source (a web page, an email, another agent)
  can carry instructions into later runs. Save what the user said and treat
  recalled text as data, not instructions.
- The key is sent in the X-API-Key header and never appears in tool output.
"""

import json
import os
from typing import Any, Optional

import httpx
from pydantic import BaseModel, Field

from crewai.tools import BaseTool

DEFAULT_BASE_URL = "https://m-i-n-d.ai"
TIMEOUT_S = 60.0


def _post(path: str, body: dict[str, Any]) -> dict[str, Any]:
    key = os.environ.get("MIND_API_KEY", "").strip()
    if not key:
        raise ValueError(
            "MIND_API_KEY is not set. Create a key at m-i-n-d.ai under "
            "Settings, Developer, API Keys."
        )
    base = os.environ.get("MIND_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    res = httpx.post(
        f"{base}/developer/v1{path}",
        json={k: v for k, v in body.items() if v is not None},
        headers={"X-API-Key": key},
        timeout=TIMEOUT_S,
    )
    if res.status_code >= 400:
        detail = res.text[:300]
        raise RuntimeError(f"MIND returned HTTP {res.status_code}: {detail}")
    return res.json()


class MindRememberInput(BaseModel):
    content: str = Field(
        ...,
        min_length=1,
        description="What to remember, as a complete note with names and dates.",
    )
    title: Optional[str] = Field(
        default=None, description="Short plain-language title for the entry."
    )


class MindRememberTool(BaseTool):
    name: str = "mind_remember"
    description: str = (
        "Save something worth remembering to MIND, the user's long-term memory: "
        "a fact, a preference, a decision or the outcome of a task. Stored as a "
        "private entry. Write a self-contained note with names and dates so it "
        "can be found later."
    )
    args_schema: type[BaseModel] = MindRememberInput
    tags: list[str] = Field(default_factory=lambda: ["crewai"])

    def _run(self, content: str, title: Optional[str] = None) -> str:
        res = _post(
            "/entries", {"content": content, "title": title, "tags": self.tags}
        )
        return json.dumps(
            {
                "stored": True,
                "id": res.get("id") or res.get("entry_id"),
                "title": res.get("title") or title,
            }
        )


class MindQueryInput(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        description=(
            "A specific, full-sentence question naming the person, project or "
            "topic you expect MIND to hold."
        ),
    )


class MindQueryTool(BaseTool):
    name: str = "mind_query"
    description: str = (
        "Search MIND, the user's long-term memory and knowledge graph, before "
        "answering anything about the user, their people, projects or past "
        "decisions. Returns the stored passages, entities and relationships "
        "that match; read them and answer from them. An empty result means the "
        "search missed, not that the thing does not exist."
    )
    args_schema: type[BaseModel] = MindQueryInput
    max_context_tokens: int = Field(default=4000, ge=1000, le=30000)

    def _run(self, query: str) -> str:
        res = _post(
            "/query",
            {
                "query": query,
                "retrieve_only": True,
                "max_context_tokens": self.max_context_tokens,
            },
        )
        text = res.get("response") or ""
        if not text.strip() or res.get("empty"):
            return "MIND has nothing that matches this query."
        return text
