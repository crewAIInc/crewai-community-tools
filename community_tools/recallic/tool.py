"""Recallic long-term memory for CrewAI agents, as two tools.

Recallic is a self-hosted memory server for AI agents. Storing and recalling use
local models with no LLM calls. When no stored memory answers a question, the
recall tool says there is no record instead of returning near-misses.

- RecallicRecallTool (`recall_memory`): what this user said before that bears on
  the query, each memory dated, or a note that there is no record.
- RecallicSaveTool (`save_memory`): stores a fact the user told the agent.

Environment variables:
    RECALLIC_API_KEY  a Recallic key (role `service` to act for many users)
    RECALLIC_URL      the server, default http://localhost:8000

CrewAI passes no per-run context to a tool, so each tool instance is fixed to one
`user_id`. Make the tools per user in a multi-user app.
"""

import os
from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr
from recallic import Memory

from crewai.tools import BaseTool

NO_RECORD = (
    "No stored memory of this user answers this. If it depends on something "
    "they would have told you before, say you don't have a record of it "
    "rather than guess about their past."
)
HEADER = "Things this user told you before (newest facts win; use only what bears on the question):"
VALIDITY = "(Each memory is dated. A fact stays true until a later memory changes it.)"
NOT_SURE = (
    "Recallic is not sure these answer the message: if none of them does, say "
    "you don't have a record of it rather than guess."
)


def _when(ts: Any) -> str:
    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%d %b %Y")
    except (TypeError, ValueError):
        return ""


def format_memories(out: dict, limit: int = 5) -> str:
    """A recall result as text for the agent, or the no-record note."""
    memories = (out.get("memories") or [])[:limit]
    if not memories:
        return NO_RECORD
    lines = [HEADER, VALIDITY]
    for m in memories:
        when = _when(m.get("timestamp"))
        text = m.get("content_resolved") or m.get("content", "")
        lines.append(f"- [{when}] {text}" if when else f"- {text}")
    if out.get("status") != "CONSISTENT":
        lines.append(NOT_SURE)
    return "\n".join(lines)


def _no_cache(_args: Any = None, _result: Any = None) -> bool:
    # Memory changes during a run (a save, then a recall), so never cache.
    return False


class RecallicRecallInput(BaseModel):
    query: str = Field(
        ...,
        description="What to look up about the user, e.g. 'Which city did I move to?'",
    )


class RecallicSaveInput(BaseModel):
    fact: str = Field(
        ...,
        description="The fact the user told you, in their words, e.g. 'I moved to Pune in March.'",
    )


class _RecallicTool(BaseTool):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    user_id: Optional[str] = None
    agent_id: str = "crewai"
    base_url: str = Field(default_factory=lambda: os.environ.get("RECALLIC_URL", "http://localhost:8000"))
    timeout: float = 30.0
    _client: Any = PrivateAttr(default=None)

    def model_post_init(self, __context: Any) -> None:
        super().model_post_init(__context)
        if "cache_function" not in self.model_fields_set:
            self.cache_function = _no_cache
        api_key = os.environ.get("RECALLIC_API_KEY")
        if not api_key:
            raise ValueError("Set RECALLIC_API_KEY to a Recallic key.")
        self._client = Memory(api_key=api_key, base_url=self.base_url, timeout=self.timeout)


class RecallicRecallTool(_RecallicTool):
    name: str = "recall_memory"
    description: str = (
        "Look up what this user told you in earlier conversations. Use it for "
        "anything about the user's own life, plans or preferences before answering. "
        "If it says there is no record, tell the user so instead of guessing."
    )
    args_schema: type[BaseModel] = RecallicRecallInput
    limit: int = 5

    def _run(self, query: str) -> str:
        out = self._client.recall(
            query[:2000],
            limit=self.limit,
            agent_id=self.agent_id,
            user_id=self.user_id,
            keep_on_decline=True,
        )
        return format_memories(out, self.limit)


class RecallicSaveTool(_RecallicTool):
    name: str = "save_memory"
    description: str = (
        "Remember a fact the user told you about themselves, in their words "
        "(e.g. 'I moved to Pune in March'), so later conversations can recall it."
    )
    args_schema: type[BaseModel] = RecallicSaveInput

    def _run(self, fact: str) -> str:
        res = self._client.store(
            fact[:20000],
            agent_id=self.agent_id,
            memory_type="private",
            user_id=self.user_id,
            metadata={"speaker": "User", "source": "crewai-tool"},
        )
        status = res.get("status")
        return {"stored": "Saved.", "skipped_duplicate": "Already remembered."}.get(
            status, f"Not stored ({status})."
        )
