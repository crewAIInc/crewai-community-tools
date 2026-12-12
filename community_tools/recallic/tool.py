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
`user_id`, which is required. Make the tools per user in a multi-user app.

Security notes:
- Saved memories are returned to the agent word for word in later runs. Text that
  reaches `save_memory` from an untrusted source (a web page, an email, another
  agent) can therefore carry instructions into future prompts: a persistent
  prompt-injection path. Save only what the user said, and treat recalled text
  as data, not instructions.
- The key is sent in a header on every request. Use an https `RECALLIC_URL` for
  any server that is not on this machine; the tool warns when it is not.
"""

import os
import warnings
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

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
MAX_QUERY = 2000
MAX_FACT = 20000
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
# The SDK raises RecallicError (a RuntimeError) for HTTP errors; requests raises OSError subclasses
# for network failures; a missing key or an unreadable response is a ValueError.
CAUGHT = (RuntimeError, OSError, ValueError)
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
        min_length=1,
        max_length=MAX_QUERY,
        description=(
            "What to look up about the user, e.g. 'Which city did I move to?' "
            f"At most {MAX_QUERY} characters."
        ),
    )


class RecallicSaveInput(BaseModel):
    fact: str = Field(
        ...,
        min_length=1,
        max_length=MAX_FACT,
        description=(
            "The fact the user told you, in their words, e.g. 'I moved to Pune in March.' "
            f"At most {MAX_FACT} characters."
        ),
    )


def _error(e: Exception) -> str:
    """A short line for the agent; the SDK's errors never contain the key."""
    text = " ".join(str(e).split()) or type(e).__name__
    return f"Error: {text[:200]}"


class _RecallicTool(BaseTool):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    user_id: str = Field(
        ...,
        min_length=1,
        description="The end user whose memories this tool reads and writes. Required.",
    )
    agent_id: str = "crewai"
    base_url: str = Field(default_factory=lambda: os.environ.get("RECALLIC_URL", "http://localhost:8000"))
    timeout: float = 30.0
    _client: Any = PrivateAttr(default=None)

    def model_post_init(self, __context: Any) -> None:
        super().model_post_init(__context)
        if "cache_function" not in self.model_fields_set:
            self.cache_function = _no_cache
        url = urlparse(self.base_url)
        if url.scheme != "https" and (url.hostname or "") not in LOCAL_HOSTS:
            warnings.warn(
                f"Recallic URL {self.base_url!r} is not https and not on this machine: "
                "the API key would be sent unencrypted.",
                stacklevel=2,
            )

    def _memory(self) -> Memory:
        # Built on first use, so the tool can be created and inspected without a key.
        if self._client is None:
            api_key = os.environ.get("RECALLIC_API_KEY")
            if not api_key:
                raise ValueError("RECALLIC_API_KEY is not set.")
            self._client = Memory(api_key=api_key, base_url=self.base_url, timeout=self.timeout)
        return self._client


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
        try:
            out = self._memory().recall(
                query,
                limit=self.limit,
                agent_id=self.agent_id,
                user_id=self.user_id,
                keep_on_decline=True,
            )
            return format_memories(out, self.limit)
        except CAUGHT as e:  # network, HTTP and SDK errors go back to the agent as text
            return _error(e)


class RecallicSaveTool(_RecallicTool):
    name: str = "save_memory"
    description: str = (
        "Remember a fact the user told you about themselves, in their words "
        "(e.g. 'I moved to Pune in March'), so later conversations can recall it."
    )
    args_schema: type[BaseModel] = RecallicSaveInput

    def _run(self, fact: str) -> str:
        try:
            res = self._memory().store(
                fact,
                agent_id=self.agent_id,
                memory_type="private",
                user_id=self.user_id,
                metadata={"speaker": "User", "source": "crewai-tool"},
            )
        except CAUGHT as e:  # network, HTTP and SDK errors go back to the agent as text
            return _error(e)
        status = res.get("status")
        return {"stored": "Saved.", "skipped_duplicate": "Already remembered."}.get(
            status, f"Not stored ({status})."
        )
