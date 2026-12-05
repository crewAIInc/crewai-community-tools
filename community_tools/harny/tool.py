"""Harny memory tools for CrewAI: long-term memory of each person that keeps up when facts change.

Harny gives every customer of an app their own AI agent, one that knows that customer
and acts for them. These two tools bring the part that knows each person to a CrewAI
agent. One tool instance serves one person, fixed when the tool is built, so the agent
cannot choose whose memory it reads or writes.

The app key comes from ``api_key=``, else the HARNY_API_KEY environment variable, else
the key ``harny init`` saved in ``.env``. Without one, building a tool raises
``harny.HarnyMissingKeyError``.

``harny_remember`` stores whatever text the agent passes to it. If the agent reads
untrusted input (a web page, an email, a document from someone else), that text can end
up in the person's long-term memory. Give ``harny_remember`` only to agents whose input
you trust, or check what they save.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any, Literal

from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, Field, PrivateAttr, SecretStr


class HarnyRecallToolSchema(BaseModel):
    """Input accepted by the Harny recall tool."""

    query: str = Field(
        ...,
        min_length=1,
        description="What to look up, in plain words, e.g. 'the Acme pilot budget'.",
    )


class HarnyRememberToolSchema(BaseModel):
    """Input accepted by the Harny remember tool."""

    content: str = Field(
        ...,
        min_length=1,
        description=(
            "One fact worth keeping, written as a full sentence, "
            "e.g. 'Nadia prefers async standups.'"
        ),
    )
    label: str | None = Field(
        default=None, description="An optional short name for the fact."
    )


def _fact_id(user: str, text: str) -> str:
    """A stable id for a saved fact: saying the same thing twice replaces nothing."""
    return hashlib.sha256(f"{user}\n{text}".encode()).hexdigest()


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _code(exc: Exception) -> str:
    return getattr(exc, "error_code", None) or type(exc).__name__


def _is_unknown_person(exc: Exception) -> bool:
    return str(_code(exc)).replace("_", "-") == "user-not-found-in-app"


class HarnyMemoryToolBase(BaseTool):
    """Shared setup for the Harny memory tools: one tool instance serves one person."""

    user: str = Field(
        ...,
        min_length=1,
        description="Your id for the person this agent is talking to.",
    )
    level: Literal["low", "medium", "high", "extra-high"] = Field(
        default="medium",
        description="How much evidence recall may return.",
    )
    api_key: SecretStr | None = Field(
        default=None,
        exclude=True,
        description=(
            "Harny app key (starts with fsa_). "
            "Defaults to HARNY_API_KEY, then the key `harny init` saved in .env."
        ),
    )
    base_url: str | None = Field(
        default=None,
        description="Harny API address. Defaults to https://api.harny.ai.",
    )
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="HARNY_API_KEY",
                description=(
                    "Harny app key (starts with fsa_). A key passed as api_key= "
                    "is used first."
                ),
                required=True,
            ),
        ]
    )

    _client: Any = PrivateAttr(default=None)
    _error_type: type[Exception] = PrivateAttr(default=Exception)

    def __init__(self, *, client: Any = None, **kwargs: Any) -> None:
        """Accept an optional ready harny.SyncHarnyClient, whose lifetime the caller owns."""
        super().__init__(**kwargs)
        try:
            from harny import HarnyError, SyncHarnyClient
        except ImportError as exc:
            raise ImportError(
                "Install Harny with `pip install -r requirements.txt` "
                "(or `pip install harny`)."
            ) from exc
        self._error_type = HarnyError
        if client is None:
            key = self.api_key.get_secret_value() if self.api_key else None
            client = SyncHarnyClient(api_key=key, base_url=self.base_url)
        self._client = client

    def _add_person(self) -> None:
        """Add the person to the Harny app: the first save for someone it has not seen."""
        ensure_user = getattr(self._client, "ensure_user", None)
        if callable(ensure_user):  # harny 0.1.9 and later
            ensure_user(self.user)
            return
        # harny 0.1.8 has no public call that adds a person without an email:
        # provision_user needs one and moves the client to that person's own key.
        # So this sends POST /users with your id only (the request the next SDK
        # release wraps as ensure_user) through the client's own request method, on
        # the client's own address and app key. No address or key is rebuilt here.
        self._client._request_json(
            "POST",
            "/users",
            json_body={"identifier": self.user, "identifier_type": "app_id"},
            auth_mode="app",
        )


class HarnyRecallTool(HarnyMemoryToolBase):
    """Look up what is remembered about the person, with the date each fact happened."""

    name: str = "harny_recall"
    description: str = (
        "Recall long-term memory for this person across chat sessions: their "
        "preferences, past decisions, plans and anything they told you before. Use it "
        "before answering anything that depends on what they said earlier. Returns "
        "dated facts; where two facts disagree, the newer one wins."
    )
    args_schema: type[BaseModel] = HarnyRecallToolSchema

    def _run(self, query: str) -> str:
        try:
            answer = self._client.recall(query, level=self.level, user=self.user)
        except self._error_type as exc:  # reported to the agent in words, not raised
            if _is_unknown_person(exc):
                return "Nothing is remembered about this yet."
            return f"Memory is unavailable right now ({_code(exc)})."
        lines = []
        for result in answer.results:
            if not result.content.strip():
                continue
            when = str(result.occurredAt)[:10] if result.occurredAt else ""
            lines.append(
                f"- ({when}) {result.content}" if when else f"- {result.content}"
            )
        pending = answer.pending.message if answer.pending else None
        if not lines:
            return "Nothing is remembered about this yet." + (
                f" {pending}" if pending else ""
            )
        return "\n".join(lines) + (f"\n(Note: {pending})" if pending else "")


class HarnyRememberTool(HarnyMemoryToolBase):
    """Save one fact about the person so it is recalled in later conversations."""

    name: str = "harny_remember"
    description: str = (
        "Remember one fact in this person's long-term memory across chat sessions (a "
        "preference, decision, plan or detail they would expect you to remember). Write "
        "it as a full sentence. Saved facts are recalled in later conversations."
    )
    args_schema: type[BaseModel] = HarnyRememberToolSchema

    def _save(self, content: str, label: str | None) -> Any:
        return self._client.ingest_data_point(
            content,
            id=_fact_id(self.user, content),
            label=label,
            timestamp=_now_iso(),
            user=self.user,
        )

    def _run(self, content: str, label: str | None = None) -> str:
        try:
            try:
                receipt = self._save(content, label)
            except self._error_type as exc:
                if not _is_unknown_person(exc):
                    raise
                self._add_person()
                receipt = self._save(content, label)
        except self._error_type as exc:  # reported to the agent in words, not raised
            return f"Could not save that right now ({_code(exc)})."
        return "Already remembered." if receipt.unchanged else "Remembered."
