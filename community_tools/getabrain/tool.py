"""CrewAI tools that ask verified humans a question through GetABrain.

Environment variables:
    GETABRAIN_API_KEY: GetABrain API key (gab_k_...).
    GETABRAIN_API_SECRET: GetABrain API secret (gab_s_...).
    GETABRAIN_BASE_URL: Optional API base URL override.
"""

from __future__ import annotations

import json
import os
from typing import Any, Literal

from crewai.tools import BaseTool, EnvVar
from getabrain import GetABrain, GetABrainError
from getabrain import TimeoutError as GetABrainTimeoutError
from pydantic import BaseModel, Field, PrivateAttr

QueryType = Literal["yes_no", "multiple_choice", "rating_scale", "text"]
Speed = Literal["relaxed", "standard", "fast", "rush"]

_TERMINAL = ("completed", "cancelled", "failed", "expired")
_TEST_MODE_NOTICE = (
    "Test-mode key: these answers are simulated by an AI stand-in, not real people."
)
_PENDING_HINT = (
    "Real people are answering; this can take minutes to hours. The question stays "
    "open. Call getabrain_get_answers with this query_id later to read the answers."
)
_ENV_VARS = [
    EnvVar(name="GETABRAIN_API_KEY", description="GetABrain API key.", required=True),
    EnvVar(
        name="GETABRAIN_API_SECRET", description="GetABrain API secret.", required=True
    ),
    EnvVar(
        name="GETABRAIN_BASE_URL",
        description="Optional API base URL override.",
        required=False,
    ),
]


def _title_from(question: str) -> str:
    title = " ".join(question.split())
    if len(title) > 255:
        title = title[:252] + "..."
    if len(title) < 5:
        title = (title + " (question)").strip()
    return title


def build_content_data(
    question: str,
    query_type: str,
    options: list[str] | None = None,
    context: str | None = None,
) -> dict[str, Any]:
    """Build the GetABrain ``content_data`` payload for a supported query type.

    Raises:
        ValueError: If the arguments do not fit the query type.
    """
    if query_type not in ("yes_no", "multiple_choice", "rating_scale", "text"):
        raise ValueError(f"Unsupported query_type: {query_type!r}.")
    content: dict[str, Any] = {"question": question}
    if context:
        content["context"] = context
    if query_type == "multiple_choice":
        if not options or len(options) < 2:
            raise ValueError("multiple_choice needs at least 2 options.")
        content["options"] = [
            {"id": str(i + 1), "text": text} for i, text in enumerate(options)
        ]
    elif options:
        raise ValueError("options are only used with query_type='multiple_choice'.")
    if query_type == "rating_scale":
        content.update({"scale_type": "1-5", "scale_min": 1, "scale_max": 5})
    return content


def summarize_query(query: dict[str, Any], *, done: bool) -> dict[str, Any]:
    """Turn a GetABrain query object into a compact result for an agent."""
    test_mode = query.get("test_mode") is True
    options = {
        str(o.get("id")): o.get("text")
        for o in (query.get("content_data") or {}).get("options") or []
        if isinstance(o, dict)
    }
    answers: list[dict[str, Any]] = []
    for response in query.get("responses") or []:
        answer = dict(response.get("response_data") or {})
        ids = answer.get("selected_ids")
        if options and isinstance(ids, list):
            answer["selected_options"] = [options.get(str(i), i) for i in ids]
        if response.get("simulated") is True:
            answer["simulated"] = True
            test_mode = True
        answers.append(answer)
    result: dict[str, Any] = {
        "query_id": query.get("id"),
        "status": "answered" if done else "pending",
        "query_status": query.get("status"),
        "answers_received": len(answers),
        "answers_requested": query.get("required_responses"),
        "answers": answers,
        "test_mode": test_mode,
    }
    if test_mode:
        result["notice"] = _TEST_MODE_NOTICE
    if not done:
        result["hint"] = _PENDING_HINT
    return result


def _is_done(query: dict[str, Any], wanted: int) -> bool:
    return (query.get("completed_responses") or 0) >= wanted or query.get(
        "status"
    ) in _TERMINAL


class GetABrainAskInput(BaseModel):
    """Input schema for GetABrainAskTool."""

    question: str = Field(
        ...,
        description="The question for the human, written so a stranger can answer it.",
    )
    query_type: QueryType = Field(
        default="yes_no",
        description=(
            "Answer format: 'yes_no', 'multiple_choice' (needs options), "
            "'rating_scale' (1 to 5), or 'text' (a short written answer)."
        ),
    )
    options: list[str] | None = Field(
        default=None,
        description="Answer choices for multiple_choice (2 or more). Leave empty otherwise.",
    )
    context: str | None = Field(
        default=None, description="Optional background the human needs to answer well."
    )
    num_responses: int = Field(
        default=1, ge=1, description="How many different people should answer (default 1)."
    )


class GetABrainGetAnswersInput(BaseModel):
    """Input schema for GetABrainGetAnswersTool."""

    query_id: str = Field(
        ..., description="The query_id returned by getabrain_ask_human."
    )


class _GetABrainToolBase(BaseTool):
    """Shared client handling for the GetABrain tools."""

    api_key: str | None = None
    api_secret: str | None = None
    base_url: str | None = None
    client: GetABrain | None = None
    env_vars: list[EnvVar] = Field(default_factory=lambda: list(_ENV_VARS))

    _client: GetABrain | None = PrivateAttr(default=None)

    def _get_client(self) -> GetABrain:
        if self.client is not None:
            return self.client
        if self._client is None:
            key = self.api_key or os.environ.get("GETABRAIN_API_KEY")
            secret = self.api_secret or os.environ.get("GETABRAIN_API_SECRET")
            if not key or not secret:
                raise ValueError(
                    "Set GETABRAIN_API_KEY and GETABRAIN_API_SECRET "
                    "(or pass api_key and api_secret)."
                )
            self._client = GetABrain(
                api_key=key,
                api_secret=secret,
                base_url=self.base_url or os.environ.get("GETABRAIN_BASE_URL"),
            )
        return self._client


class GetABrainAskTool(_GetABrainToolBase):
    """Ask verified humans a question and wait a bounded time for their answers.

    A live key charges the GetABrain balance for each answer. A test-mode key
    returns simulated answers (marked ``simulated``) and never reaches people.
    """

    name: str = "getabrain_ask_human"
    description: str = (
        "Ask real, verified people a question and get their answers. Use it for "
        "judgment calls, taste, approvals, or checks a model should not answer "
        "itself. Returns status 'answered' with the answers, or 'pending' with a "
        "query_id if people have not answered within the wait time; then use "
        "getabrain_get_answers later. With a live key each answer costs money "
        "from the GetABrain balance."
    )
    args_schema: type[BaseModel] = GetABrainAskInput

    max_wait_seconds: float = 60.0
    poll_interval_seconds: float = 5.0
    max_responses: int = 5
    speed: Speed | None = None

    def _run(
        self,
        question: str,
        query_type: QueryType = "yes_no",
        options: list[str] | None = None,
        context: str | None = None,
        num_responses: int = 1,
    ) -> str:
        if num_responses > self.max_responses:
            return (
                f"Error: num_responses is {num_responses}; this tool allows at most "
                f"{self.max_responses}."
            )
        try:
            content = build_content_data(question, query_type, options, context)
            client = self._get_client()
        except ValueError as exc:
            return f"Error: {exc}"
        body: dict[str, Any] = {
            "type": query_type,
            "title": _title_from(question),
            "content_data": content,
            "required_responses": num_responses,
        }
        if self.speed:
            body["speed"] = self.speed
        try:
            created = client.queries.create(**body)
            query_id = created.get("id") or created.get("query_id")
            if not query_id:
                return f"Error: GetABrain did not return a query id: {created}"
            try:
                client.queries.wait_for_responses(
                    query_id,
                    min_responses=num_responses,
                    timeout_s=self.max_wait_seconds,
                    poll_interval_s=self.poll_interval_seconds,
                )
            except GetABrainTimeoutError:
                pass
            query = client.queries.get(query_id)
        except GetABrainError as exc:
            return f"Error: GetABrain error ({exc.status}): {exc.message}"
        return json.dumps(summarize_query(query, done=_is_done(query, num_responses)))


class GetABrainGetAnswersTool(_GetABrainToolBase):
    """Read the current answers to a GetABrain question by its ``query_id``."""

    name: str = "getabrain_get_answers"
    description: str = (
        "Read the answers people have given so far to an earlier "
        "getabrain_ask_human question, by query_id. Free and read-only."
    )
    args_schema: type[BaseModel] = GetABrainGetAnswersInput

    def _run(self, query_id: str) -> str:
        try:
            query = self._get_client().queries.get(query_id)
        except ValueError as exc:
            return f"Error: {exc}"
        except GetABrainError as exc:
            return f"Error: GetABrain error ({exc.status}): {exc.message}"
        wanted = query.get("required_responses") or 1
        return json.dumps(summarize_query(query, done=_is_done(query, wanted)))
