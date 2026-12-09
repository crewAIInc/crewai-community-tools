"""Run browser tasks on Browser Use Cloud from a CrewAI agent.

Each call starts a run of the Browser Use Cloud agent (API v4) in a cloud
browser, waits for it to finish and returns the agent's final answer. A run
that does not finish within ``timeout`` seconds is cancelled so it stops
using credits.
"""

from __future__ import annotations

import json
import os
from typing import Any

from browser_use_sdk import v4
from pydantic import BaseModel, Field

from crewai.tools import BaseTool, EnvVar

KEY_URL = "https://cloud.browser-use.com/settings?tab=api-keys"


class BrowserUseRunInput(BaseModel):
    task: str = Field(
        ...,
        min_length=1,
        description=(
            "What to do in the browser, in plain language. Name the website "
            "and the exact information or action you need."
        ),
    )
    session_id: str | None = Field(
        default=None,
        description=(
            "Optional session_id from a previous browser_use_run result. Pass "
            "it to continue in the same browser and conversation."
        ),
    )


class BrowserUseRunTool(BaseTool):
    name: str = "browser_use_run"
    description: str = (
        "Give a browser agent a task in plain language. It opens a cloud "
        "browser, navigates websites, clicks, fills forms and extracts data, "
        "then returns its final answer and a session_id for follow-up tasks. "
        "Use it when the answer needs a real browser: pages that need "
        "JavaScript, clicks, forms or several steps."
    )
    args_schema: type[BaseModel] = BrowserUseRunInput
    model: str | None = Field(
        default=None,
        description="Browser Use agent model. None uses the API default.",
    )
    timeout: float = Field(
        default=900,
        description="Seconds to wait for a run before cancelling it.",
    )
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="BROWSER_USE_API_KEY",
                description="API key for Browser Use Cloud",
                required=True,
            ),
        ]
    )

    def _run(self, task: str, session_id: str | None = None) -> str:
        api_key = os.getenv("BROWSER_USE_API_KEY")
        if not api_key:
            return f"Error: BROWSER_USE_API_KEY is not set. Create a key at {KEY_URL}"

        with v4.BrowserUse(api_key=api_key) as client:
            try:
                run = client.runs.create(
                    task, model=self.model, session_id=session_id or None
                )
            except v4.BrowserUseError as exc:
                return _api_error(exc)
            try:
                summary = client.runs.wait_for_completion(run.id, timeout=self.timeout)
            except Exception as exc:
                try:
                    client.runs.cancel(run.id)
                except Exception:
                    pass
                return _wait_error(exc, run, self.timeout)
        return _summary_output(summary)

    async def _arun(self, task: str, session_id: str | None = None) -> str:
        api_key = os.getenv("BROWSER_USE_API_KEY")
        if not api_key:
            return f"Error: BROWSER_USE_API_KEY is not set. Create a key at {KEY_URL}"

        async with v4.AsyncBrowserUse(api_key=api_key) as client:
            try:
                run = await client.runs.create(
                    task, model=self.model, session_id=session_id or None
                )
            except v4.BrowserUseError as exc:
                return _api_error(exc)
            try:
                summary = await client.runs.wait_for_completion(
                    run.id, timeout=self.timeout
                )
            except Exception as exc:
                try:
                    await client.runs.cancel(run.id)
                except Exception:
                    pass
                return _wait_error(exc, run, self.timeout)
        return _summary_output(summary)


def _ids(run: Any) -> str:
    return f"run_id={run.id}, session_id={run.session_id}"


def _summary_output(summary: Any) -> str:
    status = summary.status.value
    if status != "completed":
        error = summary.error or "no error message"
        return f"Error: Browser Use run {status}: {error} ({_ids(summary)})"
    return json.dumps(
        {
            "result": summary.result,
            "session_id": str(summary.session_id),
            "run_id": str(summary.id),
        }
    )


def _api_error(exc: Any) -> str:
    status_code = exc.status_code
    retry = " Retry later." if status_code == 429 or status_code >= 500 else ""
    return f"Error: Browser Use API error {status_code}: {exc.message}.{retry}"


def _wait_error(exc: Exception, run: Any, timeout: float) -> str:
    if isinstance(exc, TimeoutError):
        return (
            f"Error: Browser Use run did not finish within {timeout:g}s and was "
            "cancelled. Try a smaller task or raise the tool's timeout. "
            f"({_ids(run)})"
        )
    if isinstance(exc, v4.BrowserUseError):
        return f"{_api_error(exc)} The run was cancelled. ({_ids(run)})"
    return f"Error: Browser Use run was cancelled after an error: {exc} ({_ids(run)})"
