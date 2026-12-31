"""ScrapeBeaver tools for CrewAI agents: live Google results, and the answers AI assistants give.

Copy this folder into your project and install `requirements.txt`. The tools read
SCRAPEBEAVER_API_KEY from the environment when they are called.
"""

import json
import os
import time
from typing import Any, Literal

from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, Field
from scrapebeaver import ScrapeBeaver, ScrapeBeaverError

KEY_URL = "https://scrapebeaver.com/account"
NO_KEY = f"Error: SCRAPEBEAVER_API_KEY is not set. Create a key at {KEY_URL}"

# One request waits this long for an assistant's answer; the tool then asks again until `timeout`.
WAIT_SECONDS = 25
UNFINISHED = ("queued", "running")


def _env_vars() -> list[EnvVar]:
    return [EnvVar(name="SCRAPEBEAVER_API_KEY", description="API key for ScrapeBeaver", required=True)]


def _api_key() -> str:
    return (os.environ.get("SCRAPEBEAVER_API_KEY") or "").strip()


def _error(exc: ScrapeBeaverError) -> str:
    status = f" (HTTP {exc.status})" if exc.status else ""
    return f"Error: ScrapeBeaver{status}: {(exc.detail or exc.message)[:300]}"


def _pick(row: dict[str, Any], *keys: str) -> dict[str, Any]:
    return {key: row[key] for key in keys if row.get(key) not in (None, "", [])}


def _json(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False)


class GoogleSearchInput(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="What to search for, as you would type it into Google. At most 500 characters.",
    )
    time_range: Literal["day", "week", "month", "year"] | None = Field(
        default=None,
        description="Only results from the past day, week, month or year. Omit for any time.",
    )


class ScrapeBeaverGoogleSearchTool(BaseTool):
    """Search Google. Returns JSON with the organic results and, when Google shows one, its AI Overview."""

    name: str = "google_search"
    description: str = (
        "Search Google and get the current results: title, link and snippet of each page, plus "
        "Google's AI Overview with its sources when there is one. Use it for current events, for "
        "facts you do not know, or to see what ranks on Google for a query."
    )
    args_schema: type[BaseModel] = GoogleSearchInput
    country: str = Field(default="US", description="Two-letter code of the country to search from.")
    locale: str = Field(default="en", description="Language of the results.")
    max_results: int = Field(default=10, ge=1, le=10, description="Results given to the agent, at most.")
    env_vars: list[EnvVar] = Field(default_factory=_env_vars)

    def _run(self, query: str, time_range: Literal["day", "week", "month", "year"] | None = None) -> str:
        api_key = _api_key()
        if not api_key:
            return NO_KEY
        try:
            with ScrapeBeaver(api_key=api_key) as client:
                answer = client.search(query, country=self.country, locale=self.locale, time_range=time_range)
        except ScrapeBeaverError as exc:
            return _error(exc)

        page = answer.model_dump(mode="json", warnings=False)
        rows = page.get("organic_results") or []
        overview = page.get("ai_overview") or {}
        result: dict[str, Any] = {
            "results": [
                _pick(row, "position", "title", "link", "displayed_link", "snippet", "date")
                for row in rows[: self.max_results]
            ]
        }
        if overview.get("text"):
            result["ai_overview"] = {
                "text": overview["text"].replace("[Highlight start]", "").replace("[Highlight end]", ""),
                "sources": [_pick(source, "title", "link") for source in overview.get("sources") or []],
            }
        if not rows:
            result["note"] = page.get("error") or "Google returned no results for this query."
        return _json(result)


class AskAIAssistantInput(BaseModel):
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="The question, worded as a person would ask it. At most 4000 characters.",
    )
    assistant: Literal["chatgpt", "gemini", "meta_ai"] = Field(
        default="chatgpt", description="Which assistant to ask."
    )


class ScrapeBeaverAskAIAssistantTool(BaseTool):
    """Ask ChatGPT, Gemini or Meta AI. Returns JSON with the answer and the web sources behind it."""

    name: str = "ask_ai_assistant"
    description: str = (
        "Ask ChatGPT, Gemini or Meta AI a question, as a person would in its app, and get the answer "
        "with the web sources it used. Use it to find out what these assistants tell people about a "
        "topic, brand or product. It usually takes 10 to 90 seconds."
    )
    args_schema: type[BaseModel] = AskAIAssistantInput
    timeout: float = Field(default=240, gt=0, description="Seconds to wait for the answer.")
    env_vars: list[EnvVar] = Field(default_factory=_env_vars)

    def _run(self, prompt: str, assistant: Literal["chatgpt", "gemini", "meta_ai"] = "chatgpt") -> str:
        api_key = _api_key()
        if not api_key:
            return NO_KEY
        deadline = time.monotonic() + self.timeout
        try:
            with ScrapeBeaver(api_key=api_key) as client:
                task = client.llm.create(assistant, prompt, wait_seconds=int(min(WAIT_SECONDS, self.timeout)))
                while task.status in UNFINISHED and (left := deadline - time.monotonic()) >= 1:
                    task = client.llm.get(task, wait_seconds=int(min(WAIT_SECONDS, left)))
        except ScrapeBeaverError as exc:
            return _error(exc)

        done = task.model_dump(mode="json", warnings=False)
        if done["status"] in UNFINISHED:
            return f"Error: {assistant} did not answer within {self.timeout:g} seconds."
        if done["status"] != "completed":
            reason = (done.get("error") or {}).get("message") or "no reason given"
            return f"Error: {assistant} gave no answer ({done['status']}): {reason}"
        answer = done.get("answer") or {}
        return _json(
            {
                "assistant": assistant,
                "answer": answer.get("markdown") or answer.get("text"),
                "sources": [_pick(source, "title", "url", "cited") for source in done.get("sources") or []],
            }
        )
