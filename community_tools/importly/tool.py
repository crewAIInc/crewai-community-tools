"""Importly tools for CrewAI agents.

Importly turns any video or audio link (YouTube, TikTok, X, podcasts and 1,000+
other sites) into files, transcripts and metadata through one REST API, so it
keeps working from servers and agent sandboxes where direct fetches get blocked.

Copy this folder into your project and install `requirements.txt`. The tools read
IMPORTLY_API_KEY from the environment. Get a key at https://www.importly.io/login?mode=signup
(free to try, no card required).
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

import httpx
from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, Field

DEFAULT_BASE_URL = "https://api.importly.io"
DEFAULT_TIMEOUT = 60.0
DEFAULT_POLL_TIMEOUT = 300.0
DEFAULT_POLL_INTERVAL = 3.0
USER_AGENT = "crewai-importly"
ENV = "IMPORTLY_API_KEY"

_ERROR_DETAIL_LIMIT = 300
_DONE = {"completed", "failed"}


class ImportlyError(Exception):
    """An Importly request failed. The message never contains the API key."""

    def __init__(self, message: str, status_code: int | None = None, code: str | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code


def resolve_api_key(value: str | None) -> str:
    """Return ``value`` or ``IMPORTLY_API_KEY``, stripped. Raises if neither is set."""
    key = (value or os.environ.get(ENV) or "").strip()
    if not key:
        raise ImportlyError(
            f"Set {ENV} or pass api_key. Get a key at https://www.importly.io/login?mode=signup"
        )
    return key


def check_url(url: str) -> str:
    """Return ``url`` stripped, or raise if it is not an absolute http(s) URL."""
    url = (url or "").strip()
    if not re.match(r"^https?://[^/\s]+", url, re.IGNORECASE):
        raise ImportlyError(f"Pass an absolute http(s) media URL, such as https://youtu.be/...; got {url!r}.")
    return url


def clean(values: dict[str, Any]) -> dict[str, Any]:
    """Drop unset values."""
    return {key: value for key, value in values.items() if value is not None and value != ""}


def _redact(text: str, api_key: str) -> str:
    return text.replace(api_key, "***") if api_key else text


def _error_from_body(body: Any, status: int, api_key: str) -> ImportlyError:
    """Build an error from Importly's ``{success: false, code, error}`` body."""
    code = None
    detail = ""
    if isinstance(body, dict):
        code = body.get("code")
        detail = str(body.get("error") or body.get("message") or "")
    detail = _redact(detail, api_key)[:_ERROR_DETAIL_LIMIT]
    if status == 401:
        label = "Importly rejected the API key"
    elif status == 402:
        label = "Importly account is out of credits"
    elif status == 429:
        label = "Importly rate limit exceeded"
    else:
        label = "Importly API error"
    parts = [f"{label} (HTTP {status})"]
    if code:
        parts.append(f"[{code}]")
    if detail:
        parts.append(detail)
    return ImportlyError(" ".join(parts), status, code)


def _headers(api_key: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
    }


def _decode(response: httpx.Response, api_key: str) -> dict[str, Any]:
    try:
        body = response.json()
    except ValueError as exc:
        if not response.is_success:
            raise ImportlyError(f"Importly API error (HTTP {response.status_code}).", response.status_code) from exc
        raise ImportlyError("Importly returned a response that is not JSON.") from exc
    if not response.is_success or (isinstance(body, dict) and body.get("success") is False):
        raise _error_from_body(body, response.status_code, api_key)
    if not isinstance(body, dict) or "data" not in body:
        raise ImportlyError("Importly returned an unexpected response; expected a data object.")
    return body["data"]


def request(
    method: str,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    api_key: str,
    base_url: str = DEFAULT_BASE_URL,
    timeout: float = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Call ``path`` and return the decoded ``data`` object."""
    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.request(
                method,
                f"{base_url.rstrip('/')}{path}",
                params=params,
                json=json_body,
                headers=_headers(api_key),
            )
    except httpx.TimeoutException as exc:
        raise ImportlyError(f"Importly did not answer within {timeout:g} seconds.") from exc
    except httpx.HTTPError as exc:
        raise ImportlyError(f"Could not reach Importly: {_redact(str(exc), api_key)}") from exc
    return _decode(response, api_key)


class _ImportlyTool(BaseTool):
    """Shared settings and async-job handling for the Importly tools. Errors come back as text."""

    api_key: str | None = Field(default=None, description="Importly API key. Defaults to IMPORTLY_API_KEY.")
    base_url: str = DEFAULT_BASE_URL
    timeout: float = DEFAULT_TIMEOUT
    poll_timeout: float = DEFAULT_POLL_TIMEOUT
    poll_interval: float = DEFAULT_POLL_INTERVAL
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [EnvVar(name=ENV, description="API key for Importly", required=True)]
    )

    def _send(self, method: str, path: str, params: dict[str, Any] | None, body: dict[str, Any] | None) -> dict[str, Any]:
        api_key = resolve_api_key(self.api_key)
        return request(
            method,
            path,
            params=params,
            json_body=body,
            api_key=api_key,
            base_url=self.base_url,
            timeout=self.timeout,
        )

    def _await_job(self, data: dict[str, Any], status_path: str) -> dict[str, Any]:
        """Return a finished job's ``data``, polling ``status_path`` until it is done."""
        deadline = time.monotonic() + self.poll_timeout
        while data.get("status") not in _DONE:
            job_id = data.get("jobId")
            if not job_id:
                raise ImportlyError("Importly did not return a jobId to poll.")
            if time.monotonic() >= deadline:
                raise ImportlyError(f"Importly job {job_id} was still running after {self.poll_timeout:g} seconds.")
            time.sleep(self.poll_interval)
            data = self._send("GET", status_path, {"id": job_id}, None)
        if data.get("status") == "failed":
            message = data.get("message") or "the job failed"
            code = data.get("code")
            raise ImportlyError(f"Importly job failed: {message}" + (f" [{code}]" if code else ""), code=code)
        return data

    @staticmethod
    def _text(data: Any) -> str:
        return data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)


class ImportlyTranscriptToolSchema(BaseModel):
    """Input for ImportlyTranscriptTool."""

    url: str = Field(default=..., description="The absolute http(s) link to the video, audio or podcast episode.")


class ImportlyTranscriptTool(_ImportlyTool):
    """Get the transcript of any video or audio link through Importly."""

    name: str = "Transcribe a link with Importly"
    description: str = (
        "Get a text transcript of any video, audio or podcast link (YouTube, TikTok, X, Spotify and 1,000+ "
        "other sites) through Importly. Returns the transcript text with its detected language. Uses the "
        "source's own captions when they exist and falls back to speech-to-text when they don't. Input is the "
        "absolute URL."
    )
    args_schema: type[BaseModel] = ImportlyTranscriptToolSchema
    max_cost_dollars: float = Field(default=1.0, gt=0)
    """Cap the cost of a single transcription (per-minute speech-to-text can add up on long media)."""

    def _output(self, data: dict[str, Any]) -> str:
        result = data.get("result") or {}
        text = result.get("text")
        if not isinstance(text, str):
            raise ImportlyError("Importly finished the job but returned no transcript text.")
        language = result.get("language")
        header = f"Transcript ({language})\n\n" if language else "Transcript\n\n"
        return header + text

    def _run(self, url: str, **kwargs: Any) -> str:
        try:
            body = {"url": check_url(url), "mode": "auto", "wait": True, "maxCostDollars": self.max_cost_dollars}
            data = self._send("POST", "/transcribe", None, body)
            return self._output(self._await_job(data, "/transcribe/status"))
        except ImportlyError as exc:
            return str(exc)


class ImportlyImportToolSchema(BaseModel):
    """Input for ImportlyImportTool."""

    url: str = Field(default=..., description="The absolute http(s) link to the video or audio to download.")
    video_quality: str | None = Field(
        default=None,
        description="Optional highest video resolution: one of 'lowest', '144p', '240p', '360p', "
        "'480p', '720p', '1080p', '1440p', '2160p', or 'best'. Defaults to 720p.",
    )


class ImportlyImportTool(_ImportlyTool):
    """Download any video or audio link to a file through Importly."""

    name: str = "Download a link with Importly"
    description: str = (
        "Download any video or audio link (YouTube, TikTok, X, Instagram, podcasts and 1,000+ other sites) to a "
        "file through Importly, and get back a temporary URL to the downloaded file and its title. Keeps working "
        "from servers where a direct download would be blocked. Input is the absolute URL, and optionally a target "
        "video resolution like '1080p' or '720p'."
    )
    args_schema: type[BaseModel] = ImportlyImportToolSchema
    max_cost_dollars: float = Field(default=1.0, gt=0)
    """Cap the cost of a single import."""

    def _output(self, data: dict[str, Any]) -> str:
        result = data.get("result") or {}
        media_url = result.get("mediaUrl")
        if not isinstance(media_url, str):
            raise ImportlyError("Importly finished the job but returned no file URL.")
        title = result.get("title") or "file"
        return f"{title}\n{media_url}"

    def _run(self, url: str, video_quality: str | None = None, **kwargs: Any) -> str:
        try:
            body = clean(
                {
                    "url": check_url(url),
                    "videoQuality": video_quality,
                    "maxCostDollars": self.max_cost_dollars,
                }
            )
            data = self._send("POST", "/import", None, body)
            return self._output(self._await_job(data, "/import/status"))
        except ImportlyError as exc:
            return str(exc)


class ImportlyMetadataToolSchema(BaseModel):
    """Input for ImportlyMetadataTool."""

    url: str = Field(default=..., description="The absolute http(s) link to look up.")


class ImportlyMetadataTool(_ImportlyTool):
    """Look up the title, duration and thumbnail of any video or audio link through Importly."""

    name: str = "Get link metadata with Importly"
    description: str = (
        "Look up a video or audio link through Importly and get its title, duration in seconds, thumbnail URL, "
        "and whether it is a live stream, without downloading it. Use this to preview a link or check it works "
        "before a larger import. Input is the absolute URL."
    )
    args_schema: type[BaseModel] = ImportlyMetadataToolSchema

    def _output(self, data: dict[str, Any]) -> str:
        result = data.get("result") or {}
        return self._text(
            {
                "title": result.get("title"),
                "duration": result.get("duration"),
                "thumbnail": result.get("thumbnail"),
                "isLive": result.get("isLive"),
            }
        )

    def _run(self, url: str, **kwargs: Any) -> str:
        try:
            data = self._send("POST", "/metadata/basic", None, {"url": check_url(url)})
            return self._output(self._await_job(data, "/metadata/basic/status"))
        except ImportlyError as exc:
            return str(exc)
