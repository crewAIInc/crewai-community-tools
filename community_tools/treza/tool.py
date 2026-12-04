"""Treza tools for CrewAI: AI pictures and video clips (Veo, Kling, Seedance and more).

Treza (https://www.trezalabs.com) renders pictures and short video clips from a
text description. Every render follows the same order: ask Treza for a price,
stop when the price is over ``max_cost_usd``, start the render once at the
quoted price, then wait for the finished file.

The API key, ``max_cost_usd`` and the wait are set when the tool is built, not
by the model, so an agent cannot raise a spending cap you set.

Reads TREZA_API_KEY from the environment (make a key at
https://www.trezalabs.com/platform/api-keys).
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Callable
from typing import Any, Literal

import requests
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, SecretStr

from crewai.tools import BaseTool

API_URL = "https://www.trezalabs.com"
KEYS_PAGE = "https://www.trezalabs.com/platform/api-keys"
TOP_UP_URL = "https://www.trezalabs.com/platform/settings"
USER_AGENT = "crewai-community-tools-treza"
FINISHED = {"success", "error", "partial", "cancelled"}
STALE_QUOTE_CODES = {"STALE_QUOTE", "QUOTE_MISMATCH", "UNKNOWN_QUOTE"}

Data = dict[str, Any]
ImageShape = Literal["1:1", "16:9", "9:16", "4:5", "3:4", "4:3", "2:3", "3:2"]
VideoShape = Literal["16:9", "9:16", "1:1"]


# --- A small client for Treza's REST API (POST /api/v1/tools/<name>) ---------


class TrezaError(Exception):
    """A refusal from Treza, worded so a person or a model can act on it."""

    def __init__(self, message: str, status: int = 0, code: str | None = None):
        super().__init__(message)
        self.status = status
        self.code = code


def compact(fields: Data) -> Data:
    """Drop empty values, so an optional field left out gets Treza's default."""
    return {k: v for k, v in fields.items() if v is not None and v != "" and v != []}


def to_number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def refusal(status: int, body: Data) -> TrezaError:
    error = body.get("error")
    message = error if isinstance(error, str) and error else f"Treza answered HTTP {status}."
    code = body.get("code") if isinstance(body.get("code"), str) else None
    if status == 401:
        return TrezaError(f"{message} Check the Treza API key ({KEYS_PAGE}).", status, code)
    if status == 402:
        return TrezaError(
            f"{message} Add credits at {body.get('topUpUrl') or TOP_UP_URL}",
            status,
            code or "InsufficientCredits",
        )
    if status == 429:
        wait = int(to_number(body.get("retryAfterSec")) or 60)
        return TrezaError(f"{message} Wait {wait} seconds and try again.", status, code)
    return TrezaError(str(message), status, code)


def over_budget(price: float | None, max_cost_usd: float) -> TrezaError:
    shown = f"${price:.2f}" if price is not None else "more"
    return TrezaError(
        f"This render costs {shown}, over the max cost of ${max_cost_usd:.2f}. "
        "Nothing was spent. Raise max_cost_usd, or ask for less (a shorter clip "
        "or a cheaper model).",
        400,
        "OverBudget",
    )


class TrezaClient:
    def __init__(self, api_key: str, session: requests.Session | None = None):
        self.api_key = (api_key or "").strip()
        self.session = session or requests.Session()

    def request(self, tool: str, args: Data | None = None) -> tuple[bool, int, Data]:
        """Call one Treza tool without raising on a refusal: (ok, HTTP status, body)."""
        response = self.session.post(
            f"{API_URL}/api/v1/tools/{tool}",
            json=compact(args or {}),
            headers={"Authorization": f"Bearer {self.api_key}", "User-Agent": USER_AGENT},
            timeout=(10, 60),
        )
        try:
            body = response.json()
        except ValueError:
            body = {"error": response.text[:300]}
        if not isinstance(body, dict):
            body = {"result": body}
        return response.status_code < 400, response.status_code, body

    def call(self, tool: str, args: Data | None = None) -> Data:
        ok, status, body = self.request(tool, args)
        if ok:
            return body
        raise refusal(status, body)

    def start_quoted(
        self, max_cost_usd: float, quote: Callable[[], tuple[bool, int, Data]]
    ) -> Data:
        """Quote, check the cap and the balance, then start the render once."""
        for attempt in range(3):
            ok, status, quoted = quote()
            if not ok:
                if quoted.get("code") == "OVER_BUDGET":
                    raise over_budget(to_number(quoted.get("estimatedChargeUsd")), max_cost_usd)
                raise refusal(status, quoted)
            pipeline_id = str(quoted.get("pipelineId"))
            price = to_number(quoted.get("estimatedChargeUsd"))
            if price is None or price > max_cost_usd:
                raise over_budget(price, max_cost_usd)
            if quoted.get("sufficient") is False:
                balance = to_number(quoted.get("balanceUsd")) or 0
                raise TrezaError(
                    f"This render costs ${price:.2f} and the Treza balance is "
                    f"${balance:.2f}. Nothing was spent. Add credits at "
                    f"{quoted.get('topUpUrl') or TOP_UP_URL}",
                    402,
                    "InsufficientCredits",
                )
            quote_id = quoted.get("quoteId")
            start: Data = {"pipelineId": pipeline_id}
            if isinstance(quote_id, str):
                start["quoteId"] = quote_id
            else:
                start["requestId"] = str(uuid.uuid4())
            ok, status, run = self.request("run_pipeline", start)
            if ok:
                return {
                    "quoted": quoted,
                    "runId": str(run.get("runId")),
                    "pipelineId": pipeline_id,
                    "priceUsd": price,
                }
            code = run.get("code")
            if attempt < 2 and code in STALE_QUOTE_CODES:
                continue
            if code == "PRICE_CHANGED":
                new_price = to_number(run.get("estimatedChargeUsd"))
                if new_price is None or new_price > max_cost_usd:
                    raise over_budget(new_price, max_cost_usd)
                again = self.call(
                    "run_pipeline", {"pipelineId": pipeline_id, "requestId": str(uuid.uuid4())}
                )
                return {
                    "quoted": quoted,
                    "runId": str(again.get("runId")),
                    "pipelineId": pipeline_id,
                    "priceUsd": new_price,
                }
            raise refusal(status, run)
        raise TrezaError("Treza's quote kept changing. Try again.")

    def wait_for_run(self, pipeline_id: str, run_id: str, wait_seconds: float) -> Data:
        """Poll a run until it finishes or the wait is used up. Returns the run as last seen."""
        deadline = time.monotonic() + max(0.0, wait_seconds)
        while True:
            run = self.call("get_run", {"pipelineId": pipeline_id, "runId": run_id})
            if run.get("status") != "running":
                return run
            pause = min(max(to_number(run.get("pollAfterSec")) or 3, 2), 10)
            if time.monotonic() + pause >= deadline:
                return run
            time.sleep(pause)


def primary_url(run: Data, key: str | None = None) -> str | None:
    """The finished file: the named output, or else the first URL among the outputs."""
    raw = run.get("outputs")
    outputs: Data = raw if isinstance(raw, dict) else {}
    named = outputs.get(key) if key else None
    if isinstance(named, str):
        return named
    for value in outputs.values():
        if isinstance(value, str) and value.startswith(("http://", "https://")):
            return value
    return None


def finished_or_raise(run: Data) -> None:
    """A render that broke or was cancelled raises, with the reason Treza gave."""
    status = run.get("status")
    if status not in ("error", "cancelled"):
        return
    reasons = [run.get("statusNote"), run.get("refusalNote"), run.get("cancelReason")]
    for node in run.get("nodes") or []:
        if isinstance(node, dict) and isinstance(node.get("error"), str):
            reasons.append(f"{node.get('label') or node.get('type')}: {node['error']}")
            break
    said = " ".join(r for r in reasons if isinstance(r, str) and r)
    raise TrezaError(
        f"The render stopped before it finished. {said}".strip(),
        0,
        "RenderCancelled" if status == "cancelled" else "RenderStopped",
    )


def run_item(run: Data, output_key: str | None = None, extra: Data | None = None) -> Data:
    """One render as a flat result: the file first, then status, price and the IDs to look it up."""
    status = str(run.get("status") or "running")
    duration_ms = to_number(run.get("durationMs"))
    return compact(
        {
            "url": primary_url(run, output_key),
            "status": status,
            "finished": status in FINISHED,
            **(extra or {}),
            "render_seconds": round(duration_ms / 1000, 1) if duration_ms is not None else None,
            "run_id": run.get("runId"),
            "pipeline_id": run.get("pipelineId"),
            "status_note": run.get("statusNote") or run.get("refusalNote"),
        }
    )


# --- The CrewAI tools ----------------------------------------------------------


class _TrezaBaseTool(BaseTool):
    """What every Treza tool shares: the key, the cap, the wait and how a render is reported."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    api_key: SecretStr | None = Field(
        default=None,
        exclude=True,
        repr=False,
        description="Treza API key. Defaults to the TREZA_API_KEY environment variable.",
    )
    max_cost_usd: float | None = Field(
        default=None,
        description=(
            "The most one render may cost, in US dollars. Treza prices the render "
            "first and spends nothing when it is higher. None means no cap."
        ),
    )
    wait_seconds: float = Field(
        default=300,
        description=(
            "How long to wait for a render. One still going comes back with "
            'status "running" and the IDs to look it up later.'
        ),
    )
    _client: TrezaClient | None = PrivateAttr(default=None)

    def _treza(self) -> TrezaClient:
        if self._client is None:
            key = self.api_key.get_secret_value() if self.api_key else ""
            key = key or (os.environ.get("TREZA_API_KEY") or "").strip()
            if not key:
                raise TrezaError(
                    f"Set TREZA_API_KEY or pass api_key. Make a key at {KEYS_PAGE}",
                    401,
                    "MissingKey",
                )
            self._client = TrezaClient(key)
        return self._client

    def _cap(self) -> float:
        cap = to_number(self.max_cost_usd)
        return cap if cap is not None and cap > 0 else float("inf")

    def _render(self, tool: str, args: Data, output_key: str) -> str:
        treza = self._treza()
        cap = self._cap()
        args = compact({**args, "maxPriceUsd": cap if cap != float("inf") else None})
        started = treza.start_quoted(cap, lambda: treza.request(tool, args))
        run = treza.wait_for_run(started["pipelineId"], started["runId"], self.wait_seconds)
        run = {"runId": started["runId"], "pipelineId": started["pipelineId"], **run}
        finished_or_raise(run)
        model = (started.get("quoted") or {}).get("model")
        extra = {
            "price_usd": started.get("priceUsd"),
            "model": model.get("id") if isinstance(model, dict) else model,
        }
        return json.dumps(run_item(run, output_key, extra))

    @staticmethod
    def _guard(fn: Callable[[], str]) -> str:
        """Hand a refusal (over the cap, low balance, a bad key) back to the agent as text."""
        try:
            return fn()
        except TrezaError as err:
            return f"Error: {err}"


class TrezaImageToolInput(BaseModel):
    prompt: str = Field(..., description="What the picture shows.")
    aspect_ratio: ImageShape = Field(
        default="1:1",
        description='The picture\'s shape, for example "16:9" wide or "9:16" tall.',
    )
    model: str | None = Field(
        default=None, description="A Treza model ID. Leave out for Treza's default."
    )


class TrezaImageTool(_TrezaBaseTool):
    name: str = "treza_image"
    description: str = (
        "Make a picture from a text description with Treza. Use this when the user "
        "asks for an image, illustration, thumbnail or product shot. Returns JSON "
        "with the finished picture's url, the price in US dollars and the model. "
        "Uses the account's prepaid Treza credits."
    )
    args_schema: type[BaseModel] = TrezaImageToolInput

    def _run(self, prompt: str, aspect_ratio: str = "1:1", model: str | None = None, **_: Any) -> str:
        return self._guard(
            lambda: self._render(
                "make_image",
                {"prompt": prompt, "aspectRatio": aspect_ratio, "model": model},
                "image",
            )
        )


class TrezaVideoToolInput(BaseModel):
    prompt: str = Field(..., description="What happens in the clip.")
    aspect_ratio: VideoShape = Field(
        default="16:9",
        description='"16:9" wide, "9:16" vertical (Shorts, Reels, TikTok) or "1:1" square.',
    )
    duration_sec: float | None = Field(
        default=None,
        ge=1,
        le=60,
        description="Clip length in seconds, usually 4 to 10. Defaults to 4.",
    )
    with_audio: bool | None = Field(
        default=None,
        description="Generate sound with the clip where the model can. Defaults to true.",
    )
    model: str | None = Field(
        default=None, description="A Treza model ID. Leave out for Treza's default."
    )


class TrezaVideoTool(_TrezaBaseTool):
    name: str = "treza_video"
    description: str = (
        "Make a short video clip from a text description with Treza (Veo, Kling, "
        "Seedance and other models). Use this when the user asks for a video, clip, "
        "Short or Reel. Takes one to five minutes. Returns JSON with the finished "
        "clip's url, the price in US dollars and the model, or status \"running\" "
        "with a run_id and pipeline_id to pass to treza_get_run when it is not done "
        "in time. Uses the account's prepaid Treza credits."
    )
    args_schema: type[BaseModel] = TrezaVideoToolInput

    def _run(
        self,
        prompt: str,
        aspect_ratio: str = "16:9",
        duration_sec: float | None = None,
        with_audio: bool | None = None,
        model: str | None = None,
        **_: Any,
    ) -> str:
        return self._guard(
            lambda: self._render(
                "make_video",
                {
                    "prompt": prompt,
                    "aspectRatio": aspect_ratio,
                    "durationSec": to_number(duration_sec),
                    "withAudio": with_audio,
                    "model": model,
                },
                "video",
            )
        )


class TrezaGetRunToolInput(BaseModel):
    pipeline_id: str = Field(..., description="The pipeline_id a Treza tool returned.")
    run_id: str = Field(..., description="The run_id a Treza tool returned.")


class TrezaGetRunTool(_TrezaBaseTool):
    name: str = "treza_get_run"
    description: str = (
        "Check a Treza render by its pipeline_id and run_id. Use this when "
        'treza_video came back with status "running". Returns JSON with its status '
        "and, once finished, the url of the file. Free."
    )
    args_schema: type[BaseModel] = TrezaGetRunToolInput

    def _run(self, pipeline_id: str, run_id: str, **_: Any) -> str:
        def look() -> str:
            run = self._treza().call("get_run", {"pipelineId": pipeline_id, "runId": run_id})
            run = {"runId": run_id, "pipelineId": pipeline_id, **run}
            finished_or_raise(run)
            return json.dumps(run_item(run))

        return self._guard(look)
