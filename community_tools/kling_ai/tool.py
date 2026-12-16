"""Kling AI tool for CrewAI agents.

Copy this folder into your project and install `requirements.txt`. The tool reads
KLING_ACCESS_KEY and KLING_SECRET_KEY (and optional KLING_API_BASE_URL) from the
environment and calls the Kling AI Global REST API (https://kling.ai/dev).

Note: Generation actions (`text_to_video`, `image_to_video`, `text_to_image`) consume
Kling AI account credits; `query_task` is read-only and free. `max_submissions`
caps credit-spending calls per tool instance (default: 10; set `None` to disable).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Literal

from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, Field, PrivateAttr

DEFAULT_BASE_URL = "https://api-singapore.klingai.com"
_ERROR_DETAIL_LIMIT = 500
_ALLOWED_TASK_TYPES = ("videos/text2video", "videos/image2video", "images/generations")


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _encode_kling_jwt(access_key: str, secret_key: str) -> str:
    now = int(time.time())
    header = _b64url(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
    payload = _b64url(
        json.dumps(
            {"iss": access_key, "exp": now + 1800, "nbf": now - 5},
            separators=(",", ":"),
        ).encode()
    )
    signing_input = f"{header}.{payload}".encode("ascii")
    sig = _b64url(hmac.new(secret_key.encode("utf-8"), signing_input, hashlib.sha256).digest())
    return f"{header}.{payload}.{sig}"


def _validate_https_base_url(raw_url: str) -> str | None:
    candidate = (raw_url or "").strip().rstrip("/")
    parsed = urllib.parse.urlparse(candidate)
    if (
        parsed.scheme.lower() != "https"
        or not parsed.netloc
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        return None
    return candidate


def _redact_and_clip(text: str, secrets: tuple[str, ...]) -> str:
    out = text
    for secret in secrets:
        if secret:
            out = out.replace(secret, "***")
    return out.strip()[:_ERROR_DETAIL_LIMIT]


class KlingAIGenerationInput(BaseModel):
    action: Literal["text_to_video", "image_to_video", "text_to_image", "query_task"] = Field(
        default="text_to_video",
        description="Operation to run: text_to_video, image_to_video, text_to_image, or query_task.",
    )
    prompt: str = Field(
        default="",
        description="Visual prompt for video or image generation (required for generation actions).",
    )
    image_url: str = Field(
        default="",
        description="Source image URL when action is image_to_video.",
    )
    task_id: str = Field(
        default="",
        description="Existing Kling task_id when action is query_task.",
    )
    task_type: Literal["videos/text2video", "videos/image2video", "images/generations"] = Field(
        default="videos/text2video",
        description="Endpoint path family to poll when action is query_task.",
    )
    model_name: str = Field(
        default="kling-v2-master",
        description="Kling model identifier (for example kling-v2-master or kling-v1-5).",
    )
    aspect_ratio: Literal["16:9", "9:16", "1:1"] = Field(
        default="16:9",
        description="Output aspect ratio: 16:9, 9:16, or 1:1.",
    )
    duration: Literal["5", "10"] = Field(
        default="5",
        description="Video duration in seconds (5 or 10).",
    )


class KlingAIGenerationTool(BaseTool):
    name: str = "kling_ai_generation"
    description: str = (
        "Submit or poll Kling AI video and image generation tasks "
        "(text_to_video, image_to_video, text_to_image, or query_task). "
        "Note: generation actions spend Kling AI credits; query_task is free."
    )
    args_schema: type[BaseModel] = KlingAIGenerationInput
    max_submissions: int | None = Field(
        default=10,
        ge=1,
        description=(
            "Maximum credit-spending generation requests allowed per tool instance. "
            "Set to None to disable the cap. query_task calls are not counted."
        ),
    )
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="KLING_ACCESS_KEY",
                description="Kling AI API access key (https://kling.ai/dev)",
                required=True,
            ),
            EnvVar(
                name="KLING_SECRET_KEY",
                description="Kling AI API secret key (https://kling.ai/dev)",
                required=True,
            ),
            EnvVar(
                name="KLING_API_BASE_URL",
                description="Optional HTTPS base URL override for Kling AI API",
                required=False,
            ),
        ]
    )
    _submissions: int = PrivateAttr(default=0)

    def _run(
        self,
        action: str = "text_to_video",
        prompt: str = "",
        image_url: str = "",
        task_id: str = "",
        task_type: str = "videos/text2video",
        model_name: str = "kling-v2-master",
        aspect_ratio: str = "16:9",
        duration: str = "5",
    ) -> str:
        access_key = os.environ.get("KLING_ACCESS_KEY", "").strip()
        secret_key = os.environ.get("KLING_SECRET_KEY", "").strip()
        if not access_key or not secret_key:
            return "Error: KLING_ACCESS_KEY and KLING_SECRET_KEY are not set."

        raw_base_url = os.environ.get("KLING_API_BASE_URL", DEFAULT_BASE_URL)
        base_url = _validate_https_base_url(raw_base_url)
        if base_url is None:
            return "Error: KLING_API_BASE_URL must be a valid https:// URL."

        if action == "query_task":
            clean_task_id = task_id.strip()
            if not clean_task_id:
                return "Error: task_id is required when action is 'query_task'."
            if task_type not in _ALLOWED_TASK_TYPES:
                return f"Error: unsupported task_type {task_type!r}."
            quoted_task_id = urllib.parse.quote(clean_task_id, safe="")
            if quoted_task_id in (".", ".."):
                return "Error: invalid task_id."
            token = _encode_kling_jwt(access_key, secret_key)
            headers = {
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            }
            url = f"{base_url}/v1/{task_type}/{quoted_task_id}"
            req = urllib.request.Request(url, headers=headers, method="GET")
        else:
            if not prompt.strip():
                return f"Error: prompt is required when action is {action!r}."
            if action == "text_to_video":
                path = "/v1/videos/text2video"
                body = {
                    "model_name": model_name,
                    "prompt": prompt,
                    "aspect_ratio": aspect_ratio,
                    "duration": duration,
                }
            elif action == "image_to_video":
                if not image_url.strip():
                    return "Error: image_url is required when action is 'image_to_video'."
                path = "/v1/videos/image2video"
                body = {
                    "model_name": model_name,
                    "prompt": prompt,
                    "image": image_url,
                    "duration": duration,
                }
            elif action == "text_to_image":
                path = "/v1/images/generations"
                body = {
                    "model_name": model_name,
                    "prompt": prompt,
                    "aspect_ratio": aspect_ratio,
                }
            else:
                return f"Error: unsupported action {action!r}."

            if self.max_submissions is not None and self._submissions >= self.max_submissions:
                return (
                    f"Error: generation submission cap ({self.max_submissions}) reached "
                    "for this tool instance."
                )
            self._submissions += 1

            token = _encode_kling_jwt(access_key, secret_key)
            headers = {
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            }
            req = urllib.request.Request(
                f"{base_url}{path}",
                data=json.dumps(body).encode("utf-8"),
                headers=headers,
                method="POST",
            )

        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            raw_detail = exc.read(4096).decode("utf-8", errors="replace")
            detail = _redact_and_clip(raw_detail, (access_key, secret_key, token))
            return f"Kling API HTTP {exc.code}" + (f": {detail}" if detail else "")
        except urllib.error.URLError as exc:
            detail = _redact_and_clip(str(exc.reason), (access_key, secret_key, token))
            return f"Kling API network error: {detail}"
