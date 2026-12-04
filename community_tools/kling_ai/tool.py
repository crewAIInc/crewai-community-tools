"""Official Kling AI (Global) CrewAI tool for video and image generation.

Reads KLING_ACCESS_KEY and KLING_SECRET_KEY (or KLING_API_BASE_URL) from the
environment and calls the official Global Kling AI REST API (https://kling.ai/dev).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
import urllib.error
import urllib.request
from typing import Literal

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

DEFAULT_BASE_URL = "https://api-singapore.klingai.com"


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
        description="Official Kling model identifier (for example kling-v2-master or kling-v1-5).",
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
        "Submit or poll official Kling AI (Global) video and image generation tasks "
        "(text_to_video, image_to_video, text_to_image, or query_task). Use this when "
        "an agent needs to create a video clip, animate a reference image, generate "
        "an image, or check the status and output URLs of a submitted Kling task."
    )
    args_schema: type[BaseModel] = KlingAIGenerationInput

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
        base_url = os.environ.get("KLING_API_BASE_URL", DEFAULT_BASE_URL).rstrip("/")

        if not access_key or not secret_key:
            return (
                "KLING_ACCESS_KEY and KLING_SECRET_KEY are not set. "
                f"Prepared {action} request for {base_url} (model={model_name}, "
                f"aspect_ratio={aspect_ratio}). Set Global credentials from "
                "https://kling.ai/dev or connect via official MCP https://kling.ai/mcp/plugin."
            )

        token = _encode_kling_jwt(access_key, secret_key)
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }

        if action == "query_task":
            if not task_id:
                return "Error: task_id is required when action is 'query_task'."
            url = f"{base_url}/v1/{task_type}/{task_id}"
            req = urllib.request.Request(url, headers=headers, method="GET")
        else:
            if not prompt:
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
                if not image_url:
                    return "Error: image_url is required when action is 'image_to_video'."
                path = "/v1/videos/image2video"
                body = {
                    "model_name": model_name,
                    "prompt": prompt,
                    "image": image_url,
                    "duration": duration,
                }
            else:
                path = "/v1/images/generations"
                body = {
                    "model_name": model_name,
                    "prompt": prompt,
                    "aspect_ratio": aspect_ratio,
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
            detail = exc.read().decode("utf-8", errors="replace")
            return f"Kling API HTTP {exc.code}: {detail}"
        except urllib.error.URLError as exc:
            return f"Kling API network error: {exc.reason}"
