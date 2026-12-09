"""Use an OpenRelay model from a CrewAI agent tool."""

import os

from openai import OpenAI
from pydantic import BaseModel, Field

from crewai.tools import BaseTool


class OpenRelayChatInput(BaseModel):
    prompt: str = Field(min_length=1, description="Prompt to send to OpenRelay.")


class OpenRelayChatTool(BaseTool):
    name: str = "openrelay_chat"
    description: str = (
        "Ask a configured OpenRelay model for a second opinion or a draft "
        "based on a self-contained prompt."
    )
    args_schema: type[BaseModel] = OpenRelayChatInput
    model: str = "openrelay/deepseek-v4.1-flash"

    def _run(self, prompt: str) -> str:
        api_key = os.getenv("OPENRELAY_API_KEY")
        if not api_key:
            raise ValueError("Set OPENRELAY_API_KEY to use the OpenRelay chat tool.")

        model = self.model
        if not model.startswith("openrelay/"):
            model = f"openrelay/{model}"

        with OpenAI(
            api_key=api_key,
            base_url=os.getenv("OPENRELAY_BASE_URL")
            or "https://inference.openrelay.inc/v1",
            timeout=30.0,
        ) as client:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
            )

        if not response.choices or not response.choices[0].message.content:
            raise RuntimeError("OpenRelay returned no chat completion text.")
        return response.choices[0].message.content
