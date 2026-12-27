"""Use a SparkRay OpenAI-compatible chat model from a CrewAI agent tool."""

import os

from crewai.tools import BaseTool
from openai import OpenAI
from pydantic import BaseModel, Field


class SparkRayChatInput(BaseModel):
    prompt: str = Field(min_length=1, description="Prompt to send to SparkRay.")


class SparkRayChatTool(BaseTool):
    name: str = "sparkray_chat"
    description: str = (
        "Send a self-contained prompt to a configured SparkRay chat model "
        "through the OpenAI-compatible SparkRay API."
    )
    args_schema: type[BaseModel] = SparkRayChatInput
    model: str = "deepseek/v4.1-flash/chat"

    def _run(self, prompt: str) -> str:
        api_key = os.getenv("SPARKRAY_API_KEY")
        if not api_key:
            raise ValueError("Set SPARKRAY_API_KEY to use the SparkRay chat tool.")

        with OpenAI(
            api_key=api_key,
            base_url=os.getenv("SPARKRAY_BASE_URL") or "https://api.sparkray.ai/v1",
            timeout=30.0,
        ) as client:
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
            )

        if not response.choices or not response.choices[0].message.content:
            raise RuntimeError("SparkRay returned no chat completion text.")
        return response.choices[0].message.content
