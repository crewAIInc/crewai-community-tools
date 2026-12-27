"""Use a PopNow OpenAI-compatible chat model from a CrewAI agent tool."""

import os

from crewai.tools import BaseTool
from openai import OpenAI
from pydantic import BaseModel, Field


class PopNowChatInput(BaseModel):
    prompt: str = Field(min_length=1, description="Prompt to send to PopNow.")


class PopNowChatTool(BaseTool):
    name: str = "popnow_chat"
    description: str = (
        "Send a self-contained prompt to a configured PopNow chat model "
        "through the OpenAI-compatible PopNow API."
    )
    args_schema: type[BaseModel] = PopNowChatInput
    model: str = "google/gemini-3.7-flash/chat"

    def _run(self, prompt: str) -> str:
        api_key = os.getenv("POPNOW_API_KEY")
        if not api_key:
            raise ValueError("Set POPNOW_API_KEY to use the PopNow chat tool.")

        with OpenAI(
            api_key=api_key,
            base_url=os.getenv("POPNOW_BASE_URL") or "https://api.popnow.ai/v1",
            timeout=30.0,
        ) as client:
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
            )

        if not response.choices or not response.choices[0].message.content:
            raise RuntimeError("PopNow returned no chat completion text.")
        return response.choices[0].message.content
