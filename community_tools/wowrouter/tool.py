"""Use a WowRouter model from a CrewAI agent tool.

WowRouter (https://wowrouter.org) is an OpenAI-compatible LLM router: one
key reaches 900+ models, including free models that need no card and no
balance (https://wowrouter.org/free). Model ids use the author/name form
from the public catalog, for example ``deepseek/deepseek-v4.1-flash-free``
or ``anthropic/claude-sonnet-5.5``.
"""

import os

from openai import OpenAI
from pydantic import BaseModel, Field

from crewai.tools import BaseTool


class WowRouterChatInput(BaseModel):
    prompt: str = Field(min_length=1, description="Prompt to send to WowRouter.")


class WowRouterChatTool(BaseTool):
    name: str = "wowrouter_chat"
    description: str = (
        "Ask a configured WowRouter model for a second opinion or a draft "
        "based on a self-contained prompt. The default model is free."
    )
    args_schema: type[BaseModel] = WowRouterChatInput
    model: str = "deepseek/deepseek-v4.1-flash-free"

    def _run(self, prompt: str) -> str:
        api_key = os.getenv("WOWROUTER_API_KEY")
        if not api_key:
            raise ValueError("Set WOWROUTER_API_KEY to use the WowRouter chat tool.")

        with OpenAI(
            api_key=api_key,
            base_url=os.getenv("WOWROUTER_BASE_URL")
            or "https://api.wowrouter.org/v1",
            timeout=30.0,
        ) as client:
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
            )

        if not response.choices or not response.choices[0].message.content:
            raise RuntimeError("WowRouter returned no chat completion text.")
        return response.choices[0].message.content
