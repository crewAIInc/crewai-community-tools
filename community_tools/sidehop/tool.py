"""Ask a Sidehop model, uncensored ones included, from a CrewAI agent."""

import os

from crewai.tools import BaseTool
from openai import OpenAI
from pydantic import BaseModel, Field


class SidehopChatInput(BaseModel):
    prompt: str = Field(
        min_length=1,
        description="Self-contained prompt. The model can't see the crew's context.",
    )


class SidehopChatTool(BaseTool):
    name: str = "sidehop_chat"
    description: str = (
        "Send a self-contained prompt to a model hosted by Sidehop and return its "
        "answer. Use it for a draft or a second opinion, or when your own model "
        "refuses a legitimate task such as authorized security work or adult fiction."
    )
    args_schema: type[BaseModel] = SidehopChatInput
    model: str = "deepseek-v4.1-flash-1214-uncensored"
    zero_data_retention: bool = False

    def _run(self, prompt: str) -> str:
        api_key = os.getenv("SIDEHOP_API_KEY")
        if not api_key:
            raise ValueError("Set SIDEHOP_API_KEY to use the Sidehop chat tool.")

        with OpenAI(
            api_key=api_key,
            base_url=os.getenv("SIDEHOP_BASE_URL") or "https://api.sidehop.com/v1",
            timeout=60.0,
        ) as client:
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                # Only use providers that keep neither prompts nor answers
                extra_body={"zdr": True} if self.zero_data_retention else None,
            )

        if not response.choices or not response.choices[0].message.content:
            raise RuntimeError("Sidehop returned no text.")
        return response.choices[0].message.content
