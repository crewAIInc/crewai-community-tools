"""Use a Token Kiosk model from a CrewAI agent tool."""

import os

from openai import OpenAI
from pydantic import BaseModel, Field

from crewai.tools import BaseTool


class TokenKioskChatInput(BaseModel):
    prompt: str = Field(min_length=1, description="Prompt to send to Token Kiosk.")


class TokenKioskChatTool(BaseTool):
    name: str = "token_kiosk_chat"
    description: str = (
        "Ask a configured Token Kiosk model for a second opinion or a draft "
        "based on a self-contained prompt."
    )
    args_schema: type[BaseModel] = TokenKioskChatInput
    model: str = "claude-3-5-sonnet"

    def _run(self, prompt: str) -> str:
        api_key = os.getenv("TOKEN_KIOSK_API_KEY")
        if not api_key:
            raise ValueError("Set TOKEN_KIOSK_API_KEY to use the Token Kiosk chat tool.")

        base_url = (
            os.getenv("TOKEN_KIOSK_BASE_URL")
            or "https://api-token-kiosk.gaib.ai/v1"
        )

        with OpenAI(
            api_key=api_key,
            base_url=base_url,
            default_headers={"HTTP-Referer": "https://crewai.com"},
            timeout=30.0,
        ) as client:
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
            )

        if not response.choices or not response.choices[0].message.content:
            raise RuntimeError("Token Kiosk returned no chat completion text.")
        return response.choices[0].message.content
