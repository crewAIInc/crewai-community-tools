"""CyberWareX web search and page reader tools for CrewAI.

Both tools call the CyberWareX search API through the `cyberwarex` client.
Without a wallet they use the free trial: a few calls per client IP per UTC
day, no key and no sign-up. To pay per call past the free quota, set
CYBERWAREX_PRIVATE_KEY to the hex key of a Base wallet that holds USDC and
install the x402 extra (`pip install "cyberwarex[x402]"`); each call is then
settled over x402.
"""

import json
import os
from typing import Any, Optional

from cyberwarex import CyberwareX, CyberwareXError
from pydantic import BaseModel, Field, PrivateAttr

from crewai.tools import BaseTool


def _client() -> CyberwareX:
    key = os.environ.get("CYBERWAREX_PRIVATE_KEY") or None
    return CyberwareX(free_trial=True, private_key=key)


def _as_text(result: Any) -> str:
    if isinstance(result, str):
        return result
    return json.dumps(result, ensure_ascii=False, default=str)


class CyberWareXSearchInput(BaseModel):
    query: str = Field(..., description="The web search query.")
    max_results: int = Field(
        default=5, ge=1, le=10, description="How many results to return (1 to 10)."
    )
    category: str = Field(
        default="general", description="Result type: general, news or images."
    )


class CyberWareXSearchTool(BaseTool):
    name: str = "cyberwarex_web_search"
    description: str = (
        "Search the open web and get back a JSON list of results with title, "
        "url and snippet. Use this when the task needs current facts, news or "
        "links that the model does not already know."
    )
    args_schema: type[BaseModel] = CyberWareXSearchInput
    _cx: Optional[CyberwareX] = PrivateAttr(default=None)

    def _run(self, query: str, max_results: int = 5, category: str = "general") -> str:
        if self._cx is None:
            self._cx = _client()
        try:
            return _as_text(
                self._cx.search(query, category=category, max_results=max_results)
            )
        except CyberwareXError as exc:
            return f"CyberWareX search failed: {exc}"


class CyberWareXPageInput(BaseModel):
    url: str = Field(..., description="Absolute URL of the page to read.")
    max_chars: int = Field(
        default=8000, ge=500, le=50000, description="Cut the page text at this length."
    )


class CyberWareXPageTool(BaseTool):
    name: str = "cyberwarex_read_page"
    description: str = (
        "Read one web page and return its main text, without menus or ads. "
        "Use this after a search when you need the full content of a result."
    )
    args_schema: type[BaseModel] = CyberWareXPageInput
    _cx: Optional[CyberwareX] = PrivateAttr(default=None)

    def _run(self, url: str, max_chars: int = 8000) -> str:
        if self._cx is None:
            self._cx = _client()
        try:
            return _as_text(self._cx.page_contents(url, max_chars=max_chars))
        except CyberwareXError as exc:
            return f"CyberWareX page read failed: {exc}"
