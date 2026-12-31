"""Optional CrewAI web search tool backed by Keenable."""

import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from crewai.tools import BaseTool
from pydantic import BaseModel, Field


class KeenableSearchInput(BaseModel):
    query: str = Field(..., min_length=1, description="What to search the web for.")
    max_results: int = Field(
        default=5, ge=1, le=50, description="Number of results to return (1-50)."
    )
    site: str | None = Field(
        default=None,
        description="Optional site to restrict results to, for example docs.python.org.",
    )


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class KeenableSearchTool(BaseTool):
    name: str = "keenable_search"
    description: str = (
        "Search the web with Keenable and return JSON results containing titles, "
        "URLs and snippets. Use this to find current information or source pages."
    )
    args_schema: type[BaseModel] = KeenableSearchInput

    def _run(self, query: str, max_results: int = 5, site: str | None = None) -> str:
        args = KeenableSearchInput(query=query, max_results=max_results, site=site)
        if not args.query.strip():
            return "Keenable search failed: query must not be empty."

        body = {"query": args.query, "max_results": args.max_results}
        if args.site:
            body["site"] = args.site

        key = os.environ.get("KEENABLE_API_KEY", "").strip()
        headers = {"Content-Type": "application/json", "X-Keenable-Title": "CrewAI"}
        if key:
            url = "https://api.keenable.ai/v1/search"
            headers["X-API-Key"] = key
        else:
            url = "https://api.keenable.ai/v1/search/public"

        request = Request(
            url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST"
        )
        try:
            with build_opener(_NoRedirect()).open(request, timeout=30) as response:
                data = json.load(response)
        except HTTPError as error:
            detail = ""
            try:
                payload = json.loads(error.read().decode("utf-8"))
                if isinstance(payload, dict):
                    code = payload.get("code")
                    if isinstance(code, str):
                        detail = f" ({code})"
            except (ValueError, UnicodeError):
                pass
            return f"Keenable search failed: HTTP {error.code}{detail}."
        except (URLError, TimeoutError, OSError):
            return "Keenable search failed: could not reach the API."
        except (ValueError, UnicodeError):
            return "Keenable search failed: invalid JSON response."

        if not isinstance(data, dict) or not isinstance(data.get("results"), list):
            return "Keenable search failed: unexpected response format."

        results = [
            {
                "title": item.get("title") or "",
                "url": item["url"],
                "snippet": item.get("snippet") or "",
            }
            for item in data["results"]
            if isinstance(item, dict) and isinstance(item.get("url"), str)
        ]
        return json.dumps(results, ensure_ascii=False)
