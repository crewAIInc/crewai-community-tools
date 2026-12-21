"""CrewAI tools for web search, extraction, research and browsing through WebRouter.

WebRouter (https://github.com/Nimbleway/webrouter) is an open-source library
that puts one interface in front of several search and extraction providers.
It works with no API key and does not discover provider credentials from the
process environment. To use a paid provider, pass its key explicitly through
provider_api_keys; calls served by that provider are billed to that key.

WebRouterResearchTool searches and reads pages with no key; a research
backend such as Parallel answers on its own once given its key.
WebRouterBrowserTool drives a browser on this machine (provider "local"),
which needs Chrome or Chromium installed, for example through
`playwright install chromium`. Construct it with enabled=True only for agents
and pages you trust. The browser can reach internal sites available to its
backend, including through redirects and page-triggered navigation.
"""

from typing import Literal

from crewai.tools import BaseTool
from pydantic import BaseModel, Field, PrivateAttr, SecretStr
from web_router import BrowserHandle, WebRouter, WebRouterError


def _error_text(message: str, keys: dict[str, SecretStr]) -> str:
    for key in keys.values():
        if value := key.get_secret_value():
            message = message.replace(value, "[redacted]")
    return message


def _open_router(keys: dict[str, SecretStr]) -> WebRouter:
    return WebRouter(
        use_environment=False,
        provider_config={
            provider: {"api_key": key.get_secret_value()}
            for provider, key in keys.items()
        },
    )


def _clip(text: str, limit: int | None) -> str:
    if limit is None or len(text) <= limit:
        return text
    return text[:limit].rstrip() + " [...]"


class WebRouterSearchInput(BaseModel):
    query: str = Field(..., description="What to search the web for.")
    max_results: int = Field(
        default=5,
        ge=1,
        le=20,
        description="How many results to return, from 1 to 20.",
    )
    include_domains: list[str] | None = Field(
        default=None,
        description="Only return results from these domains, for example ['docs.python.org'].",
    )


class WebRouterSearchTool(BaseTool):
    name: str = "webrouter_search"
    description: str = (
        "Search the web and return ranked results, each with a title, URL and "
        "snippet. Use this to find current information or pages on a topic. "
        "To read a result in full, pass its URL to webrouter_extract."
    )
    args_schema: type[BaseModel] = WebRouterSearchInput
    provider: str | None = Field(
        default=None,
        description="Send every call to this provider, e.g. 'tavily'. None lets WebRouter pick and fall back.",
    )
    provider_api_keys: dict[str, SecretStr] = Field(
        default_factory=dict,
        exclude=True,
        repr=False,
        description="Explicit provider API keys, e.g. {'tavily': SecretStr(key)}. Empty uses keyless backends.",
    )
    max_chars_per_result: int | None = Field(
        default=1000,
        description="Cap on each result's snippet. None for no cap.",
    )

    def _run(
        self,
        query: str,
        max_results: int = 5,
        include_domains: list[str] | None = None,
    ) -> str:
        try:
            with _open_router(self.provider_api_keys) as router:
                response = router.search(
                    query,
                    provider=self.provider,
                    max_results=max_results,
                    include_domains=include_domains,
                )
        except WebRouterError as error:
            return f"Search failed: {_error_text(str(error), self.provider_api_keys)}"

        if not response.results:
            return f"No results for {query!r}."
        lines = []
        for rank, result in enumerate(response.results, start=1):
            snippet = " ".join((result.description or result.content).split())
            lines.append(f"{rank}. {result.title or result.url}\n   {result.url}")
            if snippet:
                lines.append(f"   {_clip(snippet, self.max_chars_per_result)}")
        return "\n".join(lines)


class WebRouterExtractInput(BaseModel):
    urls: list[str] = Field(
        ...,
        min_length=1,
        max_length=10,
        description="One to ten http(s) URLs to read.",
    )


class WebRouterExtractTool(BaseTool):
    name: str = "webrouter_extract"
    description: str = (
        "Read one or more web pages and return their main content as markdown. "
        "Use this when you have a URL and need what the page says. URLs that "
        "could not be read are listed with the reason."
    )
    args_schema: type[BaseModel] = WebRouterExtractInput
    provider: str | None = Field(
        default=None,
        description="Send every call to this provider, e.g. 'firecrawl'. None lets WebRouter pick and fall back.",
    )
    provider_api_keys: dict[str, SecretStr] = Field(
        default_factory=dict,
        exclude=True,
        repr=False,
        description="Explicit provider API keys, e.g. {'tavily': SecretStr(key)}. Empty uses keyless backends.",
    )
    max_chars_per_page: int | None = Field(
        default=20000,
        description="Cap on each page's content. None for no cap.",
    )

    def _run(self, urls: list[str]) -> str:
        try:
            with _open_router(self.provider_api_keys) as router:
                response = router.extract(
                    urls, provider=self.provider, format="markdown"
                )
        except WebRouterError as error:
            return f"Could not read {', '.join(urls)}: {_error_text(str(error), self.provider_api_keys)}"

        sections = []
        for document in response.documents:
            title = document.title or document.url
            content = _clip(document.content, self.max_chars_per_page)
            sections.append(f"# {title}\nURL: {document.url}\n\n{content}")
        if response.failures:
            failed = "\n".join(
                f"- {failure.url}: {_error_text(failure.error, self.provider_api_keys)}"
                for failure in response.failures
            )
            sections.append(f"Could not read:\n{failed}")
        return "\n\n---\n\n".join(sections)


class WebRouterResearchInput(BaseModel):
    question: str = Field(..., description="The question to research.")
    max_sources: int = Field(
        default=4,
        ge=1,
        le=10,
        description="How many web pages to read, from 1 to 10.",
    )
    include_domains: list[str] | None = Field(
        default=None,
        description="Only use sources from these domains, for example ['docs.python.org'].",
    )


class WebRouterResearchTool(BaseTool):
    name: str = "webrouter_research"
    description: str = (
        "Research a question in one step: find the most relevant web pages, "
        "read them, and return what each one says with its URL. Use this for "
        "questions that need several sources; answer from the returned text "
        "and cite the URLs."
    )
    args_schema: type[BaseModel] = WebRouterResearchInput
    research_provider: str | None = Field(
        default=None,
        description=(
            "A research backend, e.g. 'parallel', that answers with citations "
            "after a run of several minutes. It needs its key in "
            "provider_api_keys. None searches and reads pages keylessly."
        ),
    )
    provider_api_keys: dict[str, SecretStr] = Field(
        default_factory=dict,
        exclude=True,
        repr=False,
        description="Explicit provider API keys, e.g. {'parallel': SecretStr(key)}. Empty uses keyless backends.",
    )
    max_chars_per_source: int | None = Field(
        default=4000,
        description="Cap on each source's text. None for no cap.",
    )
    research_timeout: float = Field(
        default=600.0,
        description="Seconds to wait for a research_provider run.",
    )

    def _run(
        self,
        question: str,
        max_sources: int = 4,
        include_domains: list[str] | None = None,
    ) -> str:
        keys = self.provider_api_keys
        try:
            with _open_router(keys) as router:
                if self.research_provider is not None:
                    return self._deep(router, question, include_domains)
                found = router.search(
                    question, max_results=max_sources, include_domains=include_domains
                )
                if not found.results:
                    return f"No sources found for {question!r}."
                try:
                    pages = router.extract(
                        [result.url for result in found.results], format="markdown"
                    ).documents
                except WebRouterError:
                    pages = []
        except WebRouterError as error:
            return f"Research failed: {_error_text(str(error), keys)}"

        read = {document.url: document for document in pages}
        sections = []
        for number, result in enumerate(found.results, start=1):
            document = read.get(result.url)
            title = (document and document.title) or result.title or result.url
            text = (
                (document and document.content) or result.description or result.content
            )
            sections.append(
                f"[{number}] {title}\nURL: {result.url}\n\n"
                f"{_clip(text.strip(), self.max_chars_per_source)}"
            )
        return f"Sources for: {question}\n\n" + "\n\n---\n\n".join(sections)

    def _deep(
        self, router: WebRouter, question: str, include_domains: list[str] | None
    ) -> str:
        response = router.research(
            question,
            provider=self.research_provider,
            include_domains=include_domains,
            timeout=self.research_timeout,
        )
        lines = [response.answer or "The research run returned no answer."]
        if response.citations:
            lines.append("\nSources:")
            lines.extend(
                f"- {citation.title or citation.url}: {citation.url}"
                for citation in response.citations
            )
        return "\n".join(lines)


class WebRouterBrowserInput(BaseModel):
    action: Literal["goto", "snapshot", "click", "type", "press", "read", "close"] = (
        Field(
            ...,
            description=(
                "goto opens url; snapshot lists the page's elements with refs; "
                "click and type act on an element by ref; press sends a key such as "
                "'Enter'; read returns the page text; close ends the session."
            ),
        )
    )
    url: str | None = Field(
        default=None, description="For goto: the http(s) URL to open."
    )
    ref: str | None = Field(
        default=None,
        description="For click and type: an element ref from the latest snapshot, e.g. 'e14'.",
    )
    text: str | None = Field(default=None, description="For type: the text to enter.")
    submit: bool = Field(
        default=False, description="For type: press Enter after typing."
    )
    key: str | None = Field(
        default=None, description="For press: the key, e.g. 'Enter' or 'Tab'."
    )


class WebRouterBrowserTool(BaseTool):
    """Opt-in browser tool. Use a separate instance for each agent or task.

    A single session shares page state, refs and cookies across calls on the
    same instance, including calls from different threads. Use it sequentially;
    concurrent calls can interfere. Close it when the task ends.
    """

    name: str = "webrouter_browser"
    description: str = (
        "Drive a real browser for pages that need interaction: forms, buttons, "
        "pagination, or content that loads with JavaScript. The session stays "
        "open between calls. Start with goto, which returns the page's elements "
        "with refs; click or type with a ref; read to get the page text; close "
        "when done. For a page that only needs reading, use webrouter_extract."
    )
    args_schema: type[BaseModel] = WebRouterBrowserInput
    enabled: bool = Field(
        default=False,
        strict=True,
        description="Opt in to browser access for trusted agents and pages.",
    )
    provider: str = Field(
        default="local",
        description="Browser backend. 'local' launches Chrome or Chromium on this machine with no key.",
    )
    provider_api_keys: dict[str, SecretStr] = Field(
        default_factory=dict,
        exclude=True,
        repr=False,
        description="Explicit keys for a hosted browser backend. Not needed for 'local'.",
    )
    headless: bool = Field(
        default=True, description="False shows the local browser window."
    )
    session_timeout: float = Field(
        default=300.0,
        description="Seconds the session may live before it is closed.",
    )
    max_chars: int | None = Field(
        default=8000,
        description="Cap on each snapshot or page read. None for no cap.",
    )
    _router: WebRouter | None = PrivateAttr(default=None)
    _browser: BrowserHandle | None = PrivateAttr(default=None)

    def _run(
        self,
        action: str,
        url: str | None = None,
        ref: str | None = None,
        text: str | None = None,
        submit: bool = False,
        key: str | None = None,
    ) -> str:
        if not self.enabled:
            return "Browser access is disabled. Enable it when constructing the tool."
        if action == "close":
            self.close()
            return "Browser session closed."
        try:
            return self._act(action, url, ref, text, submit, key)
        except WebRouterError as error:
            return f"Browser {action} failed: {_error_text(str(error), self.provider_api_keys)}"

    def _act(
        self,
        action: str,
        url: str | None,
        ref: str | None,
        text: str | None,
        submit: bool,
        key: str | None,
    ) -> str:
        if action == "goto":
            if not url or not url.startswith(("http://", "https://")):
                return "goto needs an http(s) url."
            self._session().goto(url)
        elif action in ("click", "type") and not ref:
            return f"{action} needs a ref from the latest snapshot."
        elif action == "click":
            self._session().click(ref=ref)
        elif action == "type":
            if text is None:
                return "type needs text."
            self._session().type(text, ref=ref, submit=submit)
        elif action == "press":
            if not key:
                return "press needs a key."
            self._session().press(key)
        elif action == "read":
            document = self._session().read(format="text")
            return (
                f"# {document.title or document.url}\nURL: {document.url}\n\n"
                + _clip(document.content, self.max_chars)
            )
        elif action != "snapshot":
            return f"Unknown action {action!r}."
        snapshot = self._session().snapshot(max_chars=self.max_chars)
        note = (
            "\n(Snapshot cut to fit; refs past the cut are not available.)"
            if snapshot.truncated
            else ""
        )
        return f"Page: {snapshot.title or snapshot.url}\nURL: {snapshot.url}\n\n{snapshot.tree}{note}"

    def _session(self) -> BrowserHandle:
        if self._browser is None or self._browser.released:
            if self._router is None:
                self._router = _open_router(self.provider_api_keys)
            self._browser = self._router.open_browser(
                self.provider, headless=self.headless, timeout=self.session_timeout
            )
        return self._browser

    def close(self) -> None:
        """Release the browser session and its router. Safe to call more than once."""
        browser, router = self._browser, self._router
        self._browser = self._router = None
        try:
            if browser is not None and not browser.released:
                browser.release()
        finally:
            if router is not None:
                router.close()
