"""Copy this folder and run the example from inside it (Python 3.11 or later).

    pip install -r requirements.txt
    playwright install chromium  # only if Chrome or Chromium is not installed
    python example.py

No API key is required. The tools use keyless backends and ignore ambient
provider keys such as TAVILY_API_KEY. To opt in to Tavily for these tools,
set WEBROUTER_TAVILY_API_KEY: this example explicitly forwards only that key.
Alternatively, pass provider_api_keys={"tavily": SecretStr(key)} when building
a tool. Explicit provider selection, e.g. provider="tavily", still works and
requires its key for a paid provider. Calls using that key are billed to it.
The research tool searches and reads pages with no key. Set
WEBROUTER_PARALLEL_API_KEY to have Parallel's research backend answer instead.
The browser tool runs Chrome or Chromium on this machine and needs no key.
The crew runs only when OPENAI_API_KEY or MODEL is already set.
"""

import os

from crewai import Agent, Crew, Process, Task
from pydantic import SecretStr
from tool import (
    WebRouterBrowserTool,
    WebRouterExtractTool,
    WebRouterResearchTool,
    WebRouterSearchTool,
)


def direct_call(
    search: WebRouterSearchTool,
    extract: WebRouterExtractTool,
    research: WebRouterResearchTool,
    browser: WebRouterBrowserTool,
) -> None:
    print("Direct call: search")
    print(search.run(query="CrewAI multi-agent framework", max_results=3))
    print()
    print("Direct call: extract")
    print(extract.run(urls=["https://docs.crewai.com/en/introduction"])[:1500])
    print()
    print("Direct call: research")
    print(
        research.run(question="How do CrewAI Flows differ from Crews?", max_sources=3)[
            :2000
        ]
    )
    print()
    print("Direct call: browser")
    print(browser.run(action="goto", url="https://quotes.toscrape.com/")[:1500])
    print(browser.run(action="read")[:800])
    print(browser.run(action="close"))


def run_crew(
    search: WebRouterSearchTool,
    extract: WebRouterExtractTool,
    research: WebRouterResearchTool,
    browser: WebRouterBrowserTool,
) -> None:
    agent = Agent(
        role="Web researcher",
        goal="Answer questions from current web sources and cite the pages you used",
        backstory=(
            "You call webrouter_research for broad questions, webrouter_search "
            "and webrouter_extract to find and read specific pages, and "
            "webrouter_browser when a page needs clicks or typing."
        ),
        tools=[search, extract, research, browser],
        verbose=True,
    )
    task = Task(
        description=(
            "What are Flows in CrewAI, and how do they differ from Crews? "
            "Answer in a short paragraph and list the URLs you read."
        ),
        expected_output="A short paragraph followed by the source URLs.",
        agent=agent,
    )
    crew = Crew(
        agents=[agent],
        tasks=[task],
        process=Process.sequential,
        verbose=True,
    )
    print("Crew result")
    print(crew.kickoff())


def main() -> None:
    provider_api_keys = {}
    if key := os.environ.get("WEBROUTER_TAVILY_API_KEY"):
        provider_api_keys["tavily"] = SecretStr(key)
    search = WebRouterSearchTool(provider_api_keys=provider_api_keys)
    extract = WebRouterExtractTool(provider_api_keys=provider_api_keys)
    research = WebRouterResearchTool(provider_api_keys=provider_api_keys)
    if key := os.environ.get("WEBROUTER_PARALLEL_API_KEY"):
        research = WebRouterResearchTool(
            research_provider="parallel",
            provider_api_keys={**provider_api_keys, "parallel": SecretStr(key)},
        )
    browser = WebRouterBrowserTool()
    try:
        direct_call(search, extract, research, browser)

        if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("MODEL"):
            print()
            print(
                "Crew wiring is in run_crew(). Set OPENAI_API_KEY, or MODEL for "
                "another provider, then run this file again to kick off the crew."
            )
            return

        print()
        run_crew(search, extract, research, browser)
    finally:
        browser.close()


if __name__ == "__main__":
    main()
