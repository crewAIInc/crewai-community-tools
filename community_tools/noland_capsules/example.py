"""Copy this folder and run the example from inside it.

    pip install -r requirements.txt
    python example.py

No environment variable and no API key are needed to use the Noland Context
Capsules tools. Only the optional CrewAI Crew agent run needs an LLM provider
key (OPENAI_API_KEY or MODEL), and only if you run a crew.
"""

import os

from crewai import Agent, Crew, Process, Task
from tool import NolandCapsulesQueryTool, NolandCapsulesSearchTool


def direct_call(
    search_tool: NolandCapsulesSearchTool, query_tool: NolandCapsulesQueryTool
) -> None:
    print("Direct call: list free capsules")
    print(search_tool.run(query="browser"))
    print()
    print("Direct call: query a free capsule")
    print(
        query_tool.run(
            capsule_id="browser-support-decisions",
            query="URL canParse firefox",
        )
    )
    print()
    print("Direct call: paid capsule is refused")
    print(
        query_tool.run(
            capsule_id="agentic-commerce-payment-rail-decision-matrix",
            query="x",
        )
    )


def run_crew(
    search_tool: NolandCapsulesSearchTool, query_tool: NolandCapsulesQueryTool
) -> None:
    agent = Agent(
        role="Platform researcher",
        goal="Answer browser support questions from free capsule data",
        backstory=(
            "You look up free Noland Context Capsules before you answer. "
            "You cite the capsule id and verified_at for every fact."
        ),
        tools=[search_tool, query_tool],
        verbose=True,
    )
    task = Task(
        description=(
            "List the free capsules about browsers, then report since which "
            "Firefox version URL.canParse is supported. Cite verified_at."
        ),
        expected_output=(
            "The matching free capsule ids, the Firefox version for "
            "URL.canParse, and the verified_at date."
        ),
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
    search_tool = NolandCapsulesSearchTool()
    query_tool = NolandCapsulesQueryTool()
    direct_call(search_tool, query_tool)

    if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("MODEL"):
        print()
        print(
            "Crew wiring is in run_crew(). Set OPENAI_API_KEY, or MODEL for "
            "another provider, then run this file again to kick off the crew."
        )
        return

    print()
    run_crew(search_tool, query_tool)


if __name__ == "__main__":
    main()
