"""Copy this folder and run the example from inside it (Python 3.10 to 3.13).

    pip install -r requirements.txt
    python example.py

Required: TINYFISH_API_KEY (create one at https://agent.tinyfish.ai/api-keys).
Add --agent to also run one TinyFish Agent task on a demo bookshop.
The crew runs only when OPENAI_API_KEY or MODEL is already set.
"""

import argparse
import os

from crewai import Agent, Crew, Process, Task
from tool import TinyFishAgentTool, TinyFishFetchTool, TinyFishSearchTool


def direct_call(
    search: TinyFishSearchTool,
    fetch: TinyFishFetchTool,
    agent_tool: TinyFishAgentTool,
    with_agent: bool,
) -> None:
    print("Direct call: search")
    print(search.run(query="CrewAI Flows", include_domains=["docs.crewai.com"]))
    print()
    print("Direct call: fetch")
    print(fetch.run(urls=["https://docs.crewai.com/en/introduction"])[:1500])
    if with_agent:
        print()
        print("Direct call: agent")
        print(
            agent_tool.run(
                url="https://books.toscrape.com",
                goal=(
                    "Open the Travel category from the left sidebar, then return "
                    "the title and price of the first 3 books."
                ),
            )
        )


def run_crew(search: TinyFishSearchTool, fetch: TinyFishFetchTool) -> None:
    agent = Agent(
        role="Web researcher",
        goal="Answer questions from current web sources and cite the pages you used",
        backstory=(
            "You call tinyfish_search to find pages, then tinyfish_fetch to read "
            "the ones that matter before you answer."
        ),
        tools=[search, fetch],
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
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=True)
    print("Crew result")
    print(crew.kickoff())


def main() -> None:
    parser = argparse.ArgumentParser(description="Try the TinyFish tools.")
    parser.add_argument(
        "--agent", action="store_true", help="Also run one TinyFish Agent task."
    )
    args = parser.parse_args()

    search = TinyFishSearchTool()
    fetch = TinyFishFetchTool()
    agent_tool = TinyFishAgentTool()
    direct_call(search, fetch, agent_tool, args.agent)

    if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("MODEL"):
        print()
        print(
            "Crew wiring is in run_crew(). Set OPENAI_API_KEY, or MODEL for "
            "another provider, then run this file again to kick off the crew."
        )
        return

    print()
    run_crew(search, fetch)


if __name__ == "__main__":
    main()
