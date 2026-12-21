"""Copy this folder and run the example from inside it.

    pip install -r requirements.txt
    python example.py

No API key is required: the tools use the CyberWareX free trial
(a few calls per client IP per UTC day).
Optional: CYBERWAREX_PRIVATE_KEY, the hex key of a Base wallet with USDC, to
pay per call over x402 once the free quota is used (also run
pip install "cyberwarex[x402]"). Paid calls are charged to that wallet.
The crew runs only when OPENAI_API_KEY or MODEL is already set.
"""

import os

from crewai import Agent, Crew, Process, Task

from tool import CyberWareXPageTool, CyberWareXSearchTool


def direct_call(search: CyberWareXSearchTool, page: CyberWareXPageTool) -> None:
    print("Direct call: search")
    print(search.run(query="CrewAI multi-agent framework", max_results=3))
    print()
    print("Direct call: read page")
    print(page.run(url="https://docs.crewai.com/en/introduction", max_chars=1500))


def run_crew(search: CyberWareXSearchTool, page: CyberWareXPageTool) -> None:
    agent = Agent(
        role="Web researcher",
        goal="Answer questions from current web sources and cite the pages you used",
        backstory=(
            "You call cyberwarex_web_search to find pages, then "
            "cyberwarex_read_page to read the ones that matter before you answer."
        ),
        tools=[search, page],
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
    search = CyberWareXSearchTool()
    page = CyberWareXPageTool()
    direct_call(search, page)

    if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("MODEL"):
        print()
        print(
            "Crew wiring is in run_crew(). Set OPENAI_API_KEY, or MODEL for "
            "another provider, then run this file again to kick off the crew."
        )
        return

    print()
    run_crew(search, page)


if __name__ == "__main__":
    main()
