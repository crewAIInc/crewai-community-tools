"""Copy this folder and run the example from inside it.

    pip install -r requirements.txt
    python example.py

KEENABLE_API_KEY is optional. Without it, the tool uses Keenable's public
search endpoint. The crew runs only when OPENAI_API_KEY or MODEL is set.
"""

import os

from crewai import Agent, Crew, Process, Task

from tool import KeenableSearchTool


def run_crew(tool: KeenableSearchTool) -> None:
    agent = Agent(
        role="Web researcher",
        goal="Find reliable web sources and cite them",
        backstory="You search the web when a question requires current information.",
        tools=[tool],
        verbose=True,
    )
    task = Task(
        description="Find information about CrewAI Flows and cite the source URLs.",
        expected_output="A short explanation with source URLs.",
        agent=agent,
    )
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=True)
    print(crew.kickoff())


def main() -> None:
    tool = KeenableSearchTool()
    print("Direct call")
    print(tool.run(query="CrewAI multi-agent framework", max_results=3))

    if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("MODEL"):
        print("Set OPENAI_API_KEY or MODEL to run the crew.")
        return
    run_crew(tool)


if __name__ == "__main__":
    main()
