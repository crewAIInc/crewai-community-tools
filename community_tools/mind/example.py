"""Copy this folder and run the example from inside it.

    pip install -r requirements.txt
    export MIND_API_KEY=mind_...   # free account: m-i-n-d.ai, Settings, Developer, API Keys
    python example.py

Environment variables:
    MIND_API_KEY   required, your MIND key
    MIND_BASE_URL  optional, default https://m-i-n-d.ai
    OPENAI_API_KEY or MODEL   needed only for the crew part

The direct calls save one entry to your MIND, then search for it. The crew runs
only when OPENAI_API_KEY or MODEL is already set.
"""

import os

from crewai import Agent, Crew, Process, Task

from tool import MindQueryTool, MindRememberTool


def direct_call(remember: MindRememberTool, query: MindQueryTool) -> None:
    print("Direct call")
    print(
        remember.run(
            title="CrewAI example note",
            content="Dana from the CrewAI example prefers meetings before 10 am.",
        )
    )
    print()
    print(query.run(query="When does Dana from the CrewAI example prefer meetings?")[:800])


def run_crew(remember: MindRememberTool, query: MindQueryTool) -> None:
    agent = Agent(
        role="Assistant with long-term memory",
        goal="Answer from what MIND already knows and save new facts the user gives",
        backstory=(
            "You call mind_query before you answer questions about the user. "
            "When the user tells you a new fact, you save it with mind_remember."
        ),
        tools=[remember, query],
        verbose=True,
    )
    task = Task(
        description=(
            "The user says: 'Remember that the CrewAI example demo moved to "
            "Thursday.' Then they ask: 'When does Dana prefer meetings?' Save the "
            "new fact and answer the question from MIND."
        ),
        expected_output="Confirmation the fact was saved, plus Dana's meeting preference.",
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
    remember = MindRememberTool()
    query = MindQueryTool()
    direct_call(remember, query)

    if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("MODEL"):
        print()
        print(
            "Crew wiring is in run_crew(). Set OPENAI_API_KEY, or MODEL for "
            "another provider, then run this file again to kick off the crew."
        )
        return

    print()
    run_crew(remember, query)


if __name__ == "__main__":
    main()
