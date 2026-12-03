"""Copy this folder, then run: pip install -r requirements.txt && python example.py

Run a GetABrain tool directly, then hand the same tool to a CrewAI agent.

Environment variables:
    GETABRAIN_API_KEY, GETABRAIN_API_SECRET: your GetABrain key pair. Use a
        test-mode key while building: its answers are simulated, never reach
        people, and come back marked "simulated": true.
    OPENAI_API_KEY or MODEL: only needed for the crew part.
"""

import os

from crewai import Agent, Crew, Process, Task

from tool import GetABrainAskTool, GetABrainGetAnswersTool


def direct_call(ask: GetABrainAskTool) -> None:
    print("Direct call")
    print(
        ask.run(
            question="Which name is easier to remember?",
            query_type="multiple_choice",
            options=["Quillo", "Brightdesk"],
        )
    )


def run_crew(ask: GetABrainAskTool, get_answers: GetABrainGetAnswersTool) -> None:
    agent = Agent(
        role="Product checker",
        goal="Settle judgment calls by asking real people instead of guessing",
        backstory=(
            "You call getabrain_ask_human when a decision needs human judgment. "
            "If the result is pending, you report the query_id."
        ),
        tools=[ask, get_answers],
        verbose=True,
    )
    task = Task(
        description="Find out whether the headline 'Ship faster' is clear to a normal person.",
        expected_output="Yes or no, with what the person said.",
        agent=agent,
    )
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=True)
    print("Crew result")
    print(crew.kickoff())


def main() -> None:
    ask = GetABrainAskTool(max_wait_seconds=60)
    get_answers = GetABrainGetAnswersTool()
    direct_call(ask)

    if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("MODEL"):
        print()
        print("Set OPENAI_API_KEY, or MODEL for another provider, to run the crew too.")
        return

    print()
    run_crew(ask, get_answers)


if __name__ == "__main__":
    main()
