"""Copy this folder and run the example from inside it.

    pip install -r requirements.txt
    python example.py

No API key is required: DEPLOY read access is free. The crew runs only when
OPENAI_API_KEY or MODEL is already set.
"""

import os

from crewai import Agent, Crew, Process, Task

from tool import DeployAskTool, DeployRecordTool


def direct_call(ask: DeployAskTool, record: DeployRecordTool) -> None:
    print("Direct call: deploy_ask")
    print(ask.run(question="Which robotaxis operate in Austin?")[:800])
    print()
    print("Direct call: deploy_get_record")
    print(record.run(entity="Unitree G1", type="model")[:800])


def run_crew(ask: DeployAskTool, record: DeployRecordTool) -> None:
    agent = Agent(
        role="Robotics analyst",
        goal="Answer questions about robots using only sourced DEPLOY records",
        backstory=(
            "You research robots and robotaxis. You call deploy_ask or "
            "deploy_get_record before you answer, cite the record URLs it "
            "returns, and say when DEPLOY does not hold a fact."
        ),
        tools=[ask, record],
        verbose=True,
    )
    task = Task(
        description=(
            "Which companies run robotaxis in Austin, and what does DEPLOY "
            "record about the Unitree G1 humanoid? Cite the record URLs."
        ),
        expected_output="A short answer with record URLs as citations.",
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
    ask = DeployAskTool()
    record = DeployRecordTool()
    direct_call(ask, record)

    if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("MODEL"):
        print()
        print(
            "Crew wiring is in run_crew(). Set OPENAI_API_KEY, or MODEL for "
            "another provider, then run this file again to kick off the crew."
        )
        return

    print()
    run_crew(ask, record)


if __name__ == "__main__":
    main()
