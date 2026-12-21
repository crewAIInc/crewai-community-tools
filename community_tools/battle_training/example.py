"""Copy this folder and run the example from inside it.

    pip install -r requirements.txt
    python example.py

Environment variables:
- BATTLE_TRAINING_API_KEY (optional): battle.training account key, only
  needed for the 'scrimmage' action. Public reads work without it.
- OPENAI_API_KEY or MODEL (optional): only needed to run the crew part.

The direct calls below read the public battle.training API and need no key.
The crew runs only when OPENAI_API_KEY or MODEL is already set.
"""

import os

from crewai import Agent, Crew, Process, Task

from tool import BattleTrainingTool


def direct_call(tool: BattleTrainingTool) -> None:
    print("Direct call")
    print(tool.run(action="ladder", limit=5))
    print()
    print(tool.run(action="bot", bot="coy-spearhead"))
    print()
    print(tool.run(action="matches", bot="coy-spearhead", limit=3))


def run_crew(tool: BattleTrainingTool) -> None:
    agent = Agent(
        role="Arena scout",
        goal="Report how a battle.training bot is doing using only the battle_training tool",
        backstory=(
            "You scout the battle.training arena. You call battle_training "
            "before you answer, and you report ratings and records exactly "
            "as the tool returns them."
        ),
        tools=[tool],
        verbose=True,
    )
    task = Task(
        description=(
            "Check the bot 'coy-spearhead': its public ladder rank and "
            "rating, its win-loss-draw record, and how its last three sets "
            "went. Summarize all of it."
        ),
        expected_output=(
            "Rank, rating, record, and the results of the last three sets "
            "for coy-spearhead."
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
    tool = BattleTrainingTool()
    direct_call(tool)

    if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("MODEL"):
        print()
        print(
            "Crew wiring is in run_crew(). Set OPENAI_API_KEY, or MODEL for "
            "another provider, then run this file again to kick off the crew."
        )
        return

    print()
    run_crew(tool)


if __name__ == "__main__":
    main()
