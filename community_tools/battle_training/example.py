"""Run from inside this folder.

    pip install -r requirements.txt
    python example.py

Environment variables:
- BATTLE_TRAINING_API_KEY: only for UploadVersionTool (your own bot).
- OPENAI_API_KEY or MODEL: only to run the crew part.
Read tools need no key.
"""

import os

from crewai import Agent, Crew, Process, Task

from tool import CoachingReportTool, LadderTool


def main() -> None:
    ladder = LadderTool()
    coach = CoachingReportTool()
    print(ladder.run(limit=5))
    print(coach.run(bot="jarvis-vanguard"))

    if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("MODEL"):
        print("Set OPENAI_API_KEY or MODEL to run the crew part.")
        return

    scout = Agent(
        role="Arena scout",
        goal="Report ladder state and coach one bot with computed numbers",
        backstory="You quote tool output verbatim; you never recompute records.",
        tools=[ladder, coach],
        verbose=True,
    )
    task = Task(
        description="Summarize the top 5 ladder entries and the coaching focus list for 'jarvis-vanguard'.",
        expected_output="Ladder summary plus coaching focus list.",
        agent=scout,
    )
    crew = Crew(agents=[scout], tasks=[task], process=Process.sequential, verbose=True)
    print(crew.kickoff())


if __name__ == "__main__":
    main()
