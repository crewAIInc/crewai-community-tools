"""Copy this folder and run the example from inside it.

    pip install -r requirements.txt
    python example.py

Environment variables used for live Global Kling AI API calls (https://kling.ai/dev):
- KLING_ACCESS_KEY
- KLING_SECRET_KEY
- KLING_API_BASE_URL (optional, defaults to https://api-singapore.klingai.com)

For CrewAI agents, set OPENAI_API_KEY (or MODEL for another LLM provider).
"""

import os

from crewai import Agent, Crew, Process, Task

from tool import KlingAIGenerationTool


def direct_call(tool: KlingAIGenerationTool) -> None:
    print("Direct call")
    print(
        tool.run(
            action="text_to_video",
            prompt="Neon signs reflecting off a rain-soaked Tokyo street, slow dolly forward.",
            aspect_ratio="16:9",
            duration="5",
        )
    )


def run_crew(tool: KlingAIGenerationTool) -> None:
    agent = Agent(
        role="Creative video producer",
        goal="Create and track Kling AI video generation tasks from creative briefs",
        backstory=(
            "You plan concise cinematic prompts and submit them through "
            "kling_ai_generation, returning the task ID or configuration summary."
        ),
        tools=[tool],
        verbose=True,
    )
    task = Task(
        description=(
            "Submit a 5-second 16:9 text-to-video request showing golden-hour waves "
            "breaking against basalt cliffs, and report the tool output."
        ),
        expected_output="Submitted Kling task response or prepared request summary.",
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
    tool = KlingAIGenerationTool()
    direct_call(tool)

    if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("MODEL"):
        print()
        print(
            "Crew wiring is in run_crew(). Set KLING_ACCESS_KEY, KLING_SECRET_KEY, "
            "and OPENAI_API_KEY (or MODEL), then run this file again to kick off the crew."
        )
        return

    print()
    run_crew(tool)


if __name__ == "__main__":
    main()
