"""Copy this folder and run the example from inside it.

    pip install -r requirements.txt
    export KLING_ACCESS_KEY="your-access-key"
    export KLING_SECRET_KEY="your-secret-key"
    python example.py

Environment variables:
- KLING_ACCESS_KEY (required): Kling AI API access key (https://kling.ai/dev).
- KLING_SECRET_KEY (required): Kling AI API secret key. Generation calls spend Kling AI credits.
- KLING_API_BASE_URL (optional): HTTPS base URL override (defaults to https://api-singapore.klingai.com).
- OPENAI_API_KEY, or MODEL for another provider: only needed for the crew run.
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
            "kling_ai_generation, returning the submitted task ID and API response."
        ),
        tools=[tool],
        verbose=True,
    )
    task = Task(
        description=(
            "Submit a 5-second 16:9 text-to-video request showing golden-hour waves "
            "breaking against basalt cliffs, and report the tool output."
        ),
        expected_output="Submitted Kling task ID and API response.",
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
    if not os.environ.get("KLING_ACCESS_KEY") or not os.environ.get("KLING_SECRET_KEY"):
        print("KLING_ACCESS_KEY and KLING_SECRET_KEY are not set. Get keys at https://kling.ai/dev")
        return

    tool = KlingAIGenerationTool()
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
