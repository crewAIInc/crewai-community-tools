# Required for both examples: SPARKRAY_API_KEY.
# Optional: SPARKRAY_BASE_URL and SPARKRAY_MODEL.
# Use --crew to also run an agent with its separately configured CrewAI LLM.

import argparse
import os

from crewai import Agent, Crew, Task

from tool import SparkRayChatTool


def main() -> None:
    parser = argparse.ArgumentParser(description="Try the SparkRay chat tool.")
    parser.add_argument("--crew", action="store_true", help="Also run a CrewAI agent.")
    args = parser.parse_args()

    tool = SparkRayChatTool(
        model=os.getenv("SPARKRAY_MODEL") or "deepseek/v4.1-flash/chat",
    )
    print(tool.run(prompt="Suggest three concise names for a developer changelog tool."))

    if args.crew:
        agent = Agent(
            role="Technical writer",
            goal="Draft clear, concise product names and release copy",
            backstory="You verify naming ideas with an external model before deciding.",
            tools=[tool],
        )
        task = Task(
            description="Use sparkray_chat to brainstorm changelog tool names and pick one.",
            expected_output="One chosen name with a one-sentence rationale.",
            agent=agent,
        )
        print(Crew(agents=[agent], tasks=[task]).kickoff())


if __name__ == "__main__":
    main()
