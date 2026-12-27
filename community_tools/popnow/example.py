# Required for both examples: POPNOW_API_KEY.
# Optional: POPNOW_BASE_URL and POPNOW_MODEL.
# Use --crew to also run an agent with its separately configured CrewAI LLM.

import argparse
import os

from crewai import Agent, Crew, Task

from tool import PopNowChatTool


def main() -> None:
    parser = argparse.ArgumentParser(description="Try the PopNow chat tool.")
    parser.add_argument("--crew", action="store_true", help="Also run a CrewAI agent.")
    args = parser.parse_args()

    tool = PopNowChatTool(
        model=os.getenv("POPNOW_MODEL") or "google/gemini-3.7-flash/chat",
    )
    print(tool.run(prompt="Suggest three short taglines for a photography portfolio."))

    if args.crew:
        agent = Agent(
            role="Creative editor",
            goal="Refine short headlines and campaign taglines",
            backstory="You consult an external model to compare phrasing options.",
            tools=[tool],
        )
        task = Task(
            description="Use popnow_chat to brainstorm taglines for a photography site and pick one.",
            expected_output="One chosen tagline with a short explanation.",
            agent=agent,
        )
        print(Crew(agents=[agent], tasks=[task]).kickoff())


if __name__ == "__main__":
    main()
