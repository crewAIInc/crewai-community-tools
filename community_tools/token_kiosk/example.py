# Required for both examples: TOKEN_KIOSK_API_KEY (from https://token-kiosk.gaib.ai).
# Optional: TOKEN_KIOSK_BASE_URL and TOKEN_KIOSK_MODEL.
# Use --crew to also run an agent with its separately configured CrewAI LLM.

import argparse
import os

from crewai import Agent, Crew, Task

from tool import TokenKioskChatTool


def main() -> None:
    parser = argparse.ArgumentParser(description="Try the Token Kiosk chat tool.")
    parser.add_argument("--crew", action="store_true", help="Also run a CrewAI agent.")
    args = parser.parse_args()

    tool = TokenKioskChatTool(
        model=os.getenv("TOKEN_KIOSK_MODEL") or "claude-3-5-sonnet",
    )
    print(tool.run(prompt="Suggest a short name for a neighborhood book club."))

    if args.crew:
        agent = Agent(
            role="Editorial assistant",
            goal="Review short pieces of creative copy",
            backstory="You use a second opinion to improve your suggestions.",
            tools=[tool],
        )
        task = Task(
            description="Use token_kiosk_chat to brainstorm names for a book club. Pick one.",
            expected_output="One name and a short reason for choosing it.",
            agent=agent,
        )
        print(Crew(agents=[agent], tasks=[task]).kickoff())


if __name__ == "__main__":
    main()
