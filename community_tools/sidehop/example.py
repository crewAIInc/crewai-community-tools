# Required: SIDEHOP_API_KEY, from https://sidehop.com/dashboard/keys/.
# Optional: SIDEHOP_BASE_URL and SIDEHOP_MODEL.
# The agent runs on Sidehop too, so no other key is needed.

import os

from crewai import LLM, Agent, Crew, Task

from tool import SidehopChatTool

BASE_URL = os.getenv("SIDEHOP_BASE_URL") or "https://api.sidehop.com/v1"


def main() -> None:
    tool = SidehopChatTool(
        model=os.getenv("SIDEHOP_MODEL") or "deepseek-v4.1-flash-1214-uncensored",
    )
    print(tool.run(prompt="In two sentences, a villain explains why he burned the map."))

    agent = Agent(
        role="Thriller editor",
        goal="Choose the strongest villain line for a novel",
        backstory="You ask an uncensored model for raw drafts, then pick and polish.",
        tools=[tool],
        llm=LLM(
            model="glm-5.3",
            custom_openai=True,
            base_url=BASE_URL,
            api_key=os.environ["SIDEHOP_API_KEY"],
        ),
    )
    task = Task(
        description=(
            "Use sidehop_chat once to get three threatening lines from a crime boss, "
            "then return the best one."
        ),
        expected_output="One line of dialogue.",
        agent=agent,
    )
    print(Crew(agents=[agent], tasks=[task]).kickoff())


if __name__ == "__main__":
    main()
