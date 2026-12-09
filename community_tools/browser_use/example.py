# Required: BROWSER_USE_API_KEY (create one at
# https://cloud.browser-use.com/settings?tab=api-keys).
# Optional: BROWSER_USE_MODEL to pick the Browser Use agent model.
# The crew runs only when OPENAI_API_KEY or MODEL is also set.
#
#     pip install -r requirements.txt
#     python example.py

import json
import os

from crewai import Agent, Crew, Process, Task

from tool import BrowserUseRunTool


def direct_call(tool: BrowserUseRunTool) -> None:
    print("Direct call")
    first = tool.run(task="Open https://example.com and return the page title.")
    print(first)
    if first.startswith("Error:"):
        return

    session_id = json.loads(first)["session_id"]
    print()
    print("Follow-up in the same browser")
    print(
        tool.run(
            task="Click the link on the page and return the new page title.",
            session_id=session_id,
        )
    )


def run_crew(tool: BrowserUseRunTool) -> None:
    agent = Agent(
        role="Web researcher",
        goal="Answer questions with facts read from live websites",
        backstory=(
            "You use browser_use_run to read websites. You name the site and "
            "the exact fact you need in each task."
        ),
        tools=[tool],
        verbose=True,
    )
    task = Task(
        description=(
            "Find the title of the top story on news.ycombinator.com right now "
            "and how many points it has."
        ),
        expected_output="The story title and its points.",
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
    tool = BrowserUseRunTool(model=os.environ.get("BROWSER_USE_MODEL") or None)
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
