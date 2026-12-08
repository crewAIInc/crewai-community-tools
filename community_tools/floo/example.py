"""Copy this folder and run the example from inside it.

    pip install -r requirements.txt
    python example.py

Set FLOO_KEY to your Floo API key before running. The direct call uses
FLOO_KEY. The crew runs only when OPENAI_API_KEY or MODEL is already set.
"""

import os

from crewai import Agent, Crew, Process, Task

from tool import FlooMCPTool


def direct_call(tool: FlooMCPTool) -> None:
    print("Direct call")
    print(tool.run(tool_name="list_apps", arguments="{}"))


def run_crew(tool: FlooMCPTool) -> None:
    agent = Agent(
        role="Floo app assistant",
        goal="List the Floo apps in the user's org using only the Floo tool",
        backstory=(
            "You manage apps on Floo. You call floo_mcp_call with "
            "tool_name list_apps before you answer."
        ),
        tools=[tool],
        verbose=True,
    )
    task = Task(
        description=(
            "List the Floo apps in the user's org. Use the floo_mcp_call "
            "tool with tool_name set to list_apps and empty arguments, "
            "then reply with the apps you found."
        ),
        expected_output="A list of the Floo apps in the user's org.",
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
    tool = FlooMCPTool()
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
