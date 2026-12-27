"""Copy this folder and run the example from inside it.

    pip install -r requirements.txt
    python example.py

Environment variables:
    KOSA8_API_KEY   kosa8 Cloud API key (create one at https://app.kosa8.com)
    KOSA8_CLOUD_URL optional, defaults to https://api.kosa8.com

The crew runs only when OPENAI_API_KEY or MODEL is also set.
"""

import os

from crewai import Agent, Crew, Process, Task

from tool import Kosa8ShellTool


def direct_call(tool: Kosa8ShellTool) -> None:
    print("Direct call")
    print(tool.run(command="uname -a && python3 --version"))
    print()
    print(tool.run(command="echo 'print(2 ** 10)' > calc.py && python3 calc.py"))


def run_crew(tool: Kosa8ShellTool) -> None:
    agent = Agent(
        role="Sandbox engineer",
        goal="Answer questions by running commands in the kosa8 sandbox",
        backstory=(
            "You never run code on the local machine. You call kosa8_shell, "
            "read its output, and report what it printed."
        ),
        tools=[tool],
        verbose=True,
    )
    task = Task(
        description=(
            "Write a Python script that prints the first ten prime numbers, "
            "run it in the sandbox, and report the output."
        ),
        expected_output="The first ten prime numbers, as printed by the script.",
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
    tool = Kosa8ShellTool(persistent=True)
    try:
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
    finally:
        tool.close()


if __name__ == "__main__":
    main()
