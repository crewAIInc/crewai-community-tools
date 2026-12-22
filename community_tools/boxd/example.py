"""Copy this folder, then run: pip install -r requirements.txt && python example.py

Run the boxd tools directly, then hand the same tools to a CrewAI agent.

Environment variables:
    BOXD_API_KEY: your boxd API key. Create one with
        `boxd auth keys create crewai --org <your-org>`.
    BOXD_REGION: optional, "fra" or "nyc".
    OPENAI_API_KEY or MODEL: only needed for the crew part.
"""

import os

from crewai import Agent, Crew, Process, Task

from tool import BoxdExecTool, BoxdFileTool, BoxdPythonTool


def direct_call(
    shell: BoxdExecTool, files: BoxdFileTool, python: BoxdPythonTool
) -> None:
    print("Direct call")
    print(shell.run(command="uname -sr && python3 --version"))
    print(
        files.run(
            action="write",
            path="/home/boxd/data/numbers.txt",
            content="3\n1\n4\n1\n5\n9\n",
        )
    )
    print(
        python.run(
            code="nums = [int(x) for x in open('/home/boxd/data/numbers.txt')]\nprint(sum(nums), max(nums))"
        )
    )


def run_crew(shell: BoxdExecTool, files: BoxdFileTool, python: BoxdPythonTool) -> None:
    agent = Agent(
        role="Data engineer",
        goal="Answer questions about data by running code in a boxd machine",
        backstory=(
            "You never guess numbers. You run Python or shell commands in your "
            "boxd machine and report what they print."
        ),
        tools=[shell, files, python],
        verbose=True,
    )
    task = Task(
        description=(
            "The file /home/boxd/data/numbers.txt holds one integer per line. "
            "Compute their median and their standard deviation (population) with "
            "Python, then save both to /home/boxd/data/stats.txt. Reply with the two values."
        ),
        expected_output="The median and the population standard deviation of the numbers.",
        agent=agent,
    )
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=True)
    print("Crew result")
    print(crew.kickoff())
    print(files.run(action="read", path="/home/boxd/data/stats.txt"))


def main() -> None:
    # One machine for the whole run: the shell tool creates it, the others attach.
    # The tools that run code are opt-in (allow_exec) and stop at their limits.
    shell = BoxdExecTool(
        allow_exec=True,
        persistent=True,
        max_machines=1,
        max_exec_calls=20,
        delete_after=3600,  # boxd deletes the machine after an hour, whatever happens here
    )
    started = shell.run(command="true")
    if "error" in started:
        print("Could not start a boxd machine:", started["error"])
        return
    files = BoxdFileTool(machine_id=shell.active_machine_id)
    python = BoxdPythonTool(
        allow_exec=True, machine_id=shell.active_machine_id, max_exec_calls=20
    )
    try:
        direct_call(shell, files, python)

        if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("MODEL"):
            print()
            print(
                "Crew wiring is in run_crew(). Set OPENAI_API_KEY, or MODEL for "
                "another provider, then run this file again to kick off the crew."
            )
            return

        print()
        run_crew(shell, files, python)
    finally:
        shell.close()  # deletes the machine


if __name__ == "__main__":
    main()
