"""Copy this folder and run the example from inside it.

    pip install -r requirements.txt
    python example.py

Environment variables:
    FLUCTLIGHTDB_MEMORY_PATH  optional. Directory for the store. This example
                              writes to a temporary directory and ignores it.
    OPENAI_API_KEY            or MODEL, only to kick off the crew at the end.

No API key is required for the direct calls. The same package can also be
passed to CrewAI as Memory(storage=FluctlightDBStorage(path)); this example
only shows the tools, which is what this repository asks for.
"""

import os
import tempfile
from pathlib import Path

from crewai import Agent, Crew, Process, Task
from crewai_fluctlightdb import FluctlightDBStorage

from tool import FluctlightDBRecallTool, FluctlightDBRememberTool


def direct_call(remember: FluctlightDBRememberTool, recall: FluctlightDBRecallTool) -> None:
    print("Direct call")
    print(remember.run(content="The launch review is on Thursday at 10am in room B."))
    print(remember.run(content="Priya owns the billing retry queue.", scope="/team"))
    print()
    print(recall.run(query="When is the launch review?"))
    print()
    print(recall.run(query="Who owns billing retries?", scope_prefix="/team"))
    print()
    print(recall.run(query="missing topic that was never stored"))


def run_crew(remember: FluctlightDBRememberTool, recall: FluctlightDBRecallTool) -> None:
    agent = Agent(
        role="Notes assistant",
        goal="Save facts the user asks you to keep, and look them up later",
        backstory=(
            "You keep a small local notebook. You call fluctlightdb_remember "
            "to save a fact and fluctlightdb_recall to look one up. You say "
            "when a note is not in the store."
        ),
        tools=[remember, recall],
        verbose=True,
    )
    task = Task(
        description=(
            "Save that the design review is on Friday at 3pm. Then look up "
            "when the design review is."
        ),
        expected_output="The design review time, taken from the stored note.",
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
    with tempfile.TemporaryDirectory(prefix="fluctlightdb-example-") as tmp:
        path = str(Path(tmp) / "memory")
        storage = FluctlightDBStorage(path)
        try:
            remember = FluctlightDBRememberTool(path=path)
            recall = FluctlightDBRecallTool(path=path)
            remember.attach_storage(storage)
            recall.attach_storage(storage)
            direct_call(remember, recall)

            if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("MODEL"):
                print()
                print(
                    "Crew wiring is in run_crew(). Set OPENAI_API_KEY, or MODEL for "
                    "another provider, then run this file again to kick off the crew."
                )
                return

            print()
            run_crew(remember, recall)
        finally:
            storage.close()


if __name__ == "__main__":
    main()
