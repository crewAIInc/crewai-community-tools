"""Copy this folder and run the example from inside it.

    pip install -r requirements.txt
    python example.py

Environment variables:
    FOXAPIS_API_KEY  required. Get a key at https://foxapis.com/trial/?ref=crewai
    OPENAI_API_KEY or MODEL  optional, only to kick off the crew.

The direct calls ask for two records each, to keep the credits spent small.
"""

import json
import os

from crewai import Agent, Crew, Process, Task
from tool import (
    FoxAPIsExecutiveChangesTool,
    FoxAPIsFormDTool,
    FoxAPIsLayoffsTool,
)


def show(label: str, text: str) -> None:
    print(f"Direct call: {label}")
    try:
        data = json.loads(text)
    except ValueError:
        print(text)
        return
    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict):
        rows = next((v for v in data.values() if isinstance(v, list)), [])
    else:
        rows = []
    print(f"rows: {len(rows)}")
    print(text[:600])
    print()


def direct_call(
    raises: FoxAPIsFormDTool,
    layoffs: FoxAPIsLayoffsTool,
    changes: FoxAPIsExecutiveChangesTool,
) -> None:
    show("Form D raises", raises.run(state="CA", limit=2))
    show("layoff notices", layoffs.run(state="CA", limit=2))
    show("executive changes", changes.run(company="Intel", page_size=2))


def run_crew(tools: list) -> None:
    agent = Agent(
        role="Company researcher",
        goal="Report recent company events and cite the filing or notice behind each",
        backstory="You call the FoxAPIs tools and only report what a record says.",
        tools=tools,
        verbose=True,
    )
    task = Task(
        description="Name two recent layoff notices in California, with their sources.",
        expected_output="Two notices, each with its source link.",
        agent=agent,
    )
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=True)
    print("Crew result")
    print(crew.kickoff())


def main() -> None:
    raises = FoxAPIsFormDTool()
    layoffs = FoxAPIsLayoffsTool()
    changes = FoxAPIsExecutiveChangesTool()
    direct_call(raises, layoffs, changes)

    if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("MODEL"):
        print(
            "Crew wiring is in run_crew(). Set OPENAI_API_KEY, or MODEL for "
            "another provider, then run this file again to kick off the crew."
        )
        return

    run_crew([raises, layoffs, changes])


if __name__ == "__main__":
    main()
