"""Copy this folder and run the example from inside it.

    pip install -r requirements.txt
    export IMPORTLY_API_KEY="your-api-key"   # get one at https://www.importly.io/login?mode=signup
    python example.py

Environment variables:
- IMPORTLY_API_KEY (required): Importly API key. Each call uses Importly credits.
- OPENAI_API_KEY, or MODEL for another provider: only for the crew part.
"""

import os

from crewai import Agent, Crew, Process, Task
from crewai.tools import BaseTool

from tool import ImportlyImportTool, ImportlyMetadataTool, ImportlyTranscriptTool


def direct_call(tools: list[BaseTool]) -> None:
    print("Direct call")
    metadata, transcript, _import = tools
    # ImportlyMetadataTool: title, duration, thumbnail for a link
    print(metadata.run(url="https://www.youtube.com/watch?v=jNQXAC9IVRw"))
    print()
    # ImportlyTranscriptTool: the transcript of the same link
    print(transcript.run(url="https://www.youtube.com/watch?v=jNQXAC9IVRw"))
    print()


def run_crew(tools: list[BaseTool]) -> None:
    agent = Agent(
        role="Media research assistant",
        goal="Answer questions about a video from its own transcript and metadata",
        backstory=(
            "You turn a link into a transcript and metadata with Importly before you answer, "
            "so you rely on what the video actually says rather than guessing."
        ),
        tools=tools,
        verbose=True,
    )
    task = Task(
        description=(
            "For https://www.youtube.com/watch?v=jNQXAC9IVRw, give the title and duration, "
            "then summarize what is said in one sentence."
        ),
        expected_output="The title, the duration in seconds, and a one-sentence summary.",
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
    if not os.environ.get("IMPORTLY_API_KEY"):
        print("Set IMPORTLY_API_KEY first. Get a key at https://www.importly.io/login?mode=signup")
        return

    tools: list[BaseTool] = [ImportlyMetadataTool(), ImportlyTranscriptTool(), ImportlyImportTool()]
    direct_call(tools)

    if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("MODEL"):
        print(
            "Crew wiring is in run_crew(). Set OPENAI_API_KEY, or MODEL for "
            "another provider, then run this file again to kick off the crew."
        )
        return

    print()
    run_crew(tools)


if __name__ == "__main__":
    main()
