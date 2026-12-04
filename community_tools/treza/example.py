"""Copy this folder and run the example from inside it.

    pip install -r requirements.txt
    export TREZA_API_KEY=...   # make one at https://www.trezalabs.com/platform/api-keys
    python example.py

Environment variables:
    TREZA_API_KEY   required. A Treza API key with the pipelines read, write and run permissions.
    OPENAI_API_KEY  or MODEL, only to kick off the crew at the end.

Renders use the account's prepaid Treza credits. Each tool is built with
max_cost_usd, so a render priced above it is refused before anything is spent.
"""

import os

from crewai import Agent, Crew, Process, Task

from tool import TrezaGetRunTool, TrezaImageTool, TrezaVideoTool


def direct_call(image: TrezaImageTool) -> None:
    print("Direct call")
    print(image.run(prompt="A red fox in fresh snow at sunrise, photo", aspect_ratio="16:9"))


def run_crew(image: TrezaImageTool, video: TrezaVideoTool, get_run: TrezaGetRunTool) -> None:
    agent = Agent(
        role="Social video producer",
        goal="Make the visuals a post needs with the Treza tools, within the budget",
        backstory=(
            "You make pictures and short clips for social posts. You call treza_image "
            "for stills and treza_video for clips, and you report each file's url and price."
        ),
        tools=[image, video, get_run],
        verbose=True,
    )
    task = Task(
        description=(
            "Make a vertical 9:16 clip, about 5 seconds, of a paper boat drifting down a "
            "rainy city gutter, for a Short. If it is still running, check it with "
            "treza_get_run."
        ),
        expected_output="The clip's url, its price in US dollars and the model used.",
        agent=agent,
    )
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=True)
    print("Crew result")
    print(crew.kickoff())


def main() -> None:
    if not os.environ.get("TREZA_API_KEY"):
        print("Set TREZA_API_KEY first: https://www.trezalabs.com/platform/api-keys")
        return

    # The caps are set here, not by the model, so an agent cannot raise them.
    image = TrezaImageTool(max_cost_usd=0.25)
    video = TrezaVideoTool(max_cost_usd=1.50, wait_seconds=300)
    get_run = TrezaGetRunTool()

    direct_call(image)

    if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("MODEL"):
        print()
        print(
            "Crew wiring is in run_crew(). Set OPENAI_API_KEY, or MODEL for "
            "another provider, then run this file again to kick off the crew."
        )
        return

    print()
    run_crew(image, video, get_run)


if __name__ == "__main__":
    main()
