"""Copy this folder and run the example from inside it.

    pip install -r requirements.txt
    python example.py

Needs Python 3.11 to 3.13.

Environment variables:
    ALEXEIN_API_KEY  required: a key that can write, from https://app.alexein.ai/console/keys
    OPENAI_API_KEY   only for the crew; the direct calls need no model key. For another
                     provider set MODEL and that provider's key, and install its extra,
                     for example crewai[anthropic]

memory_add stores whatever the agent writes. Text from an untrusted page or email can end
up in long-term memory, so give it only to agents whose input you trust.
"""

import os
import uuid

from crewai import Agent, Crew, Process, Task

from tool import AlexeinAddTool, AlexeinSearchTool


def direct_call(add: AlexeinAddTool, search: AlexeinSearchTool) -> None:
    print("Direct call")
    saved = add.run(text="Dana's dog is a greyhound called Biscuit.")
    print(saved)
    if saved.startswith("Error:"):
        return
    print()
    print(search.run(query="What kind of dog does Dana have, and what is it called?"))


def run_crew(add: AlexeinAddTool, search: AlexeinSearchTool) -> None:
    agent = Agent(
        role="Personal assistant",
        goal="Help Dana, using what Dana told you before",
        backstory=(
            "You call memory_search before you answer anything about Dana, and memory_add "
            "when Dana tells you something worth keeping. When nothing is remembered, you say so."
        ),
        tools=[search, add],
        verbose=True,
    )
    task = Task(
        description=(
            "Dana says: 'I'm buying my dog a winter coat. What breed is he again? "
            "And remember that he hates the rain.' Reply to her."
        ),
        expected_output="The dog's breed, and a note that his dislike of rain was saved.",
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
    if not os.environ.get("ALEXEIN_API_KEY"):
        print(
            "Set ALEXEIN_API_KEY to a key that can read and write, then run this again."
        )
        print("Make one at https://app.alexein.ai/console/keys")
        return

    # Your app's own id for the user. A new one each run, so the example starts empty.
    user_id = f"crewai-example-{uuid.uuid4().hex[:8]}"
    add = AlexeinAddTool(user_id=user_id)
    search = AlexeinSearchTool(user_id=user_id)
    direct_call(add, search)

    if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("MODEL"):
        print()
        print(
            "Crew wiring is in run_crew(). Set OPENAI_API_KEY, or MODEL for "
            "another provider, then run this file again to kick off the crew."
        )
        return

    print()
    run_crew(add, search)


if __name__ == "__main__":
    main()
