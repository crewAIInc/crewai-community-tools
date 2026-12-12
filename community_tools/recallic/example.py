"""Copy this folder and run the example from inside it.

    pip install -r requirements.txt
    python example.py

Needs a running Recallic server (https://github.com/Recallic/Recallic,
docs/quickstart.md: `docker compose up -d`) and a key:

    RECALLIC_API_KEY  a Recallic key with role `service`
    RECALLIC_URL      optional, default http://localhost:8000

The crew runs only when OPENAI_API_KEY or MODEL is also set.
"""

import os

from crewai import Agent, Crew, Process, Task

from tool import RecallicRecallTool, RecallicSaveTool


def direct_call(save: RecallicSaveTool, recall: RecallicRecallTool) -> None:
    print("Direct call")
    print(save.run(fact="I moved to Pune in March."))
    print()
    print(recall.run(query="Which city did I move to?"))
    print()
    print(recall.run(query="What is my brother's name?"))


def run_crew(save: RecallicSaveTool, recall: RecallicRecallTool) -> None:
    agent = Agent(
        role="Personal assistant",
        goal="Help the user, using what they told you before",
        backstory=(
            "Before answering anything about the user's life, you look it up "
            "with recall_memory. When they tell you something about themselves, "
            "you save it with save_memory. When there is no record, you say so."
        ),
        tools=[save, recall],
        verbose=True,
    )
    task = Task(
        description=(
            "The user asks: 'Which city did I move to, and what is my "
            "brother's name?' Answer both."
        ),
        expected_output="The city, and either the brother's name or that there is no record of it.",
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
    save = RecallicSaveTool(user_id="example-user")
    recall = RecallicRecallTool(user_id="example-user")
    direct_call(save, recall)

    if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("MODEL"):
        print()
        print(
            "Crew wiring is in run_crew(). Set OPENAI_API_KEY, or MODEL for "
            "another provider, then run this file again to kick off the crew."
        )
        return

    print()
    run_crew(save, recall)


if __name__ == "__main__":
    main()
