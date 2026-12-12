"""Copy this folder and run the example from inside it.

    pip install -r requirements.txt
    python example.py

Environment variables:
    SCHEMAGATE_DATABASE_URL  optional. SQLAlchemy URL of your own database, for
                             your own code. This example uses a bundled sample
                             schema and needs no database.
    OPENAI_API_KEY           or MODEL, only to kick off the crew at the end.

No API key is required for the direct calls.
"""

import os

from crewai import Agent, Crew, Process, Task

from tool import SchemagateTool

# Only people with the payroll role may see this table.
RESTRICT = {"hr_compensation": ["payroll"]}


def direct_call(analyst: SchemagateTool, payroll: SchemagateTool) -> None:
    print("Direct call")
    print(analyst.run(question="Which customers placed the most orders?"))
    print()

    question = "What is each employee's salary?"
    for who, tool in (("analyst", analyst), ("payroll", payroll)):
        shown = "hr_compensation" in tool.run(question=question)
        print(f"{who} sees the salary table: {shown}")


def run_crew(tool: SchemagateTool) -> None:
    agent = Agent(
        role="SQL analyst",
        goal="Write one correct SQL query using only the tables the tool returns",
        backstory=(
            "You write SQL for a large database. You call schemagate_select_tables "
            "before you write a query, and you say so when the tables it returns "
            "cannot answer the question."
        ),
        tools=[tool],
        verbose=True,
    )
    task = Task(
        description="Write a SQL query for: which customers placed the most orders?",
        expected_output="One SQL query and the names of the tables it uses.",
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
    # The caller is set here, not by the model, so an agent cannot give itself a role.
    analyst = SchemagateTool(
        database_url="demo", subject="okta:ana", roles=["analyst"], restrict=RESTRICT
    )
    payroll = SchemagateTool(
        database_url="demo", subject="okta:pat", roles=["payroll"], restrict=RESTRICT
    )
    direct_call(analyst, payroll)

    if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("MODEL"):
        print()
        print(
            "Crew wiring is in run_crew(). Set OPENAI_API_KEY, or MODEL for "
            "another provider, then run this file again to kick off the crew."
        )
        return

    print()
    run_crew(analyst)


if __name__ == "__main__":
    main()
