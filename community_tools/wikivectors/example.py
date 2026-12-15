"""Copy this folder and run the example from inside it.

    pip install -r requirements.txt
    export WIKIVECTORS_KEY=wv_live_...    # free key (1,000 calls/mo): https://wikivectors.com/account
    python example.py

Environment variables:
    WIKIVECTORS_KEY      required (or WIKIVECTORS_API_KEY) for live Wikipedia calls.
    OPENAI_API_KEY       or MODEL, only to kick off the CrewAI agent at the end.
"""

from __future__ import annotations

import os

from crewai import Agent, Crew, Process, Task

from tool import (
    WikiVectorsAnswerTool,
    WikiVectorsCheckClaimsTool,
    WikiVectorsFactsTool,
    WikiVectorsSearchTool,
)


def direct_call(
    search: WikiVectorsSearchTool,
    answer: WikiVectorsAnswerTool,
    facts: WikiVectorsFactsTool,
    check_claims: WikiVectorsCheckClaimsTool,
) -> None:
    print("Direct call: search")
    print(search.run(query="Ada Lovelace Analytical Engine", limit=2))
    print()

    print("Direct call: answer")
    print(answer.run(question="When was Ada Lovelace born?"))
    print()

    print("Direct call: facts")
    print(facts.run(title="Ada Lovelace"))
    print()

    print("Direct call: check claims")
    print(
        check_claims.run(
            checks=[
                {
                    "name": "born_1815",
                    "question": "Was Ada Lovelace born in 1815?",
                    "type": "yes_no",
                },
                {
                    "name": "everest_continent",
                    "question": "Which continent is Mount Everest on?",
                    "type": "choice",
                    "options": ["Asia", "Europe", "South America"],
                },
            ]
        )
    )


def run_crew(
    search: WikiVectorsSearchTool,
    answer: WikiVectorsAnswerTool,
    facts: WikiVectorsFactsTool,
    check_claims: WikiVectorsCheckClaimsTool,
) -> None:
    agent = Agent(
        role="Wikipedia researcher",
        goal="Answer factual questions accurately using current English Wikipedia with citations",
        backstory=(
            "You always verify facts with your WikiVectors Wikipedia tools before "
            "answering. You include the exact Wikipedia revision permalink from each "
            "tool result and credit Wikipedia (CC BY-SA 4.0)."
        ),
        tools=[search, answer, facts, check_claims],
        verbose=True,
    )
    task = Task(
        description=(
            "Check when Ada Lovelace was born, what machine she is famous for writing "
            "an algorithm for, and verify whether she was born in 1815. Include the "
            "exact Wikipedia permalink(s) returned by the tools."
        ),
        expected_output="A short factual summary with the exact Wikipedia permalink(s).",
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
    search = WikiVectorsSearchTool(limit=3)
    answer = WikiVectorsAnswerTool()
    facts = WikiVectorsFactsTool()
    check_claims = WikiVectorsCheckClaimsTool()

    if not os.environ.get("WIKIVECTORS_KEY") and not os.environ.get("WIKIVECTORS_API_KEY"):
        print(
            "Set WIKIVECTORS_KEY (or WIKIVECTORS_API_KEY) to run the live Wikipedia "
            "calls. Free key (1,000 calls/month): https://wikivectors.com/account"
        )
        return

    direct_call(search, answer, facts, check_claims)

    if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("MODEL"):
        print()
        print(
            "Crew wiring is in run_crew(). Set OPENAI_API_KEY, or MODEL for "
            "another provider, then run this file again to kick off the crew."
        )
        return

    print()
    run_crew(search, answer, facts, check_claims)


if __name__ == "__main__":
    main()
