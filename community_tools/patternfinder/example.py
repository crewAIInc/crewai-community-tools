"""Install requirements.txt, then run this file from the example directory.

Set PATTERN_MODEL (LangChain provider:model) and CREW_MODEL (CrewAI provider/model).
Install the integrations for your chosen models. For any model that requires
authentication, set its provider's credential environment variable before running
the example, such as OPENAI_API_KEY or ANTHROPIC_API_KEY.
"""

import os

from crewai import LLM, Agent, Crew, Task
from langchain.chat_models import init_chat_model
from langchain_pattern import PatternFinder
from tool import PatternFinderTool

TEXTS = [
    "The manufacturing team removed unnecessary assembly steps before speeding up the line.",
    "The campus delivery team cut checkout steps before trying to dispatch orders faster.",
    "The support team added an on-call rotation to respond to weekend outages.",
]


def main() -> None:
    pattern_model = os.getenv("PATTERN_MODEL")
    crew_model = os.getenv("CREW_MODEL")
    if not pattern_model or not crew_model:
        raise SystemExit("Set PATTERN_MODEL (provider:model) and CREW_MODEL (provider/model).")
    finder = PatternFinder(
        init_chat_model(pattern_model),
        schema_guidance="Focus on decision rules and reasoning patterns that transfer across topics.",
    )
    tool = PatternFinderTool(finder=finder)
    print("Direct tool result", flush=True)
    print(tool.run(texts=TEXTS, top_k=1), flush=True)

    agent = Agent(
        role="Reasoning pattern analyst",
        goal="Explain the reasoning that different texts have in common",
        backstory="You use the find_patterns tool and support your conclusions with its evidence.",
        tools=[tool],
        llm=LLM(model=crew_model),
    )
    task = Task(
        description=f"Use find_patterns on these texts with top_k=1, then explain the match: {TEXTS}",
        expected_output="The closest pair, the reasoning it shares, and evidence from both texts.",
        agent=agent,
    )
    print("Crew result", flush=True)
    print(Crew(agents=[agent], tasks=[task]).kickoff())


if __name__ == "__main__":
    main()
