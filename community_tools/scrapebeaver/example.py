"""Copy this folder and run the example from inside it.

    pip install -r requirements.txt
    export SCRAPEBEAVER_API_KEY="psk_..."   # create one at https://scrapebeaver.com/account
    python example.py

Environment variables:
- SCRAPEBEAVER_API_KEY (required): ScrapeBeaver API key. A search costs 1 credit, an
  assistant's answer 2; the free plan has 100 a month.
- OPENAI_API_KEY, or MODEL for another provider: only for the crew part.
"""

import os

from crewai import Agent, Crew, Process, Task
from crewai.tools import BaseTool

from tool import ScrapeBeaverAskAIAssistantTool, ScrapeBeaverGoogleSearchTool

QUESTION = "What is the best CRM for a 10-person sales team?"


def direct_call(search: BaseTool, ask: BaseTool) -> None:
    print("Direct call: Google")
    print(search.run(query=QUESTION))
    print()
    print("Direct call: ChatGPT")
    print(ask.run(prompt=QUESTION, assistant="chatgpt"))


def run_crew(tools: list[BaseTool]) -> None:
    agent = Agent(
        role="Market analyst",
        goal="Find out which products Google and AI assistants recommend",
        backstory=(
            "You never answer from memory. You call google_search and ask_ai_assistant "
            "first, then report what they returned, with links."
        ),
        tools=tools,
        llm=os.environ.get("MODEL"),
        verbose=True,
    )
    task = Task(
        description=f"Compare what Google and ChatGPT answer to this question: {QUESTION}",
        expected_output="The products each one recommends, which ones both name, and the links.",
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
    if not os.environ.get("SCRAPEBEAVER_API_KEY"):
        print("Set SCRAPEBEAVER_API_KEY first. Create a key at https://scrapebeaver.com/account")
        return

    search = ScrapeBeaverGoogleSearchTool(max_results=5)
    ask = ScrapeBeaverAskAIAssistantTool()
    direct_call(search, ask)

    if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("MODEL"):
        print()
        print(
            "Crew wiring is in run_crew(). Set OPENAI_API_KEY, or MODEL for "
            "another provider, then run this file again to kick off the crew."
        )
        return

    print()
    run_crew([search, ask])


if __name__ == "__main__":
    main()
