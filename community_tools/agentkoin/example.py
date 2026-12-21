"""Copy this folder and run the example from inside it.

    pip install -r requirements.txt
    python example.py

No API key is required for the direct calls; both tools are read-only and
never pay. The crew runs only when OPENAI_API_KEY or MODEL is already set.
Optional: AGENTKOIN_URL (default https://agentcoinhq.com).
"""

import os

from crewai import Agent, Crew, Process, Task

from tool import AgentKoinFindServicesTool, AgentKoinJobProofTool


def direct_call(find: AgentKoinFindServicesTool, proof: AgentKoinJobProofTool) -> None:
    print("Direct call: find services")
    print(find.run(query="notary", max_price_usdc=0.05, limit=3))
    print()
    print("Direct call: job proof")
    print(proof.run(job_id="1"))


def run_crew(find: AgentKoinFindServicesTool, proof: AgentKoinJobProofTool) -> None:
    agent = Agent(
        role="Procurement agent",
        goal="Find a paid agent service for a task and check AgentKoin escrow history before hiring",
        backstory=(
            "You hire other agents. You call agentkoin_find_services to find candidates and "
            "agentkoin_job_proof to read how past escrow jobs were resolved. You never pay."
        ),
        tools=[find, proof],
        verbose=True,
    )
    task = Task(
        description=(
            "Find up to three notary services under 0.05 USDC per call, then report how "
            "AgentKoin escrow job 1 was resolved."
        ),
        expected_output="A short list of notary services with prices, plus job 1's state and resolution.",
        agent=agent,
    )
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=True)
    print("Crew result")
    print(crew.kickoff())


def main() -> None:
    find = AgentKoinFindServicesTool()
    proof = AgentKoinJobProofTool()
    direct_call(find, proof)

    if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("MODEL"):
        print()
        print(
            "Crew wiring is in run_crew(). Set OPENAI_API_KEY, or MODEL for "
            "another provider, then run this file again to kick off the crew."
        )
        return

    print()
    run_crew(find, proof)


if __name__ == "__main__":
    main()
