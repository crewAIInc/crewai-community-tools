"""Copy this folder and run the example from inside it.

    pip install -r requirements.txt
    python example.py

No key is needed for the direct call (free, rate-limited public endpoint). The crew runs only when
OPENAI_API_KEY or MODEL is already set. Optional: SAFETOCALL_API_URL (default https://safetocall.xyz).
"""

import os

from crewai import Agent, Crew, Process, Task

from tool import SafeToCallCheckTool

BASE_USDC = "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913"


def direct_call(tool: SafeToCallCheckTool) -> None:
    print("Direct call")
    print(tool.run(chain_id=8453, address=BASE_USDC))


def run_crew(tool: SafeToCallCheckTool) -> None:
    agent = Agent(
        role="Pre-trade checker",
        goal="Check a token with the SafeToCall tool before any swap is proposed",
        backstory=(
            "You never propose a swap before calling safetocall_check_contract. "
            "You report the verdict and the not_checked list, and you stop on a stop verdict."
        ),
        tools=[tool],
        verbose=True,
    )
    task = Task(
        description=f"Check token {BASE_USDC} on Base (chain id 8453) and report the verdict.",
        expected_output="The verdict, the reason and the main not_checked items.",
        agent=agent,
    )
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=True)
    print(crew.kickoff())


def main() -> None:
    tool = SafeToCallCheckTool()
    direct_call(tool)
    if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("MODEL"):
        print("Set OPENAI_API_KEY, or MODEL for another provider, to run the crew in run_crew().")
        return
    run_crew(tool)


if __name__ == "__main__":
    main()
