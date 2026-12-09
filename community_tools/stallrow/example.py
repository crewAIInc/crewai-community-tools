"""Copy this folder and run the example from inside it.

    pip install -r requirements.txt
    python example.py

Environment variables:
- STALLROW_WALLET_PRIVATE_KEY (required to actually fetch): the
  private key of a Base wallet holding a small amount of USDC. Each
  call pays $0.005 USDC over x402. Without it the tool fails closed —
  the direct call below prints the price it *would* have paid and pays
  nothing.
- STALLROW_MAX_PRICE_USDC (optional): hard per-call price cap in USDC.
  Defaults to 0.005, exactly the endpoint's price; any higher price is
  refused before signing.

The crew runs only when OPENAI_API_KEY or MODEL is already set.
"""

import os

from crewai import Agent, Crew, Process, Task

from tool import StallRowPageMetadataTool


def direct_call(tool: StallRowPageMetadataTool) -> None:
    print("Direct call")
    print(tool.run(url="https://www.x402.org/"))


def run_crew(tool: StallRowPageMetadataTool) -> None:
    agent = Agent(
        role="Web research assistant",
        goal="Learn a page's identity and shape before fetching it in full",
        backstory=(
            "You check a page's declared metadata with the StallRow Page "
            "Metadata tool before deciding whether its full content is "
            "worth fetching, and you report exactly what the tool returned."
        ),
        tools=[tool],
        verbose=True,
    )
    task = Task(
        description=(
            "Fetch the metadata for https://www.x402.org/ and report its "
            "title, description, and h1/h2 heading outline."
        ),
        expected_output="The page's title, description, and heading outline.",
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
    tool = StallRowPageMetadataTool()
    direct_call(tool)

    if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("MODEL"):
        print()
        print(
            "Crew wiring is in run_crew(). Set OPENAI_API_KEY, or MODEL for "
            "another provider, then run this file again to kick off the crew."
        )
        return

    print()
    run_crew(tool)


if __name__ == "__main__":
    main()
