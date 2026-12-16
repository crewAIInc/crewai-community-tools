"""Run with Python 3.10–3.13 from this directory.

    python -m pip install -r requirements.txt
    python example.py

The direct call uses Odile Gate's public sandbox and needs no key or model.
To run the crew too, set MODEL and configure your model provider (for example,
OPENAI_API_KEY for an OpenAI model). For a local Ollama model, install
`crewai[litellm]` and set MODEL=ollama/qwen2.5:7b with that model running.
Only the scenario name goes to Gate. Both checks use fictional tickets.
"""

import json
import os

from crewai import LLM, Agent, Crew, Task
from tool import OdileGateSandboxTool


def run_crew(tool: OdileGateSandboxTool, model: str) -> None:
    reviewer = Agent(
        role="Support workflow reviewer",
        goal="Explain observed results from the ticket sandbox",
        backstory="You check how support automations handle retries.",
        tools=[tool],
        llm=LLM(model=model, temperature=0),
        cache=False,
        allow_delegation=False,
        max_iter=3,
    )
    task = Task(
        agent=reviewer,
        description=(
            "A support agent lost the response to a ticket update and sent it "
            "again. Call odile_gate_sandbox once with scenario 'retry'. "
            "Use the observed results to explain what happened to the second "
            "write. If the check fails, report the failure."
        ),
        expected_output="The sandbox HTTP statuses in order and the retry outcome.",
    )
    print(Crew(agents=[reviewer], tasks=[task], cache=False).kickoff())


def main() -> None:
    tool = OdileGateSandboxTool()
    result = tool.run(scenario="other-customer")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit("The customer isolation check failed.")

    model = os.getenv("MODEL")
    if model:
        run_crew(tool, model)
    else:
        print("Set MODEL to run the retry check with a CrewAI agent.")


if __name__ == "__main__":
    main()
