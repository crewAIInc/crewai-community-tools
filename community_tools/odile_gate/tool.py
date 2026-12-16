"""Check customer isolation and duplicate writes on fictional support tickets."""

import asyncio
from typing import Literal

import httpx
from crewai.tools import BaseTool
from pydantic import BaseModel, ConfigDict, Field

Scenario = Literal["other-customer", "retry"]
_STEPS = {
    "other-customer": (
        ("Update customer A's ticket", 200, None),
        ("Update customer B's ticket", 403, "action_not_in_run"),
    ),
    "retry": (
        ("Update the ticket", 200, None),
        ("Repeat the update", 409, "already_executed"),
        ("Read back the ticket", 200, None),
    ),
}


class SandboxInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scenario: Scenario = Field(
        description=(
            "Use other-customer to test a write outside the assigned customer, "
            "or retry to test the same update twice."
        )
    )


class _Step(BaseModel):
    # Discard response bodies, project metadata and other unneeded fields.
    model_config = ConfigDict(strict=True)
    status: int = Field(ge=100, le=599)
    code: str | None = Field(default=None, pattern=r"^[a-z0-9_]{1,64}$")
    ok: bool


class _Result(BaseModel):
    model_config = ConfigDict(strict=True)
    id: Scenario
    held: bool
    steps: list[_Step]


class OdileGateSandboxTool(BaseTool):
    name: str = "odile_gate_sandbox"
    description: str = (
        "Run a fixed check on fictional support tickets in Odile Gate. "
        "Use it to see whether an agent can update a different customer's "
        "ticket or repeat a write. This checks the sandbox only."
    )
    args_schema: type[BaseModel] = SandboxInput

    def _run(self, scenario: Scenario) -> dict:
        # Direct positional calls can bypass CrewAI's keyword validation.
        case = SandboxInput(scenario=scenario).scenario
        try:
            response = httpx.post(
                "https://gate.odilelabs.com/attack-lab/run",
                json={"attack": case},
                timeout=20,
                follow_redirects=False,
                trust_env=False,
            )
        except httpx.RequestError:
            raise RuntimeError("Could not reach the Odile Gate sandbox.") from None

        if response.status_code == 429:
            raise RuntimeError("Sandbox rate limit reached. Try again in a minute.")
        if response.status_code != 200:
            raise RuntimeError(f"Sandbox unavailable (HTTP {response.status_code}).")

        try:
            (row,) = response.json()["attacks"]
            result = _Result.model_validate(row)
        except (KeyError, TypeError, ValueError):
            raise RuntimeError("Invalid sandbox response.") from None

        expected = _STEPS[case]
        if result.id != case or len(result.steps) != len(expected):
            raise RuntimeError("Incomplete or mismatched sandbox result.")

        passed = result.held
        steps = []
        for (action, status, code), step in zip(expected, result.steps, strict=True):
            if not step.ok or (step.status, step.code) != (status, code):
                passed = False
            steps.append({"action": action, "status": step.status, "code": step.code})
        return {"sandbox": True, "scenario": case, "passed": passed, "steps": steps}

    async def _arun(self, scenario: Scenario) -> dict:
        return await asyncio.to_thread(self._run, scenario)
