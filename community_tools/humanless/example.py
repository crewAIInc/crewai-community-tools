"""Sign up to a demo app, verify the email and turn on 2FA with Humanless.

    pip install -r requirements.txt
    python example.py

Environment variables:
    HUMANLESS_API_KEY  optional. Without it, the example mints a free 1-hour
                       sandbox key (POST https://api.usehumanless.com/v1/sandbox/keys,
                       no account). Sandbox keys only receive mail from the
                       Humanless demo app and only import its authenticator.
    OPENAI_API_KEY or MODEL  optional. The crew runs only when one is set.

The target is Humanless's public demo app, https://api.usehumanless.com/demo/acme.
Point the tools at your own app, or an app you have permission to test.
"""

import os
import re
from html import unescape

import httpx
from crewai import Agent, Crew, Process, Task
from crewai.tools import BaseTool
from pydantic import BaseModel, Field

from tool import (
    HumanlessCreateInboxTool,
    HumanlessDeleteIdentityTool,
    HumanlessEnrollAuthenticatorTool,
    HumanlessWaitForCodeTool,
    humanless_tools,
)

DEMO = "https://api.usehumanless.com/demo/acme"


def post_demo_form(step: str, email: str, code: str | None = None) -> str:
    """POST one form of the demo app and return the HTML."""
    form = {"email": email, **({"code": code} if code else {})}
    return httpx.post(f"{DEMO}/{step}", data=form, timeout=30).text


def submit_demo_form(step: str, email: str, code: str | None = None) -> str:
    """POST one form of the demo app and return the page as text (a stand-in for a browser tool)."""
    html = post_demo_form(step, email, code)
    uri = re.search(r"otpauth://totp/[^\"'<\s]+", html)
    html = re.sub(r"<(style|script)[\s\S]*?</\1>", "", html)
    text = re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", html))).strip()
    return text[:1200] + (f"\n2FA setup URI: {unescape(uri.group(0))}" if uri else "")


def field(text: str, name: str) -> str:
    return re.search(rf"^{name}: (\S+)", text, re.M).group(1)


def direct_call() -> None:
    print("Direct calls")
    created = HumanlessCreateInboxTool().run()
    print(created.replace(field(created, "email"), "<email>"))
    email, identity_id, since = (
        field(created, "email"),
        field(created, "identity_id"),
        field(created, "since_unix_ms"),
    )

    submit_demo_form("signup", email)
    got = HumanlessWaitForCodeTool().run(
        identity_id=identity_id, since_unix_ms=int(since)
    )
    print(got)

    html = post_demo_form("verify", email, field(got, "code"))
    uri = unescape(re.search(r"otpauth://totp/[^\"'<\s]+", html).group(0))
    enrolled = HumanlessEnrollAuthenticatorTool().run(
        identity_id=identity_id, otpauth_uri=uri
    )
    print(enrolled)

    page = submit_demo_form("2fa", email, field(enrolled, "current_code"))
    print("2FA on:", "Two-factor (completed)" in page)
    print(HumanlessDeleteIdentityTool().run(identity_id=identity_id))


class DemoFormInput(BaseModel):
    step: str = Field(..., description="One of: signup, verify, 2fa.")
    email: str = Field(..., description="The email address used to sign up.")
    code: str | None = Field(
        default=None, description="The code to submit, for verify and 2fa."
    )


class DemoFormTool(BaseTool):
    name: str = "demo_app_form"
    description: str = (
        "Submit a form of the demo Acme app: signup (email only), verify (emailed code), "
        "2fa (authenticator code). Returns the resulting page text."
    )
    args_schema: type[BaseModel] = DemoFormInput

    def _run(self, step: str, email: str, code: str | None = None) -> str:
        return submit_demo_form(step, email, code)


def run_crew() -> None:
    agent = Agent(
        role="Sign-up QA tester",
        goal="Check that the demo app's sign-up, email verification and 2FA setup work",
        backstory=(
            "You test sign-up flows of apps your team owns or has permission to test. "
            "You use a fresh Humanless inbox for each run and delete it at the end."
        ),
        tools=[*humanless_tools(), DemoFormTool()],
        verbose=True,
    )
    task = Task(
        description=(
            "Create a Humanless inbox and sign up to the demo app with its email. Wait for the verification "
            "code and submit it. The next page shows an otpauth:// URI: enroll it as an authenticator and "
            "submit the current code to turn on 2FA. Delete the inbox when done."
        ),
        expected_output="Whether each step (sign-up, email verification, 2FA) succeeded.",
        agent=agent,
    )
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=True)
    print("Crew result")
    print(crew.kickoff())


def main() -> None:
    if not os.environ.get("HUMANLESS_API_KEY"):
        res = httpx.post("https://api.usehumanless.com/v1/sandbox/keys", timeout=30)
        res.raise_for_status()
        os.environ["HUMANLESS_API_KEY"] = res.json()["key"]
        print("Using a 1-hour Humanless sandbox key.\n")

    direct_call()

    if not os.environ.get("OPENAI_API_KEY") and not os.environ.get("MODEL"):
        print()
        print(
            "Crew wiring is in run_crew(). Set OPENAI_API_KEY, or MODEL for "
            "another provider, then run this file again to kick off the crew."
        )
        return

    print()
    run_crew()


if __name__ == "__main__":
    main()
