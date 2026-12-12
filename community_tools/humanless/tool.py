"""CrewAI tools for email verification and authenticator 2FA through Humanless.

Humanless (https://usehumanless.com) gives an agent a disposable email inbox
and an authenticator. The agent types the inbox address into a sign-up form,
waits for the email and gets the OTP code or magic link already parsed, and
can import the site's 2FA from its otpauth:// URI to generate TOTP codes.

Use it for your own apps, or apps you have permission to test. Never use it to
create accounts in bulk or to get around someone else's verification.

Reads HUMANLESS_API_KEY. Email and TOTP only.
"""

import os
import time
from typing import Any

import httpx
from crewai.tools import BaseTool, EnvVar
from humanless import Humanless, HumanlessError, HumanlessTimeoutError
from pydantic import BaseModel, Field, PrivateAttr

DEFAULT_BASE_URL = "https://api.usehumanless.com"


def _env_vars() -> list[EnvVar]:
    return [
        EnvVar(
            name="HUMANLESS_API_KEY", description="Humanless API key", required=True
        ),
        EnvVar(
            name="HUMANLESS_BASE_URL",
            description="API base URL",
            required=False,
            default=DEFAULT_BASE_URL,
        ),
    ]


def _error_text(e: HumanlessError) -> str:
    return f"Humanless error {e.status} {e.code}: {e.message}"


class _HumanlessTool(BaseTool):
    """Shared client. API errors come back as text so the agent can read them."""

    api_key: str | None = Field(default=None, exclude=True, repr=False)
    base_url: str | None = None
    env_vars: list[EnvVar] = Field(default_factory=_env_vars)
    _client: Humanless | None = PrivateAttr(default=None)

    @property
    def client(self) -> Humanless:
        if self._client is None:
            self._client = Humanless(self.api_key, base_url=self.base_url)
        return self._client

    def _http(
        self, method: str, path: str, body: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Authenticator routes are not in the humanless 0.1 SDK yet, so call the REST API directly."""
        key = self.api_key or os.environ.get("HUMANLESS_API_KEY", "")
        base = self.base_url or os.environ.get("HUMANLESS_BASE_URL") or DEFAULT_BASE_URL
        res = httpx.request(
            method,
            base.rstrip("/") + path,
            json=body,
            headers={"Authorization": f"Bearer {key}"},
            timeout=30,
        )
        data = res.json() if res.content else {}
        if res.status_code >= 400:
            err = data.get("error", {}) if isinstance(data, dict) else {}
            raise HumanlessError(
                res.status_code,
                err.get("code", "http_error"),
                err.get("message", res.text),
            )
        return data


class CreateInboxInput(BaseModel):
    ttl_seconds: int | None = Field(
        default=None,
        ge=60,
        le=86400,
        description="How long the inbox lives, in seconds. Default 1 hour, at most 24 hours.",
    )


class HumanlessCreateInboxTool(_HumanlessTool):
    name: str = "humanless_create_inbox"
    description: str = (
        "Create a disposable email inbox for signing up to, or logging in to, an app you are allowed to test. "
        "Returns the email address to type into the form, an identity_id, and since_unix_ms. After you submit "
        "the form, call humanless_wait_for_code with the identity_id and since_unix_ms."
    )
    args_schema: type[BaseModel] = CreateInboxInput

    def _run(self, ttl_seconds: int | None = None) -> str:
        since = int(time.time() * 1000)
        try:
            idn = self.client.create_identity(["email"], ttl_seconds=ttl_seconds)
        except HumanlessError as e:
            return _error_text(e)
        return (
            f"email: {idn['email']}\nidentity_id: {idn['identity_id']}\n"
            f"since_unix_ms: {since}\nexpires_at: {idn['expires_at']}"
        )


class WaitForCodeInput(BaseModel):
    identity_id: str = Field(
        ..., description="identity_id from humanless_create_inbox."
    )
    since_unix_ms: int | None = Field(
        default=None,
        description="since_unix_ms from humanless_create_inbox, so an email that arrived before this call still counts.",
    )
    timeout_seconds: int = Field(
        default=60, ge=1, le=300, description="How long to wait, from 1 to 300 seconds."
    )


class HumanlessWaitForCodeTool(_HumanlessTool):
    name: str = "humanless_wait_for_code"
    description: str = (
        "Wait for the next email to a Humanless inbox and return its verification code and/or magic link, "
        "already extracted. Call it right after submitting the form that sends the email. If nothing arrives "
        "in time it says so, and you can call it again."
    )
    args_schema: type[BaseModel] = WaitForCodeInput

    def _run(
        self,
        identity_id: str,
        since_unix_ms: int | None = None,
        timeout_seconds: int = 60,
    ) -> str:
        try:
            msg = self.client.wait_for_message(
                identity_id,
                channel="email",
                timeout=timeout_seconds,
                since=since_unix_ms,
            )
        except HumanlessTimeoutError:
            return f"No email arrived within {timeout_seconds} seconds. Check the form was submitted, then call again."
        except HumanlessError as e:
            return _error_text(e)
        lines = [f"from: {msg['sender']}", f"subject: {msg.get('subject') or ''}"]
        if msg.get("code"):
            lines.append(f"code: {msg['code']}")
        if msg.get("url"):
            lines.append(f"magic_link: {msg['url']}")
        if not msg.get("code") and not msg.get("url"):
            lines.append(f"no code or link found; text: {msg['raw_snippet']}")
        return "\n".join(lines)


class EnrollAuthenticatorInput(BaseModel):
    identity_id: str = Field(
        ..., description="identity_id from humanless_create_inbox."
    )
    otpauth_uri: str | None = Field(
        default=None,
        description="The otpauth://totp/... URI from the app's 2FA setup page (behind the QR code).",
    )
    secret: str | None = Field(
        default=None,
        description="The base32 setup key, if the app shows one instead of a URI.",
    )
    issuer: str | None = Field(
        default=None, description="App name, needed with secret."
    )


class HumanlessEnrollAuthenticatorTool(_HumanlessTool):
    name: str = "humanless_enroll_authenticator"
    description: str = (
        "Import an app's authenticator 2FA setup (otpauth:// URI or base32 setup key) into a Humanless identity "
        "and return the current 6-digit code to confirm setup. Later codes come from "
        "humanless_get_authenticator_code with the returned authenticator_id."
    )
    args_schema: type[BaseModel] = EnrollAuthenticatorInput

    def _run(
        self,
        identity_id: str,
        otpauth_uri: str | None = None,
        secret: str | None = None,
        issuer: str | None = None,
    ) -> str:
        body = {
            k: v
            for k, v in {
                "otpauth_uri": otpauth_uri,
                "secret": secret,
                "issuer": issuer,
            }.items()
            if v
        }
        try:
            a = self._http("POST", f"/v1/identities/{identity_id}/authenticators", body)
        except HumanlessError as e:
            return _error_text(e)
        return f"authenticator_id: {a['authenticator_id']}\ncurrent_code: {a['current_code']}"


class AuthenticatorCodeInput(BaseModel):
    identity_id: str = Field(
        ..., description="identity_id the authenticator belongs to."
    )
    authenticator_id: str = Field(
        ..., description="authenticator_id from humanless_enroll_authenticator."
    )


class HumanlessGetAuthenticatorCodeTool(_HumanlessTool):
    name: str = "humanless_get_authenticator_code"
    description: str = (
        "Return the current TOTP code of an imported authenticator, for a 2FA prompt at login. "
        "Near the end of a 30 second period it also returns the next code."
    )
    args_schema: type[BaseModel] = AuthenticatorCodeInput

    def _run(self, identity_id: str, authenticator_id: str) -> str:
        try:
            c = self._http(
                "GET",
                f"/v1/identities/{identity_id}/authenticators/{authenticator_id}/code",
            )
        except HumanlessError as e:
            return _error_text(e)
        text = f"code: {c['code']} (valid for {c['seconds_remaining']} more seconds)"
        if c.get("next_code"):
            text += f"\nnext_code: {c['next_code']}"
        return text


class DeleteIdentityInput(BaseModel):
    identity_id: str = Field(..., description="identity_id to delete.")


class HumanlessDeleteIdentityTool(_HumanlessTool):
    name: str = "humanless_delete_identity"
    description: str = (
        "Delete a Humanless inbox and its authenticators when you are done with them."
    )
    args_schema: type[BaseModel] = DeleteIdentityInput

    def _run(self, identity_id: str) -> str:
        try:
            self.client.delete_identity(identity_id)
        except HumanlessError as e:
            return _error_text(e)
        return f"deleted {identity_id}"


def humanless_tools(
    api_key: str | None = None, base_url: str | None = None
) -> list[BaseTool]:
    """All five tools, for Agent(tools=...)."""
    classes = [
        HumanlessCreateInboxTool,
        HumanlessWaitForCodeTool,
        HumanlessEnrollAuthenticatorTool,
        HumanlessGetAuthenticatorCodeTool,
        HumanlessDeleteIdentityTool,
    ]
    return [cls(api_key=api_key, base_url=base_url) for cls in classes]
