"""StallRow page-metadata tool — CrewAI's first x402 pay-per-call tool.

Fetches one web page's declared metadata in a single call — title,
description, canonical URL, OpenGraph and Twitter card fields, document
language, favicon, the h1/h2 heading outline, and word count — from
StallRow's live `POST /v1/page-metadata` endpoint. There is no API key,
account, or subscription: each call costs $0.005 USDC, paid over the
x402 protocol on Base. Payment *is* the auth.

What a call does, plainly:

- **Spend.** Each call spends real USDC — $0.005 at the endpoint's
  current price — from the wallet whose key is configured (see below).
  A hard per-call cap (`STALLROW_MAX_PRICE_USDC`, or the tool's
  `max_price_usdc` parameter) defaults to exactly $0.005 and refuses
  any higher price before anything is signed.
- **Key handling.** The payer key is read from the
  `STALLROW_WALLET_PRIVATE_KEY` environment variable only — never a
  tool parameter, never logged, never transmitted. It is used locally,
  by the official x402 SDK's EVM signer, to sign an EIP-3009
  `TransferWithAuthorization`; only the resulting signature leaves the
  machine. With no wallet configured the tool fails closed with an
  explanation and pays nothing.
- **Third-party data flow.** The URL submitted to the tool is sent to
  StallRow, a third-party service hosted on Railway
  (`stall-row-production.up.railway.app`), which fetches the page and
  returns its metadata. The signed payment is settled on Base by the
  service's facilitator. Do not submit URLs whose disclosure to a
  third party is a problem.
- **Pinned recipient.** The 402 challenge names the payment recipient,
  so this client pins it: a challenge whose `payTo` is not StallRow's
  verified address (`0xb33552AD6a8Db13Da464674C40b90A82f80C79D5`,
  read from the service's live challenges and its discovery document)
  is refused before signing, so a tampered or redirected challenge
  cannot send the payment elsewhere. The asset (USDC on Base) and the
  authorization validity window (never more than 300 seconds, however
  long the challenge asks for) are pinned the same way.

Payment mechanics are the official x402 Python SDK's (`x402`
package): it parses the challenge, builds and signs the payment
payload, and encodes the `PAYMENT-SIGNATURE` header. This module adds
the tool's safety policy around it — requirement selection, the price
cap, the pins above — plus the fail-closed rule that a paid request
whose response is lost in transport never authorizes a second payment
for that call; it reports the payment and delivery states separately
(`X402ResponseLostError`). The SDK is imported lazily, at the moment a
payment is actually attempted, so importing this module works without
it.

Disclosure: this tool is a first-party service tool — the contributor
operates the StallRow service it calls. The endpoint is live and
listed in the CDP Bazaar, priced at $0.005/call.
"""

from __future__ import annotations

from decimal import Decimal
import json
import os
from typing import Any

from crewai.tools import BaseTool
from pydantic import BaseModel, Field
import requests


BASE_NETWORK = "eip155:8453"
BASE_USDC_ADDRESS = "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913"
# StallRow's payment recipient, pinned. Read from the service's live
# 402 challenges and its /.well-known/x402 discovery document
# (verified 2026-12-21). A challenge naming any other recipient is
# refused before signing: the endpoint must not get to choose where
# the money goes.
PINNED_PAY_TO = "0xb33552AD6a8Db13Da464674C40b90A82f80C79D5"
USDC_DECIMALS = 6
DEFAULT_MAX_PRICE_USDC = "0.005"
# Client-side ceiling on the EIP-3009 validity window: the endpoint
# chooses maxTimeoutSeconds, but this client never signs an
# authorization that stays settleable for longer than this, however
# long the challenge asks for.
MAX_TIMEOUT_SECONDS = 300
PRIVATE_KEY_ENV_VAR = "STALLROW_WALLET_PRIVATE_KEY"
MAX_PRICE_ENV_VAR = "STALLROW_MAX_PRICE_USDC"
SDK_INSTALL_HINT = (
    "the official 'x402' SDK is required to pay x402 endpoints; "
    "install it with: pip install 'x402[evm,requests]'"
)


class X402Error(Exception):
    """Base class for x402 payment failures."""


class X402NotConfiguredError(X402Error):
    """A payment was required but no payer key is configured."""


class X402PriceCapExceededError(X402Error):
    """The challenged price exceeds the configured per-call cap."""


class X402UnsupportedAssetError(X402Error):
    """The challenged asset is not USDC on Base."""


class X402PaymentError(X402Error):
    """The payment flow failed (bad challenge, rejected payment, ...)."""


class X402RecipientMismatchError(X402PaymentError):
    """The challenge names a payment recipient other than the pinned one."""


class X402ResponseLostError(X402PaymentError):
    """A paid request's response was lost; settlement is unconfirmed."""


def _header_getter(response: requests.Response) -> Any:
    """Case-insensitive header lookup over a response's headers.

    Real `requests` headers are already case-insensitive; the explicit
    fallbacks keep behaviour identical for plain-dict header maps.
    """

    def get(name: str) -> str | None:
        value = response.headers.get(name)
        if value is None:
            value = response.headers.get(name.lower())
        if value is None:
            for key, candidate in response.headers.items():
                if key.lower() == name.lower():
                    return candidate
        return value

    return get


def parse_payment_required(response: requests.Response) -> Any:
    """Parse the x402 v2 challenge from a 402 response, via the SDK.

    The challenge travels base64-encoded in the `payment-required`
    header, decoded with the SDK's `decode_payment_required_header`;
    a v2 challenge carried in the JSON body instead is validated
    against the SDK's `PaymentRequired` schema directly (the SDK's
    HTTP parser covers the header form). Returns an SDK
    `PaymentRequired`. Raises `X402PaymentError` when neither carries
    a usable challenge.
    """
    try:
        from x402.http.utils import decode_payment_required_header
        from x402.schemas import PaymentRequired
    except ImportError:
        raise X402PaymentError(SDK_INSTALL_HINT) from None
    header = _header_getter(response)("PAYMENT-REQUIRED")
    if header:
        try:
            parsed = decode_payment_required_header(header)
            if isinstance(parsed, PaymentRequired):
                return parsed
        except ValueError:
            pass
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict) and body.get("accepts"):
        try:
            return PaymentRequired.model_validate(body)
        except ValueError:
            pass
    raise X402PaymentError("402 response carried no parseable x402 payment challenge")


def select_requirement(payment_required: Any) -> Any:
    """Pick the accepts entry this client can settle (exact EVM on Base)."""
    for entry in payment_required.accepts:
        if entry.scheme == "exact" and entry.network == BASE_NETWORK:
            return entry
    offered = [(a.scheme, a.network) for a in payment_required.accepts]
    raise X402PaymentError(
        f"challenge offers no exact requirement on {BASE_NETWORK}: {offered}"
    )


def validate_requirement(requirement: Any, max_price_units: int) -> int:
    """Enforce the tool's safety policy on one payment requirement.

    Every check runs before anything is signed: the asset must be
    USDC on Base, the amount must fit the per-call cap, the recipient
    must be StallRow's pinned `payTo`, and the validity window the
    endpoint asks for must not exceed `MAX_TIMEOUT_SECONDS` — the
    endpoint alone must not be able to make a signed authorization
    settleable for months or years after the call that produced it,
    or payable to an address of its choosing. Returns the amount in
    USDC base units.
    """
    asset = str(requirement.asset or "")
    if asset.lower() != BASE_USDC_ADDRESS.lower():
        raise X402UnsupportedAssetError(
            f"endpoint requires payment in asset {asset or '<missing>'}, "
            f"but this client only settles USDC on Base ({BASE_USDC_ADDRESS})"
        )
    try:
        amount_units = int(requirement.amount)
    except (TypeError, ValueError) as e:
        raise X402PaymentError(
            f"payment requirement carries no usable amount: {requirement!r}"
        ) from e
    if amount_units > max_price_units:
        raise X402PriceCapExceededError(
            f"endpoint requires ${Decimal(amount_units) / (10**USDC_DECIMALS)} "
            f"USDC, above the per-call cap of "
            f"${Decimal(max_price_units) / (10**USDC_DECIMALS)} USDC "
            f"(raise {MAX_PRICE_ENV_VAR} to allow it)"
        )
    pay_to = str(requirement.pay_to or "")
    if pay_to.lower() != PINNED_PAY_TO.lower():
        raise X402RecipientMismatchError(
            f"endpoint's challenge names payment recipient {pay_to or '<missing>'}, "
            f"but this client only pays StallRow's pinned recipient "
            f"{PINNED_PAY_TO}; refusing to sign"
        )
    timeout = requirement.max_timeout_seconds
    if not isinstance(timeout, int) or timeout <= 0 or timeout > MAX_TIMEOUT_SECONDS:
        raise X402PaymentError(
            f"endpoint requires a payment validity window of {timeout!r} "
            f"seconds, outside the 1-{MAX_TIMEOUT_SECONDS} second window "
            "this client will sign"
        )
    return amount_units


class X402Client:
    """Pays x402 v2 challenges for JSON POST endpoints, under a hard cap.

    Challenge parsing, payload building, EIP-3009 signing, and header
    encoding are the official x402 SDK's; this class owns the tool's
    policy around them (see `validate_requirement`) and the HTTP flow.

    `private_key` is the payer's EVM private key (0x-prefixed). It is
    only ever used to sign EIP-3009 authorizations locally; it is never
    sent anywhere or logged. When it is None, any endpoint that answers
    402 fails closed with `X402NotConfiguredError`.
    """

    def __init__(
        self,
        private_key: str | None = None,
        max_price_usdc: str | Decimal = DEFAULT_MAX_PRICE_USDC,
    ) -> None:
        self._private_key = private_key.strip() if private_key else None
        self.max_price_usdc = Decimal(str(max_price_usdc))

    @classmethod
    def from_env(cls, max_price_usdc: str | Decimal | None = None) -> X402Client:
        """Build a client from the environment.

        Key: `STALLROW_WALLET_PRIVATE_KEY`. Cap: the explicit argument
        wins, then `STALLROW_MAX_PRICE_USDC`, then the $0.005 default.
        """
        key = (os.environ.get(PRIVATE_KEY_ENV_VAR) or "").strip() or None
        cap = max_price_usdc
        if cap is None:
            cap = (os.environ.get(MAX_PRICE_ENV_VAR) or "").strip() or None
        if cap is None:
            cap = DEFAULT_MAX_PRICE_USDC
        return cls(private_key=key, max_price_usdc=cap)

    @property
    def max_price_units(self) -> int:
        """The cap in USDC base units (6 decimals)."""
        return int(self.max_price_usdc * (10**USDC_DECIMALS))

    def post_json(
        self, url: str, payload: dict[str, Any], *, timeout: int = 30
    ) -> dict[str, Any]:
        """POST `payload` as JSON, paying the x402 challenge if asked.

        Returns the endpoint's JSON body on success. Raises X402Error
        subclasses for every payment-side failure; requests exceptions
        propagate for transport failures of the unpaid probe, while a
        transport failure of the paid retry raises
        `X402ResponseLostError` (see `_response_lost_error`).
        """
        response = requests.post(url, json=payload, timeout=timeout)
        if response.status_code == 200:
            return self._json_body(response)
        if response.status_code != 402:
            raise X402PaymentError(
                f"request failed: HTTP {response.status_code}: {response.text[:500]}"
            )

        payment_required = parse_payment_required(response)
        requirement = select_requirement(payment_required)
        # Asset, cap, pinned recipient, and validity window are all
        # enforced before the key is even looked at: a challenge that
        # fails any of them is refused without signing anything.
        amount_units = validate_requirement(requirement, self.max_price_units)
        if not self._private_key:
            raise X402NotConfiguredError(
                f"endpoint requires a payment of "
                f"${Decimal(amount_units) / (10**USDC_DECIMALS)} USDC but no "
                f"payer wallet is configured; set {PRIVATE_KEY_ENV_VAR} to a "
                "funded Base wallet's private key to pay x402 endpoints"
            )

        headers = self._payment_headers(payment_required, requirement)
        try:
            paid = requests.post(
                url,
                json=payload,
                headers=headers,
                timeout=timeout,
            )
        except requests.RequestException as e:
            raise self._response_lost_error(
                url, payload, requirement, timeout, e
            ) from e
        if paid.status_code == 402:
            raise X402PaymentError(
                "payment was not accepted: the endpoint answered 402 again "
                "after the paid retry"
            )
        if paid.status_code != 200:
            raise X402PaymentError(
                f"paid request failed: HTTP {paid.status_code}: {paid.text[:500]}"
            )
        return self._json_body(paid)

    def _payment_headers(
        self, payment_required: Any, requirement: Any
    ) -> dict[str, str]:
        """Build the PAYMENT-SIGNATURE header with the official x402 SDK.

        The SDK client is configured with this client's own policy as
        SDK spend controls (Base-only exact scheme, per-payment cap),
        handed exactly the one pre-validated requirement, and returns
        the signed payload; the SDK's HTTP client encodes it. The
        challenge's extensions (notably the Bazaar discovery
        declaration) ride along in the payload, as facilitator
        catalogues index a resource from the payment payload's bazaar
        extension, not from the seller's 402.
        """
        try:
            from eth_account import Account
            from x402 import SchemeRegistration, x402ClientConfig, x402ClientSync
            from x402.http import x402HTTPClientSync
            from x402.mechanisms.evm.exact import ExactEvmScheme
        except ImportError:
            raise X402PaymentError(SDK_INSTALL_HINT) from None
        key = self._private_key or ""
        if not key.startswith("0x"):
            key = "0x" + key
        try:
            account = Account.from_key(key)
        except (ValueError, TypeError) as e:
            raise X402PaymentError(
                f"{PRIVATE_KEY_ENV_VAR} is not a usable EVM private key"
            ) from e
        config = x402ClientConfig(
            schemes=[
                SchemeRegistration(
                    network=BASE_NETWORK,
                    client=ExactEvmScheme(signer=account),
                )
            ],
            spend_controls={"max_amount_per_payment": f"${self.max_price_usdc}"},
        )
        http_client = x402HTTPClientSync(x402ClientSync.from_config(config))
        selected = payment_required.model_copy(update={"accepts": [requirement]})
        try:
            payload = http_client.create_payment_payload(selected)
        except Exception as e:
            raise X402PaymentError(
                f"the x402 SDK could not create a payment payload: {e}"
            ) from e
        return http_client.encode_payment_signature_header(payload)

    def _response_lost_error(
        self,
        url: str,
        payload: dict[str, Any],
        requirement: Any,
        timeout: int,
        cause: requests.RequestException,
    ) -> X402ResponseLostError:
        """Build the error for a paid request whose response was lost.

        The signed authorization was submitted but no response came
        back, so settlement is unconfirmed and the metadata was not
        delivered. Before reporting, re-read the endpoint's challenge
        with one unpaid probe: if the fresh challenge's terms
        (network, asset, payTo, amount) differ from the ones that were
        paid, the changes are named in the error. Either way the
        client fails closed — it never authorizes a second payment
        for a call whose first payment may still settle.
        """
        changed: list[str] = []
        probe_note = "the fresh challenge could not be re-read"
        probe: requests.Response | None = None
        try:
            probe = requests.post(url, json=payload, timeout=timeout)
        except requests.RequestException:
            probe = None
        if probe is not None and probe.status_code == 402:
            fresh: Any = None
            try:
                fresh = select_requirement(parse_payment_required(probe))
            except X402PaymentError:
                fresh = None
            if fresh is not None:
                probe_note = "the fresh challenge was re-read unpaid"
                fields = (
                    ("network", str(requirement.network), str(fresh.network)),
                    ("asset", str(requirement.asset), str(fresh.asset)),
                    ("payTo", str(requirement.pay_to), str(fresh.pay_to)),
                    ("amount", str(requirement.amount), str(fresh.amount)),
                )
                for field, old, new in fields:
                    same = (
                        old.lower() == new.lower()
                        if field in ("asset", "payTo")
                        else old == new
                    )
                    if not same:
                        changed.append(f"{field} {old} -> {new}")
        elif probe is not None:
            probe_note = (
                f"the recovery probe was answered HTTP {probe.status_code}, "
                "not a fresh 402 challenge"
            )
        message = (
            "the paid request's response was lost in transport "
            f"({cause}); settlement of the submitted payment is "
            "unconfirmed (payment_confirmed: unknown) and the metadata "
            "was not delivered (metadata_delivered: false). "
            f"{probe_note}; no second payment was authorized"
        )
        if changed:
            message += (
                ": the fresh challenge changed the payment terms "
                f"({'; '.join(changed)})"
            )
        return X402ResponseLostError(message)

    @staticmethod
    def _json_body(response: requests.Response) -> dict[str, Any]:
        try:
            body = response.json()
        except ValueError as e:
            raise X402PaymentError(
                f"endpoint returned a non-JSON success body: {response.text[:200]}"
            ) from e
        if not isinstance(body, dict):
            raise X402PaymentError(
                f"endpoint returned an unexpected JSON body: {body!r}"
            )
        return body


class StallRowPageMetadataToolInput(BaseModel):
    """Input schema for StallRowPageMetadataTool."""

    url: str = Field(
        ...,
        description="The URL of the web page to fetch metadata for, "
        "e.g. 'https://www.example.com/article'.",
    )


class StallRowPageMetadataTool(BaseTool):
    """Fetch a page's declared metadata for $0.005, paid over x402.

    One call returns the page's title, description, canonical URL,
    OpenGraph and Twitter card fields, document language, favicon, the
    h1/h2 heading outline, and word count — the page's identity and
    shape, before an agent decides whether the full content is worth
    fetching.

    Spend: there is no API key or account — the StallRow endpoint is
    paid per call over the x402 protocol (USDC on Base), and each call
    spends real USDC ($0.005 at the current price) from the payer
    wallet. A hard per-call cap (`STALLROW_MAX_PRICE_USDC`, default
    $0.005 — exactly the endpoint's price) refuses any higher price
    before anything is signed, and the payment recipient is pinned to
    StallRow's verified address, so a challenge cannot redirect the
    payment elsewhere.

    Key handling: the payer wallet comes from the
    `STALLROW_WALLET_PRIVATE_KEY` environment variable. The key is
    used only to sign the payment authorization locally (via the
    official x402 SDK) — it is never a tool parameter, never logged,
    and never transmitted. With no wallet configured the tool fails
    closed with an explanation instead of paying.

    Third-party data flow: the URL passed to this tool is sent to
    StallRow, a third-party service hosted on Railway, which fetches
    the page and returns its metadata; the payment settles on Base
    through the service's facilitator.
    """

    name: str = "StallRow Page Metadata"
    description: str = (
        "Fetches one web page's declared metadata — title, description, "
        "canonical URL, OpenGraph and Twitter card fields, language, "
        "favicon, h1/h2 heading outline, and word count — as JSON. "
        "Costs $0.005 USDC per call, paid automatically over the x402 "
        "protocol on Base from the wallet in STALLROW_WALLET_PRIVATE_KEY; "
        "a hard per-call price cap (default $0.005) refuses higher prices. "
        "Use it to learn a page's identity and shape before deciding "
        "whether its full content is worth fetching."
    )
    args_schema: type[BaseModel] = StallRowPageMetadataToolInput
    base_url: str = "https://stall-row-production.up.railway.app"
    max_price_usdc: str | None = Field(
        default=None,
        description="Per-call price cap in USDC. Defaults to the "
        "STALLROW_MAX_PRICE_USDC environment variable, then $0.005.",
    )

    def _run(self, url: str, **kwargs: Any) -> str:
        client = X402Client.from_env(max_price_usdc=self.max_price_usdc)
        try:
            result = client.post_json(f"{self.base_url}/v1/page-metadata", {"url": url})
        except X402Error as e:
            return f"Error fetching page metadata: {e!s}"
        except requests.RequestException as e:
            return f"Error fetching page metadata: {e!s}"
        return json.dumps(result)
