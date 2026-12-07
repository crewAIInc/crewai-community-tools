"""qstate tools for CrewAI agents: post-quantum notary receipts and swap quotes.

Copy this folder into your project and install `requirements.txt`.

- QstateNotarizeTool signs a hash with the qstate notary (https://qstate.tensorust.com):
  a receipt signed with ML-DSA-87 (FIPS 204) and SLH-DSA-SHAKE-256f (FIPS 205) over the
  hash, the notary's UTC time and your context. It costs 0.01 USDC on Base per receipt,
  paid over x402 from the wallet in QSTATE_WALLET_PRIVATE_KEY. Text is hashed locally;
  only the hash is sent.
- QstateVerifyReceiptTool checks a receipt. Free.
- QstateSwapQuoteTool returns a swap quote and an unsigned transaction for the taker's own
  wallet. Free to call; the quote includes Tensorust's 0.85% integrator fee.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

import requests
from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, Field

API_BASE = "https://qstate.tensorust.com"
NOTARIZE_URL = f"{API_BASE}/api/notarize"
VERIFY_URL = f"{API_BASE}/api/verify"
SWAP_QUOTE_URL = f"{API_BASE}/api/swap/quote"
WALLET_ENV = "QSTATE_WALLET_PRIVATE_KEY"
TIMEOUT = 60
USER_AGENT = "crewai-qstate"

BASE_NETWORK = "eip155:8453"
BASE_USDC = "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913"
HARD_MAX_USDC = Decimal("1.00")

HASH_HEX_LENGTH = {
    "sha256": 64,
    "sha3-256": 64,
    "blake2s-256": 64,
    "blake3": 64,
    "sha512-256": 64,
    "sha384": 96,
    "sha3-384": 96,
    "sha512": 128,
    "sha3-512": 128,
    "blake2b-512": 128,
}
HashAlg = Literal[
    "sha256",
    "sha3-256",
    "blake2s-256",
    "blake3",
    "sha512-256",
    "sha384",
    "sha3-384",
    "sha512",
    "sha3-512",
    "blake2b-512",
]
Chain = Literal["ethereum", "base", "arbitrum", "optimism", "polygon", "bsc", "avalanche", "linea", "bitcoin", "solana"]
Source = Literal["best", "0x", "kyberswap", "velora", "cow", "jupiter", "relay", "lifi", "debridge", "thorchain"]

_KEY_RE = re.compile(r"^(0x)?[0-9a-fA-F]{64}$")
_HEX_RE = re.compile(r"^[0-9a-f]+$")


class QstateError(Exception):
    """A qstate request failed. The message never contains the wallet key."""


def _post(url: str, body: dict[str, Any], headers: dict[str, str] | None = None) -> requests.Response:
    try:
        return requests.post(
            url,
            json=body,
            headers={"Accept": "application/json", "User-Agent": USER_AGENT, **(headers or {})},
            timeout=TIMEOUT,
            allow_redirects=False,
        )
    except requests.RequestException as error:
        raise QstateError(f"Could not reach qstate.tensorust.com ({type(error).__name__}).") from None


def _json(response: requests.Response) -> dict[str, Any]:
    try:
        data = response.json()
    except ValueError:
        raise QstateError(f"qstate error {response.status_code}: the answer is not JSON.") from None
    if not isinstance(data, dict):
        raise QstateError("qstate sent an unexpected answer.")
    if response.status_code >= 400 and "valid" not in data:
        raise QstateError(f"qstate error {response.status_code}: {str(data.get('error') or 'request failed')[:300]}")
    return data


def _terms(response: requests.Response) -> dict[str, Any]:
    """The x402 terms of a 402 answer (PAYMENT-REQUIRED header, else the JSON body)."""
    header = response.headers.get("PAYMENT-REQUIRED")
    if header:
        try:
            return json.loads(base64.b64decode(header))
        except ValueError:
            pass
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def _base_usdc_price(terms: dict[str, Any]) -> Decimal | None:
    for option in terms.get("accepts") or []:
        if (
            isinstance(option, dict)
            and option.get("scheme") == "exact"
            and option.get("network") == BASE_NETWORK
            and str(option.get("asset", "")).lower() == BASE_USDC.lower()
        ):
            try:
                return Decimal(str(option["amount"])) / Decimal(10**6)
            except (KeyError, InvalidOperation):
                return None
    return None


def _only_base_usdc(version: int, requirements: list) -> list:
    """x402 policy: keep only the exact scheme in USDC on Base."""
    return [
        r
        for r in requirements
        if getattr(r, "scheme", None) == "exact"
        and getattr(r, "network", None) == BASE_NETWORK
        and str(getattr(r, "asset", "") or "").lower() == BASE_USDC.lower()
    ]


def _payment_headers(private_key: str, cap: Decimal, response: requests.Response, url: str) -> dict[str, str]:
    """Sign the x402 payment for a 402 answer, within the cap."""
    try:
        from eth_account import Account
        from x402 import x402ClientSync
        from x402.http import x402HTTPClientSync
        from x402.mechanisms.evm.exact import register_exact_evm_client
    except ImportError:
        raise QstateError("Paid calls need the x402 SDK: pip install 'x402[evm]'.") from None
    client = x402ClientSync()
    register_exact_evm_client(client, Account.from_key(private_key), networks=BASE_NETWORK)
    client.set_spend_controls({"max_amount_per_payment": f"${cap}"})
    client.register_policy(_only_base_usdc)
    try:
        headers, _ = x402HTTPClientSync(client).handle_402_response(dict(response.headers), response.content, url)
    except Exception as error:  # noqa: BLE001  (the SDK raises several unrelated error types)
        raise QstateError(f"Could not sign a payment for these terms ({type(error).__name__}).") from None
    return headers


class QstateNotarizeInput(BaseModel):
    text: str | None = Field(
        default=None,
        description="Text to notarize. It is hashed locally with SHA-256; only the hash is sent. Give text or hash.",
    )
    hash: str | None = Field(
        default=None, description="Hex digest of the data instead of text (64 hex characters for sha256)."
    )
    hash_alg: HashAlg = Field(default="sha256", description="Algorithm of the hash. Text is always hashed with sha256.")
    context: str | None = Field(
        default=None,
        max_length=256,
        description="Optional one-line label signed with the hash, e.g. a file name, invoice number or commit id.",
    )


class QstateNotarizeTool(BaseTool):
    name: str = "qstate_notarize"
    description: str = (
        "Timestamp and sign text or a hash so anyone can later prove the data existed unchanged at that time. "
        "Returns a qstate notary receipt signed with ML-DSA-87 (FIPS 204) and SLH-DSA (FIPS 205); keep it exactly "
        "as returned. Costs 0.01 USDC on Base per receipt, paid automatically from the configured wallet."
    )
    args_schema: type[BaseModel] = QstateNotarizeInput
    max_payment_usdc: Decimal = Field(
        default=Decimal("0.10"), gt=0, le=HARD_MAX_USDC, description="Refuse any call priced above this, in USDC."
    )
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name=WALLET_ENV,
                description="Private key of a Base wallet holding a few dollars of USDC; pays 0.01 USDC per receipt",
                required=True,
            )
        ]
    )
    package_dependencies: list[str] = Field(default_factory=lambda: ["x402"])

    def _run(
        self,
        text: str | None = None,
        hash: str | None = None,
        hash_alg: str = "sha256",
        context: str | None = None,
    ) -> str:
        try:
            return json.dumps(self._notarize(text, hash, hash_alg, context), indent=2)
        except QstateError as error:
            return str(error)

    def _notarize(self, text: str | None, digest: str | None, hash_alg: str, context: str | None) -> dict[str, Any]:
        if bool(text) == bool(digest):
            raise QstateError("Give either text or a hex hash, not both.")
        if hash_alg not in HASH_HEX_LENGTH:
            raise QstateError(f"hash_alg must be one of: {', '.join(HASH_HEX_LENGTH)}.")
        if text:
            if hash_alg != "sha256":
                raise QstateError("Text is hashed with sha256; use hash_alg sha256 or send a hash.")
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        else:
            digest = digest.strip().lower().removeprefix("0x")
            if not _HEX_RE.match(digest) or len(digest) != HASH_HEX_LENGTH[hash_alg]:
                raise QstateError(f"A {hash_alg} hash is {HASH_HEX_LENGTH[hash_alg]} hex characters.")
        body: dict[str, Any] = {"hash": digest, "hash_alg": hash_alg}
        if context:
            if "\n" in context or "\r" in context:
                raise QstateError("context must be a single line.")
            body["context"] = context

        first = _post(NOTARIZE_URL, body)
        if first.status_code != 402:
            return _json(first)
        price = _base_usdc_price(_terms(first))
        if price is None:
            raise QstateError("The notary did not offer payment in USDC on Base, so nothing was paid.")
        if price > self.max_payment_usdc:
            raise QstateError(f"This call costs {price} USDC, above max_payment_usdc ({self.max_payment_usdc}).")
        key = os.environ.get(WALLET_ENV, "").strip()
        if not key:
            raise QstateError(f"This call costs {price} USDC on Base over x402. Set {WALLET_ENV} to pay for it.")
        if not _KEY_RE.match(key):
            raise QstateError(f"{WALLET_ENV} must be a 32-byte private key in hex.")
        second = _post(NOTARIZE_URL, body, _payment_headers(key, self.max_payment_usdc, first, NOTARIZE_URL))
        if second.status_code == 402:
            reason = _terms(second).get("error") or "payment not accepted"
            raise QstateError(f"Payment of {price} USDC was not accepted: {str(reason)[:300]}")
        return _json(second)


class QstateVerifyReceiptInput(BaseModel):
    receipt: dict[str, Any] = Field(..., description="The qstate notary receipt JSON exactly as issued.")
    item: dict[str, Any] | None = Field(
        default=None, description="Batch receipts only: the item {hash, index, audit_path} to check against the root."
    )


class QstateVerifyReceiptTool(BaseTool):
    name: str = "qstate_verify_receipt"
    description: str = (
        "Check a qstate notary receipt. Reports whether the ML-DSA-87 and SLH-DSA signatures both verify and the "
        "signed fields match (and, for a batch item, its Merkle inclusion proof). Free."
    )
    args_schema: type[BaseModel] = QstateVerifyReceiptInput

    def _run(self, receipt: dict[str, Any], item: dict[str, Any] | None = None) -> str:
        body: dict[str, Any] = {"receipt": receipt}
        if item:
            body["item"] = item
        try:
            return json.dumps(_json(_post(VERIFY_URL, body)), indent=2)
        except QstateError as error:
            return str(error)


class QstateSwapQuoteInput(BaseModel):
    chain: Chain = Field(..., description="Chain the taker sells on.")
    sell_token: str = Field(..., description='Token to sell: address (EVM 0x..., Solana mint) or "native".')
    buy_token: str = Field(..., description='Token to receive: address or "native" (on dest_chain if set).')
    sell_amount: str = Field(
        ..., pattern=r"^[0-9]{1,78}$", description="Integer amount in the sell token's base units (1000000 = 1 USDC)."
    )
    taker: str = Field(..., description="Wallet address that will sign and pay; the transaction is built for it.")
    dest_chain: Chain | None = Field(default=None, description="Destination chain for a cross-chain swap.")
    recipient: str | None = Field(default=None, description="Receiving address if different from the taker.")
    slippage_bps: int | None = Field(default=None, ge=1, le=1000, description="Allowed slippage, default 50 (0.5%).")
    source: Source = Field(default="best", description="best compares sources and builds the best net output.")


class QstateSwapQuoteTool(BaseTool):
    name: str = "qstate_swap_quote"
    description: str = (
        "Get a best-price token swap quote and an unsigned transaction for the taker's own wallet to sign, on EVM "
        "chains, Solana or cross-chain (incl. BTC), comparing 0x, KyberSwap, Velora, CoW, Jupiter, Relay, LI.FI, "
        "deBridge and THORChain. The quote includes Tensorust's 0.85% integrator fee, already deducted and itemised "
        "(fee.amount, fee.recipient). Never moves funds."
    )
    args_schema: type[BaseModel] = QstateSwapQuoteInput

    def _run(self, **kwargs: Any) -> str:
        body = {k: v for k, v in kwargs.items() if v is not None and not (k == "source" and v == "best")}
        try:
            return json.dumps(_json(_post(SWAP_QUOTE_URL, body)), indent=2)
        except QstateError as error:
            return str(error)
