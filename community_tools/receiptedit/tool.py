"""CrewAI tools for ReceiptEdit, the free receipt maker and invoice generator.

https://receiptedit.com/receipt-maker

- ReceiptEditSalesTaxTool: US sales tax by ZIP code or state. No key needed.
- ReceiptEditVATRateTool: VAT, GST and sales tax rates by country. No key needed.
- ReceiptEditCreateReceiptTool and ReceiptEditCreateInvoiceTool: make a PDF or
  PNG and return a download link that works for 24 hours. They need a free key
  from https://receiptedit.com/account/developer in RECEIPTEDIT_API_KEY.

Uses the official `receiptedit` client (https://pypi.org/project/receiptedit/),
which retries busy answers and reuses one Idempotency-Key per document.
"""

from __future__ import annotations

import json
import os
import re
import urllib.parse
from typing import Any, Literal

from crewai.tools import BaseTool, EnvVar
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from receiptedit import DocumentLink, ReceiptEdit, ReceiptEditError

DEFAULT_BASE_URL = "https://receiptedit.com"
KEY_URL = "https://receiptedit.com/account/developer"
_COUNTRY_RE = re.compile(r"^[A-Za-z]{2}$")

Language = Literal["en", "es", "fr", "de", "pt", "it", "nl", "hi", "ar", "zh", "ja"]


def _clean(value: Any) -> Any:
    """Drop None values from nested dicts and lists."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def _plain(value: Any) -> Any:
    """Turn pydantic models (parties, items) into plain JSON data."""
    if isinstance(value, BaseModel):
        return value.model_dump()
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value


def _error_text(error: ReceiptEditError) -> str:
    text = f"Error: ReceiptEdit API {error.code}: {error.message}"
    if error.field:
        text += f" (field: {error.field})"
    if error.details:
        rules = "; ".join(str(item.get("message") or item) for item in error.details[:5])
        text += f" Rules: {rules}"
    if error.status in (401, 403) or error.code in ("KEY_REQUIRED", "INVALID_KEY"):
        text += f" Get a free API key at {KEY_URL} and set RECEIPTEDIT_API_KEY."
    return text


def _json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False)


class _ReceiptEditTool(BaseTool):
    """Shared settings: API key, base URL and an optional ready-made client."""

    api_key: SecretStr | None = Field(
        default=None,
        exclude=True,
        repr=False,
        description="ReceiptEdit API key. If not set, RECEIPTEDIT_API_KEY is used.",
    )
    base_url: str = Field(
        default_factory=lambda: os.environ.get("RECEIPTEDIT_BASE_URL") or DEFAULT_BASE_URL,
        description="API host. Defaults to https://receiptedit.com.",
    )
    timeout: float = Field(default=60.0, description="Seconds to wait for each attempt.")
    client: Any = Field(
        default=None,
        exclude=True,
        repr=False,
        description="Optional receiptedit.ReceiptEdit instance to use.",
    )

    def _key(self) -> str:
        if self.api_key is not None:
            return self.api_key.get_secret_value()
        return os.environ.get("RECEIPTEDIT_API_KEY", "")

    def _client(self) -> ReceiptEdit:
        if isinstance(self.client, ReceiptEdit):
            return self.client
        return ReceiptEdit(api_key=self._key(), base_url=self.base_url, timeout=self.timeout)


class ReceiptEditSalesTaxInput(BaseModel):
    """Give a ZIP code or a state."""

    zip_code: str | None = Field(
        default=None,
        description='US ZIP code, 5 digits or ZIP+4, for example "98101".',
    )
    state: str | None = Field(
        default=None,
        description='US state name, slug or two-letter code, for example "Texas" or "CA". '
        "Used when no ZIP code is given.",
    )


class ReceiptEditSalesTaxTool(_ReceiptEditTool):
    """US sales tax rate by ZIP code or state. No API key needed."""

    name: str = "receiptedit_sales_tax"
    description: str = (
        "Look up the current US sales tax rate. Give zip_code for the combined state "
        "and local rate at a ZIP code (with county, city and district parts and how "
        "exact the answer is), or state for the statewide base rate and the average "
        "combined rate. Use it before making a US receipt or invoice, or when someone "
        "asks what sales tax applies in a place. Returns JSON."
    )
    args_schema: type[BaseModel] = ReceiptEditSalesTaxInput

    def _run(self, zip_code: str | None = None, state: str | None = None, **_: Any) -> str:
        client = self._client()
        try:
            if zip_code and zip_code.strip():
                return _json(client.sales_tax.zip(zip_code.strip()))
            if state and state.strip():
                return _json(client.sales_tax.get(state.strip()))
        except ReceiptEditError as error:
            return _error_text(error)
        return 'Error: give zip_code (for example "98101") or state (for example "Texas").'


class ReceiptEditVATRateInput(BaseModel):
    """Country, and optionally a province or state."""

    country: str = Field(
        description='Two-letter country code, for example "DE", "GB", "IN" or "CA".',
    )
    region: str | None = Field(
        default=None,
        description='Optional province or state where rates differ, for example "QC" for Quebec.',
    )


class ReceiptEditVATRateTool(_ReceiptEditTool):
    """VAT, GST or sales tax rates for a country and region. No API key needed."""

    name: str = "receiptedit_vat_rate"
    description: str = (
        "Look up the VAT, GST or sales tax rates of a country: standard, reduced and "
        "zero rates with what they apply to, the tax number label and format, and "
        "coming changes. Give a two-letter country code, plus region for a province or "
        "state where the rate differs (for example CA and QC). Returns JSON."
    )
    args_schema: type[BaseModel] = ReceiptEditVATRateInput

    def _run(self, country: str, region: str | None = None, **_: Any) -> str:
        code = (country or "").strip()
        if not _COUNTRY_RE.match(code):
            return 'Error: country must be a two-letter code, for example "DE", "GB" or "CA".'
        path = f"/api/v1/tax-rates/{urllib.parse.quote(code.upper(), safe='')}"
        if region and region.strip():
            path += "/" + urllib.parse.quote(region.strip(), safe="")
        try:
            # receiptedit 1.0.0 has no method for /tax-rates yet; this uses the
            # client's request helper so retries and errors work the same way.
            return _json(self._client()._json("GET", path))
        except ReceiptEditError as error:
            return _error_text(error)


class ReceiptEditParty(BaseModel):
    """A seller or buyer printed on the document."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Business or person name.")
    address: str | None = Field(default=None, description="Postal address, lines separated by \\n.")
    email: str | None = Field(default=None, description="Email address.")
    phone: str | None = Field(default=None, description="Phone number.")
    website: str | None = Field(default=None, description="Website.")
    tax_id: str | None = Field(default=None, description="VAT, GST, EIN or other tax number.")


class ReceiptEditItem(BaseModel):
    """One line on the document."""

    model_config = ConfigDict(extra="forbid")

    description: str = Field(description="What was sold.")
    quantity: float = Field(default=1, description="Quantity. Default 1.")
    unit_price: float = Field(description="Price of one unit.")
    tax_rate: float | None = Field(
        default=None,
        description="This line's own tax rate in percent, when lines have different rates.",
    )


class _DocumentInput(BaseModel):
    seller: ReceiptEditParty = Field(description="Your business, printed at the top.")
    items: list[ReceiptEditItem] = Field(description="Lines on the document. At least one.")
    number: str | None = Field(default=None, description="Document number.")
    date: str | None = Field(default=None, description="Date as YYYY-MM-DD. Defaults to today.")
    currency: str | None = Field(default=None, description="ISO 4217 code such as USD or EUR.")
    tax_rate: float | None = Field(default=None, description="One tax for the document, percent.")
    tax_label: str | None = Field(default=None, description='Tax line name, for example "VAT".')
    prices_include_tax: bool | None = Field(
        default=None,
        description="true when unit prices already include tax.",
    )
    notes: str | None = Field(default=None, description="Note printed at the bottom.")
    language: Language | None = Field(default=None, description="Label language. Default en.")
    format: Literal["pdf", "png"] | None = Field(default=None, description="Default pdf.")
    extra_fields: dict[str, Any] | None = Field(
        default=None,
        description="Any other field from https://receiptedit.com/api/v1/openapi.json.",
    )


class ReceiptEditCreateReceiptInput(_DocumentInput):
    """Receipt fields."""

    document_type: Literal["receipt", "donation_receipt", "rent_receipt"] | None = None
    layout: Literal["thermal", "simple"] | None = Field(
        default=None,
        description="thermal looks like a till slip; simple is a full page.",
    )
    buyer: ReceiptEditParty | None = Field(default=None, description="Optional customer.")
    time: str | None = Field(default=None, description="Time printed, for example 14:35.")
    payment_method: str | None = Field(
        default=None,
        description='How the customer paid, for example "Card" or "Cash".',
    )
    tip: float | None = Field(default=None, description="Tip amount.")


class ReceiptEditCreateInvoiceInput(_DocumentInput):
    """Invoice fields."""

    document_type: (
        Literal[
            "invoice",
            "quote",
            "estimate",
            "proforma",
            "credit_note",
            "purchase_order",
            "packing_slip",
        ]
        | None
    ) = Field(default=None, description="Kind of document. Default invoice.")
    layout: Literal["classic", "modern"] | None = None
    buyer: ReceiptEditParty | None = Field(default=None, description="The customer billed.")
    due_date: str | None = Field(default=None, description="Due date as YYYY-MM-DD.")
    terms: str | None = Field(default=None, description="Terms printed on the invoice.")


def _summary(link: DocumentLink) -> dict[str, Any]:
    result: dict[str, Any] = {
        "download_url": link.download_url,
        "expires_at": link.expires_at,
        "link_valid_for": "24 hours",
        "file_name": link.file_name,
        "format": link.format,
        "document_id": link.document_id,
        "total": link.total,
        "totals": link.totals,
        "documents_left_this_month": link.remaining,
    }
    return {k: v for k, v in result.items() if v not in (None, "")}


class _CreateDocumentTool(_ReceiptEditTool):
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="RECEIPTEDIT_API_KEY",
                description=f"Free ReceiptEdit API key from {KEY_URL}",
                required=True,
            ),
        ],
    )

    def _create(self, kind: Literal["receipt", "invoice"], arguments: dict[str, Any]) -> str:
        client = self._client()
        if not client.api_key:
            return (
                f"Error: making a {kind} needs a free ReceiptEdit API key. "
                f"Get one at {KEY_URL} and set RECEIPTEDIT_API_KEY."
            )
        data = _clean(_plain(arguments))
        extra = data.pop("extra_fields", None) or {}
        body = {**extra, **data}
        body.pop("output", None)
        try:
            if kind == "receipt":
                link = client.receipts.create_link(body)  # type: ignore[arg-type]
            else:
                link = client.invoices.create_link(body)  # type: ignore[arg-type]
        except ReceiptEditError as error:
            return _error_text(error)
        return _json(_summary(link))


class ReceiptEditCreateReceiptTool(_CreateDocumentTool):
    """Make a receipt and return a download link (24 hours). Needs RECEIPTEDIT_API_KEY."""

    name: str = "receiptedit_create_receipt"
    description: str = (
        "Make a receipt as a PDF or PNG file and return JSON with a download_url that "
        "works for 24 hours. Give the seller and the items with prices, and optionally "
        "tax rate, currency, payment method, tip, date and time. Totals and tax are "
        "worked out for you."
    )
    args_schema: type[BaseModel] = ReceiptEditCreateReceiptInput

    def _run(self, **kwargs: Any) -> str:
        return self._create("receipt", kwargs)


class ReceiptEditCreateInvoiceTool(_CreateDocumentTool):
    """Make an invoice, quote or estimate and return a download link (24 hours)."""

    name: str = "receiptedit_create_invoice"
    description: str = (
        "Make an invoice (or a quote, estimate, proforma invoice, credit note, purchase "
        "order or packing slip) as a PDF or PNG file and return JSON with a download_url "
        "that works for 24 hours. Give the seller, the buyer and the items with prices, "
        "and optionally number, dates, tax rate, currency and notes."
    )
    args_schema: type[BaseModel] = ReceiptEditCreateInvoiceInput

    def _run(self, **kwargs: Any) -> str:
        return self._create("invoice", kwargs)


__all__ = [
    "ReceiptEditCreateInvoiceTool",
    "ReceiptEditCreateReceiptTool",
    "ReceiptEditSalesTaxTool",
    "ReceiptEditVATRateTool",
]
