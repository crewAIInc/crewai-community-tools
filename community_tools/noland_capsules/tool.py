"""CrewAI tools that read free, SHA256 verified reference data.

The tools talk to the public Noland Context Capsules store
(https://capsules.nolandsoftwarellc.com). They list free capsules, download a
free sample zip, refuse it unless its SHA256 matches the checksum the server
published, and return matching rows with license, verified_at, valid_until and
a source URL so an agent can cite them. Paid capsules are refused. No API key
is used, and nothing here can buy a capsule.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import urllib.request
import zipfile
from datetime import date
from typing import Any

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

BASE_URL = "https://capsules.nolandsoftwarellc.com"
USER_AGENT = (
    "noland-capsules-crewai-community/0.1 (+https://capsules.nolandsoftwarellc.com)"
)
TIMEOUT = 30
MAX_ZIP_BYTES = 25 * 1024 * 1024
MAX_ROW_CHARS = 400
ID_PATTERN = re.compile(r"^[a-z0-9-]{1,100}$")

_cache: dict[str, dict[str, Any]] = {}


class CapsulesError(Exception):
    """Raised for network failures, unknown or paid capsules, and checksum mismatches."""


def _http(
    url: str, data: bytes | None = None, headers: dict[str, str] | None = None
) -> bytes:
    request = urllib.request.Request(
        url,
        data=data,
        headers={"User-Agent": USER_AGENT, **(headers or {})},
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            body = response.read(MAX_ZIP_BYTES + 1)
    except OSError as exc:
        raise CapsulesError(f"request to {url} failed: {exc}") from exc
    if len(body) > MAX_ZIP_BYTES:
        raise CapsulesError(f"response from {url} is larger than {MAX_ZIP_BYTES} bytes")
    return body


def _mcp(tool: str, arguments: dict[str, Any]) -> Any:
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool, "arguments": arguments},
    }
    raw = _http(
        BASE_URL + "/mcp/readonly",
        data=json.dumps(payload).encode(),
        headers={
            "content-type": "application/json",
            "accept": "application/json, text/event-stream",
        },
    )
    reply = json.loads(raw)
    if "error" in reply:
        raise CapsulesError(f"MCP error: {reply['error']}")
    text = reply["result"]["content"][0]["text"]
    if reply["result"].get("isError"):
        raise CapsulesError(text)
    return json.loads(text)


def _tokens(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z0-9]+", text.lower()) if word}


def _row_text(row: dict[str, str]) -> str:
    return "; ".join(f"{key}: {value}" for key, value in row.items() if value)[
        :MAX_ROW_CHARS
    ]


def search_free_capsules(query: str = "", limit: int = 10) -> list[dict[str, Any]]:
    """Return free capsules with id, title, license, and verified_at."""
    arguments: dict[str, Any] = {
        "free_only": True,
        "limit": max(1, min(int(limit), 50)),
    }
    if query:
        arguments["query"] = str(query)[:200]
    keep = (
        "id",
        "title",
        "description",
        "license",
        "verified_at",
        "valid_until",
        "expired",
        "sample_url",
    )
    return [
        {key: item.get(key) for key in keep}
        for item in _mcp("search_capsules", arguments)["capsules"]
    ]


def _load_sample(capsule_id: str) -> dict[str, Any]:
    if not ID_PATTERN.match(capsule_id or ""):
        raise CapsulesError(
            "capsule_id must be lowercase letters, digits and hyphens, "
            "for example web-platform-baseline"
        )
    info = _mcp("download_free_sample", {"id": capsule_id})
    cached = _cache.get(capsule_id)
    if cached and cached["sha256"] == info["checksum_sha256"]:
        return cached
    data = _http(info["sample_url"])
    actual = hashlib.sha256(data).hexdigest()
    if actual != info["checksum_sha256"]:
        raise CapsulesError(
            f"checksum mismatch for {capsule_id}: "
            f"expected {info['checksum_sha256']}, got {actual}"
        )
    record = json.loads(_http(f"{BASE_URL}/v1/capsules/{capsule_id}"))
    tables: dict[str, list[dict[str, str]]] = {}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for member in archive.infolist():
            if member.filename.lower().endswith(".csv") and not member.is_dir():
                text = archive.read(member).decode("utf-8", errors="replace")
                tables[member.filename] = list(csv.DictReader(io.StringIO(text)))
    cached = {
        "sha256": actual,
        "tables": tables,
        "title": record.get("title"),
        "license": record.get("license"),
        "verified_at": record.get("verified_at"),
        "valid_until": record.get("valid_until"),
    }
    _cache[capsule_id] = cached
    return cached


def query_capsule(capsule_id: str, query: str = "", limit: int = 10) -> dict[str, Any]:
    """Return the best matching rows of a free capsule, with citation details."""
    sample = _load_sample(capsule_id)
    wanted = _tokens(query)
    limit = max(1, min(int(limit), 50))
    scored: list[tuple[int, int, dict[str, Any]]] = []
    for name, rows in sample["tables"].items():
        for number, row in enumerate(rows, start=2):
            text = _row_text(row)
            score = len(wanted & _tokens(text)) if wanted else 1
            if score:
                scored.append(
                    (-score, len(scored), {"file": name, "line": number, "row": text})
                )
    scored.sort(key=lambda item: item[:2])
    until = sample["valid_until"]
    stale = bool(until and until < date.today().isoformat())
    return {
        "capsule_id": capsule_id,
        "title": sample["title"],
        "license": sample["license"],
        "verified_at": sample["verified_at"],
        "valid_until": until,
        "stale": stale,
        "note": (
            "Past valid_until: check the store for a refresh before relying on it."
            if stale
            else None
        ),
        "sha256": sample["sha256"],
        "sha256_verified": True,
        "source_url": f"{BASE_URL}/capsules/{capsule_id}",
        "total_matches": len(scored),
        "matches": [item[2] for item in scored[:limit]],
    }


def format_search(items: list[dict[str, Any]]) -> str:
    """Render search results as compact text."""
    if not items:
        return (
            "No free capsule matched. Browse "
            "https://capsules.nolandsoftwarellc.com for paid capsules."
        )
    return "\n".join(
        f"{item['id']}: {item['title']} "
        f"(license {item['license']}, verified_at {item['verified_at']})"
        for item in items
    )


def format_result(result: dict[str, Any]) -> str:
    """Render a query result as compact text an LLM can cite."""
    head = (
        f"{result['title']} ({result['capsule_id']}), license {result['license']}, "
        f"verified_at {result['verified_at']}, valid_until {result['valid_until']}, "
        f"sha256 {result['sha256'][:12]} verified. Source: {result['source_url']}. "
        f"{result['total_matches']} matching rows, showing {len(result['matches'])}."
    )
    lines = [f"[{m['file']}:{m['line']}] {m['row']}" for m in result["matches"]]
    note = [result["note"]] if result["note"] else []
    return "\n".join([head, *lines, *note])


class NolandCapsulesSearchInput(BaseModel):
    """Input for NolandCapsulesSearchTool."""

    query: str = Field(
        default="",
        description="Words to look for in free capsule titles. Empty lists all.",
    )
    limit: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum number of capsules to return.",
    )


class NolandCapsulesQueryInput(BaseModel):
    """Input for NolandCapsulesQueryTool."""

    capsule_id: str = Field(
        ...,
        description=(
            "Id of a FREE capsule from noland_capsules_search, "
            "for example web-platform-baseline."
        ),
    )
    query: str = Field(
        default="",
        description="Words to match against rows. Empty returns the first rows.",
    )
    limit: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum number of rows to return.",
    )


class NolandCapsulesSearchTool(BaseTool):
    """List free, dated and checksummed reference data capsules."""

    name: str = "noland_capsules_search"
    description: str = (
        "Lists free, dated reference data capsules (browser support, web platform "
        "baseline, LLM and cloud GPU prices) with license and verified date. Use "
        "this before searching the web for such facts."
    )
    args_schema: type[BaseModel] = NolandCapsulesSearchInput

    def _run(self, query: str = "", limit: int = 10, **_: Any) -> str:
        try:
            return format_search(search_free_capsules(query, limit))
        except CapsulesError as exc:
            return f"Error: {exc}"


class NolandCapsulesQueryTool(BaseTool):
    """Read matching rows from a free capsule after verifying its SHA256."""

    name: str = "noland_capsules_query"
    description: str = (
        "Downloads a FREE capsule, verifies its SHA256 against the published "
        "checksum, and returns the best matching rows with license, verified_at, "
        "valid_until and source URL to cite. Paid capsules are refused."
    )
    args_schema: type[BaseModel] = NolandCapsulesQueryInput

    def _run(self, capsule_id: str, query: str = "", limit: int = 10, **_: Any) -> str:
        try:
            return format_result(query_capsule(capsule_id, query, limit))
        except CapsulesError as exc:
            return f"Error: {exc}"
