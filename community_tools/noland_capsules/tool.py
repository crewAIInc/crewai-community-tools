"""CrewAI tools that read free reference data from Noland Context Capsules.

The tools talk to the public store (https://capsules.nolandsoftwarellc.com).
They list free capsules and download a free sample zip. The download SHA256 is
compared to the checksum the same server published, which catches transport
corruption. That comparison is not an independent cryptographic verification.
Matching rows are returned with license, verified_at, valid_until and a source
URL so an agent can cite them. Paid capsules are refused. No API key is used,
and nothing here can buy a capsule.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import struct
import urllib.request
import zipfile
import zlib
from datetime import date
from typing import Any
from urllib.parse import urljoin, urlparse

from crewai.tools import BaseTool
from pydantic import BaseModel, Field

BASE_URL = "https://capsules.nolandsoftwarellc.com"
USER_AGENT = (
    "noland-capsules-crewai-community/0.1 (+https://capsules.nolandsoftwarellc.com)"
)
TIMEOUT = 30
MAX_ZIP_BYTES = 25 * 1024 * 1024
# Cap declared and actual uncompressed bytes so a zip bomb cannot expand
# without bound. Header file_size is checked, then the inflated stream is
# counted in chunks because that header can be spoofed.
MAX_UNZIPPED_BYTES = 50 * 1024 * 1024
MAX_ROW_CHARS = 400
_READ_CHUNK = 64 * 1024
ID_PATTERN = re.compile(r"^[a-z0-9-]{1,100}$")

_cache: dict[str, dict[str, Any]] = {}


class CapsulesError(Exception):
    """Raised for network failures, unknown or paid capsules, and bad samples."""


def _capsule_host() -> str:
    host = urlparse(BASE_URL).hostname
    if not host:
        raise CapsulesError(f"configured base URL has no host: {BASE_URL}")
    return host.lower()


def _require_capsule_https(url: str, purpose: str) -> None:
    """Refuse any URL that is not https on the configured capsule host."""
    parsed = urlparse(url) if isinstance(url, str) else None
    expected = _capsule_host()
    host = parsed.hostname if parsed is not None else None
    if (
        parsed is None
        or parsed.scheme.lower() != "https"
        or host is None
        or host.lower() != expected
    ):
        raise CapsulesError(f"{purpose} must be https on {expected}, refused {url!r}")


class _CapsuleRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only when it stays on https and the capsule host.

    file://, http://, and any other host are refused. urllib would otherwise
    follow http redirects and its default handler accepts ftp.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _require_capsule_https(newurl, purpose="redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)

    def http_error_302(self, req, fp, code, msg, headers):
        if "location" in headers:
            location = headers["location"]
        elif "uri" in headers:
            location = headers["uri"]
        else:
            location = None
        if location is not None:
            _require_capsule_https(urljoin(req.full_url, location), purpose="redirect")
        return super().http_error_302(req, fp, code, msg, headers)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def _opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(_CapsuleRedirectHandler)


def _http(
    url: str,
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    *,
    expect_json: bool = False,
) -> bytes:
    _require_capsule_https(url, purpose="request URL")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"User-Agent": USER_AGENT, **(headers or {})},
    )
    try:
        with _opener().open(request, timeout=TIMEOUT) as response:
            content_type = response.headers.get("Content-Type", "")
            body = response.read(MAX_ZIP_BYTES + 1)
    except CapsulesError:
        raise
    except Exception as exc:
        raise CapsulesError(f"request to {url} failed: {exc}") from exc
    if expect_json:
        media = content_type.split(";", 1)[0].strip().lower()
        if media and media != "application/json":
            raise CapsulesError(
                f"MCP endpoint returned {content_type!r}; expected application/json"
            )
    if len(body) > MAX_ZIP_BYTES:
        raise CapsulesError(f"response from {url} is larger than {MAX_ZIP_BYTES} bytes")
    return body


def _json_bytes(raw: bytes, label: str) -> Any:
    """Parse a JSON document, including a guard for a non-JSON or SSE body."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CapsulesError(f"{label} was not UTF-8 JSON") from exc
    stripped = text.lstrip()
    if stripped.startswith(("data:", "event:")):
        raise CapsulesError(f"{label} was an event stream, not a JSON document")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise CapsulesError(f"{label} was not JSON ({exc.msg})") from exc


def _mcp(tool: str, arguments: dict[str, Any]) -> Any:
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool, "arguments": arguments},
    }
    # The capsule MCP server always replies with Content-Type: application/json
    # (one JSON document, never an event stream). Accept: application/json
    # alone is accepted; checked live against
    # https://capsules.nolandsoftwarellc.com/mcp.
    raw = _http(
        BASE_URL + "/mcp/readonly",
        data=json.dumps(payload).encode(),
        headers={
            "content-type": "application/json",
            "accept": "application/json",
        },
        expect_json=True,
    )
    reply = _json_bytes(raw, "MCP response")
    if not isinstance(reply, dict):
        raise CapsulesError("MCP response was not a JSON object")
    if "error" in reply:
        raise CapsulesError(f"MCP error: {reply['error']}")
    result = reply.get("result")
    if not isinstance(result, dict):
        raise CapsulesError("MCP response is missing result")
    content = result.get("content")
    if (
        not isinstance(content, list)
        or not content
        or not isinstance(content[0], dict)
        or not isinstance(content[0].get("text"), str)
    ):
        raise CapsulesError("MCP response is missing result text")
    text = content[0]["text"]
    if result.get("isError"):
        raise CapsulesError(text)
    parsed = _json_bytes(text.encode(), "MCP tool result")
    return parsed


def _tokens(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z0-9]+", text.lower()) if word}


def _row_text(row: dict[str, str]) -> str:
    return "; ".join(f"{key}: {value}" for key, value in row.items() if value)[
        :MAX_ROW_CHARS
    ]


def _zip_payload(data: bytes, member: zipfile.ZipInfo) -> bytes:
    """Return one member's compressed bytes, ignoring its declared file_size."""
    if member.flag_bits & 0x1:
        raise CapsulesError(f"{member.filename} is encrypted")
    offset = member.header_offset
    if offset < 0 or offset + 30 > len(data):
        raise CapsulesError(f"{member.filename} has a truncated local header")
    if data[offset : offset + 4] != b"PK\x03\x04":
        raise CapsulesError(f"{member.filename} is missing a local file header")
    name_len, extra_len = struct.unpack_from("<HH", data, offset + 26)
    start = offset + 30 + name_len + extra_len
    size = member.compress_size
    if size < 0 or start < 0 or start + size > len(data):
        raise CapsulesError(f"{member.filename} compressed payload is out of range")
    return data[start : start + size]


def _too_large(filename: str) -> CapsulesError:
    return CapsulesError(
        f"decompressed data exceeds {MAX_UNZIPPED_BYTES} bytes while reading {filename}"
    )


def _inflate_deflated(payload: bytes, budget: int, filename: str) -> bytes:
    """Inflate raw deflate data, stopping once output passes budget."""
    decoder = zlib.decompressobj(wbits=-15)
    out = bytearray()
    pending = payload
    while True:
        room = budget - len(out)
        if room < 0:
            raise _too_large(filename)
        try:
            chunk = decoder.decompress(pending, min(_READ_CHUNK, room + 1))
        except zlib.error as exc:
            raise CapsulesError(f"could not decompress {filename}: {exc}") from exc
        pending = decoder.unconsumed_tail
        if len(chunk) > room:
            raise _too_large(filename)
        out += chunk
        if decoder.eof or (not pending and not chunk):
            break
        if not chunk and pending:
            raise _too_large(filename)
    try:
        tail = decoder.flush()
    except zlib.error as exc:
        raise CapsulesError(f"could not decompress {filename}: {exc}") from exc
    if len(out) + len(tail) > budget:
        raise _too_large(filename)
    out += tail
    return bytes(out)


def _member_bytes(payload: bytes, member: zipfile.ZipInfo, budget: int) -> bytes:
    if member.compress_type == zipfile.ZIP_STORED:
        if len(payload) > budget:
            raise _too_large(member.filename)
        return payload
    if member.compress_type == zipfile.ZIP_DEFLATED:
        return _inflate_deflated(payload, budget, member.filename)
    raise CapsulesError(
        f"unsupported compression type {member.compress_type} in {member.filename}"
    )


def _csv_tables(data: bytes) -> dict[str, list[dict[str, str]]]:
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise CapsulesError(f"sample is not a valid zip: {exc}") from exc
    tables: dict[str, list[dict[str, str]]] = {}
    produced = 0
    declared_total = 0
    with archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            declared_total += member.file_size
            if (
                member.file_size > MAX_UNZIPPED_BYTES
                or declared_total > MAX_UNZIPPED_BYTES
            ):
                raise CapsulesError(
                    f"{member.filename} declares {member.file_size} uncompressed "
                    f"bytes (running declared total {declared_total}), above the "
                    f"{MAX_UNZIPPED_BYTES} byte cap"
                )
            raw = _member_bytes(
                _zip_payload(data, member),
                member,
                MAX_UNZIPPED_BYTES - produced,
            )
            produced += len(raw)
            if not member.filename.lower().endswith(".csv"):
                continue
            text = raw.decode("utf-8", errors="replace")
            try:
                tables[member.filename] = list(csv.DictReader(io.StringIO(text)))
            except csv.Error as exc:
                raise CapsulesError(
                    f"could not parse {member.filename}: {exc}"
                ) from exc
    return tables


def search_free_capsules(query: str = "", limit: int = 10) -> list[dict[str, Any]]:
    """Return free capsules with id, title, license, and verified_at."""
    arguments: dict[str, Any] = {
        "free_only": True,
        "limit": max(1, min(int(limit), 50)),
    }
    if query:
        arguments["query"] = str(query)[:200]
    payload = _mcp("search_capsules", arguments)
    capsules = payload.get("capsules") if isinstance(payload, dict) else None
    if not isinstance(capsules, list):
        raise CapsulesError("search response is missing capsules")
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
        for item in capsules
        if isinstance(item, dict)
    ]


def _load_sample(capsule_id: str) -> dict[str, Any]:
    if not ID_PATTERN.fullmatch(capsule_id or ""):
        raise CapsulesError(
            "capsule_id must be lowercase letters, digits and hyphens, "
            "for example web-platform-baseline"
        )
    info = _mcp("download_free_sample", {"id": capsule_id})
    if not isinstance(info, dict):
        raise CapsulesError("capsule metadata was not a JSON object")
    sample_url = info.get("sample_url")
    checksum = info.get("checksum_sha256")
    if not isinstance(sample_url, str) or not isinstance(checksum, str):
        raise CapsulesError("capsule metadata is missing sample_url or checksum_sha256")
    _require_capsule_https(sample_url, purpose="sample_url")
    cached = _cache.get(capsule_id)
    if cached and cached["sha256"] == checksum:
        return cached
    data = _http(sample_url)
    actual = hashlib.sha256(data).hexdigest()
    # The checksum is published by the same server that served the zip.
    # Matching it detects corruption in transit, not an independent signature.
    if actual != checksum:
        raise CapsulesError(
            f"download SHA256 does not match the server-published checksum "
            f"for {capsule_id}: expected {checksum}, got {actual}"
        )
    record = _json_bytes(
        _http(f"{BASE_URL}/v1/capsules/{capsule_id}"),
        "capsule record",
    )
    if not isinstance(record, dict):
        raise CapsulesError("capsule record was not a JSON object")
    tables = _csv_tables(data)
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
    """Return matching rows of a free capsule, with citation details.

    sha256 is the download digest. It matched the checksum published by the
    same server (transport integrity only).
    """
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
        "checksum_check": (
            "download SHA256 matches the server-published checksum "
            "(transport integrity, not independent verification)"
        ),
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
        f"sha256 {result['sha256'][:12]} matches the server-published checksum "
        f"(transport integrity, not independent verification). "
        f"Source: {result['source_url']}. "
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
    """List free, dated reference capsules from the Noland store."""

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
        except Exception as exc:  # noqa: BLE001 - _run must return an error string
            return f"Error: {exc}"


class NolandCapsulesQueryTool(BaseTool):
    """Read rows from a free capsule after a server-checksum transport check.

    The download SHA256 is compared to the checksum published by the same
    server. That catches corruption in transit. It is not an independent
    cryptographic verification.
    """

    name: str = "noland_capsules_query"
    description: str = (
        "Downloads a FREE capsule and checks the download SHA256 against the "
        "checksum the same server published. That check is for transport "
        "integrity (corruption in transit), not an independent cryptographic "
        "verification. Returns the best matching rows with license, verified_at, "
        "valid_until and source URL to cite. Paid capsules are refused."
    )
    args_schema: type[BaseModel] = NolandCapsulesQueryInput

    def _run(self, capsule_id: str, query: str = "", limit: int = 10, **_: Any) -> str:
        try:
            return format_result(query_capsule(capsule_id, query, limit))
        except Exception as exc:  # noqa: BLE001 - _run must return an error string
            return f"Error: {exc}"
