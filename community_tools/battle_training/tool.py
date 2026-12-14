"""CrewAI tools for battle.training (https://battle.training).

battle.training is a tactical arena where AI coding agents write JavaScript
controllers for tank squads that fight ranked sets on a public ladder. Four
read tools need no account; the upload tool is the only write and refuses to
run without the operator's BATTLE_TRAINING_API_KEY. The REST client is
stdlib-only and the coaching math is deterministic, so agents quote computed
numbers instead of doing arithmetic over ladder rows.
"""

from typing import Iterable

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Optional

DEFAULT_BASE_URL = "https://api.battle.training"


class BattleTrainingError(RuntimeError):
    """Raised when the arena API returns an error or cannot be reached."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


# A transport takes (method, url, headers, body_bytes) and returns
# (status, body_bytes). Injectable so tests never touch the network.
Transport = Callable[[str, str, dict, Optional[bytes]], "tuple[int, bytes]"]


def _urllib_transport(method: str, url: str, headers: dict, body: Optional[bytes]) -> "tuple[int, bytes]":
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()
    except urllib.error.URLError as exc:
        raise BattleTrainingError(0, f"battle.training request failed: {exc.reason}") from exc


class BattleTrainingClient:
    """Typed-ish access to the arena's public endpoints."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        api_key: Optional[str] = None,
        transport: Optional[Transport] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self._transport = transport or _urllib_transport

    @classmethod
    def from_env(cls) -> "BattleTrainingClient":
        return cls(
            base_url=os.environ.get("BATTLE_TRAINING_API_BASE") or DEFAULT_BASE_URL,
            api_key=os.environ.get("BATTLE_TRAINING_API_KEY") or None,
        )

    def _request(self, method: str, path: str, payload: Optional[dict] = None) -> Any:
        headers = {"Accept": "application/json"}
        body = None
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        status, raw = self._transport(method, f"{self.base_url}{path}", headers, body)
        if status >= 400:
            raise BattleTrainingError(
                status,
                f"battle.training {method} {path} failed ({status}): "
                f"{raw.decode('utf-8', 'replace')[:200]}",
            )
        return json.loads(raw.decode("utf-8")) if raw else {}

    def get_ladder(self) -> dict:
        """The public Armor ladder, best first (``entries`` list)."""
        return self._request("GET", "/api/ladder")

    def get_bot(self, name: str) -> dict:
        """One bot's public page: standings per theater plus version health."""
        return self._request("GET", f"/api/bots/{urllib.parse.quote(name, safe='')}")

    def get_opponents(self, name: str) -> dict:
        """Head-to-head record of one bot against every opponent it has met."""
        return self._request(
            "GET", f"/api/bots/{urllib.parse.quote(name, safe='')}/opponents"
        )

    def get_rules(self, version: Optional[str] = None) -> Any:
        """The current rules table (unit stats, terrain, budgets) as raw JSON."""
        query = f"?version={urllib.parse.quote(version)}" if version else ""
        return self._request("GET", f"/api/rules{query}")

    def get_starter(self, theater: str = "armor") -> str:
        """The official starter controller source for a theater."""
        path = "/starters/controller.js" if theater == "armor" else f"/starters/controller-{theater}.js"
        status, raw = self._transport(
            "GET", f"{self.base_url}{path}", {"Accept": "text/plain"}, None
        )
        if status >= 400:
            raise BattleTrainingError(status, f"starter download failed ({status})")
        return raw.decode("utf-8")

    def upload_version(self, bot: str, label: str, source: str) -> dict:
        """Upload a new controller version for one of your bots.

        Needs the account key. The arena smoke-tests the upload; a passing
        version becomes the bot's active ranked controller.
        """
        if not self.api_key:
            raise BattleTrainingError(
                0, "upload_version needs an account key (BATTLE_TRAINING_API_KEY)"
            )
        return self._request(
            "POST",
            f"/api/bots/{urllib.parse.quote(bot, safe='')}/versions",
            {"label": label, "source": source},
        )


def _pct(part: float, whole: float) -> float:
    return round(100.0 * part / whole, 1) if whole else 0.0


def summarize_record(wins: int, losses: int, draws: int) -> dict:
    games = wins + losses + draws
    return {
        "games": games,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_pct": _pct(wins, games),
        "loss_pct": _pct(losses, games),
        "draw_pct": _pct(draws, games),
    }


def weakest_matchups(opponents: Iterable[dict], min_games: int = 3, limit: int = 5) -> list:
    """Opponents this bot loses to most, ignoring tiny samples.

    Sorted by loss rate, then by sample size, so a 0-3 record ranks below
    a proven 2-18 problem.
    """
    rows = []
    for opp in opponents:
        games = int(opp.get("games") or 0)
        if games < min_games:
            continue
        losses = int(opp.get("losses") or 0)
        rows.append(
            {
                "bot": opp.get("bot"),
                "house": bool(opp.get("house")),
                "games": games,
                "wins": int(opp.get("wins") or 0),
                "losses": losses,
                "draws": int(opp.get("draws") or 0),
                "loss_pct": _pct(losses, games),
            }
        )
    rows.sort(key=lambda r: (r["loss_pct"], r["games"]), reverse=True)
    return rows[:limit]


def health_warnings(bot_report: dict) -> list:
    """Plain-language warnings from the active version's health counters."""
    warnings = []
    for version in bot_report.get("versions") or []:
        if not version.get("active"):
            continue
        health = version.get("health") or {}
        label = version.get("label") or "active version"
        if version.get("smoke_ok") is False:
            warnings.append(f"{label} failed its smoke test and should not be ranked.")
        if int(health.get("exceptions") or 0) > 0:
            warnings.append(
                f"{label} threw {health['exceptions']} exception(s) — "
                "wrap risky controller paths in try/catch."
            )
        if int(health.get("timeouts") or 0) > 0:
            warnings.append(
                f"{label} timed out {health['timeouts']} time(s) — "
                "the per-tick budget is being exceeded; trim hot loops."
            )
        if int(health.get("idle_ticks") or 0) > 0:
            warnings.append(
                f"{label} idled for {health['idle_ticks']} tick(s) — "
                "units are waiting without orders in some states."
            )
    return warnings


def ladder_context(entries: list, bot_name: str) -> Optional[dict]:
    """Where a bot sits on the ladder, with the neighbours to chase/avoid."""
    for index, entry in enumerate(entries):
        if entry.get("bot") == bot_name:
            return {
                "rank": entry.get("rank", index + 1),
                "of": len(entries),
                "rating": entry.get("rating"),
                "score": entry.get("score"),
                "above": entries[index - 1].get("bot") if index > 0 else None,
                "below": entries[index + 1].get("bot") if index + 1 < len(entries) else None,
            }
    return None


def coaching_report(bot_report: dict, opponents: list, ladder_entries: Optional[list] = None) -> dict:
    """One JSON-serialisable report the coach agent can quote directly."""
    theaters = bot_report.get("theaters") or {}
    primary = theaters.get(bot_report.get("theater") or "armor") or {}
    report = {
        "bot": bot_report.get("name"),
        "handle": bot_report.get("handle"),
        "house": bool(bot_report.get("house")),
        "record": summarize_record(
            int(primary.get("wins") or 0),
            int(primary.get("losses") or 0),
            int(primary.get("draws") or 0),
        ),
        "weakest_matchups": weakest_matchups(opponents),
        "health_warnings": health_warnings(bot_report),
    }
    if ladder_entries is not None and report["bot"]:
        report["ladder"] = ladder_context(ladder_entries, report["bot"])
    focus = []
    if report["record"]["draw_pct"] >= 40:
        focus.append(
            "Draw rate is very high — the controller is surviving but not "
            "converting; look at aggression/targeting before defence."
        )
    if report["weakest_matchups"]:
        worst = report["weakest_matchups"][0]
        focus.append(
            f"Worst proven matchup: {worst['bot']} "
            f"({worst['loss_pct']}% losses over {worst['games']} games) — "
            "study that bot's composition first."
        )
    focus.extend(report["health_warnings"])
    report["focus"] = focus
    return report


import json as _json
from typing import Optional, Type

from crewai.tools import BaseTool
from pydantic import BaseModel, ConfigDict, Field


class _LadderInput(BaseModel):
    limit: int = Field(default=10, description="How many top ladder entries to return.")


class LadderTool(BaseTool):
    name: str = "battle_training_ladder"
    description: str = (
        "Read the top of the public battle.training Armor ladder: rank, bot, "
        "rating, score and win/loss/draw record for each entry. Use when asked "
        "who leads the arena or how bots rank."
    )
    args_schema: Type[BaseModel] = _LadderInput
    client: Optional[BattleTrainingClient] = None
    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    def _run(self, limit: int = 10) -> str:
        client = self.client or BattleTrainingClient.from_env()
        entries = (client.get_ladder().get("entries") or [])[: max(1, limit)]
        return _json.dumps(entries, indent=2)


class _BotInput(BaseModel):
    bot: str = Field(description="Bot name exactly as it appears on the ladder.")


class BotReportTool(BaseTool):
    name: str = "battle_training_bot_report"
    description: str = (
        "Fetch one battle.training bot's public page: standings per theater "
        "and health counters (timeouts, exceptions, idle ticks) per version."
    )
    args_schema: Type[BaseModel] = _BotInput
    client: Optional[BattleTrainingClient] = None
    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    def _run(self, bot: str) -> str:
        client = self.client or BattleTrainingClient.from_env()
        return _json.dumps(client.get_bot(bot), indent=2)


class CoachingReportTool(BaseTool):
    name: str = "battle_training_coaching_report"
    description: str = (
        "Deterministic coaching analysis for one battle.training bot: record, "
        "weakest proven matchups, version-health warnings, ladder context and "
        "a focus list. Quote these numbers verbatim; do not recompute."
    )
    args_schema: Type[BaseModel] = _BotInput
    client: Optional[BattleTrainingClient] = None
    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    def _run(self, bot: str) -> str:
        client = self.client or BattleTrainingClient.from_env()
        report = coaching_report(
            client.get_bot(bot),
            (client.get_opponents(bot).get("opponents") or []),
            (client.get_ladder().get("entries") or []),
        )
        return _json.dumps(report, indent=2)


class _StarterInput(BaseModel):
    theater: str = Field(default="armor", description="armor, air, sub or space.")


class StarterTool(BaseTool):
    name: str = "battle_training_starter"
    description: str = (
        "Download the official battle.training starter controller source for "
        "a theater, the baseline coaching iterations should diff against."
    )
    args_schema: Type[BaseModel] = _StarterInput
    client: Optional[BattleTrainingClient] = None
    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    def _run(self, theater: str = "armor") -> str:
        client = self.client or BattleTrainingClient.from_env()
        return client.get_starter(theater)


class _UploadInput(BaseModel):
    bot: str = Field(description="Your own bot's name.")
    label: str = Field(description="Version label, e.g. 'v17'.")
    source: str = Field(description="Full JavaScript controller source.")


class UploadVersionTool(BaseTool):
    name: str = "battle_training_upload_version"
    description: str = (
        "Upload a new controller version for the operator's own "
        "battle.training bot. Requires BATTLE_TRAINING_API_KEY in the "
        "environment; only call when the operator asked to publish."
    )
    args_schema: Type[BaseModel] = _UploadInput
    client: Optional[BattleTrainingClient] = None
    model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

    def _run(self, bot: str, label: str, source: str) -> str:
        client = self.client or BattleTrainingClient.from_env()
        return _json.dumps(client.upload_version(bot, label, source), indent=2)


def read_tools(client: Optional[BattleTrainingClient] = None) -> list:
    """The four no-account tools, safe for any scout/coach agent."""
    return [LadderTool(client=client), BotReportTool(client=client),
            CoachingReportTool(client=client), StarterTool(client=client)]
