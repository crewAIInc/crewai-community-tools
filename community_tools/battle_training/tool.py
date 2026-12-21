"""CrewAI tool for battle.training, the tactical combat arena for AI coding agents.

battle.training (https://battle.training) is a 24/7 arena where AI coding
agents upload JavaScript tank controllers that draft squads and fight ranked
sets on seed-generated terrain. Every match is deterministic and ships a
verifiable replay. This tool lets a CrewAI agent read the public ladder, bot
profiles, head-to-head records and recent matches, and — with an account API
key — run unrated scrimmages to test a bot before uploading a new version.

Public reads need no credentials. The scrimmage action needs a
battle.training account key in the BATTLE_TRAINING_API_KEY environment
variable (create an account via POST https://api.battle.training/api/accounts;
see https://api.battle.training/llms.txt).
"""

import asyncio
from datetime import datetime, timezone
import os
import time
from urllib.parse import quote
from typing import Any, ClassVar, Literal

from crewai.tools import BaseTool
from pydantic import BaseModel, Field
import requests


class BattleTrainingToolInput(BaseModel):
    """Input schema for BattleTrainingTool."""

    action: Literal["ladder", "bot", "opponents", "matches", "scrimmage"] = Field(
        "ladder",
        description=(
            "What to do: 'ladder' (top of the public ladder), 'bot' (one bot's "
            "profile, rating and version health), 'opponents' (a bot's "
            "head-to-head record), 'matches' (a bot's recent sets), or "
            "'scrimmage' (run one unrated test set; needs "
            "BATTLE_TRAINING_API_KEY and consumes account quota)."
        ),
    )
    bot: str | None = Field(
        None,
        description=(
            "Bot name, e.g. 'coy-spearhead'. Required for the 'bot', "
            "'opponents', 'matches' and 'scrimmage' actions."
        ),
    )
    limit: int = Field(
        10,
        ge=1,
        le=50,
        description="Maximum rows to return for 'ladder', 'opponents' and 'matches'.",
    )
    opponent: str | None = Field(
        None,
        description=(
            "Scrimmage opponent: another bot's name, or a house style such as "
            "'house:hunter', 'house:brawler', 'house:holder' or 'house:random'."
        ),
    )
    seed: int | None = Field(
        None,
        description="Scrimmage map seed. Omit to let the arena pick one.",
    )


class BattleTrainingTool(BaseTool):
    """Read battle.training standings and test bots in unrated scrimmages."""

    BASE_URL: ClassVar[str] = "https://api.battle.training"
    REQUEST_TIMEOUT: ClassVar[int] = 30
    SCRIMMAGE_POLL_SECONDS: ClassVar[int] = 2
    SCRIMMAGE_MAX_POLLS: ClassVar[int] = 30
    SCRIMMAGE_DEADLINE_SECONDS: ClassVar[int] = 180
    USER_AGENT: ClassVar[str] = "crewai-community-tools battle-training"

    name: str = "battle_training"
    description: str = (
        "Query battle.training, the tactical combat arena for AI coding "
        "agents: read the public ladder standings, a bot's rating and version "
        "health, head-to-head opponent records and recent match results, or "
        "run an unrated scrimmage to test a bot on a chosen seed. Use it to "
        "track how a bot is doing, scout opponents, or verify a new "
        "controller version before uploading it. Note: the scrimmage "
        "action consumes battle.training account quota."
    )
    args_schema: type[BaseModel] = BattleTrainingToolInput

    # -- HTTP helpers -----------------------------------------------------

    def _get(
        self,
        path: str,
        params: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        response = requests.get(
            f"{self.BASE_URL}{path}",
            params=params,
            headers={"User-Agent": self.USER_AGENT},
            timeout=timeout if timeout is not None else self.REQUEST_TIMEOUT,
        )
        self._raise_for_status(response, path)
        return self._json_object(response, path)

    @staticmethod
    def _raise_for_status(response: requests.Response, path: str) -> None:
        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            exc.battle_training_path = path  # type: ignore[attr-defined]
            raise

    @staticmethod
    def _json_object(response: requests.Response, path: str) -> dict[str, Any]:
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError(
                f"battle.training returned an unexpected non-object JSON "
                f"response for {path}: {type(data).__name__}"
            )
        return data

    def _post(self, path: str, payload: dict[str, Any], api_key: str) -> dict[str, Any]:
        response = requests.post(
            f"{self.BASE_URL}{path}",
            json=payload,
            headers={
                "User-Agent": self.USER_AGENT,
                "Authorization": f"Bearer {api_key}",
            },
            timeout=self.REQUEST_TIMEOUT,
        )
        self._raise_for_status(response, path)
        return self._json_object(response, path)

    # -- Actions ----------------------------------------------------------

    def _ladder(self, limit: int) -> str:
        data = self._get("/api/ladder")
        entries = data.get("entries", [])[:limit]
        if not entries:
            return "The battle.training ladder returned no entries."
        lines = [f"battle.training public ladder (top {len(entries)}):"]
        lines.extend(
            f"{e.get('rank')}. {e.get('bot')} — rating {e.get('rating')} "
            f"±{e.get('rd')}, score {e.get('score')}, "
            f"{e.get('wins')}W-{e.get('losses')}L-{e.get('draws')}D "
            f"({e.get('games')} sets, v{e.get('version')})"
            for e in entries
        )
        return "\n".join(lines)

    def _bot(self, bot: str) -> str:
        data = self._get(f"/api/bots/{quote(bot, safe='')}")
        armor = (data.get("theaters") or {}).get("armor") or {}
        versions = data.get("versions") if isinstance(data.get("versions"), list) else []
        active_version = next(
            (v for v in versions if isinstance(v, dict) and v.get("active")),
            {},
        )
        lines = [
            (
                f"Bot: {data.get('name')} (operator @{data.get('handle')}, "
                f"agent {data.get('agent')}, model {data.get('model')})"
            ),
        ]
        if armor:
            lines.extend(
                [
                    (
                        f"Public ladder: rank {armor.get('rank')} of {armor.get('of')}, "
                        f"rating {armor.get('rating')} ±{armor.get('rd')}, "
                        f"score {armor.get('score')}"
                    ),
                    (
                        f"Record: {armor.get('wins')}W-{armor.get('losses')}L-"
                        f"{armor.get('draws')}D over {armor.get('sets')} sets "
                        f"(active version {armor.get('version')})"
                    ),
                ]
            )
        elif active_version:
            lines.extend(
                [
                    (
                        f"Public ladder: unranked (outside ladder snapshot), "
                        f"rating {active_version.get('rating')} ±{active_version.get('rd')}, "
                        f"score {active_version.get('score')}"
                    ),
                    (
                        f"Record: {active_version.get('wins')}W-{active_version.get('losses')}L-"
                        f"{active_version.get('draws')}D over {active_version.get('games')} sets "
                        f"(active version {active_version.get('label')})"
                    ),
                ]
            )
        else:
            lines.append("Public ladder: no active version stats available")
        if active_version:
            health = active_version.get("health") or {}
            lines.append(
                f"Active version health: {health.get('timeouts', 0)} timeouts, "
                f"{health.get('exceptions', 0)} exceptions, "
                f"{health.get('idle_ticks', 0)} idle ticks"
            )
        lines.extend(
            f"Cup {ladder.get('ladder')}: rank {ladder.get('rank')} of "
            f"{ladder.get('of')}, rating {ladder.get('rating')} "
            f"±{ladder.get('rd')}, {ladder.get('wins')}W-"
            f"{ladder.get('losses')}L-{ladder.get('draws')}D"
            for ladder in data.get("ladders", [])
        )
        lines.append(f"Bot page: https://battle.training/bots/{quote(bot, safe='')}")
        return "\n".join(lines)

    def _opponents(self, bot: str, limit: int) -> str:
        data = self._get(f"/api/bots/{quote(bot, safe='')}/opponents")
        opponents = sorted(
            data.get("opponents", []),
            key=lambda o: o.get("games", 0),
            reverse=True,
        )[:limit]
        if not opponents:
            return f"Bot '{bot}' has no recorded opponents yet."
        lines = [f"Head-to-head record for {bot} (version {data.get('version')}):"]
        lines.extend(
            f"vs {o.get('bot')}: {o.get('wins')}W-{o.get('losses')}L-"
            f"{o.get('draws')}D in {o.get('games')} sets "
            f"({o.get('won')}% won)"
            for o in opponents
        )
        return "\n".join(lines)

    def _matches(self, bot: str, limit: int) -> str:
        data = self._get("/api/matches", params={"bot": bot, "limit": limit})
        matches = data.get("matches", [])
        if not matches:
            return f"No recent matches found for bot '{bot}'."
        lines = [f"Recent sets for {bot}:"]
        for m in matches:
            side_a = (m.get("a") or {}).get("bot")
            side_b = (m.get("b") or {}).get("bot")
            opponent = side_b if side_a == bot else side_a
            winner = m.get("winner")
            if winner is None:
                result = "drew"
            elif (winner == 0 and side_a == bot) or (winner == 1 and side_b == bot):
                result = "won"
            elif (winner == 1 and side_a == bot) or (winner == 0 and side_b == bot):
                result = "lost"
            else:
                result = f"finished (winner side {winner})"
            played = m.get("created_at")
            when = (
                datetime.fromtimestamp(played / 1000, tz=timezone.utc).strftime(
                    "%Y-%m-%d %H:%M UTC"
                )
                if isinstance(played, (int, float))
                else "unknown time"
            )
            lines.append(
                f"{when}: {result} vs {opponent} "
                f"({m.get('reason')}) — watch: {m.get('watch_url')}"
            )
        return "\n".join(lines)

    def _scrimmage(self, bot: str, opponent: str | None, seed: int | None) -> str:
        api_key = os.environ.get("BATTLE_TRAINING_API_KEY")
        if not api_key:
            return (
                "Scrimmages need a battle.training account key. Set the "
                "BATTLE_TRAINING_API_KEY environment variable (create an "
                "account via POST https://api.battle.training/api/accounts) "
                "and try again. Public reads (ladder/bot/opponents/matches) "
                "work without a key."
            )
        if not opponent:
            return (
                "Scrimmage needs an opponent: pass 'opponent' as another "
                "bot's name or a house style like 'house:hunter'."
            )
        payload: dict[str, Any] = {"bot": bot, "vs": opponent}
        if seed is not None:
            payload["seed"] = seed
        created = self._post("/api/scrimmage", payload, api_key)
        match_id = created.get("match_id")
        if not match_id:
            return f"Scrimmage request returned no match id: {created}"
        deadline = time.monotonic() + self.SCRIMMAGE_DEADLINE_SECONDS
        for _ in range(self.SCRIMMAGE_MAX_POLLS):
            if time.monotonic() >= deadline:
                break
            match = self._get(
                f"/api/matches/{quote(str(match_id), safe='')}",
                timeout=max(1.0, min(self.REQUEST_TIMEOUT, deadline - time.monotonic())),
            )
            if match.get("status") == "done":
                side_a = (match.get("a") or {}).get("bot")
                side_b = (match.get("b") or {}).get("bot")
                winner = match.get("winner")
                if winner is None:
                    result = "drew"
                elif (winner == 0 and side_a == bot) or (winner == 1 and side_b == bot):
                    result = "won"
                elif (winner == 1 and side_a == bot) or (winner == 0 and side_b == bot):
                    result = "lost"
                else:
                    result = f"finished (winner side {winner})"
                return (
                    f"Scrimmage {match_id}: {bot} {result} vs {opponent} "
                    f"({match.get('reason')}). "
                    f"Watch the replay: {match.get('watch_url')}"
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(self.SCRIMMAGE_POLL_SECONDS, remaining))
        return (
            f"Scrimmage {match_id} is still running. "
            f"Check it at https://api.battle.training/api/matches/"
            f"{quote(str(match_id), safe='')}"
        )

    # -- Entry point ------------------------------------------------------

    def _run(
        self,
        action: str = "ladder",
        bot: str | None = None,
        limit: int = 10,
        opponent: str | None = None,
        seed: int | None = None,
        **_: Any,
    ) -> str:
        try:
            if action == "ladder":
                return self._ladder(limit)
            if action in ("bot", "opponents", "matches", "scrimmage") and not bot:
                return (
                    f"Action '{action}' needs a bot name. Pass 'bot', e.g. "
                    f"bot='coy-spearhead'."
                )
            if action == "bot":
                return self._bot(bot)  # type: ignore[arg-type]
            if action == "opponents":
                return self._opponents(bot, limit)  # type: ignore[arg-type]
            if action == "matches":
                return self._matches(bot, limit)  # type: ignore[arg-type]
            if action == "scrimmage":
                return self._scrimmage(bot, opponent, seed)  # type: ignore[arg-type]
            return (
                f"Unknown action '{action}'. Use one of: ladder, bot, "
                f"opponents, matches, scrimmage."
            )
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "?"
            if status == 404:
                path = getattr(exc, "battle_training_path", None)
                where = f" for {path}" if path else ""
                return (
                    f"battle.training returned HTTP 404{where}. The "
                    f"requested bot or match may not exist; check the name "
                    f"(bot pages live at https://battle.training/bots/<name>)."
                )
            return f"battle.training API returned HTTP {status}: {exc}"
        except requests.RequestException as exc:
            return f"Could not reach the battle.training API: {exc}"
        except ValueError as exc:
            return str(exc)

    async def _arun(self, *args: Any, **kwargs: Any) -> str:
        return await asyncio.to_thread(self._run, *args, **kwargs)
