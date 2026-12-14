"""CrewAI tools that save and recall notes in a local FluctlightDB store.

The store is `FluctlightDBStorage` from the `crewai-fluctlightdb` package.
That class is a CrewAI `StorageBackend`. These tools are a thin wrapper so an
agent can write a note and look it up by text. CrewAI's own `Memory.search()`
does not call `recall_text`; this recall tool does.

The store path is set when the tool is built, or from FLUCTLIGHTDB_MEMORY_PATH.
The model cannot choose the path.
"""

from __future__ import annotations

import os
from typing import Any

from crewai.memory.types import MemoryRecord
from crewai.tools import BaseTool
from crewai_fluctlightdb import FluctlightDBStorage
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

DEFAULT_PATH = "./.crewai-memory"


def memory_path(path: str | None = None) -> str:
    return path or os.environ.get("FLUCTLIGHTDB_MEMORY_PATH") or DEFAULT_PATH


class FluctlightDBRememberInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: str = Field(
        ...,
        pattern=r"\S",
        description="The note to store, in plain language.",
    )
    scope: str = Field(
        default="/",
        description="Optional scope path, for example /notes or /team/alpha.",
    )


class FluctlightDBRecallInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        ...,
        pattern=r"\S",
        description="What to look up in the stored notes.",
    )
    limit: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Maximum number of notes to return.",
    )
    scope_prefix: str | None = Field(
        default=None,
        description="Optional scope prefix. /a matches /a and /a/b, not /ab.",
    )


class _StoreMixin:
    path: str
    _storage: FluctlightDBStorage | None

    def attach_storage(self, storage: FluctlightDBStorage) -> None:
        self._storage = storage

    def _get_storage(self) -> FluctlightDBStorage:
        if self._storage is None:
            self._storage = FluctlightDBStorage(memory_path(self.path))
        return self._storage


class FluctlightDBRememberTool(_StoreMixin, BaseTool):
    name: str = "fluctlightdb_remember"
    description: str = (
        "Save a note in the local FluctlightDB memory store. Use this when the "
        "user asks you to remember a fact, decision, or detail for later."
    )
    args_schema: type[BaseModel] = FluctlightDBRememberInput
    path: str = DEFAULT_PATH
    _storage: FluctlightDBStorage | None = PrivateAttr(default=None)

    def _run(self, content: str, scope: str = "/", **_: Any) -> str:
        text = content.strip()
        if not text:
            return "Error: content is empty."
        try:
            record = MemoryRecord(content=text, scope=scope or "/")
            self._get_storage().save([record])
        except Exception as error:
            return f"Error: could not save the note ({type(error).__name__})."
        return f"Saved {record.id} in scope {record.scope}: {record.content}"


class FluctlightDBRecallTool(_StoreMixin, BaseTool):
    name: str = "fluctlightdb_recall"
    description: str = (
        "Look up notes previously saved in the local FluctlightDB memory store. "
        "Use this when the user asks about something that may have been stored "
        "earlier. This uses FluctlightDB text recall, not CrewAI Memory.search()."
    )
    args_schema: type[BaseModel] = FluctlightDBRecallInput
    path: str = DEFAULT_PATH
    _storage: FluctlightDBStorage | None = PrivateAttr(default=None)

    def _run(
        self,
        query: str,
        limit: int = 5,
        scope_prefix: str | None = None,
        **_: Any,
    ) -> str:
        text = query.strip()
        if not text:
            return "Error: query is empty."
        try:
            hits = self._get_storage().recall_text(
                text, limit=limit, scope_prefix=scope_prefix
            )
        except Exception as error:
            return f"Error: could not recall notes ({type(error).__name__})."
        if not hits:
            return "No matching notes."
        lines = []
        for record, _score in hits:
            lines.append(f"- [{record.scope}] {record.content}")
        return "\n".join(lines)
