"""Compare texts with PatternFinder from a CrewAI agent."""

import json

from crewai.tools import BaseTool
from langchain_pattern import Item, PatternFinder
from pydantic import BaseModel, ConfigDict, Field, field_validator


class PatternFinderInput(BaseModel):
    texts: list[str] = Field(min_length=2, description="Texts to compare, in input order.")
    top_k: int = Field(default=3, ge=1, description="Maximum number of pairs to return.")

    @field_validator("texts")
    @classmethod
    def reject_blank_texts(cls, texts: list[str]) -> list[str]:
        if any(not text.strip() for text in texts):
            raise ValueError("Every text must contain non-whitespace characters.")
        return texts


class PatternFinderTool(BaseTool):
    """Expose a configured PatternFinder as a CrewAI tool."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = "find_patterns"
    description: str = (
        "Compare two or more supplied texts and identify the closest pairs, shared patterns, "
        "shared absences, differences, and supporting phrases. Use this when you have the "
        "texts and want to understand why they are similar or different."
    )
    args_schema: type[BaseModel] = PatternFinderInput
    finder: PatternFinder = Field(exclude=True, repr=False)

    def _run(self, texts: list[str], top_k: int = 3) -> str:
        inputs = PatternFinderInput(texts=texts, top_k=top_k)
        items = [Item(id=str(i), text=text) for i, text in enumerate(inputs.texts, start=1)]
        result = self.finder.run(items=items, top_k=inputs.top_k, write_report=False)
        matched_ids = dict.fromkeys(item_id for pair in result.pairs for item_id in (pair.a, pair.b))
        evidence = {
            item_id: {
                "phrases": result.profiles[item_id].evidence,
                "verified": result.profiles[item_id].evidence_verified,
            }
            for item_id in matched_ids
        }
        return json.dumps({"pairs": result.to_records(), "evidence": evidence}, ensure_ascii=False)
