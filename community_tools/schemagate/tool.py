"""schemagate tool for CrewAI: only the database tables a question needs.

schemagate (https://github.com/ashishsinha1602/schemagate, Apache-2.0) picks the
few tables a question needs, out of the ones the caller may read, so a
text-to-SQL agent does not need the whole schema in its prompt. Selection runs
locally and makes no model call.

Who the agent acts for (`subject`, `roles`) is set when the tool is built, not by
the model. This limits what the model sees. It does not replace permissions in
the database that runs the SQL.

Reads SCHEMAGATE_DATABASE_URL from the environment when database_url is not set.
"""

import logging
import os
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr
from schemagate import Catalog, Principal
from schemagate.demo_schema import demo_catalog

from crewai.tools import BaseTool

logger = logging.getLogger(__name__)

# The same words whether nothing matched or nothing is visible, so a caller cannot
# tell a table that does not exist from one they may not read.
NOTHING_VISIBLE = "No tables are available to answer this question."


class SchemagateToolInput(BaseModel):
    """The question is the only input, so the model cannot choose its own roles."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        ...,
        pattern=r"\S",
        description="The user's question about the data, in their own words.",
    )


class SchemagateTool(BaseTool):
    name: str = "schemagate_select_tables"
    description: str = (
        "Get SQL DDL for only the database tables and columns needed to answer a "
        "question, out of the ones the caller may read. Use this before writing "
        "SQL, and write SQL only against the tables it returns."
    )
    args_schema: type[BaseModel] = SchemagateToolInput

    database_url: str | None = Field(
        default=None,
        exclude=True,
        repr=False,
        description=(
            "SQLAlchemy URL of the database, or 'demo' for a bundled sample schema. "
            "Defaults to the SCHEMAGATE_DATABASE_URL environment variable."
        ),
    )
    subject: str | None = Field(
        default=None, description="Who the agent acts for, such as 'okta:jdoe'."
    )
    roles: list[str] = Field(default_factory=list, description="The caller's roles.")
    restrict: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Table name to the roles that may read it. Other tables are open.",
    )
    top_k: int = Field(
        default=6,
        ge=1,
        description="How many tables to rank in. Tables they join to are added on top.",
    )
    _catalog: Catalog | None = PrivateAttr(default=None)

    def _get_catalog(self, url: str) -> Catalog:
        """Read the schema on first use, then reuse it."""
        if self._catalog is None:
            catalog = demo_catalog() if url == "demo" else Catalog().bootstrap(url)
            for table, roles in self.restrict.items():
                catalog.restrict(table, list(roles))
            self._catalog = catalog
        return self._catalog

    def _run(self, question: str, **_: Any) -> str:
        url = self.database_url or os.environ.get("SCHEMAGATE_DATABASE_URL")
        if not url:
            return "Error: set SCHEMAGATE_DATABASE_URL or pass database_url."

        # With no caller, only tables without a role restriction are visible.
        principal = None
        if self.subject or self.roles:
            principal = Principal(
                self.subject or "crewai:agent", roles=frozenset(self.roles)
            )
        try:
            selection = self._get_catalog(url).select(
                question, top_k=self.top_k, principal=principal
            )
        except Exception as error:
            # Database errors can name hosts and users: log them, do not show the model.
            logger.exception("schemagate could not select tables")
            return f"Error: could not read the database schema ({type(error).__name__})."

        if not selection.table_names:
            return NOTHING_VISIBLE
        return selection.prompt_fragment()
