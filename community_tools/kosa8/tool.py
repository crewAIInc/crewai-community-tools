"""Run shell commands in a kosa8 Cloud sandbox.

kosa8 sandboxes are microVMs with their own kernel. By default the tool
creates a fresh sandbox for each call and deletes it when the call returns.
With persistent=True it keeps one sandbox for the life of the tool, so files
and installed packages carry over between calls; call close() when done.

Reads KOSA8_API_KEY (and optionally KOSA8_CLOUD_URL) from the environment.
"""

import os
import shlex
import threading
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from crewai.tools import BaseTool


class Kosa8ShellInput(BaseModel):
    command: str = Field(..., description="Shell command to run in the sandbox.")
    cwd: str | None = Field(
        default=None,
        description="Directory to run the command in. Defaults to /workspace.",
    )
    timeout: int | None = Field(
        default=None,
        description="Maximum seconds to wait for the command (at most 90).",
    )


class Kosa8ShellTool(BaseTool):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = "kosa8_shell"
    description: str = (
        "Run a shell command in an isolated kosa8 Cloud microVM and return the "
        "exit code, stdout and stderr. Use this to run code, install packages, "
        "build or test a project, or try any command that should not run on "
        "the local machine."
    )
    args_schema: type[BaseModel] = Kosa8ShellInput

    persistent: bool = False
    template: str = "python"
    ttl_s: int = 3600
    workdir: str = "/workspace"

    _client: Any = PrivateAttr(default=None)
    _sandbox: Any = PrivateAttr(default=None)
    _lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)

    def _cloud(self) -> Any:
        if self._client is None:
            import kosa8

            self._client = kosa8.Cloud(
                os.environ.get("KOSA8_API_KEY"),
                base_url=os.environ.get("KOSA8_CLOUD_URL"),
            )
        return self._client

    def _new_sandbox(self) -> Any:
        return self._cloud().sandboxes.create(
            template=self.template,
            ttl_s=self.ttl_s,
            labels={"integration": "crewai-community-tools"},
        )

    def _run(self, command: str, cwd: str | None = None, timeout: int | None = None) -> str:
        if not os.environ.get("KOSA8_API_KEY"):
            return "KOSA8_API_KEY is not set. Create a key at https://app.kosa8.com."

        from kosa8 import Kosa8ExecTimeoutError

        if self.persistent:
            with self._lock:
                if self._sandbox is None:
                    self._sandbox = self._new_sandbox()
                sandbox = self._sandbox
        else:
            sandbox = self._new_sandbox()

        try:
            shell = f"cd {shlex.quote(cwd or self.workdir)} && {command}"
            try:
                result = sandbox.exec(shell, timeout_s=timeout)
            except Kosa8ExecTimeoutError as exc:
                return f"Timed out: {exc}"
            return (
                f"exit code: {result.exit_code}\n"
                f"stdout:\n{result.stdout}\n"
                f"stderr:\n{result.stderr}"
            )
        finally:
            if not self.persistent:
                # The sandbox's ttl_s removes it if this delete fails.
                try:
                    sandbox.delete()
                except Exception:
                    pass

    def close(self) -> None:
        """Delete the persistent sandbox, if one was created."""
        with self._lock:
            sandbox, self._sandbox = self._sandbox, None
        if sandbox is not None:
            sandbox.delete()
