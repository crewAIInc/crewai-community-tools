"""CrewAI tools that run shell commands, Python and file operations in boxd machines.

A boxd machine (https://boxd.sh?ref=crewai) is a full Ubuntu 24.04 VM with
Python, Node.js, Docker and git installed. Every machine these tools create is
isolated: it has no route to your other boxd machines and no boxd credentials
inside it. Your API key stays in the process that runs the crew.

Environment variables:
    BOXD_API_KEY: boxd API key (bxd_...). Create one with
        `boxd auth keys create crewai --org <your-org>`.
    BOXD_ORG: Optional org to create machines in.
    BOXD_REGION: Optional region, "fra" or "nyc".

Machine lifecycle (all three tools):
    persistent=False (default): a fresh machine per call, deleted when the call
        returns.
    persistent=True: one machine, created on first use and deleted by close()
        or at normal interpreter exit. A killed process runs no cleanup: set
        delete_after so boxd deletes the machine on its own.
    machine_id="...": use an existing machine and never delete it. A stopped
        machine is started first.

Guards against runaway cost. Each tool instance has its own counts, which last
as long as the instance. None turns a limit off:
    allow_exec: BoxdExecTool and BoxdPythonTool refuse to be built without
        allow_exec=True, so an agent can run code only when you say so.
    max_machines (default 10): machines the tool may create. In the default mode
        every call creates one, so this is also its number of calls.
    max_exec_calls (default 100): commands BoxdExecTool or BoxdPythonTool may
        run. BoxdFileTool runs no commands of the agent's and has no such limit.
    command_timeout (default 300): seconds a command may run. A call can ask for
        less, never for more. A process the command left in the background can
        outlive it, until the machine is deleted.
    delete_after (default None): seconds after which boxd deletes a machine on
        its own. Set it: a process that is killed cleans up nothing.
"""

from __future__ import annotations

import atexit
import base64
import binascii
import logging
import os
import posixpath
import shlex
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from boxd import Boxd, NotFoundError
from crewai.tools import BaseTool, EnvVar
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SecretStr,
    field_validator,
    model_validator,
)

logger = logging.getLogger(__name__)

_ENV_VARS = [
    EnvVar(name="BOXD_API_KEY", description="boxd API key.", required=True),
    EnvVar(
        name="BOXD_ORG", description="boxd org to create machines in.", required=False
    ),
    EnvVar(
        name="BOXD_REGION", description="boxd region, 'fra' or 'nyc'.", required=False
    ),
]


MAX_LIST_ENTRIES = 1000
MAX_LIST_DEPTH = 20
_CREATE_PARAMS = frozenset(
    {
        "vcpu",
        "memory",
        "disk",
        "from_snapshot",
        "snapshot_version",
        "labels",
        "auto_suspend_timeout",
        "idle_ignore_outbound",
    }
)


def _never_cache(_args: Any = None, _result: Any = None) -> bool:
    """Every call has side effects in the machine; never reuse a cached result."""
    return False


def _error(exc: Exception) -> dict[str, str]:
    return {"error": f"{type(exc).__name__}: {exc}"}


class BoxdLimitError(RuntimeError):
    """The tool reached max_machines or max_exec_calls."""


class BoxdBaseTool(BaseTool):
    """Shared connection and machine lifecycle for the boxd tools."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    api_key: SecretStr | None = Field(
        default_factory=lambda: (
            SecretStr(v) if (v := os.getenv("BOXD_API_KEY")) else None
        ),
        description="boxd API key. Falls back to BOXD_API_KEY.",
        repr=False,
    )
    org: str | None = Field(
        default_factory=lambda: os.getenv("BOXD_ORG"),
        description="boxd org to create machines in. Falls back to BOXD_ORG.",
    )
    region: str | None = Field(
        default_factory=lambda: os.getenv("BOXD_REGION"),
        description="'fra' or 'nyc'. Falls back to BOXD_REGION.",
    )
    persistent: bool = Field(
        default=False,
        description="Reuse one machine across calls and delete it at process exit.",
    )
    machine_id: str | None = Field(
        default=None,
        description="Use an existing machine by id. The tool never deletes it.",
    )
    name_prefix: str = Field(
        default="crewai",
        description="Prefix for the names of machines the tool creates.",
    )
    create_params: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Extra kwargs for boxd's machines.create: vcpu, memory, disk, "
            "from_snapshot, snapshot_version, labels, auto_suspend_timeout, "
            "idle_ignore_outbound. Machines are always created isolated."
        ),
    )
    env: dict[str, str] | None = Field(
        default=None,
        description="Environment variables set for every command. Per-call env wins.",
    )
    ready_timeout: float = Field(
        default=120.0, description="Seconds to wait for a machine to be ready."
    )
    command_timeout: float | None = Field(
        default=300.0,
        gt=0,
        description=(
            "Seconds a command may run. A call can ask for less, not for more. "
            "None: no limit."
        ),
    )
    max_machines: int | None = Field(
        default=10,
        ge=0,
        description=(
            "Machines this tool may create, failed creates included. After that "
            "it returns an error. None: no limit."
        ),
    )
    delete_after: int | None = Field(
        default=None,
        description=(
            "If set, boxd deletes each machine the tool creates this many seconds "
            "after creation, even if the process died before cleanup."
        ),
    )
    env_vars: list[EnvVar] = Field(default_factory=lambda: list(_ENV_VARS))
    cache_function: Any = Field(default=_never_cache)

    _client: Any | None = PrivateAttr(default=None)
    _client_lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)
    _persistent_machine_id: str | None = PrivateAttr(default=None)
    _lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)
    _cleanup_registered: bool = PrivateAttr(default=False)
    _count_lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)
    _machines_created: int = PrivateAttr(default=0)

    @field_validator("create_params")
    @classmethod
    def _check_create_params(
        cls, value: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        if not value:
            return value
        params = dict(value)
        if params.pop("isolated", True) is not True:
            raise ValueError("boxd tools always create isolated machines.")
        unknown = sorted(set(params) - _CREATE_PARAMS)
        if unknown:
            raise ValueError(
                f"create_params does not take {', '.join(unknown)}. Allowed: "
                f"{', '.join(sorted(_CREATE_PARAMS))}. Use the tool's org, region, "
                "name_prefix and delete_after fields for those settings."
            )
        return params

    def _get_client(self) -> Any:
        with self._client_lock:
            if self._client is None:
                kwargs: dict[str, Any] = {}
                if self.api_key is not None:
                    kwargs["api_key"] = self.api_key.get_secret_value()
                if self.region:
                    kwargs["region"] = self.region
                self._client = Boxd(**kwargs)
            return self._client

    def _command_timeout(self, timeout: float | None) -> float | None:
        if timeout is None or self.command_timeout is None:
            return timeout if timeout is not None else self.command_timeout
        return min(timeout, self.command_timeout)

    def _command_env(self, env: dict[str, str] | None) -> dict[str, str] | None:
        if not self.env:
            return env
        return {**self.env, **(env or {})}

    def _count_machine(self) -> None:
        """Count a machine before creating it, so parallel calls stay under the limit."""
        with self._count_lock:
            if (
                self.max_machines is not None
                and self._machines_created >= self.max_machines
            ):
                raise BoxdLimitError(
                    f"Reached this tool's limit of max_machines={self.max_machines}. "
                    "Do not retry."
                )
            self._machines_created += 1

    def _create_machine(self) -> str:
        params: dict[str, Any] = dict(self.create_params or {})
        if self.org:
            params["org"] = self.org
        if self.delete_after is not None:
            params["delete_after"] = self.delete_after
        name = f"{self.name_prefix}-{uuid.uuid4().hex[:8]}"
        client = self._get_client()
        self._count_machine()
        machine = client.machines.create(name, isolated=True, **params)
        try:
            client.machines.wait_until_ready(machine.id, timeout=self.ready_timeout)
        except BaseException:  # Ctrl-C too: nobody else knows this machine yet
            self._delete_machine(machine.id)
            raise
        return str(machine.id)

    def _acquire_machine(self) -> tuple[str, bool]:
        """Return (machine_id, delete_after_use)."""
        if self.machine_id:
            client = self._get_client()
            if str(client.machines.get(self.machine_id).status) == "stopped":
                client.machines.start(self.machine_id)
                client.machines.wait_until_ready(
                    self.machine_id, timeout=self.ready_timeout
                )
            return self.machine_id, False
        if self.persistent:
            with self._lock:
                if self._persistent_machine_id is None:
                    self._persistent_machine_id = self._create_machine()
                    if not self._cleanup_registered:
                        atexit.register(self.close)
                        self._cleanup_registered = True
                return self._persistent_machine_id, False
        return self._create_machine(), True

    def _delete_machine(self, machine_id: str) -> None:
        machines = self._get_client().machines
        try:
            machines.delete(machine_id)
        except NotFoundError:
            return  # already gone, for example through delete_after
        except Exception:
            logger.debug(
                "Retrying delete of boxd machine %s", machine_id, exc_info=True
            )
            try:
                machines.delete(machine_id)
            except NotFoundError:
                return
            except Exception:
                logger.warning(
                    "Could not delete boxd machine %s; delete it by hand.",
                    machine_id,
                    exc_info=True,
                )

    def close(self) -> None:
        """Delete the persistent machine, if this tool created one."""
        with self._lock:
            machine_id, self._persistent_machine_id = self._persistent_machine_id, None
        if machine_id is not None:
            self._delete_machine(machine_id)

    @property
    def active_machine_id(self) -> str | None:
        """The attached or persistent machine's id, to share it with another tool."""
        if self.machine_id:
            return self.machine_id
        with self._lock:
            return self._persistent_machine_id

    def _with_machine(self, work: Any) -> Any:
        """Run work(client, machine_id), clean up, and return errors as text."""
        try:
            machine_id, delete_after = self._acquire_machine()
        except Exception as exc:
            return _error(exc)
        try:
            return work(self._get_client(), machine_id)
        except Exception as exc:
            return _error(exc)
        finally:
            if delete_after:
                self._delete_machine(machine_id)


class BoxdCodeTool(BoxdBaseTool):
    """Opt-in and call limit for the tools that run code an agent wrote."""

    allow_exec: bool = Field(
        default=False,
        description="Must be True: the tool lets an agent run code in a machine you pay for.",
    )
    max_exec_calls: int | None = Field(
        default=100,
        ge=0,
        description=(
            "Commands this tool may run, failed ones included. After that it "
            "returns an error. None: no limit."
        ),
    )

    _exec_calls: int = PrivateAttr(default=0)

    @model_validator(mode="after")
    def _exec_is_opt_in(self) -> BoxdCodeTool:
        if not self.allow_exec:
            raise ValueError(
                f"{type(self).__name__} lets an agent run code in a boxd machine. "
                "Pass allow_exec=True to turn it on."
            )
        return self

    def _with_machine(self, work: Any) -> Any:
        with self._count_lock:
            if (
                self.max_exec_calls is not None
                and self._exec_calls >= self.max_exec_calls
            ):
                return _error(
                    BoxdLimitError(
                        "Reached this tool's limit of "
                        f"max_exec_calls={self.max_exec_calls}. Do not retry."
                    )
                )
            self._exec_calls += 1
        return super()._with_machine(work)


class BoxdExecInput(BaseModel):
    command: str = Field(..., description="Shell command to run in the machine.")
    cwd: str | None = Field(
        default=None, description="Working directory. Default /home/boxd."
    )
    env: dict[str, str] | None = Field(
        default=None, description="Environment variables for this command."
    )
    timeout: float | None = Field(
        default=None,
        gt=0,
        description="Seconds before the command is killed. The tool's own limit still applies.",
    )


class BoxdExecTool(BoxdCodeTool):
    name: str = "boxd_exec"
    description: str = (
        "Run a shell command in a boxd machine (an Ubuntu VM) and get its exit "
        "code, stdout and stderr. Use it for builds, package installs, git, or "
        "any command that should not run on the host."
    )
    args_schema: type[BaseModel] = BoxdExecInput

    def _run(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> Any:
        def work(client: Any, machine_id: str) -> dict[str, Any]:
            r = client.machines.exec(
                machine_id,
                command,
                env=self._command_env(env),
                cwd=cwd,
                timeout=self._command_timeout(timeout),
            )
            return {"exit_code": r.exit_code, "stdout": r.stdout, "stderr": r.stderr}

        return self._with_machine(work)


class BoxdPythonInput(BaseModel):
    code: str = Field(
        ..., description="Python source to run. Print what you want to see."
    )
    argv: list[str] | None = Field(
        default=None, description="Arguments for the script (sys.argv[1:])."
    )
    env: dict[str, str] | None = Field(
        default=None, description="Environment variables for the run."
    )
    timeout: float | None = Field(
        default=None,
        gt=0,
        description="Seconds before the run is killed. The tool's own limit still applies.",
    )


class BoxdPythonTool(BoxdCodeTool):
    name: str = "boxd_python"
    description: str = (
        "Run a block of Python in a boxd machine (an Ubuntu VM with python3) and "
        "get its exit code, stdout and stderr. Use it for calculations, data "
        "processing or scripts that should run isolated. Print the results."
    )
    args_schema: type[BaseModel] = BoxdPythonInput

    def _run(
        self,
        code: str,
        argv: list[str] | None = None,
        env: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> Any:
        def work(client: Any, machine_id: str) -> dict[str, Any]:
            script = f"/tmp/crewai-{uuid.uuid4().hex}.py"
            client.machines.fs.write(machine_id, script, code)
            try:
                r = client.machines.exec(
                    machine_id,
                    ["python3", script, *(argv or [])],
                    env=self._command_env(env),
                    timeout=self._command_timeout(timeout),
                )
            finally:
                try:
                    client.machines.fs.remove(machine_id, script)
                except Exception:
                    logger.debug("Could not remove %s", script, exc_info=True)
            return {"exit_code": r.exit_code, "stdout": r.stdout, "stderr": r.stderr}

        return self._with_machine(work)


FileAction = Literal[
    "read", "write", "append", "list", "delete", "mkdir", "info", "exists"
]


class BoxdFileInput(BaseModel):
    action: FileAction = Field(
        ...,
        description=(
            "'read' a file, 'write' (create or replace) a file, 'append' to a file, "
            "'list' a directory, 'delete' a path (directories need recursive=True), "
            "'mkdir' a directory with its parents, 'info' for metadata, 'exists'."
        ),
    )
    path: str = Field(..., description="Absolute path inside the machine.")
    content: str | None = Field(
        default=None,
        description=(
            "Content for 'write' or 'append'. For large files, write an empty file "
            "and send the body in 'append' calls of about 4 KB."
        ),
    )
    binary: bool = Field(
        default=False,
        description="'write'/'append': content is base64. 'read': return base64.",
    )
    recursive: bool = Field(
        default=False, description="'delete': remove a directory and its contents."
    )
    depth: int = Field(
        default=1,
        ge=1,
        le=MAX_LIST_DEPTH,
        description=f"'list': how many levels to recurse, at most {MAX_LIST_DEPTH}.",
    )

    @model_validator(mode="after")
    def _append_needs_content(self) -> BoxdFileInput:
        if self.action == "append" and self.content is None:
            raise ValueError("action='append' requires 'content'.")
        return self


def _payload(content: str, binary: bool) -> bytes:
    if not binary:
        return content.encode("utf-8")
    try:
        return base64.b64decode(content, validate=True)
    except binascii.Error as exc:
        raise ValueError(f"binary=True needs valid base64 content: {exc}") from exc


def _entry(e: Any) -> dict[str, Any]:
    return {
        "name": e.name,
        "path": e.path,
        "type": e.type,
        "size": e.size,
        "mode": oct(e.mode),
        "modified_time": datetime.fromtimestamp(
            e.mtime_ns / 1e9, tz=timezone.utc
        ).isoformat(),
        "symlink_target": e.symlink_target,
    }


class BoxdFileTool(BoxdBaseTool):
    name: str = "boxd_files"
    description: str = (
        "Read, write, append, list, delete, mkdir, stat or check files in a boxd "
        "machine. Most useful with a persistent or attached machine, so files "
        "stay between calls."
    )
    args_schema: type[BaseModel] = BoxdFileInput

    def _run(
        self,
        action: FileAction,
        path: str,
        content: str | None = None,
        binary: bool = False,
        recursive: bool = False,
        depth: int = 1,
    ) -> Any:
        try:
            payload = _payload(content or "", binary)
        except ValueError as exc:
            return _error(exc)

        def work(client: Any, machine_id: str) -> dict[str, Any]:
            fs = client.machines.fs
            if action == "read":
                data: bytes = fs.read(machine_id, path)
                if not binary:
                    try:
                        return {
                            "path": path,
                            "encoding": "utf-8",
                            "content": data.decode("utf-8"),
                        }
                    except UnicodeDecodeError:
                        pass
                result = {
                    "path": path,
                    "encoding": "base64",
                    "content": base64.b64encode(data).decode("ascii"),
                }
                if not binary:
                    result["note"] = "File was not valid utf-8; returned as base64."
                return result
            if action == "write":
                fs.write(machine_id, path, payload)
                return {"status": "written", "path": path, "bytes": len(payload)}
            if action == "append":
                return self._append(client, machine_id, path, payload)
            if action == "list":
                return self._list(fs, machine_id, path, depth)
            if action == "delete":
                fs.remove(machine_id, path, recursive=recursive)
                return {"status": "deleted", "path": path}
            if action == "mkdir":
                fs.mkdir(machine_id, path)
                return {"status": "created", "path": path}
            if action == "info":
                return _entry(fs.stat(machine_id, path))
            if action == "exists":
                return {"path": path, "exists": bool(fs.exists(machine_id, path))}
            raise ValueError(f"Unknown action: {action}")

        return self._with_machine(work)

    @staticmethod
    def _list(fs: Any, machine_id: str, path: str, depth: int) -> dict[str, Any]:
        entries: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        level = [path]
        for current_depth in range(min(depth, MAX_LIST_DEPTH)):
            if not level:
                break
            nxt: list[str] = []
            for directory in level:
                try:
                    listing = fs.list(machine_id, directory)
                except OSError as exc:
                    if current_depth == 0:
                        raise
                    errors.append({"path": directory, "error": str(exc)})
                    continue
                for e in listing:
                    if len(entries) == MAX_LIST_ENTRIES:
                        return {
                            "path": path,
                            "entries": entries,
                            "errors": errors,
                            "truncated": True,
                        }
                    entries.append(_entry(e))
                    if e.type == "directory":
                        nxt.append(e.path)
            level = nxt
        return {"path": path, "entries": entries, "errors": errors, "truncated": False}

    @staticmethod
    def _append(
        client: Any, machine_id: str, path: str, chunk: bytes
    ) -> dict[str, Any]:
        parent = posixpath.dirname(path)
        if parent and parent not in ("/", "."):
            client.machines.fs.mkdir(machine_id, parent)
        # Appending on the machine keeps each call O(chunk) instead of
        # downloading and re-uploading the whole file.
        temp = f"/tmp/.crewai-append-{uuid.uuid4().hex}"
        client.machines.fs.write(machine_id, temp, chunk)
        q = shlex.quote(temp)
        try:
            r = client.machines.exec(
                machine_id,
                f"cat {q} >> {shlex.quote(path)}; rc=$?; rm -f {q}; exit $rc",
                timeout=60,
            )
        except Exception:
            try:
                client.machines.fs.remove(machine_id, temp)
            except Exception:
                logger.debug("Could not remove %s", temp, exc_info=True)
            raise
        if r.exit_code != 0:
            raise RuntimeError(
                f"append failed with exit code {r.exit_code}: {r.stderr}"
            )
        return {
            "status": "appended",
            "path": path,
            "appended_bytes": len(chunk),
            "total_bytes": client.machines.fs.stat(machine_id, path).size,
        }
