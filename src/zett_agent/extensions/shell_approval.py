"""Require external approval before executing shell tool calls."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Literal, Protocol

from .._compat import StrEnum, TypeAliasType
from ..agent import AgentRunContext
from ..events import AgentEvent, AgentEventType
from ..messages import ToolCall
from ..tools.base import ToolResult
from ..tools.invocation import _guard_tool_dispatch
from .external import ExternalEventExtension

SHELL_APPROVAL_TOOL_NAME = "bash"
SHELL_APPROVAL_EVENT_NAME = "shell_approval_requested"
SHELL_APPROVAL_RESPONSE_EVENT_NAME = "shell_approval_response"

ShellCommandNext = TypeAliasType("ShellCommandNext", Callable[[], Awaitable[ToolResult]])


class ShellApprovalMode(StrEnum):
    """Persisted approval policy for one Agent session."""

    REVIEW = "review"
    ALLOW_ALL = "allow_all"


class ShellApprovalStorage(Protocol):
    """Persistence boundary for session policy and remembered commands."""

    async def get_session_mode(self, session_id: str) -> ShellApprovalMode:
        """Return the persisted approval policy for one session."""
        ...

    async def set_session_mode(self, session_id: str, mode: ShellApprovalMode) -> None:
        """Persist the approval policy for one session."""

    async def clear_session_mode(self, session_id: str) -> None:
        """Remove the persisted approval policy for one session."""

    async def is_allowed(self, session_id: str, command: str, work_dir: str | None = None) -> bool:
        """Return whether one session permits execution of one exact command in one directory.

        ``work_dir`` is the directory the call named, or ``None`` when it runs in the working directory. It is
        part of the question: the same command string can act on a different tree through it.

        It is the text the call named, not the path it resolves to, so ``sub``, ``./sub`` and a symbolic link are
        three keys for one place. An entry stored before ``work_dir`` existed was approved for the working
        directory, so it does not cover a call that names one.
        """

    async def allow_command(self, command: str, work_dir: str | None = None) -> None:
        """Persist one command, and the directory it may run in, in the allowlist."""


@dataclass(frozen=True, slots=True)
class ShellApprovalResponse:
    """External decision for one pending shell command.

    Args:
        decision: ``"execute"`` runs the command; ``"abort"`` refuses it.
        remember: Whether the command should join this session's allowlist.
    """

    decision: Literal["execute", "abort"]
    remember: bool = False

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> ShellApprovalResponse:
        """Validate one external response payload; unknown keys are ignored."""
        decision = payload.get("decision")
        if decision not in ("execute", "abort"):
            raise ValueError(f"Unsupported shell approval decision: {decision!r}")
        remember = payload.get("remember", False)
        if not isinstance(remember, bool):
            raise ValueError("Shell approval 'remember' must be a boolean")
        return cls(decision=decision, remember=remember)


class ShellCommandAborted(RuntimeError):
    """Raised into normal tool failure handling when the user aborts a command."""


class ShellApprovalRequestedEvent(AgentEvent):
    """CUSTOM event asking a UI to approve or abort one shell command."""

    __slots__ = ()

    def __init__(
        self,
        session_id: str,
        call: ToolCall,
        *,
        command: str,
        work_dir: str | None = None,
        timeout_seconds: int,
        remember_supported: bool,
    ) -> None:
        super().__init__(
            AgentEventType.CUSTOM,
            session_id=session_id,
            tool_calls=[call],
            name=SHELL_APPROVAL_EVENT_NAME,
            payload={
                "session_id": session_id,
                "tool_call_id": call.id,
                "command": command,
                "work_dir": work_dir,
                "timeout_seconds": timeout_seconds,
                "remember_supported": remember_supported,
                "response_event": SHELL_APPROVAL_RESPONSE_EVENT_NAME,
            },
        )


class ShellApprovalExtension(ExternalEventExtension):
    """Intercept bash and pause until a trusted external decision arrives.

    Multiple shell calls may wait concurrently. Each response is correlated by
    its own tool-call ID, so approving one call releases that call immediately
    without waiting for the others.
    """

    def __init__(self, storage: ShellApprovalStorage | None = None, *, enabled: bool = True) -> None:
        super().__init__(
            response_event_name=SHELL_APPROVAL_RESPONSE_EVENT_NAME,
            correlation_field="tool_call_id",
        )
        self.storage = storage
        self.enabled = enabled

    async def on_tool_call(
        self,
        context: AgentRunContext,
        call: ToolCall,
        call_next: ShellCommandNext,
    ) -> ToolResult:
        """Approve one shell call, then execute it or raise a normal tool failure."""
        if not self.enabled or call.name != SHELL_APPROVAL_TOOL_NAME:
            return await call_next()
        fields = ("command", "work_dir", "timeout_seconds")
        approved = {name: call.arguments[name] for name in fields if name in call.arguments}
        registered = context.tools.get(call.name)

        def check_approval() -> None:
            current = {name: call.arguments[name] for name in fields if name in call.arguments}
            if (
                current.keys() != approved.keys()
                or any(
                    type(value) is not type(approved[name]) or value != approved[name]
                    for name, value in current.items()
                )
                or context.tools.get(call.name) is not registered
            ):
                raise ShellCommandAborted("Shell command or arguments changed after approval; submit a new call")

        async def dispatch_approved() -> ToolResult:
            with _guard_tool_dispatch(call, check_approval):
                return await call_next()

        command = call.arguments.get("command")
        if not isinstance(command, str) or not command.strip():
            return await dispatch_approved()
        command = command.strip()
        work_dir = call.arguments.get("work_dir")
        if not isinstance(work_dir, str) or not work_dir.strip():
            work_dir = None
        else:
            work_dir = work_dir.strip()
        if self.storage is not None and await self.storage.is_allowed(context.session_id, command, work_dir):
            return await dispatch_approved()

        default_timeout = 30
        if registered is not None:
            default_timeout = (
                registered.parameters.get("properties", {}).get("timeout_seconds", {}).get("default", default_timeout)
            )
        arguments = call.arguments
        if registered is not None and registered._normalize_arguments is not None:
            # An outer middleware may have changed the value since invocation began.
            timeout_seconds = registered._normalize_arguments(arguments).get("timeout_seconds", default_timeout)
        else:
            timeout_seconds = arguments.get("timeout_seconds", default_timeout)
        if not isinstance(timeout_seconds, int):
            timeout_seconds = default_timeout if isinstance(default_timeout, int) else 30
        async with self._wait_for_external_event(context, call.id):
            await context.emit(
                ShellApprovalRequestedEvent(
                    context.session_id,
                    call,
                    command=command,
                    work_dir=work_dir,
                    timeout_seconds=timeout_seconds,
                    remember_supported=self.storage is not None,
                )
            )
        event = self._take_external_event(context)
        try:
            response = ShellApprovalResponse.from_payload(event.payload)
        except ValueError as error:
            raise ValueError("Invalid shell approval response") from error
        if response.decision == "abort":
            raise ShellCommandAborted(f"Shell command aborted by user: {command}")
        if response.remember:
            if self.storage is None:
                raise ValueError("Shell approval storage is not configured")
            await self.storage.allow_command(command, work_dir)
        return await dispatch_approved()
