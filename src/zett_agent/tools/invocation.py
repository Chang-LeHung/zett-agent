"""Shared handler middleware for model calls and Python tool composition."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from typing import TYPE_CHECKING

from .base import AgentTool, ToolResult

if TYPE_CHECKING:
    from ..agent import AgentRunContext
    from ..extensions.base import AgentExtension, ToolCallNext
    from ..messages import ToolCall


_DISPATCH_GUARDS: ContextVar[tuple[tuple[ToolCall, Callable[[], None]], ...]] = ContextVar(
    "zett_tool_dispatch_guards", default=()
)


@contextmanager
def _guard_tool_dispatch(call: ToolCall, check: Callable[[], None]) -> Iterator[None]:
    """Run a middleware check immediately before dispatching its exact call."""
    token = _DISPATCH_GUARDS.set((*_DISPATCH_GUARDS.get(), (call, check)))
    try:
        yield
    finally:
        _DISPATCH_GUARDS.reset(token)


async def invoke_tool(
    context: AgentRunContext, call: ToolCall, registered: AgentTool, *, refresh_registration: bool = True
) -> ToolResult:
    """Execute handler middleware without emitting events or serializing results.

    Lifecycle hooks, invocation identity, scheduling, and result persistence
    belong to the caller. Composed tools receive the raw Python result.
    Set refresh_registration=False when the supplied invocation boundary already
    resolves the live registry itself; this preserves nested harness checks even
    when base registrations are intentionally left unwrapped.
    """
    from ..extensions.base import _overrides_hook

    if registered._normalize_arguments is not None:
        # Normalize valid fields independently. Middleware can repair or reject invalid ones.
        arguments = registered._normalize_arguments(call.arguments, allow_invalid=True)
        # Isolate top-level edits without copying arbitrary Python argument values.
        call = replace(call, arguments=dict(arguments))

    async def invoke_handler() -> ToolResult:
        for guarded_call, check in _DISPATCH_GUARDS.get():
            if guarded_call is call:
                check()
        # Hooks/middleware can replace a registration before dispatch. Prefer
        # its current wrapper. If removed, keep the original invocation boundary:
        # harness wrappers report unloaded/policy-removed tools explicitly.
        current = context.tools.get(call.name, registered) if refresh_registration else registered
        return await current(call.arguments)

    call_next: ToolCallNext = invoke_handler
    for extension in reversed(context.extensions):
        if not _overrides_hook(extension, "on_tool_call"):
            continue
        inner = call_next

        async def wrapped(*, hook: AgentExtension = extension, next_handler: ToolCallNext = inner) -> ToolResult:
            return await hook.on_tool_call(context, call, next_handler)

        call_next = wrapped
    return await call_next()
