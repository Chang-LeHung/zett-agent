"""Calling the extensions: one lifecycle point at a time, and as middleware around a model call."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from ..model import AgentModel, ModelEvent, ModelRequest
from .contract import AgentContract, mixin_api

if TYPE_CHECKING:
    from ..agent import AgentRunContext
    from ..extensions.base import AgentExtension, ModelRequestNext
    from ..extensions.internal_message import InternalMessageExtension
    from ..extensions.steering import SteeringExtension


class ExtensionHooksMixin(AgentContract):
    """Own the extension list and every way the runtime calls into it."""

    @staticmethod
    @mixin_api
    def _assemble_extensions(
        extensions: Sequence[AgentExtension] | None,
    ) -> tuple[tuple[AgentExtension, ...], InternalMessageExtension, SteeringExtension]:
        """Validate the caller's extensions, add the built-ins, and order them by priority.

        Returns the ordered extensions and the two built-ins the runtime talks to directly. A caller
        may not supply either built-in, and every name, built-ins included, must be unique.
        """
        from ..extensions.internal_message import InternalMessageExtension
        from ..extensions.memory import InMemoryMessageAccumulator
        from ..extensions.steering import SteeringExtension
        from ..extensions.tool_guidelines import ToolGuidelinesExtension

        configured = list(
            (InMemoryMessageAccumulator(), ToolGuidelinesExtension()) if extensions is None else tuple(extensions)
        )
        if any(isinstance(extension, InternalMessageExtension) for extension in configured):
            raise ValueError("InternalMessageExtension is an Agent built-in and cannot be supplied in extensions")
        internal = InternalMessageExtension()
        configured.append(internal)
        if any(isinstance(extension, SteeringExtension) for extension in configured):
            raise ValueError("SteeringExtension is an Agent built-in and cannot be supplied in extensions")
        steering = SteeringExtension()
        configured.append(steering)
        names: set[str] = set()
        for extension in configured:
            name = extension.name
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Extension name must be a non-empty string")
            if name in names:
                raise ValueError(f"Duplicate extension name: {name!r}")
            names.add(name)
        # Python's sort is stable, so extensions sharing a priority preserve the caller's
        # registration order. Lifecycle and middleware paths both use the resulting tuple, giving
        # extensions one shared and predictable ordering.
        return tuple(sorted(configured, key=lambda extension: extension.priority)), internal, steering

    @mixin_api
    async def _broadcast(self, hook: str, context: AgentRunContext, *arguments: Any) -> None:
        """Call one lifecycle hook, such as ``"before_run"``, on every extension in priority order.

        An extension that keeps the hook's default implementation is skipped, because
        that default does nothing. An error from one extension stops the broadcast and
        propagates; the extensions after it are not called, and work already done is not
        rolled back.
        """
        from ..extensions.base import _overrides_hook

        for extension in self.extensions:
            if _overrides_hook(extension, hook):
                await getattr(extension, hook)(context, *arguments)

    @mixin_api
    def _stream_model_with_middleware(
        self,
        context: AgentRunContext,
        request: ModelRequest,
        model: AgentModel,
    ) -> AsyncIterator[ModelEvent]:
        """Build one request middleware chain with registration order outside-in.

        Only extensions that override ``on_model_request`` wrap the request: the default
        middleware is a transparent pass-through, so including it would add one async
        generator layer per streamed event for no effect.
        """
        from ..extensions.base import _overrides_hook

        def send(current: ModelRequest) -> AsyncIterator[ModelEvent]:
            # Middleware can supply schemas independently of the live registry.
            # Apply request-local denials at the actual provider boundary too.
            banned = context._banned_tool_names
            if banned:
                for name in banned:
                    context.tools.pop(name, None)
                tools = tuple(tool for tool in current.tools if tool.name not in banned)
                choice = current.tool_choice
                if choice in banned:
                    # A plain named choice is ambiguous across providers when a
                    # hosted tool has the same name. Keep hosted definitions,
                    # but do not force a choice that could select a banned function.
                    choice = None
                if len(tools) != len(current.tools) or choice != current.tool_choice:
                    current = replace(current, tools=tools, tool_choice=choice)
            return model.stream(current)

        call_next: ModelRequestNext = send
        for extension in reversed(self.extensions):
            if not _overrides_hook(extension, "on_model_request"):
                continue
            inner = call_next

            def wrapped(
                next_request: ModelRequest,
                *,
                hook: AgentExtension = extension,
                next_handler: ModelRequestNext = inner,
            ) -> AsyncIterator[ModelEvent]:
                return hook.on_model_request(context, next_request, next_handler)

            call_next = wrapped
        return call_next(request)
