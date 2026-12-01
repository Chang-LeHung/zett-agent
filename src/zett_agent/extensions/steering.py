"""Urgent user input consumed at model/tool completion boundaries."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Lock
from typing import TYPE_CHECKING

from ..exceptions import AgentProtocolError
from ..messages import UserMessage
from .base import AgentExtension
from .events import ExtensionEvent, SteeringMessageEvent
from .external import ExternalEvent

if TYPE_CHECKING:
    from ..agent import AgentRunConfig, AgentRunContext

STEERING_MESSAGE_EVENT_NAME = "steering_message"


@dataclass(slots=True)
class _Inbox:
    context: AgentRunContext
    messages: deque[UserMessage] = field(default_factory=deque)
    accepting: bool = True


class SteeringExtension(AgentExtension):
    """Agent-owned urgent user inbox, checked after each model and tool call.

    Steering replaces the continuation of the current task. It does not cancel
    an in-flight model or tool. Unexecuted tool calls receive explicit skipped
    results before the new user message is appended. Internal messages remain
    queued until steering has been answered. No internal-message quota applies.
    By default all messages waiting at a boundary are reserved together in arrival
    order; ``AgentRunConfig.steering_mode="one"`` reserves only the oldest message.
    Every reserved message keeps its own content, metadata and lifecycle events.
    The runtime uses :meth:`take_batch` and :meth:`select_next_batch`;
    :meth:`take` and :meth:`select_next` always reserve only one message,
    independent of the configured policy.

    Examples:
        Usage::

            agent.emit_external_event(
                ExternalEvent("steering_message", {"content": "Stop editing; explain first."}),
                config=AgentRunConfig(session_id="s1"),
            )

            await context.publish(SteeringMessageEvent(UserMessage(content="Inspect another file.")))
    """

    def __init__(self) -> None:
        self._inboxes: dict[AgentRunContext, _Inbox] = {}
        self._lock = Lock()

    def open(self, context: AgentRunContext) -> None:
        """Initialize request-local routing before extension hooks run."""
        with self._lock:
            if context in self._inboxes:
                raise AgentProtocolError("Steering inbox is already active")
            self._inboxes[context] = _Inbox(context)

    def close(self, context: AgentRunContext) -> None:
        """Clear routing and messages on every request exit."""
        with self._lock:
            self._inboxes.pop(context, None)

    def accept(self, config: AgentRunConfig | None, event: ExternalEvent) -> bool:
        """Route external text by session and optional request ID, from any thread."""
        if event.name != STEERING_MESSAGE_EVENT_NAME:
            return False
        if config is None:
            return False
        session_id = config.session_id
        request_id = config.request_id
        message = event.payload.get("message")
        content = event.payload.get("content")
        if not isinstance(session_id, str) or not session_id.strip():
            return False
        if request_id is not None and (not isinstance(request_id, str) or not request_id.strip()):
            return False
        if isinstance(message, UserMessage):
            if not message.text and not message.parts:
                return False
            accepted = message
        elif isinstance(content, str) and content.strip():
            accepted = UserMessage(content=content)
        else:
            return False
        with self._lock:
            matches = [
                inbox
                for inbox in self._inboxes.values()
                if inbox.accepting
                and inbox.context.session_id == session_id
                and (request_id is None or inbox.context.config.request_id == request_id)
            ]
            if len(matches) != 1:
                return False
            matches[0].messages.append(accepted)
            return True

    async def on_event(self, context: AgentRunContext, event: ExtensionEvent) -> None:
        """Receive typed user input, including multimodal UserMessages."""
        if isinstance(event, SteeringMessageEvent):
            with self._lock:
                inbox = self._inboxes.get(context)
                if inbox is None or not inbox.accepting:
                    raise AgentProtocolError("Steering inbox is closed")
                inbox.messages.append(event.message)

    @staticmethod
    def _take_batch(inbox: _Inbox) -> tuple[UserMessage, ...]:
        """Reserve one snapshot under the caller's lock, preserving arrival order."""
        count = len(inbox.messages) if inbox.context.config.steering_mode == "all" else min(1, len(inbox.messages))
        return tuple(inbox.messages.popleft() for _ in range(count))

    def take(self, context: AgentRunContext) -> UserMessage | None:
        """Poll one message, independent of batching policy, without closing an empty inbox."""
        with self._lock:
            inbox = self._inboxes[context]
            return inbox.messages.popleft() if inbox.messages else None

    def select_next(self, context: AgentRunContext, reserve_other_input: Callable[[], bool]) -> UserMessage | None:
        """Reserve one message or atomically close an idle inbox, independent of batching policy.

        The callback runs under the steering lock; see :meth:`select_next_batch`
        for its contract. It must not call back into steering or invoke hooks.
        """
        with self._lock:
            inbox = self._inboxes[context]
            if inbox.messages:
                return inbox.messages.popleft()
            if not reserve_other_input():
                inbox.accepting = False
            return None

    def take_batch(self, context: AgentRunContext) -> tuple[UserMessage, ...]:
        """Poll a batch after a model/tool call without closing an empty inbox."""
        with self._lock:
            return self._take_batch(self._inboxes[context])

    def select_next_batch(
        self, context: AgentRunContext, reserve_other_input: Callable[[], bool]
    ) -> tuple[UserMessage, ...]:
        """Return only steering input; atomically close when no input remains.

        The caller owns other input and reserves it through a synchronous
        callback, returning True when it has work to process. No other message
        type enters or leaves this extension. The callback must not call back
        into steering or invoke hooks: the steering lock is held throughout
        selection so an accepted message cannot be lost at request completion.
        """
        with self._lock:
            inbox = self._inboxes[context]
            if inbox.messages:
                return self._take_batch(inbox)
            if not reserve_other_input():
                inbox.accepting = False
            return ()
