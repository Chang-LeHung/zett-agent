"""Shell approval event, allowlist, execution, and abort behavior."""

import asyncio

import pytest

from zett_agent._compat import timeout
from zett_agent.agent import (
    Agent,
    AgentRunConfig,
    AgentRunContext,
)
from zett_agent.extensions.base import AgentExtension
from zett_agent.extensions.external import ExternalEvent
from zett_agent.extensions.shell_approval import (
    SHELL_APPROVAL_EVENT_NAME,
    SHELL_APPROVAL_RESPONSE_EVENT_NAME,
    ShellApprovalExtension,
    ShellApprovalMode,
    ShellApprovalResponse,
)
from zett_agent.messages import (
    AssistantMessage,
    ToolCall,
    ToolMessage,
)
from zett_agent.model import (
    ModelEvent,
    ModelResponse,
)
from zett_agent.tools.base import tool
from zett_agent.tools.shell import bash as builtin_bash


class ShellModel:
    def __init__(self, command: str = "printf approved", work_dir: str | None = None) -> None:
        self.command = command
        self.work_dir = work_dir
        self.requests = []

    async def stream(self, request):
        self.requests.append(request)
        arguments = {"command": self.command}
        if self.work_dir is not None:
            arguments["work_dir"] = self.work_dir
        message = (
            AssistantMessage(tool_calls=(ToolCall("shell-1", "bash", arguments),))
            if len(self.requests) == 1
            else AssistantMessage(content="finished")
        )
        yield ModelEvent.completed(ModelResponse(message))


class FakeShellTool(AgentExtension):
    def __init__(self) -> None:
        self.commands: list[str] = []

    async def on_tool(self, context: AgentRunContext) -> None:
        @tool(name="bash")
        async def bash(command: str, work_dir: str | None = None, timeout_seconds: int = 30) -> str:
            """Run a test shell command.

            Args:
                command: What to run.
                work_dir: Where to run it.
                timeout_seconds: How long it may take.

            Guidelines:
                - Test only.
            """
            _ = (work_dir, timeout_seconds)
            self.commands.append(command)
            return f"ran: {command}"

        context.register_tool(bash)


class ParallelShellModel:
    def __init__(self) -> None:
        self.requests = []

    async def stream(self, request):
        self.requests.append(request)
        message = (
            AssistantMessage(
                tool_calls=(
                    ToolCall("shell-1", "bash", {"command": "first"}),
                    ToolCall("shell-2", "bash", {"command": "second"}),
                )
            )
            if len(self.requests) == 1
            else AssistantMessage(content="finished")
        )
        yield ModelEvent.completed(ModelResponse(message))


class SequentialShellModel:
    def __init__(self) -> None:
        self.requests = []

    async def stream(self, request):
        self.requests.append(request)
        if len(self.requests) == 1:
            message = AssistantMessage(tool_calls=(ToolCall("shell-1", "bash", {"command": "first"}),))
        elif len(self.requests) == 2:
            message = AssistantMessage(tool_calls=(ToolCall("shell-2", "bash", {"command": "second"}),))
        else:
            message = AssistantMessage(content="finished")
        yield ModelEvent.completed(ModelResponse(message))


class MemoryShellApprovalStorage:
    def __init__(self, allowed: set[str] | None = None) -> None:
        # A remembered command is the command and the directory it may run in; None is the working directory.
        self.allowed: set[tuple[str, str | None]] = {(command, None) for command in allowed or ()}
        self.modes: dict[str, ShellApprovalMode] = {}

    async def get_session_mode(self, session_id: str) -> ShellApprovalMode:
        return self.modes.get(session_id, ShellApprovalMode.REVIEW)

    async def set_session_mode(self, session_id: str, mode: ShellApprovalMode) -> None:
        self.modes[session_id] = mode

    async def clear_session_mode(self, session_id: str) -> None:
        self.modes.pop(session_id, None)

    async def is_allowed(self, session_id: str, command: str, work_dir: str | None = None) -> bool:
        if self.modes.get(session_id) is ShellApprovalMode.ALLOW_ALL:
            return True
        return (command, work_dir) in self.allowed

    async def allow_command(self, command: str, work_dir: str | None = None) -> None:
        self.allowed.add((command, work_dir))


async def test_shell_approval_storage_allowlist_bypasses_ui() -> None:
    storage = MemoryShellApprovalStorage({"printf approved"})
    shell = FakeShellTool()
    model = ShellModel()
    agent = await Agent.create(
        model,
        config=AgentRunConfig("allowed"),
        extensions=[ShellApprovalExtension(storage), shell],
    )

    events = [event async for event in agent.stream("run")]

    assert shell.commands == ["printf approved"]
    assert all(event.name != SHELL_APPROVAL_EVENT_NAME for event in events)


async def test_disabled_shell_approval_allows_commands_without_events() -> None:
    storage = MemoryShellApprovalStorage()
    shell = FakeShellTool()
    model = ShellModel()
    agent = await Agent.create(
        model,
        config=AgentRunConfig("allow-all"),
        extensions=[ShellApprovalExtension(storage, enabled=False), shell],
    )

    events = [event async for event in agent.stream("run")]

    assert shell.commands == ["printf approved"]
    assert all(event.name != SHELL_APPROVAL_EVENT_NAME for event in events)


async def test_session_allow_all_bypasses_shell_approval() -> None:
    storage = MemoryShellApprovalStorage()
    await storage.set_session_mode("allow-all-session", ShellApprovalMode.ALLOW_ALL)
    shell = FakeShellTool()
    model = ShellModel()
    agent = await Agent.create(
        model,
        config=AgentRunConfig("allow-all-session"),
        extensions=[ShellApprovalExtension(storage), shell],
    )

    events = [event async for event in agent.stream("run")]

    assert shell.commands == ["printf approved"]
    assert all(event.name != SHELL_APPROVAL_EVENT_NAME for event in events)


async def test_shell_approval_execute_and_remember() -> None:
    storage = MemoryShellApprovalStorage()
    shell = FakeShellTool()
    model = ShellModel()
    config = AgentRunConfig("execute")
    agent = await Agent.create(
        model,
        config=config,
        extensions=[ShellApprovalExtension(storage), shell],
    )
    events = []
    approved = asyncio.Event()

    async def consume() -> None:
        async for event in agent.stream("run"):
            events.append(event)
            if event.name == SHELL_APPROVAL_EVENT_NAME:
                approved.set()

    task = asyncio.create_task(consume())
    await asyncio.wait_for(approved.wait(), timeout=1)
    request = next(event for event in events if event.name == SHELL_APPROVAL_EVENT_NAME)
    assert request.payload["command"] == "printf approved"
    assert request.payload["remember_supported"] is True
    assert agent.emit_external_event(
        ExternalEvent(
            SHELL_APPROVAL_RESPONSE_EVENT_NAME,
            {"tool_call_id": "shell-1", "decision": "execute", "remember": True},
        ),
        config=config,
    ) == ["ShellApprovalExtension"]
    await asyncio.wait_for(task, timeout=1)

    assert shell.commands == ["printf approved"]
    assert storage.allowed == {("printf approved", None)}
    result = next(message for message in model.requests[1].messages if isinstance(message, ToolMessage))
    assert result.success is True


@pytest.mark.parametrize(
    ("requested", "override", "effective", "approval_first"),
    [
        (None, None, 60, False),
        ("650.9", None, 600, False),
        (-10, None, 1, False),
        (42, "650.9", 600, False),
        ("invalid", "31.5", 31, False),
        (42, "650.9", 600, True),
    ],
)
async def test_shell_approval_uses_effective_timeout(
    monkeypatch, requested, override, effective, approval_first
) -> None:
    class TimedShellModel(ShellModel):
        async def stream(self, request):
            async for event in super().stream(request):
                if len(self.requests) == 1 and requested is not None:
                    event.response.message.tool_calls[0].arguments["timeout_seconds"] = requested
                yield event

    class OverrideTimeout(AgentExtension):
        async def on_tool_call(self, context, call, call_next):
            if requested is not None:
                assert call.arguments["timeout_seconds"] == (requested if override is not None else effective)
            if override is not None:
                call.arguments["timeout_seconds"] = override
            return await call_next()

    executed = []

    async def run(command, timeout_seconds, directory):
        executed.append(timeout_seconds)
        return "approved"

    monkeypatch.setattr("zett_agent.tools.shell.run_command", run)
    model = TimedShellModel()
    config = AgentRunConfig("effective-timeout")
    extensions = [OverrideTimeout(), ShellApprovalExtension()]
    if approval_first:
        extensions.reverse()
    agent = await Agent.create(model, config=config, tools=[builtin_bash], extensions=extensions)

    async with timeout(2):
        async for event in agent.stream("run"):
            if event.name == SHELL_APPROVAL_EVENT_NAME:
                assert event.payload["timeout_seconds"] == (requested if approval_first and override else effective)
                assert executed == []
                agent.emit_external_event(
                    ExternalEvent(
                        SHELL_APPROVAL_RESPONSE_EVENT_NAME, {"tool_call_id": "shell-1", "decision": "execute"}
                    ),
                    config=config,
                )

    if approval_first and override is not None:
        assert executed == []
        result = next(message for message in model.requests[1].messages if isinstance(message, ToolMessage))
        assert not result.success
        assert "changed after approval" in result.content
    else:
        assert executed == [effective]
    message = next(message for message in model.requests[1].messages if isinstance(message, AssistantMessage))
    assert message.tool_calls[0].arguments.get("timeout_seconds") == requested


async def test_shell_approval_abort_becomes_failed_tool_result() -> None:
    storage = MemoryShellApprovalStorage()
    shell = FakeShellTool()
    model = ShellModel("rm -rf /tmp/example")
    config = AgentRunConfig("abort")
    agent = await Agent.create(
        model,
        config=config,
        extensions=[ShellApprovalExtension(storage), shell],
    )
    events = []
    ready = asyncio.Event()

    async def consume() -> None:
        async for event in agent.stream("run"):
            events.append(event)
            if event.name == SHELL_APPROVAL_EVENT_NAME:
                ready.set()

    task = asyncio.create_task(consume())
    await asyncio.wait_for(ready.wait(), timeout=1)
    agent.emit_external_event(
        ExternalEvent(
            SHELL_APPROVAL_RESPONSE_EVENT_NAME,
            {"tool_call_id": "shell-1", "decision": "abort"},
        ),
        config=config,
    )
    await asyncio.wait_for(task, timeout=1)

    assert shell.commands == []
    result = next(message for message in model.requests[1].messages if isinstance(message, ToolMessage))
    assert result.success is False
    assert "aborted by user" in str(result.content)


async def test_parallel_shell_calls_execute_as_each_approval_arrives() -> None:
    storage = MemoryShellApprovalStorage()
    shell = FakeShellTool()
    model = ParallelShellModel()
    config = AgentRunConfig("parallel-approvals")
    agent = await Agent.create(
        model,
        config=config,
        extensions=[ShellApprovalExtension(storage), shell],
    )
    events = []
    both_ready = asyncio.Event()

    async def consume() -> None:
        async for event in agent.stream("run"):
            events.append(event)
            approvals = [item for item in events if item.name == SHELL_APPROVAL_EVENT_NAME]
            if len(approvals) == 2:
                both_ready.set()

    task = asyncio.create_task(consume())
    await asyncio.wait_for(both_ready.wait(), timeout=1)
    approvals = [item for item in events if item.name == SHELL_APPROVAL_EVENT_NAME]
    first = next(item for item in approvals if item.payload["command"] == "first")
    second = next(item for item in approvals if item.payload["command"] == "second")

    agent.emit_external_event(
        ExternalEvent(
            SHELL_APPROVAL_RESPONSE_EVENT_NAME,
            {"tool_call_id": second.payload["tool_call_id"], "decision": "execute"},
        ),
        config=config,
    )
    await wait_until(lambda: shell.commands == ["second"])
    assert shell.commands == ["second"]

    agent.emit_external_event(
        ExternalEvent(
            SHELL_APPROVAL_RESPONSE_EVENT_NAME,
            {"tool_call_id": first.payload["tool_call_id"], "decision": "execute"},
        ),
        config=config,
    )
    await asyncio.wait_for(task, timeout=1)

    assert shell.commands == ["second", "first"]


async def test_session_mode_change_applies_during_active_run() -> None:
    storage = MemoryShellApprovalStorage()
    shell = FakeShellTool()
    model = SequentialShellModel()
    config = AgentRunConfig("dynamic-mode")
    agent = await Agent.create(
        model,
        config=config,
        extensions=[ShellApprovalExtension(storage), shell],
    )
    events = []
    first_waiting = asyncio.Event()

    async def consume() -> None:
        async for event in agent.stream("run"):
            events.append(event)
            if event.name == SHELL_APPROVAL_EVENT_NAME:
                first_waiting.set()

    task = asyncio.create_task(consume())
    await asyncio.wait_for(first_waiting.wait(), timeout=1)
    await storage.set_session_mode("dynamic-mode", ShellApprovalMode.ALLOW_ALL)
    agent.emit_external_event(
        ExternalEvent(
            SHELL_APPROVAL_RESPONSE_EVENT_NAME,
            {"tool_call_id": "shell-1", "decision": "execute"},
        ),
        config=config,
    )
    await asyncio.wait_for(task, timeout=1)

    assert shell.commands == ["first", "second"]
    assert [event.name for event in events].count(SHELL_APPROVAL_EVENT_NAME) == 1


@pytest.mark.parametrize(
    "payload",
    [
        {"decision": "maybe"},
        {},
        {"decision": "execute", "remember": "yes"},
        {"decision": None},
    ],
    ids=["unknown-decision", "missing-decision", "non-boolean-remember", "null-decision"],
)
async def test_invalid_shell_approval_responses_fail_the_tool_without_running(payload) -> None:
    storage = MemoryShellApprovalStorage()
    shell = FakeShellTool()
    model = ShellModel()
    config = AgentRunConfig("invalid-approval")
    agent = await Agent.create(
        model,
        config=config,
        extensions=[ShellApprovalExtension(storage), shell],
    )
    ready = asyncio.Event()

    async def consume() -> None:
        async for event in agent.stream("run"):
            if event.name == SHELL_APPROVAL_EVENT_NAME:
                ready.set()

    task = asyncio.create_task(consume())
    await asyncio.wait_for(ready.wait(), timeout=1)
    agent.emit_external_event(
        ExternalEvent(SHELL_APPROVAL_RESPONSE_EVENT_NAME, {"tool_call_id": "shell-1", **payload}),
        config=config,
    )
    await asyncio.wait_for(task, timeout=1)

    assert shell.commands == []
    result = next(message for message in model.requests[1].messages if isinstance(message, ToolMessage))
    assert result.success is False
    assert "Invalid shell approval response" in str(result.content)


def test_shell_approval_response_parses_only_known_fields() -> None:
    response = ShellApprovalResponse.from_payload(
        {"tool_call_id": "shell-1", "decision": "execute", "remember": True, "extra": 1}
    )
    assert response.decision == "execute" and response.remember is True
    assert ShellApprovalResponse.from_payload({"decision": "abort"}) == ShellApprovalResponse("abort")


async def test_work_dir_is_part_of_what_is_approved_and_remembered() -> None:
    """One command string can act on another tree through work_dir, so the approval covers both."""
    storage = MemoryShellApprovalStorage()
    shell = FakeShellTool()
    model = ShellModel(work_dir="sub")
    config = AgentRunConfig("work-dir")
    agent = await Agent.create(model, config=config, extensions=[ShellApprovalExtension(storage), shell])
    events = []
    approved = asyncio.Event()

    async def consume() -> None:
        async for event in agent.stream("run"):
            events.append(event)
            if event.name == SHELL_APPROVAL_EVENT_NAME:
                approved.set()

    task = asyncio.create_task(consume())
    await asyncio.wait_for(approved.wait(), timeout=1)
    request = next(event for event in events if event.name == SHELL_APPROVAL_EVENT_NAME)
    assert request.payload["command"] == "printf approved" and request.payload["work_dir"] == "sub"
    agent.emit_external_event(
        ExternalEvent(
            SHELL_APPROVAL_RESPONSE_EVENT_NAME,
            {"tool_call_id": "shell-1", "decision": "execute", "remember": True},
        ),
        config=config,
    )
    await asyncio.wait_for(task, timeout=1)

    assert storage.allowed == {("printf approved", "sub")}
    # Remembering the command for one directory does not approve it in the working directory.
    assert not await storage.is_allowed("work-dir", "printf approved")
    assert await storage.is_allowed("work-dir", "printf approved", "sub")


async def wait_until(predicate, *, seconds: float = 1) -> None:
    async with timeout(seconds):
        while not predicate():
            await asyncio.sleep(0)
