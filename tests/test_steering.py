"""Steering redirects at completed operation boundaries and preserves tool protocol."""

import asyncio

import pytest

from zett_agent.agent import (
    Agent,
    AgentRunConfig,
    AgentRunContext,
    AgentState,
)
from zett_agent.events import (
    AgentEventType,
    AgentPhase,
)
from zett_agent.extensions.base import AgentExtension
from zett_agent.extensions.events import (
    InternalMessageEvent,
    SteeringMessageEvent,
)
from zett_agent.extensions.external import ExternalEvent
from zett_agent.extensions.sqlite import SQLiteSessionExtension
from zett_agent.extensions.steering import SteeringExtension
from zett_agent.messages import (
    AgentMessage,
    AssistantMessage,
    ImageContent,
    ImageUrlSource,
    TextContent,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from zett_agent.model import (
    ModelEvent,
    ModelResponse,
)
from zett_agent.tools.base import ToolExecutionMode, tool


class ScriptedModel:
    def __init__(self, *messages):
        self.messages = list(messages)
        self.requests = []

    async def stream(self, request):
        self.requests.append(request)
        yield ModelEvent.completed(ModelResponse(self.messages.pop(0)))


@pytest.mark.parametrize("other_input", [True, False])
def test_select_next_returns_only_user_messages_and_closes_only_when_idle(other_input):
    extension = SteeringExtension()
    config = AgentRunConfig("selection")
    context = AgentRunContext(config, AgentState(), {})
    extension.open(context)
    reservations = []

    def reserve():
        reservations.append(True)
        return other_input

    try:
        event = ExternalEvent("steering_message", {"content": "urgent"})
        assert extension.accept(config, event)
        assert extension.select_next(context, reserve) == UserMessage(content="urgent")
        assert reservations == []
        assert extension.select_next(context, reserve) is None
        assert reservations == [True]
        assert extension.accept(config, event) is other_input
    finally:
        extension.close(context)


@pytest.mark.parametrize("renamed", [False, True])
def test_steering_is_owned_by_agent(renamed):
    extension = SteeringExtension()
    if renamed:
        extension.name = "custom"
    with pytest.raises(ValueError, match="built-in"):
        Agent(ScriptedModel(), extensions=[extension])


def test_steering_accepts_multimodal_user_message():
    extension = SteeringExtension()
    context = AgentRunContext(AgentRunConfig("s"), AgentState(), {})
    extension.open(context)

    message = UserMessage(
        content=[
            TextContent("Inspect this"),
            ImageContent(ImageUrlSource("https://example.com/image.png")),
        ]
    )
    assert extension.accept(
        AgentRunConfig("s"),
        ExternalEvent("steering_message", {"message": message}),
    )
    assert extension.take(context) == message
    assert extension.take(context) is None
    extension.close(context)


@pytest.mark.parametrize("mode", ["all", "one"])
@pytest.mark.parametrize("selection", ["take", "select_next"])
def test_steering_batch_selection_preserves_order_and_leaves_later_arrivals(mode, selection):
    extension = SteeringExtension()
    config = AgentRunConfig("batch", steering_mode=mode)
    context = AgentRunContext(config, AgentState(), {})
    extension.open(context)
    messages = [UserMessage(content=text) for text in ("first", "second", "later")]

    def deliver(message):
        assert extension.accept(config, ExternalEvent("steering_message", {"message": message}))

    def select():
        if selection == "take":
            return extension.take_batch(context)
        return extension.select_next_batch(context, lambda: False)

    try:
        deliver(messages[0])
        deliver(messages[1])
        assert select() == tuple(messages[:2] if mode == "all" else messages[:1])
        deliver(messages[2])
        assert select() == tuple(messages[2:] if mode == "all" else messages[1:2])
        if mode == "one":
            assert select() == (messages[2],)
        assert select() == ()
    finally:
        extension.close(context)


@pytest.mark.parametrize("mode", ["all", "one"])
def test_legacy_selection_always_reserves_one_message(mode):
    extension = SteeringExtension()
    config = AgentRunConfig("legacy", steering_mode=mode)
    context = AgentRunContext(config, AgentState(), {})
    extension.open(context)
    try:
        for text in ("first", "second", "third"):
            assert extension.accept(config, ExternalEvent("steering_message", {"content": text}))
        assert extension.take(context) == UserMessage(content="first")
        assert extension.select_next(context, lambda: False) == UserMessage(content="second")
        assert extension.take(context) == UserMessage(content="third")
        assert extension.take(context) is None
        assert extension.select_next(context, lambda: False) is None
    finally:
        extension.close(context)


def test_invalid_steering_mode_is_rejected():
    assert AgentRunConfig().steering_mode == "all"
    with pytest.raises(ValueError, match="steering_mode"):
        AgentRunConfig(steering_mode="invalid")


@pytest.mark.parametrize("mode", ["all", "one"])
@pytest.mark.parametrize("boundary", ["answer", "model", "tool"])
async def test_steering_batch_uses_one_model_request_and_preserves_each_message(tmp_path, mode, boundary):
    first = UserMessage(content="first", attributes={"source": "reader"})
    second = UserMessage(
        content=[TextContent("second"), ImageContent(ImageUrlSource("https://example.com/image.png"))],
        attributes={"source": "relay"},
    )

    class Inject(AgentExtension):
        async def after_model(self, context, response):
            if response.message.content == "initial" and boundary != "tool":
                await context.publish(SteeringMessageEvent(first))
                await context.publish(SteeringMessageEvent(second))

        async def after_tool(self, context, call, result, error):
            await context.publish(SteeringMessageEvent(first))
            await context.publish(SteeringMessageEvent(second))

    @tool(guidelines="Return a value.")
    def record() -> str:
        """Return a value."""
        return "recorded"

    calls = () if boundary == "answer" else (ToolCall("t", "record"),)
    model = ScriptedModel(
        AssistantMessage(content="initial", tool_calls=calls),
        AssistantMessage(content="done"),
        AssistantMessage(content="done second"),
    )
    persistence = SQLiteSessionExtension(tmp_path / "batch.db")
    agent = await Agent.create(
        model,
        config=AgentRunConfig("s", steering_mode=mode),
        tools=[record],
        extensions=[Inject(), persistence],
    )
    try:
        events = [event async for event in agent.stream("original")]
        assert len(model.requests) == (2 if mode == "all" else 3)
        if mode == "all":
            assert model.requests[1].messages[-2:] == (first, second)
        else:
            assert model.requests[1].messages[-1] == first
            assert model.requests[2].messages[-1] == second
        for kind in (AgentEventType.STEERING_STARTED, AgentEventType.STEERING_COMPLETED):
            assert [event.steering_message for event in events if event.type == kind] == [first, second]
        assert not any(event.type == AgentEventType.STEERING_INTERRUPTED for event in events)
        records = await persistence.list_raw_messages("s")
        stored = [record.message for record in records if isinstance(record.message, UserMessage)]
        assert stored == [UserMessage(content="original"), first, second]
    finally:
        await persistence.close()


@pytest.mark.parametrize("boundary", ["model", "tool"])
async def test_steering_skips_remaining_tools_and_persists_matching_results(tmp_path, boundary):
    executed = []

    @tool(guidelines="Record execution.")
    def record(value: str) -> str:
        """Record a value."""
        executed.append(value)
        return value

    calls = (ToolCall("a", "record", {"value": "a"}), ToolCall("b", "record", {"value": "b"}))
    model = ScriptedModel(AssistantMessage(tool_calls=calls), AssistantMessage(content="redirected"))
    persistence = SQLiteSessionExtension(tmp_path / "session.db")
    agent = await Agent.create(
        model,
        config=AgentRunConfig("s", request_id="r"),
        tools=[record],
        extensions=[persistence],
        max_iterations=1,
    )
    try:
        events = []
        trigger = AgentEventType.MODEL_COMPLETED if boundary == "model" else AgentEventType.TOOL_COMPLETED
        sent = False
        async for event in agent.stream("original"):
            events.append(event)
            if event.type == trigger and not sent:
                sent = True
                assert await asyncio.to_thread(
                    agent.emit_external_event,
                    ExternalEvent("steering_message", {"session_id": "s", "request_id": "r", "content": "new task"}),
                )
        assert executed == ([] if boundary == "model" else ["a", "b"])
        assert model.requests[-1].messages[-1] == UserMessage(content="new task")
        results = [message for message in model.requests[-1].messages if isinstance(message, ToolMessage)]
        assert [message.tool_call_id for message in results] == ["a", "b"]
        if boundary == "model":
            assert results[-1].success is False
            assert "Superseded" in results[-1].content
        else:
            assert all(result.success for result in results)
        skipped = [event for event in events if event.type == AgentEventType.TOOL_SKIPPED]
        assert len(skipped) == (2 if boundary == "model" else 0)
        assert all(event.phase == AgentPhase.READY for event in skipped)
        assert sum(event.type == AgentEventType.STEERING_STARTED for event in events) == 1
        assert sum(event.type == AgentEventType.STEERING_COMPLETED for event in events) == 1
        assert events[-1].type == AgentEventType.RUN_COMPLETED
        records = await persistence.list_raw_messages("s")
        assert [record.message.role.value for record in records] == [
            "system",
            "user",
            "assistant",
            "tool",
            "tool",
            "user",
            "assistant",
        ]
        restored = await persistence.storage.load("s")
        assert restored.messages[-2] == UserMessage(content="new task")
        assert not agent.emit_external_event(ExternalEvent("steering_message", {"session_id": "s", "content": "late"}))
    finally:
        await persistence.close()


async def test_steering_precedes_internal_and_new_steering_interrupts_active_internal():
    class Inject(AgentExtension):
        async def after_model(self, context, response):
            if response.message.content == "initial":
                await context.publish(InternalMessageEvent(AgentMessage(content="internal")))
                await context.publish(SteeringMessageEvent(UserMessage(content="steer first")))
            elif response.message.tool_calls:
                await context.publish(SteeringMessageEvent(UserMessage(content="steer again")))

    model = ScriptedModel(
        AssistantMessage(content="initial"),
        AssistantMessage(content="first steering done"),
        AssistantMessage(tool_calls=(ToolCall("skip", "unused"),)),
        AssistantMessage(content="done"),
    )
    agent = await Agent.create(model, config=AgentRunConfig("s"), extensions=[Inject()])
    events = [event async for event in agent.stream("original")]
    assert [request.messages[-1].content for request in model.requests] == [
        "original",
        "steer first",
        "internal",
        "steer again",
    ]
    interrupted = [event for event in events if event.type == AgentEventType.INTERNAL_MESSAGE_INTERRUPTED]
    assert len(interrupted) == 1
    assert interrupted[0].internal_message.content == "internal"
    assert not any(event.type == AgentEventType.INTERNAL_MESSAGE_COMPLETED for event in events)


async def test_new_steering_interrupts_previous_steering_without_false_completion():
    class Inject(AgentExtension):
        async def after_model(self, context, response):
            if response.message.content == "initial":
                await context.publish(SteeringMessageEvent(UserMessage(content="first")))
            elif response.message.tool_calls:
                await context.publish(SteeringMessageEvent(UserMessage(content="second")))

    model = ScriptedModel(
        AssistantMessage(content="initial"),
        AssistantMessage(tool_calls=(ToolCall("t", "unused"),)),
        AssistantMessage(content="done"),
    )
    agent = await Agent.create(model, config=AgentRunConfig("s"), extensions=[Inject()])
    events = [event async for event in agent.stream("original")]
    assert [
        event.steering_message.content for event in events if event.type == AgentEventType.STEERING_INTERRUPTED
    ] == ["first"]
    assert [event.steering_message.content for event in events if event.type == AgentEventType.STEERING_COMPLETED] == [
        "second"
    ]


async def test_external_thread_batch_skips_serial_tail_after_parallel_tools():
    entered, release = asyncio.Event(), asyncio.Event()
    executed = []

    @tool(guidelines="Wait for input.")
    async def parallel() -> str:
        """Wait until both steering messages arrive."""
        entered.set()
        await release.wait()
        return "finished"

    @tool(guidelines="Record execution.", execution_mode=ToolExecutionMode.SERIAL)
    def serial() -> str:
        """Record whether the serial tail ran."""
        executed.append(True)
        return "ran"

    model = ScriptedModel(
        AssistantMessage(tool_calls=(ToolCall("p", "parallel"), ToolCall("s", "serial"))),
        AssistantMessage(content="done"),
    )
    agent = await Agent.create(model, config=AgentRunConfig("threads"), tools=[parallel, serial])
    run = asyncio.create_task(agent.run("original"))
    await entered.wait()
    for text in ("first", "second"):
        assert await asyncio.to_thread(
            agent.emit_external_event,
            ExternalEvent("steering_message", {"content": text}),
            config=AgentRunConfig("threads"),
        )
    release.set()
    await run
    assert executed == []
    assert len(model.requests) == 2
    assert model.requests[-1].messages[-2:] == (UserMessage(content="first"), UserMessage(content="second"))
    results = [message for message in model.requests[-1].messages if isinstance(message, ToolMessage)]
    assert [(result.tool_call_id, result.success) for result in results] == [("p", True), ("s", False)]
    assert "Superseded" in results[-1].content


async def test_batch_keeps_nonpersistent_message_in_context_but_not_storage(tmp_path):
    first = UserMessage(content="temporary", persist=False, attributes={"source": "ephemeral"})
    second = UserMessage(content="durable")

    class Inject(AgentExtension):
        async def after_model(self, context, response):
            if response.message.content == "initial":
                await context.publish(SteeringMessageEvent(first))
                await context.publish(SteeringMessageEvent(second))

    persistence = SQLiteSessionExtension(tmp_path / "flags.db")
    model = ScriptedModel(AssistantMessage(content="initial"), AssistantMessage(content="done"))
    agent = await Agent.create(model, config=AgentRunConfig("flags"), extensions=[Inject(), persistence])
    try:
        await agent.run("original")
        assert model.requests[-1].messages[-2:] == (first, second)
        records = await persistence.list_raw_messages("flags")
        users = [record.message for record in records if isinstance(record.message, UserMessage)]
        assert users == [UserMessage(content="original"), second]
    finally:
        await persistence.close()


async def test_concurrent_sessions_keep_distinct_steering_modes():
    entered = {name: asyncio.Event() for name in ("all", "one")}
    release = asyncio.Event()
    requests = {name: [] for name in entered}

    class Model:
        async def stream(self, request):
            name = next(message.content for message in request.messages if isinstance(message, UserMessage))
            requests[name].append(request)
            if len(requests[name]) == 1:
                entered[name].set()
                await release.wait()
            yield ModelEvent.completed(ModelResponse(AssistantMessage(content="done")))

    agent = await Agent.create(Model())
    runs = [asyncio.create_task(agent.run(name, config=AgentRunConfig(name, steering_mode=name))) for name in entered]
    await asyncio.gather(*(event.wait() for event in entered.values()))
    for name in entered:
        for text in ("first", "second"):
            assert agent.emit_external_event(
                ExternalEvent("steering_message", {"content": text}), config=AgentRunConfig(name)
            )
    release.set()
    await asyncio.gather(*runs)
    assert len(requests["all"]) == 2
    assert len(requests["one"]) == 3
    assert requests["all"][1].messages[-2:] == (UserMessage(content="first"), UserMessage(content="second"))
    assert requests["one"][1].messages[-1] == UserMessage(content="first")
    assert requests["one"][2].messages[-1] == UserMessage(content="second")


async def test_new_batch_interrupts_every_active_steering_message():
    batches = (
        (UserMessage(content="first"), UserMessage(content="second")),
        (UserMessage(content="third"), UserMessage(content="fourth")),
    )

    class Inject(AgentExtension):
        async def after_model(self, context, response):
            if response.message.content == "initial":
                batch = batches[0]
            elif response.message.tool_calls:
                batch = batches[1]
            else:
                return
            for message in batch:
                await context.publish(SteeringMessageEvent(message))

    model = ScriptedModel(
        AssistantMessage(content="initial"),
        AssistantMessage(tool_calls=(ToolCall("skip", "unused"),)),
        AssistantMessage(content="done"),
    )
    agent = await Agent.create(model, config=AgentRunConfig("s"), extensions=[Inject()])
    events = [event async for event in agent.stream("original")]
    assert [event.steering_message for event in events if event.type == AgentEventType.STEERING_INTERRUPTED] == list(
        batches[0]
    )
    assert [event.steering_message for event in events if event.type == AgentEventType.STEERING_COMPLETED] == list(
        batches[1]
    )
    assert model.requests[-1].messages[-2:] == batches[1]


async def test_steering_waits_for_running_tool_then_redirects():
    entered, release = asyncio.Event(), asyncio.Event()

    @tool(guidelines="Wait for an external release.")
    async def wait() -> str:
        """Wait until released."""
        entered.set()
        await release.wait()
        return "released"

    model = ScriptedModel(AssistantMessage(tool_calls=(ToolCall("t", "wait"),)), AssistantMessage(content="done"))
    agent = await Agent.create(model, config=AgentRunConfig("s"), tools=[wait])
    task = asyncio.create_task(agent.run("original"))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        assert agent.emit_external_event(ExternalEvent("steering_message", {"session_id": "s", "content": "new"}))
        assert not task.done()
        release.set()
        assert (await asyncio.wait_for(task, 2)).content == "done"
        assert model.requests[-1].messages[-1].content == "new"
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize(
    "config,payload",
    [
        (AgentRunConfig("s"), {}),
        (AgentRunConfig("other"), {"content": "x"}),
        (AgentRunConfig("s"), {"content": ""}),
        (AgentRunConfig("s", request_id="other"), {"content": "x"}),
    ],
)
async def test_invalid_steering_is_rejected_and_close_cleans_queue(config, payload):
    agent = await Agent.create(
        ScriptedModel(AssistantMessage(content="fresh")), config=AgentRunConfig("s", request_id="r"), extensions=[]
    )
    stream = agent.stream("cancel")
    await anext(stream)
    assert not agent.emit_external_event(ExternalEvent("steering_message", payload), config=config)
    assert agent.emit_external_event(ExternalEvent("steering_message", {"session_id": "s", "content": "stale"}))
    await stream.aclose()
    assert not agent.emit_external_event(ExternalEvent("steering_message", {"session_id": "s", "content": "late"}))
    assert (await agent.run("fresh request")).content == "fresh"
    assert not any(message.content == "stale" for message in agent.state.messages)


def test_steering_requires_a_user_message():
    with pytest.raises(TypeError, match="UserMessage"):
        SteeringMessageEvent(AgentMessage(content="internal"))


@pytest.mark.parametrize("mode", ["all", "one"])
async def test_steering_is_not_limited_by_internal_quota_and_resets_message_budget(mode):
    class Inject(AgentExtension):
        async def after_model(self, context, response):
            if response.message.content == "initial":
                for number in range(10):
                    await context.publish(SteeringMessageEvent(UserMessage(content=str(number))))

    model = ScriptedModel(AssistantMessage(content="initial"), *[AssistantMessage(content="done") for _ in range(10)])
    agent = await Agent.create(
        model,
        config=AgentRunConfig("s", steering_mode=mode),
        extensions=[Inject()],
        max_internal_messages=0,
        max_iterations=1,
    )
    assert (await agent.run("original")).content == "done"
    expected = ["original", "9"] if mode == "all" else ["original", *map(str, range(10))]
    assert [request.messages[-1].content for request in model.requests] == expected
    assert [message.content for message in model.requests[-1].messages if isinstance(message, UserMessage)] == [
        "original",
        *map(str, range(10)),
    ]


async def test_model_error_discards_pending_steering_and_allows_reuse():
    class FailingOnce:
        fail = True

        async def stream(self, request):
            if self.fail:
                self.fail = False
                yield ModelEvent.text("partial")
                raise ValueError("model failed")
            yield ModelEvent.completed(ModelResponse(AssistantMessage(content="fresh")))

    agent = await Agent.create(FailingOnce(), config=AgentRunConfig("s"), extensions=[])
    with pytest.raises(ValueError, match="model failed"):
        async for event in agent.stream("old"):
            if event.type == AgentEventType.TEXT_DELTA:
                assert agent.emit_external_event(
                    ExternalEvent("steering_message", {"session_id": "s", "content": "stale"})
                )
    assert (await agent.run("new")).content == "fresh"
    assert not any(message.content == "stale" for message in agent.state.messages)
