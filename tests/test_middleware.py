"""Provider-request and local-tool middleware chains."""

import asyncio
from contextlib import aclosing
from dataclasses import replace
from typing import Annotated

from pydantic import Field

from zett_agent.agent import (
    Agent,
    AgentRunConfig,
)
from zett_agent.client import create_agent
from zett_agent.extensions.base import (
    AgentExtension,
    AgentModelHooksMixin,
    AgentRunHooksMixin,
    MiddlewareHook,
)
from zett_agent.messages import (
    AssistantMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from zett_agent.model import (
    ModelEvent,
    ModelResponse,
)
from zett_agent.sync import SyncAgent
from zett_agent.tools.base import current_tool_call_id, normalize_numeric_args, tool


def test_agent_extension_owns_the_middleware_contract() -> None:
    assert issubclass(AgentExtension, MiddlewareHook)


async def test_model_request_middleware_wraps_provider_outside_in_and_can_replace_request() -> None:
    order: list[str] = []

    class RequestMiddleware(AgentExtension):
        def __init__(self, name: str) -> None:
            self.label = name
            self.name = f"request-{name}"

        async def on_model_request(self, context, request, call_next):
            order.append(f"{self.label}:before:{context.config.session_id}")
            request = replace(
                request,
                messages=(*request.messages, SystemMessage(content=self.label)),
            )
            try:
                async with aclosing(call_next(request)) as events:
                    async for event in events:
                        yield event
            finally:
                order.append(f"{self.label}:after")

    class Model:
        async def stream(self, request):
            order.append("model")
            assert [message.content for message in request.messages[-2:]] == ["outer", "inner"]
            yield ModelEvent.completed(ModelResponse(AssistantMessage(content="done")))

    client = await create_agent(
        Model(),
        config=AgentRunConfig("middleware-request"),
        extensions=[RequestMiddleware("outer"), RequestMiddleware("inner")],
    )

    result = await client.run("hello")

    assert result.content == "done"
    assert order == [
        "outer:before:middleware-request",
        "inner:before:middleware-request",
        "model",
        "inner:after",
        "outer:after",
    ]


async def test_tool_middleware_wraps_handler_and_can_adjust_arguments_and_result() -> None:
    order: list[str] = []

    @tool
    def calculate(value: int) -> str:
        """Calculate one test value.

        Args:
            value: Value to inspect.

        Snippet:
            calculate(value=1)

        Guidelines:
            - Use for middleware tests.
        """
        order.append(f"handler:{value}")
        return str(value)

    class ToolMiddleware(AgentExtension):
        def __init__(self, name: str) -> None:
            self.label = name
            self.name = f"tool-{name}"

        async def on_tool_call(self, context, call, call_next):
            order.append(f"{self.label}:before:{current_tool_call_id()}")
            call.arguments["value"] += 1
            result = await call_next()
            order.append(f"{self.label}:after")
            return f"{result}:{self.label}"

    class Model:
        def __init__(self) -> None:
            self.requests = []

        async def stream(self, request):
            self.requests.append(request)
            message = (
                AssistantMessage(tool_calls=(ToolCall("calculate-1", "calculate", {"value": 1}),))
                if len(self.requests) == 1
                else AssistantMessage(content="done")
            )
            yield ModelEvent.completed(ModelResponse(message))

    model = Model()
    agent = await Agent.create(
        model,
        config=AgentRunConfig("middleware-tool"),
        tools=[calculate],
        extensions=[ToolMiddleware("outer"), ToolMiddleware("inner")],
    )

    await agent.run("calculate")

    result = next(message for message in model.requests[1].messages if isinstance(message, ToolMessage))
    assert result.content == "3:inner:outer"
    assert order == [
        "outer:before:calculate-1",
        "inner:before:calculate-1",
        "handler:3",
        "inner:after",
        "outer:after",
    ]


async def test_tool_middleware_can_repair_one_field_without_losing_other_normalizations() -> None:
    @tool(guidelines="Return the normalized limits.")
    @normalize_numeric_args("count", "wait")
    async def limits(count: Annotated[int, Field(ge=1, le=600)], wait: Annotated[int, Field(ge=0, le=60)]) -> str:
        """Report both limits."""
        return f"{count}:{wait}"

    class Repair(AgentExtension):
        async def on_tool_call(self, context, call, call_next):
            assert call.arguments["count"] == 600
            assert call.arguments["wait"] is True
            call.arguments["wait"] = "4.5"
            return await call_next()

    original = ToolCall("limits-1", "limits", {"count": "650.9", "wait": True})

    class Model:
        async def stream(self, request):
            if isinstance(request.messages[-1], ToolMessage):
                assert request.messages[-1].content == "600:4"
                assert request.messages[-1].success
                message = AssistantMessage(content="done")
            else:
                message = AssistantMessage(tool_calls=(original,))
            yield ModelEvent.completed(ModelResponse(message))

    agent = await Agent.create(
        Model(), config=AgentRunConfig("partial-normalization"), tools=[limits], extensions=[Repair()]
    )
    await agent.run("limits")
    assert original.arguments == {"count": "650.9", "wait": True}


async def test_tool_middleware_isolated_for_parallel_calls_and_converts_errors_to_results() -> None:
    identities: dict[str, str | None] = {}

    @tool
    async def echo(value: str) -> str:
        """Return one value.

        Args:
            value: Value to return.

        Snippet:
            echo(value="hello")

        Guidelines:
            - Use for middleware tests.
        """
        await asyncio.sleep(0)
        return value

    class Guard(AgentExtension):
        async def on_tool_call(self, context, call, call_next):
            identities[call.id] = current_tool_call_id()
            if call.id == "blocked":
                raise PermissionError("blocked by middleware")
            return await call_next()

    class Model:
        def __init__(self) -> None:
            self.requests = []

        async def stream(self, request):
            self.requests.append(request)
            message = (
                AssistantMessage(
                    tool_calls=(
                        ToolCall("allowed", "echo", {"value": "yes"}),
                        ToolCall("blocked", "echo", {"value": "no"}),
                    )
                )
                if len(self.requests) == 1
                else AssistantMessage(content="done")
            )
            yield ModelEvent.completed(ModelResponse(message))

    model = Model()
    agent = await Agent.create(
        model,
        config=AgentRunConfig("middleware-parallel"),
        tools=[echo],
        extensions=[Guard()],
    )

    await agent.run("run")

    assert identities == {"allowed": "allowed", "blocked": "blocked"}
    results = {
        message.tool_call_id: message for message in model.requests[1].messages if isinstance(message, ToolMessage)
    }
    assert results["allowed"].success
    assert not results["blocked"].success
    assert results["blocked"].content == "blocked by middleware"


def test_sync_agent_accepts_the_same_async_middleware() -> None:
    observed: list[str] = []

    class Observe(AgentExtension):
        async def on_model_request(self, context, request, call_next):
            observed.append(context.config.session_id)
            async with aclosing(call_next(request)) as events:
                async for event in events:
                    yield event

    class Model:
        async def stream(self, request):
            yield ModelEvent.completed(ModelResponse(AssistantMessage(content="done")))

    with SyncAgent(
        Model(),
        config=AgentRunConfig("sync-middleware"),
        extensions=[Observe()],
    ) as agent:
        assert agent.run("hello").content == "done"

    assert observed == ["sync-middleware"]


async def test_default_model_request_middleware_is_skipped_without_adding_layers(monkeypatch) -> None:
    async def fail(self, context, request, call_next):
        raise AssertionError("a default pass-through model middleware must not be in the chain")

    monkeypatch.setattr(MiddlewareHook, "on_model_request", fail)
    order: list[str] = []

    class Plain(AgentExtension):
        pass

    class Override(AgentExtension):
        async def on_model_request(self, context, request, call_next):
            order.append("override:before")
            try:
                async with aclosing(call_next(request)) as events:
                    async for event in events:
                        yield event
            finally:
                order.append("override:after")

    class Model:
        async def stream(self, request):
            order.append("model")
            yield ModelEvent.completed(ModelResponse(AssistantMessage(content="done")))

    client = await create_agent(
        Model(),
        config=AgentRunConfig("skip-default-model-middleware"),
        extensions=[Plain(), Override()],
    )

    assert (await client.run("hello")).content == "done"
    assert order == ["override:before", "model", "override:after"]


async def test_default_tool_middleware_is_skipped_without_adding_layers(monkeypatch) -> None:
    async def fail(self, context, call, call_next):
        raise AssertionError("a default pass-through tool middleware must not be in the chain")

    monkeypatch.setattr(MiddlewareHook, "on_tool_call", fail)
    order: list[str] = []

    class Plain(AgentExtension):
        pass

    class Override(AgentExtension):
        async def on_tool_call(self, context, call, call_next):
            order.append("before")
            result = await call_next()
            order.append("after")
            return result

    @tool(guidelines="Use in middleware tests.")
    def ping() -> str:
        """Return a fixed string."""
        order.append("handler")
        return "pong"

    class Model:
        def __init__(self) -> None:
            self.requests = []

        async def stream(self, request):
            self.requests.append(request)
            message = (
                AssistantMessage(tool_calls=(ToolCall("ping-1", "ping"),))
                if len(self.requests) == 1
                else AssistantMessage(content="done")
            )
            yield ModelEvent.completed(ModelResponse(message))

    agent = await Agent.create(
        Model(),
        config=AgentRunConfig("skip-default-tool-middleware"),
        tools=[ping],
        extensions=[Plain(), Override()],
    )

    assert (await agent.run("ping")).content == "done"
    assert order == ["before", "handler", "after"]


async def test_default_lifecycle_hooks_are_skipped(monkeypatch) -> None:
    async def fail(self, *args):
        raise AssertionError("a default empty lifecycle hook must not be called")

    monkeypatch.setattr(AgentRunHooksMixin, "before_run", fail)
    monkeypatch.setattr(AgentModelHooksMixin, "before_model", fail)
    seen: list[str] = []

    class Plain(AgentExtension):
        pass

    class Override(AgentExtension):
        async def before_run(self, context):
            seen.append("before_run")

        async def before_model(self, context, request):
            seen.append("before_model")

    class Model:
        async def stream(self, request):
            yield ModelEvent.completed(ModelResponse(AssistantMessage(content="done")))

    client = await create_agent(
        Model(),
        config=AgentRunConfig("skip-default-lifecycle-hooks"),
        extensions=[Plain(), Override()],
    )

    assert (await client.run("hello")).content == "done"
    assert seen == ["before_run", "before_model"]
