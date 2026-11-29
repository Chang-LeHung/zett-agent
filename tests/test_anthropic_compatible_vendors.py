"""The Anthropic-compatible base class, its hooks, and the providers built on them.

Every test drives the real SDK through ``httpx.MockTransport``, so what is asserted is the HTTP request the
service would receive and the events the runtime would see. The bodies are written from each service's
documentation, not recorded from a live service: they pin the behavior the hooks promise, and a service
that has changed since is for a recording to show.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import httpx
import pytest

from zett_agent.json_types import JsonValue
from zett_agent.messages import (
    AssistantMessage,
    ImageContent,
    ImageUrlSource,
    SystemMessage,
    TextContent,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from zett_agent.model import (
    CacheMode,
    ModelEvent,
    ModelEventType,
    ModelRequest,
    ModelUsage,
    ReasoningEffort,
    RetryOptions,
    ToolDefinition,
)
from zett_agent.providers.anthropic import AnthropicProvider
from zett_agent.providers.anthropic_compatible import AnthropicCompatibleProvider
from zett_agent.providers.base import ProviderAuthError, ProviderResponseError, api_root
from zett_agent.providers.deepseek import DeepSeekAnthropicProvider
from zett_agent.providers.glm import GLMAnthropicProvider
from zett_agent.providers.kimi import KimiAnthropicProvider
from zett_agent.providers.wire import JsonObject
from zett_agent.stop import StopInfo, StopReason

NO_RETRY = RetryOptions(max_retries=0)
HELLO = (UserMessage(content="Hello"),)


def sse(*events: Mapping[str, Any]) -> bytes:
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode()


def answer(text: str = "ok", usage: Mapping[str, Any] | None = None, **delta_usage: Any) -> bytes:
    return sse(
        {"type": "message_start", "message": {"id": "m", "usage": {"input_tokens": 3, **(usage or {})}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        {"type": "content_block_stop", "index": 0},
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2, **delta_usage}},
        {"type": "message_stop"},
    )


THINKING_TOOL = sse(
    {"type": "message_start", "message": {"id": "m", "usage": {"input_tokens": 3}}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Let me "}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "see."}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig-1"}},
    {"type": "content_block_stop", "index": 0},
    {
        "type": "content_block_start",
        "index": 1,
        "content_block": {"type": "tool_use", "id": "toolu_1", "name": "add", "input": {}},
    },
    {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"a":'}},
    {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "1}"}},
    {"type": "content_block_stop", "index": 1},
    {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 9}},
    {"type": "message_stop"},
)


class Wire:
    """A transport that replays scripted bodies and keeps every request it receives."""

    def __init__(self, *bodies: bytes) -> None:
        self.bodies = list(bodies)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        body = self.bodies.pop(0) if len(self.bodies) > 1 else self.bodies[0]
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    def sent(self, index: int = -1) -> dict[str, Any]:
        return json.loads(self.requests[index].content)


async def run(provider: AnthropicCompatibleProvider, *messages: Any, **request: Any) -> list[ModelEvent]:
    try:
        return [event async for event in provider.stream(ModelRequest(messages or HELLO, **request))]
    finally:
        await provider.aclose()


def final(events: list[ModelEvent]):
    assert events[-1].type is ModelEventType.RESPONSE and events[-1].response is not None
    return events[-1].response


# ------------------------------------------------------------------ the base class and its hooks


async def test_a_compatible_endpoint_works_with_nothing_but_a_base_url():
    wire = Wire(answer("hi"))
    provider = AnthropicCompatibleProvider(
        model="local", api_key="k", base_url="https://gateway.example", transport=wire.transport
    )

    response = final(await run(provider))

    request = wire.requests[0]
    assert str(request.url) == "https://gateway.example/v1/messages"
    assert request.headers["x-api-key"] == "k" and "authorization" not in request.headers
    body = wire.sent()
    assert "cache_control" not in json.dumps(body) and "tools" not in body  # nothing unasked-for
    assert body["thinking"] == {"type": "adaptive"}  # the Anthropic default for hooks not overridden
    assert body["output_config"] == {"effort": "medium"}
    assert response.message.content == "hi" and response.message.provider == "anthropic"
    assert (response.usage.input_tokens, response.usage.output_tokens) == (3, 2)


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("https://gateway.example/v1/messages", "https://gateway.example/v1/messages"),
        ("https://gateway.example/v1/messages/", "https://gateway.example/v1/messages"),
        ("https://gateway.example/v1/messages//", "https://gateway.example/v1/messages"),
        ("https://gateway.example/V1/MESSAGES", "https://gateway.example/v1/messages"),
        ("  https://gateway.example/v1/messages\n", "https://gateway.example/v1/messages"),
        ("https://gateway.example/proxy/v1/messages", "https://gateway.example/proxy/v1/messages"),
        ("https://gateway.example/v1/messages#frag", "https://gateway.example/v1/messages#frag"),
    ],
)
async def test_a_base_url_that_already_names_the_endpoint_is_not_sent_twice(given, expected):
    """Copied from a service's documentation, the endpoint is accepted where the root belongs."""
    wire = Wire(answer("hi"))
    provider = AnthropicCompatibleProvider(model="local", api_key="k", base_url=given, transport=wire.transport)

    final(await run(provider))

    assert str(wire.requests[0].url) == expected


async def test_a_base_url_with_another_path_is_left_alone():
    """Only the endpoint this module speaks is trimmed; another prefix is part of the service's address."""
    wire = Wire(answer("hi"))
    provider = AnthropicCompatibleProvider(
        model="local", api_key="k", base_url="https://api.deepseek.com/anthropic", transport=wire.transport
    )

    final(await run(provider))

    assert str(wire.requests[0].url) == "https://api.deepseek.com/anthropic/v1/messages"


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("https://api.deepseek.com/anthropic/", "https://api.deepseek.com/anthropic/"),
        ("https://gateway.example", "https://gateway.example"),
        ("/v1/messages", "/v1/messages"),
        ("https://gateway.example/v1/messages?x=1", "https://gateway.example/v1/messages?x=1"),
    ],
)
def test_a_base_url_that_cannot_be_trimmed_is_kept_as_written(given, expected):
    """A path-only value cannot stand alone, and the SDK appends its path inside a query."""
    assert api_root(given, "/v1/messages") == expected


def test_a_fragment_is_carried_when_the_endpoint_is_trimmed():
    """The SDK merges its path before a fragment rather than inside it, so the trim still applies."""
    assert api_root("https://gateway.example/v1/messages#frag", "/v1/messages") == "https://gateway.example#frag"


def test_an_endpoint_is_matched_at_a_path_boundary():
    """``api_root`` is module-level: an endpoint written without its slash must not match mid-segment."""
    assert api_root("https://gateway.example/v1/messages", "v1/messages") == "https://gateway.example"
    assert api_root("https://gateway.example/xv1/messages", "v1/messages") == "https://gateway.example/xv1/messages"


def test_a_base_url_is_at_least_trimmed_of_whitespace():
    """A value copied from an environment variable carries what the variable carried."""
    assert api_root("  https://gateway.example/v1  \n") == "https://gateway.example/v1"


class Quirky(AnthropicCompatibleProvider):
    """A service that overrides every hook once, to show each is called and each result is used."""

    provider_name = "quirky"

    def vendor_headers(self) -> dict[str, str]:
        return {"X-Quirk": "1", "X-Replaced": "vendor"}

    def request_fields(self, request: ModelRequest) -> JsonObject:
        return {"quirk": request.reasoning_effort.value}

    def mark_cache(self, body: JsonObject, client_tools: list[JsonObject]) -> None:
        body["system"] = "marked"

    def start_usage(self, usage: Mapping[str, JsonValue]) -> ModelUsage:
        return ModelUsage(input_tokens=70)

    def finish_usage(self, usage: ModelUsage, update: Mapping[str, JsonValue]) -> ModelUsage:
        return ModelUsage(input_tokens=usage.input_tokens, output_tokens=30)

    def message_stop(self, finish_reason, details, *, has_tool_calls):
        return StopInfo(StopReason.MAX_OUTPUT, raw="quirk")


async def test_every_hook_is_called_and_what_it_returns_is_used():
    wire = Wire(answer())
    provider = Quirky(
        model="m",
        api_key="k",
        base_url="https://q.example",
        transport=wire.transport,
        extra_headers={"X-Replaced": "app"},
        extra_body={"extra": True},
    )

    response = final(await run(provider))

    headers = wire.requests[0].headers
    assert headers["x-quirk"] == "1" and headers["x-replaced"] == "app"  # the application outranks the vendor
    body = wire.sent()
    assert body["quirk"] == "medium" and body["system"] == "marked" and body["extra"] is True
    assert "thinking" not in body  # request_fields replaced the default wholesale
    assert (response.usage.input_tokens, response.usage.output_tokens) == (70, 30)
    assert response.stop.reason is StopReason.MAX_OUTPUT


class TwoCacheHooks(AnthropicCompatibleProvider):
    """Record which cache hook the request mode dispatches to."""

    provider_name = "two-cache-hooks"

    def __init__(self, transport) -> None:
        super().__init__(model="m", api_key="k", base_url="https://hooks.example", transport=transport)
        self.calls: list[str] = []

    def mark_cache(self, body: JsonObject, client_tools: list[JsonObject]) -> None:
        self.calls.append("mark_cache")
        body["system"] = "full"

    def mark_stable_cache(self, body: JsonObject, client_tools: list[JsonObject]) -> None:
        self.calls.append("mark_stable_cache")
        body["system"] = "stable"


async def test_cache_mode_dispatches_to_the_matching_cache_hook():
    for mode, calls, system in (
        (CacheMode.READ, ["mark_stable_cache"], "stable"),
        (CacheMode.READ_WRITE, ["mark_cache"], "full"),
        (CacheMode.OFF, [], None),
    ):
        wire = Wire(answer())
        provider = TwoCacheHooks(wire.transport)

        await run(provider, cache_mode=mode)

        assert provider.calls == calls, mode
        if system is None:
            assert "system" not in wire.sent(), mode
        else:
            assert wire.sent()["system"] == system, mode


async def test_a_subclass_can_turn_an_http_failure_into_its_own_error():
    class Strict(AnthropicCompatibleProvider):
        def status_error(self, error):
            return ProviderAuthError("custom: " + str(error.status_code))

    provider = Strict(
        model="m",
        api_key="k",
        base_url="https://s.example",
        transport=httpx.MockTransport(lambda r: httpx.Response(418, json={"error": {"message": "teapot"}})),
        retry=NO_RETRY,
    )

    with pytest.raises(ProviderAuthError, match="custom: 418"):
        await run(provider)


async def test_bearer_services_get_both_credentials_and_others_only_the_key():
    wire = Wire(answer())
    await run(KimiAnthropicProvider("kimi-k3", "secret", transport=wire.transport))
    headers = wire.requests[0].headers
    assert headers["authorization"] == "Bearer secret" and headers["x-api-key"] == "secret"


async def test_anthropic_keeps_its_cache_markers_native_tool_search_and_signed_thinking():
    wire = Wire(THINKING_TOOL, answer())
    provider = AnthropicProvider("claude", "k", transport=wire.transport, retry=NO_RETRY)
    tool = ToolDefinition("add", "Add", {"type": "object"})

    first = final([event async for event in provider.stream(ModelRequest(HELLO, tools=(tool,)))])
    assert first.message.replay_blocks[0] == {
        "type": "thinking",
        "thinking": "Let me see.",
        "signature": "sig-1",
    }
    assert first.message.tool_calls[0].arguments == {"a": 1}
    assert first.message.reasoning == "Let me see."

    history = (*HELLO, first.message, ToolMessage(tool_call_id="toolu_1", name="add", content="2"))
    await run(provider, *history, tools=(tool,))

    body = wire.sent()
    assert body["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert body["messages"][1]["content"][0]["signature"] == "sig-1"  # sent back unchanged
    assert provider.native_deferred_tools is True


@pytest.mark.parametrize("provider_type", [AnthropicCompatibleProvider, AnthropicProvider, DeepSeekAnthropicProvider])
@pytest.mark.parametrize("reverse", [False, True])
async def test_a_parallel_tool_batch_is_answered_in_one_user_turn(provider_type, reverse):
    """Both results must share the next turn, regardless of their completion order."""
    wire = Wire(answer())
    provider = provider_type(model="m", api_key="k", base_url="https://g.example", transport=wire.transport)
    results = [
        ToolMessage(tool_call_id="call-a", name="add", content="1"),
        ToolMessage(tool_call_id="call-b", name="add", content="2"),
    ]
    if reverse:
        results.reverse()
    calls = AssistantMessage(tool_calls=(ToolCall("call-a", "add"), ToolCall("call-b", "add")))
    history = (*HELLO, calls, *results)

    final(await run(provider, *history, cache_mode=CacheMode.OFF))

    rendered = wire.sent()["messages"]
    assert [message["role"] for message in rendered] == ["user", "assistant", "user"]
    assert rendered[2]["content"] == [
        {"type": "tool_result", "tool_use_id": result.tool_call_id, "content": result.content, "is_error": False}
        for result in results
    ]


async def test_a_merged_search_result_keeps_nested_references_and_the_final_cache_marker():
    wire = Wire(answer())
    provider = AnthropicProvider(model="m", api_key="k", transport=wire.transport)
    tools = (
        ToolDefinition("tool_search", "Find tools", {"type": "object"}, local_tool_search=True),
        ToolDefinition("add", "Add", {"type": "object"}, deferred=True),
    )
    history = (
        *HELLO,
        AssistantMessage(tool_calls=(ToolCall("search", "tool_search"), ToolCall("add", "add"))),
        ToolMessage(tool_call_id="search", name="tool_search", content='[{"name": "add"}]'),
        ToolMessage(tool_call_id="add", name="add", content="1"),
    )

    final(await run(provider, *history, tools=tools, cache_mode=CacheMode.READ_WRITE))

    rendered = wire.sent()["messages"]
    assert [message["role"] for message in rendered] == ["user", "assistant", "user"]
    assert rendered[2]["content"] == [
        {
            "type": "tool_result",
            "tool_use_id": "search",
            "content": [{"type": "tool_reference", "tool_name": "add"}],
            "is_error": False,
        },
        {
            "type": "tool_result",
            "tool_use_id": "add",
            "content": "1",
            "is_error": False,
            "cache_control": {"type": "ephemeral"},
        },
    ]


async def test_tool_batches_stay_separate_and_images_follow_the_whole_batch():
    wire = Wire(answer())
    provider = AnthropicCompatibleProvider(
        model="m", api_key="k", base_url="https://g.example", transport=wire.transport
    )
    calls = AssistantMessage(tool_calls=(ToolCall("call-a", "add"), ToolCall("call-b", "view")))
    history = (
        *HELLO,
        calls,
        ToolMessage(
            tool_call_id="call-b",
            name="view",
            content=[TextContent(text="picture"), ImageContent(source=ImageUrlSource("https://example.com/image.png"))],
        ),
        ToolMessage(tool_call_id="call-a", name="add", content="failed", success=False),
        AssistantMessage(tool_calls=(ToolCall("call-c", "add"),)),
        ToolMessage(tool_call_id="call-c", name="add", content="3"),
        UserMessage(content="continue"),
    )

    final(await run(provider, *history))

    rendered = wire.sent()["messages"]
    assert [message["role"] for message in rendered] == [
        "user",
        "assistant",
        "user",
        "user",
        "assistant",
        "user",
        "user",
    ]
    assert rendered[2]["content"] == [
        {"type": "tool_result", "tool_use_id": "call-b", "content": "picture", "is_error": False},
        {"type": "tool_result", "tool_use_id": "call-a", "content": "failed", "is_error": True},
    ]
    assert [block["type"] for block in rendered[3]["content"]] == ["text", "image"]
    assert rendered[5]["content"][0]["tool_use_id"] == "call-c"
    assert rendered[6]["content"] == [{"type": "text", "text": "continue"}]


async def test_a_tool_result_does_not_join_a_question_before_it():
    """A turn that already carries text is a question, not the place to append a result."""
    wire = Wire(answer())
    provider = AnthropicCompatibleProvider(
        model="m", api_key="k", base_url="https://g.example", transport=wire.transport
    )
    history = (
        *HELLO,
        AssistantMessage(tool_calls=(ToolCall("call-a", "add"),)),
        UserMessage(content="while you are there"),
        ToolMessage(tool_call_id="call-a", name="add", content="1"),
    )

    final(await run(provider, *history))

    rendered = wire.sent()["messages"]
    assert [message["role"] for message in rendered] == ["user", "assistant", "user", "user"]
    assert rendered[2]["content"] == [{"type": "text", "text": "while you are there"}]
    assert rendered[3]["content"] == [
        {"type": "tool_result", "tool_use_id": "call-a", "content": "1", "is_error": False}
    ]


async def test_replay_blocks_go_back_only_to_the_provider_that_wrote_them():
    wire = Wire(answer())
    foreign = AssistantMessage(
        content="text",
        provider="kimi-anthropic",
        model="m",
        replay_blocks=({"type": "thinking", "thinking": "x", "signature": "s"},),
    )
    provider = AnthropicCompatibleProvider(
        model="m", api_key="k", base_url="https://g.example", transport=wire.transport
    )

    await run(provider, *HELLO, foreign, UserMessage(content="more"))

    assert wire.sent()["messages"][1]["content"] == [{"type": "text", "text": "text"}]


async def test_an_error_event_in_the_middle_of_a_stream_keeps_what_was_written():
    overloaded = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    wire = Wire(
        sse(
            {"type": "message_start", "message": {"id": "m", "usage": {"input_tokens": 3}}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "partial"}},
            overloaded,
        )
    )
    provider = AnthropicCompatibleProvider(
        model="m", api_key="k", base_url="https://g.example", transport=wire.transport, retry=NO_RETRY
    )

    response = final(await run(provider))

    assert response.message.content == "partial"
    assert response.stop.reason is StopReason.INTERRUPTED
    assert response.stop.message == "Overloaded"


async def test_an_error_event_before_any_output_is_a_typed_error():
    wire = Wire(
        sse(
            {"type": "message_start", "message": {"id": "m", "usage": {}}},
            {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}},
        )
    )
    provider = AnthropicCompatibleProvider(
        model="m", api_key="k", base_url="https://g.example", transport=wire.transport, retry=NO_RETRY
    )

    with pytest.raises(ProviderResponseError, match="Overloaded"):
        await run(provider)


async def test_system_prompts_are_joined_and_tools_are_left_out_when_there_are_none():
    wire = Wire(answer())
    provider = AnthropicCompatibleProvider(
        model="m", api_key="k", base_url="https://g.example", transport=wire.transport
    )

    await run(provider, SystemMessage(content="one"), SystemMessage(content="two"), *HELLO)

    body = wire.sent()
    assert body["system"] == "one\n\ntwo" and "tools" not in body


async def test_a_reported_cache_zero_is_a_verified_miss():
    """Anthropic always reports its cache reads; a zero there is a measured miss."""
    wire = Wire(answer(usage={"cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}))
    provider = AnthropicCompatibleProvider(
        model="m", api_key="k", base_url="https://g.example", transport=wire.transport
    )

    response = final(await run(provider))

    assert response.usage.cache_reported is True
    assert response.usage.cache_hit_rate == 0.0


async def test_usage_without_a_cache_read_counter_is_unknown_not_a_miss():
    """No read counter means the rate was not measured; reporting 0% would invent the answer."""
    wire = Wire(answer())
    provider = AnthropicCompatibleProvider(
        model="m", api_key="k", base_url="https://g.example", transport=wire.transport
    )

    response = final(await run(provider))

    assert response.usage.cache_reported is False
    assert response.usage.cache_hit_rate is None


async def test_a_write_only_usage_leaves_the_hit_rate_unknown():
    """What was written is not what was read: the share of read input was never measured."""
    wire = Wire(answer(usage={"cache_creation_input_tokens": 5}))
    provider = AnthropicCompatibleProvider(
        model="m", api_key="k", base_url="https://g.example", transport=wire.transport
    )

    response = final(await run(provider))

    assert response.usage.cache_reported is False
    assert response.usage.cache_hit_rate is None


async def test_usage_reported_at_the_end_of_the_response_is_still_counted():
    """A buffering relay sends the whole usage in ``message_delta`` and nothing at the start."""
    wire = Wire(
        sse(
            {"type": "message_start", "message": {"id": "m", "usage": {}}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {
                    "input_tokens": 100,
                    "cache_read_input_tokens": 90,
                    "cache_creation_input_tokens": 5,
                    "output_tokens": 2,
                },
            },
            {"type": "message_stop"},
        )
    )
    provider = AnthropicCompatibleProvider(
        model="m", api_key="k", base_url="https://g.example", transport=wire.transport
    )

    response = final(await run(provider))

    assert response.usage.input_tokens == 195  # the uncached 100 plus 90 read and 5 written
    assert (response.usage.cache_read_tokens, response.usage.cache_write_tokens) == (90, 5)
    assert response.usage.cache_reported is True
    assert response.usage.cache_hit_rate == pytest.approx(90 / 195)


async def test_a_zero_the_update_pads_in_does_not_override_a_measured_start():
    """A relay that fills every usage field writes zero where it has nothing to say."""
    measured = {
        "input_tokens": 100,
        "cache_read_input_tokens": 90,
        "cache_creation_input_tokens": 5,
        "output_tokens": 1,
    }
    padded = {
        "input_tokens": 0,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
        "output_tokens": 0,
    }
    for delta in (
        {**padded, "cache_read_input_tokens": 90, "cache_creation_input_tokens": 5},
        padded,
    ):
        wire = Wire(answer(usage=measured, **delta))
        provider = AnthropicCompatibleProvider(
            model="m", api_key="k", base_url="https://g.example", transport=wire.transport
        )

        response = final(await run(provider))

        assert response.usage.input_tokens == 195  # the start's uncached 100 plus 90 and 5
        assert (response.usage.cache_read_tokens, response.usage.cache_write_tokens) == (90, 5)
        assert response.usage.output_tokens == 1  # the start's count, not the pad
        assert response.usage.cache_reported is True


async def test_a_stream_without_a_start_event_does_not_claim_a_verified_cache():
    """Nothing has been measured until an event carries counters, whatever the event is called."""
    wire = Wire(
        sse(
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}},
            {"type": "message_stop"},
        )
    )
    provider = AnthropicCompatibleProvider(
        model="m", api_key="k", base_url="https://g.example", transport=wire.transport
    )

    response = final(await run(provider))

    assert response.usage.cache_reported is False
    assert response.usage.cache_hit_rate is None


async def test_a_delta_without_output_tokens_keeps_the_counted_output():
    """An update carrying only the cache says nothing about what was generated."""
    wire = Wire(
        sse(
            {
                "type": "message_start",
                "message": {
                    "id": "m",
                    "usage": {"input_tokens": 3, "output_tokens": 1, "cache_read_input_tokens": 50},
                },
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"cache_read_input_tokens": 90}},
            {"type": "message_stop"},
        )
    )
    provider = AnthropicCompatibleProvider(
        model="m", api_key="k", base_url="https://g.example", transport=wire.transport
    )

    response = final(await run(provider))

    assert response.usage.output_tokens == 1  # the start's count, not a zero the update did not send
    assert response.usage.input_tokens == 93  # the start's uncached 3 plus the 90 read late
    assert response.usage.cache_read_tokens == 90


async def test_cache_counters_late_in_the_stream_keep_the_uncached_input():
    """An update that names only the cache keeps the input the start counted beyond it."""
    wire = Wire(answer(usage={"cache_read_input_tokens": 50}, cache_read_input_tokens=90))
    provider = AnthropicCompatibleProvider(
        model="m", api_key="k", base_url="https://g.example", transport=wire.transport
    )

    response = final(await run(provider))

    assert response.usage.input_tokens == 93  # the start's uncached 3 plus the 90 read late
    assert response.usage.cache_read_tokens == 90


async def test_two_partial_updates_do_not_count_the_same_tokens_twice():
    """The uncached part is derived from the counts before each update, not from the start alone."""
    wire = Wire(
        sse(
            {
                "type": "message_start",
                "message": {"id": "m", "usage": {"input_tokens": 3, "cache_read_input_tokens": 0}},
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": None}, "usage": {"cache_read_input_tokens": 50}},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"cache_read_input_tokens": 90}},
            {"type": "message_stop"},
        )
    )
    provider = AnthropicCompatibleProvider(
        model="m", api_key="k", base_url="https://g.example", transport=wire.transport
    )

    response = final(await run(provider))

    assert response.usage.input_tokens == 93  # the uncached 3 plus the final 90, not 3 + 50 + 90
    assert response.usage.cache_read_tokens == 90


async def test_cache_counters_reported_as_zero_at_the_end_are_a_verified_miss():
    """A start that said nothing and an end that says zero together are a measured miss."""
    wire = Wire(answer(usage={}, cache_read_input_tokens=0, cache_creation_input_tokens=0))
    provider = AnthropicCompatibleProvider(
        model="m", api_key="k", base_url="https://g.example", transport=wire.transport
    )

    response = final(await run(provider))

    assert response.usage.cache_reported is True
    assert response.usage.cache_hit_rate == 0.0


async def test_an_input_only_update_does_not_measure_the_cache():
    """A delta naming the uncached input but no cache leaves the hit rate unknown."""
    wire = Wire(answer(input_tokens=5))
    provider = AnthropicCompatibleProvider(
        model="m", api_key="k", base_url="https://g.example", transport=wire.transport
    )

    response = final(await run(provider))

    assert response.usage.input_tokens == 5
    assert response.usage.cache_reported is False
    assert response.usage.cache_hit_rate is None


async def test_a_delta_that_repeats_the_start_counters_leaves_them_alone():
    """The update is the final statement: repeating what the start said changes no total."""
    wire = Wire(
        answer(
            usage={"cache_read_input_tokens": 10, "cache_creation_input_tokens": 5},
            input_tokens=3,
            cache_read_input_tokens=10,
            cache_creation_input_tokens=5,
        )
    )
    provider = AnthropicCompatibleProvider(
        model="m", api_key="k", base_url="https://g.example", transport=wire.transport
    )

    response = final(await run(provider))

    assert response.usage.input_tokens == 18  # the uncached 3 plus 10 read and 5 written
    assert (response.usage.cache_read_tokens, response.usage.cache_write_tokens) == (10, 5)


# -------------------------------------------------------------------------------------- Anthropic


@pytest.mark.parametrize(
    ("effort", "fields"),
    [
        (ReasoningEffort.OFF, {"thinking": {"type": "disabled"}}),
        (ReasoningEffort.MINIMAL, "low"),
        (ReasoningEffort.LOW, "low"),
        (ReasoningEffort.MEDIUM, "medium"),
        (ReasoningEffort.HIGH, "high"),
        (ReasoningEffort.XHIGH, "xhigh"),
        (ReasoningEffort.MAX, "max"),
        (ReasoningEffort.ULTRA, "max"),
    ],
)
def test_anthropic_sends_adaptive_thinking_with_an_effort_and_no_budget(effort, fields):
    expected = (
        fields if isinstance(fields, dict) else {"thinking": {"type": "adaptive"}, "output_config": {"effort": fields}}
    )
    provider = AnthropicProvider("claude", "k")
    assert provider.request_fields(ModelRequest(HELLO, reasoning_effort=effort)) == expected


def test_anthropic_disables_thinking_under_a_forced_tool_choice():
    provider = AnthropicProvider("claude", "k")
    request = ModelRequest(HELLO, reasoning_effort=ReasoningEffort.HIGH, tool_choice="extract")
    assert provider.request_fields(request) == {"thinking": {"type": "disabled"}}


# --------------------------------------------------------------------------------------- DeepSeek


@pytest.mark.parametrize(
    ("model", "effort", "fields"),
    [
        ("deepseek-v4-pro", ReasoningEffort.OFF, {"thinking": {"type": "disabled"}}),
        (
            "deepseek-v4-pro",
            ReasoningEffort.MINIMAL,
            {"thinking": {"type": "enabled"}, "output_config": {"effort": "low"}},
        ),
        (
            "deepseek-v4-pro",
            ReasoningEffort.MEDIUM,
            {"thinking": {"type": "enabled"}, "output_config": {"effort": "high"}},
        ),
        (
            "deepseek-v4-flash",
            ReasoningEffort.ULTRA,
            {"thinking": {"type": "enabled"}, "output_config": {"effort": "max"}},
        ),
        ("deepseek-chat", ReasoningEffort.HIGH, {"thinking": {"type": "enabled"}}),  # no level before V4
    ],
)
def test_deepseek_switches_thinking_without_a_budget_and_gives_v4_its_level(model, effort, fields):
    provider = DeepSeekAnthropicProvider(model, "k")
    assert provider.request_fields(ModelRequest(HELLO, reasoning_effort=effort)) == fields


async def test_deepseek_sends_no_cache_markers_and_uses_the_x_api_key_header():
    wire = Wire(answer())
    await run(DeepSeekAnthropicProvider("deepseek-v4-pro", "k", transport=wire.transport))

    request = wire.requests[0]
    assert str(request.url) == "https://api.deepseek.com/anthropic/v1/messages"
    assert request.headers["x-api-key"] == "k" and "authorization" not in request.headers
    body = wire.sent()
    assert "cache_control" not in json.dumps(body) and "budget_tokens" not in json.dumps(body)
    assert body["max_tokens"] == 16_384  # not raised by a thinking budget the service ignores


# ----------------------------------------------------------------------------------------- Kimi


@pytest.mark.parametrize(
    ("model", "effort", "key", "fields"),
    [
        ("kimi-k3", ReasoningEffort.HIGH, None, {"output_config": {"effort": "high"}}),
        ("kimi-k3", ReasoningEffort.ULTRA, None, {"output_config": {"effort": "max"}}),
        (
            "kimi-k3",
            ReasoningEffort.MINIMAL,
            "chat-1",
            {"output_config": {"effort": "low"}, "metadata": {"user_id": "chat-1"}},
        ),
        ("kimi-k3", ReasoningEffort.OFF, None, {}),  # always reasons
        ("kimi-k2.6", ReasoningEffort.HIGH, None, {}),  # no documented Messages field: none sent
        ("kimi-k2.6", ReasoningEffort.HIGH, "chat-1", {"metadata": {"user_id": "chat-1"}}),
    ],
)
def test_kimi_sends_its_level_in_output_config_and_the_cache_key_as_the_user_id(model, effort, key, fields):
    provider = KimiAnthropicProvider(model, "k")
    request = ModelRequest(HELLO, reasoning_effort=effort, cache_key=key)
    assert provider.request_fields(request) == fields


async def test_kimi_sends_no_thinking_field_and_no_message_level_cache_marker():
    wire = Wire(answer())
    await run(KimiAnthropicProvider("kimi-k3", "k", transport=wire.transport), cache_key="s-1")

    body = wire.sent()
    assert str(wire.requests[0].url) == "https://api.moonshot.ai/anthropic/v1/messages"
    assert "thinking" not in body and "cache_control" not in json.dumps(body)
    assert body["metadata"] == {"user_id": "s-1"}


async def test_kimi_cache_key_can_be_withheld():
    wire = Wire(answer())
    await run(KimiAnthropicProvider("kimi-k3", "k", transport=wire.transport, send_cache_key=False), cache_key="s-1")
    assert "metadata" not in wire.sent()


async def test_kimi_off_mode_withholds_the_cache_key():
    wire = Wire(answer())
    await run(
        KimiAnthropicProvider("kimi-k3", "k", transport=wire.transport), cache_key="s-1", cache_mode=CacheMode.OFF
    )
    assert "metadata" not in wire.sent()


async def test_kimi_reports_reasoning_tokens_from_either_usage_object():
    start_only = Wire(
        answer(usage={"output_tokens": 5, "output_tokens_details": {"thinking_tokens": 4}}, output_tokens=9)
    )
    response = final(await run(KimiAnthropicProvider("kimi-k3", "k", transport=start_only.transport)))
    assert response.usage.reasoning_tokens == 4 and response.usage.output_tokens == 9

    at_the_end = Wire(answer(output_tokens=9, output_tokens_details={"thinking_tokens": 7}))
    response = final(await run(KimiAnthropicProvider("kimi-k3", "k", transport=at_the_end.transport)))
    assert response.usage.reasoning_tokens == 7

    not_reported = Wire(answer())
    response = final(await run(KimiAnthropicProvider("kimi-k3", "k", transport=not_reported.transport)))
    assert response.usage.reasoning_tokens == 0


async def test_kimi_sends_signed_thinking_back_unchanged_to_kimi_only():
    wire = Wire(THINKING_TOOL, answer())
    provider = KimiAnthropicProvider("kimi-k3", "k", transport=wire.transport, retry=NO_RETRY)
    tool = ToolDefinition("add", "Add", {"type": "object"})

    first = final([event async for event in provider.stream(ModelRequest(HELLO, tools=(tool,)))])
    assert first.message.provider == "kimi-anthropic"

    history = (*HELLO, first.message, ToolMessage(tool_call_id="toolu_1", name="add", content="2"))
    await run(provider, *history, tools=(tool,))
    assert wire.sent()["messages"][1]["content"][0] == {
        "type": "thinking",
        "thinking": "Let me see.",
        "signature": "sig-1",
    }


# ------------------------------------------------------------------------------------------ GLM


@pytest.mark.parametrize(
    ("model", "effort", "thinking"),
    [
        ("glm-4.5", ReasoningEffort.HIGH, None),  # before thinking existed
        ("glm-4.6", ReasoningEffort.HIGH, "enabled"),
        ("glm-4.6", ReasoningEffort.OFF, "disabled"),
        ("glm-5.3", ReasoningEffort.MEDIUM, "enabled"),
        ("glm-5.3", ReasoningEffort.OFF, None),  # only ever thinks
    ],
)
def test_glm_asks_for_thinking_only_from_the_models_that_have_it(model, effort, thinking):
    fields = GLMAnthropicProvider(model, "k").request_fields(ModelRequest(HELLO, reasoning_effort=effort))
    assert (fields.get("thinking") or {}).get("type") == thinking  # type: ignore[union-attr]  # JsonValue narrowing


async def test_glm_authenticates_with_a_bearer_token_at_the_z_ai_endpoint():
    wire = Wire(answer())
    await run(GLMAnthropicProvider("glm-5.1", "secret", transport=wire.transport))
    request = wire.requests[0]
    assert str(request.url) == "https://api.z.ai/api/anthropic/v1/messages"
    assert request.headers["authorization"] == "Bearer secret"


async def test_the_forced_tool_choice_turns_thinking_off_for_the_standard_fields():
    provider = AnthropicCompatibleProvider(model="m", api_key="k", base_url="https://g.example")
    request = ModelRequest(HELLO, tool_choice="add")
    assert provider.request_fields(request) == {"thinking": {"type": "disabled"}}
    await provider.aclose()


def test_a_tool_call_in_history_renders_as_a_tool_use_block():
    provider = AnthropicCompatibleProvider(model="m", api_key="k", base_url="https://g.example")
    messages, system = provider._messages(
        ModelRequest((AssistantMessage(content="", tool_calls=(ToolCall("c1", "add", {"a": 1}),)),))
    )
    assert messages == [
        {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "add", "input": {"a": 1}}]}
    ]
    assert system == []
