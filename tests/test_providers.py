"""Tests for provider adapters built on top of official SDKs.

Each test injects an ``httpx.MockTransport`` into the SDK's HTTP client so
the provider makes no real network calls.  The mock handler replays a canned
SSE or NDJSON body and captures the request URL, headers, and JSON payload
for assertions.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import httpx
import pytest
from google.genai import types as google_types

from zett_agent.agent import (
    Agent,
    AgentRunConfig,
)
from zett_agent.messages import (
    AgentMessage,
    AssistantMessage,
    ImageBytesSource,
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
    ModelEventType,
    ModelRequest,
    ModelUsage,
    ReasoningEffort,
    ToolDefinition,
)
from zett_agent.providers.anthropic import AnthropicProvider
from zett_agent.providers.base import (
    ProviderAuthError,
    usage_from_mapping,
)
from zett_agent.providers.deepseek import DeepSeekProvider
from zett_agent.providers.google import GoogleProvider
from zett_agent.providers.ollama import OllamaProvider, _tools_to_ollama_payload
from zett_agent.providers.openai import OpenAIProvider
from zett_agent.providers.openai_compatible import chat_image, chat_message, chat_tools


def _sse_body(events: list[dict[str, Any]]) -> bytes:
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events).encode("utf-8") + b"data: [DONE]\n\n"


def _sse_body_no_done(events: list[dict[str, Any]]) -> bytes:
    """SSE body without the OpenAI-style ``[DONE]`` sentinel (Google, etc.)."""
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events).encode("utf-8")


def _anthropic_sse_body(events: list[dict[str, Any]]) -> bytes:
    """Anthropic SSE uses ``event:`` lines alongside ``data:`` payloads."""
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events).encode("utf-8")


def _ndjson_body(objects: list[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(obj) + "\n" for obj in objects).encode("utf-8")


def _request_with_text_and_tools() -> ModelRequest:
    return ModelRequest(
        messages=(
            SystemMessage(content="Be concise."),
            UserMessage(content="What is 2+2?"),
            AgentMessage(content="Verify the arithmetic."),
        ),
        tools=(
            ToolDefinition(
                name="add",
                description="Add two integers",
                parameters={
                    "type": "object",
                    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                },
            ),
        ),
        reasoning_effort=ReasoningEffort.MEDIUM,
    )


def test_normalize_image_source_for_url() -> None:
    payload = chat_image(ImageUrlSource(url="https://example.com/cat.png"))
    assert payload == {
        "type": "image_url",
        "image_url": {
            "url": "https://example.com/cat.png",
            "detail": "auto",
        },
    }


def test_normalize_image_source_for_bytes() -> None:
    payload = chat_image(ImageBytesSource(data=b"\x89PNG", media_type="image/png"))
    assert payload["type"] == "image_url"
    assert payload["image_url"]["url"].startswith("data:image/png;base64")


async def _collect(stream):
    return [event async for event in stream]


def _mock_transport(handler) -> httpx.MockTransport:
    return httpx.MockTransport(handler)


def _chat_capture() -> tuple[dict[str, Any], httpx.MockTransport]:
    """Capture the JSON payload of one Chat Completions request."""
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            content=_sse_body(
                [
                    {"choices": [{"delta": {"content": "ok"}}]},
                    {"choices": [{"finish_reason": "stop"}]},
                ]
            ),
            headers={"content-type": "text/event-stream"},
        )

    return captured, _mock_transport(handler)


async def test_openai_chat_declares_the_prompt_cache_key() -> None:
    captured, transport = _chat_capture()
    provider = OpenAIProvider(model="gpt-4o", api_key="sk-test", transport=transport)

    await _collect(provider.stream(ModelRequest(messages=(UserMessage(content="Hello"),), cache_key="chat-42")))

    assert captured["body"]["prompt_cache_key"] == "chat-42"


async def test_openai_chat_omits_the_prompt_cache_key_when_unset() -> None:
    captured, transport = _chat_capture()
    provider = OpenAIProvider(model="gpt-4o", api_key="sk-test", transport=transport)

    await _collect(provider.stream(ModelRequest(messages=(UserMessage(content="Hello"),))))

    assert "prompt_cache_key" not in captured["body"]


async def test_openai_chat_can_suppress_the_prompt_cache_key() -> None:
    captured, transport = _chat_capture()
    provider = OpenAIProvider(
        model="gpt-4o",
        api_key="sk-test",
        transport=transport,
        send_prompt_cache_key=False,
    )

    await _collect(provider.stream(ModelRequest(messages=(UserMessage(content="Hello"),), cache_key="chat-42")))

    assert "prompt_cache_key" not in captured["body"]


@pytest.mark.parametrize(
    "mode, present", [(CacheMode.READ, True), (CacheMode.READ_WRITE, True), (CacheMode.OFF, False)]
)
async def test_openai_chat_cache_mode_controls_the_routing_key(mode, present) -> None:
    captured, transport = _chat_capture()
    provider = OpenAIProvider(model="gpt-4o", api_key="sk-test", transport=transport)

    await _collect(
        provider.stream(ModelRequest(messages=(UserMessage(content="Hello"),), cache_key="chat-42", cache_mode=mode))
    )

    assert ("prompt_cache_key" in captured["body"]) is present


async def test_deepseek_chat_routes_on_the_cache_key_only_when_asked() -> None:
    captured, transport = _chat_capture()
    request = ModelRequest(messages=(UserMessage(content="Hello"),), cache_key="chat-42")

    silent = DeepSeekProvider(model="deepseek-chat", api_key="sk-test", transport=transport)
    await _collect(silent.stream(request))
    assert "prompt_cache_key" not in captured["body"]

    routing = DeepSeekProvider(
        model="deepseek-chat",
        api_key="sk-test",
        transport=transport,
        send_prompt_cache_key=True,
    )
    await _collect(routing.stream(request))
    assert captured["body"]["prompt_cache_key"] == "chat-42"


async def test_agent_declares_the_conversation_cache_key_to_the_provider() -> None:
    captured, transport = _chat_capture()
    provider = OpenAIProvider(model="gpt-4o", api_key="sk-test", transport=transport)
    agent = await Agent.create(provider, config=AgentRunConfig(session_id="chat-42"))
    try:
        await agent.run("Hello")
    finally:
        await provider.aclose()

    assert captured["body"]["prompt_cache_key"] == "chat-42"


def _usage_transport(usage: dict[str, Any]) -> httpx.MockTransport:
    """Replay one chat stream whose final chunk carries provider-supplied usage."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = _sse_body(
            [
                {"choices": [{"delta": {"content": "ok"}}]},
                {"choices": [], "usage": usage},
            ]
        )
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    return _mock_transport(handler)


async def test_chat_usage_reports_unknown_when_a_gateway_omits_cache_counters() -> None:
    transport = _usage_transport({"prompt_tokens": 4040, "completion_tokens": 13, "total_tokens": 4053})
    provider = OpenAIProvider(model="deepseek-flash", api_key="sk-test", transport=transport)

    events = await _collect(provider.stream(ModelRequest(messages=(UserMessage(content="Hello"),))))

    usage = events[-1].response.usage
    assert usage.input_tokens == 4040
    assert usage.cache_reported is False
    assert usage.cache_hit_rate is None
    await provider.aclose()


async def test_chat_usage_reads_cache_counters_relayed_from_another_protocol() -> None:
    transport = _usage_transport(
        {
            "prompt_tokens": 4000,
            "completion_tokens": 5,
            "total_tokens": 4005,
            "input_tokens_details": {"cached_tokens": 3840, "cache_write_tokens": 12},
        }
    )
    provider = OpenAIProvider(model="deepseek-flash", api_key="sk-test", transport=transport)

    events = await _collect(provider.stream(ModelRequest(messages=(UserMessage(content="Hello"),))))

    usage = events[-1].response.usage
    assert usage.cache_read_tokens == 3840
    assert usage.cache_write_tokens == 12
    assert usage.cache_hit_rate == pytest.approx(0.96)
    await provider.aclose()


def _environment_proxy_urls(client: httpx.AsyncClient) -> dict[str, str]:
    """Inspect HTTPX transports to verify terminal proxy variables were applied."""
    proxies = {}
    for pattern, transport in client._mounts.items():
        pool = getattr(transport, "_pool", None)
        proxy_url = getattr(pool, "_proxy_url", None)
        if proxy_url is not None:
            proxies[pattern.pattern] = bytes(proxy_url).decode("ascii").removesuffix("/")
    return proxies


@pytest.mark.parametrize("provider_name", ["openai", "deepseek", "anthropic", "google", "ollama"])
async def test_provider_uses_terminal_http_and_https_proxy_environment(monkeypatch, provider_name: str) -> None:
    for variable in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
    ):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:18080")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:18443")

    match provider_name:
        case "openai":
            provider = OpenAIProvider(model="gpt-4o", api_key="test")
            client = provider._http_client
        case "deepseek":
            provider = DeepSeekProvider(model="deepseek-chat", api_key="test")
            client = provider._http_client
        case "anthropic":
            provider = AnthropicProvider(model="claude", api_key="test")
            client = provider._http_client
        case "google":
            provider = GoogleProvider(model="gemini", api_key="test")
            client = provider._http_client
        case "ollama":
            provider = OllamaProvider(model="llama")
            client = provider._client._client
        case _:
            raise AssertionError(f"Unhandled provider: {provider_name}")

    try:
        assert _environment_proxy_urls(client) == {
            "https://": "http://127.0.0.1:18443",
            "http://": "http://127.0.0.1:18080",
        }
    finally:
        await provider.aclose()


def test_message_to_openai_payload_supports_text_and_image_parts() -> None:
    message = UserMessage(
        content=[TextContent(text="hello"), ImageContent(source=ImageUrlSource(url="https://example.com/a.png"))]
    )
    payload = chat_message(message)
    assert payload == {
        "role": "user",
        "content": [
            {"type": "text", "text": "hello"},
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png", "detail": "auto"}},
        ],
    }


def test_message_to_openai_payload_supports_image_bytes_parts() -> None:
    message = UserMessage(content=[ImageContent(source=ImageBytesSource(data=b"\x01\x02", media_type="image/jpeg"))])
    payload = chat_message(message)
    assert payload["role"] == "user"
    block = payload["content"][0]
    assert block["type"] == "image_url"
    assert block["image_url"]["url"].startswith("data:image/jpeg;base64")


def test_usage_from_mapping_normalizes_openai_token_details() -> None:
    usage = usage_from_mapping(
        {
            "prompt_tokens": 120,
            "completion_tokens": 45,
            "total_tokens": 165,
            "prompt_tokens_details": {"cached_tokens": 80},
            "completion_tokens_details": {"reasoning_tokens": 30},
        }
    )

    assert usage.input_tokens == 120
    assert usage.output_tokens == 45
    assert usage.cache_read_tokens == 80
    assert usage.cache_write_tokens == 0
    assert usage.reasoning_tokens == 30
    assert usage.total_tokens == 165
    assert usage.cache_hit_rate == pytest.approx(80 / 120)


def test_model_usage_rejects_negative_counters_and_handles_empty_input() -> None:
    with pytest.raises(ValueError, match="cannot be negative"):
        ModelUsage(input_tokens=-1)
    with pytest.raises(ValueError, match="cache_read_tokens cannot exceed"):
        ModelUsage(input_tokens=1, cache_read_tokens=2)
    with pytest.raises(ValueError, match="cache_write_tokens cannot exceed"):
        ModelUsage(input_tokens=1, cache_write_tokens=2)
    with pytest.raises(ValueError, match="reasoning_tokens cannot exceed"):
        ModelUsage(output_tokens=1, reasoning_tokens=2)
    assert ModelUsage().cache_hit_rate is None


def test_model_usage_separates_an_unreported_cache_from_a_miss() -> None:
    miss = ModelUsage(input_tokens=100, output_tokens=5, cache_read_tokens=0)
    assert miss.cache_reported is True
    assert miss.cache_hit_rate == 0.0

    unknown = ModelUsage(input_tokens=100, output_tokens=5, cache_reported=False)
    assert unknown.cache_read_tokens == 0
    assert unknown.cache_hit_rate is None


def test_usage_from_mapping_normalizes_deepseek_cache_counters() -> None:
    usage = usage_from_mapping(
        {
            "prompt_tokens": 120,
            "completion_tokens": 45,
            "total_tokens": 165,
            "prompt_cache_hit_tokens": 80,
            "prompt_cache_miss_tokens": 40,
            "completion_tokens_details": {"reasoning_tokens": 30},
        }
    )

    assert usage.input_tokens == 120
    assert usage.output_tokens == 45
    assert usage.cache_read_tokens == 80
    assert usage.cache_write_tokens == 0
    assert usage.reasoning_tokens == 30
    assert usage.total_tokens == 165


def test_usage_from_mapping_accepts_relayed_cache_shapes() -> None:
    responses_shaped = usage_from_mapping(
        {
            "prompt_tokens": 1000,
            "completion_tokens": 10,
            "input_tokens_details": {"cached_tokens": 900, "cache_write_tokens": 20},
        }
    )
    assert responses_shaped.cache_read_tokens == 900
    assert responses_shaped.cache_write_tokens == 20
    assert responses_shaped.cache_reported is True
    assert responses_shaped.cache_hit_rate == pytest.approx(0.9)

    anthropic_shaped = usage_from_mapping(
        {
            "input_tokens": 1000,
            "output_tokens": 10,
            "cache_read_input_tokens": 640,
            "cache_creation_input_tokens": 64,
        }
    )
    assert anthropic_shaped.input_tokens == 1000
    assert anthropic_shaped.output_tokens == 10
    assert anthropic_shaped.cache_read_tokens == 640
    assert anthropic_shaped.cache_write_tokens == 64


def test_usage_from_mapping_marks_a_cache_silent_gateway_as_unknown() -> None:
    usage = usage_from_mapping({"prompt_tokens": 4040, "completion_tokens": 13, "total_tokens": 4053})

    assert usage.input_tokens == 4040
    assert usage.cache_read_tokens == 0
    assert usage.cache_reported is False
    assert usage.cache_hit_rate is None


def test_usage_from_mapping_leaves_a_write_only_payload_unknown() -> None:
    """What was written is not what was read: the hit rate was never measured."""
    usage = usage_from_mapping(
        {"prompt_tokens": 1000, "completion_tokens": 10, "input_tokens_details": {"cache_write_tokens": 20}}
    )

    assert usage.cache_write_tokens == 20
    assert usage.cache_reported is False
    assert usage.cache_hit_rate is None


def test_chat_completion_tools_ignore_deferred_loading_marker() -> None:
    rendered = chat_tools(
        (ToolDefinition("later", "Deferred only on Responses API", {"type": "object"}, deferred=True),)
    )
    assert rendered == [
        {
            "type": "function",
            "function": {
                "name": "later",
                "description": "Deferred only on Responses API",
                "parameters": {"type": "object"},
            },
        }
    ]


def test_chat_ollama_and_google_reject_a_local_tool_search_tool() -> None:
    search = ToolDefinition("find_tools", "Find tools", {"type": "object"}, local_tool_search=True)

    with pytest.raises(ValueError, match="client-side tool search"):
        chat_tools((search,))
    with pytest.raises(ValueError, match="client-side tool search"):
        _tools_to_ollama_payload((search,))
    with pytest.raises(ValueError, match="client-side tool search"):
        GoogleProvider._google_tools(
            google_types,
            ModelRequest(messages=(UserMessage(content="Hello"),), tools=(search,)),
        )


# ----------------------------------------------------------------------
# OpenAI
# ----------------------------------------------------------------------


async def test_openai_provider_streams_text_and_usage() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content)
        body = _sse_body(
            [
                {"choices": [{"delta": {"content": "Hello"}}]},
                {"choices": [{"delta": {"content": " world"}}]},
                {
                    "choices": [{"finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 5,
                        "completion_tokens": 2,
                        "prompt_tokens_details": {"cached_tokens": 3},
                        "completion_tokens_details": {"reasoning_tokens": 1},
                    },
                },
            ]
        )
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    provider = OpenAIProvider(
        model="gpt-4o",
        api_key="sk-test",
        transport=_mock_transport(handler),
    )
    events = await _collect(provider.stream(_request_with_text_and_tools()))

    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    assert captured["headers"]["authorization"] == "Bearer sk-test"
    assert captured["body"]["model"] == "gpt-4o"
    assert captured["body"]["stream"] is True
    assert captured["body"]["stream_options"] == {"include_usage": True}
    assert captured["body"]["messages"][0] == {"role": "system", "content": "Be concise."}
    assert captured["body"]["messages"][1] == {"role": "user", "content": "What is 2+2?"}
    assert captured["body"]["messages"][2] == {"role": "user", "content": "Verify the arithmetic."}
    assert captured["body"]["tools"][0]["function"]["name"] == "add"
    assert captured["body"]["reasoning_effort"] == "medium"
    assert captured["body"]["parallel_tool_calls"] is True

    deltas = [event.delta for event in events if event.type == ModelEventType.TEXT_DELTA]
    assert deltas == ["Hello", " world"]
    response = [event for event in events if event.type == ModelEventType.RESPONSE][0].response
    assert response.message.content == "Hello world"
    assert response.usage.input_tokens == 5
    assert response.usage.output_tokens == 2
    assert response.usage.cache_read_tokens == 3
    assert response.usage.reasoning_tokens == 1
    assert response.message.provider == "openai"


async def test_openai_provider_streams_request_with_multimodal_user_content() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            content=_sse_body([{"choices": [{"finish_reason": "stop"}]}]),
            headers={"content-type": "text/event-stream"},
        )

    provider = OpenAIProvider(model="gpt-4o", api_key="sk-test", transport=_mock_transport(handler))
    request = ModelRequest(
        messages=(
            UserMessage(
                content=[
                    TextContent("Write a caption"),
                    ImageContent(source=ImageUrlSource(url="https://example.com/pic.png")),
                    ImageContent(source=ImageBytesSource(data=b"\x89PNG", media_type="image/png")),
                ]
            ),
        ),
        reasoning_effort=ReasoningEffort.OFF,
    )
    await _collect(provider.stream(request))

    message = captured["body"]["messages"][0]
    assert message["role"] == "user"
    assert message["content"][0] == {"type": "text", "text": "Write a caption"}
    assert message["content"][1]["type"] == "image_url"
    assert message["content"][1]["image_url"]["url"] == "https://example.com/pic.png"
    assert message["content"][2]["type"] == "image_url"
    assert message["content"][2]["image_url"]["url"].startswith("data:image/png;base64")


async def test_openai_provider_streams_tool_calls() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = _sse_body(
            [
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_1",
                                        "function": {"name": "add", "arguments": '{"a":'},
                                    }
                                ]
                            }
                        }
                    ]
                },
                {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": ' 2, "b": 2}'}}]}}]},
                {"choices": [{"finish_reason": "tool_calls"}]},
            ]
        )
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    provider = OpenAIProvider(model="gpt-4o", api_key="sk-test", transport=_mock_transport(handler))
    events = await _collect(provider.stream(_request_with_text_and_tools()))

    deltas = [event.tool_call_delta for event in events if event.type == ModelEventType.TOOL_CALL_DELTA]
    assert deltas[0].index == 0 and deltas[0].name_delta == "add"
    response = [event for event in events if event.type == ModelEventType.RESPONSE][0].response
    assert response.message.tool_calls == (ToolCall(id="call_1", name="add", arguments={"a": 2, "b": 2}),)
    assert response.finish_reason == "tool_calls"


async def test_openai_provider_raises_on_auth_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            content=json.dumps({"error": {"message": "Invalid API key", "type": "invalid_request_error"}}).encode(),
            headers={"content-type": "application/json"},
        )

    provider = OpenAIProvider(model="gpt-4o", api_key="bad", transport=_mock_transport(handler))
    with pytest.raises(ProviderAuthError):
        await _collect(provider.stream(_request_with_text_and_tools()))


async def test_openai_provider_flags_invalid_tool_arguments_for_the_model() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = _sse_body(
            [
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_1",
                                        "function": {"name": "add", "arguments": "not-json"},
                                    }
                                ]
                            }
                        }
                    ]
                },
                {"choices": [{"finish_reason": "tool_calls"}]},
            ]
        )
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    provider = OpenAIProvider(model="gpt-4o", api_key="sk-test", transport=_mock_transport(handler))
    events = await _collect(provider.stream(_request_with_text_and_tools()))

    [call] = [event for event in events if event.type == ModelEventType.RESPONSE][0].response.message.tool_calls
    assert (call.id, call.name, call.arguments) == ("call_1", "add", {})
    assert call.error is not None and "Invalid tool-call arguments for index 0" in call.error


# ----------------------------------------------------------------------
# DeepSeek
# ----------------------------------------------------------------------


async def test_deepseek_provider_streams_reasoning_content() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        body = _sse_body(
            [
                {"choices": [{"delta": {"reasoning_content": "thinking hard"}}]},
                {"choices": [{"delta": {"content": "4"}}]},
                {"choices": [{"finish_reason": "stop"}]},
            ]
        )
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    provider = DeepSeekProvider(model="deepseek-reasoner", api_key="sk-test", transport=_mock_transport(handler))
    events = await _collect(provider.stream(_request_with_text_and_tools()))

    assert captured["body"]["model"] == "deepseek-reasoner"
    assert captured["body"]["messages"][2] == {"role": "user", "content": "Verify the arithmetic."}
    assert "reasoning_effort" not in captured["body"]
    assert captured["body"]["thinking"] == {"type": "enabled"}
    reasoning = [event.delta for event in events if event.type == ModelEventType.REASONING_DELTA]
    assert reasoning == ["thinking hard"]
    response = [event for event in events if event.type == ModelEventType.RESPONSE][0].response
    assert response.message.reasoning == "thinking hard"
    assert response.message.content == "4"
    assert response.message.provider == "deepseek"


async def test_deepseek_provider_disables_thinking_for_off_effort() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            content=_sse_body([{"choices": [{"finish_reason": "stop"}]}]),
            headers={"content-type": "text/event-stream"},
        )

    provider = DeepSeekProvider(model="deepseek-chat", api_key="sk-test", transport=_mock_transport(handler))
    request = ModelRequest(
        messages=(UserMessage(content="hi"),),
        reasoning_effort=ReasoningEffort.OFF,
    )
    await _collect(provider.stream(request))
    assert captured["body"]["thinking"] == {"type": "disabled"}


# ----------------------------------------------------------------------
# Anthropic
# ----------------------------------------------------------------------


async def test_anthropic_provider_streams_text_and_tool_use() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content)
        body = _anthropic_sse_body(
            [
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "content": [],
                        "model": "claude-3-5-sonnet",
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {
                            "input_tokens": 2,
                            "cache_read_input_tokens": 6,
                            "cache_creation_input_tokens": 2,
                            "output_tokens": 0,
                        },
                    },
                },
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Let me add"}},
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": " those."}},
                {"type": "content_block_stop", "index": 0},
                {
                    "type": "content_block_start",
                    "index": 1,
                    "content_block": {"type": "tool_use", "id": "toolu_1", "name": "add"},
                },
                {
                    "type": "content_block_delta",
                    "index": 1,
                    "delta": {"type": "input_json_delta", "partial_json": '{"a":'},
                },
                {
                    "type": "content_block_delta",
                    "index": 1,
                    "delta": {"type": "input_json_delta", "partial_json": ' 2, "b": 2}'},
                },
                {"type": "content_block_stop", "index": 1},
                {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 18}},
                {"type": "message_stop"},
            ]
        )
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    provider = AnthropicProvider(
        model="claude-3-5-sonnet",
        api_key="sk-ant",
        base_url="https://api.anthropic.com",
        transport=_mock_transport(handler),
    )
    events = await _collect(provider.stream(_request_with_text_and_tools()))

    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    assert captured["headers"]["x-api-key"] == "sk-ant"
    assert captured["headers"]["anthropic-version"] == "2023-06-01"
    # Pydantic-free caching: the system prompt becomes a block so it can carry a
    # breakpoint, and the last tool plus the newest turn are marked too.
    assert captured["body"]["system"] == [
        {"type": "text", "text": "Be concise.", "cache_control": {"type": "ephemeral"}}
    ]
    assert captured["body"]["messages"][1] == {
        "role": "user",
        "content": [{"type": "text", "text": "Verify the arithmetic.", "cache_control": {"type": "ephemeral"}}],
    }
    assert captured["body"]["messages"][0]["role"] == "user"
    assert captured["body"]["tools"][0]["name"] == "add"
    assert "input_schema" in captured["body"]["tools"][0]
    assert captured["body"]["tools"][0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in captured["body"]["messages"][0]["content"][0]
    assert json.dumps(captured["body"]).count("cache_control") == 3
    # display is left unset: the API documents summarized as its default. The level travels as an
    # effort, not as a token budget, so max_tokens is the configured value.
    assert captured["body"]["thinking"] == {"type": "adaptive"}
    assert captured["body"]["output_config"] == {"effort": "medium"}
    assert captured["body"]["max_tokens"] == provider.max_tokens

    text = [event.delta for event in events if event.type == ModelEventType.TEXT_DELTA]
    assert text == ["Let me add", " those."]
    response = [event for event in events if event.type == ModelEventType.RESPONSE][0].response
    assert response.message.content == "Let me add those."
    assert response.message.tool_calls == (ToolCall(id="toolu_1", name="add", arguments={"a": 2, "b": 2}),)
    assert response.finish_reason == "tool_use"
    assert response.usage.input_tokens == 10
    assert response.usage.output_tokens == 18
    assert response.usage.cache_read_tokens == 6
    assert response.usage.cache_write_tokens == 2
    assert response.message.provider == "anthropic"


async def test_anthropic_stream_reads_delta_events_without_dumping_them(monkeypatch) -> None:
    from anthropic.types import RawContentBlockDeltaEvent, RawContentBlockStopEvent, RawMessageStopEvent

    def fail_dump(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("delta and stop events must be read directly, not dumped")

    for event_type in (RawContentBlockDeltaEvent, RawContentBlockStopEvent, RawMessageStopEvent):
        monkeypatch.setattr(event_type, "model_dump", fail_dump)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=_anthropic_sse_body(
                [
                    {
                        "type": "message_start",
                        "message": {"id": "msg_1", "usage": {"input_tokens": 5, "output_tokens": 0}},
                    },
                    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hel"}},
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "lo"}},
                    {"type": "content_block_stop", "index": 0},
                    {
                        "type": "content_block_start",
                        "index": 1,
                        "content_block": {"type": "tool_use", "id": "toolu_1", "name": "add", "input": {}},
                    },
                    {
                        "type": "content_block_delta",
                        "index": 1,
                        "delta": {"type": "input_json_delta", "partial_json": '{"a": 1}'},
                    },
                    {"type": "content_block_stop", "index": 1},
                    {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 3}},
                    {"type": "message_stop"},
                ]
            ),
            headers={"content-type": "text/event-stream"},
        )

    provider = AnthropicProvider(
        model="claude-3-5-sonnet",
        api_key="sk-ant",
        base_url="https://api.anthropic.com",
        transport=_mock_transport(handler),
    )
    events = await _collect(provider.stream(ModelRequest(messages=(UserMessage(content="Hello"),))))

    text = "".join(event.delta for event in events if event.type is ModelEventType.TEXT_DELTA)
    assert text == "Hello"
    response = [event for event in events if event.type is ModelEventType.RESPONSE][0].response
    assert response.message.tool_calls == (ToolCall(id="toolu_1", name="add", arguments={"a": 1}),)


async def test_anthropic_provider_sends_the_prepared_body_without_messages_create(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            content=_anthropic_sse_body(
                [
                    {
                        "type": "message_start",
                        "message": {"id": "msg_1", "usage": {"input_tokens": 5, "output_tokens": 0}},
                    },
                    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Done."}},
                    {"type": "content_block_stop", "index": 0},
                    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
                    {"type": "message_stop"},
                ]
            ),
            headers={"content-type": "text/event-stream"},
        )

    provider = AnthropicProvider(
        model="claude-3-5-sonnet",
        api_key="sk-ant",
        base_url="https://api.anthropic.com",
        transport=_mock_transport(handler),
        extra_body={"metadata": {"user_id": "u-1"}, "thinking": {"type": "enabled"}, "max_tokens": 77},
    )

    async def fail_create(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the SDK's typed messages.create path must not run")

    monkeypatch.setattr(provider._client.messages, "create", fail_create)
    events = await _collect(
        provider.stream(
            ModelRequest(
                messages=(UserMessage(content="Hello"),),
                reasoning_effort=ReasoningEffort.MEDIUM,
            )
        )
    )

    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    assert captured["body"]["metadata"] == {"user_id": "u-1"}
    # extra_body merges into the prepared body last, so it overrides both the adapter's
    # request fields (thinking) and a built body key (max_tokens).
    assert captured["body"]["thinking"] == {"type": "enabled"}
    assert captured["body"]["max_tokens"] == 77
    assert captured["body"]["output_config"] == {"effort": "medium"}
    assert "extra_body" not in captured["body"]
    assert [event.delta for event in events if event.type is ModelEventType.TEXT_DELTA] == ["Done."]


async def test_anthropic_provider_can_disable_prompt_cache() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            content=_anthropic_sse_body(
                [
                    {"type": "message_start", "message": {"id": "msg_1", "usage": {"input_tokens": 5}}},
                    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hi"}},
                    {"type": "content_block_stop", "index": 0},
                    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
                    {"type": "message_stop"},
                ]
            ),
            headers={"content-type": "text/event-stream"},
        )

    provider = AnthropicProvider(
        model="claude-3-5-sonnet",
        api_key="sk-ant",
        base_url="https://api.anthropic.com",
        transport=_mock_transport(handler),
        prompt_cache=False,
    )
    await _collect(provider.stream(_request_with_text_and_tools()))

    assert captured["body"]["system"] == "Be concise."
    assert "cache_control" not in json.dumps(captured["body"])


@pytest.mark.parametrize("mode", [CacheMode.READ, CacheMode.OFF])
async def test_anthropic_provider_cache_mode_narrows_the_breakpoints(mode) -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            content=_anthropic_sse_body(
                [
                    {"type": "message_start", "message": {"id": "msg_1", "usage": {"input_tokens": 5}}},
                    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hi"}},
                    {"type": "content_block_stop", "index": 0},
                    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
                    {"type": "message_stop"},
                ]
            ),
            headers={"content-type": "text/event-stream"},
        )

    provider = AnthropicProvider(
        model="claude-3-5-sonnet",
        api_key="sk-ant",
        base_url="https://api.anthropic.com",
        transport=_mock_transport(handler),
    )
    await _collect(provider.stream(replace(_request_with_text_and_tools(), cache_mode=mode)))

    body = captured["body"]
    if mode is CacheMode.OFF:
        assert "cache_control" not in json.dumps(body)
    else:
        # Exactly the stable prefix stays readable; the new turn is not marked.
        assert json.dumps(body).count("cache_control") == 2
        assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
        assert body["tools"][0]["cache_control"] == {"type": "ephemeral"}
        assert "cache_control" not in body["messages"][-1]["content"][-1]


async def test_anthropic_provider_streams_thinking_delta() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = _anthropic_sse_body(
            [
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "content": [],
                        "model": "claude-3-5-sonnet",
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 1, "output_tokens": 0},
                    },
                },
                {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "thinking_delta", "thinking": "reasoning"},
                },
                {"type": "content_block_stop", "index": 0},
                {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "answer"}},
                {"type": "content_block_stop", "index": 1},
                {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 5}},
                {"type": "message_stop"},
            ]
        )
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    provider = AnthropicProvider(
        model="claude-3-5-sonnet",
        api_key="sk-ant",
        base_url="https://api.anthropic.com",
        transport=_mock_transport(handler),
    )
    events = await _collect(provider.stream(_request_with_text_and_tools()))

    reasoning = [event.delta for event in events if event.type == ModelEventType.REASONING_DELTA]
    assert reasoning == ["reasoning"]
    response = [event for event in events if event.type == ModelEventType.RESPONSE][0].response
    assert response.message.reasoning == "reasoning"
    assert response.message.content == "answer"


async def test_anthropic_provider_streams_request_with_tool_and_multimodal_blocks() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            content=_anthropic_sse_body(
                [
                    {
                        "type": "message_start",
                        "message": {
                            "id": "msg_1",
                            "type": "message",
                            "role": "assistant",
                            "content": [],
                            "model": "claude-3-5-sonnet",
                            "stop_reason": None,
                            "stop_sequence": None,
                            "usage": {"input_tokens": 1, "output_tokens": 0},
                        },
                    },
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "text", "text": ""},
                    },
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "done"}},
                    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 4}},
                    {"type": "message_stop"},
                ]
            ),
            headers={"content-type": "text/event-stream"},
        )

    request = ModelRequest(
        messages=(
            SystemMessage(content="Use tools precisely."),
            UserMessage(
                content=[
                    TextContent("Please add"),
                    ImageContent(source=ImageUrlSource(url="https://example.com/chart.png")),
                ]
            ),
            AssistantMessage(content="", tool_calls=(ToolCall(id="toolu_1", name="add", arguments={"a": 1, "b": 2}),)),
            ToolMessage(content='{"ok":true}', tool_call_id="toolu_1", name="add"),
        ),
        tools=(ToolDefinition("add", "Add values", {"type": "object"}),),
        reasoning_effort=ReasoningEffort.OFF,
        parallel_tool_call=False,
    )
    provider = AnthropicProvider(model="claude-3-5-sonnet", api_key="sk-ant", transport=_mock_transport(handler))
    await _collect(provider.stream(request))

    user_message = captured["body"]["messages"][0]
    assistant_message = captured["body"]["messages"][1]
    tool_message = captured["body"]["messages"][2]
    assert user_message["role"] == "user"
    assert user_message["content"] == [
        {"type": "text", "text": "Please add"},
        {"type": "image", "source": {"type": "url", "url": "https://example.com/chart.png"}},
    ]
    assert assistant_message["role"] == "assistant"
    assert assistant_message["content"] == [
        {"type": "tool_use", "id": "toolu_1", "name": "add", "input": {"a": 1, "b": 2}},
    ]
    assert tool_message["role"] == "user"
    assert captured["body"]["tool_choice"] == {
        "type": "auto",
        "disable_parallel_tool_use": True,
    }
    assert tool_message["content"] == [
        {
            "type": "tool_result",
            "tool_use_id": "toolu_1",
            "content": '{"ok":true}',
            "is_error": False,
            # The newest turn is the conversation cache breakpoint.
            "cache_control": {"type": "ephemeral"},
        }
    ]


# ----------------------------------------------------------------------
# Google
# ----------------------------------------------------------------------


async def test_google_provider_streams_text_and_function_call() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content)
        body = _sse_body_no_done(
            [
                {"candidates": [{"content": {"role": "model", "parts": [{"text": "Let me"}]}, "finishReason": None}]},
                {
                    "candidates": [
                        {"content": {"role": "model", "parts": [{"text": " compute."}]}, "finishReason": None}
                    ]
                },
                {
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [{"functionCall": {"name": "add", "args": {"a": 2, "b": 2}}}],
                            },
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 7,
                        "candidatesTokenCount": 4,
                        "thoughtsTokenCount": 12,
                        "cachedContentTokenCount": 3,
                    },
                },
            ]
        )
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    provider = GoogleProvider(model="gemini-1.5-pro", api_key="google-key", transport=_mock_transport(handler))
    events = await _collect(provider.stream(_request_with_text_and_tools()))

    assert captured["headers"]["x-goog-api-key"] == "google-key"
    system_instruction = captured["body"]["systemInstruction"]
    assert system_instruction["parts"] == [{"text": "Be concise."}]
    assert captured["body"]["contents"][0]["role"] == "user"
    assert captured["body"]["contents"][0]["parts"] == [{"text": "What is 2+2?"}]
    assert captured["body"]["contents"][1] == {"role": "user", "parts": [{"text": "Verify the arithmetic."}]}
    assert captured["body"]["tools"][0]["functionDeclarations"][0]["name"] == "add"
    assert captured["body"]["generationConfig"]["thinkingConfig"] == {"thinking_budget": 8192, "include_thoughts": True}

    text = [event.delta for event in events if event.type == ModelEventType.TEXT_DELTA]
    assert text == ["Let me", " compute."]
    response = [event for event in events if event.type == ModelEventType.RESPONSE][0].response
    assert response.message.content == "Let me compute."
    assert response.message.tool_calls == (ToolCall(id="call_0", name="add", arguments={"a": 2, "b": 2}),)
    assert response.finish_reason == "STOP"
    assert response.usage.input_tokens == 7
    assert response.usage.output_tokens == 16
    assert response.usage.reasoning_tokens == 12
    assert response.usage.cache_read_tokens == 3
    assert response.message.provider == "google"


# ----------------------------------------------------------------------
# Ollama
# ----------------------------------------------------------------------


async def test_ollama_provider_streams_text_and_tool_calls() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content)
        body = _ndjson_body(
            [
                {"message": {"role": "assistant", "content": "Let me add"}, "done": False},
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "add", "arguments": {"a": 2, "b": 2}},
                            }
                        ],
                    },
                    "done": False,
                },
                {
                    "message": {"role": "assistant", "content": ""},
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 6,
                    "eval_count": 9,
                },
            ]
        )
        return httpx.Response(200, content=body, headers={"content-type": "application/x-ndjson"})

    provider = OllamaProvider(model="llama3.1", transport=_mock_transport(handler))
    events = await _collect(provider.stream(_request_with_text_and_tools()))

    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["body"]["model"] == "llama3.1"
    assert captured["body"]["messages"][2] == {"role": "user", "content": "Verify the arithmetic."}
    assert captured["body"]["messages"][0] == {"role": "system", "content": "Be concise."}
    assert captured["body"]["messages"][1] == {"role": "user", "content": "What is 2+2?"}
    assert captured["body"]["tools"][0]["function"]["name"] == "add"

    text = [event.delta for event in events if event.type == ModelEventType.TEXT_DELTA]
    assert text == ["Let me add"]
    response = [event for event in events if event.type == ModelEventType.RESPONSE][0].response
    assert response.message.content == "Let me add"
    assert response.message.tool_calls == (ToolCall(id="call_0", name="add", arguments={"a": 2, "b": 2}),)
    assert response.finish_reason == "stop"
    assert response.usage.input_tokens == 6
    assert response.usage.output_tokens == 9
    assert response.usage.cache_read_tokens == 0
    assert response.usage.cache_write_tokens == 0
    assert response.usage.cache_reported is False
    assert response.usage.cache_hit_rate is None
    assert response.message.provider == "ollama"


async def test_anthropic_truncated_tool_call_is_reported_instead_of_failing_the_request() -> None:
    """A tool block cut off mid-stream (relay drop or output limit) must not abort the turn."""
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            content=_anthropic_sse_body(
                [
                    {"type": "message_start", "message": {"id": "msg_1", "usage": {"input_tokens": 5}}},
                    {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hm"}},
                    {"type": "content_block_stop", "index": 0},
                    {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
                    {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Writing."}},
                    {"type": "content_block_stop", "index": 1},
                    {
                        "type": "content_block_start",
                        "index": 2,
                        "content_block": {"type": "tool_use", "id": "toolu_9", "name": "write_file"},
                    },
                    {
                        "type": "content_block_delta",
                        "index": 2,
                        "delta": {"type": "input_json_delta", "partial_json": '{"path": "a.md", "content": "hi"'},
                    },
                    {"type": "content_block_stop", "index": 2},
                    {"type": "message_delta", "delta": {"stop_reason": "max_tokens"}, "usage": {"output_tokens": 9}},
                    {"type": "message_stop"},
                ]
            ),
            headers={"content-type": "text/event-stream"},
        )

    provider = AnthropicProvider(
        model="claude-sonnet",
        api_key="sk-ant",
        transport=_mock_transport(handler),
        max_tokens=2048,
    )
    events = await _collect(provider.stream(_request_with_text_and_tools()))

    # Adaptive thinking has no budget to add: max_tokens is the configured value.
    assert captured["body"]["max_tokens"] == 2048
    response = [event for event in events if event.type == ModelEventType.RESPONSE][0].response
    [call] = response.message.tool_calls
    assert (call.id, call.name, call.arguments) == ("toolu_9", "write_file", {})
    assert call.error is not None and "output limit" in call.error and "not run" in call.error
    # The signed replay block keeps a valid (empty) input object, so history stays replayable.
    tool_block = [block for block in response.message.replay_blocks if block["type"] == "tool_use"][0]
    assert tool_block["input"] == {}


def test_anthropic_provider_validates_max_tokens() -> None:
    assert AnthropicProvider(model="m", api_key="k").max_tokens == 16_384
    for invalid in (0, -1, True, "10"):
        with pytest.raises(ValueError, match="max_tokens"):
            AnthropicProvider(model="m", api_key="k", max_tokens=invalid)  # type: ignore[arg-type]
