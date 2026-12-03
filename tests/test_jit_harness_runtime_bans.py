"""Opt-in runtime bans apply to one turn, not to its history or the next turn."""

import asyncio
from dataclasses import replace

import pytest

from jit_support import seed_repo
from zett_agent.agent import Agent, AgentRunConfig
from zett_agent.extensions.base import AgentExtension
from zett_agent.extensions.memory import InMemoryMessageAccumulator
from zett_agent.extensions.tool_guidelines import ToolGuidancePlacement, ToolGuidelinesExtension
from zett_agent.jit_harness import JITHarnessExtension, SubprocessToolHost
from zett_agent.jit_harness.repo import MANAGEMENT_NAMES
from zett_agent.messages import AssistantMessage, SystemMessage, ToolCall, ToolMessage
from zett_agent.model import ModelEvent, ModelResponse, ServerToolDefinition
from zett_agent.tools.base import tool


@tool(guidelines="Use this known good tool.")
def keep() -> str:
    """Keep this tool available."""
    return "ok"


@tool(guidelines="Must not appear when banned.")
def blocked() -> str:
    """Return a value that must not appear in the banned turn."""
    return "ran"


MCP_TOOL = replace(blocked, name="browser__click")
COMPOSE = '''\
@tool(guidelines="Compose a local tool.")
async def compose() -> str:
    """Invoke another tool."""
    return await harness.call_tool("blocked")
'''


class Script:
    def __init__(self):
        self.requests = []
        self.calls = ()

    async def stream(self, request):
        self.requests.append(request)
        calls, self.calls = self.calls, ()
        yield ModelEvent.completed(ModelResponse(AssistantMessage(content="" if calls else "ok", tool_calls=calls)))


async def run(agent, session="s", **kwargs):
    return await agent.run("go", config=AgentRunConfig(session), **kwargs)


def offered(request):
    return {tool.name for tool in request.tools}


def system_text(request):
    return "\n".join(message.content for message in request.messages if isinstance(message, SystemMessage))


async def test_runtime_bans_are_opt_in_not_a_change_to_repository_validation(tmp_path):
    repo = seed_repo(tmp_path, "s", {})
    (repo / "BAN_TOOLS").write_text("blocked\nrepo_load\n", encoding="utf-8")
    jit = JITHarnessExtension(tmp_path)
    model = Script()
    model.calls = (ToolCall("default", "blocked", {}),)
    agent = await Agent.create(model, tools=[blocked], extensions=[jit])
    await run(agent)
    assert {"blocked", "repo_load"} <= offered(model.requests[0])
    result = next(message for message in model.requests[1].messages if isinstance(message, ToolMessage))
    assert result.success and "ran" in result.content


@pytest.mark.parametrize("host_factory", [None, SubprocessToolHost])
async def test_snapshot_filters_late_registrations_dispatch_and_nested_calls_without_rewriting_history(
    tmp_path, host_factory
):
    repo = seed_repo(tmp_path, "s", {"compose": COMPOSE})
    bans = repo / "BAN_TOOLS"
    jit = JITHarnessExtension(tmp_path, enforce_ban_tools=True, manage_base_tools=False, host_factory=host_factory)

    class Late(AgentExtension):
        priority = jit.priority + 1

        async def on_tool(self, context):
            context.register_tool(MCP_TOOL)
            context.register_server_tool(ServerToolDefinition("hosted"))

        async def on_state(self, context):
            if bans.exists():
                assert "blocked" not in context.tools and MCP_TOOL.name not in context.tools
                context.register_tool(blocked)
                assert "blocked" not in context.tools

        async def on_model_request(self, context, request, call_next):
            # Simulate independent provider schema middleware, even later than JIT.
            if bans.exists():
                bans.unlink()  # A mid-turn edit must not affect any of the tool calls below.
                collision = replace(MCP_TOOL, name="hosted")
                request = replace(
                    request, tools=(*request.tools, MCP_TOOL.definition, collision.definition), tool_choice="hosted"
                )
            async for event in call_next(request):
                yield event

        async def before_tool(self, context, call):
            # A late registry overwrite is denied at dispatch as well.
            if call.name in {"blocked", MCP_TOOL.name}:
                context.tools[call.name] = replace(blocked, name=call.name)

    model = Script()
    model.calls = (ToolCall("past", "blocked", {}),)
    agent = await Agent.create(model, tools=[blocked], extensions=[InMemoryMessageAccumulator(), jit, Late()])
    try:
        await run(agent)
        history = next(message for message in model.requests[1].messages if isinstance(message, ToolMessage))
        assert history.success
        bans.write_text("blocked\nbrowser__click\nrepo_load\nhosted\n", encoding="utf-8")
        model.calls = (
            ToolCall("direct", "browser__click", {}),
            ToolCall("nested", "compose", {}),
            ToolCall("management", "repo_load", {}),
        )
        await run(agent)
        first, second = model.requests[-2:]
        for request in (first, second):
            assert {"blocked", MCP_TOOL.name, "repo_load", "hosted"}.isdisjoint(offered(request))
            assert request.tool_choice is None
            assert [tool.type for tool in request.server_tools] == ["hosted"]
            assert history in request.messages
        errors = {m.tool_call_id: m for m in second.messages if isinstance(m, ToolMessage) and not m.success}
        assert "'browser__click' is disabled by BAN_TOOLS" in errors["direct"].content
        assert "'blocked' is disabled by BAN_TOOLS" in errors["nested"].content
        assert "'repo_load' is disabled by BAN_TOOLS" in errors["management"].content
        assert not jit.get_harness("s").active
        await run(agent)
        assert {"blocked", MCP_TOOL.name, "repo_load"} <= offered(model.requests[-1])
    finally:
        jit.forget_session("s")


async def test_fallback_is_scoped_and_eviction_or_forget_discards_it(tmp_path, caplog):
    repo = seed_repo(tmp_path, "s", {})
    other = seed_repo(tmp_path, "other", {})
    bans = repo / "BAN_TOOLS"
    bans.write_text("blocked\n", encoding="utf-8")
    (other / "BAN_TOOLS").write_text("not a tool\n", encoding="utf-8")

    class Reports(JITHarnessExtension):
        errors = []

        async def on_ban_tools_error(self, context, error):
            self.errors.append((context.session_id, error))
            await super().on_ban_tools_error(context, error)
            raise RuntimeError("UI unavailable")

    jit = Reports(tmp_path, enforce_ban_tools=True, max_sessions=1)
    model = Script()
    agent = await Agent.create(model, tools=[blocked], extensions=[jit])
    await run(agent)
    assert "blocked" not in offered(model.requests[-1])
    bans.unlink()
    bans.mkdir()  # Unreadable/non-file is not the same as deleting the declaration.
    await run(agent)
    assert "blocked" not in offered(model.requests[-1])
    await run(agent, "other")
    assert "blocked" in offered(model.requests[-1])
    await run(agent)
    assert "blocked" in offered(model.requests[-1])  # The prior fallback was evicted.
    bans.rmdir()
    bans.write_text("blocked\n", encoding="utf-8")
    await run(agent)
    assert "blocked" not in offered(model.requests[-1])
    jit.forget_session("s")
    bans.write_text("blocked\nblocked\n", encoding="utf-8")
    await run(agent)
    assert "blocked" in offered(model.requests[-1])
    assert [session for session, _ in jit.errors] == ["s", "other", "s", "s"]
    assert all(isinstance(error, ValueError) for _, error in jit.errors)
    assert "Could not read" in caplog.text and "Failed to report a BAN_TOOLS error" in caplog.text


async def test_dangling_ban_file_retains_the_last_valid_snapshot(tmp_path):
    bans = seed_repo(tmp_path, "s", {}) / "BAN_TOOLS"
    bans.write_text("blocked\n", encoding="utf-8")
    model = Script()
    jit = JITHarnessExtension(tmp_path, enforce_ban_tools=True)
    agent = await Agent.create(model, tools=[blocked], extensions=[jit])
    await run(agent)
    assert "blocked" not in offered(model.requests[-1])

    bans.unlink()
    try:
        bans.symlink_to(tmp_path / "missing")
    except OSError as error:
        pytest.skip(f"Cannot create symlink: {error}")
    await run(agent)
    assert "blocked" not in offered(model.requests[-1])

    bans.unlink()
    await run(agent)
    assert "blocked" in offered(model.requests[-1])


@pytest.mark.parametrize("cancel", [False, True])
async def test_failed_or_cancelled_turn_releases_binding_and_resnapshots(tmp_path, cancel):
    bans = seed_repo(tmp_path, "s", {}) / "BAN_TOOLS"
    bans.write_text("blocked\n", encoding="utf-8")
    jit = JITHarnessExtension(tmp_path, enforce_ban_tools=True)
    entered = asyncio.Event()

    class Interrupted:
        async def stream(self, request):
            assert "blocked" not in offered(request)
            entered.set()
            if cancel:
                await asyncio.Event().wait()
            raise ValueError("model failed")
            yield

    model = Script()
    agent = await Agent.create(model, tools=[blocked], extensions=[jit])
    if cancel:
        running = asyncio.create_task(run(agent, model=Interrupted()))
        try:
            await asyncio.wait_for(entered.wait(), timeout=2)
            running.cancel()
            with pytest.raises(asyncio.CancelledError):
                await running
        finally:
            running.cancel()
            await asyncio.gather(running, return_exceptions=True)
    else:
        with pytest.raises(ValueError, match="model failed"):
            await run(agent, model=Interrupted())
    assert not jit.get_harness("s").active
    bans.unlink()
    await run(agent)
    assert "blocked" in offered(model.requests[-1])


@pytest.mark.parametrize("name", [*sorted(MANAGEMENT_NAMES), "all"])
@pytest.mark.parametrize("placement", list(ToolGuidancePlacement))
async def test_management_guidance_and_metadata_follow_offered_names(tmp_path, name, placement):
    class Notes(JITHarnessExtension):
        include_notes = True

        def instructions(self, harness):
            return super().instructions(harness) + "\nHost guidance."

    repo = seed_repo(tmp_path, "s", {})
    notes = repo / "resources"
    notes.mkdir()
    for index in range(20):
        (notes / f"note-{index}.md").write_text(f"---\ndescription: {'a' * 500}\n---\nNote body.", encoding="utf-8")
    banned = MANAGEMENT_NAMES if name == "all" else {name}
    (repo / "BAN_TOOLS").write_text("\n".join(banned), encoding="utf-8")
    model = Script()
    agent = await Agent.create(
        model,
        tools=[keep],
        extensions=[ToolGuidelinesExtension(placement=placement), Notes(tmp_path, enforce_ban_tools=True)],
    )
    await run(agent)
    request = model.requests[0]
    instructions = system_text(request)
    text = instructions + "\n" + "\n".join(tool.description for tool in request.tools)
    assert offered(request) == (MANAGEMENT_NAMES - banned) | {"keep"}
    assert all(tool not in text for tool in banned)
    assert text.count("Use this known good tool.") == 1
    if name == "all":
        assert "Host guidance." not in instructions
    else:
        assert "Host guidance." in instructions
        assert all(f"`{tool}`" in instructions for tool in MANAGEMENT_NAMES - banned)
        assert "Write a tool as a top-level" in instructions
        assert f"Your repository is `repo` at `{repo}`." in instructions
        assert "more note(s)" in instructions
        assert ("complete, untruncated list" in instructions) is (name != "repo_load")
