"""Repository work runs off-loop without publishing from its worker."""

from __future__ import annotations

import asyncio
import logging
from contextvars import ContextVar
from pathlib import Path
from textwrap import dedent
from threading import Event, get_ident

import pytest

from jit_support import seed_repo
from zett_agent.agent import AgentRunConfig, AgentRunContext, AgentState
from zett_agent.jit_harness import JITHarness, JITHarnessExtension
from zett_agent.jit_harness.host import InProcessToolHost
from zett_agent.tools.base import tool

SOURCE = dedent('''\
    @tool(guidelines="Return the test value.")
    def example() -> str:
        """Return the repository value."""
        return "repository"
''')
LOAD_CONTEXT = ContextVar("test_jit_load_context", default="missing")


@tool(guidelines="Return the test value.")
def example() -> str:
    """Return the application value."""
    return "application"


def context(session="slow"):
    return AgentRunContext(AgentRunConfig(session), AgentState(), {}, ())


class GatedHost(InProcessToolHost):
    def __init__(self):
        super().__init__()
        self.entered = Event()
        self.proceed = Event()
        self.worker = None
        self.load_context = None

    def load(self, directory, scan, bridge):
        self.worker = get_ident()
        self.load_context = LOAD_CONTEXT.get()
        self.entered.set()
        # Bound the wait so even a regression that runs this on the loop terminates.
        if not self.proceed.wait(3):
            raise RuntimeError("test import was not released")
        return super().load(directory, scan, bridge)

    async def wait_until_loading(self):
        assert await asyncio.to_thread(self.entered.wait, 2)
        assert self.worker != get_ident()


async def test_sync_and_extension_attachment_mount_the_same_tools(tmp_path):
    seed_repo(tmp_path, "slow", {"example": SOURCE})
    jit = JITHarnessExtension(tmp_path)
    standalone = JITHarness(jit.session_directory("slow"))
    sync_ctx, async_ctx = context(), context()
    try:
        standalone.attach(sync_ctx, jit.management_tools(standalone))
        await jit.on_tool(async_ctx)
        assert sync_ctx.tools.keys() == async_ctx.tools.keys()
        assert await sync_ctx.tools["example"]({}) == await async_ctx.tools["example"]({}) == "repository"
    finally:
        standalone.detach(sync_ctx)
        standalone.close()
        jit._request_finished(async_ctx)
        jit.forget_session("slow")


async def test_adoption_yields_to_other_sessions_and_reserves_its_harness(tmp_path):
    seed_repo(tmp_path, "slow", {"example": SOURCE})
    host = GatedHost()
    hosts = iter((host, InProcessToolHost()))
    jit = JITHarnessExtension(tmp_path, host_factory=lambda: next(hosts), max_sessions=1)
    first, second, unrelated = context(), context(), context("other")
    adopting = asyncio.create_task(jit.on_tool(first))
    try:
        await host.wait_until_loading()
        assert not first.tools
        harness = jit.get_harness("slow")
        assert harness.active and harness.busy
        await asyncio.wait_for(jit.on_tool(unrelated), 2)
        with pytest.raises(RuntimeError, match="active request"):
            await jit.on_tool(second)
        jit._request_finished(second)
        with pytest.raises(RuntimeError, match="active request"):
            jit.forget_session("slow")
        host.proceed.set()
        await adopting
        assert await first.tools["example"]({}) == "repository"
    finally:
        host.proceed.set()
        await asyncio.gather(adopting, return_exceptions=True)
        for ctx in (first, unrelated):
            jit._request_finished(ctx)
            jit.forget_session(ctx.session_id)


@pytest.mark.parametrize("adoption", [True, False])
async def test_load_preserves_a_registration_made_while_import_is_running(tmp_path, adoption, caplog):
    host = GatedHost()
    jit = JITHarnessExtension(tmp_path, host_factory=lambda: host)
    ctx = context()
    if adoption:
        seed_repo(tmp_path, "slow", {"example": SOURCE})
        loading = asyncio.create_task(jit.on_tool(ctx))
    else:
        await jit.on_tool(ctx)
        result = await ctx.tools["repo_create"]({"repo": "repo"})
        (Path(result["path"]) / "example.py").write_text(
            "from zett_agent.tools.base import tool\n" + SOURCE, encoding="utf-8"
        )
        token = LOAD_CONTEXT.set("load caller")
        try:
            loading = asyncio.create_task(ctx.tools["repo_load"]({}))
        finally:
            LOAD_CONTEXT.reset(token)
    try:
        await host.wait_until_loading()
        if not adoption:
            assert host.load_context == "load caller"
        ctx.register_tool(example)
        host.proceed.set()
        if adoption:
            await loading
            assert "already an application tool" in caplog.text
        else:
            with pytest.raises(ValueError, match="already an application tool"):
                await loading
        assert await ctx.tools["example"]({}) == "application"
    finally:
        host.proceed.set()
        await asyncio.gather(loading, return_exceptions=True)
        jit._request_finished(ctx)
        jit.forget_session("slow")


@pytest.mark.parametrize(
    ("mode", "cancel_waiter"),
    [("adoption", False), ("explicit", False), ("explicit", True), ("failed-explicit", False)],
)
async def test_next_request_waits_for_detached_load(tmp_path, mode, cancel_waiter):
    host = GatedHost()
    jit = JITHarnessExtension(tmp_path, host_factory=lambda: host, max_sessions=1)
    first, second, third = context(), context(), context()
    if mode == "adoption":
        seed_repo(tmp_path, "slow", {"example": SOURCE})
        loading = asyncio.create_task(jit.on_tool(first))
    else:
        await jit.on_tool(first)
        result = await first.tools["repo_create"]({"repo": "repo"})
        source = 'raise ValueError("broken import")\n' if mode == "failed-explicit" else SOURCE
        (Path(result["path"]) / "example.py").write_text(
            "from zett_agent.tools.base import tool\n" + source, encoding="utf-8"
        )
        loading = asyncio.create_task(first.tools["repo_load"]({}))
    work = None
    waiting = []
    try:
        await host.wait_until_loading()
        harness = jit.get_harness("slow")
        work = harness._loading
        assert work is not None
        loading.cancel()
        with pytest.raises(asyncio.CancelledError):
            await loading
        jit._request_finished(first)
        assert not harness.active and harness.busy
        with pytest.raises(RuntimeError, match="repository load"):
            jit.forget_session("slow")

        waiting.append(asyncio.create_task(jit.on_tool(second)))
        await asyncio.sleep(0)
        assert not waiting[0].done()
        assert not second.tools and not harness.active
        expected = second
        if cancel_waiter:
            waiting[0].cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting[0]
            assert not work.done() and harness.busy

            expected = third
            waiting.append(asyncio.create_task(jit.on_tool(third)))
            await asyncio.sleep(0)
            assert not waiting[-1].done()
            assert not second.tools and not third.tools and not harness.active
        host.proceed.set()
        await asyncio.wait_for(waiting[-1], 2)
        assert jit.get_harness("slow") is harness
        assert "example" not in first.tools
        assert "repo_load" in expected.tools
        if mode == "failed-explicit":
            assert "example" not in expected.tools
        else:
            assert await expected.tools["example"]({}) == "repository"
        jit._request_finished(expected)
        assert not harness.active and not harness.busy
    finally:
        host.proceed.set()
        await asyncio.gather(loading, *waiting, return_exceptions=True)
        if work is not None:
            await asyncio.gather(work, return_exceptions=True)
        for ctx in (first, second, third):
            jit._request_finished(ctx)
        jit.forget_session("slow")


async def test_detached_load_cannot_be_joined_from_another_loop(tmp_path):
    host = GatedHost()
    seed_repo(tmp_path, "slow", {"example": SOURCE})
    jit = JITHarnessExtension(tmp_path, host_factory=lambda: host)
    first, second = context(), context()
    adopting = asyncio.create_task(jit.on_tool(first))
    work = None
    try:
        await host.wait_until_loading()
        work = jit.get_harness("slow")._loading
        assert work is not None
        adopting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await adopting
        with pytest.raises(RuntimeError, match="loading in another event loop"):
            await asyncio.to_thread(lambda: asyncio.run(asyncio.wait_for(jit.on_tool(second), 1)))
        assert not work.done() and not second.tools
    finally:
        host.proceed.set()
        await asyncio.gather(adopting, return_exceptions=True)
        if work is not None:
            await asyncio.gather(work, return_exceptions=True)
        jit.forget_session("slow")


async def test_failed_automatic_load_warns_once_without_failing_setup(tmp_path, caplog):
    directory = seed_repo(tmp_path, "slow", {"broken": 'raise ValueError("broken import")\n'})
    jit = JITHarnessExtension(tmp_path)
    with caplog.at_level(logging.WARNING, logger="zett_agent.jit_harness.runtime"):
        for _ in range(2):
            ctx = context()
            await jit.on_tool(ctx)
            assert "repo_load" in ctx.tools and "broken" not in ctx.tools
            jit._request_finished(ctx)
    [warning] = [record.message for record in caplog.records if "automatically load JIT" in record.message]
    assert str(directory) in warning and "broken.py" in warning and "broken import" in warning
    jit.forget_session("slow")
