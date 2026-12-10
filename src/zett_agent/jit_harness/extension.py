"""Expose a session-local tool repository through ordinary function calling."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import AsyncIterator, Callable, Sequence
from contextvars import ContextVar
from dataclasses import replace
from importlib.resources import files
from pathlib import Path
from threading import RLock
from time import monotonic

from .._compat import aclosing_stream
from ..agent import AgentRunContext
from ..events import AgentEvent, AgentEventType, AgentPhase
from ..extensions.base import AgentExtension, ModelRequestNext, ToolCallNext
from ..extensions.events import ExtensionEvent, PhaseTransitionEvent, RunCancelledEvent
from ..extensions.tool_guidelines import ToolGuidelinesExtension
from ..messages import AnyMessage, AssistantMessage, SystemMessage, ToolCall, ToolMessage
from ..model import ModelEvent, ModelRequest
from ..tools.base import AgentTool, ToolExecutionMode, ToolResult, render_tool_guidance, tool
from .enums import ToolOrigin
from .host import JITToolHost
from .manifest import BAN_TOOLS_FILE, read_banned_tools
from .profiling import MAX_RETAINED_CALLS, ToolProfiler
from .repo import session_directory_name
from .results import RepoResult, ResourceInfo, ToolStatsReport
from .runtime import JITHarness

JIT_TOOL_STARTED_EVENT_NAME = "jit_tool_started"
JIT_TOOL_COMPLETED_EVENT_NAME = "jit_tool_completed"

_GUIDANCE_KEY = "jit_harness:guidance"
#: Origins announced as CUSTOM events. Base tools are skipped because the runtime
#: already publishes TOOL_STARTED/TOOL_COMPLETED when the model requests them.
_OBSERVED_ORIGINS = (ToolOrigin.MANAGEMENT, ToolOrigin.PYTHON)
logger = logging.getLogger(__name__)
_INSTRUCTION_TEMPLATE = files("zett_agent.jit_harness").joinpath("instructions.md").read_text(encoding="utf-8")
_TOOL_SECTION = re.compile(r"^<!-- requires: ([\w ]+) -->\n(.*?)^<!-- end -->\n\n?", re.MULTILINE | re.DOTALL)
_INSTRUCTIONS = _TOOL_SECTION.sub(lambda section: section[2] + "\n", _INSTRUCTION_TEMPLATE)
# Preserve the existing instructions/notes_catalog subclass signatures. This is
# scoped to synchronous rendering, never held across an await or a model call.
_OFFERED_MANAGEMENT: ContextVar[set[str] | None] = ContextVar("jit_offered_management", default=None)


def _system_section_end(messages: Sequence[AnyMessage]) -> int:
    """Return the index just past the leading run of system instructions.

    Guidance belongs inside that run, after the request's leading system
    instructions and before the first dialogue message. A system message that
    appears later in the history stays where it is: only the leading run is the
    request's system section. The caller separately drops stale guidance wherever
    it sits.
    """
    index = 0
    for message in messages:
        if not isinstance(message, SystemMessage):
            break
        index += 1
    return index


#: Most characters the optional notes catalog adds to the guidance block. A note
#: description is up to 512 characters, so a full repository could otherwise cost
#: thousands of tokens on every model step.
MAX_NOTE_CATALOG_CHARS = 4000


def render_note_catalog(resources: Sequence[ResourceInfo], *, limit: int = MAX_NOTE_CATALOG_CHARS) -> str:
    """Render note names, kinds, descriptions, and paths without their bodies.

    Args:
        resources: Notes from :attr:`JITHarness.resources`.
        limit: Maximum characters in the returned block, closing line included.

    Returns:
        A Markdown block, or an empty string when there are no notes, ``limit``
        cannot hold the heading, no entry fits, or the entry that fits leaves
        no room for the closing line. The renderer drops whole entries rather
        than silently truncating one note's description.

    Raises:
        ValueError: If ``limit`` is not positive.

    Note:
        Descriptions are model-authored content, not instructions. Enabling the
        catalog moves that text into the system message, so treat it as data.
    """
    if limit < 1:
        raise ValueError("Note catalog limit must be positive")
    if not resources:
        return ""
    header = [
        "## Notes",
        "Open one with your file tools when its description fits; its body stays in the repository.",
    ]
    used = sum(len(line) + 1 for line in header)
    if used - 1 > limit:
        return ""
    entries = [
        f"- `{resource['name']}` ({resource['kind']}): {resource['description']} (`{resource['path']}`)"
        for resource in resources
    ]
    selected: list[str] = []
    for line in entries:
        if used + len(line) > limit:
            break
        selected.append(line)
        used += len(line) + 1
    if len(selected) == len(entries):
        return "\n".join(header + selected)
    while selected:
        omitted = len(entries) - len(selected)
        summary = f"- {omitted} more note(s)."
        if used + len(summary) <= limit:
            return "\n".join(header + selected + [summary])
        used -= len(selected.pop()) + 1
    return ""


class JITToolStartedEvent(AgentEvent):
    """CUSTOM event announcing one management or dynamic tool call.

    Emitted before the handler runs, for model-requested calls and for calls a
    dynamic tool composes through the harness. ``payload["tool_call_id"]`` matches
    both the conversation's ToolCall and the matching record from
    :meth:`~zett_agent.jit_harness.runtime.JITHarness.profile`.
    """

    __slots__ = ()

    def __init__(self, session_id: str, call: ToolCall, origin: ToolOrigin) -> None:
        super().__init__(
            AgentEventType.CUSTOM,
            session_id=session_id,
            tool_calls=[call],
            name=JIT_TOOL_STARTED_EVENT_NAME,
            payload={
                "session_id": session_id,
                "tool_call_id": call.id,
                "tool_name": call.name,
                "origin": origin.value,
            },
        )


class JITToolCompletedEvent(AgentEvent):
    """CUSTOM event reporting how one management or dynamic tool call ended.

    ``success`` mirrors the ``ToolMessage`` and ``error_type`` names the exception
    class when the call failed. Arguments and results are not repeated here; read
    the matching ``profile()`` record, joined on ``tool_call_id``, for sizes,
    timing, and caller.
    """

    __slots__ = ()

    def __init__(
        self,
        session_id: str,
        call: ToolCall,
        origin: ToolOrigin,
        *,
        success: bool,
        error: Exception | None,
    ) -> None:
        super().__init__(
            AgentEventType.CUSTOM,
            session_id=session_id,
            tool_calls=[call],
            name=JIT_TOOL_COMPLETED_EVENT_NAME,
            payload={
                "session_id": session_id,
                "tool_call_id": call.id,
                "tool_name": call.name,
                "origin": origin.value,
                "success": success,
                "error_type": type(error).__name__ if error is not None else None,
            },
        )


class JITHarnessExtension(AgentExtension):
    """Let a model keep its own tools and notes in a repository on disk.

    Each session gets a directory ``<root>/<session id>/`` holding one Python
    package, the repository. The model writes into it with ordinary file tools;
    the harness imports it, injects a ``harness`` global into its modules, and
    registers every ``@tool`` it defines and lists its Markdown notes.

    Args:
        root: Directory that holds one subdirectory per session. It is created
            when a session first makes a repository, not before.
        manage_base_tools: Enable base-tool unload/load and profiling. False
            protects application base tools and leaves their handlers unchanged.
        enforce_ban_tools: Also apply the active repository's ``BAN_TOOLS`` to all
            local function tools for the current turn, including application and
            management tools. False (default) keeps the declaration load-only.
        max_call_depth: Maximum nested calls, including recursive composition.
        error_capacity: Maximum distinct recent errors retained per session.
        error_message_chars: Maximum characters retained per error message.
        call_capacity: Maximum finished call records retained per session;
            oldest records are dropped first and lifetime aggregates stay complete.
        host_factory: Builds the place each session's repository code runs, called
            once per session. None imports it into this process. Pass
            ``lambda: SubprocessToolHost(sandbox=...)`` to keep crashes and hangs
            out of the agent and to bound what the code may touch.
        max_sessions: How many sessions may keep a harness in memory at once. A new
            session closes the harness that has gone unused the longest, as long as
            it has neither a bound request nor a pending repository load. Closing
            releases the session's child process. Sessions are also released
            explicitly with :meth:`forget_session`. When every other session is busy,
            the cap is exceeded rather than dropping live work.

    A session's resources live as long as it does:

    .. code-block:: text

        first request for a session
              │
              ▼
        JITHarness ──owns──► JITToolHost ──owns──► child process (subprocess host)
              ▲                                        │
              │  reused on later turns                 │  spawned by repo_load
              │                                        │  killed by a reload, timeout, crash
              └──────── forgotten on forget_session ◄──┘  or eviction by max_sessions

    Nothing closes a session when a run ends: a later turn of the same conversation
    expects its tools and its child process to still be there.

    The block placed in each request carries the offered tools' snippets and
    guidelines, because the tools a session makes appear mid-conversation and
    the block is recomputed for every request. A registered
    :class:`~zett_agent.extensions.tool_guidelines.ToolGuidelinesExtension`
    decides what it renders: its switches turn snippets, guidelines and return
    schemas on or off, and in the description placement it has already put each
    rule beside its tool, so :meth:`wants_tool_guidance` leaves tool guidance
    out of the block instead of sending it twice.

    Note:
        Opt in only for trusted generated Python. The model can only run what it
        can write, so give it file tools that reach ``root``. The three control
        tools are ordinary functions on any protocol with function calling.
        Application tools added later in setup or before-model hooks are adopted
        before dispatch; existing policy removals are not restored.

    A subclass can change the model-facing surface: override
    :meth:`management_tools` to add, remove, rename, or reword the control
    tools, :meth:`instructions` to replace the stable prompt block,
    :attr:`guidance_tool` / :meth:`wants_guidance` to decide when that block is
    injected, and :meth:`wants_tool_guidance` to decide whether it carries the
    tools' snippets and guidelines. If a subclass renames or removes a tool
    named by the default instructions, it must override :meth:`instructions` to
    match.

    Examples:
        Keep each session's tools under the application's data directory::

            config = AgentRunConfig(session_id="my-session")
            jit = JITHarnessExtension(Path.home() / ".myapp" / "jit_harness")
            client = await create_agent(model, config=config, tools=[read_file], extensions=[history, jit])
            await client.run("Build a reusable file preview tool.")
    """

    priority = 900_000
    #: Tool whose presence in a request enables the repository guidance block.
    #: None means any registered management tool enables it.
    guidance_tool: str | None = "repo_create"
    #: Whether the guidance block includes a catalog of the repository's Markdown
    #: notes. False by default: notes stay out of the prompt until ``repo_load``.
    #: Catalog descriptions are model-authored data, not instructions.
    include_notes: bool = False

    def __init__(
        self,
        root: str | Path,
        *,
        manage_base_tools: bool = True,
        enforce_ban_tools: bool = False,
        max_call_depth: int = 32,
        error_capacity: int = 100,
        error_message_chars: int = 4000,
        call_capacity: int = MAX_RETAINED_CALLS,
        host_factory: Callable[[], JITToolHost] | None = None,
        max_sessions: int = 8,
    ) -> None:
        if max_call_depth < 1:
            raise ValueError("max_call_depth must be positive")
        if not isinstance(manage_base_tools, bool):
            raise ValueError("manage_base_tools must be a boolean")
        if not isinstance(enforce_ban_tools, bool):
            raise ValueError("enforce_ban_tools must be a boolean")
        if isinstance(max_sessions, bool) or not isinstance(max_sessions, int) or max_sessions < 1:
            raise ValueError("max_sessions must be a positive integer")
        self._root = Path(root).expanduser().absolute()
        self._manage_base_tools = manage_base_tools
        self._enforce_ban_tools = enforce_ban_tools
        self._last_bans: dict[str, tuple[Path, frozenset[str]]] = {}
        self._max_call_depth = max_call_depth
        # One host per session: a subprocess host owns a process that one session's
        # repository runs in.
        self._host_factory = host_factory
        # Validate every retention bound before the first session request.
        ToolProfiler(
            error_capacity=error_capacity, error_message_chars=error_message_chars, call_capacity=call_capacity
        )
        self._error_capacity = error_capacity
        self._error_message_chars = error_message_chars
        self._call_capacity = call_capacity
        self._sessions: dict[str, JITHarness] = {}
        # When each session was last served, so a full cache can drop the stalest one.
        self._last_used: dict[str, float] = {}
        self._max_sessions = max_sessions
        self._lock = RLock()

    def get_harness(self, session_id: str) -> JITHarness:
        """Return an existing session's toolbox for explicit inspection."""
        with self._lock:
            try:
                harness = self._sessions[session_id]
            except KeyError:
                raise KeyError(f"No JIT harness for session {session_id!r}") from None
            self._last_used[session_id] = monotonic()
            return harness

    def session_directory(self, session_id: str) -> Path:
        """Return the directory that holds one session's repository.

        The path is derived from the session id alone, so an application can
        locate, back up, or delete it without a running session.
        """
        return self._root / session_directory_name(session_id)

    def forget_session(self, session_id: str) -> None:
        """Release an idle in-memory toolbox without deleting its files.

        Raises ``RuntimeError`` while :attr:`JITHarness.busy` is true.
        """
        with self._lock:
            harness = self.get_harness(session_id)
            if harness.busy:
                raise RuntimeError("Cannot forget a harness with an active request or repository load")
            harness.close()
            del self._sessions[session_id]
            self._last_used.pop(session_id, None)
            self._last_bans.pop(session_id, None)

    def _take_stale_sessions(self, incoming: str, evicted: list[JITHarness]) -> None:
        """Remove idle cache entries; the caller closes them outside the lock."""
        while len(self._sessions) >= self._max_sessions:
            candidates = [
                (self._last_used.get(session, 0.0), session)
                for session, harness in self._sessions.items()
                if session != incoming and not harness.busy
            ]
            if not candidates:
                return
            _, stale = min(candidates)
            evicted.append(self._sessions.pop(stale))
            self._last_used.pop(stale, None)
            self._last_bans.pop(stale, None)

    async def on_tool(self, context: AgentRunContext) -> None:
        """Mount request tools after any detached repository load finishes.

        Repository discovery and import run off the event loop. Another bound
        request for the same session is rejected rather than waited on.
        """
        session_id = context.session_id
        evicted: list[JITHarness] = []
        reserved: JITHarness | None = None
        try:
            try:
                while True:
                    # Look up the session again after waiting: the previous harness
                    # may have been forgotten, evicted, or bound by another request.
                    with self._lock:
                        harness = self._sessions.get(session_id)
                        if harness is None:
                            harness = JITHarness(
                                self.session_directory(session_id),
                                manage_base_tools=self._manage_base_tools,
                                max_call_depth=self._max_call_depth,
                                error_capacity=self._error_capacity,
                                error_message_chars=self._error_message_chars,
                                call_capacity=self._call_capacity,
                                host=self._host_factory() if self._host_factory is not None else None,
                            )
                            self._take_stale_sessions(session_id, evicted)
                            self._sessions[session_id] = harness
                        self._last_used[session_id] = monotonic()
                        pending = harness._detached_load()
                        if pending is None:
                            tools = tuple(self.management_tools(harness))
                            self._check_guidance_tool(tools)
                            adoption = harness._begin_attach(context, tools)
                            reserved = harness
                            break
                    if pending.get_loop() is not asyncio.get_running_loop():
                        raise RuntimeError("This session's repository is loading in another event loop")
                    try:
                        await asyncio.shield(pending)
                    except Exception:
                        # Only a completed load's error belongs to its original caller.
                        if not pending.done():
                            raise
                if adoption is not None:
                    await harness._finish_attach(context, adoption)
            finally:
                if evicted:
                    await asyncio.to_thread(self._close_evicted, evicted)
        except BaseException:
            if reserved is not None:
                reserved.detach(context)
            raise

    @staticmethod
    def _close_evicted(evicted: list[JITHarness]) -> None:
        for harness in evicted:
            try:
                harness.close()
            except Exception:
                logger.exception("Failed to close evicted JIT repository at %s", harness.repo_path)

    async def on_state(self, context: AgentRunContext) -> None:
        """Snapshot runtime bans and adopt tools registered by later setup hooks."""
        session = context.session_id
        harness = self.get_harness(session)
        error: Exception | None = None
        if self._enforce_ban_tools:
            with self._lock:
                directory = harness.repo_path
                if directory is None:
                    self._last_bans.pop(session, None)
                else:
                    previous = self._last_bans.get(session)
                    if previous is not None and previous[0] != directory:
                        self._last_bans.pop(session, None)
                        previous = None
                    try:
                        banned = frozenset(read_banned_tools(directory, strict=True))
                    except (ValueError, OSError) as failure:
                        error = failure
                        banned = previous[1] if previous is not None else frozenset()
                    else:
                        self._last_bans[session] = (directory, banned)
                    context._banned_tool_names = banned
        harness.sync_tools(context)
        if error is not None:
            # A UI/reporting failure must not undo the fallback or fail the turn.
            try:
                await self.on_ban_tools_error(context, error)
            except Exception:
                logger.exception("Failed to report a BAN_TOOLS error for session %r", session)

    async def on_ban_tools_error(self, context: AgentRunContext, error: Exception) -> None:
        """Report an unreadable or malformed runtime ban list; override for host UI.

        Called once for each failed turn snapshot, after selecting the last valid
        list for this session and repository (or no bans). The default logs a warning.
        """
        path = self.get_harness(context.session_id).repo_path
        logger.warning(
            "Could not read %s for session %r: %s",
            path / BAN_TOOLS_FILE if path else BAN_TOOLS_FILE,
            context.session_id,
            error,
        )

    async def on_tool_call(self, context: AgentRunContext, call: ToolCall, call_next: ToolCallNext) -> ToolResult:
        """Adopt late before-tool registrations before handler middleware runs."""
        self.get_harness(context.session_id).sync_tools(context)
        return await call_next()

    async def before_tool(self, context: AgentRunContext, call: ToolCall) -> None:
        """Announce a management or dynamic tool call before its handler runs.

        The event carries identity and classification only. Calls to application
        base tools emit nothing, and a name this harness has never seen is ignored
        instead of being reported as a JIT call.
        """
        origin = self._observed_origin(context, call.name)
        if origin is not None:
            await context.emit(JITToolStartedEvent(context.session_id, call, origin))

    async def after_tool(
        self,
        context: AgentRunContext,
        call: ToolCall,
        result: ToolMessage,
        error: Exception | None,
    ) -> None:
        """Report the outcome of a management or dynamic tool call."""
        origin = self._observed_origin(context, call.name)
        if origin is not None:
            await context.emit(
                JITToolCompletedEvent(
                    context.session_id,
                    call,
                    origin,
                    success=result.success,
                    error=error,
                )
            )

    def _observed_origin(self, context: AgentRunContext, name: str) -> ToolOrigin | None:
        with self._lock:
            harness = self._sessions.get(context.session_id)
        if harness is None:
            return None
        origin = harness.origin(name)
        return origin if origin in _OBSERVED_ORIGINS else None

    def management_tools(self, harness: JITHarness) -> Sequence[AgentTool]:
        """Return the control tools this session exposes to the model.

        The default is :meth:`_management_tools`. Override to add, remove,
        rename, or reword them. The harness validates the result, forces every
        tool serial, and classifies their names as management, so repository
        tools cannot shadow them.

        Called once per request, before the request is bound to the harness.
        Keep the returned set deterministic for one session: changing it between
        requests changes the model-facing prompt and the guidance condition.
        """
        return self._management_tools(harness)

    def instructions(self, harness: JITHarness) -> str:
        """Return the stable guidance block placed before the repository line.

        The default is the packaged ``instructions.md``. Override it when the
        tool set or workflow differs, and keep concrete tool names consistent
        with :meth:`management_tools`.
        """
        offered = _OFFERED_MANAGEMENT.get()
        if offered is None:
            return _INSTRUCTIONS
        return _TOOL_SECTION.sub(
            lambda section: section[2] + "\n" if offered.issuperset(section[1].split()) else "", _INSTRUCTION_TEMPLATE
        )

    def notes_catalog(self, harness: JITHarness) -> str:
        """Return the repository's note catalog for the guidance block.

        Empty by default. Set :attr:`include_notes` for the standard catalog, or
        override this method to filter or format it. A catalog carries each
        note's name, kind, description, and absolute path, never its body, and
        :func:`render_note_catalog` keeps it within
        :data:`MAX_NOTE_CATALOG_CHARS`; omitted notes stay reachable through
        ``repo_load``.

        Note metadata is model-authored content, not instructions. Enabling the
        catalog places it in the request's system message, so treat it as data.
        """
        return render_note_catalog(harness.resources) if self.include_notes else ""

    def wants_guidance(self, harness: JITHarness, offered: set[str]) -> bool:
        """Return whether this request carries the JIT guidance block.

        ``offered`` is the set of tool names the provider will see after policy
        filtering. By default the block follows :attr:`guidance_tool`; None
        means any registered management tool activates it.
        """
        if self.guidance_tool is None:
            return bool(offered & harness.management_names)
        return self.guidance_tool in offered

    def wants_tool_guidance(self, context: AgentRunContext) -> bool:
        """Return whether the block carries the tools' snippets and guidelines.

        A registered
        :class:`~zett_agent.extensions.tool_guidelines.ToolGuidelinesExtension`
        that folds guidance into tool descriptions has already put every rule
        beside its tool, so repeating them here would send each one twice. With
        that extension in its system-prompt placement, or with none registered,
        the block is where the model reads them, as far as its switches allow,
        including for the tools this session made.
        """
        guidance = self._guidance_extension(context)
        return guidance is None or guidance.in_system_prompt

    @staticmethod
    def _guidance_extension(context: AgentRunContext) -> ToolGuidelinesExtension | None:
        """Return the guidance extension registered for this request, if any."""
        return ToolGuidelinesExtension.registered(context.extensions)

    def _guidance_options(self, context: AgentRunContext) -> dict[str, bool]:
        """Return the guidance switches this request's extension asked for.

        Empty when none is registered, which is also
        :func:`~zett_agent.tools.base.render_tool_guidance`'s own default. A
        registered extension decides the parts, so one setting governs the block
        and every tool's description rather than the block overriding it.
        """
        guidance = self._guidance_extension(context)
        if guidance is None:
            return {}
        return {"snippets": guidance.snippets, "guidelines": guidance.guidelines, "returns": guidance.returns}

    def _check_guidance_tool(self, tools: Sequence[AgentTool]) -> None:
        """Fail fast when a renamed surface leaves the default trigger dangling."""
        if self.guidance_tool is None or not tools:
            return
        if self.guidance_tool not in {tool.name for tool in tools}:
            raise ValueError(f"guidance_tool {self.guidance_tool!r} is not one of this session's management tools")

    def _management_tools(self, harness: JITHarness) -> tuple[AgentTool, ...]:
        """Build this session's default repository tools."""

        @tool(execution_mode=ToolExecutionMode.SERIAL)
        async def repo_create(repo: str) -> RepoResult:
            """Create this session's tool repository, a Python package on disk, and return its path.

            An existing repository is returned as it is; if it has no MANIFEST, a starter
            one is written. A new one carries a starter MANIFEST too; edit it as the
            repository grows, and add BAN_TOOLS to forbid tool names. Write modules into
            the returned path with your file tools.

            Args:
                repo: Directory name, 1–64 letters, digits, underscores, or hyphens.

            Snippet:
                repo_create(repo="kit")

            Guidelines:
                - Reuse existing capabilities; create tools only for missing functionality or worthwhile workflow savings.
                - Keep every reusable tool and note in this one repository.
            """
            return harness.create_repo(repo)

        @tool(execution_mode=ToolExecutionMode.SERIAL)
        async def repo_load() -> RepoResult:
            """Load the repository and list its tools and notes; calling it again is harmless.

            Not loaded yet: imports every module and registers each tool. Already loaded: imports
            nothing again unless a Python file changed, and just returns the tools and notes. The
            notes are the Markdown files under resources/, listed with kind, description and path;
            open one with your file tools when its description fits the task. A repository whose
            MANIFEST or BAN_TOOLS rules it out is refused with the reasons.

            Snippet:
                repo_load()

            Guidelines:
                - Call after writing or editing repository files.
            """
            return await harness._load_repo_async()

        @tool(execution_mode=ToolExecutionMode.SERIAL)
        async def repo_unload() -> RepoResult:
            """Hide every tool of the repository; the files stay on disk.

            Snippet:
                repo_unload()

            Guidelines:
                - Unload when the tools are no longer needed.
            """
            return harness.unload_repo()

        @tool(execution_mode=ToolExecutionMode.SERIAL)
        async def profile_tools(names: list[str] | None = None) -> ToolStatsReport:
            """Show how tools have done: calls, success rate, time, output size, and recent errors.

            Works for any tool, yours or the application's. A tool never called shows zeros.

            Args:
                names: Up to 10 tool names to inspect, each with its recent errors. Omit it to
                    see the repository's tools and every tool called so far.

            Snippet:
                profile_tools()
                profile_tools(names=["twice"])

            Guidelines:
                - Read it before building or changing a tool, and when deciding what to unload or delete.
                - A low success rate or a repeated error means fix the tool; calls of 0 means it may not be needed.
            """
            return harness.profile_tools(names)

        return (repo_create, repo_load, repo_unload, profile_tools)

    async def on_model_request(
        self, context: AgentRunContext, request: ModelRequest, call_next: ModelRequestNext
    ) -> AsyncIterator[ModelEvent]:
        """Place current guidance after the request's leading system instructions and before dialogue."""
        harness = self.get_harness(context.session_id)
        harness.sync_tools(context)
        # Preserve a caller's request-level tool subset; synchronization must
        # never re-expose capabilities filtered by another policy middleware.
        # A name this harness has never seen belongs to another extension, whose
        # request-scoped definition is not ours to remove.
        definitions = tuple(
            definition
            for definition in request.tools
            if definition.name not in context._banned_tool_names
            and (definition.name in context.tools or harness.origin(definition.name) is ToolOrigin.UNKNOWN)
        )
        if definitions != request.tools:
            request = replace(request, tools=definitions)
        # Respect the request's actual subset. If a ban removed the guidance
        # trigger, keep the block as long as another management action remains.
        offered = {definition.name for definition in request.tools}
        show_harness = self.wants_guidance(harness, offered) or (
            self.guidance_tool in context._banned_tool_names and bool(offered & harness.management_names)
        )
        guidance_extension = self._guidance_extension(context)
        refresh_guidance = bool(context._banned_tool_names) or any(
            isinstance(message, SystemMessage)
            and (message.attributes.get(_GUIDANCE_KEY) or message.attributes.get("tool_guidelines"))
            for message in request.messages
        )
        if not show_harness and not refresh_guidance:
            filtered = request
        else:
            guidance = ""
            if self.wants_tool_guidance(context) and (show_harness or guidance_extension is not None):
                offered_tools = [tool for name, tool in context.tools.items() if name in offered]
                guidance = render_tool_guidance(offered_tools, **self._guidance_options(context))
            messages = tuple(
                message
                for message in request.messages
                if not isinstance(message, SystemMessage)
                # The whole message is replaced, which is only safe because these
                # markers sit on messages that carry guidance and nothing else.
                or not (message.attributes.get(_GUIDANCE_KEY) or message.attributes.get("tool_guidelines"))
            )
            if show_harness:
                token = _OFFERED_MANAGEMENT.set(offered & harness.management_names)
                try:
                    guidance = self._guidance(harness, guidance)
                finally:
                    _OFFERED_MANAGEMENT.reset(token)
            if guidance:
                instructions = SystemMessage(
                    content=guidance,
                    persist=False,
                    attributes={_GUIDANCE_KEY if show_harness else "tool_guidelines": True},
                )
                # Keep the application's leading system instructions first.
                index = _system_section_end(messages)
                messages = (*messages[:index], instructions, *messages[index:])
            filtered = replace(request, messages=messages)
        async with aclosing_stream(call_next(filtered)) as events:
            async for event in events:
                yield event

    def _guidance(self, harness: JITHarness, guidance: str) -> str:
        """Assemble the prompt block: instructions, this session's repository, tool guidance.

        The repository line tells a resumed session where its tools already live,
        so the model need not rediscover the path. The block follows the request's
        leading system instructions, and tool guidance stays last inside the
        block, so providers that join system texts in order keep the stable
        instructions at the front of the joined prompt.
        """
        parts = [self.instructions(harness)]
        if (path := harness.repo_path) is not None:
            parts.append(f"Your repository is `{harness.repo}` at `{path}`.")
        if notes := self.notes_catalog(harness):
            parts.append(notes)
        if guidance:
            parts.append(guidance)
        return "\n".join(parts)

    async def on_success(self, context: AgentRunContext, result: AssistantMessage) -> None:
        """Release request bindings while retaining the session's definitions."""
        self._release(context)

    async def on_error(self, context: AgentRunContext, error: Exception) -> None:
        """Release bindings after setup, model, or tool-hook failures."""
        self._release(context)

    async def on_event(self, context: AgentRunContext, event: ExtensionEvent) -> None:
        """Detach cancelled requests so late worker calls cannot use a new run."""
        if isinstance(event, RunCancelledEvent) or (
            isinstance(event, PhaseTransitionEvent) and event.current_phase is AgentPhase.COMPLETED
        ):
            self._release(context)

    def _release(self, context: AgentRunContext) -> None:
        with self._lock:
            if (harness := self._sessions.get(context.session_id)) is not None:
                harness.detach(context)

    def _request_finished(self, context: AgentRunContext) -> None:
        """Also detach when an earlier extension interrupts terminal hooks."""
        self._release(context)
        super()._request_finished(context)
