Define and register tools
=========================

Tools are the operations you let the model request. The runtime validates the
arguments, runs the function, appends the result, and asks the model to continue
— you only write the function.

Write a typed function
----------------------

.. literalinclude:: ../_examples/streaming_tools.py
   :language: python
   :pyobject: add

``@tool`` reads the type annotations to build a JSON Schema. The docstring is
model-facing documentation: ``Args`` describes each parameter, ``Returns``
describes the result, ``Snippet`` shows the call shape, and ``Guidelines`` states
when to use the tool. ``@tool`` and ``@tool(name="public_name")`` both work.

A description and at least one nonempty guideline are required. For a small
tool, provide the guideline on the decorator:

.. code-block:: python

   from zett_agent.tools.base import tool

   @tool(guidelines="Use for exact integer addition.")
   def add(left: int, right: int) -> int:
       """Add two integers exactly."""
       return left + right

Guidelines and snippets help the model choose the right operation. They are
not permission checks. Decorator ``guidelines`` or ``snippet`` values override
the corresponding docstring sections.

Where the model reads guidance
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

By default :class:`~zett_agent.extensions.tool_guidelines.ToolGuidelinesExtension`
writes every tool's snippet and guidelines into the system instructions. Pass
``placement=ToolGuidancePlacement.DESCRIPTION`` to append them to each tool's own
description instead, which suits endpoints that surface only tool definitions:

.. code-block:: python

   from zett_agent.extensions.tool_guidelines import ToolGuidancePlacement, ToolGuidelinesExtension

   guidance = ToolGuidelinesExtension(placement=ToolGuidancePlacement.DESCRIPTION)

In that mode the guidance forms one line of prose: no ``Snippet:`` or
``Guidelines:`` labels, no bullets, and no line breaks of its own. Snippet lines
appear after ``You can call it as`` and each guideline follows as a sentence, all
separated by spaces. A full stop is added unless the guideline already ends with
sentence punctuation; text ending in a CJK ideograph or kana gets
``。``. A description that already spans lines, such as the tool-search catalog,
keeps its formatting and receives the guidance on a new line.

``snippets=False`` or ``guidelines=False`` drops either part in both modes.
Only the request sent to the provider changes; registered tools and stored
history stay as they are.

The blocks other extensions add to a request follow the same choice. The JIT
harness's per-request block and Plan Mode's prompt render the parts enabled
here, and in that mode they carry no tool guidance at all, because each rule
already travels beside its tool.

A tool's return annotation is described as JSON Schema and kept on the tool, but
it is not shown by default: most tools return text the model reads directly.
``returns=True`` adds one sentence after each snippet, so the model knows the
shape before it calls, and it ends a tool whose docstring has a ``Returns``
section with that prose:

.. code-block:: python

   @tool(guidelines="Look up names.")
   def lookup(query: str) -> list[str]:
       """Look up names.

       Returns:
           Matching names, most relevant first.
       """
       return []

   guidance = ToolGuidelinesExtension(returns=True)

.. code-block:: text

   - lookup: You can call it as lookup(query="zett"). It returns {"items":{"type":"string"},"type":"array"}. Matching names, most relevant first.

Return information belongs to the snippets section, so ``snippets=False`` removes
it too. A function without a return annotation, or with one Pydantic cannot
describe, has no sentence about the shape, while a ``Returns`` section alone still
tells the model what the result means. Nothing validates a result against the
schema.

Design arguments the model can supply
------------------------------------------------------------

Every parameter needs a type annotation. Named positional-or-keyword and
keyword-only parameters work; positional-only arguments, ``*args``, and
``**kwargs`` do not. Defaults make arguments optional, and Pydantic-supported
types such as ``Literal``, lists, and nested models can express constraints.

.. code-block:: python

   from typing import Literal

   @tool(guidelines="Choose a supported format for the answer.")
   def choose_format(style: Literal["brief", "detailed"] = "brief") -> str:
       """Choose an answer format."""
       return style

Validation rejects unknown fields and invalid inputs before the function runs,
but it follows Pydantic's normal coercion rules rather than guaranteeing strict
JSON types. Add explicit constraints or checks when conversions are unsafe.

Use :func:`~zett_agent.tools.base.normalize_numeric_args` below ``@tool`` to
opt one or more named, top-level integer parameters into normalization. Each
selected field needs a lower and an upper bound. For example:

.. code-block:: python

   from typing import Annotated

   from pydantic import Field
   from zett_agent.tools import normalize_numeric_args, tool

   @tool(guidelines="Use to preview a batch.")
   @normalize_numeric_args("limit", "wait_seconds")
   def preview(limit: Annotated[int, Field(ge=1, le=100)], wait_seconds: Annotated[int, Field(ge=0, le=60)]) -> str:
       """Describe the batch limits."""
       return f"Up to {limit} items within {wait_seconds} seconds."

Built-in ``int``, finite ``float``, and numeric ``str`` values are truncated
toward zero and clamped to the nearest permitted bound without a notice in
the tool result. Other types, including booleans, are rejected for these fields.
Defaults and all unlisted fields keep their existing validation behavior, and
the advertised schema does not change. Invocation middleware receives a
shallow copy of the argument mapping with normalized values, so replacing a
field does not change the Agent's tool lifecycle events or model history.
Middleware can emit its own events with effective arguments.

Names must be unique across both static and extension-registered tools. Keep
them stable because they are the model-facing API, not just implementation names.

Pydantic's ``title`` annotation never reaches the provider, because the property
name is already the key the model fills in. Describe an argument in the
docstring's ``Args:`` section, or with ``Field(description=...)``, which travels
with the schema; when both are given, ``Args:`` overwrites the field description.

Register it
-----------

Pass tools to the client; the model can now request them.

.. code-block:: python

   client = await create_agent(model, tools=[add])

The model requests the call, the runtime executes it, and the model answers using
the result. Run :doc:`../examples/streaming-tools` to watch reasoning, arguments,
the result, and the final answer in order.

Calling a tool from Python
--------------------------

Decoration returns an :class:`~zett_agent.tools.base.AgentTool`, which is invoked
with a mapping of arguments:

.. code-block:: python

   value = await add({"left": 20, "right": 22})

Synchronous functions run in a worker thread; ``async def`` tools are awaited on
the event loop. Invalid arguments fail schema validation before your code runs.

Choose a result type
--------------------

* Strings reach the model as plain text without extra JSON quoting.
* JSON-compatible values, Pydantic models, and dataclasses are serialized to JSON.
* ``TextContent``, ``ImageContent``, or a nonempty list of these becomes typed
  multimodal tool content; the selected model must support images.

Return a useful, bounded result instead of an open file, client object, or
arbitrary exception. Include the facts the model needs for its next step,
and avoid leaking secrets or returning unnecessarily large data. A return
annotation documents the function; the decorator does not enforce an output
schema for your result.

Handle tool failures safely
------------------------------------------------------------

An ordinary exception from a handler or argument validation becomes an
unsuccessful ``ToolMessage`` and a ``TOOL_FAILED`` event. The next model call
sees a field-level summary for invalid tool arguments and ``str(exception)``
for other errors. The original exception is available to callbacks and
after-tool hooks.
Cancellation and other ``BaseException`` subclasses are not converted into
recoverable tool results.

A call whose arguments the provider could not decode, usually because the
response was cut off, never reaches the handler. ``ToolCall.error`` holds the
reason and the model receives it as a failed result, so it can retry.

Direct Python calls such as ``await add({...})`` still raise the exception.
Sanitize integration errors yourself: exception text from a tool can expose
credentials, paths, or service responses to the model. An exception in a
``before_tool`` lifecycle hook fails the whole request; use tool middleware
when you want a recoverable rejection. See :doc:`../extending/middleware`.

Control concurrent execution
----------------------------

Tools default to ``ToolExecutionMode.PARALLEL``. A model response with several
parallel tools can execute them concurrently; their result events arrive as
each handler finishes. For an operation that needs exclusive local execution,
mark it serial:

.. code-block:: python

   from zett_agent.tools.base import ToolExecutionMode

   @tool(
       execution_mode=ToolExecutionMode.SERIAL,
       guidelines="Use to prepare a mutation; obtain approval before applying it.",
   )
   def prepare_change(description: str) -> str:
       """Prepare a proposed change without applying it."""
       return description

The runtime finishes the parallel batch before running serial tools one at a
time. ``SERIAL`` is not a global lock across sessions or workers. To preserve
the model's call order for the whole response, set
``parallel_tool_call=False`` on the agent or request. Shared mutable resources
still need application-level synchronization and authorization.

Filesystem and shell tools
--------------------------

``FileSystemExtension(read_only=True)`` adds ``read_file``, ``view_image``,
``glob``, and ``grep``. Writable mode also adds ``write_file`` and ``edit``;
``CodingExtension`` adds ``bash``, whose ``timeout_seconds`` defaults to 60 and
is clamped to the range 1–600.

``read_file`` returns a line range of UTF-8 text, each line prefixed with its
1-based number and a tab. ``offset`` names the first line and ``limit`` the most
to return, 2,000 by default; a trailing hint says which offset continues the
file, or points at the shell when a single line is longer than one result may
carry. The line numbers are for reference and are not part of the file.

The separate ``read`` tool (add it with ``ReadExtension``) does the same for text
and also returns a PNG, JPEG, GIF, or WebP file as an image with a one-line
description, so one tool covers both. The bundles register ``read_file`` with
``view_image`` instead, which reads a local image or an HTTP(S) URL.

``edit`` replaces one exact ``old_string`` with ``new_string`` and refuses an
``old_string`` that does not appear exactly once unless ``replace_all`` is set.
``write_file`` replaces a whole file, and there is no delete tool: removing a
file is a shell command, so it goes through the same permission as any other
command.

Both file readers and ``edit`` read with universal newlines, and ``edit`` writes
LF back, so a one-line edit of a CRLF file comes back with LF endings and a CRLF
checkout shows it as a whole-file diff. ``write_file`` writes exactly the text it
is given. A replacement keeps the permission bits of the file it replaces, except
the set-user-ID and set-group-ID bits, which a write clears anyway, and a new file
gets the mode a plain create would give it.

``bash`` runs its command in the working directory, or in ``work_dir``, which is
how a call reaches a subdirectory without ``cd`` lasting into an unrelated call.

Each tool also has its own extension, so an application can offer exactly the
ones it wants:

.. code-block:: python

   from zett_agent.extensions.bash import BashExtension
   from zett_agent.extensions.file_system import EditExtension, GrepExtension, ReadExtension

   extensions = [ReadExtension(), GrepExtension(), EditExtension(), BashExtension()]

:class:`~zett_agent.extensions.tool.ToolExtension` wraps any ``@tool`` function
the same way.

These tools run with the permissions of your process, relative to its working
directory. They are not a security sandbox: restrict the process or container,
and add approval rules before enabling write or shell access for untrusted
input. Long outputs are bounded so a single command cannot consume the whole
context; full output is preserved in a reported file when truncated.

Load optional tools on demand
-----------------------------

For a large toolbox, :class:`~zett_agent.extensions.tool_search.ToolSearchExtension`
keeps tools marked ``deferred=True`` out of the model's context and lets it
search for their definitions. This requires a compatible Responses endpoint or
the Anthropic Messages API; ordinary tool calling works with all built-in
providers.

See :doc:`on-demand` for setup, a skill-loading example, and the distinction
between loading instructions and executing tools.

Next: :doc:`sessions` to keep the conversation, or
:doc:`../extending/first-extension` to register tools dynamically.
