"""Streaming a worker thread's output into the app's Chainlit steps."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import chainlit as cl
from chainlit.utils import utc_now

from lakegen.datastructures.types import ToolCall


@dataclass(frozen=True)
class LiveText:
    """The whole text so far of one live block, as a ``LivePlaceholder`` was last handed it."""

    title: str
    text: str


class LivePlaceholder:
    """What a phase streams its text into (``stream_placeholder``, ``reasoning_placeholder``).

    Each ``markdown`` call hands the whole text so far. The bridge streams it
    into a step of its own, named ``title``, so that two texts streaming at
    once (the model's reasoning and its answer) never interleave.

    Args:
        emit: Where the text goes (``StepStreamBridge.emit``).
        title: The name of the step the text streams into.
    """

    def __init__(self, emit: Callable[[Any], None], title: str) -> None:
        self._emit = emit
        self._title = title

    def markdown(self, text: str) -> None:
        """Show ``text``, the whole text so far, in place of what was shown before."""
        self._emit(LiveText(self._title, text))


class StepStreamBridge:
    """Carries a worker thread's output into a step.

    Plain text is streamed into the step itself; a tool call becomes a
    collapsed step under it; a ``LiveText`` streams into a step of its own
    under it, one per title, open while it streams and collapsed once the
    bridge closes. Everything goes through one queue, in the order it was
    emitted. Chainlit shows a step's sub-steps above its own text.

    Args:
        step: The step the text streams into and the sub-steps nest under.
    """

    def __init__(self, step: cl.Step) -> None:
        self._step = step
        self._loop = asyncio.get_running_loop()
        self._queue: asyncio.Queue[str | ToolCall | LiveText | None] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None
        self._live: dict[str, tuple[cl.Step, str]] = {}

    async def __aenter__(self) -> StepStreamBridge:
        self._task = asyncio.create_task(self._drain())
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        self.emit(None)
        if self._task is not None:
            await self._task
        for step, _shown in self._live.values():
            step.end = utc_now()
            await step.update()
        self._live.clear()

    def emit(self, delta: str | ToolCall | LiveText | None) -> None:
        """Queue text, a tool call or a live text from any thread; ``None`` ends the stream."""
        self._loop.call_soon_threadsafe(self._queue.put_nowait, delta)

    async def _drain(self) -> None:
        while True:
            delta = await self._queue.get()
            if delta is None:
                return
            if isinstance(delta, ToolCall):
                await self._tool_step(delta)
            elif isinstance(delta, LiveText):
                await self._live_text(delta)
            elif delta:
                await self._step.stream_token(delta)

    async def _tool_step(self, call: ToolCall) -> None:
        """The call as a collapsed step of its own: the title, and the result in the step's body."""
        step = cl.Step(name=call.title, type="tool", parent_id=self._step.id, show_input=False)
        step.start = step.end = utc_now()
        step.output = call.output
        step.is_error = call.failed
        await step.send()

    async def _live_text(self, live: LiveText) -> None:
        """Stream what is new in the text into its step, opened on its first visible text."""
        step, shown = self._live.get(live.title, (None, ""))
        if live.text == shown:
            return
        if step is None:
            if not live.text.strip():
                return
            step = cl.Step(
                name=live.title,
                type="llm",
                parent_id=self._step.id,
                default_open=True,
                auto_collapse=True,
                show_input=False,
            )
            step.start = utc_now()
            await step.send()
        if live.text.startswith(shown):
            await step.stream_token(live.text[len(shown) :])
        else:
            # The text was rewritten (a thinking block split off): replace it.
            await step.stream_token(live.text, is_sequence=True)
        self._live[live.title] = (step, live.text)
