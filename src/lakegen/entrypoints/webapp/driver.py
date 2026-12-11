"""The Chainlit driver: the engine's steps shown as Chainlit steps, its gates as buttons.

The engine runs on one worker thread of its own (``_EngineThread``), so
the context its phases set up (the retrieval capture) stays whole from the
first step to the last; the driver, on the event loop, opens a ``cl.Step``
with a stream bridge for each stage, fills the session the summaries read,
and answers each request with buttons and prompts. What a phase streams
(the model's reasoning, the keywords, the coder's work) goes into a step of
its own under the stage's step; when the stage ends, the stage's step shows
its summary. Stop reaches a running phase through the session's cancel
check; at a gate the driver throws the cancellation into the engine so the
run is recorded. The engine's logic underneath is the batch service's.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import threading
from collections.abc import Callable
from typing import Any

import chainlit as cl

from lakegen.datastructures.errors import WorkflowCancelled, WorkflowTimedOut
from lakegen.datastructures.results import QueryResult
from lakegen.datastructures.types import ToolCall
from lakegen.entrypoints.webapp.i18n import t
from lakegen.entrypoints.webapp.sections import (
    build_attempt_block,
    build_final_message,
    build_phase1_summary,
    build_phase2_summary,
    build_unified_summary,
    fenced_text,
    format_retrieval_keywords,
    is_memgpt_trace,
    result_files,
    titled_tables,
)
from lakegen.entrypoints.webapp.state import LakeGenSession
from lakegen.entrypoints.webapp.streaming import LivePlaceholder, StepStreamBridge
from lakegen.pipeline.engine import Pipeline
from lakegen.pipeline.observability.tracing import HumanGate
from lakegen.pipeline.run.context import RunContext
from lakegen.pipeline.run.events import (
    Answer,
    Approve,
    CoderRejected,
    Force,
    Rediscover,
    Regenerate,
    Reject,
    ReviewKeywords,
    ReviewTables,
    RunStarted,
    StageFinished,
    StageStarted,
)
from lakegen.pipeline.wiring.hooks import StageHooks

logger = logging.getLogger(__name__)

Asker = Callable[..., Any]

UNIFIED_STEP = "Phase 1 & 2 (Unified Architect & Search)"


class _EngineThread:
    """The engine's generator on one thread; the loop sends answers in and awaits what comes out."""

    def __init__(self, steps, loop: asyncio.AbstractEventLoop) -> None:
        self.steps = steps
        self.loop = loop
        self.inbox: queue.Queue = queue.Queue()
        self.thread = threading.Thread(target=self._run, name="lakegen-engine", daemon=True)
        self.finished = False

    def start(self) -> None:
        self.thread.start()

    async def send(self, answer: Answer | None) -> tuple[str, Any]:
        """Run the engine to its next yield: ``("event", event)`` or ``("done", result)``."""
        future = self.loop.create_future()
        self.inbox.put(("send", answer, future))
        return await future

    async def throw(self, exc: BaseException) -> None:
        """Raise ``exc`` inside the engine at its current yield; it records the run and ends."""
        future = self.loop.create_future()
        self.inbox.put(("throw", exc, future))
        try:
            await future
        except BaseException as error:  # noqa: BLE001  (the engine re-raises what it was thrown; the record is written)
            logger.debug("The engine ended on the thrown exception: %r", error)

    def close(self) -> None:
        if not self.finished:
            self.inbox.put(("close", None, None))

    def _run(self) -> None:
        while True:
            command, payload, future = self.inbox.get()
            try:
                if command == "close":
                    self.steps.close()
                    return
                event = self.steps.send(payload) if command == "send" else self.steps.throw(payload)
                outcome: tuple[str, Any] = ("event", event)
            except StopIteration as stop:
                outcome = ("done", stop.value)
            except BaseException as exc:  # noqa: BLE001  (the exception travels to the loop)
                outcome = ("error", exc)
            self.finished = outcome[0] != "event"
            if future is not None:
                self.loop.call_soon_threadsafe(self._resolve, future, outcome)
            if self.finished:
                return

    @staticmethod
    def _resolve(future: asyncio.Future, outcome: tuple[str, Any]) -> None:
        if future.cancelled():
            return
        kind, payload = outcome
        if kind == "error":
            future.set_exception(payload)
        else:
            future.set_result(outcome)


def _require(opened: _OpenStep | None, stage: str) -> _OpenStep:
    """The step open for ``stage``; a stage that ends with none open is a driver bug."""
    if opened is None:
        # AssertionError, as the assert this replaces raised: a RuntimeError would
        # reach the workflow's handler for a lake without tables, and be reported as one.
        raise AssertionError(f"the {stage} step is not open")
    return opened


class _OpenStep:
    """A Chainlit step with its stream bridge, entered now and left on request."""

    def __init__(self, step: Any, bridge: Any = None) -> None:
        self.step = step
        self.bridge = bridge

    @classmethod
    async def enter(cls, step: Any, *, bridge: bool, bridge_class: type) -> _OpenStep:
        await step.__aenter__()
        opened = cls(step)
        if bridge:
            await opened.open_bridge(bridge_class)
        return opened

    async def open_bridge(self, bridge_class: type) -> None:
        self.bridge = bridge_class(self.step)
        await self.bridge.__aenter__()

    async def close_bridge(self) -> None:
        """Finish what was streamed into the step, the step staying open."""
        if self.bridge is not None:
            await self.bridge.__aexit__(None, None, None)
            self.bridge = None

    async def leave(self) -> None:
        await self.close_bridge()
        await self.step.__aexit__(None, None, None)

    def emit(self, delta: Any) -> None:
        if self.bridge is not None:
            self.bridge.emit(delta)

    def tool(self, call: ToolCall) -> None:
        """A tool call, shown as a step under this one."""
        self.emit(call)

    def placeholder(self, title: str) -> LivePlaceholder:
        """A placeholder whose text streams into a step of its own under this one."""
        return LivePlaceholder(self.emit, title)


class ChainlitDriver:
    """Drives one question through the engine in the chat.

    It opens a Chainlit step for each stage the engine starts, fills the
    session as stages finish, and answers the engine's reviews with the
    chat's buttons and prompts.

    Args:
        pipeline: The engine the question runs on.
        ctx: The run's context.
        session: The chat's session, which the driver fills.
        ask_choice: Asks the person to pick a button; returns the value picked.
        ask_hint: Asks the person for a hint; returns the hint.
        bridge_class: Streams a worker thread's output into a step.

    Attributes:
        unified: Whether the run uses the unified agent.
        hooks: The stage hooks the engine streams through and checks Stop with.
        discovery: The discovery step, while it is open.
        coding: The coding step, while it is open.
        attempt: The coding step's stream for the code attempt in progress.
        answer_step: The answer step, while it is open.
        attempt_blocks: The code attempts as shown in the coding step.
        user_hint: The person's hint for the round in progress.
        pending_hint: The hint the next round will take.
        recalculated: Whether the keywords in review were recalculated on request.
        reselecting: Whether the next round re-selects with the same keywords.
    """

    def __init__(
        self,
        pipeline: Pipeline,
        ctx: RunContext,
        session: LakeGenSession,
        *,
        ask_choice: Asker,
        ask_hint: Asker,
        bridge_class: type = StepStreamBridge,
    ) -> None:
        self.pipeline = pipeline
        self.ctx = ctx
        self.session = session
        self.ask_choice = ask_choice
        self.ask_hint = ask_hint
        self.bridge_class = bridge_class
        self.unified = ctx.experiment.use_unified_agent
        self.hooks = StageHooks(cancel_check=session.check_cancelled)
        self.discovery: _OpenStep | None = None
        self.coding: _OpenStep | None = None
        self.attempt: _OpenStep | None = None
        self.answer_step: _OpenStep | None = None
        self.attempt_blocks: list[str] = []
        self.user_hint = ""
        """What the person asked of the round in progress; the summaries show it as the approval hint."""
        self.pending_hint = ""
        self.recalculated = False
        self.reselecting = False
        """The next round re-selects with the same keywords: it opens at phase 2."""

    # --- the loop -------------------------------------------------------------

    async def run(self, question: str) -> QueryResult:
        """Run the question on the engine on its own thread, handling each event it yields.

        Args:
            question: The question.

        Returns:
            The engine's result.

        Raises:
            WorkflowTimedOut: When a prompt timed out (the engine records the run first).
            WorkflowCancelled: When Stop was pressed at a gate (likewise).
            asyncio.CancelledError: When the chat task was cancelled at a gate (likewise).
        """
        steps = self.pipeline.steps(
            question,
            interventions=self.session.intervention_recorder,
            hooks=self.hooks,
        )
        engine = _EngineThread(steps, asyncio.get_running_loop())
        engine.start()
        answer: Answer | None = None
        try:
            while True:
                kind, payload = await engine.send(answer)
                if kind == "done":
                    return payload
                try:
                    answer = await self.handle(payload)
                except (WorkflowTimedOut, WorkflowCancelled, asyncio.CancelledError) as exc:
                    # The engine waits at a gate: it records the run with the
                    # cancellation or the timeout and ends on its own thread.
                    thrown = (
                        exc
                        if isinstance(exc, WorkflowTimedOut | WorkflowCancelled)
                        else WorkflowCancelled("Workflow stopped by user.")
                    )
                    await engine.throw(thrown)
                    raise
        finally:
            engine.close()

    async def handle(self, event) -> Answer | None:
        """Show an engine event in the chat; a review gets the person's answer."""
        if isinstance(event, RunStarted):
            return None
        if isinstance(event, StageStarted):
            await self.stage_started(event)
        elif isinstance(event, StageFinished):
            await self.stage_finished(event)
        elif isinstance(event, ReviewKeywords):
            return await self.review_keywords(event)
        elif isinstance(event, ReviewTables):
            return await self.review_tables(event)
        elif isinstance(event, CoderRejected):
            return await self.coder_rejected(event)
        return None

    # --- steps ----------------------------------------------------------------

    async def _open(self, name: str, *, type: str, bridge: bool = True, **kwargs) -> _OpenStep:
        step = cl.Step(name=name, type=type, default_open=True, **kwargs)
        return await _OpenStep.enter(step, bridge=bridge, bridge_class=self.bridge_class)

    def _stream_into(self, opened: _OpenStep) -> None:
        """Send the agents' text and tool calls into the step (the selection, the unified agent)."""
        self.hooks.stream, self.hooks.tool_call = opened.emit, opened.tool
        self.hooks.stream_placeholder = self.hooks.reasoning_placeholder = None

    def _placeholders_under(
        self, opened: _OpenStep, stream_title: str, reasoning_title: str
    ) -> None:
        """Give the keyword writer or the coder a step of its own for its output and its reasoning."""
        self.hooks.stream = self.hooks.tool_call = None
        self.hooks.stream_placeholder = opened.placeholder(stream_title)
        self.hooks.reasoning_placeholder = opened.placeholder(reasoning_title)

    async def stage_started(self, event: StageStarted) -> None:
        """Open the step of the stage that starts."""
        if event.stage == "discovery":
            self.user_hint, self.pending_hint = self.pending_hint, ""
            self.recalculated = False
            if self.unified:
                self.discovery = await self._open(UNIFIED_STEP, type="run", auto_collapse=True)
                self._stream_into(self.discovery)
            elif self.reselecting:
                self.reselecting = False
                await self._open_selection_step()
            else:
                await self._open_keyword_step()
        elif event.stage == "coding":
            await self._open_coding_step()
        elif event.stage == "code":
            await self._open_attempt(event.attempt)
        elif event.stage == "answer":
            if self.coding is not None:
                await self.coding.leave()
                self.coding = None
            self.answer_step = await self._open(t("phase4.step"), type="llm", bridge=False)

    async def _open_selection_step(self) -> None:
        self.discovery = await self._open(t("phase2.step"), type="run", auto_collapse=True)
        self._stream_into(self.discovery)

    async def _open_keyword_step(self) -> None:
        self.discovery = await self._open(t("phase1.step"), type="llm")
        self._placeholders_under(
            self.discovery, t("phase1.keyword_stream"), t("phase1.model_reasoning")
        )

    async def _open_coding_step(self) -> None:
        self.coding = await self._open(t("phase3.step"), type="run", bridge=False)
        self.attempt_blocks = []

    async def _open_attempt(self, number: int) -> None:
        """The attempt's output and reasoning stream into steps of their own under the coding step."""
        coding = _require(self.coding, "coding")
        self.attempt = _OpenStep(coding.step)
        await self.attempt.open_bridge(self.bridge_class)
        attempt = f"{t('summary.attempt')} {number}"
        self._placeholders_under(
            self.attempt,
            f"{attempt} · {t('phase3.code_stream')}",
            f"{attempt} · {t('phase3.model_reasoning')}",
        )

    async def stage_finished(self, event: StageFinished) -> None:
        """Fill the session from the stage that finished and close its step."""
        if event.stage == "discovery":
            await self.discovery_finished(event)
        elif event.stage == "code":
            await self.code_finished(event)
        elif event.stage == "answer":
            await self.answer_finished(event)

    # --- discovery ------------------------------------------------------------

    async def discovery_finished(self, event: StageFinished) -> None:
        """Store what discovery found and show its summary, or the rejection of the keywords."""
        session, d = self.session, event.details
        session.tables = list(d["selected"])
        session.keywords = list(d["keywords"])
        session.candidates = list(d["selected"] if self.unified else d["candidates"])
        session.solr_metadata_map = dict(d["metadata"])
        session.architect_reasoning = d["reasoning"]
        session.alternatives = list(
            (d.get("selection_plan") or {}).get("alternatives", {}).get("offered", [])
        )
        session.full_trace = d["trace"] if self.unified else d["selection_trace"]
        opened = _require(self.discovery, "discovery")
        if self.unified:
            session.tokens["p1"] += d["tokens"]
            opened.step.output = build_unified_summary(session, d["tokens"])
            self._show_trace(opened)
            await opened.leave()
            return
        session.tokens["p2"] += d["phase_tokens"][1]
        if event.detail == "keywords_rejected":
            reason = (
                d["reasoning"]
                .replace("REJECT_KEYWORDS:", "", 1)
                .replace("REJECT_KEYWORDS", "", 1)
                .strip()
            )
            session.fallback_reason = (
                reason or "The candidate tables did not match the generated keywords."
            )
            opened.step.output = t("phase2.keywords_rejected", reason=session.fallback_reason)
            await opened.leave()
            await cl.Message(
                content=t("phase2.architect_rejected", feedback=session.fallback_reason)
            ).send()
            return
        opened.step.output = build_phase2_summary(session, self.user_hint)
        if is_memgpt_trace(session.full_trace):
            self._show_trace(opened)
        await opened.leave()

    def _show_trace(self, opened: _OpenStep) -> None:
        """The selection's full trace, as a collapsed step under the selection step."""
        if self.session.full_trace:
            opened.tool(
                ToolCall("trace", t("summary.full_trace"), fenced_text(self.session.full_trace))
            )

    async def review_keywords(self, event: ReviewKeywords) -> Answer:
        """Show the keywords and ask the person to approve them or give a hint for new ones."""
        session = self.session
        label = (
            t("phase1.recalculation")
            if self.recalculated
            else t("phase1.fallback_regeneration")
            if event.hint
            else t("phase1.initial_generation")
        )
        session.keywords = list(event.keywords)
        session.raw_keywords = event.raw
        session.tokens["p1"] += event.tokens
        session.record_phase1_run(
            label, event.hint, list(event.keywords), event.raw, event.tokens, event.reasoning
        )
        keywords = format_retrieval_keywords(session, session.keywords)
        opened = _require(self.discovery, "discovery")
        opened.step.output = (
            f"{t('summary.keywords').title()}: {keywords}\n\n"
            f"{t('summary.tokens').title()}: `{event.tokens}`"
        )
        await opened.leave()
        session.check_cancelled()
        action = await self.ask_choice(
            t("phase1.review_keywords", keywords=keywords),
            [
                ("approve_keywords", "approve", t("phase1.approve")),
                ("recalculate_keywords", "recalculate", t("phase1.recalculate")),
            ],
            phase="discovery",
            gate=HumanGate.KEYWORD_APPROVAL,
            approved_value="approve",
            remove_after_answer=True,
        )
        if action == "approve":
            opened.step.output = build_phase1_summary(session, event.hint)
            await opened.step.update()
            await self._open_selection_step()
            return Approve()
        session.check_cancelled()
        hint = await self.ask_hint(
            t("phase1.change_hint"),
            phase="discovery",
            gate=HumanGate.KEYWORD_HINT,
            remove_after_answer=True,
        )
        self.recalculated = True
        await self._open_keyword_step()
        return Regenerate(hint)

    async def review_tables(self, event: ReviewTables) -> Answer:
        """Show the selected tables by title and ask the person to approve them or give a hint."""
        session = self.session
        tables = titled_tables(session, list(event.selected))
        if self.unified:
            keywords = format_retrieval_keywords(session, list(event.keywords))
            tables = f"**{t('summary.keywords_used')}:** {keywords}\n\n{tables}"
        names = ("approve_selection", "recalculate_selection")
        if not self.unified:
            names = ("approve_tables", "recalculate_tables")
        action = await self.ask_choice(
            t("phase2.review_tables", tables=tables, reasoning=event.reasoning),
            [
                (names[0], "approve", t("phase2.approve")),
                (names[1], "recalculate", t("phase2.recalculate")),
            ],
            phase="discovery",
            gate=HumanGate.DATASET_APPROVAL,
            approved_value="approve",
            remove_after_answer=True,
        )
        if action == "approve":
            return Approve()
        session.check_cancelled()
        if self.unified:
            prompt = t("phase2.unified_change_hint")
            if event.architect_feedback:
                prompt += "\n\n" + t("phase2.architect_feedback_kept")
        else:
            prompt = t("phase2.change_hint")
        hint = await self.ask_hint(
            prompt, phase="discovery", gate=HumanGate.DATASET_HINT, remove_after_answer=True
        )
        self.pending_hint = hint
        # The chat re-selects with the same keywords; the CLI writes new ones.
        self.reselecting = not self.unified
        return Reject(hint, regenerate_keywords=self.unified)

    # --- coding ---------------------------------------------------------------

    async def code_finished(self, event: StageFinished) -> None:
        """Record a code attempt and show it in the coding step, closing the step when coding ends."""
        session, d, coding = self.session, event.details, _require(self.coding, "coding")
        if self.attempt is not None:
            await self.attempt.close_bridge()
            self.attempt = None
        status = {"succeeded": "success", "tables_rejected": "rejected tables"}.get(
            event.detail, "error"
        )
        session.tokens["p3"] += d["tokens"]
        session.final_code = d["clean_code"]
        session.raw_result = d["raw_result"]
        session.execution_error = str(d["error"] or "")
        shown = d["raw_result"] if status == "success" else event.message
        self.attempt_blocks.append(build_attempt_block(event.attempt, status, shown, d["tokens"]))
        coding.step.output = "\n\n".join(self.attempt_blocks)
        if status == "error" and event.more:
            await coding.step.update()
            return
        await coding.leave()
        self.coding = None

    async def coder_rejected(self, event: CoderRejected) -> Answer:
        """Ask the person whether to re-evaluate the tables the coder rejected or run the code anyway."""
        self.session.fallback_reason = event.reason
        action = await self.ask_choice(
            t("workflow.tables_rejected", feedback=event.reason),
            [
                ("reevaluate_tables", "reevaluate", t("workflow.reevaluate_tables")),
                ("force_execution", "force", t("workflow.force_execution")),
            ],
            phase="code",
            gate=HumanGate.FORCE_EXECUTION_CONFIRMATION,
            approved_value="force",
        )
        if action == "force":
            await self._open_coding_step()
            return Force()
        return Rediscover()

    # --- the answer -----------------------------------------------------------

    async def answer_finished(self, event: StageFinished) -> None:
        """Close the answer step and send the answer, with the generated code and its output beside it."""
        session, opened = self.session, _require(self.answer_step, "answer")
        session.final_answer = event.details["answer"]
        session.tokens["p4"] = event.details["tokens"]
        await opened.leave()
        self.answer_step = None
        elements = [
            cl.Text(
                name=name,
                content=content,
                language="python" if name.endswith(".py") else "text",
                display="side",
            )
            for name, content in result_files(session)
            if content
        ]
        await cl.Message(
            content=build_final_message(session, unified=self.unified), elements=elements
        ).send()
