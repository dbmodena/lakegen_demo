"""Provider-neutral, typed helpers for structured run telemetry."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PhaseName = Literal["discovery", "code", "result"]

_EMPTY_HINT_VALUES = {"", "skip", "none", "no"}


def normalize_hint(value: Any) -> str:
    """Return the usable hint without retaining ignored sentinel values."""
    hint = str(value or "").strip()
    return "" if hint.casefold() in _EMPTY_HINT_VALUES else hint


class TelemetryModel(BaseModel):
    """A frozen telemetry record that refuses unknown fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class LLMPhaseRecord(TelemetryModel):
    """The LLM usage of one logical pipeline phase.

    Attributes:
        phase: The phase: discovery, code or result.
        phase_invocation_count: How many times the phase function ran.
        provider_call_count: The provider calls made, when known.
        total_tokens: The tokens the phase spent.
        prompt_tokens: The prompt tokens, when the provider reports them.
        completion_tokens: The completion tokens, when the provider reports them.
        usage_breakdown_available: Whether prompt and completion tokens are known.
        call_count: Backward-compatible alias. It has always counted phase-function
            invocations, not necessarily calls made internally by the provider.
    """

    phase: PhaseName
    phase_invocation_count: int = Field(ge=0)
    provider_call_count: int | None = Field(default=None, ge=0)
    total_tokens: int = Field(ge=0)
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    usage_breakdown_available: bool = False
    call_count: int = Field(ge=0)


class HumanGate(StrEnum):
    """The points where a person can approve or steer the run."""

    KEYWORD_APPROVAL = "keyword_approval"
    DATASET_APPROVAL = "dataset_approval"
    KEYWORD_HINT = "keyword_hint"
    DATASET_HINT = "dataset_hint"
    FORCE_EXECUTION_CONFIRMATION = "force_execution_confirmation"


class HumanIntervention(TelemetryModel):
    """One answer a person gave at a gate: an approval or a hint, never its text.

    Attributes:
        phase: The phase the gate belongs to.
        gate: The gate.
        type: ``approval`` or ``hint``.
        elapsed_seconds: How long the person took.
        approved: Whether the person approved; set for approvals only.
        provided: Whether the person gave a hint; set for hints only.
    """

    phase: PhaseName
    gate: HumanGate
    type: Literal["approval", "hint"]
    elapsed_seconds: float = Field(ge=0.0)
    approved: bool | None = None
    provided: bool | None = None

    @model_validator(mode="after")
    def validate_payload(self) -> HumanIntervention:
        """Check that an approval carries only ``approved`` and a hint only ``provided``.

        Returns:
            The intervention, unchanged.

        Raises:
            ValueError: When the fields do not match the type.
        """
        if self.type == "approval" and (self.approved is None or self.provided is not None):
            raise ValueError("approval interventions require only 'approved'")
        if self.type == "hint" and (self.provided is None or self.approved is not None):
            raise ValueError("hint interventions require only 'provided'")
        return self


class HumanInterventionRecorder:
    """Run-local recorder that never stores free-form answers or hints."""

    def __init__(self) -> None:
        self._events: list[HumanIntervention] = []

    def record_approval(
        self,
        *,
        phase: PhaseName,
        gate: HumanGate,
        approved: bool,
        elapsed_seconds: float,
    ) -> None:
        """Record an approval gate's answer.

        Args:
            phase: The phase the gate belongs to.
            gate: The gate.
            approved: Whether the person approved.
            elapsed_seconds: How long the person took; negative values count as 0.
        """
        self._events.append(
            HumanIntervention(
                phase=phase,
                gate=gate,
                type="approval",
                approved=approved,
                elapsed_seconds=max(0.0, elapsed_seconds),
            )
        )

    def record_hint(
        self,
        *,
        phase: PhaseName,
        gate: HumanGate,
        provided: bool,
        elapsed_seconds: float,
    ) -> None:
        """Record whether a person gave a hint at a hint gate, without the hint.

        Args:
            phase: The phase the gate belongs to.
            gate: The gate.
            provided: Whether the person gave a hint.
            elapsed_seconds: How long the person took; negative values count as 0.
        """
        self._events.append(
            HumanIntervention(
                phase=phase,
                gate=gate,
                type="hint",
                provided=provided,
                elapsed_seconds=max(0.0, elapsed_seconds),
            )
        )

    def to_list(self) -> list[dict[str, Any]]:
        """The recorded interventions, as JSON-ready dicts."""
        return [event.model_dump(mode="json") for event in self._events]


_TOOL_PATTERNS = (
    re.compile(r"Tool:\s*`([^`]+)`"),
    re.compile(r"ToolCall:\s*([\w.-]+)"),
    re.compile(r"tool_name=['\"]([\w.-]+)['\"]"),
)

# "**Tool #1: ...**"; traces written before 2026-11-24 say "**Phase 2 tool #1: ...**".
_FORMATTED_TOOL_CALL_PATTERN = re.compile(
    r"\*\*(?:Phase 2 tool|Tool) #\d+:.*?\*\*\s*\n- Tool:\s*`([^`]+)`",
    re.MULTILINE,
)


def summarize_tool_calls(trace: str) -> list[dict[str, object]]:
    """Count the discovery tool calls a trace mentions, by tool name.

    The formatted tool-call headers are counted when the trace has them;
    otherwise every ``Tool:``, ``ToolCall:`` and ``tool_name=`` mention is.

    Args:
        trace: The run's discovery trace.

    Returns:
        One ``{"phase", "type", "count"}`` record per tool, sorted by name.
    """
    counts: dict[str, int] = {}
    formatted_calls = _FORMATTED_TOOL_CALL_PATTERN.findall(trace or "")
    if formatted_calls:
        for name in formatted_calls:
            counts[name] = counts.get(name, 0) + 1
    else:
        for pattern in _TOOL_PATTERNS:
            for name in pattern.findall(trace or ""):
                counts[name] = counts.get(name, 0) + 1
    return [
        {"phase": "discovery", "type": name, "count": count}
        for name, count in sorted(counts.items())
    ]


def build_llm_phase_records(
    *,
    total_tokens: Mapping[str, int],
    phase_invocations: Mapping[str, int],
) -> list[dict[str, Any]]:
    """Return one non-overlapping record for each logical pipeline phase."""
    records = []
    for phase in ("discovery", "code", "result"):
        invocations = max(0, int(phase_invocations.get(phase, 0)))
        record = LLMPhaseRecord(
            phase=phase,
            phase_invocation_count=invocations,
            provider_call_count=None,
            total_tokens=max(0, int(total_tokens.get(phase, 0))),
            prompt_tokens=None,
            completion_tokens=None,
            usage_breakdown_available=False,
            call_count=invocations,
        )
        records.append(record.model_dump(mode="json"))
    return records


def _identity_values(value: Any) -> set[str]:
    """The casefolded names a table id can match by: whole, stem, and after its last colon."""
    if value is None:
        return set()
    text = str(value).strip().casefold()
    if not text:
        return set()
    values = {text, Path(text).stem}
    if ":" in text:
        suffix = text.rsplit(":", 1)[-1]
        values.update({suffix, Path(suffix).stem})
    return values


def summarize_final_ranking(
    retrieval_runs: Sequence[Mapping[str, Any]],
    selected_tables: Sequence[str],
) -> list[dict[str, Any]]:
    """Summarize only the final retrieval attempt; full history remains elsewhere."""
    if not retrieval_runs:
        return []
    indexed_runs = list(enumerate(retrieval_runs, start=1))
    final_index, final_run = max(
        indexed_runs,
        key=lambda item: int(item[1].get("retrieval_attempt") or item[0]),
    )
    attempt = int(final_run.get("retrieval_attempt") or final_index)
    mode = str(final_run.get("mode") or "unknown")
    selected_identities = {
        identity for table in selected_tables for identity in _identity_values(table)
    }
    ranking: list[dict[str, Any]] = []
    for hit in final_run.get("hits", []):
        if not isinstance(hit, Mapping):
            continue
        hit_identities = {
            identity
            for key in ("resource_id", "dataset_id", "title", "document_key")
            for identity in _identity_values(hit.get(key))
        }
        ranking.append(
            {
                "attempt": attempt,
                "mode": mode,
                "resource_id": hit.get("resource_id"),
                "rank": hit.get("rank"),
                "score": hit.get("score"),
                "selected": bool(selected_identities & hit_identities),
            }
        )
    return ranking
