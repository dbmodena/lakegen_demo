"""The Markdown the chat shows for each phase of a run, read from the session."""

from __future__ import annotations

from typing import Any

from lakegen.entrypoints.webapp.i18n import t
from lakegen.entrypoints.webapp.state import LakeGenSession
from lakegen.llm.agent_activity import (
    extract_phase2_activity_log,
    format_phase2_solr_results,
)
from lakegen.pipeline.discovery.selectors.memgpt import TRACE_HEADER as MEMGPT_TRACE

CODE_FILE = "generated_code.py"
OUTPUT_FILE = "execution_output.txt"
# A step shows this much of a script's output; the output file holds all of it.
SHOWN_OUTPUT_CHARS = 3000


def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def fenced_text(content: str) -> str:
    """``content`` in a text code block whose fence no line of it can close."""
    fence = "```"
    while fence in content:
        fence += "`"
    return f"{fence}text\n{content}\n{fence}"


def format_hint(hint: str) -> str:
    """The person's hint in backticks, or the "none" marker when there is none."""
    return f"`{hint}`" if hint else t("summary.none")


def format_retrieval_keywords(session: LakeGenSession, keywords: list[str]) -> str:
    """Keywords as the chat shows them, flagged when retrieval never searches them."""
    listed = ", ".join(f"`{kw}`" for kw in keywords) or t("summary.none")
    if session.runtime.retrieval.mode.ranks_question_only:
        return t("summary.question_only_keywords", keywords=listed)
    return listed


def titled_table(session: LakeGenSession, table: str) -> str:
    """The table by its catalogue title and its id, or by its id when it has no title."""
    title = " ".join(str(session.solr_metadata_map.get(table, {}).get("title") or "").split())
    return f"**{title}** · `{table}`" if title else f"`{table}`"


def titled_tables(session: LakeGenSession, tables: list[str]) -> str:
    """The tables as a Markdown list, each by its title; the "no tables" line when there are none."""
    return "\n".join(f"- {titled_table(session, table)}" for table in tables) or t(
        "summary.no_tables"
    )


def build_phase1_summary(session: LakeGenSession, approval_hint: str = "") -> str:
    """The keyword step's summary: the confirmed keywords, the hint, the tokens and each round.

    Args:
        session: The question's session.
        approval_hint: The hint the person gave for the approved round.

    Returns:
        The summary as Markdown.
    """
    keywords = ", ".join(f"`{kw}`" for kw in session.keywords)
    if session.runtime.retrieval.mode.ranks_question_only:
        keywords = format_retrieval_keywords(session, session.keywords)
    lines = [
        f"**{t('summary.confirmed_keywords')}**",
        keywords or t("summary.no_keywords"),
        "",
        f"- {t('summary.approval_hint')}: {format_hint(approval_hint)}",
        f"- {t('summary.total_tokens')}: `{session.tokens['p1']}`",
    ]
    if session.phase1_runs:
        lines.extend(["", f"**{t('summary.generation_attempts')}**"])
        for idx, run in enumerate(session.phase1_runs, 1):
            run_keywords = ", ".join(f"`{kw}`" for kw in run.get("keywords", []))
            lines.append(
                f"{idx}. {run.get('label', 'Generation')} - "
                f"{t('summary.hint')}: "
                f"{format_hint(run.get('hint', ''))}; "
                f"{t('summary.tokens')}: `{run.get('tokens', 0)}`; "
                f"{t('summary.keywords')}: "
                f"{run_keywords or t('summary.none')}"
            )
    return "\n".join(lines)


def is_memgpt_trace(trace: str) -> bool:
    """Whether the selection came from the MemGPT selector, whose tool calls the step shows one by one."""
    return MEMGPT_TRACE in (trace or "")[:400]


def alternatives_block(session: LakeGenSession) -> str:
    """The other selections the selector offers, each with what differs; empty when it offers none."""
    lines = []
    for alt in session.alternatives:
        tables = ", ".join(titled_table(session, table) for table in alt.get("tables", []))
        note = " ".join(str(alt.get("note") or "").split())
        lines.append(f"- {tables}" + (f" — {note}" if note else ""))
    if not lines:
        return ""
    return f"**{t('summary.alternatives')}**\n\n" + "\n".join(lines) + "\n\n"


def build_memgpt_summary(session: LakeGenSession, approval_hint: str = "") -> str:
    """The MemGPT selector's outcome: the tables by title, its alternatives and why; the candidates and its calls are the steps above."""
    return f"""
**{t("summary.selected_tables")}**

{titled_tables(session, session.tables)}

{alternatives_block(session)}**{t("summary.selector_reasoning")}**

{session.architect_reasoning or t("summary.no_architect_reasoning")}

_{t("summary.selector_steps")}_

- {t("summary.approval_hint")}: {format_hint(approval_hint)}
- {t("summary.total_tokens")}: `{session.tokens["p2"]}`
""".strip()


def build_phase2_summary(session: LakeGenSession, approval_hint: str = "") -> str:
    """The selection step's summary: the candidates, the tables chosen, the reasoning and the log.

    A MemGPT selection gets ``build_memgpt_summary`` instead, since its
    candidates and calls are shown as steps of their own.

    Args:
        session: The question's session.
        approval_hint: The hint the person gave for the approved round.

    Returns:
        The summary as Markdown.
    """
    if is_memgpt_trace(session.full_trace):
        return build_memgpt_summary(session, approval_hint)
    selected = "\n".join(f"- `{table}`" for table in session.tables)
    activity_log = extract_phase2_activity_log(session.full_trace)
    candidate_log = format_phase2_solr_results(
        session.candidates,
        session.solr_metadata_map,
        heading=t("summary.candidate_tables"),
    )
    return f"""
{candidate_log}

**{t("summary.selected_tables")}**

{selected or t("summary.no_tables")}

**{t("summary.architect_reasoning")}**

{session.architect_reasoning or t("summary.no_architect_reasoning")}

**{t("summary.activity_log")}**

{activity_log or t("summary.no_activity_log")}

**{t("summary.metadata")}**

- {t("summary.approval_hint")}: {format_hint(approval_hint)}
- {t("summary.total_tokens")}: `{session.tokens["p2"]}`
""".strip()


def build_unified_summary(session: LakeGenSession, tokens: int) -> str:
    """The unified agent's outcome: its keywords, the tables by title, its alternatives and why; its trace is the step above."""
    return f"""
**{t("summary.keywords_used")}:** {format_retrieval_keywords(session, session.keywords)}

**{t("summary.selected_tables")}**

{titled_tables(session, session.tables)}

{alternatives_block(session)}**{t("summary.selector_reasoning")}**

{session.architect_reasoning or t("summary.no_architect_reasoning")}

- {t("summary.total_tokens")}: `{tokens}`
""".strip()


def build_attempt_block(attempt: int, status: str, output: Any, tokens: int) -> str:
    """One code attempt in the coding step: its status and tokens, then what it printed or why it failed."""
    label = t(f"status.{status.lower().replace(' ', '_')}", default=status)
    text = t("phase3.success") if _blank(output) else str(output)
    if len(text) > SHOWN_OUTPUT_CHARS:
        text = text[:SHOWN_OUTPUT_CHARS] + "\n" + t("phase3.output_cut", file=OUTPUT_FILE)
    return (
        f"**{t('summary.attempt')} {attempt} · {label}** · {t('summary.tokens')} `{tokens}`\n\n"
        f"{fenced_text(text)}"
    )


def build_final_message(session: LakeGenSession, *, unified: bool) -> str:
    """The run's last message: the answer, the files beside it, and the tokens each phase spent.

    The file names are written out because Chainlit links an element of a
    message only where its name appears in the message's text.

    Args:
        session: The question's session, with the answer filled in.
        unified: Whether discovery ran the unified agent (its tokens are ``p1``).

    Returns:
        The message as Markdown.
    """
    parts = [session.final_answer.strip() or t("result.no_answer")]
    files = [name for name, kept in result_files(session) if kept]
    if files:
        parts.append(f"{t('result.files')}: " + " · ".join(files))
    phases = (
        ("p1", t("tokens.discovery") if unified else t("tokens.keywords")),
        ("p2", t("tokens.selection")),
        ("p3", t("tokens.code")),
        ("p4", t("tokens.answer")),
    )
    spent = [f"{label} {session.tokens[key]:,}" for key, label in phases if session.tokens.get(key)]
    if spent:
        parts.append(f"_{t('summary.tokens').capitalize()}: " + " · ".join(spent) + "_")
    return "\n\n".join(parts)


def result_files(session: LakeGenSession) -> list[tuple[str, str]]:
    """The files the final message links to, by name, with their contents ("" when there is none)."""
    raw_result = session.raw_result
    return [
        (CODE_FILE, session.final_code or ""),
        (OUTPUT_FILE, "" if _blank(raw_result) else str(raw_result)),
    ]
