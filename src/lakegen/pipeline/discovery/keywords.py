"""Phase 1 of the divided architecture: the keyword writer and the strict-AND check of its keywords.

The writer streams a retrieval intent whose search terms become the keywords
of Phase 2's retrieval; ``KeywordSearch`` counts each proposal before
retrieval runs and refuses or bans the word sets that match no table.
"""

import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llama_index.core import Settings
from llama_index.core.llms import LLM, ChatMessage

from lakegen.config.retrieval import FusionMethod
from lakegen.llm.prompts import PromptManager
from lakegen.llm.token_usage import (
    extract_total_tokens,
    get_llm_token_usage,
    reset_llm_token_usage,
)
from lakegen.pipeline.discovery.terms import banned_subset, keyword_terms, shrink_and_ban
from lakegen.retrieval import RetrievalConfig, RetrievalMode
from lakegen.retrieval.grep import GrepUsageError, parse_command
from lakegen.retrieval.grep.catalogue import load_catalogue
from lakegen.retrieval.intent import parse_retrieval_intent
from lakegen.retrieval.modes.grep import GrepCount, grep_counter
from lakegen.retrieval.modes.keyword import KeywordRetriever
from lakegen.retrieval.solr.client import SolrClient

logger = logging.getLogger(__name__)


def split_thinking_blocks(text: str) -> tuple[str, str]:
    """Separate content emitted in <think> blocks from the visible answer."""
    thinking_parts: list[str] = []

    def collect_closed(match: re.Match[str]) -> str:
        thinking_parts.append(match.group(1))
        return ""

    visible_text = re.sub(
        r"<(?:think|reasoning)>(.*?)</(?:think|reasoning)>",
        collect_closed,
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    open_match = re.search(
        r"<(?:think|reasoning)>(.*)$", visible_text, flags=re.IGNORECASE | re.DOTALL
    )
    if open_match:
        thinking_parts.append(open_match.group(1))
        visible_text = visible_text[: open_match.start()]

    visible_text = re.sub(r"</(?:think|reasoning)>", "", visible_text, flags=re.IGNORECASE)
    thinking_text = "\n".join(part.strip() for part in thinking_parts if part.strip())
    return visible_text.strip(), thinking_text.strip()


REPEAT_WINDOW = 200
"""The tail of the reasoning the loop guard looks for, in characters."""
REPEAT_THRESHOLD = 5
"""How many times the tail must occur in the reasoning for it to count as a loop."""
LOOP_WARNING = "\n\n⚠️ **[Phase 1] The model looped; retrieval intent is unresolved.**"


class _IntentStream:
    """The model's streamed answer: its visible text, its reasoning, its tokens, and the loop guard.

    The reasoning arrives as thinking deltas (when the backend supports the
    ``think`` option) and as tagged blocks in the text; both reach the
    placeholders as they stream. A reasoning that repeats its own tail is a
    loop: the stream stops, and the intent is left unresolved.
    """

    def __init__(
        self, stream_placeholder, reasoning_placeholder, cancel_check: Callable[[], None] | None
    ) -> None:
        self.stream_placeholder = stream_placeholder
        self.reasoning_placeholder = reasoning_placeholder
        self.cancel_check = cancel_check
        self.raw = ""
        self.structured_reasoning = ""
        self.tokens = 0
        self.loop_detected = False

    def _show(self) -> None:
        visible, tagged = split_thinking_blocks(self.raw)
        reasoning = "\n\n".join(
            part.strip() for part in (self.structured_reasoning, tagged) if part.strip()
        )
        if self.stream_placeholder is not None:
            self.stream_placeholder.markdown(visible or self.raw)
        if self.reasoning_placeholder is not None and reasoning:
            self.reasoning_placeholder.markdown(reasoning)

    def _looping(self) -> bool:
        """Whether the reasoning repeats its own tail; the placeholder says so when it does."""
        cleaned = self.structured_reasoning.strip()
        if (
            len(cleaned) <= REPEAT_WINDOW
            or cleaned.count(cleaned[-REPEAT_WINDOW:]) < REPEAT_THRESHOLD
        ):
            return False
        logger.warning("[phase1] Repetition loop detected in reasoning – breaking stream.")
        self.loop_detected = True
        if self.reasoning_placeholder is not None:
            self.reasoning_placeholder.markdown(
                self.structured_reasoning
                + "\n\n⚠️ **[Phase 1] Warning: A repetition loop was detected in the model reasoning. "
                "The stream was stopped to prevent it from hanging.**"
            )
        return True

    def consume(self, chunks, *, with_thinking: bool) -> None:
        """Print and show each chunk as it arrives, stopping at a reasoning loop.

        Args:
            chunks: The model's streamed chat chunks.
            with_thinking: Whether to read the chunks' thinking deltas.
        """
        for chunk in chunks:
            if self.cancel_check is not None:
                self.cancel_check()
            thinking = chunk.additional_kwargs.get("thinking_delta") if with_thinking else None
            if thinking:
                self.structured_reasoning += thinking
                print(thinking, end="", flush=True)
                if self._looping():
                    break
                self._show()
            delta = chunk.delta or ""
            if delta:
                self.raw += delta
                print(delta, end="", flush=True)
                self._show()
            self.tokens = max(
                self.tokens,
                extract_total_tokens(chunk.raw),
                extract_total_tokens(chunk.additional_kwargs),
            )

    def read(self, llm: LLM, messages: list[ChatMessage], *, stream_reasoning: bool) -> None:
        """Stream the answer, asking for the reasoning; a backend that refuses the option gets a plain request."""
        try:
            self.consume(
                llm.stream_chat(messages, **({"think": True} if stream_reasoning else {})),
                with_thinking=True,
            )
        except Exception:
            if self.raw or self.structured_reasoning or not stream_reasoning:
                raise
            logger.debug(
                "[phase1] the backend refused the think option; asking without it", exc_info=True
            )
            self.consume(llm.stream_chat(messages), with_thinking=False)

    def reasoning(self) -> str:
        """The thinking deltas, the tagged blocks and any ``<reasoning>`` the text holds, together."""
        _visible, tagged = split_thinking_blocks(self.raw)
        for block in re.findall(
            r"<reasoning>(.*?)</reasoning>", self.raw, re.IGNORECASE | re.DOTALL
        ):
            if block.strip():
                tagged += "\n" + block.strip()
        return "\n\n".join(
            part.strip() for part in (self.structured_reasoning, tagged) if part.strip()
        )

    def visible(self) -> str:
        """The answer without its reasoning blocks."""
        return split_thinking_blocks(self.raw)[0].strip()


def _token_count(
    stream: _IntentStream, token_counter, llm: LLM, system_prompt: str, user_prompt: str
) -> int:
    """The stream's usage, else the callback counter's, else the model's own, else an estimate."""
    tokens = stream.tokens
    if token_counter and tokens == 0:
        tokens = token_counter.prompt_llm_token_count + token_counter.completion_llm_token_count
    tokens = max(tokens, get_llm_token_usage(llm))
    if tokens == 0:
        # Fallback estimation if stream skipped token tracking completely
        tokens = int(
            (len(system_prompt.split()) + len(user_prompt.split()) + len(stream.raw.split())) * 1.3
        )
    return tokens


def _intent_terms(raw_content: str, value_search: bool) -> list[str]:
    """The search terms of a resolved intent; none for an unresolved or unparsable one."""
    try:
        intent = parse_retrieval_intent(raw_content)
    except ValueError:
        return []
    return intent.search_terms(value_search) if intent.status == "resolved" else []


GREP_COMMAND_MARKER = "GREP_COMMAND:"


def _grep_command(raw_content: str) -> list[str]:
    """The grep command of the writer's answer, as the round's one search term.

    The command is the text after ``GREP_COMMAND:``; an answer without the
    marker gives its first line that starts with ``grep``. Code fences, a
    shell prompt and backticks around it are dropped.

    Args:
        raw_content: The writer's answer.

    Returns:
        The command alone in a list, or an empty list when the answer has none.
    """
    lines = [line.strip().strip("`").strip() for line in raw_content.splitlines()]
    for position, line in enumerate(lines):
        if GREP_COMMAND_MARKER in line:
            marked = line.split(GREP_COMMAND_MARKER, 1)[1].strip().strip("`").strip()
            # The command may sit on the line after the marker, inside a fence.
            lines = [marked, *lines[position + 1 :]]
            break
    for line in lines:
        command = line.removeprefix("$").strip()
        if command.split(" ", 1)[0] in ("grep", "egrep", "fgrep", "rg"):
            return [command]
    return []


CATALOGUE_GREP_MARKER = "CATALOGUE_GREP:"
TABLES_GREP_MARKER = "TABLES_GREP:"
GREP_PROMPTS = {
    "tables": "grep_command",
    "catalogue": "grep_catalogue",
    "combined": "grep_combined",
    "two_step": "grep_two_step",
}


def _grep_two_commands(raw_content: str) -> list[str]:
    """The two commands of a ``grep_two_step`` answer: the catalogue's, then the tables'.

    Each is read after its marker as ``_grep_command`` reads one; the answer
    must hold both.

    Args:
        raw_content: The writer's answer.

    Returns:
        ``[catalogue command, tables command]``, or an empty list when either is missing.
    """
    found = []
    for marker in (CATALOGUE_GREP_MARKER, TABLES_GREP_MARKER):
        position = raw_content.find(marker)
        if position < 0:
            return []
        rest = raw_content[position + len(marker) :]
        following = [m for m in (CATALOGUE_GREP_MARKER, TABLES_GREP_MARKER) if m in rest]
        cut = min((rest.find(m) for m in following), default=len(rest))
        command = _grep_command(GREP_COMMAND_MARKER + rest[:cut])
        if not command:
            return []
        found.append(command[0])
    return found


def tried_terms(tried: Sequence[str], *, grep_command: bool = False) -> str:
    """The searches already tried, as the writer's prompt lists them.

    Keywords are joined with commas; a grep command holds commas and ``|``
    itself, so each command goes on its own line.

    Args:
        tried: The keywords, or the grep commands, already tried.
        grep_command: Whether they are grep commands.

    Returns:
        The list for the prompt; empty when nothing was tried.
    """
    if grep_command:
        return "\n".join(f"- {command}" for command in tried)
    return ", ".join(tried)


def write_keywords(
    query: str,
    llm: LLM,
    pm: PromptManager,
    hint: str = "",
    portal_name: str = "",
    stream_placeholder=None,
    reasoning_placeholder=None,
    stream_reasoning: bool = True,
    cancel_check: Callable[[], None] | None = None,
    avoid_keywords: list[str] | None = None,
    value_search: bool = False,
    verbatim_entities: bool = False,
    zero_result_sets: Sequence[Sequence[str]] = (),
    follow_ups: Sequence[tuple[str, str]] = (),
    grep_command: bool = False,
    grep_source: str = "tables",
) -> tuple[list[str], str, int, str]:
    """The keyword writer's turn: its search terms, its raw intent, its tokens and its reasoning.

    ``zero_result_sets`` are the word sets earlier rounds proved to match no
    table. ``follow_ups`` continue the round's conversation: each earlier
    answer of the writer, and what the search said about it.

    Args:
        query: The user's question.
        llm: The writer's LLM.
        pm: Prompt manager of the run.
        hint: The user's hint for this round.
        portal_name: Name of the open-data portal, shown as the catalogue.
        stream_placeholder: UI placeholder for the streamed answer, if any.
        reasoning_placeholder: UI placeholder for the streamed reasoning, if any.
        stream_reasoning: Whether to ask the backend for thinking deltas.
        cancel_check: Raises when the run is cancelled.
        avoid_keywords: Keywords the writer must not propose again.
        value_search: Whether retrieval searches cell values, so terms the rows store.
        verbatim_entities: Whether entities must be named as written.
        zero_result_sets: Word sets earlier rounds proved to match no table.
        follow_ups: Earlier answers of the writer, each with the search's feedback.
        grep_command: Whether the writer writes one grep command over the lake's
            files (the ``grep`` retrieval modes) instead of an intent.
        grep_source: What the grep mode searches (``RetrievalMode.grep_source``):
            it picks the prompt, and ``two_step`` reads two commands.

    Returns:
        The search terms (empty for an unresolved or unparsable intent), the
        raw intent, the tokens used and the reasoning. For a grep command the
        terms are the command alone (``two_step``: its two commands).
    """
    prompt_group = GREP_PROMPTS[grep_source] if grep_command else "retrieval_intent"
    system_prompt = pm.render(
        prompt_group,
        "system_prompt",
        # Cell-value retrieval needs terms the rows store, not dataset topics.
        value_search=value_search,
        # Content search scans for entities, so they must be named as written.
        verbatim_entities=verbatim_entities,
    )
    user_prompt = pm.render(
        prompt_group,
        "user_prompt",
        question=query,
        catalog=portal_name,
        schema="not supplied",
        avoid_keywords_str=tried_terms(avoid_keywords or [], grep_command=grep_command),
        hint=hint,
        zero_result_sets_str="; ".join(_word_set(words) for words in zero_result_sets),
    )
    messages = [
        ChatMessage(role="system", content=system_prompt),
        ChatMessage(role="user", content=user_prompt),
    ]
    for answer, feedback in follow_ups:
        messages.append(ChatMessage(role="assistant", content=answer))
        messages.append(ChatMessage(role="user", content=feedback))
    token_counter = next(
        (h for h in Settings.callback_manager.handlers if hasattr(h, "reset_counts")),
        None,
    )
    if token_counter:
        token_counter.reset_counts()
    reset_llm_token_usage(llm)
    print("[phase1 keyword stream] ", end="", flush=True)
    stream = _IntentStream(stream_placeholder, reasoning_placeholder, cancel_check)
    stream.read(llm, messages, stream_reasoning=stream_reasoning)
    print("", flush=True)
    tokens = _token_count(stream, token_counter, llm, system_prompt, user_prompt)
    reasoning = stream.reasoning()
    raw_content = stream.visible()
    if not grep_command:
        extracted = _intent_terms(raw_content, value_search)
    elif grep_source == "two_step":
        extracted = _grep_two_commands(raw_content)
    else:
        extracted = _grep_command(raw_content)
    if stream.loop_detected:
        reasoning += LOOP_WARNING
    return extracted, raw_content, tokens, reasoning


# --- the strict-AND search of the writer's keywords ----------------------------

MAX_REFUSALS = 3
"""Proposals refused for a banned word set, per round, before the round goes on without a match."""

EMPTY_FEEDBACK = (
    "Your keywords matched no table: no catalogue entry contains every word of {words}. "
    "Retrieval is a strict AND search, so a table matches only when its title, description, "
    "publisher or tags contain all of your words. {learned}"
    "A search containing any of these word sets is refused from now on: {bans}. "
    "Write a new RETRIEVAL_INTENT whose concepts drop or replace the failing words and keep "
    "the words that match tables. Searches left: {left}."
)
REFUSED_FEEDBACK = (
    "Refused before searching: {words} contains {blocked}, a word set no table matches. "
    "Write a new RETRIEVAL_INTENT whose concepts leave out that combination."
)


GREP_USAGE_FEEDBACK = (
    "The command was not run: {error}. Write one grep command over the files of the "
    "current directory, after `GREP_COMMAND: `, using only the supported options. Tries left: {left}."
)
GREP_EMPTY_FEEDBACK = {
    "tables": (
        "Your command found no table: none of its alternatives appears in any cell or column "
        "name of the {searched} tables of the catalog. A pattern matches inside one cell, so a "
        "phrase must be written exactly as one cell stores it. Write a new grep command whose "
        "alternatives are shorter, or other values the rows would store (another spelling, a "
        "code, the catalog's own language), or words of the column names. Tries left: {left}."
    ),
    "catalogue": (
        "Your command found no table: none of its alternatives appears in any of the {searched} "
        "catalogue entries. Write a new grep command whose alternatives are shorter, or other "
        "words a title or description would use (another spelling, the catalog's own "
        "language). Tries left: {left}."
    ),
    "combined": (
        "Your command found no table: none of its alternatives appears in the catalogue entry, "
        "a cell or a column name of any of the {searched} tables. Write a new grep command "
        "whose alternatives are shorter, or other words a title would use or values the rows "
        "would store (another spelling, a code, the catalog's own language). Tries left: {left}."
    ),
    "two_step": (
        "Your CATALOGUE_GREP command found no table: none of its alternatives appears in any of "
        "the {searched} catalogue entries. Write both commands again, the CATALOGUE_GREP one "
        "with shorter alternatives or other words a title or description would use (another "
        "spelling, the catalog's own language). Tries left: {left}."
    ),
}
GREP_USAGE_FEEDBACK_TWO_STEP = (
    "The commands were not run: {error}. Write `CATALOGUE_GREP: ` followed by one grep command "
    "over the catalogue, then `TABLES_GREP: ` followed by one grep command over the tables' "
    "files, using only the supported options. Tries left: {left}."
)


@dataclass
class GrepCommandCheck:
    """The grep commands of one round, each read and counted before it may reach retrieval.

    Commands the engine cannot run (none at all, a pipe, an option or a regex
    it does not have, ``two_step`` without both commands) go back to the
    writer with the reason. Ones that run are counted over what the mode
    searches first (``grep_counter``: the files, the catalogue, both, or the
    catalogue command's entries); when no table holds any of the
    alternatives they go back to the writer too, as an empty keyword search
    does. ``tries`` proposals may be made; past that the round goes on with
    the last one (``exhausted``) and retrieval finds no table. A count that
    fails for another reason lets the commands through unchecked.

    Attributes:
        tries: How many proposals may be made.
        count: Counts what the round's commands find (``grep_counter``); None
            checks their syntax only.
        source: What the mode searches (``RetrievalMode.grep_source``).
        log: One entry per proposal: the commands and whether they matched
            (with the tables and each term's count), were empty, were
            refused or could not be counted.
        exhausted: Whether the round goes on with commands that cannot run
            or find nothing.
    """

    tries: int
    count: Callable[[Sequence[str]], GrepCount] | None = None
    source: str = "tables"
    log: list[dict[str, Any]] = field(default_factory=list)
    exhausted: bool = False

    def _syntax(self, keywords: Sequence[str]) -> None:
        """Raise ``GrepUsageError`` unless the round holds the commands the mode needs, each parsed."""
        needed = 2 if self.source == "two_step" else 1
        if len(keywords) < needed:
            raise GrepUsageError(
                "the answer must hold both a CATALOGUE_GREP and a TABLES_GREP command"
                if needed == 2
                else "the answer holds no grep command"
            )
        for command in keywords[:needed]:
            parse_command(command)

    def review(self, keywords: Sequence[str]) -> str | None:
        """What the writer is told before its commands may reach retrieval; None when they may.

        Args:
            keywords: The round's search terms: the command (``two_step``: both),
                or nothing when the answer held none.

        Returns:
            The feedback for the writer, or None when the commands may run.
        """
        counted: GrepCount | None = None
        error = ""
        try:
            self._syntax(keywords)
            if self.count is None:
                self.log.append({"keywords": list(keywords), "outcome": "matched"})
                return None
            counted = self.count(keywords)
        except GrepUsageError as refused:
            error = str(refused)
        except Exception as exc:
            logger.warning(
                "[phase1] grep count failed, searching as written: %s: %s",
                type(exc).__name__,
                exc,
            )
            self.log.append({"keywords": list(keywords), "outcome": "unchecked"})
            return None
        if counted is not None:
            entry = {
                "keywords": list(keywords),
                "tables": counted.tables,
                "searched": counted.searched,
                "terms": [list(term) for term in counted.terms],
            }
            if counted.tables:
                self.log.append({**entry, "outcome": "matched"})
                return None
            self.log.append({**entry, "outcome": "empty"})
        else:
            self.log.append({"keywords": list(keywords), "outcome": "refused", "error": error})
        left = self.tries - len(self.log)
        if left <= 0:
            self.exhausted = True
            return None
        if counted is not None:
            return GREP_EMPTY_FEEDBACK[self.source].format(searched=counted.searched, left=left)
        if self.source == "two_step":
            return GREP_USAGE_FEEDBACK_TWO_STEP.format(error=error, left=left)
        return GREP_USAGE_FEEDBACK.format(error=error, left=left)


def _word_set(words) -> str:
    return "{" + ", ".join(sorted(words)) + "}"


def strict_and_count(
    solr: SolrClient, config: RetrievalConfig
) -> Callable[[Sequence[str]], int] | None:
    """How many tables a strict-AND search of the keywords matches, where the mode searches them so; else None.

    Keyword mode searches the keywords alone, hybrid mode on its lexical
    side, both by the same Solr query this count runs. An OR fallback, or a
    weighted hybrid that gives the lexical side no weight, never comes back
    empty for want of a word, so there is nothing to count.

    Args:
        solr: Client of the lake's Solr core.
        config: Retrieval settings of the run.

    Returns:
        A function counting the tables that match every keyword, or None.
    """
    if (
        config.mode not in (RetrievalMode.KEYWORD, RetrievalMode.HYBRID)
        or config.keyword_or_fallback
    ):
        return None
    if (
        config.mode is RetrievalMode.HYBRID
        and config.fusion_method is FusionMethod.WEIGHTED
        and config.alpha == 0.0
    ):
        return None
    return KeywordRetriever(solr, query_fields=config.lexical_query_fields).count


def grep_command_count(
    config: RetrievalConfig, table_dir: str | Path | None, solr: SolrClient | None = None
) -> Callable[[Sequence[str]], GrepCount] | None:
    """How a round's grep commands are counted for ``GrepCommandCheck``; None when they cannot be.

    Args:
        config: Retrieval settings of the run.
        table_dir: The lake's directory of Parquet files.
        solr: The lake's Solr client, for the modes that read the catalogue.

    Returns:
        The counting function, or None (not a grep mode, no table directory,
        or no Solr client for a catalogue mode).
    """
    source = config.mode.grep_source
    if source is None or not table_dir:
        return None
    if source == "tables":
        return grep_counter(config, table_dir)
    if solr is None:
        return None
    return grep_counter(config, table_dir, load_catalogue(solr, table_dir))


@dataclass
class KeywordSearch:
    """The strict-AND searches of one keyword round: each proposal refused, counted or banned.

    Every proposal of the writer is checked here before retrieval runs. One
    that contains a word set known to match no table is refused unsearched;
    one whose count is zero is banned as its smallest failing word sets, and
    the writer is told what was learned. ``searches`` proposals may be
    counted and ``MAX_REFUSALS`` refused; past either the round goes on with
    the last proposal (``exhausted``), whose keywords match nothing: hybrid
    retrieval answers from its semantic side, keyword retrieval finds no table.

    Attributes:
        count: Counts the tables a strict-AND search of the keywords matches.
        bans: The run's zero-result word sets; the new ones are added in place.
        searches: How many proposals may be counted.
        log: One entry per proposal: its keywords and whether it matched, was
            empty, was refused or could not be checked.
        exhausted: Whether the round goes on with keywords that match nothing.
    """

    count: Callable[[Sequence[str]], int]
    bans: list[frozenset[str]]
    searches: int
    log: list[dict[str, Any]] = field(default_factory=list)
    exhausted: bool = False

    def _counted(self) -> int:
        return sum(entry["outcome"] in ("matched", "empty") for entry in self.log)

    def review(self, keywords: Sequence[str]) -> str | None:
        """What the writer is told before ``keywords`` may reach retrieval; None when they may.

        A count that fails (Solr unreachable) lets the keywords through:
        retrieval runs as it did before the check, and reports its own error.

        Args:
            keywords: The writer's proposal.

        Returns:
            The feedback for the writer, or None when the keywords may be searched.
        """
        if not keywords:
            return None
        words = _word_set(keyword_terms(keywords))
        blocked = banned_subset(self.bans, keywords)
        if blocked is not None:
            self.log.append(
                {"keywords": list(keywords), "outcome": "refused", "banned": sorted(blocked)}
            )
            if sum(entry["outcome"] == "refused" for entry in self.log) > MAX_REFUSALS:
                self.exhausted = True
                return None
            return REFUSED_FEEDBACK.format(words=words, blocked=_word_set(blocked))
        try:
            matched = self.count(keywords)
        except Exception as exc:
            logger.warning(
                "[phase1] keyword count failed, searching as written: %s: %s",
                type(exc).__name__,
                exc,
            )
            self.log.append({"keywords": list(keywords), "outcome": "unchecked"})
            return None
        if matched:
            self.log.append({"keywords": list(keywords), "outcome": "matched", "tables": matched})
            return None
        learned = shrink_and_ban(self.bans, keywords, self.count)
        self.log.append({"keywords": list(keywords), "outcome": "empty", "learned": learned or ""})
        left = self.searches - self._counted()
        if left <= 0:
            self.exhausted = True
            return None
        return EMPTY_FEEDBACK.format(
            words=words,
            learned=f"{learned} " if learned else "",
            bans="; ".join(_word_set(ban) for ban in self.bans),
            left=left,
        )
