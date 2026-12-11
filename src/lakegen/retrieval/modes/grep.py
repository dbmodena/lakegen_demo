"""grep retrieval: the agent's grep command, run over the lake's files, ranks the tables."""

from __future__ import annotations

import logging
import math
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from lakegen.config.retrieval import RetrievalConfig, RetrievalMode
from lakegen.datastructures.retrieval import RetrievalHit
from lakegen.retrieval.grep import (
    GrepCommand,
    GrepResult,
    GrepUsageError,
    LakeGrep,
    parse_command,
)
from lakegen.retrieval.grep.catalogue import LakeCatalogue
from lakegen.retrieval.grep.scan import check_regex
from lakegen.retrieval.pneuma.resolver import DocumentResolver
from lakegen.retrieval.registry import Branches, RetrievalRequest, RetrievalResult, register

logger = logging.getLogger(__name__)

_EVIDENCE_COLUMNS = 5

# The last counted commands of the process, by lake directory and counting command: the writer's
# check counts a command (``grep_counter``) just before retrieval runs it, and a run builds a
# new retriever for every search, so the search reads the kept count instead of scanning again.
_COUNT_CACHE_SIZE = 16
_COUNTS: OrderedDict[tuple[str, GrepCommand], GrepResult] = OrderedDict()
_COUNTS_LOCK = threading.Lock()


def _counted(lake: LakeGrep, command: GrepCommand) -> GrepResult:
    """``command`` run as ``grep -c`` over the lake: every file with what each term matched in it.

    Whatever the command asks for (``-l``, ``-m``, ``-q``, even ``-v``), the
    count reads every line of every file it names, as the ranking does; the
    result is kept for the process's last ``_COUNT_CACHE_SIZE`` commands.

    Args:
        lake: The grep engine over the lake's files.
        command: The parsed command.

    Returns:
        The files searched with their counts.

    Raises:
        GrepUsageError: When the engine rejects the command's regex.
    """
    counting = replace(
        command,
        count=True,
        files_with_matches=False,
        files_without_match=False,
        quiet=False,
        max_count=None,
        invert=False,
    )
    key = (str(lake.table_dir.resolve()), counting)
    with _COUNTS_LOCK:
        if key in _COUNTS:
            _COUNTS.move_to_end(key)
            return _COUNTS[key]
    result = lake.run(counting)
    with _COUNTS_LOCK:
        _COUNTS[key] = result
        _COUNTS.move_to_end(key)
        while len(_COUNTS) > _COUNT_CACHE_SIZE:
            _COUNTS.popitem(last=False)
    return result


@dataclass(frozen=True)
class GrepCount:
    """What a grep command finds in a lake, before any ranking.

    Attributes:
        searched: How many files were searched.
        tables: How many of them hold at least one of the command's terms.
        terms: Each term of the command (as the engine's regex) with the
            number of files holding it.
    """

    searched: int
    tables: int
    terms: tuple[tuple[str, int], ...]


def _idf(universe: int, holding: Sequence[int]) -> list[float]:
    """Each term's weight: ``ln(1 + files searched / files holding it)``, 0 when none holds it."""
    return [math.log(1 + universe / files) if files else 0.0 for files in holding]


def _catalogue_flags(catalogue: LakeCatalogue, command: GrepCommand) -> dict[str, list[bool]]:
    """Which of the command's terms each file's catalogue line holds, by file name.

    Args:
        catalogue: The lake's catalogue.
        command: The parsed command.

    Returns:
        For each file name, whether its line holds each term.

    Raises:
        GrepUsageError: When the engine rejects one of the terms.
    """
    for term in command.terms:
        complaint = check_regex(term)
        if complaint:
            raise GrepUsageError(f"invalid pattern: {complaint}")
    return dict(zip(catalogue.names, catalogue.matches(command.terms), strict=True))


def _commands(texts: Sequence[str], source: str) -> list[GrepCommand]:
    """The round's commands, parsed: one, or for ``two_step`` the catalogue's then the tables'.

    Args:
        texts: The commands as the agent wrote them.
        source: What the mode searches (``RetrievalMode.grep_source``).

    Returns:
        The parsed commands.

    Raises:
        GrepUsageError: When a command is missing or is not one the engine runs.
    """
    if source == "two_step":
        if len(texts) < 2 or not all(str(text).strip() for text in texts[:2]):
            raise GrepUsageError(
                "the answer must hold both a CATALOGUE_GREP and a TABLES_GREP command"
            )
        catalogue, tables = parse_command(texts[0]), parse_command(texts[1])
        complaint = check_regex(tables.regex)
        if complaint:
            raise GrepUsageError(f"invalid pattern in the TABLES_GREP command: {complaint}")
        return [catalogue, tables]
    if not texts or not str(texts[0]).strip():
        raise GrepUsageError("the answer holds no grep command")
    return [parse_command(texts[0])]


def grep_counter(
    config: RetrievalConfig, table_dir: str | Path, catalogue: LakeCatalogue | None = None
) -> Callable[[Sequence[str]], GrepCount]:
    """A function counting what the round's commands find in the lake, for the writer's check.

    What is counted is what the mode searches first: the files (``grep``),
    the catalogue lines (``grep_catalogue``), both (``grep_combined``), or
    the catalogue command's lines (``grep_two_step``, whose tables command
    only ranks what that one found). A files count is the one retrieval ranks
    on, kept so that the search of an accepted command does not scan again.

    Args:
        config: The retrieval configuration: its mode, and ``scan_workers``.
        table_dir: The lake's directory of Parquet files.
        catalogue: The lake's catalogue, for the modes that read it.

    Returns:
        The counting function, given the round's commands; it raises
        ``GrepUsageError`` for commands the engine does not run.
    """
    source = config.mode.grep_source or "tables"
    lake = LakeGrep(table_dir, workers=config.scan_workers)

    def count(texts: Sequence[str]) -> GrepCount:
        commands = _commands(texts, source)
        command = commands[0]
        if source in ("catalogue", "two_step"):
            flags = _catalogue_flags(_need(catalogue), command)
            return GrepCount(
                searched=len(flags),
                tables=sum(1 for found in flags.values() if any(found)),
                terms=tuple(
                    (term, sum(1 for found in flags.values() if found[i]))
                    for i, term in enumerate(command.terms)
                ),
            )
        result = _counted(lake, command)
        present = {match.name: [cells > 0 for cells in match.terms] for match in result.files}
        if source == "combined":
            flags = _catalogue_flags(_need(catalogue), command)
            for name, found in present.items():
                listed = flags.get(name)
                if listed:
                    present[name] = [a or b for a, b in zip(found, listed, strict=True)]
        return GrepCount(
            searched=len(present),
            tables=sum(1 for found in present.values() if any(found)),
            terms=tuple(
                (term, sum(1 for found in present.values() if found[i]))
                for i, term in enumerate(command.terms)
            ),
        )

    return count


def _need(catalogue: LakeCatalogue | None) -> LakeCatalogue:
    if catalogue is None:
        raise ValueError("this grep mode searches the catalogue, and none was given")
    return catalogue


@dataclass
class _Ranked:
    """One table of a ranking: its file, score, sort key and what was found in it."""

    name: str
    score: float
    key: tuple
    evidence: dict


class GrepRetriever:
    """Rank the lake's tables by what the agent's grep command finds in each.

    Whatever the command prints (``-l``, ``-m``, matching lines), the ranking
    counts: the command runs as ``grep -c``. A command is an alternation of
    terms (``-E "a|b"``, several ``-e``), and a table that holds more of them,
    and rarer ones, ranks first: its score is the sum over the terms it matches
    of ``ln(1 + tables searched / tables matching the term)``, the weight of a
    word in BM25 without its frequency part. Counting lines alone would rank
    the largest table that repeats one common word above the one table
    holding every term.

    What a table's terms are matched in depends on the mode (``grep_source``):
    - ``tables``: its file's cells and column names; ties go to more selected
      lines, then to the file name;
    - ``catalogue``: its catalogue line (``catalogue``), ties to the file name;
    - ``combined``: both, the catalogue line as one more line of the file;
    - ``two_step``: the first command picks the tables whose catalogue line it
      matches; they rank by their catalogue score plus their files' score for
      the second (a screen of 687 OrQA questions found the sum best: putting
      the file matches first lost the portals' tables); when fewer than ``top_k`` are
      picked, the second command's ranking over the whole lake fills the rest.

    A table's evidence (the command, its counts, the terms and columns it
    matched, the catalogue terms) is kept on the hit's document under
    ``grep_evidence``.

    Args:
        config: The retrieval configuration: its mode, and ``scan_workers``.
        table_dir: The lake's directory of Parquet files.
        resolver: Maps a file's stem to its catalogue document.
        catalogue: The lake's catalogue, for the modes that read it.

    Attributes:
        lake: The grep engine over the lake's files.
        resolver: Maps a file's stem to its catalogue document.
        source: What the mode searches (``RetrievalMode.grep_source``).
        catalogue: The lake's catalogue, or None.
    """

    def __init__(
        self,
        config: RetrievalConfig,
        table_dir: str | Path,
        resolver: DocumentResolver,
        *,
        catalogue: LakeCatalogue | None = None,
    ) -> None:
        self.lake = LakeGrep(table_dir, workers=config.scan_workers)
        self.resolver = resolver
        self.source = config.mode.grep_source or "tables"
        self.catalogue = catalogue
        if self.source != "tables":
            _need(catalogue)

    def _tables(self, command: GrepCommand, files: Sequence[str] | None = None) -> list[_Ranked]:
        """The tables whose files hold a term, ranked; over ``files`` only when given."""
        if files is not None:
            command = replace(command, files=tuple(files))
        result = _counted(self.lake, command)
        weights = _idf(
            len(result.files),
            [sum(1 for m in result.files if m.terms[i]) for i in range(len(command.terms))],
        )
        ranked = []
        for match in result.files:
            if not any(match.terms):
                continue
            score = sum(w for w, cells in zip(weights, match.terms, strict=True) if cells)
            top_columns = sorted(match.columns.items(), key=lambda item: -item[1])
            ranked.append(
                _Ranked(
                    match.name,
                    score,
                    (-score, -match.lines, match.name),
                    {
                        "command": command.text,
                        "lines": match.lines,
                        "terms": {
                            t: c for t, c in zip(command.terms, match.terms, strict=True) if c
                        },
                        "columns": dict(top_columns[:_EVIDENCE_COLUMNS]),
                    },
                )
            )
        return sorted(ranked, key=lambda r: r.key)

    def _catalogue_ranked(self, command: GrepCommand) -> list[_Ranked]:
        """The tables whose catalogue line holds a term, ranked."""
        flags = _catalogue_flags(_need(self.catalogue), command)
        weights = _idf(
            len(flags),
            [sum(1 for found in flags.values() if found[i]) for i in range(len(command.terms))],
        )
        ranked = []
        for name, found in flags.items():
            if not any(found):
                continue
            score = sum(w for w, hit in zip(weights, found, strict=True) if hit)
            terms = [t for t, hit in zip(command.terms, found, strict=True) if hit]
            ranked.append(
                _Ranked(
                    name, score, (-score, name), {"command": command.text, "catalogue_terms": terms}
                )
            )
        return sorted(ranked, key=lambda r: r.key)

    def _combined(self, command: GrepCommand) -> list[_Ranked]:
        """Files and catalogue lines as one text per table, ranked."""
        result = _counted(self.lake, command)
        flags = _catalogue_flags(_need(self.catalogue), command)
        present = {}
        for match in result.files:
            listed = flags.get(match.name) or [False] * len(command.terms)
            present[match.name] = (
                [bool(c) or hit for c, hit in zip(match.terms, listed, strict=True)],
                match,
                listed,
            )
        weights = _idf(
            len(present),
            [
                sum(1 for found, _m, _l in present.values() if found[i])
                for i in range(len(command.terms))
            ],
        )
        ranked = []
        for name, (found, match, listed) in present.items():
            if not any(found):
                continue
            score = sum(w for w, hit in zip(weights, found, strict=True) if hit)
            ranked.append(
                _Ranked(
                    name,
                    score,
                    (-score, -(match.lines + any(listed)), name),
                    {
                        "command": command.text,
                        "lines": match.lines,
                        "terms": {
                            t: c for t, c in zip(command.terms, match.terms, strict=True) if c
                        },
                        "catalogue_terms": [
                            t for t, hit in zip(command.terms, listed, strict=True) if hit
                        ],
                    },
                )
            )
        return sorted(ranked, key=lambda r: r.key)

    def _two_step(self, catalogue: GrepCommand, tables: GrepCommand, top_k: int) -> list[_Ranked]:
        """The catalogue command's tables ranked by the tables command; the lake fills the rest."""
        picked = {r.name: r for r in self._catalogue_ranked(catalogue)}
        ranked: list[_Ranked] = []
        if picked:
            found = {r.name: r for r in self._tables(tables, files=sorted(picked))}
            for name, chosen in picked.items():
                inside = found.get(name)
                evidence = {
                    "commands": [catalogue.text, tables.text],
                    "step": "catalogue",
                    "catalogue_terms": chosen.evidence["catalogue_terms"],
                    **(
                        {k: inside.evidence[k] for k in ("lines", "terms", "columns")}
                        if inside
                        else {}
                    ),
                }
                content = inside.score if inside else 0.0
                ranked.append(
                    _Ranked(
                        name,
                        content + chosen.score,
                        (
                            -(content + chosen.score),
                            -chosen.score,
                            -(inside.evidence["lines"] if inside else 0),
                            name,
                        ),
                        evidence,
                    )
                )
            ranked.sort(key=lambda r: r.key)
        if len(ranked) < top_k:
            for fill in self._tables(tables):
                if fill.name in picked:
                    continue
                fill.evidence = {
                    "commands": [catalogue.text, tables.text],
                    "step": "lake",
                    **fill.evidence,
                }
                ranked.append(fill)
                if len(ranked) >= top_k:
                    break
        return ranked

    def retrieve(self, commands: str | Sequence[str], *, top_k: int) -> list[RetrievalHit]:
        """The ``top_k`` tables the round's commands rank first.

        Args:
            commands: The grep command, or the round's commands (``two_step``:
                the catalogue's, then the tables'), as the agent wrote them.
            top_k: How many tables to return.

        Returns:
            The hits, best first; none when a command is not one the engine
            runs (the reason is logged) or nothing is found.
        """
        texts = [commands] if isinstance(commands, str) else list(commands)
        try:
            parsed = _commands(texts, self.source)
            if self.source == "two_step":
                ranked = self._two_step(parsed[0], parsed[1], top_k)
            elif self.source == "catalogue":
                ranked = self._catalogue_ranked(parsed[0])
            elif self.source == "combined":
                ranked = self._combined(parsed[0])
            else:
                ranked = self._tables(parsed[0])
        except GrepUsageError as error:
            logger.warning("[grep] %r was not run: %s", texts, error)
            return []
        hits = []
        for rank, item in enumerate(ranked[:top_k], 1):
            stem = Path(item.name).stem
            document = dict(self.resolver(stem) or {"resource_id": stem, "title": stem})
            document["grep_evidence"] = {"source": self.source, "file": item.name, **item.evidence}
            hits.append(
                RetrievalHit(
                    document=document,
                    score=item.score,
                    rank=rank,
                    lexical_score=item.score,
                    lexical_rank=rank,
                )
            )
        return hits


@register(
    RetrievalMode.GREP,
    RetrievalMode.GREP_CATALOGUE,
    RetrievalMode.GREP_COMBINED,
    RetrievalMode.GREP_TWO_STEP,
)
class GrepMode:
    """The agent's grep command over the lake's files, its catalogue, or both."""

    def __init__(self, branches: Branches) -> None:
        self.grep: GrepRetriever = branches.extras["grep"]

    def retrieve(self, request: RetrievalRequest) -> RetrievalResult:
        """The ranking of the request's commands: its keywords."""
        if not request.keywords:
            return RetrievalResult([])
        return RetrievalResult(self.grep.retrieve(list(request.keywords), top_k=request.top_k))
