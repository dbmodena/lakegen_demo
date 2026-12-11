"""Run a grep command over a lake of Parquet files and print what grep would.

The lake is read as a directory of text files, one per table and named as on
disk: a row is a line and the column names are line 1. ``LakeGrep.run`` cuts
the selected files into row-group ranges, greps them in the cell-scan worker
processes and puts the pieces back in file order; ``GrepResult.output``
formats them the way the command asked (``-c``, ``-l``, ``-L``, ``-o``,
``-n``, ``-H``/``-h``, ``-m``, ``-q``).

Nothing is kept between runs but the files' row-group layout, read from the
footers once per process.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from lakegen.retrieval.grep.command import GrepCommand, GrepUsageError
from lakegen.retrieval.grep.scan import HEADER_LINE
from lakegen.retrieval.pneuma import cell_scan

logger = logging.getLogger(__name__)

_SCAN = "lakegen.retrieval.grep.scan"
_RANGE_BYTES = (
    32 * 1024 * 1024
)  # text per task: small enough to spread one big file over the workers
DEFAULT_OUTPUT_LINES = 200

# The row-group layout of each lake directory, read from the footers once per process: a run
# builds a new LakeGrep for every search. Keyed by the directory and its modification time, so
# a file added or removed is planned again.
_LAYOUTS: dict[tuple[str, int], dict[str, list[tuple[int, int, int]]]] = {}
_LAYOUTS_LOCK = threading.Lock()


@dataclass
class FileMatch:
    """What the command selected in one file.

    Attributes:
        name: The file name.
        lines: How many lines were selected; a lower bound when ``complete`` is False.
        columns: Matching cells per column, whatever ``-v`` says.
        terms: Matching cells per term of the command (``GrepCommand.terms``),
            column names included, whatever ``-v`` says.
        printed: The first selected lines: ``(line number, [(column, text)])``.
        complete: False when the file was not read to its end (``-l``, ``-q``, ``-m``).
    """

    name: str
    lines: int = 0
    columns: dict[str, int] = field(default_factory=dict)
    terms: list[int] = field(default_factory=list)
    printed: list[tuple[int, list[tuple[str, str]]]] = field(default_factory=list)
    complete: bool = True


@dataclass
class GrepResult:
    """The outcome of one command over the lake.

    Attributes:
        command: The command that ran.
        files: The files searched, in name order.
        missing: The file operands that named no file.
        seconds: How long the search took.
        output_lines: The most lines ``output`` prints.
    """

    command: GrepCommand
    files: list[FileMatch]
    missing: list[str] = field(default_factory=list)
    seconds: float = 0.0
    output_lines: int = DEFAULT_OUTPUT_LINES

    @property
    def exit_status(self) -> int:
        """The exit status grep would give: 0 when a line was selected, 1 when none was, 2 on an error."""
        if any(match.lines for match in self.files):
            return 0
        return 2 if self.missing else 1

    def _lines(self) -> list[str]:
        command = self.command
        named = command.with_filename
        if named is None:
            named = len(self.files) > 1
        out = [f"grep: {operand}: No such file or directory" for operand in self.missing]
        if command.quiet:
            return out
        for match in self.files:
            prefix = f"{match.name}:" if named else ""
            if command.files_with_matches or command.files_without_match:
                if bool(match.lines) != command.files_without_match:
                    out.append(match.name)
            elif command.count:
                out.append(f"{prefix}{match.lines}")
            else:
                for number, cells in match.printed:
                    numbered = f"{prefix}{number}:" if command.line_number else prefix
                    out.extend(numbered + text for text in _printed(number, cells, command))
        return out

    def output(self) -> str:
        """What grep would print, cut to ``output_lines`` lines with a closing note.

        Returns:
            The lines, one per line of text.
        """
        lines = self._lines()
        shown = sum(len(match.printed) for match in self.files)
        selected = sum(match.lines for match in self.files)
        printing = not (
            self.command.count
            or self.command.files_with_matches
            or self.command.files_without_match
            or self.command.quiet
        )
        note = ""
        if len(lines) > self.output_lines:
            note = f"[{len(lines) - self.output_lines} more output lines not shown]"
            lines = lines[: self.output_lines]
        elif printing and self.command.max_count is None and selected > shown:
            note = f"[{selected - shown} more selected lines not shown]"
        return "\n".join([*lines, note] if note else lines)


def _printed(number: int, cells: list[tuple[str, str]], command: GrepCommand) -> list[str]:
    """The text of one selected line: its matching cells, or one matched part per line."""
    flat = [(column, text.replace("\n", "\\n")) for column, text in cells]
    if command.only_matching:
        return [text for _, text in flat]
    if number == HEADER_LINE:
        return [",".join(text for _, text in flat)]
    return [", ".join(f"{column}={text}" for column, text in flat)]


class LakeGrep:
    """grep over the Parquet files of one lake.

    Args:
        table_dir: The directory holding the lake's ``.parquet`` files.
        workers: How many worker processes search at once.
        output_lines: The most lines a result prints.
        prefilter: Whether column chunks are dropped on their raw pages before
            decoding; off, every chunk is decoded (the reference the tests compare with).

    Attributes:
        table_dir: The directory holding the lake's ``.parquet`` files.
        workers: How many worker processes search at once.
        output_lines: The most lines a result prints.
        prefilter: Whether column chunks are dropped on their raw pages before decoding.
    """

    def __init__(
        self,
        table_dir: str | Path,
        *,
        workers: int,
        output_lines: int = DEFAULT_OUTPUT_LINES,
        prefilter: bool = True,
    ) -> None:
        self.table_dir = Path(table_dir)
        self.workers = max(1, workers)
        self.output_lines = output_lines
        self.prefilter = prefilter
        self._ranges: dict[str, list[tuple[int, int, int]]] | None = None

    def _layout(self) -> dict[str, list[tuple[int, int, int]]]:
        """The row-group ranges of every readable file, read from the footers once per process."""
        if self._ranges is None:
            key = (str(self.table_dir.resolve()), self.table_dir.stat().st_mtime_ns)
            with _LAYOUTS_LOCK:
                self._ranges = _LAYOUTS.get(key)
            if self._ranges is not None:
                return self._ranges
            names = sorted(path.name for path in self.table_dir.glob("*.parquet"))
            planned = cell_scan.run(
                f"{_SCAN}:plan",
                [(str(self.table_dir / name), _RANGE_BYTES) for name in names],
                workers=self.workers,
            )
            unreadable = [name for name, ranges in zip(names, planned, strict=True) if not ranges]
            if unreadable:
                logger.warning(
                    "[grep] %d file(s) cannot be read and are not searched", len(unreadable)
                )
            self._ranges = {
                name: ranges for name, ranges in zip(names, planned, strict=True) if ranges
            }
            with _LAYOUTS_LOCK:
                _LAYOUTS[key] = self._ranges
        return self._ranges

    def run(self, command: GrepCommand) -> GrepResult:
        """Search the lake as ``command`` says.

        Args:
            command: The parsed grep command.

        Returns:
            The files searched with what was selected in each.

        Raises:
            GrepUsageError: When the engine rejects the command's regex.
        """
        started = time.monotonic()
        layout = self._layout()
        names, missing = command.select(list(layout))
        listing = command.files_with_matches or command.files_without_match or command.quiet
        printing = not (listing or command.count)
        budget = min(command.max_count or self.output_lines, self.output_lines) if printing else 0
        stop_after = 1 if listing else command.max_count
        tasks = [
            (
                str(self.table_dir / name),
                command.regex,
                command.terms,
                first,
                last,
                command.invert,
                command.only_matching,
                budget,
                stop_after,
                self.prefilter,
                size,
            )
            for name in names
            for first, last, size in layout[name]
        ]
        # Largest ranges first, so the long ones do not all end up at the tail.
        order = sorted(range(len(tasks)), key=lambda index: -tasks[index][-1])
        pieces = cell_scan.run(
            f"{_SCAN}:grep_rows", [tasks[index][:-1] for index in order], workers=self.workers
        ) or [{"error": cell_scan.run(f"{_SCAN}:check_regex", [(command.regex,)], workers=1)[0]}]
        complaint = next((piece["error"] for piece in pieces if piece and piece.get("error")), None)
        if complaint:
            raise GrepUsageError(f"invalid pattern: {complaint}")
        by_task = dict(zip(order, pieces, strict=False))
        files = {name: FileMatch(name, terms=[0] * len(command.terms)) for name in names}
        for index, task in enumerate(tasks):
            piece = by_task[index]
            match = files[Path(task[0]).name]
            if piece is None:  # the range crashed its worker twice
                logger.warning("[grep] a range of %s could not be searched", match.name)
                match.complete = False
                continue
            match.lines += piece["lines"]
            match.printed.extend(piece["printed"])
            match.complete = match.complete and piece["complete"]
            match.terms = [had + new for had, new in zip(match.terms, piece["terms"], strict=True)]
            for column, cells in piece["columns"].items():
                match.columns[column] = match.columns.get(column, 0) + cells
        for match in files.values():
            if command.max_count is not None:
                match.lines = min(match.lines, command.max_count)
            del match.printed[budget:]
        return GrepResult(
            command,
            list(files.values()),
            missing,
            seconds=time.monotonic() - started,
            output_lines=self.output_lines,
        )
