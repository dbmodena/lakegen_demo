"""Grep one Parquet file as text: a row is a line, the column names are line 1.

Run in the cell-scan worker processes (``cell_scan.run``), never in the
application: polars matches the regex here.

A pattern is tested against each cell on its own, so ``^`` and ``$`` anchor a
cell and no match spans two cells. Text and integer cells are searched, an
integer as its decimal digits; floats, booleans, dates and nested values have
no single text form and are not. A line is selected when one of its cells
matches (or, inverted, when none does). Two stages keep this from being a
cell scan:

1. ``pages.chunk_may_match`` drops the column chunks whose raw pages lack
   the regex's required literals;
2. the surviving chunks are decoded as dictionary arrays where the file
   stores them so, and the regex runs once per distinct value.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from lakegen.retrieval.grep.literals import required_literals
from lakegen.retrieval.grep.pages import chunk_may_match

logger = logging.getLogger(__name__)

HEADER_LINE = 1
"""The line number of the column names; the first row is line 2."""

_DICTIONARY_ENCODINGS = {"RLE_DICTIONARY", "PLAIN_DICTIONARY"}
_CONTEXT = 80  # characters kept on each side of a match in a printed cell


_INTEGER_BYTES = frozenset(b"0123456789-")


def _is_text(kind: pa.DataType) -> bool:
    return (
        pa.types.is_string(kind) or pa.types.is_large_string(kind) or pa.types.is_string_view(kind)
    )


def _fits_integers(literals: Any) -> bool:
    """Whether an integer's digits could hold the required literals of some alternative."""
    return literals is None or any(
        all(_INTEGER_BYTES.issuperset(literal) for literal in alternative)
        for alternative in literals[0]
    )


@lru_cache(maxsize=2)
def _open(
    path: str,
) -> tuple[pq.ParquetFile, pq.ParquetFile | None, dict[str, int], dict[str, int]]:
    """The file opened plainly and with its text columns as dictionaries; its text and integer columns."""
    plain = pq.ParquetFile(path)
    metadata = plain.metadata
    position = {metadata.schema.column(i).path: i for i in range(metadata.num_columns)}
    text, integers = {}, {}
    for item in plain.schema_arrow:
        if item.name not in position:
            continue  # a nested column
        if _is_text(item.type):
            text[item.name] = position[item.name]
        elif pa.types.is_integer(item.type):
            integers[item.name] = position[item.name]
    as_dictionary = pq.ParquetFile(path, read_dictionary=list(text)) if text else None
    return plain, as_dictionary, text, integers


def plan(path: str, target_bytes: int) -> list[tuple[int, int, int]] | None:
    """Cut a file into row-group ranges of about ``target_bytes`` of text each.

    Args:
        path: The Parquet file.
        target_bytes: The compressed size of text columns a range aims for.

    Returns:
        ``(first row group, one past the last, bytes)`` per range, at least one
        for a readable file (its header line is searched even without rows);
        None for a file that cannot be read.
    """
    try:
        plain, _, text, _ = _open(path)
    except Exception:
        logger.debug("cannot read the footer of %s; not searched", path, exc_info=True)
        return None
    metadata = plain.metadata
    ranges, first, size = [], 0, 0
    for group in range(metadata.num_row_groups):
        size += sum(
            metadata.row_group(group).column(i).total_compressed_size for i in text.values()
        )
        if size >= target_bytes:
            ranges.append((first, group + 1, size))
            first, size = group + 1, 0
    if first < metadata.num_row_groups or not ranges:
        ranges.append((first, metadata.num_row_groups, size))
    return ranges


@lru_cache(maxsize=8)
def check_regex(regex: str) -> str | None:
    """The engine's complaint about ``regex``, or None when it compiles.

    Args:
        regex: The regex.

    Returns:
        The error message, or None.
    """
    import polars as pl

    try:
        pl.Series([""]).str.contains(regex)
    except Exception as error:
        return str(error).split("\n\nThis error occurred")[0].strip()
    return None


def _matches(values: pa.Array, regex: str) -> pa.Array:
    """Whether each value contains a match (null for a null value)."""
    import polars as pl

    if not _is_text(values.type):
        values = values.cast(pa.string())
    return pl.from_arrow(values).str.contains(regex).to_arrow()


def _cell_masks(piece: pa.Array, terms: Sequence[str]) -> list[np.ndarray | None]:
    """Per term, which cells of a column piece match; None for a term no cell matches."""
    encoded = pa.types.is_dictionary(piece.type)
    out: list[np.ndarray | None] = []
    for term in terms:
        found = _matches(piece.dictionary if encoded else piece, term)
        if not pc.any(found).as_py():
            out.append(None)
            continue
        cells = pc.take(found, piece.indices) if encoded else found
        out.append(pc.fill_null(cells, False).to_numpy(zero_copy_only=False))
    return out


def _read(path: str, group: int, names: list[str]) -> dict[str, pa.ChunkedArray]:
    """The named text columns of a row group, dictionary chunks kept as dictionaries.

    Reading a plain chunk as a dictionary makes pyarrow hash every value, which
    costs more than matching each cell; a chunk pyarrow cannot read at all (a
    page header carrying a 39 MB statistic) is read by polars.

    Args:
        path: The Parquet file.
        group: The row group.
        names: The columns to read, text or integer.

    Returns:
        The columns by name; an integer column comes dictionary-encoded, so
        each distinct integer is matched once.
    """
    plain, as_dictionary, text, integers = _open(path)
    metadata = plain.metadata.row_group(group)
    out = {}
    for name in names:
        if name in integers:
            # Integers repeat: match each distinct one once.
            column = plain.read_row_group(group, columns=[name], use_threads=False).column(0)
            out[name] = pc.dictionary_encode(column)
            continue
        stored = set(metadata.column(text[name]).encodings)
        reader = as_dictionary if stored & _DICTIONARY_ENCODINGS else plain
        try:
            out[name] = reader.read_row_group(group, columns=[name], use_threads=False).column(0)
        except Exception:
            import polars as pl

            offset = sum(plain.metadata.row_group(i).num_rows for i in range(group))
            frame = (
                pl.scan_parquet(path)
                .select(pl.col(name))
                .slice(offset, metadata.num_rows)
                .collect()
            )
            out[name] = frame.to_arrow().column(0)
    return out


def _excerpt(value: str, regex: str) -> str:
    """A cell for printing: whole when short, else the text around its first match."""
    if len(value) <= 2 * _CONTEXT:
        return value
    import polars as pl

    found = pl.Series([value]).str.extract(f"({regex})", 1).item()
    start = max(0, value.find(found) - _CONTEXT) if found else 0
    end = min(len(value), start + 2 * _CONTEXT + len(found or ""))
    return ("..." if start else "") + value[start:end] + ("..." if end < len(value) else "")


def _only_matching(value: str, regex: str) -> list[str]:
    import polars as pl

    return pl.Series([value]).str.extract_all(regex).item().to_list()


def _header(
    path: str, terms: Sequence[str], regex: str, invert: bool, only_matching: bool
) -> tuple[bool, list, list[int]]:
    """Whether the header line is selected, its printed cells, and the names each term matches."""
    names = list(_open(path)[0].schema_arrow.names)
    if not names:
        return False, [], [0] * len(terms)
    per_term = [
        pc.fill_null(_matches(pa.array(names, pa.string()), term), False).to_pylist()
        for term in terms
    ]
    term_cells = [sum(hits) for hits in per_term]
    matched = [any(hits) for hits in zip(*per_term, strict=True)]
    if invert:
        return not any(matched), [("", name) for name in names], term_cells
    hits = [name for name, hit in zip(names, matched, strict=True) if hit]
    if only_matching:
        parts = [("", part) for name in hits for part in _only_matching(name, regex)]
        return bool(hits), parts, term_cells
    return bool(hits), [("", name) for name in hits], term_cells


def _group_masks(
    path: str,
    descriptor: int,
    group: int,
    searched: dict[str, int],
    literals: Any,
    terms: Sequence[str],
    term_cells: list[int],
) -> tuple[dict[str, pa.ChunkedArray], dict[str, np.ndarray]]:
    """The columns of a row group that may match, decoded, and the cells of each that do.

    Args:
        path: The Parquet file.
        descriptor: The same file, open for reading pages.
        group: The row group.
        searched: The searched columns and their positions in the file.
        literals: The regex's required literals, or None to decode every chunk.
        terms: The engine regexes a cell may match.
        term_cells: Matching cells per term so far, added to in place.

    Returns:
        The decoded columns by name, and per column with a match the mask of
        the cells that match any term.
    """
    info = _open(path)[0].metadata.row_group(group)
    text = _open(path)[2]
    candidates = [
        name
        for name, index in searched.items()
        # Integers are not stored as their digits: only text pages can be searched raw.
        if _may_match(descriptor, info.column(index), literals if name in text else None)
    ]
    pieces = _read(path, group, candidates) if candidates else {}
    masks = {}
    for name, column in pieces.items():
        mask = np.zeros(len(column), bool)
        offset = 0
        for piece in column.chunks:
            for position, cells in enumerate(_cell_masks(piece, terms)):
                if cells is not None:
                    mask[offset : offset + len(piece)] |= cells
                    term_cells[position] += int(cells.sum())
            offset += len(piece)
        if mask.any():
            masks[name] = mask
    return pieces, masks


def _row_cells(
    shown: dict[str, pa.ChunkedArray],
    masks: dict[str, np.ndarray],
    index: int,
    regex: str,
    invert: bool,
    only_matching: bool,
) -> list[tuple[str, str]]:
    """The printed cells of one selected row: its matching cells, or all of them when inverted."""
    cells: list[tuple[str, str]] = []
    for name, column in shown.items():
        if not invert and not (name in masks and masks[name][index]):
            continue
        value = column[index].as_py()
        if value is None:
            continue
        value = str(value)
        if only_matching:
            cells.extend((name, part) for part in _only_matching(value, regex))
        else:
            cells.append((name, value if invert else _excerpt(value, regex)))
    return cells


def grep_rows(
    path: str,
    regex: str,
    terms: Sequence[str],
    first_group: int,
    last_group: int,
    invert: bool,
    only_matching: bool,
    line_budget: int,
    stop_after: int | None,
    prefilter: bool = True,
) -> dict[str, Any]:
    """Grep the cells of the row groups ``[first_group, last_group)`` of one file.

    The range that starts at row group 0 also searches the header line.

    Args:
        path: The Parquet file.
        regex: The engine regex: the alternation of ``terms``.
        terms: The alternatives of the regex, each matched on its own so that
            what each one found is known.
        first_group: The first row group.
        last_group: One past the last row group.
        invert: Select the lines without a match.
        only_matching: Print the matched parts instead of the matching cells.
        line_budget: How many selected lines to return with their content.
        stop_after: Stop once this many lines are selected, or None to read on.
        prefilter: Whether to drop column chunks on their raw pages before decoding.

    Returns:
        ``error`` alone when the engine rejects the regex. Otherwise ``lines``:
        how many lines were selected; ``columns``: matching cells per column
        and ``terms``: matching cells per term, column names included (neither
        inverted); ``printed``: ``(line number, [(column, text)])`` for the
        first selected lines; ``complete``: False when ``stop_after`` ended the
        range early.
    """
    complaint = check_regex(regex)
    if complaint:
        return {"error": complaint}
    plain, _, text, integers = _open(path)
    metadata = plain.metadata
    literals = required_literals(regex) if prefilter else None
    # An integer cell is digits and a sign: it is read only when they could match.
    searched = {**text, **(integers if _fits_integers(literals) else {})}
    selected, columns, printed = 0, {}, []
    term_cells = [0] * len(terms)
    if first_group == 0:
        chosen, cells, term_cells = _header(path, terms, regex, invert, only_matching)
        if chosen:
            selected += 1
            if line_budget:
                printed.append((HEADER_LINE, cells))
    row = sum(metadata.row_group(i).num_rows for i in range(first_group))
    complete = True
    descriptor = os.open(path, os.O_RDONLY)
    try:
        for group in range(first_group, last_group):
            if stop_after is not None and selected >= stop_after:
                complete = False
                break
            rows = metadata.row_group(group).num_rows
            pieces, masks = _group_masks(
                path, descriptor, group, searched, literals, terms, term_cells
            )
            any_match = np.zeros(rows, bool)
            for name, mask in masks.items():
                any_match |= mask
                columns[name] = columns.get(name, 0) + int(mask.sum())
            chosen_rows = ~any_match if invert else any_match
            count = int(chosen_rows.sum())
            left = line_budget - len(printed)
            if count and left > 0:
                shown = _read(path, group, list(searched)) if invert else pieces
                for index in np.flatnonzero(chosen_rows)[:left].tolist():
                    cells = _row_cells(shown, masks, index, regex, invert, only_matching)
                    printed.append((row + index + HEADER_LINE + 1, cells))
            selected += count
            row += rows
    finally:
        os.close(descriptor)
    return {
        "lines": selected,
        "columns": columns,
        "terms": term_cells,
        "printed": printed,
        "complete": complete,
    }


def _may_match(descriptor: int, column: Any, literals: Any) -> bool:
    """Whether a column chunk has to be decoded: it has values and its pages may match."""
    if column.num_values == 0:
        return False
    if literals is None:
        return True
    start = column.data_page_offset
    if column.dictionary_page_offset is not None:
        start = min(start, column.dictionary_page_offset)
    try:
        return chunk_may_match(
            descriptor, start, column.total_compressed_size, str(column.compression), literals
        )
    except Exception:
        # A page this module cannot walk is decoded, never skipped.
        logger.debug("cannot walk the pages of a chunk; decoding it", exc_info=True)
        return True
