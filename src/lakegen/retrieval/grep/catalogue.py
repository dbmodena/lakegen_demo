"""The lake's catalogue as grep text: one line per table file, what its publisher wrote about it.

A table's line is its catalogue document's title, description (HTML removed),
tags and publisher, the fields keyword search matches: the same text, read
through grep. Column names are not on it; they are line 1 of the table's own
file. A file without a catalogue document has an empty line.

A pattern is tested against the whole line with the engine the table scan uses
(polars), so a command means the same over the catalogue as over the files.
The catalogue is read from Solr once per process and lake.
"""

from __future__ import annotations

import ast
import html
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lakegen.retrieval.pneuma.resolver import SolrPneumaDocumentResolver

CATALOGUE_FIELDS = ("title", "description", "tags", "publisher")
_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")


class CatalogueResolver(SolrPneumaDocumentResolver):
    """``SolrPneumaDocumentResolver`` that also reads the publisher."""

    FIELDS = (*SolrPneumaDocumentResolver.FIELDS, "publisher")


def _text(value: Any) -> str:
    """A field's value as one line of plain text; a list (or its repr, as tags are stored) joined."""
    if value is None:
        return ""
    if isinstance(value, str) and value.startswith("[") and value.endswith("]"):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            pass
    if isinstance(value, (list, tuple)):
        value = ", ".join(str(item) for item in value if str(item).strip())
    return _SPACE.sub(" ", html.unescape(_TAG.sub(" ", str(value)))).strip()


def catalogue_line(document: dict[str, Any] | None) -> str:
    """A catalogue document as one line: title, description, tags and publisher, those present.

    Args:
        document: The table's catalogue document, or None.

    Returns:
        The line; empty without a document.
    """
    if not document:
        return ""
    return " · ".join(text for text in (_text(document.get(f)) for f in CATALOGUE_FIELDS) if text)


@dataclass(frozen=True)
class LakeCatalogue:
    """The catalogue lines of a lake's table files.

    Attributes:
        names: The table file names, sorted.
        lines: Each file's catalogue line, in the same order.
    """

    names: tuple[str, ...]
    lines: tuple[str, ...]

    def matches(self, terms: Sequence[str]) -> list[list[bool]]:
        """Which terms each file's line holds.

        Args:
            terms: Engine regexes (``GrepCommand.terms``).

        Returns:
            One list per file, in ``names`` order: for each term, whether the
            line contains a match. An empty line matches nothing.
        """
        import polars as pl

        series = pl.Series(self.lines, dtype=pl.String)
        found = [series.str.contains(term).fill_null(False).to_list() for term in terms]
        return [
            [bool(column[index]) and bool(self.lines[index]) for column in found]
            for index in range(len(self.names))
        ]


_CATALOGUES: dict[tuple[str, str], LakeCatalogue] = {}
_RESOLVERS: dict[str, CatalogueResolver] = {}
_LOCK = threading.Lock()


def _solr_key(solr: Any) -> str:
    return f"{getattr(solr, 'base_url', '')}/{getattr(solr, 'core', id(solr))}"


def shared_resolver(solr: Any) -> CatalogueResolver:
    """The lake's catalogue resolver, read from Solr once per process and core.

    Args:
        solr: The lake's Solr client.

    Returns:
        The resolver.
    """
    key = _solr_key(solr)
    with _LOCK:
        found = _RESOLVERS.get(key)
    if found is None:
        found = CatalogueResolver(solr)
        with _LOCK:
            found = _RESOLVERS.setdefault(key, found)
    return found


def load_catalogue(solr: Any, table_dir: str | Path) -> LakeCatalogue:
    """The catalogue lines of every Parquet file of ``table_dir``, built once per process.

    Args:
        solr: The lake's Solr client.
        table_dir: The lake's directory of Parquet files.

    Returns:
        The catalogue.
    """
    folder = Path(table_dir).resolve()
    key = (_solr_key(solr), str(folder))
    with _LOCK:
        found = _CATALOGUES.get(key)
    if found is not None:
        return found
    resolver = shared_resolver(solr)
    names = tuple(sorted(path.name for path in folder.glob("*.parquet")))
    lines = tuple(catalogue_line(resolver(Path(name).stem)) for name in names)
    catalogue = LakeCatalogue(names=names, lines=lines)
    with _LOCK:
        return _CATALOGUES.setdefault(key, catalogue)
