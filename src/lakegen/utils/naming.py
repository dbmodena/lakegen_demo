"""Naming rules shared by everything that reads catalogue metadata.

CKAN keeps a title on the *package* and a name on each *resource*. Which one a
table should be called is not obvious, and getting it wrong is quiet: the index
still builds, the queries still run, the tables are just unfindable.

On data.gov.uk the resource name of an ArcGIS-harvested file is the literal
format label ("CSV"), so taking the resource name first leaves ~23% of the UK
lake titled "CSV" with the real name unused in the package title. Taking only
the package title is no better: 1,426 UK tables share the package title
"Organogram of Staff Roles & Salaries", and the resource name ("2021-12-31
Organogram (Junior)") is the only thing telling them apart.

So a table is named by both, in that order — the family it belongs to, then the
file's own name within it — with format noise removed from each. In this lake
that noise takes three forms, all of which put a useless "csv" token into the
index: a name that is only a format label and filler ("CSV Download"), a
trailing file extension ("2022 NI Water Results.csv"), and a format token
sitting inside an otherwise real name ("Organogram - Senior CSV data").
"""

from __future__ import annotations

import html
import re

# A "name" made only of these says nothing about the table.
FORMAT_LABELS = frozenset(
    {
        "csv",
        "tsv",
        "xls",
        "xlsx",
        "ods",
        "json",
        "geojson",
        "xml",
        "zip",
        "pdf",
        "txt",
        "kml",
        "kmz",
        "api",
        "html",
        "htm",
        "rdf",
        "wfs",
        "wms",
        "parquet",
        "shp",
        "shapefile",
        "doc",
        "docx",
        "rss",
        "atom",
    }
)

# Words that describe the act of publishing rather than the data, plus the
# function words that can pad them out ("Download the data file"). Used only to
# decide whether a name says nothing at all; never removed from a real name.
FILLER_WORDS = frozenset(
    {
        "download",
        "downloads",
        "file",
        "files",
        "data",
        "link",
        "links",
        "resource",
        "open",
        "format",
        "export",
        "view",
        "here",
        "click",
        "dataset",
        "table",
        "attachment",
        "preview",
        "the",
        "a",
        "an",
        "of",
        "for",
        "in",
        "on",
        "and",
        "or",
        "to",
        "as",
        "this",
    }
)

_EXTENSION = re.compile(r"\.(?:" + "|".join(sorted(FORMAT_LABELS)) + r")\s*$", re.IGNORECASE)
_FORMAT_TOKEN = re.compile(
    r"(?<![0-9a-z])(?:" + "|".join(sorted(FORMAT_LABELS)) + r")(?![0-9a-z])", re.IGNORECASE
)
# Brackets are deliberately absent: stripping them would turn "Organogram
# (Junior)" into "Organogram (Junior". A pair left empty by token removal is
# collapsed instead.
_SEPARATORS = " -–—_,;:/|"
_EMPTY_BRACKETS = re.compile(r"\(\s*\)|\[\s*\]|\{\s*\}")
# A tag opens with a letter (or "/" and a letter), so a bare "<" in text such
# as "centres with <25 eyes" is left alone.
_HTML_TAG = re.compile(r"<!--.*?-->|</?[A-Za-z][^<>]*>", re.DOTALL)


def _words(value: str) -> list[str]:
    return [token for token in re.split(r"[^0-9a-zA-Z]+", value or "") if token]


def is_uninformative(value: object) -> bool:
    """Is this "name" only a file format and publishing filler?

    ``"CSV"``, ``"CSV Download"`` and ``"Download the data file"`` are; a name
    keeping any word of its own, such as ``"Organogram - Senior CSV data"``, is
    not.

    Args:
        value: The name; None counts as empty.

    Returns:
        True when no word of the name is a word of its own.
    """
    return not [
        word
        for word in _words(str(value or ""))
        if word.casefold() not in FORMAT_LABELS and word.casefold() not in FILLER_WORDS
    ]


def strip_format_noise(value: object) -> str:
    """Drop a trailing file extension and any standalone format token.

    Filler words are left alone: they decide whether a name is worthless, but
    removing them from a real name would change what it says ("Land Registry
    Price Paid Data" should keep its "Data").

    Args:
        value: The name; None counts as empty.

    Returns:
        The name without format noise.
    """
    text = _EXTENSION.sub("", str(value or "").strip())
    text = _FORMAT_TOKEN.sub(" ", text)
    text = _EMPTY_BRACKETS.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip(_SEPARATORS)
    return text


def catalogue_title(package_title: object, resource_name: object, *, fallback: object = "") -> str:
    """The title a table should be indexed and shown under.

    Joins the package title and the resource name, dropping either when it is
    empty or says nothing but its format, stripping format noise from what is
    left, and skipping the second when it repeats the first. ``fallback`` is
    used only when nothing usable remains.

    Args:
        package_title: The CKAN package's title.
        resource_name: The resource's own name.
        fallback: The name to use, cleaned, when neither is usable.

    Returns:
        The title.

    Examples:
        >>> catalogue_title("Regions (December 2024) Boundaries EN BFC", "CSV")
        'Regions (December 2024) Boundaries EN BFC'
        >>> catalogue_title("Organogram of Staff Roles & Salaries", "Organogram - Senior CSV data")
        'Organogram of Staff Roles & Salaries Organogram - Senior data'
    """
    parts: list[str] = []
    for value in (package_title, resource_name):
        text = str(value or "").strip()
        if not text or is_uninformative(text):
            continue
        text = strip_format_noise(text)
        if text and text not in parts:
            parts.append(text)
    return " ".join(parts) or strip_format_noise(fallback)


def search_title(title: object, resource_name: object) -> str:
    """The title a table of OrQA's metadata is searched under.

    The dataset's title, then the file's own name when that name adds something.

    The same rule as OrQA's Solr builder (``solr.build.search_title``), so the
    DuckDB catalogue and the Solr cores name a table alike. Unlike
    :func:`catalogue_title`, the title is kept exactly as given when no name is
    added: a record without a file name of its own keeps its title.

    Args:
        title: The dataset's title.
        resource_name: The file's own name.

    Returns:
        The title, followed by the name without format noise and without a
        leading repeat of the title; the title alone when the name is empty,
        says nothing but its format ("CSV"), or is already in the title.

    Examples:
        >>> search_title("Dataset: IPO payments", "2023 January Return")
        'Dataset: IPO payments 2023 January Return'
        >>> search_title("HMRC prompt payment data", "HMRC prompt payment data - April 2018 to March 2019")
        'HMRC prompt payment data April 2018 to March 2019'
        >>> search_title("Abstraction Licensing", "CSV")
        'Abstraction Licensing'
        >>> search_title("Belfast City Parks", "City Parks")
        'Belfast City Parks'
    """
    given = str(title or "")
    title_text = " ".join(given.split())
    raw = " ".join(str(resource_name or "").split())
    name = strip_format_noise(raw)
    if title_text and name.casefold().startswith(title_text.casefold()):
        name = name[len(title_text) :].strip(_SEPARATORS)
    if is_uninformative(name) or name.casefold() in title_text.casefold():
        return given if title_text else raw
    return f"{title_text} {name}" if title_text else name


def clean_catalogue_text(value: object) -> str:
    """Catalogue text as the plain words a reader of the portal sees.

    About a quarter of UK descriptions (the ArcGIS-harvested ones) are stored
    as raw HTML, ``<DIV STYLE="text-align:Left;"><DIV><P><SPAN>...``, which
    spent the agent's bounded description preview on markup. Tags go first
    and entities are decoded after, so an escaped ``&lt;10m`` in the text
    survives as ``<10m`` instead of being read as a tag.

    Args:
        value: The catalogue text; None counts as empty.

    Returns:
        The text without tags, entities decoded, whitespace collapsed.

    Examples:
        >>> clean_catalogue_text('<DIV><P><SPAN>Licences &amp; permits</SPAN></P><P>&lt;10m</P></DIV>')
        'Licences & permits <10m'
    """
    text = "" if value is None else str(value)
    return " ".join(html.unescape(_HTML_TAG.sub(" ", text)).split())
