"""A ``grep`` command line, parsed into what the lake engine runs.

The agent writes the command it would type in a directory holding the lake's
tables as text files, one row per line with the column names as line 1. This
module reads that command the way GNU grep would: the same options, the same
default regex dialect (basic, unless ``-E``, ``-F`` or ``-P``), the same file
operands. What grep cannot do here (pipes, context lines, pattern files) is
refused with a message that names it, so the agent can write another command.
"""

from __future__ import annotations

import fnmatch
import shlex
from dataclasses import dataclass, field

_PROGRAMS = {"grep": "basic", "egrep": "extended", "fgrep": "fixed", "rg": "extended"}
_SHELL_OPERATORS = "|&;<>`"

# Short options without an argument, and the long spelling they share a meaning with.
_FLAGS = {
    "i": "ignore-case",
    "y": "ignore-case",
    "w": "word-regexp",
    "x": "line-regexp",
    "F": "fixed-strings",
    "E": "extended-regexp",
    "G": "basic-regexp",
    "P": "perl-regexp",
    "v": "invert-match",
    "c": "count",
    "l": "files-with-matches",
    "L": "files-without-match",
    "o": "only-matching",
    "n": "line-number",
    "H": "with-filename",
    "h": "no-filename",
    "r": "recursive",
    "R": "recursive",
    "q": "quiet",
    "s": "no-messages",
    "a": "text",
    "I": "text",
}
_ARGUMENT_OPTIONS = {"e": "regexp", "m": "max-count"}
_LONG_ARGUMENT_OPTIONS = {"regexp", "max-count", "include", "exclude"}
# Accepted and without effect: they change how grep prints or reads, not what it finds.
_IGNORED = {"text", "no-messages", "color", "colour", "binary-files", "silent-errors"}
_UNSUPPORTED = {
    "A": "context lines (-A)",
    "B": "context lines (-B)",
    "C": "context lines (-C)",
    "f": "a pattern file (-f)",
    "z": "null-separated lines (-z)",
    "after-context": "context lines (--after-context)",
    "before-context": "context lines (--before-context)",
    "context": "context lines (--context)",
    "file": "a pattern file (--file)",
    "null-data": "null-separated lines (--null-data)",
}

_BRE_OPERATORS = "(){}|+?"
_REGEX_SPECIALS = set(r"\.^$*+?()[]{}|")


class GrepUsageError(ValueError):
    """The command is not one the lake engine runs; the message says why."""


@dataclass(frozen=True)
class GrepCommand:
    """A parsed ``grep`` command.

    Attributes:
        text: The command as written.
        patterns: The patterns as written, one per ``-e`` or pattern line.
        regex: The patterns as one regex of the engine (Rust ``regex`` syntax).
        terms: The same regex as its alternatives, one engine regex each: a line
            is selected when any of them matches, and the engine reports what
            each one matched. ``-E "a|b"`` and ``-e a -e b`` give the same two.
        invert: ``-v``: select the lines no pattern matches.
        count: ``-c``: print the number of selected lines per file.
        files_with_matches: ``-l``: print the files with a selected line.
        files_without_match: ``-L``: print the files without one.
        only_matching: ``-o``: print the matched parts, one per line.
        line_number: ``-n``: prefix each line with its number.
        with_filename: ``-H`` (True), ``-h`` (False), or grep's default (None):
            the file name is printed when more than one file is searched.
        quiet: ``-q``: print nothing.
        max_count: ``-m``: stop reading a file after this many selected lines.
        files: The file operands; none means the whole lake.
        include: ``--include`` globs.
        exclude: ``--exclude`` globs.
    """

    text: str
    patterns: tuple[str, ...]
    regex: str
    terms: tuple[str, ...] = ()
    invert: bool = False
    count: bool = False
    files_with_matches: bool = False
    files_without_match: bool = False
    only_matching: bool = False
    line_number: bool = False
    with_filename: bool | None = None
    quiet: bool = False
    max_count: int | None = None
    files: tuple[str, ...] = ()
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()

    def select(self, names: list[str]) -> tuple[list[str], list[str]]:
        """The lake files the command searches, and the operands that name none.

        An operand is matched on the file name, so ``*.parquet``, ``./x.parquet``
        and ``data/x.parquet`` all work; a directory operand (``.``, ``*``,
        ``data/``) or no operand at all means every file. ``--include`` and
        ``--exclude`` then filter by file name, as in a recursive grep.

        Args:
            names: The file names of the lake.

        Returns:
            The selected names in the lake's order, and the operands that matched
            no file (grep's "No such file or directory").
        """
        selected = set(names) if not self.files else set()
        missing = []
        for operand in self.files:
            leaf = operand.rstrip("/").rsplit("/", 1)[-1]
            if operand.endswith("/") or leaf in ("", ".", "..", "*"):
                selected.update(names)
                continue
            matched = fnmatch.filter(names, leaf)
            if not matched:
                missing.append(operand)
            selected.update(matched)
        return [
            name
            for name in names
            if name in selected
            and (not self.include or any(fnmatch.fnmatch(name, glob) for glob in self.include))
            and not any(fnmatch.fnmatch(name, glob) for glob in self.exclude)
        ], missing


@dataclass
class _Options:
    dialect: str
    flags: set[str] = field(default_factory=set)
    patterns: list[str] = field(default_factory=list)
    max_count: int | None = None
    include: list[str] = field(default_factory=list)
    exclude: list[str] = field(default_factory=list)
    operands: list[str] = field(default_factory=list)

    def set(self, name: str, value: str | None = None) -> None:
        if name in _UNSUPPORTED:
            raise GrepUsageError(f"unsupported: {_UNSUPPORTED[name]}")
        if name in ("fixed-strings", "extended-regexp", "basic-regexp", "perl-regexp"):
            self.dialect = name.split("-")[0]
        elif name == "regexp":
            self.patterns.append(value or "")
        elif name == "max-count":
            if not (value or "").isdigit():
                raise GrepUsageError(f"invalid max count: {value!r}")
            self.max_count = int(value or 0)
        elif name in ("include", "exclude"):
            getattr(self, name).append(value or "")
        elif name in ("silent", "quiet"):
            self.flags.add("quiet")
        elif name in _FLAGS.values():
            self.flags.add(name)
        elif name not in _IGNORED:
            raise GrepUsageError(f"unknown option: --{name}")


def _reject_shell(text: str) -> None:
    """Refuse a command with a pipe, a redirection or a second command outside quotes.

    Args:
        text: The command line.

    Raises:
        GrepUsageError: When an unquoted shell operator is found.
    """
    quote = ""
    escaped = False
    for char in text:
        if escaped:
            escaped = False
        elif char == "\\" and quote != "'":
            escaped = True
        elif quote:
            quote = "" if char == quote else quote
        elif char in "'\"":
            quote = char
        elif char in _SHELL_OPERATORS or char == "\n":
            raise GrepUsageError(
                "write one grep command: no pipes, redirections or further commands "
                f"(found {char!r} outside quotes)"
            )


def _read_options(arguments: list[str], dialect: str) -> _Options:
    """Sort the arguments into options, patterns and file operands, as getopt does."""
    options = _Options(dialect)
    position = 0
    while position < len(arguments):
        argument = arguments[position]
        position += 1
        if argument == "--":
            options.operands.extend(arguments[position:])
            break
        if argument.startswith("--"):
            name, has_value, value = argument[2:].partition("=")
            if name in _LONG_ARGUMENT_OPTIONS and not has_value:
                if position == len(arguments):
                    raise GrepUsageError(f"option --{name} requires an argument")
                value = arguments[position]
                position += 1
            options.set(name, value)
        elif argument.startswith("-") and len(argument) > 1:
            following = arguments[position] if position < len(arguments) else None
            position += _read_letters(options, argument[1:], following)
        else:
            options.operands.append(argument)
    return options


def _read_letters(options: _Options, letters: str, following: str | None) -> int:
    """Set the short options of one argument such as ``-ci`` or ``-m5``.

    Args:
        options: The options read so far, updated in place.
        letters: The argument without its dash.
        following: The next argument, which an option letter at the end may take.

    Returns:
        1 when the next argument was taken as an option's value, else 0.

    Raises:
        GrepUsageError: For an unknown or unsupported letter, or a missing value.
    """
    for index, letter in enumerate(letters):
        if letter in _ARGUMENT_OPTIONS:
            attached = letters[index + 1 :]
            if not attached and following is None:
                raise GrepUsageError(f"option -{letter} requires an argument")
            options.set(_ARGUMENT_OPTIONS[letter], attached or following)
            return 0 if attached else 1
        if letter in _UNSUPPORTED:
            raise GrepUsageError(f"unsupported: {_UNSUPPORTED[letter]}")
        if letter not in _FLAGS:
            raise GrepUsageError(f"unknown option: -{letter}")
        options.set(_FLAGS[letter])
    return 0


def _basic_to_extended(pattern: str) -> str:
    """A POSIX basic regex as an extended one.

    In a basic regex ``( ) { } | + ?`` are ordinary characters and become
    operators when escaped (GNU's extension for the last three); extended
    regexes have it the other way round. Bracket expressions are copied as they are.

    Args:
        pattern: The basic regex.

    Returns:
        The same regex in extended syntax.
    """
    out = []
    position = 0
    while position < len(pattern):
        char = pattern[position]
        if char == "\\" and position + 1 < len(pattern):
            following = pattern[position + 1]
            out.append(following if following in _BRE_OPERATORS else char + following)
            position += 2
        elif char == "[":
            end = _bracket_end(pattern, position)
            out.append(pattern[position:end])
            position = end
        elif char in _BRE_OPERATORS:
            out.append("\\" + char)
            position += 1
        elif char == "*" and (not out or out[-1] in ("(", "|", "^")):
            out.append("\\*")  # a leading star is an ordinary character
            position += 1
        else:
            out.append(char)
            position += 1
    return "".join(out)


def _bracket_end(pattern: str, start: int) -> int:
    """The index just past the bracket expression that opens at ``start``."""
    position = start + 1
    if pattern.startswith("^", position):
        position += 1
    if pattern.startswith("]", position):
        position += 1  # a first ``]`` is a member, not the end
    while position < len(pattern):
        if pattern.startswith(("[:", "[=", "[."), position):
            closer = pattern[position + 1] + "]"
            found = pattern.find(closer, position + 2)
            position = found + 2 if found >= 0 else len(pattern)
        elif pattern[position] == "]":
            return position + 1
        else:
            position += 1
    return len(pattern)


def _posix_to_engine(pattern: str) -> str:
    """An extended POSIX regex in the engine's syntax.

    The two differ inside bracket expressions: POSIX takes a backslash, ``[``,
    ``&`` and ``~`` as members, the engine reads them as an escape, a nested
    class and set operators. A first ``]`` is a member in POSIX and must be
    escaped for the engine.

    Args:
        pattern: The extended regex.

    Returns:
        The regex for the engine.

    Raises:
        GrepUsageError: For a back-reference, which the engine cannot run.
    """
    out = []
    position = 0
    while position < len(pattern):
        char = pattern[position]
        if char == "\\" and position + 1 < len(pattern):
            if pattern[position + 1].isdigit():
                raise GrepUsageError("unsupported: back-references (\\1 ...)")
            out.append(pattern[position : position + 2])
            position += 2
        elif char == "[":
            end = _bracket_end(pattern, position)
            out.append(_bracket_for_engine(pattern[position:end]))
            position = end
        else:
            out.append(char)
            position += 1
    return "".join(out)


def _bracket_for_engine(bracket: str) -> str:
    """One POSIX bracket expression, its literal members escaped for the engine."""
    if not bracket.endswith("]") or len(bracket) < 2:
        return "\\["  # an unclosed ``[``: grep reports it; here it matches itself
    body = bracket[1:-1]
    negated = body.startswith("^")
    body = body[1:] if negated else body
    out = []
    position = 0
    while position < len(body):
        if body.startswith("[:", position) and body.find(":]", position + 2) >= 0:
            end = body.find(":]", position + 2) + 2
            out.append(body[position:end])
            position = end
            continue
        char = body[position]
        out.append("\\" + char if char in "\\[]&~" else char)
        position += 1
    return "[" + ("^" if negated else "") + "".join(out) + "]"


def _escape(literal: str) -> str:
    return "".join("\\" + char if char in _REGEX_SPECIALS else char for char in literal)


def _alternatives(regex: str) -> list[str]:
    """An engine regex cut at its top-level ``|``: the alternatives it chooses between."""
    parts, start, depth, position = [], 0, 0, 0
    while position < len(regex):
        char = regex[position]
        if char == "\\":
            position += 2
            continue
        if char == "[":
            # Brackets were rewritten for the engine: the next unescaped ``]`` closes them.
            position += 1
            while position < len(regex) and regex[position] != "]":
                position += 2 if regex[position] == "\\" else 1
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "|" and depth == 0:
            parts.append(regex[start:position])
            start = position + 1
        position += 1
    parts.append(regex[start:])
    return parts


def _engine_terms(patterns: list[str], dialect: str, flags: set[str]) -> list[str]:
    """The command's patterns as the engine regexes a line may match.

    Args:
        patterns: The patterns as written.
        dialect: ``basic``, ``extended``, ``fixed`` or ``perl``.
        flags: The long names of the flags given.

    Returns:
        One regex per alternative of every pattern, each wrapped for
        ``-w``/``-x`` and prefixed for ``-i``.

    Raises:
        GrepUsageError: For a Perl look-around or back-reference.
    """
    parts = []
    for pattern in patterns:
        if dialect == "fixed":
            parts.append(_escape(pattern))
        elif dialect == "perl":
            if any(marker in pattern for marker in ("(?=", "(?!", "(?<=", "(?<!")):
                raise GrepUsageError("unsupported: look-around in a -P pattern")
            if any(f"\\{digit}" in pattern for digit in "123456789"):
                raise GrepUsageError("unsupported: back-references (\\1 ...)")
            parts.extend(_alternatives(pattern))
        else:
            extended = _basic_to_extended(pattern) if dialect == "basic" else pattern
            parts.extend(_alternatives(_posix_to_engine(extended)))
    prefix = "(?i)" if "ignore-case" in flags else ""
    if "line-regexp" in flags:
        return [f"{prefix}^(?:{part})$" for part in parts]
    if "word-regexp" in flags:
        # grep -w: the match starts and ends at a word boundary.
        return [f"{prefix}\\b(?:{part})\\b" for part in parts]
    return [prefix + part for part in parts]


def _one_regex(terms: list[str]) -> str:
    """The alternation of the terms, their shared ``(?i)`` in front once."""
    if len(terms) == 1:
        return terms[0]
    prefix = "(?i)" if terms[0].startswith("(?i)") else ""
    return prefix + "|".join(f"(?:{term.removeprefix('(?i)')})" for term in terms)


def parse_command(text: str) -> GrepCommand:
    """Parse a ``grep`` command line.

    Args:
        text: The command, as typed in a shell: ``grep -i -c "bus lane" *.parquet``.

    Returns:
        The parsed command.

    Raises:
        GrepUsageError: When the text is not a single grep command, uses an
            option the engine does not run, or has no pattern.
    """
    text = text.strip()
    _reject_shell(text)
    try:
        arguments = shlex.split(text, posix=True)
    except ValueError as error:
        raise GrepUsageError(f"cannot read the command: {error}") from error
    if not arguments or arguments[0].rsplit("/", 1)[-1] not in _PROGRAMS:
        raise GrepUsageError("the command must start with grep")
    options = _read_options(arguments[1:], _PROGRAMS[arguments[0].rsplit("/", 1)[-1]])
    if not options.patterns:
        if not options.operands:
            raise GrepUsageError("no pattern given")
        options.patterns.append(options.operands.pop(0))
    # One -e argument holds one pattern per line, as in grep.
    patterns = [line for pattern in options.patterns for line in pattern.split("\n")]
    flags = options.flags
    terms = _engine_terms(patterns, options.dialect, flags)
    return GrepCommand(
        text=text,
        patterns=tuple(patterns),
        regex=_one_regex(terms),
        terms=tuple(terms),
        invert="invert-match" in flags,
        count="count" in flags,
        files_with_matches="files-with-matches" in flags,
        files_without_match="files-without-match" in flags,
        only_matching="only-matching" in flags,
        line_number="line-number" in flags,
        with_filename=True
        if "with-filename" in flags
        else False
        if "no-filename" in flags
        else None,
        quiet="quiet" in flags,
        max_count=options.max_count,
        files=tuple(options.operands),
        include=tuple(options.include),
        exclude=tuple(options.exclude),
    )
