r"""The literals every match of a regex must contain, as ripgrep extracts them.

``(?i)\bbus lane\b`` cannot match text that lacks ``bus lane``; ``Brooklyn|Queens``
needs one of the two. A page of a Parquet file that holds none of a regex's
required literals cannot hold a match, so it is never decoded.

The regex is parsed with Python's own parser, whose syntax is not the engine's.
A regex using a construct the two read differently (a POSIX class, a nested
class, a Unicode escape) gets no literals at all, which is always safe: every
page is then decoded.
"""

from __future__ import annotations

import re
import re._constants as sre_constants  # the parser's opcodes
import re._parser as sre_parser

_MAX_ALTERNATIVES = 16
# Constructs Python's parser reads differently from the engine, or not at all.
_ENGINE_ONLY = ("[[", "[:", "&&", "--", "~~", "\\p", "\\P", "\\x", "\\u", "\\U", "\\<", "\\>")
_ENGINE_ONLY_ESCAPES = ("\\z", "\\A", "\\N", "\\Q", "\\E", "\\h", "\\v", "\\R", "\\X", "\\G")

Literals = tuple[tuple[tuple[bytes, ...], ...], bool]
"""Alternatives, each a set of literals that must all occur; and whether they are case-folded."""


def _concatenation(items: list, fold: bool) -> tuple[list[str], list[list[str]] | None]:
    """The literals a sequence requires, and the alternatives of its first branch."""
    required: list[str] = []
    run: list[str] = []
    alternatives = None
    for op, value in items:
        if op is sre_constants.LITERAL and value < 128:
            run.append(chr(value).lower() if fold else chr(value))
            continue
        if run:
            required.append("".join(run))
            run = []
        inner = None
        if op is sre_constants.SUBPATTERN and not (value[1] or value[2]):
            inner = _alternatives(value[3], fold)
        elif op in (sre_constants.MAX_REPEAT, sre_constants.MIN_REPEAT) and value[0] >= 1:
            inner = _alternatives(value[2], fold)
        elif op is sre_constants.BRANCH:
            inner = _branch(value[1], fold)
        if inner is None:
            continue
        if len(inner) == 1:
            required.extend(inner[0])
        elif alternatives is None:
            alternatives = inner
    if run:
        required.append("".join(run))
    return required, alternatives


def _branch(branches: list, fold: bool) -> list[list[str]] | None:
    out: list[list[str]] = []
    for branch in branches:
        inner = _alternatives(branch, fold)
        if inner is None:
            return None  # one alternative guarantees nothing, so neither does the whole
        out.extend(inner)
    return out if len(out) <= _MAX_ALTERNATIVES else None


def _alternatives(parsed, fold: bool) -> list[list[str]] | None:
    required, alternatives = _concatenation(list(parsed), fold)
    required = [literal for literal in required if len(literal) >= 2]
    if alternatives is not None:
        return [sorted({*required, *alt}, key=len, reverse=True) for alt in alternatives]
    return [sorted(set(required), key=len, reverse=True)] if required else None


def _has_nested_class(regex: str) -> bool:
    """Whether a ``[`` stands unescaped inside a class: a nested class for the engine only."""
    inside = False
    position = 0
    while position < len(regex):
        char = regex[position]
        if char == "\\":
            position += 2
            continue
        if char == "[":
            if inside:
                return True
            inside = True
            # A first ``]`` (after an optional ``^``) is a member, not the end.
            position += 2 if regex.startswith("^", position + 1) else 1
            if regex.startswith("]", position):
                position += 1
            continue
        if char == "]":
            inside = False
        position += 1
    return False


def required_literals(regex: str) -> Literals | None:
    """The literals every match of ``regex`` contains.

    Under ``(?i)`` the literals are folded by setting bit 0x20 of every byte,
    which lowers ASCII letters; a page is folded the same way before it is
    searched.

    Args:
        regex: A regex of the engine, ``(?i)`` first when case-insensitive.

    Returns:
        The alternatives (a match contains every literal of at least one of
        them) and whether they are folded; None when the regex guarantees no
        literal or uses syntax Python's parser cannot be trusted with.
    """
    if any(marker in regex for marker in (*_ENGINE_ONLY, *_ENGINE_ONLY_ESCAPES)):
        return None
    if "(?" in regex.replace("(?:", "").removeprefix("(?i)") or _has_nested_class(regex):
        return None  # flag groups, named groups, nested classes: not worth the risk
    try:
        parsed = sre_parser.parse(regex)
    except (re.error, RecursionError, OverflowError):
        return None
    fold = bool(parsed.state.flags & re.IGNORECASE)
    found = _alternatives(parsed, fold)
    if not found:
        return None

    def encode(literal: str) -> bytes:
        raw = literal.encode()
        return bytes(byte | 0x20 for byte in raw) if fold else raw

    return tuple(tuple(encode(literal) for literal in alt) for alt in found), fold
