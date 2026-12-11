"""The literals a regex requires: what may prune a page, and when nothing may."""

from __future__ import annotations

import pytest

from lakegen.retrieval.grep.literals import required_literals


@pytest.mark.parametrize(
    ("regex", "expected"),
    [
        ("Brooklyn", (((b"Brooklyn",),), False)),
        (r"(?i)\bBrooklyn\b", (((b"brooklyn",),), True)),
        ("Brooklyn|Queens", (((b"Brooklyn",), (b"Queens",)), False)),
        ("(foo|bar)baz", (((b"foo", b"baz"), (b"bar", b"baz")), False)),
        ("ab(cd)?ef", (((b"ab", b"ef"),), False)),
        ("[Bb]rooklyn", (((b"rooklyn",),), False)),
        ("(?i)colou?r", (((b"colo",),), True)),
        ("café latte", (((b" latte", b"caf"),), False)),
    ],
)
def test_required_literals(regex, expected):
    alternatives, fold = required_literals(regex)
    assert fold == expected[1]
    assert {frozenset(alt) for alt in alternatives} == {frozenset(alt) for alt in expected[0]}


@pytest.mark.parametrize(
    "regex",
    [
        r"\d{5}-\d{4}",  # no literal at all
        "x*",
        "a|b",  # literals too short to prune anything
        "(abc|)de"[:6],  # an empty alternative guarantees nothing
        "[[:alpha:]]x+yz",  # Python reads a POSIX class as a set followed by a literal
        "[a[b]]cd",  # a nested class for the engine only
        r"\p{Lu}abc",
        "(?x) a b c",
        "(?s)abc",
        "(",  # not a regex
    ],
)
def test_no_literal_when_nothing_is_guaranteed_or_the_syntax_is_the_engines(regex):
    assert required_literals(regex) is None
