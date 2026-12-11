"""The grep command line: options, dialects, file operands, and what is refused."""

from __future__ import annotations

import pytest

from lakegen.retrieval.grep import GrepUsageError, parse_command


@pytest.mark.parametrize(
    ("text", "regex"),
    [
        ("grep foo", "foo"),
        ("grep -i foo", "(?i)foo"),
        ("grep -w 'bus lane'", r"\b(?:bus lane)\b"),
        ("grep -x yes", "^(?:yes)$"),
        # Basic regex: | + ? ( ) { } are ordinary unless escaped.
        ("grep 'a|b'", r"a\|b"),
        (r"grep 'a\|b'", "(?:a)|(?:b)"),
        ("grep '(east)+'", r"\(east\)\+"),
        (r"grep '[[:digit:]]\{2\}'", "[[:digit:]]{2}"),
        ("grep '*a'", r"\*a"),
        # Extended regex is the engine's syntax but for bracket members.
        ("grep -E 'a|b+'", "(?:a)|(?:b+)"),
        ("egrep 'a|b'", "(?:a)|(?:b)"),
        (r"grep -E '[a\]'", r"[a\\]"),
        ("grep -E '[]x]'", r"[\]x]"),
        ("grep -E '[a&[]'", r"[a\&\[]"),
        ("grep -F 'x+y (z)'", r"x\+y \(z\)"),
        ("fgrep a.b", r"a\.b"),
        ("grep -e foo -e bar", "(?:foo)|(?:bar)"),
        ("grep -iE -e 'a|b' --regexp=c", "(?i)(?:a)|(?:b)|(?:c)"),
        ("grep -P '\\d{4}'", r"\d{4}"),
    ],
)
def test_patterns_become_the_engine_regex(text, regex):
    assert parse_command(text).regex == regex


@pytest.mark.parametrize(
    ("text", "terms"),
    [
        ("grep -i -w -E 'storm|outfall' x", (r"(?i)\b(?:storm)\b", r"(?i)\b(?:outfall)\b")),
        ("grep -e foo -e bar", ("foo", "bar")),
        # Only a top-level | separates alternatives.
        (r"grep -E '(a|b)c|d[|]e|f\|g'", ("(a|b)c", "d[|]e", r"f\|g")),
        ("grep -F 'a|b'", (r"a\|b",)),
        ("grep -x -E 'yes|no'", ("^(?:yes)$", "^(?:no)$")),
    ],
)
def test_a_command_is_its_alternatives(text, terms):
    assert parse_command(text).terms == terms


def test_options_and_operands():
    command = parse_command(
        "grep -rcinH -m 5 --include='*.parquet' --exclude=x* 'bus lane' . data/"
    )
    assert (command.count, command.line_number, command.with_filename) == (True, True, True)
    assert command.max_count == 5
    assert command.patterns == ("bus lane",)
    assert command.files == (".", "data/")
    assert (command.include, command.exclude) == (("*.parquet",), ("x*",))
    attached = parse_command("grep -m3 -h -l -- -foo a.parquet")
    assert (attached.max_count, attached.with_filename, attached.files_with_matches) == (
        3,
        False,
        True,
    )
    assert attached.patterns == ("-foo",)


def test_file_selection_follows_the_operands():
    names = ["a.parquet", "b.parquet", "c.parquet"]
    assert parse_command("grep x").select(names) == (names, [])
    assert parse_command("grep x *.parquet").select(names) == (names, [])
    assert parse_command("grep -r x .").select(names) == (names, [])
    assert parse_command("grep x ./a.parquet nope.csv").select(names) == (
        ["a.parquet"],
        ["nope.csv"],
    )
    assert parse_command("grep x --exclude='b*' *").select(names) == (
        ["a.parquet", "c.parquet"],
        [],
    )


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("grep foo | head", "no pipes"),
        ("grep foo > out.txt", "no pipes"),
        ("grep foo; ls", "no pipes"),
        ("ls -la", "must start with grep"),
        ("grep", "no pattern"),
        ("grep -A 2 foo", "context lines"),
        ("grep -f patterns.txt", "pattern file"),
        ("grep --frobnicate foo", "unknown option"),
        ("grep -Z foo", "unknown option"),
        ("grep -m many foo", "invalid max count"),
        (r"grep -E '(a)\1'", "back-references"),
        ("grep -P 'a(?=b)'", "look-around"),
        ("grep 'unterminated", "cannot read"),
    ],
)
def test_what_the_engine_cannot_run_is_refused_with_the_reason(text, reason):
    with pytest.raises(GrepUsageError, match=reason):
        parse_command(text)


def test_a_quoted_pipe_is_a_pattern_not_a_shell_operator():
    assert parse_command('grep -E "a|b" x.parquet').patterns == ("a|b",)
