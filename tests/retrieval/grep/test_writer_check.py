"""The grep writer's check: a command is counted before retrieval, and the search reuses the count.

Also the grep wording of the next round's hints and the per-process layout of a lake.
"""

from __future__ import annotations

import polars as pl
import pytest

from lakegen.config.retrieval import RetrievalConfig, RetrievalMode
from lakegen.llm.prompts import PromptManager
from lakegen.pipeline.discovery.keywords import (
    GREP_EMPTY_FEEDBACK,
    GrepCommandCheck,
    grep_command_count,
    tried_terms,
)
from lakegen.pipeline.evidence.candidates import rejection_feedback_hint
from lakegen.retrieval.grep import LakeGrep
from lakegen.retrieval.grep import lake as grep_lake
from lakegen.retrieval.modes import grep as grep_mode
from lakegen.retrieval.modes.grep import GrepCount, GrepRetriever, grep_counter


@pytest.fixture
def lake_dir(tmp_path):
    pl.DataFrame({"Borough": ["Brooklyn", "Queens", "Bronx"], "trees": [4, 7, 1]}).write_parquet(
        tmp_path / "street_trees.parquet"
    )
    pl.DataFrame({"school": ["PS 12", "PS 99"], "borough": ["Queens", "Queens"]}).write_parquet(
        tmp_path / "schools.parquet"
    )
    grep_mode._COUNTS.clear()
    return tmp_path


CONFIG = RetrievalConfig(mode=RetrievalMode.GREP, scan_workers=1)


def test_counter_reports_tables_and_each_terms_files(lake_dir):
    count = grep_counter(CONFIG, lake_dir)(["grep -i -E 'queens|trees|staten' *.parquet"])

    assert count.searched == 2
    assert count.tables == 2
    # queens: both files; trees: one column name; staten: nothing.
    assert [files for _term, files in count.terms] == [2, 1, 0]


def test_retrieval_reuses_the_checked_count(lake_dir, monkeypatch):
    calls = []
    real_run = LakeGrep.run

    def counting_run(self, command):
        calls.append(command.text)
        return real_run(self, command)

    monkeypatch.setattr(LakeGrep, "run", counting_run)
    command = "grep -i -E 'queens|trees' *.parquet"
    grep_counter(CONFIG, lake_dir)([command])
    # A run builds a new retriever for every search: the count must survive that.
    hits = GrepRetriever(CONFIG, lake_dir, lambda stem: None).retrieve(command, top_k=5)

    assert calls == [command]
    assert [hit.document["resource_id"] for hit in hits] == ["street_trees", "schools"]


def test_check_lets_a_command_that_finds_tables_through_and_logs_its_counts(lake_dir):
    check = GrepCommandCheck(3, count=grep_counter(CONFIG, lake_dir))

    assert check.review(["grep -i -E 'queens|staten' *.parquet"]) is None
    entry = check.log[0]
    assert entry["outcome"] == "matched"
    assert entry["tables"] == 2
    assert [files for _term, files in entry["terms"]] == [2, 0]


def test_check_sends_a_command_that_finds_nothing_back(lake_dir):
    check = GrepCommandCheck(3, count=grep_counter(CONFIG, lake_dir))

    feedback = check.review(["grep -i -E 'staten island|ferry' *.parquet"])

    assert feedback == GREP_EMPTY_FEEDBACK["tables"].format(searched=2, left=2)
    assert check.log[0]["outcome"] == "empty"
    assert not check.exhausted


def test_check_refuses_a_regex_the_engine_rejects(lake_dir):
    check = GrepCommandCheck(3, count=grep_counter(CONFIG, lake_dir))

    feedback = check.review(["grep -E '(' *.parquet"])

    assert feedback.startswith("The command was not run: ")
    assert "invalid pattern" in feedback
    assert check.log[0]["outcome"] == "refused"


def test_check_goes_on_when_the_tries_are_spent(lake_dir):
    check = GrepCommandCheck(2, count=grep_counter(CONFIG, lake_dir))

    assert check.review(["grep ferry *.parquet"]) is not None
    assert check.review(["grep -E 'ferry|staten' *.parquet"]) is None
    assert check.exhausted
    assert [entry["outcome"] for entry in check.log] == ["empty", "empty"]


def test_check_lets_a_command_through_when_the_count_fails():
    def broken(_command):
        raise OSError("disk gone")

    check = GrepCommandCheck(3, count=broken)

    assert check.review(["grep Queens *.parquet"]) is None
    assert check.log == [{"keywords": ["grep Queens *.parquet"], "outcome": "unchecked"}]


def test_check_without_a_count_reads_the_syntax_only():
    check = GrepCommandCheck(5)

    assert check.review(["grep Queens *.parquet"]) is None
    assert check.review(["grep Queens *.parquet | head"]).startswith("The command was not run")
    assert check.review([]).startswith("The command was not run: the answer holds no grep command")


def test_count_is_built_only_for_grep_with_a_table_directory(lake_dir):
    assert grep_command_count(CONFIG, lake_dir) is not None
    assert grep_command_count(CONFIG, None) is None
    assert grep_command_count(RetrievalConfig(mode=RetrievalMode.KEYWORD), lake_dir) is None


def test_count_type_is_what_the_check_reads():
    check = GrepCommandCheck(3, count=lambda _c: GrepCount(searched=5, tables=0, terms=(("x", 0),)))

    assert check.review(["grep x *.parquet"]) == GREP_EMPTY_FEEDBACK["tables"].format(
        searched=5, left=2
    )


def test_rejection_hint_speaks_of_a_grep_command_in_grep_mode():
    keyword_hint = rejection_feedback_hint("no sensor table", [])
    grep_hint = rejection_feedback_hint("no sensor table", [], grep_command=True)
    grep_kept = rejection_feedback_hint("no sensor table", ["a.parquet"], grep_command=True)

    assert "Generate completely different keywords" in keyword_hint
    assert "keyword" not in grep_hint
    assert "different grep search" in grep_hint
    assert "keyword" not in grep_kept
    assert "only what is still missing" in grep_kept


def test_tried_commands_go_one_per_line_in_the_prompt():
    commands = ["grep -i -E 'a|b, c' *.parquet", "grep -w PS *.parquet"]
    listed = tried_terms(commands, grep_command=True)
    prompt = PromptManager().render(
        "grep_command", "user_prompt", question="q", catalog="uk", avoid_keywords_str=listed
    )

    assert tried_terms(["bus", "lane"]) == "bus, lane"
    assert listed == "- grep -i -E 'a|b, c' *.parquet\n- grep -w PS *.parquet"
    assert "do not repeat them:\n- grep -i -E 'a|b, c' *.parquet\n- grep -w PS *.parquet" in prompt


def test_a_lakes_layout_is_planned_once_per_process(lake_dir, monkeypatch):
    plans = []
    real = grep_lake.cell_scan.run

    def recording(target, *args, **kwargs):
        if target.endswith(":plan"):
            plans.append(target)
        return real(target, *args, **kwargs)

    monkeypatch.setattr(grep_lake.cell_scan, "run", recording)
    first = LakeGrep(lake_dir, workers=1)._layout()
    second = LakeGrep(lake_dir, workers=1)._layout()
    pl.DataFrame({"x": ["new"]}).write_parquet(lake_dir / "added.parquet")
    third = LakeGrep(lake_dir, workers=1)._layout()

    assert first == second
    assert "added.parquet" in third
    assert len(plans) == 2
