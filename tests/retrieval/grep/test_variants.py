"""The grep variants: the catalogue alone, catalogue and files together, and catalogue then files."""

from __future__ import annotations

import polars as pl
import pytest

from lakegen.config.retrieval import RetrievalConfig, RetrievalMode
from lakegen.llm.prompts import PromptManager
from lakegen.pipeline.discovery.keywords import (
    GREP_EMPTY_FEEDBACK,
    GrepCommandCheck,
    _grep_two_commands,
    grep_command_count,
)
from lakegen.retrieval.grep.catalogue import LakeCatalogue, catalogue_line, load_catalogue
from lakegen.retrieval.modes import grep as grep_mode
from lakegen.retrieval.modes.grep import GrepRetriever, grep_counter

CATALOGUE_TEXT = {
    "noise_a": "Sonómetro calle Cádiz · Nivel de ruido del barrio de Ruzafa · medio ambiente",
    "noise_b": "Sonómetro calle Sueca · Nivel de ruido del barrio de Ruzafa · medio ambiente",
    "budget": "Presupuesto municipal · Gastos por programa",
    "streets": "Callejero · Calles de la ciudad",
}


@pytest.fixture
def lake_dir(tmp_path):
    pl.DataFrame({"fecha": ["2024-01"], "laeq": [61]}).write_parquet(tmp_path / "noise_a.parquet")
    pl.DataFrame({"fecha": ["2024-02"], "laeq": [58]}).write_parquet(tmp_path / "noise_b.parquet")
    pl.DataFrame({"programa": ["Ruido urbano"], "importe": [10]}).write_parquet(
        tmp_path / "budget.parquet"
    )
    pl.DataFrame({"calle": ["Cádiz", "Sueca", "Ruzafa"]}).write_parquet(
        tmp_path / "streets.parquet"
    )
    grep_mode._COUNTS.clear()
    return tmp_path


@pytest.fixture
def catalogue():
    names = tuple(sorted(f"{stem}.parquet" for stem in CATALOGUE_TEXT))
    return LakeCatalogue(names, tuple(CATALOGUE_TEXT[n.removesuffix(".parquet")] for n in names))


def config(mode):
    return RetrievalConfig(mode=mode, scan_workers=1)


def retriever(mode, lake_dir, catalogue):
    return GrepRetriever(config(mode), lake_dir, lambda stem: None, catalogue=catalogue)


def ranked(hits):
    return [hit.document["resource_id"] for hit in hits]


def test_catalogue_line_is_plain_text_of_the_catalogue_fields():
    document = {
        "title": "Road safety",
        "description": "<p>Accidents &amp; casualties</p>\n<div>by year</div>",
        "tags": "['transport', 'roads']",
        "publisher": "DfT",
        "columns.name": ["year"],
    }

    assert (
        catalogue_line(document)
        == "Road safety · Accidents & casualties by year · transport, roads · DfT"
    )
    assert catalogue_line(None) == ""


def test_load_catalogue_gives_every_file_its_documents_line(tmp_path):
    for stem in ("a", "b"):
        pl.DataFrame({"x": [1]}).write_parquet(tmp_path / f"{stem}.parquet")

    class Solr:
        core, base_url = "test-core-load", "http://x"

        def iter_documents(self, **_kwargs):
            yield {"resource_id": "a", "title": "Air quality", "description": "PM10"}

    found = load_catalogue(Solr(), tmp_path)

    assert found.names == ("a.parquet", "b.parquet")
    assert found.lines == ("Air quality · PM10", "")


def test_catalogue_mode_finds_tables_by_what_their_entries_say(lake_dir, catalogue):
    hits = retriever(RetrievalMode.GREP_CATALOGUE, lake_dir, catalogue).retrieve(
        ["grep -i -E 'ruido|Ruzafa|Cádiz' catalogue.txt"], top_k=5
    )

    # noise_a holds all three; noise_b two; budget none (its "Ruido" is in a cell, not the entry).
    assert ranked(hits) == ["noise_a", "noise_b"]
    assert hits[0].document["grep_evidence"]["source"] == "catalogue"


def test_tables_mode_sees_cells_not_entries(lake_dir, catalogue):
    hits = retriever(RetrievalMode.GREP, lake_dir, None).retrieve(
        ["grep -i -E 'ruido|Ruzafa' *.parquet"], top_k=5
    )

    assert ranked(hits) == ["budget", "streets"]


def test_combined_mode_counts_entry_and_cells_as_one_table(lake_dir, catalogue):
    hits = retriever(RetrievalMode.GREP_COMBINED, lake_dir, catalogue).retrieve(
        ["grep -i -E 'ruido|Cádiz|laeq' *.parquet"], top_k=5
    )

    # noise_a: ruido and Cádiz in its entry, laeq a column name: all three terms.
    assert ranked(hits)[0] == "noise_a"
    assert set(ranked(hits)) == {"noise_a", "noise_b", "budget", "streets"}
    evidence = hits[0].document["grep_evidence"]
    assert set(evidence["catalogue_terms"]) == {"(?i)ruido", "(?i)Cádiz"}
    assert evidence["terms"] == {"(?i)laeq": 1}


def test_two_step_ranks_the_catalogues_tables_by_their_files_then_fills_from_the_lake(
    lake_dir, catalogue
):
    two = retriever(RetrievalMode.GREP_TWO_STEP, lake_dir, catalogue)
    commands = ["grep -i ruido catalogue.txt", "grep -i -E '2024-02|Cádiz' *.parquet"]

    hits = two.retrieve(commands, top_k=4)

    # The catalogue picks noise_a and noise_b; noise_b's file holds 2024-02, so it leads.
    # Fewer than 4 picked: the files of the rest of the lake fill, streets (Cádiz) only.
    assert ranked(hits) == ["noise_b", "noise_a", "streets"]
    assert [h.document["grep_evidence"]["step"] for h in hits] == ["catalogue", "catalogue", "lake"]
    assert ranked(two.retrieve(commands, top_k=1)) == ["noise_b"]


def test_two_step_adds_the_files_score_to_the_catalogues(lake_dir, catalogue):
    two = retriever(RetrievalMode.GREP_TWO_STEP, lake_dir, catalogue)
    commands = ["grep -i -E 'ruido|Cádiz' catalogue.txt", "grep 2024-02 *.parquet"]

    hits = two.retrieve(commands, top_k=2)

    # noise_a's entry holds both catalogue terms; noise_b's only the common one, plus the
    # date in its file: the entry's rare term weighs more than the file's match.
    assert ranked(hits) == ["noise_a", "noise_b"]


def test_two_step_needs_both_commands(lake_dir, catalogue):
    two = retriever(RetrievalMode.GREP_TWO_STEP, lake_dir, catalogue)

    assert two.retrieve(["grep -i ruido catalogue.txt"], top_k=5) == []


def test_counters_count_what_each_mode_searches_first(lake_dir, catalogue):
    def count(mode, commands):
        found = grep_counter(config(mode), lake_dir, catalogue)(commands)
        return found.tables, [files for _term, files in found.terms]

    assert count(RetrievalMode.GREP_CATALOGUE, ["grep -i -E 'ruido|calles' catalogue.txt"]) == (
        3,
        [2, 1],
    )
    assert count(RetrievalMode.GREP_COMBINED, ["grep -i -E 'ruido|Sueca' *.parquet"]) == (4, [3, 2])
    assert count(
        RetrievalMode.GREP_TWO_STEP, ["grep -i presupuesto catalogue.txt", "grep x *.parquet"]
    ) == (1, [1])


def test_two_commands_are_read_after_their_markers():
    answer = (
        'Thinking done.\nCATALOGUE_GREP: `grep -i -E "ruido|Ruzafa" catalogue.txt`\n'
        "TABLES_GREP:\n```bash\ngrep -i -E 'Cádiz|Sueca' *.parquet\n```"
    )

    assert _grep_two_commands(answer) == [
        'grep -i -E "ruido|Ruzafa" catalogue.txt',
        "grep -i -E 'Cádiz|Sueca' *.parquet",
    ]
    assert _grep_two_commands("CATALOGUE_GREP: grep -i ruido catalogue.txt") == []


def test_two_step_check_refuses_one_command_and_an_empty_catalogue(lake_dir, catalogue):
    count = grep_counter(config(RetrievalMode.GREP_TWO_STEP), lake_dir, catalogue)
    check = GrepCommandCheck(4, count=count, source="two_step")

    missing = check.review(["grep -i ruido catalogue.txt"])
    empty = check.review(["grep -i autobus catalogue.txt", "grep x *.parquet"])
    accepted = check.review(["grep -i ruido catalogue.txt", "grep x *.parquet"])

    assert missing.startswith("The commands were not run: the answer must hold both")
    assert empty == GREP_EMPTY_FEEDBACK["two_step"].format(searched=4, left=2)
    assert accepted is None
    assert [e["outcome"] for e in check.log] == ["refused", "empty", "matched"]


def test_catalogue_check_reports_an_empty_catalogue_search(lake_dir, catalogue):
    count = grep_counter(config(RetrievalMode.GREP_CATALOGUE), lake_dir, catalogue)
    check = GrepCommandCheck(3, count=count, source="catalogue")

    assert check.review(["grep -i autobus catalogue.txt"]) == GREP_EMPTY_FEEDBACK[
        "catalogue"
    ].format(searched=4, left=2)


def test_catalogue_modes_need_solr_for_their_count(lake_dir):
    assert grep_command_count(config(RetrievalMode.GREP_CATALOGUE), lake_dir) is None
    assert grep_command_count(config(RetrievalMode.GREP), lake_dir) is not None


@pytest.mark.parametrize(
    ("mode", "group"),
    [
        (RetrievalMode.GREP, "grep_command"),
        (RetrievalMode.GREP_CATALOGUE, "grep_catalogue"),
        (RetrievalMode.GREP_COMBINED, "grep_combined"),
        (RetrievalMode.GREP_TWO_STEP, "grep_two_step"),
    ],
)
def test_every_grep_mode_has_its_prompt(mode, group):
    from lakegen.pipeline.discovery.keywords import GREP_PROMPTS

    assert GREP_PROMPTS[mode.grep_source] == group
    manager = PromptManager()
    system = manager.render(group, "system_prompt")
    user = manager.render(group, "user_prompt", question="q?", catalog="Valencia")
    assert "grep" in system and "q?" in user
    assert mode.writes_grep_command and mode.requires_table_dir
