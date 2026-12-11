"""search_title: the title OrQA's Solr cores and LakeGen's DuckDB catalogue index a table under."""

import pytest

from lakegen.utils.naming import search_title


@pytest.mark.parametrize(
    ("title", "resource_name", "expected"),
    [
        # A file of a dataset that holds one file per period keeps its period.
        (
            "Dataset: IPO payments",
            "2023 January Return",
            "Dataset: IPO payments 2023 January Return",
        ),
        # A name that repeats the title adds only its rest.
        (
            "HMRC prompt payment data",
            "HMRC prompt payment data - April 2018 to March 2019",
            "HMRC prompt payment data April 2018 to March 2019",
        ),
        # A name that is only a format, or only format and filler words, is dropped.
        ("Abstraction Licensing", "CSV", "Abstraction Licensing"),
        ("Abstraction Licensing", "CSV Download", "Abstraction Licensing"),
        # A name the title already contains is dropped.
        ("Belfast City Parks", "City Parks", "Belfast City Parks"),
        # The extension goes, the name stays.
        (
            "Habitat point records",
            "1997-MNCR-east-Anglesey-littoral-survey.csv",
            "Habitat point records 1997-MNCR-east-Anglesey-littoral-survey",
        ),
        # No name of its own: the title exactly as given, whitespace included.
        ("Trees  of Paris", "", "Trees  of Paris"),
        ("Trees  of Paris", None, "Trees  of Paris"),
        # No title: the name.
        ("", "Commuter stations", "Commuter stations"),
        (None, "CSV", "CSV"),
    ],
)
def test_search_title(title, resource_name, expected):
    assert search_title(title, resource_name) == expected
