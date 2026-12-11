"""grep over a small lake: the output of each option, and the page prefilter against a full scan."""

from __future__ import annotations

import random

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lakegen.retrieval.grep import GrepUsageError, LakeGrep, parse_command
from lakegen.retrieval.grep import scan as grep_scan


@pytest.fixture(scope="module")
def lake(tmp_path_factory):
    folder = tmp_path_factory.mktemp("lake")
    pl.DataFrame(
        {
            "Borough": ["Brooklyn", "Queens", None, "BROOKLYN", "Bronx"],
            "Note": ["bus lane on 5th", "a|b", "Brooklyn Bridge (east)", "x+y", "no"],
            "Year": [2019, 2020, 2019, 2021, 2019],
            "Share": [0.5, 0.25, 2019.0, 1.0, 0.0],
        }
    ).write_parquet(folder / "streets.parquet")
    pl.DataFrame(
        {
            "name": ["P.S. 12", "PS 99", "Kelvin K", "café latte"],
            "bus lane": ["yes", "no", "yes", None],
        }
    ).write_parquet(folder / "schools.parquet")
    return LakeGrep(folder, workers=2)


def run(lake, text):
    return lake.run(parse_command(text))


@pytest.mark.parametrize(
    ("text", "output"),
    [
        (
            "grep -i brooklyn *.parquet",
            "streets.parquet:Borough=Brooklyn\n"
            "streets.parquet:Note=Brooklyn Bridge (east)\n"
            "streets.parquet:Borough=BROOKLYN",
        ),
        # Line 1 is the header: a column name matches like a cell.
        ("grep -c -i 'bus lane' *", "schools.parquet:1\nstreets.parquet:1"),
        ("grep -n 'a|b' streets.parquet", "3:Note=a|b"),
        ("grep -l Queens .", "streets.parquet"),
        ("grep -L Queens -r .", "schools.parquet"),
        ("grep -on -i 'b[a-z]*n' streets.parquet", "2:Brooklyn\n4:Brooklyn\n5:BROOKLYN\n6:Bron"),
        # Integers are searched as their digits; the float 2019.0 is not.
        (
            "grep -n 2019 *.parquet",
            "streets.parquet:2:Year=2019\nstreets.parquet:4:Year=2019\nstreets.parquet:6:Year=2019",
        ),
        ("grep -c -v 2019 streets.parquet", "3"),
        ("grep -n -v -i -e brooklyn -e 20 streets.parquet", "1:Borough,Note,Year,Share"),
        ("grep -w -n PS *.parquet", "schools.parquet:3:name=PS 99"),
        ("grep -x -c yes schools.parquet", "2"),
        ("grep -m1 -n -i brooklyn streets.parquet", "2:Borough=Brooklyn"),
        ("grep -h -i -e queens -e bronx *.parquet", "Borough=Queens\nBorough=Bronx"),
        (
            "grep -F -n 'x+y' streets.parquet nope.parquet",
            "grep: nope.parquet: No such file or directory\n5:Note=x+y",
        ),
        ("grep -q Queens *.parquet", ""),
    ],
)
def test_output_is_what_grep_prints(lake, text, output):
    assert run(lake, text).output() == output


def test_what_each_alternative_matched_is_reported(lake):
    streets = run(lake, "grep -c -i -E 'brooklyn|queens|year|ferry' streets.parquet").files[0]
    # brooklyn: three cells; queens: one; year: the column name; ferry: nothing.
    assert streets.terms == [3, 1, 1, 0]
    assert streets.lines == 5
    assert streets.columns == {"Borough": 3, "Note": 1}


def test_exit_status_follows_grep(lake):
    assert run(lake, "grep Queens *.parquet").exit_status == 0
    assert run(lake, "grep Staten *.parquet").exit_status == 1
    assert run(lake, "grep Staten nope.parquet").exit_status == 2


def test_an_invalid_regex_is_a_usage_error(lake):
    with pytest.raises(GrepUsageError, match="invalid pattern"):
        run(lake, "grep -E '(' *.parquet")
    with pytest.raises(GrepUsageError, match="invalid pattern"):
        run(lake, "grep -E '(' nope.parquet")


def test_output_is_cut_with_a_note(lake):
    short = LakeGrep(lake.table_dir, workers=1, output_lines=2)
    assert run(short, "grep -i -e brooklyn -e bronx streets.parquet").output().splitlines() == [
        "Borough=Brooklyn",
        "Note=Brooklyn Bridge (east)",
        "[2 more selected lines not shown]",
    ]


def _words(rng, count):
    stock = [
        "Brooklyn",
        "brooklyn",
        "Queens",
        "bus lane",
        "BUS LANE",
        "ferry",
        "2019",
        "café",
        "Kelvin",
    ]
    return [
        " ".join(rng.choices(stock, k=rng.randint(1, 3))) if rng.random() > 0.1 else None
        for _ in range(count)
    ]


@pytest.mark.parametrize("writer", ["polars", "pyarrow-v1", "pyarrow-v2-plain"])
def test_page_prefilter_selects_what_a_full_scan_selects(tmp_path, writer):
    """Several row groups, dictionary and plain chunks, both page versions: same lines either way."""
    rng = random.Random(7)
    rows = 6000
    table = pa.table(
        {
            "low": pa.array(_words(rng, rows)),  # few distinct values: dictionary pages
            "high": pa.array(
                [
                    f"{value} #{index}" if value else None
                    for index, value in enumerate(_words(rng, rows))
                ]
            ),
            "number": pa.array([rng.randint(1990, 2030) for _ in range(rows)]),
        }
    )
    path = tmp_path / "t.parquet"
    if writer == "polars":
        pl.from_arrow(table).write_parquet(path, row_group_size=1000, compression="zstd")
    else:
        pq.write_table(
            table,
            path,
            row_group_size=1000,
            compression="snappy",
            data_page_version="1.0" if writer == "pyarrow-v1" else "2.0",
            use_dictionary=writer == "pyarrow-v1",
            data_page_size=4096,
        )
    lake = LakeGrep(tmp_path, workers=1)
    commands = [
        "grep -c -i -w brooklyn t.parquet",
        "grep -c 'bus lane' t.parquet",
        "grep -c -E 'Queens|ferry #1' t.parquet",
        "grep -c -i kelvin t.parquet",
        "grep -c 2019 t.parquet",
        "grep -c -v -i brooklyn t.parquet",
        "grep -c 'Staten Island' t.parquet",
    ]
    with_prefilter = [run(lake, text).output() for text in commands]
    reference = LakeGrep(tmp_path, workers=1, prefilter=False)
    full_scan = [run(reference, text).output() for text in commands]
    assert with_prefilter == full_scan
    assert with_prefilter[-1] == "0"
    assert int(with_prefilter[0]) > 0


def test_ranges_cover_every_row_group(tmp_path):
    path = tmp_path / "t.parquet"
    pl.DataFrame({"a": [str(i) * 50 for i in range(5000)]}).write_parquet(path, row_group_size=500)
    ranges = grep_scan.plan(str(path), 4096)
    assert len(ranges) > 1
    assert ranges[0][0] == 0
    assert all(left[1] == right[0] for left, right in zip(ranges, ranges[1:], strict=False))
    assert ranges[-1][1] == pq.ParquetFile(path).metadata.num_row_groups
    assert grep_scan.plan(str(tmp_path / "missing.parquet"), 4096) is None
