"""The load-size estimate (OrQA's ``estimate_load_bytes``) and the rule that refuses a table over a
limit: a few thousand rows are read to estimate, never the whole table."""

import pandas as pd
import pyarrow.parquet as pq
import pytest

from lakegen.utils import table_io
from lakegen.utils.table_io import (
    CSV_FRAME_PER_FILE_BYTE,
    GB,
    LOAD_PEAK_FACTOR,
    SAMPLE_ROWS,
    estimate_load_bytes,
    too_large,
)


@pytest.fixture(autouse=True)
def _no_cached_estimates(monkeypatch):
    monkeypatch.setattr(table_io, "_LOAD_ESTIMATES", {})


def _parquet(tmp_path, rows, name="t.parquet"):
    path = tmp_path / name
    pd.DataFrame({"id": range(rows), "v": [f"value {i}" for i in range(rows)]}).to_parquet(
        path, row_group_size=10_000
    )
    return path


def test_a_parquet_estimate_scales_the_first_rows_to_the_row_count(tmp_path):
    path = _parquet(tmp_path, 50_000)
    head = next(pq.ParquetFile(path).iter_batches(batch_size=SAMPLE_ROWS)).to_pandas()
    per_row = head.memory_usage(deep=True).sum() / len(head)

    assert estimate_load_bytes(path) == int(per_row * 50_000 * LOAD_PEAK_FACTOR)


def test_estimating_never_reads_the_whole_table(tmp_path, monkeypatch):
    path = _parquet(tmp_path, 50_000)

    def whole(*_args, **_kwargs):
        raise AssertionError("read the whole table")

    monkeypatch.setattr(pd, "read_parquet", whole)
    monkeypatch.setattr(pq, "read_table", whole)
    monkeypatch.setattr(pq.ParquetFile, "read", whole)

    assert estimate_load_bytes(path) > 0


def test_a_csv_estimate_is_its_file_size_times_the_factors(tmp_path):
    path = tmp_path / "t.csv"
    pd.DataFrame({"id": range(100)}).to_csv(path, index=False)

    expected = int(path.stat().st_size * CSV_FRAME_PER_FILE_BYTE * LOAD_PEAK_FACTOR)
    assert estimate_load_bytes(path) == expected


def test_a_parquet_table_without_rows_costs_nothing(tmp_path):
    path = tmp_path / "empty.parquet"
    pd.DataFrame({"id": pd.Series([], dtype="int64")}).to_parquet(path)

    assert estimate_load_bytes(path) == 0


def test_an_unreadable_or_missing_table_has_no_estimate_and_is_never_refused(tmp_path):
    broken = tmp_path / "broken.parquet"
    broken.write_bytes(b"not a parquet file")

    assert estimate_load_bytes(broken) is None
    assert estimate_load_bytes(tmp_path / "missing.parquet") is None
    assert too_large(broken, 1e-9) is None


def test_estimates_are_cached_per_version_of_the_file(tmp_path, monkeypatch):
    path = _parquet(tmp_path, 2_000)
    estimated = []
    uncached = table_io._estimate_load_bytes

    def counting(table_path, file_size):
        estimated.append(table_path)
        return uncached(table_path, file_size)

    monkeypatch.setattr(table_io, "_estimate_load_bytes", counting)
    first = estimate_load_bytes(path)

    assert estimate_load_bytes(path) == first
    assert estimate_load_bytes(str(path)) == first
    assert len(estimated) == 1
    _parquet(tmp_path, 4_000)  # the same file, rewritten: another size and modification time
    assert estimate_load_bytes(path) > first
    assert len(estimated) == 2


def test_without_a_limit_nothing_is_estimated(tmp_path, monkeypatch):
    def estimate(_path):
        raise AssertionError("estimated without a limit")

    monkeypatch.setattr(table_io, "estimate_load_bytes", estimate)

    assert too_large(_parquet(tmp_path, 10), None) is None


def test_a_table_over_the_limit_is_refused_with_its_estimate_and_the_limit(tmp_path, monkeypatch):
    path = _parquet(tmp_path, 10)
    monkeypatch.setattr(table_io, "estimate_load_bytes", lambda _path: int(40.04 * GB))

    refusal = too_large(path, 16.0, name="big.parquet")

    assert refusal.name == "big.parquet" and refusal.limit_bytes == 16 * GB
    assert refusal.message == (
        "Table big.parquet is too large to load in this environment (~40.0 GB estimated, "
        "limit 16 GB); answer from the other selected tables or report that the question "
        "cannot be answered from them."
    )
    assert too_large(path, 16.0).name == "t.parquet"
    assert too_large(path, 41.0) is None
