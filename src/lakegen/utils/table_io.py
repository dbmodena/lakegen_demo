"""Readers of the lake's table files, CSV and Parquet: whole, sampled, in chunks, or just the footer.

Also what reading one whole would cost in memory (``estimate_load_bytes``), and the rule that
refuses a table over a limit (``too_large``) before anything reads it whole.
"""

import logging
import threading
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

SUPPORTED_TABLE_SUFFIXES = {".csv", ".parquet", ".pq"}
PARQUET_SUFFIXES = {".parquet", ".pq"}

GB = 1024**3
# The load-size estimate is OrQA's (orqa.utils.memory_guard.estimate_load_bytes), calibrated on
# the NYC lake. The peak of a whole read over the frame it yields: Arrow's buffers and the pandas
# frame coexist during the conversion (measured 1.54 and 1.47 on two NYC tables).
LOAD_PEAK_FACTOR = 1.6
# Rows decoded to measure a parquet table's memory per row. The footer cannot say:
# dictionary-encoded text is several times smaller in the file than decoded.
SAMPLE_ROWS = 20_000
# A CSV's frame per byte of file (text and numbers parsed from text).
CSV_FRAME_PER_FILE_BYTE = 2.0


def is_supported_table(path: str | Path) -> bool:
    """Whether the file has a table suffix (CSV or Parquet), whatever its case."""
    return Path(path).suffix.casefold() in SUPPORTED_TABLE_SUFFIXES


def list_table_files(table_dir: str | Path) -> list[str]:
    """The sorted names of the table files in a folder; empty when it is not a folder."""
    path = Path(table_dir)
    if not path.is_dir():
        return []
    return sorted(
        entry.name for entry in path.iterdir() if entry.is_file() and is_supported_table(entry)
    )


def detect_csv_separator(path: str | Path) -> str:
    """``;`` when the CSV's first line has more semicolons than commas, else ``,`` (also when unreadable)."""
    try:
        with Path(path).open("r", encoding="utf-8", errors="ignore") as csv_file:
            first_line = csv_file.readline()
        if first_line.count(";") > first_line.count(","):
            return ";"
    except OSError:
        pass
    return ","


def read_table(
    path: str | Path,
    *,
    nrows: int | None = None,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Read a CSV or Parquet table, or its first rows.

    Args:
        path: The table file.
        nrows: How many rows to read from the top; None reads them all.
        columns: The columns to read; None reads them all.

    Returns:
        The table.

    Raises:
        ValueError: The file is neither CSV nor Parquet.
    """
    table_path = Path(path)
    suffix = table_path.suffix.casefold()

    if suffix in PARQUET_SUFFIXES:
        if nrows is None:
            return pd.read_parquet(table_path, columns=columns)
        parquet_file = pq.ParquetFile(table_path)
        batches = parquet_file.iter_batches(
            batch_size=max(1, nrows),
            columns=list(columns) if columns is not None else None,
        )
        first_batch = next(batches, None)
        if first_batch is None:
            schema_columns = list(columns) if columns is not None else parquet_file.schema.names
            return pd.DataFrame(columns=schema_columns)
        return first_batch.to_pandas().head(nrows)

    if suffix == ".csv":
        return pd.read_csv(
            table_path,
            sep=detect_csv_separator(table_path),
            nrows=nrows,
            usecols=list(columns) if columns is not None else None,
            low_memory=False,
        )

    raise ValueError(f"Unsupported table format: {table_path.suffix or '<none>'}")


def table_row_count(path: str | Path) -> int | None:
    """Return an inexpensive exact row count when the file format provides one."""
    table_path = Path(path)
    if table_path.suffix.casefold() in PARQUET_SUFFIXES:
        return pq.ParquetFile(table_path).metadata.num_rows
    return None


_NUMERIC_PHYSICAL_TYPES = {"INT32", "INT64", "FLOAT", "DOUBLE"}


@dataclass(frozen=True)
class TableProfile:
    """Whole-table facts a row sample cannot show, read from the file's metadata (no data scanned).

    A random sample of a column that numbers the table's rows (1..N) is no longer consecutive, so
    the sample alone cannot tell it from a real identifier. The footer still holds the column's
    minimum, maximum and null count over ALL rows, which can.

    Attributes:
        rows: The table's row count.
        ranges: Numeric column -> (min, max, null count) across every row group; a column is
            listed only when every row group carries min/max and null-count statistics.
    """

    rows: int
    ranges: Mapping[str, tuple[float, float, int]]


def read_profile(path: str | Path) -> TableProfile | None:
    """The table's row count and numeric column ranges from its parquet footer.

    None for a CSV (nothing cheap to read) and for an unreadable footer; never raises. Nested
    schemas get the row count only.

    Args:
        path: The table file.

    Returns:
        The profile, or None.
    """
    table_path = Path(path)
    if table_path.suffix.casefold() not in PARQUET_SUFFIXES:
        return None
    try:
        parquet_file = pq.ParquetFile(table_path)
        metadata = parquet_file.metadata
        names = parquet_file.schema_arrow.names
        ranges: dict[str, tuple[float, float, int]] = {}
        if len(names) == metadata.num_columns:  # flat schema: leaf column j is top-level column j
            for index, name in enumerate(names):
                low = high = None
                nulls = 0
                for group in range(metadata.num_row_groups):
                    stats = metadata.row_group(group).column(index).statistics
                    if (
                        stats is None
                        or not stats.has_min_max
                        or not stats.has_null_count
                        or stats.physical_type not in _NUMERIC_PHYSICAL_TYPES
                    ):
                        low = None
                        break
                    low = stats.min if low is None else min(low, stats.min)
                    high = stats.max if high is None else max(high, stats.max)
                    nulls += stats.null_count
                if low is not None and high is not None:
                    ranges[str(name)] = (low, high, nulls)
        return TableProfile(rows=metadata.num_rows, ranges=ranges)
    except Exception:  # noqa: BLE001 - a footer we cannot read only costs the optional check
        logger.debug("no profile for %s: unreadable parquet footer", table_path, exc_info=True)
        return None


def read_table_sample(
    path: str | Path,
    max_rows: int,
    *,
    columns: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, int | None]:
    """Return ``(frame, total_rows)`` with at most ``max_rows`` rows, without loading a huge table.

    The whole table when it fits. Otherwise a parquet file with several row groups is sampled from
    row groups spaced evenly through the file (sorted data is not read from the top only, and only
    those groups are decoded); a single-row-group parquet file or a CSV can only be read from the
    top, so its first ``max_rows`` rows come back. ``total_rows`` is None when the format does not
    report it cheaply (CSV).

    Args:
        path: The table file.
        max_rows: The most rows to return (at least 1).
        columns: The columns to read; None reads them all.

    Returns:
        The sample and the table's row count.
    """
    table_path = Path(path)
    max_rows = max(1, int(max_rows))
    total = table_row_count(table_path)
    if total is not None and total <= max_rows:
        return read_table(table_path, columns=columns), total
    if table_path.suffix.casefold() in PARQUET_SUFFIXES:
        parquet_file = pq.ParquetFile(table_path)
        groups = parquet_file.num_row_groups
        if groups > 1:
            rows_per_group = max(1, (total or max_rows) // groups)
            wanted = min(groups, max(1, -(-max_rows // rows_per_group)))
            if wanted == 1:
                picked = [groups // 2]
            else:  # spaced so that both the first and the last row group are included
                picked = sorted({round(i * (groups - 1) / (wanted - 1)) for i in range(wanted)})
            frame = parquet_file.read_row_groups(
                picked, columns=list(columns) if columns is not None else None
            ).to_pandas()
            if len(frame) > max_rows:
                frame = frame.sample(max_rows, random_state=0).reset_index(drop=True)
            return frame, total
    return read_table(table_path, nrows=max_rows, columns=columns), total


def iter_table_chunks(
    path: str | Path,
    *,
    columns: Sequence[str] | None = None,
    chunk_rows: int = 100_000,
) -> Iterator[pd.DataFrame]:
    """Read a CSV or Parquet table in chunks of rows.

    Args:
        path: The table file.
        columns: The columns to read; None reads them all.
        chunk_rows: The rows per chunk.

    Yields:
        The chunks, in file order.

    Raises:
        ValueError: The file is neither CSV nor Parquet.
    """
    table_path = Path(path)
    suffix = table_path.suffix.casefold()

    if suffix in PARQUET_SUFFIXES:
        parquet_file = pq.ParquetFile(table_path)
        for batch in parquet_file.iter_batches(
            batch_size=chunk_rows,
            columns=list(columns) if columns is not None else None,
        ):
            yield batch.to_pandas()
        return

    if suffix == ".csv":
        yield from pd.read_csv(
            table_path,
            sep=detect_csv_separator(table_path),
            usecols=list(columns) if columns is not None else None,
            chunksize=chunk_rows,
            low_memory=False,
        )
        return

    raise ValueError(f"Unsupported table format: {table_path.suffix or '<none>'}")


def table_load_command(path: str | Path) -> str:
    """The pandas expression that loads the table, for generated code.

    Args:
        path: The table file.

    Returns:
        ``pd.read_parquet(...)`` or ``pd.read_csv(..., sep=...)``.

    Raises:
        ValueError: The file is neither CSV nor Parquet.
    """
    table_path = Path(path)
    quoted_path = repr(str(table_path))
    if table_path.suffix.casefold() in PARQUET_SUFFIXES:
        return f"pd.read_parquet({quoted_path})"
    if table_path.suffix.casefold() == ".csv":
        separator = detect_csv_separator(table_path)
        return f"pd.read_csv({quoted_path}, sep={separator!r})"
    raise ValueError(f"Unsupported table format: {table_path.suffix or '<none>'}")


# (resolved path, size, modification time in ns) -> estimate: a changed file is estimated again.
_LOAD_ESTIMATES: dict[tuple[str, int, int], int | None] = {}
_LOAD_ESTIMATES_LOCK = threading.Lock()


def estimate_load_bytes(path: str | Path) -> int | None:
    """The peak memory of reading the table whole, in bytes, estimated without reading it whole.

    A parquet table's first ``SAMPLE_ROWS`` rows are decoded and their deep memory per row is
    scaled to the footer's row count; a CSV's frame is its file size times
    ``CSV_FRAME_PER_FILE_BYTE``; both are multiplied by ``LOAD_PEAK_FACTOR``. The estimate is kept
    for the process, per version of the file (resolved path, size, modification time).

    Args:
        path: The table file.

    Returns:
        The estimate; 0 for a parquet table without rows; None when the file cannot be read or
        is neither CSV nor Parquet.
    """
    table_path = Path(path)
    try:
        stat = table_path.stat()
        key = (str(table_path.resolve()), stat.st_size, stat.st_mtime_ns)
    except OSError:
        return None
    with _LOAD_ESTIMATES_LOCK:
        if key in _LOAD_ESTIMATES:
            return _LOAD_ESTIMATES[key]
    estimate = _estimate_load_bytes(table_path, stat.st_size)
    with _LOAD_ESTIMATES_LOCK:
        _LOAD_ESTIMATES[key] = estimate
    return estimate


def _estimate_load_bytes(path: Path, file_size: int) -> int | None:
    """``estimate_load_bytes`` without the cache; ``file_size`` is the file's size in bytes."""
    suffix = path.suffix.casefold()
    try:
        if suffix in PARQUET_SUFFIXES:
            with pq.ParquetFile(path) as parquet_file:
                rows = parquet_file.metadata.num_rows
                if rows == 0:
                    return 0
                batch = next(parquet_file.iter_batches(batch_size=SAMPLE_ROWS), None)
            if batch is None or batch.num_rows == 0:
                return None
            frame = batch.to_pandas()
            per_row = frame.memory_usage(deep=True).sum() / len(frame)
            return int(per_row * rows * LOAD_PEAK_FACTOR)
        if suffix == ".csv":
            return int(file_size * CSV_FRAME_PER_FILE_BYTE * LOAD_PEAK_FACTOR)
    except Exception:  # noqa: BLE001 - an unreadable file refuses nothing; its reader reports it
        logger.debug("no load estimate for %s", path, exc_info=True)
    return None


@dataclass(frozen=True)
class TooLarge:
    """A table that is not read whole: reading it whole is estimated to take more than the limit.

    Attributes:
        name: The table as the message names it.
        estimate_bytes: The file's ``estimate_load_bytes``.
        limit_bytes: The limit it is over.
    """

    name: str
    estimate_bytes: int
    limit_bytes: int

    @property
    def message(self) -> str:
        """What the coder is told: the table, its estimate and the limit, and what to do instead."""
        return (
            f"Table {self.name} is too large to load in this environment "
            f"(~{self.estimate_bytes / GB:.1f} GB estimated, limit {self.limit_bytes / GB:g} GB); "
            "answer from the other selected tables or report that the question cannot be "
            "answered from them."
        )


def too_large(
    path: str | Path, limit_gb: float | None, *, name: str | None = None
) -> TooLarge | None:
    """Whether a table must not be read whole: its estimated load is over ``limit_gb``.

    Without a limit nothing is estimated; a table whose load cannot be estimated is not refused.

    Args:
        path: The table file.
        limit_gb: The limit in GB of 2**30 bytes; None for no limit.
        name: How the refusal names the table; the file name when None.

    Returns:
        The refusal, or None when the table may be read whole.
    """
    if limit_gb is None:
        return None
    estimate = estimate_load_bytes(path)
    limit_bytes = int(limit_gb * GB)
    if estimate is None or estimate <= limit_bytes:
        return None
    return TooLarge(name or Path(path).name, estimate, limit_bytes)


def stream_in_process(path: str | Path, limit_gb: float | None) -> bool:
    """Whether an in-process full-file profile must stream the table in chunks.

    It must when the table's estimated whole read is over the limit, which
    callers take from ``LAKEGEN_MAX_INPROCESS_LOAD_GB``.

    Args:
        path: The table file.
        limit_gb: The in-process read limit in GB; None for no limit.

    Returns:
        True when the table must be read in chunks.
    """
    return too_large(path, limit_gb) is not None


# The name the pipeline and its tests know ``list_table_files`` by.
get_all_table_files = list_table_files
