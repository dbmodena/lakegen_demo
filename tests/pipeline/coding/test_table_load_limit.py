"""LAKEGEN_MAX_TABLE_LOAD_GB: a selected table estimated too large to read whole is never loaded.

The coder's context marks it and skips its full-file profile, code that loads it through a literal
path is refused before it runs, and the run's pandas readers refuse its path however the code built
it. Without the variable nothing is estimated and everything runs as before.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from lakegen.config.experiment import CoderContextLevel
from lakegen.pipeline.coding import agent
from lakegen.pipeline.coding.agent import _build_coder_tables_info, _execute_code
from lakegen.pipeline.coding.tools import CoderState, CoderTools
from lakegen.pipeline.coding.tools.quality.data_quality import snapshot_stamp_years
from lakegen.utils import table_io
from lakegen.utils.table_io import GB

LIMIT = "LAKEGEN_MAX_TABLE_LOAD_GB"
BIG_MESSAGE = (
    "Table big.parquet is too large to load in this environment (~40.0 GB estimated, "
    "limit 16 GB); answer from the other selected tables or report that the question "
    "cannot be answered from them."
)


@pytest.fixture
def lake(tmp_path, monkeypatch):
    """Two small parquet tables; ``big.parquet`` is estimated at 40 GB, ``small.parquet`` at 1."""
    frame = pd.DataFrame(
        {
            "borough": ["Bronx", "Queens", "Bronx"],
            "snapshot_date": ["2024-01-01"] * 3,
            "count": [1, 2, 3],
        }
    )
    frame.to_parquet(tmp_path / "big.parquet")
    frame.to_parquet(tmp_path / "small.parquet")
    estimates = {"big.parquet": int(40.04 * GB), "small.parquet": 1 * GB}
    monkeypatch.setattr(table_io, "_LOAD_ESTIMATES", {})
    monkeypatch.setattr(table_io, "estimate_load_bytes", lambda path: estimates[Path(path).name])
    return tmp_path


def _tools(lake, executed):
    def execute(code, **kwargs):
        executed.append(kwargs)
        return "42", None, code

    state = CoderState()
    state.analysis_contract = {
        "filters": [],
        "measures": ["count"],
        "group_by": [],
        "distinct_counts": [],
        "joins": [],
        "ordering": "none",
        "limit": None,
        "output_columns": ["count"],
    }
    manager = CoderTools(
        state,
        tables=["big.parquet", "small.parquet"],
        csv_dir=lake,
        run_dir=lake / "run",
        evaluation_result_type=None,
        resolve_code=lambda code, _tables, _csv_dir: (code, None),
        execute_code=execute,
        extract_payload=lambda raw: (raw, None, None),
        require_semantic_plan=False,
        require_analysis_manifest=False,
    )
    return state, manager


def _load(lake, name):
    return f"import pandas as pd\ndf = pd.read_parquet({str(lake / name)!r})\nprint(len(df))\n"


def test_without_a_limit_nothing_is_estimated_and_the_code_runs_as_before(lake, monkeypatch):
    def estimate(_path):
        raise AssertionError("estimated without a limit")

    monkeypatch.setattr(table_io, "estimate_load_bytes", estimate)
    executed = []
    state, manager = _tools(lake, executed)

    response = json.loads(manager.run_code(_load(lake, "big.parquet")))

    assert response["ok"] is True
    assert executed == [{"run_dir": lake / "run"}]
    assert state.run_count == 1


def test_code_that_loads_a_too_large_table_is_refused_before_it_runs(lake, monkeypatch):
    monkeypatch.setenv(LIMIT, "16")
    executed = []
    state, manager = _tools(lake, executed)

    response = json.loads(manager.run_code(_load(lake, "big.parquet")))

    assert response["ok"] is False and response["execution_consumed"] is False
    error = response["error"]
    assert error["stage"] == "preflight" and error["category"] == "table_too_large"
    assert error["message"] == BIG_MESSAGE
    assert error["too_large_tables"] == ["big.parquet"]
    assert error["allowed_load_commands"] == [f"pd.read_parquet({str(lake / 'small.parquet')!r})"]
    assert error["retryable"] is True
    assert executed == [] and state.run_count == 0


def test_code_that_loads_only_the_other_tables_runs_with_the_reader_guard(lake, monkeypatch):
    monkeypatch.setenv(LIMIT, "16")
    executed = []
    _state, manager = _tools(lake, executed)

    response = json.loads(manager.run_code(_load(lake, "small.parquet")))

    assert response["ok"] is True
    assert executed == [
        {
            "run_dir": lake / "run",
            "refused_loads": {str((lake / "big.parquet").resolve()): BIG_MESSAGE},
        }
    ]


def test_the_reader_guard_refuses_a_path_the_code_builds_at_run_time(lake):
    refused = {str((lake / "big.parquet").resolve()): BIG_MESSAGE}
    code = (
        "import pandas as pd\n"
        "from pathlib import Path\n"
        f"folder = Path({str(lake)!r})\n"
        "small = pd.read_parquet(folder / ('small' + '.parquet'))\n"
        "print(len(small))\n"
        "big = pd.read_parquet(path=f'{folder}/big.parquet')\n"
        "print(len(big))\n"
    )

    output, error, _code = _execute_code(code, run_dir=lake / "run", refused_loads=refused)

    assert output is None
    assert error == f"FATAL ERROR: TABLE_TOO_LARGE: {BIG_MESSAGE}"


def test_under_the_reader_guard_other_reads_and_error_lines_are_unchanged(lake):
    refused = {str((lake / "big.parquet").resolve()): BIG_MESSAGE}
    code = _load(lake, "small.parquet") + "print(df['missing'])\n"

    plain = _execute_code(code, run_dir=lake / "plain")
    guarded = _execute_code(code, run_dir=lake / "guarded", refused_loads=refused)

    assert plain[0] is None and guarded[0] is None
    assert "Failing line 4: `print(df['missing'])`" in guarded[1]
    assert guarded[1].split("Full Traceback")[0] == plain[1].split("Full Traceback")[0]
    ok = _execute_code(_load(lake, "small.parquet"), run_dir=lake / "ok", refused_loads=refused)
    assert ok[:2] == ("3", None)


def _context(lake, monkeypatch, reads):
    original = agent.read_table

    def recording(path, **kwargs):
        reads.append((Path(path).name, kwargs.get("nrows"), kwargs.get("columns")))
        return original(path, **kwargs)

    monkeypatch.setattr(agent, "read_table", recording)
    return _build_coder_tables_info(
        ["big.parquet", "small.parquet"], lake, CoderContextLevel.FULL, {}
    )


def test_the_coder_context_marks_a_too_large_table_and_reads_only_its_head(lake, monkeypatch):
    monkeypatch.setenv(LIMIT, "16")
    reads = []

    context = _context(lake, monkeypatch, reads)

    big, small = context.split("2. LOAD:")
    assert f"   NOT LOADABLE: {BIG_MESSAGE}" in big
    assert "Full-file value profile" not in big and "Sample:" in big
    assert "NOT LOADABLE" not in small and "Full-file value profile" in small
    assert all(nrows is not None for name, nrows, _columns in reads if name == "big.parquet")
    assert any(nrows is None for name, nrows, _columns in reads if name == "small.parquet")


def test_the_coder_context_of_tables_under_the_limit_is_unchanged(lake, monkeypatch):
    unlimited = _context(lake, monkeypatch, [])
    monkeypatch.setenv(LIMIT, "100")

    assert _context(lake, monkeypatch, []) == unlimited
    assert "NOT LOADABLE" not in unlimited


def test_snapshot_years_skip_the_full_read_of_a_too_large_table(lake, monkeypatch):
    assert snapshot_stamp_years(lake / "big.parquet") == {"2024"}
    monkeypatch.setenv(LIMIT, "16")
    reads = []
    original = table_io.read_table

    def recording(path, **kwargs):
        reads.append(kwargs.get("nrows"))
        return original(path, **kwargs)

    monkeypatch.setattr(table_io, "read_table", recording)

    assert snapshot_stamp_years(lake / "big.parquet") == set()
    assert reads and None not in reads
    assert snapshot_stamp_years(lake / "small.parquet") == {"2024"}
