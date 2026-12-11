import json

import pandas as pd
import pytest

from lakegen.config.experiment import CoderContextLevel
from lakegen.pipeline.coding.agent import (
    _build_coder_tables_info,
    _exact_column_labels,
    _execute_code,
    _recover_fenced_agent_code,
    _recover_structured_rejection,
    _resolve_and_validate_columns,
    write_and_run_code,
)
from lakegen.pipeline.coding.tools import (
    CoderLifecycle,
    CoderState,
    CoderTools,
    classify_execution_error,
)
from lakegen.pipeline.coding.tools.quality.column_resolution import (
    generated_column_names,
    resolve_column_name,
    resolve_generated_code_columns,
)


def test_execute_code_treats_reported_missing_columns_as_error(tmp_path):
    output, error, _code = _execute_code(
        "print(\"Missing required columns: {'district'}\")",
        run_dir=tmp_path,
    )

    assert output is None
    assert error == "Missing required columns: {'district'}"


def test_execute_code_accepts_normal_stdout(tmp_path):
    output, error, _code = _execute_code(
        'print("district 1: 42 removals")',
        run_dir=tmp_path,
    )

    assert output == "district 1: 42 removals"
    assert error is None


def test_execute_code_identifies_the_forbidden_fragment(tmp_path):
    output, error, _code = _execute_code(
        "import sys\nprint('unused import')",
        run_dir=tmp_path,
    )

    assert output is None
    assert "'import sys'" in error
    assert "Remove it completely" in error


def test_execute_code_detects_cartesian_product_from_many_to_many_merge(tmp_path):
    output, error, _code = _execute_code(
        "import pandas as pd\n"
        "left = pd.DataFrame({'key': [1] * 300})\n"
        "right = pd.DataFrame({'key': [1] * 300})\n"
        "merged = left.merge(right, on='key')\n"
        "print(len(merged))\n",
        run_dir=tmp_path,
    )

    assert output is None
    assert "Cartesian product detected" in error
    assert "Aggregate each side" in error


def test_execute_code_allows_ordinary_one_to_many_merge(tmp_path):
    output, error, _code = _execute_code(
        "import pandas as pd\n"
        "left = pd.DataFrame({'key': [1, 2, 3]})\n"
        "right = pd.DataFrame({'key': [1, 2, 3], 'value': ['a', 'b', 'c']})\n"
        "merged = left.merge(right, on='key')\n"
        "print(len(merged))\n",
        run_dir=tmp_path,
    )

    assert error is None
    assert output == "3"


def _agentic_tools(tmp_path, *, execute=None, question="", table_metadata=None):
    state = CoderState()
    state.analysis_contract = {
        "filters": [],
        "measures": ["requested measure"],
        "group_by": [],
        "distinct_counts": [],
        "joins": [],
        "ordering": "none",
        "limit": None,
        "output_columns": ["requested result"],
    }
    manager = CoderTools(
        state,
        tables=["table.csv"],
        csv_dir=tmp_path,
        run_dir=tmp_path / "run",
        evaluation_result_type=None,
        question=question,
        table_metadata=table_metadata,
        resolve_code=lambda code, _tables, _csv_dir: (code, None),
        execute_code=execute or (lambda code, **_kwargs: ("value: 42", None, code)),
        extract_payload=lambda raw: (raw, None, None),
        require_semantic_plan=False,
        # Unit tests below isolate execution/inspection behavior with synthetic
        # stdout. Production Phase 3 explicitly requires the runtime manifest.
        require_analysis_manifest=False,
    )
    # Most tool-unit tests exercise an already established legacy contract.
    # Missing-plan behavior has dedicated tests below.
    state.plan_validation = {
        "valid": True,
        "locked": False,
        "status": "verified",
        "revised_after_runtime_inspection": True,
    }
    return state, manager


@pytest.mark.parametrize(
    "payload,kind,question",
    [
        ({"table.csv": ["2020", "2021"]}, "table", "Show enrollment by school"),
        ({"available_years": [2020], "count": 3}, "number", "How many schools?"),
        (
            [{"district": "A", "renamed_average": float("nan")}],
            "table",
            "Show average values by district",
        ),
        ([], "number", "What is the area of the Belfast TTWA?"),
        ({"rows": [], "top": {}}, "table", "Which district is largest?"),
    ],
)
def test_unusable_outputs_cannot_be_finalized_after_retries(tmp_path, payload, kind, question):
    state, manager = _agentic_tools(
        tmp_path,
        question=question,
        execute=lambda code, **_: (json.dumps(payload), None, code),
    )
    manager.evaluation_result_type = kind
    manager.extract_payload = lambda raw: (raw, json.loads(raw), None)
    for _ in range(state.max_runs):
        result = json.loads(manager.run_analysis("print('computed result')"))
        assert result["status"] == "revision_required"
    assert not state.finished
    assert not state.best_result_snapshot
    assert not state.ready_for_degraded_finalization()
    assert state.execution_error["retryable"] is False


@pytest.mark.parametrize(
    "payload,kind",
    [
        (0, "number"),
        ([{"district": "A", "renamed_average": 2.5}], "table"),
        (
            [{"district": "A", "renamed_average": None}, {"district": "B", "renamed_average": 2.5}],
            "table",
        ),
    ],
)
def test_output_guards_accept_zero_aliases_and_partial_nulls(tmp_path, payload, kind):
    state, manager = _agentic_tools(
        tmp_path,
        execute=lambda code, **_: (json.dumps(payload), None, code),
    )
    manager.evaluation_result_type = kind
    manager.extract_payload = lambda raw: (raw, json.loads(raw), None)
    assert json.loads(manager.run_analysis("print('computed result')"))["status"] == "completed"
    assert state.finished


def test_partition_brief_does_not_infer_join_from_shared_values(tmp_path):
    for name in ("a.csv", "b.csv"):
        (tmp_path / name).write_text("value\n1\n")
    state = CoderState()
    manager = CoderTools(
        state,
        tables=["a.csv", "b.csv"],
        csv_dir=tmp_path,
        run_dir=tmp_path,
        evaluation_result_type="number",
        selection_plan={
            "coder_brief": {
                "tables": ["a.csv", "b.csv"],
                "selected_columns": {"a.csv": ["value"], "b.csv": ["value"]},
                "combination_strategy": "aggregate_separately",
                "result_type": "number",
            }
        },
        resolve_code=lambda code, *_: (code, None),
        execute_code=lambda code, **_: ("2", None, code),
        extract_payload=lambda raw: (raw, 2, None),
    )
    assert not manager.selection_plan["coder_brief"]["joins"]
    assert manager.selection_plan["coder_brief"]["combination_strategy"] == "aggregate_separately"


def test_runtime_fallback_requires_one_inspection_without_consuming_execution(tmp_path):
    (tmp_path / "table.csv").write_text("value\n1\n")
    state = CoderState()
    manager = CoderTools(
        state,
        tables=["table.csv"],
        csv_dir=tmp_path,
        run_dir=tmp_path,
        question="How many rows?",
        evaluation_result_type="number",
        resolve_code=lambda code, *_: (code, None),
        execute_code=lambda code, **_: ("1", None, code),
        extract_payload=lambda raw: (raw, 1, None),
    )
    assert json.loads(manager.run_analysis("print(1)"))["status"] == "inspection_required"
    assert state.run_count == 0
    assert json.loads(manager.inspect_data(["table.csv"]))["ok"] is True
    assert json.loads(manager.run_analysis("print(1)"))["status"] == "completed"


def test_agentic_coder_requires_inspection_and_self_review(tmp_path):
    state, manager = _agentic_tools(tmp_path)

    assert '"ok": true' in manager.run_code("print(42)")
    try:
        manager.finish_code(
            "verified",
            "verified",
            "not_applicable",
            "not_applicable",
            "verified",
            {},
            "The output contains the requested numeric measure.",
        )
    except ValueError as exc:
        assert "inspect_result" in str(exc)
    else:
        raise AssertionError("finish_code should require result inspection")

    assert '"ok": true' in manager.inspect_result()
    payload = manager.finish_code(
        "verified",
        "verified",
        "not_applicable",
        "not_applicable",
        "verified",
        {},
        "The output contains the requested numeric measure.",
    )
    assert payload.startswith("FINAL_PAYLOAD:")
    assert state.finished is True


def test_run_code_infers_analysis_contract_when_omitted(tmp_path):
    state, manager = _agentic_tools(tmp_path)
    state.analysis_contract = {}

    response = json.loads(manager.run_code("print(42)"))

    assert response["ok"] is True
    assert state.run_count == 1
    assert state.analysis_contract["inferred_for_protocol_recovery"] is True


def test_analysis_contract_requires_year_distinctness_and_top_limit(tmp_path):
    state, manager = _agentic_tools(
        tmp_path,
        question=("Which top three boroughs had the most different partners in 2023?"),
    )
    state.analysis_contract = {}

    incomplete = json.loads(
        manager.set_analysis_contract(
            filters=[],
            measures=["partner count"],
            group_by=["borough"],
            distinct_counts=[],
            joins=[],
            ordering="descending by partner count",
            limit=3,
            output_columns=["borough", "partner_count"],
        )
    )
    assert "missing requested year 2023" in incomplete["advisories"]

    payload = json.loads(
        manager.set_analysis_contract(
            filters=["year = 2023"],
            measures=["distinct partner count"],
            group_by=["borough"],
            distinct_counts=["partner"],
            joins=[],
            ordering="descending by partner count",
            limit=3,
            output_columns=["borough", "partner_count"],
        )
    )

    assert payload["ok"] is True
    assert state.analysis_contract["limit"] == 3


def test_architect_semantic_plan_is_installed_and_cannot_be_overwritten(tmp_path):
    (tmp_path / "table.csv").write_text(
        "Partner,BoroName,PlazaName\nCommunity Board,Manhattan,One\n",
        encoding="utf-8",
    )
    state = CoderState()
    semantic_plan = {
        "temporal_filters": [],
        "filters": [{"column": "Partner", "operator": "contains", "value": "Community"}],
        "dimensions": [{"output": "borough", "column": "BoroName"}],
        "measures": [
            {
                "output": "community_plaza_count",
                "operation": "count_rows",
                "columns": ["PlazaName"],
            }
        ],
        "joins": [],
        "ordering": [{"output": "community_plaza_count", "direction": "descending"}],
        "limit": 3,
        "output_columns": ["borough", "community_plaza_count"],
        "null_policy": "preserve nulls",
        "table_roles": {"table.csv": "facts"},
    }
    manager = CoderTools(
        state,
        tables=["table.csv"],
        csv_dir=tmp_path,
        run_dir=tmp_path / "run",
        evaluation_result_type=None,
        resolve_code=lambda code, _tables, _csv_dir: (code, None),
        execute_code=lambda code, **_kwargs: ("42", None, code),
        extract_payload=lambda raw: (raw, None, None),
        selection_plan={"semantic_plan": semantic_plan},
    )

    assert state.architect_contract_locked is True
    assert state.analysis_contract["filters"] == ["Partner contains Community"]
    assert state.analysis_contract["limit"] == 3
    response = json.loads(
        manager.set_analysis_contract(
            filters=[],
            measures=["wrong"],
            group_by=[],
            distinct_counts=[],
            joins=[],
            ordering="none",
            limit=None,
            output_columns=["wrong"],
        )
    )
    assert response["ok"] is False
    assert state.analysis_contract["output_columns"] == ["borough", "community_plaza_count"]


def test_semantic_plan_preserves_temporal_join_null_and_table_roles(tmp_path):
    (tmp_path / "a.csv").write_text("id,Year\n1,2023\n", encoding="utf-8")
    (tmp_path / "b.csv").write_text("fk,label\n1,x\n", encoding="utf-8")
    state = CoderState()
    plan = {
        "filters": [],
        "temporal_filters": [
            {"table": "a.csv", "column": "Year", "operator": "equals", "value": "2023"}
        ],
        "dimensions": [],
        "measures": [
            {"table": "a.csv", "output": "n", "operation": "count_rows", "columns": ["id"]}
        ],
        "joins": [{"tables": ["a.csv", "b.csv"], "keys": {"a.csv": "id", "b.csv": "fk"}}],
        "ordering": [],
        "limit": None,
        "output_columns": ["n"],
        "null_policy": "exclude null ids",
        "table_roles": {"a.csv": "facts", "b.csv": "lookup"},
    }
    CoderTools(
        state,
        tables=["a.csv", "b.csv"],
        csv_dir=tmp_path,
        run_dir=tmp_path,
        evaluation_result_type=None,
        selection_plan={"semantic_plan": plan},
        resolve_code=lambda code, *_: (code, None),
        execute_code=lambda code, **_: ("1", None, code),
        extract_payload=lambda raw: (raw, None, None),
    )
    assert state.analysis_contract["filters"] == ["Year equals 2023"]
    assert state.analysis_contract["join_bindings"][0]["keys"]["b.csv"] == "fk"
    assert state.analysis_contract["null_policy"] == "exclude null ids"
    assert state.analysis_contract["table_roles"]["a.csv"] == "facts"


def test_plan_conflict_records_revision_path_without_terminal_rejection(tmp_path):
    state, manager = _agentic_tools(tmp_path)
    state.architect_contract_locked = True
    manager.selection_plan = {"semantic_plan": {"filters": []}}
    payload = json.loads(
        manager.plan_conflict(
            "plan omits the requested Community filter",
            ["Partner contains Community"],
            "The question explicitly requires Community but filters is empty.",
        )
    )
    assert payload["status"] == "PLAN_CONFLICT_RECORDED"
    assert state.rejected_reason == ""
    assert state.lifecycle == CoderLifecycle.NEEDS_REVISION
    assert payload["next_actions"] == ["inspect_data", "run_analysis", "reject_data"]


def test_contract_blocks_filter_fallback_and_count_semantic_swap(tmp_path):
    state, manager = _agentic_tools(tmp_path)
    state.analysis_contract = {
        "filters": ["Partner contains Community"],
        "measures": ["count_rows id as n"],
        "group_by": [],
        "distinct_counts": [],
        "joins": [],
        "ordering": "none",
        "limit": None,
        "output_columns": ["n"],
    }
    warnings = manager._validate_contract_code(
        "filtered = df[df['Partner'].str.contains('Community')]\n"
        "if filtered.empty:\n    filtered = df.copy()\n"
        "n = filtered['id'].nunique()"
    )
    assert any("fallback_to_all_rows" in warning for warning in warnings)
    assert "contract_count_rows_implemented_as_distinct" in warnings


def test_community_qualifier_cannot_be_weakened_to_nonempty(tmp_path):
    state, manager = _agentic_tools(
        tmp_path,
        question="Which boroughs have plazas partnered with Community organizations?",
    )
    warnings = manager._validate_contract_code(
        "filtered = df[df['Partner'].notna() & (df['Partner'].str.strip() != '')]"
    )
    assert any("semantic_filter_weakened_to_nonempty" in warning for warning in warnings)


def test_semantic_plan_with_unknown_column_is_not_locked(tmp_path):
    (tmp_path / "table.csv").write_text("status,value\ncompleted,1\n", encoding="utf-8")
    state = CoderState()
    manager = CoderTools(
        state,
        tables=["table.csv"],
        csv_dir=tmp_path,
        run_dir=tmp_path,
        evaluation_result_type=None,
        selection_plan={
            "semantic_plan": {
                "filters": [
                    {"table": "table.csv", "column": "missing", "operator": "equals", "value": "x"}
                ],
                "temporal_filters": [],
                "dimensions": [],
                "measures": [
                    {"table": "table.csv", "operation": "count_rows", "columns": ["value"]}
                ],
                "joins": [],
                "ordering": [],
                "limit": None,
                "output_columns": ["value"],
                "null_policy": "preserve nulls",
                "table_roles": {"table.csv": "facts"},
            }
        },
        resolve_code=lambda code, *_: (code, None),
        execute_code=lambda code, **_: ("1", None, code),
        extract_payload=lambda raw: (raw, None, None),
    )
    assert state.architect_contract_locked is False
    assert state.plan_validation["diagnostics"][0]["category"] == "unknown_column"
    response = json.loads(manager.run_code("print(1)"))
    assert response["error"]["category"] == "semantic_plan_not_grounded"


@pytest.mark.parametrize("semantic_plan", [None, {}])
def test_missing_or_empty_semantic_plan_uses_runtime_fallback(tmp_path, semantic_plan):
    (tmp_path / "table.csv").write_text("value\n1\n", encoding="utf-8")
    state = CoderState()
    manager = CoderTools(
        state,
        tables=["table.csv"],
        csv_dir=tmp_path,
        run_dir=tmp_path,
        evaluation_result_type=None,
        selection_plan={} if semantic_plan is None else {"semantic_plan": semantic_plan},
        resolve_code=lambda code, *_: (code, None),
        execute_code=lambda code, **_: ("1", None, code),
        extract_payload=lambda raw: (raw, None, None),
    )
    assert state.plan_validation["status"] == "executable_with_obligations"
    assert state.architect_contract_locked is True
    assert state.analysis_contract["columns"] == {"table.csv": ["value"]}
    assert manager.coder_plan_view()["coder_brief"]["source"] == "runtime_fallback"


def test_runtime_fallback_preserves_selection_requirements(tmp_path):
    (tmp_path / "table.csv").write_text("borough,value\nA,1\n", encoding="utf-8")
    state = CoderState()
    manager = CoderTools(
        state,
        tables=["table.csv"],
        csv_dir=tmp_path,
        run_dir=tmp_path,
        evaluation_result_type="table",
        selection_plan={
            "requirements": {
                "filters": ["value > 0"],
                "grouping": ["borough"],
                "measures": ["count rows"],
                "ordering": "count descending",
                "limit": 3,
            }
        },
        resolve_code=lambda code, *_: (code, None),
        execute_code=lambda code, **_: ("[]", None, code),
        extract_payload=lambda raw: (raw, [], None),
    )

    brief = manager.coder_plan_view()["coder_brief"]
    assert brief["filters"] == ["value > 0"]
    assert brief["dimensions"] == [{"column": "borough", "output": "borough"}]
    assert brief["measures"] == ["count rows"]
    assert brief["ordering"] == "count descending"
    assert brief["limit"] == 3
    ledger = manager.coder_plan_view()["requirement_ledger"]
    assert any(item["kind"] == "measure" and item["request"] == "count rows" for item in ledger)


def test_minimal_coder_brief_unlocks_coder_with_runtime_columns(tmp_path):
    (tmp_path / "table.csv").write_text("borough,status,id\nA,completed,1\n", encoding="utf-8")
    state = CoderState()
    manager = CoderTools(
        state,
        tables=["table.csv"],
        csv_dir=tmp_path,
        run_dir=tmp_path,
        evaluation_result_type=None,
        selection_plan={
            "coder_brief": {
                "tables": ["table.csv"],
                "selected_columns": {"table.csv": ["borough", "status", "id"]},
                "task": {"grouping": ["borough"], "measures": ["count rows"]},
                "filters": [],
                "operations": ["count rows"],
                "result_type": "table",
                "ordering": None,
                "limit": None,
                "joins": [],
            }
        },
        resolve_code=lambda code, *_: (code, None),
        execute_code=lambda code, **_: ("1", None, code),
        extract_payload=lambda raw: (raw, None, None),
    )
    assert state.plan_validation["status"] == "verified"
    assert state.architect_contract_locked is True
    assert state.analysis_contract["group_by"] == ["borough"]
    assert manager.coder_plan_view()["coder_brief"]["selected_columns"]["table.csv"] == [
        "borough",
        "status",
        "id",
    ]


def test_minimal_coder_brief_blocks_unknown_runtime_column(tmp_path):
    (tmp_path / "table.csv").write_text("value\n1\n", encoding="utf-8")
    state = CoderState()
    CoderTools(
        state,
        tables=["table.csv"],
        csv_dir=tmp_path,
        run_dir=tmp_path,
        evaluation_result_type=None,
        selection_plan={
            "coder_brief": {
                "tables": ["table.csv"],
                "selected_columns": {"table.csv": ["invented"]},
                "joins": [],
            }
        },
        resolve_code=lambda code, *_: (code, None),
        execute_code=lambda code, **_: ("1", None, code),
        extract_payload=lambda raw: (raw, None, None),
    )
    assert state.plan_validation["valid"] is False
    assert state.plan_validation["diagnostics"][0]["category"] == "unknown_column"


def test_plan_can_be_revised_after_runtime_inspection(tmp_path):
    (tmp_path / "table.csv").write_text("status,value\ncompleted,1\n", encoding="utf-8")
    state = CoderState()
    manager = CoderTools(
        state,
        tables=["table.csv"],
        csv_dir=tmp_path,
        run_dir=tmp_path,
        evaluation_result_type=None,
        selection_plan={
            "semantic_plan": {
                "filters": [
                    {
                        "table": "table.csv",
                        "column": "status",
                        "operator": "equals",
                        "value": "missing",
                    }
                ],
                "temporal_filters": [],
                "dimensions": [],
                "measures": [
                    {"table": "table.csv", "operation": "count_rows", "columns": ["value"]}
                ],
                "joins": [],
                "ordering": [],
                "limit": None,
                "output_columns": ["value"],
                "null_policy": "preserve nulls",
                "table_roles": {"table.csv": "facts"},
            }
        },
        resolve_code=lambda code, *_: (code, None),
        execute_code=lambda code, **_: ("1", None, code),
        extract_payload=lambda raw: (raw, None, None),
    )
    manager.inspect_table("table.csv", "status,value")
    manager.plan_conflict(
        "The requested runtime value differs from the initial binding.",
        ["use the observed completed status"],
        "Runtime inspection observed completed and did not observe missing.",
    )
    payload = json.loads(
        manager.set_analysis_contract(
            filters=["status equals completed"],
            measures=["count_rows value"],
            group_by=[],
            distinct_counts=[],
            joins=[],
            ordering="none",
            limit=None,
            output_columns=["count_rows_value"],
        )
    )
    assert payload["ok"] is True
    assert state.plan_validation["revised_after_runtime_inspection"] is True
    assert state.plan_validation["valid"] is True


def test_semantic_plan_with_unobserved_filter_value_is_executable_with_obligation(tmp_path):
    (tmp_path / "table.csv").write_text("status,value\ncompleted,1\npending,2\n", encoding="utf-8")
    state = CoderState()
    CoderTools(
        state,
        tables=["table.csv"],
        csv_dir=tmp_path,
        run_dir=tmp_path,
        evaluation_result_type=None,
        selection_plan={
            "semantic_plan": {
                "filters": [
                    {
                        "table": "table.csv",
                        "column": "status",
                        "operator": "equals",
                        "value": "cancelled",
                    }
                ],
                "temporal_filters": [],
                "dimensions": [],
                "measures": [
                    {"table": "table.csv", "operation": "count_rows", "columns": ["value"]}
                ],
                "joins": [],
                "ordering": [],
                "limit": None,
                "output_columns": ["value"],
                "null_policy": "preserve nulls",
                "table_roles": {"table.csv": "facts"},
            }
        },
        resolve_code=lambda code, *_: (code, None),
        execute_code=lambda code, **_: ("1", None, code),
        extract_payload=lambda raw: (raw, None, None),
    )
    assert state.architect_contract_locked is True
    assert state.plan_validation["status"] == "executable_with_obligations"
    assert state.plan_validation["warnings"][0]["category"] == "filter_value_not_observed"


def test_semantically_weak_not_null_filter_is_not_locked(tmp_path):
    (tmp_path / "table.csv").write_text(
        "Partner\nCommunity Board\nParks Department\n", encoding="utf-8"
    )
    state = CoderState()
    CoderTools(
        state,
        tables=["table.csv"],
        csv_dir=tmp_path,
        run_dir=tmp_path,
        evaluation_result_type=None,
        question="Show plazas partnered with Community organizations",
        selection_plan={
            "semantic_plan": {
                "filters": [
                    {"table": "table.csv", "column": "Partner", "operator": "not_null", "value": ""}
                ],
                "temporal_filters": [],
                "dimensions": [],
                "measures": [
                    {"table": "table.csv", "operation": "count_rows", "columns": ["Partner"]}
                ],
                "joins": [],
                "ordering": [],
                "limit": None,
                "output_columns": ["Partner"],
                "null_policy": "preserve nulls",
                "table_roles": {"table.csv": "facts"},
            }
        },
        resolve_code=lambda code, *_: (code, None),
        execute_code=lambda code, **_: ("1", None, code),
        extract_payload=lambda raw: (raw, None, None),
    )
    assert state.architect_contract_locked is False
    assert state.plan_validation["diagnostics"][0]["category"] == "semantic_filter_too_weak"


def test_semantic_plan_join_without_observed_overlap_is_warning(tmp_path):
    (tmp_path / "a.csv").write_text("id,value\n1,10\n", encoding="utf-8")
    (tmp_path / "b.csv").write_text("fk,label\n2,x\n", encoding="utf-8")
    state = CoderState()
    CoderTools(
        state,
        tables=["a.csv", "b.csv"],
        csv_dir=tmp_path,
        run_dir=tmp_path,
        evaluation_result_type=None,
        selection_plan={
            "semantic_plan": {
                "filters": [],
                "temporal_filters": [],
                "dimensions": [],
                "measures": [{"table": "a.csv", "operation": "count_rows", "columns": ["value"]}],
                "joins": [{"tables": ["a.csv", "b.csv"], "keys": {"a.csv": "id", "b.csv": "fk"}}],
                "ordering": [],
                "limit": None,
                "output_columns": ["value"],
                "null_policy": "preserve nulls",
                "table_roles": {"a.csv": "facts", "b.csv": "lookup"},
            }
        },
        resolve_code=lambda code, *_: (code, None),
        execute_code=lambda code, **_: ("1", None, code),
        extract_payload=lambda raw: (raw, None, None),
    )
    assert state.architect_contract_locked is True
    assert any(
        item["category"] == "join_key_not_verifiable" for item in state.plan_validation["warnings"]
    )


def test_coder_brief_accepts_unstructured_measure_and_normalizes_join_variant(tmp_path):
    (tmp_path / "sales.csv").write_text("BBL,value\n1,10\n", encoding="utf-8")
    (tmp_path / "properties.csv").write_text("BBL,name\n1,A\n", encoding="utf-8")
    state = CoderState()
    CoderTools(
        state,
        tables=["sales.csv", "properties.csv"],
        csv_dir=tmp_path,
        run_dir=tmp_path,
        evaluation_result_type=None,
        selection_plan={
            "coder_brief": {
                "tables": ["sales.csv", "properties.csv"],
                "selected_columns": {
                    "sales.csv": ["BBL", "value"],
                    "properties.csv": ["BBL", "name"],
                },
                "filters": [],
                "temporal_filters": [],
                "dimensions": [],
                "measures": ["average transaction value"],
                "joins": [
                    {
                        "left_table": "sales.csv",
                        "left_columns": ["BBL"],
                        "right_table": "properties.csv",
                        "right_columns": ["BBL"],
                        "how": "inner",
                    }
                ],
                "ordering": [],
                "limit": None,
                "output_columns": ["average_transaction_value"],
                "null_policy": "exclude null join keys",
                "table_roles": {"sales.csv": "facts", "properties.csv": "lookup"},
                "combination_strategy": "join",
                "normalization_errors": [],
            }
        },
        resolve_code=lambda code, *_: (code, None),
        execute_code=lambda code, **_: ("1", None, code),
        extract_payload=lambda raw: (raw, None, None),
    )

    assert state.architect_contract_locked is True
    assert state.analysis_contract["measures"] == ["average transaction value"]
    assert state.analysis_contract["join_bindings"][0]["keys"] == {
        "sales.csv": "BBL",
        "properties.csv": "BBL",
    }
    assert state.plan_validation["warnings"][0]["category"] == "unstructured_binding"
    assert state.plan_validation["status"] == "executable_with_obligations"


def test_filter_without_columns_becomes_runtime_obligation_not_index_error(tmp_path):
    (tmp_path / "broadband.csv").write_text("area,year,value\nA,2020,10\n", encoding="utf-8")
    state = CoderState()
    manager = CoderTools(
        state,
        tables=["broadband.csv"],
        csv_dir=tmp_path,
        run_dir=tmp_path,
        evaluation_result_type="number",
        selection_plan={
            "coder_brief": {
                "tables": ["broadband.csv"],
                "selected_columns": {"broadband.csv": ["area", "year", "value"]},
                "filters": [{"type": "year", "value": "2020", "columns": []}],
                "temporal_filters": [],
                "dimensions": [],
                "measures": [{"type": "average", "column": "value"}],
                "joins": [],
                "ordering": [],
                "limit": None,
                "output_columns": [],
                "result_type": "auto",
                "normalization_errors": [],
            }
        },
        resolve_code=lambda code, *_: (code, None),
        execute_code=lambda code, **_: ("1", None, code),
        extract_payload=lambda raw: (raw, None, None),
    )

    assert state.architect_contract_locked is True
    assert state.plan_validation["status"] == "executable_with_obligations"
    assert state.analysis_contract["result_type"] == "auto"
    assert state.analysis_contract["measures"] == ["mean value as mean_value"]
    assert (
        manager.coder_plan_view()["runtime_obligations"][0]["category"] == "missing_binding_columns"
    )


def test_pre_execution_contract_gap_does_not_consume_run(tmp_path):
    (tmp_path / "values.csv").write_text("year,value\n2020,10\n", encoding="utf-8")
    executions = []
    state = CoderState(max_runs=2)
    manager = CoderTools(
        state,
        tables=["values.csv"],
        csv_dir=tmp_path,
        run_dir=tmp_path,
        evaluation_result_type="number",
        question="What is the average value in 2020?",
        selection_plan={
            "coder_brief": {
                "tables": ["values.csv"],
                "selected_columns": {"values.csv": ["year", "value"]},
                "filters": [{"column": "year", "operator": "equals", "value": "2020"}],
                "temporal_filters": [],
                "dimensions": [],
                "measures": [{"operation": "mean", "columns": ["value"]}],
                "joins": [],
                "ordering": [],
                "limit": None,
                "output_columns": [],
                "result_type": "number",
                "normalization_errors": [],
            }
        },
        resolve_code=lambda code, *_: (code, None),
        execute_code=lambda code, **_: (executions.append(code) or "1", None, code),
        extract_payload=lambda raw: (raw, 1, None),
    )

    response = json.loads(manager.run_code("year = 2020\nprint(1)"))
    assert response["error"]["category"] == "pre_execution_contract_gap"
    assert "contract_average_missing_in_code" in response["error"]["missing"]
    assert response["execution_consumed"] is False
    assert state.run_count == 0
    assert executions == []
    second = json.loads(manager.run_code("year = 2020\nprint(1)"))
    assert second["ok"] is True
    assert state.run_count == 1
    assert len(executions) == 1


def test_unique_schema_and_sample_overlap_infers_join(tmp_path):
    (tmp_path / "left.csv").write_text("PermitNumber,value\nP1,10\n", encoding="utf-8")
    (tmp_path / "right.csv").write_text("PermitNumber,agency\nP1,DOT\n", encoding="utf-8")
    state = CoderState()
    manager = CoderTools(
        state,
        tables=["left.csv", "right.csv"],
        csv_dir=tmp_path,
        run_dir=tmp_path,
        evaluation_result_type="table",
        selection_plan={
            "coder_brief": {
                "tables": ["left.csv", "right.csv"],
                "selected_columns": {
                    "left.csv": ["PermitNumber", "value"],
                    "right.csv": ["PermitNumber", "agency"],
                },
                "filters": [],
                "temporal_filters": [],
                "dimensions": [],
                "measures": [],
                "joins": [],
                "ordering": [],
                "limit": None,
                "output_columns": [],
                "result_type": "table",
                "normalization_errors": [],
            }
        },
        resolve_code=lambda code, *_: (code, None),
        execute_code=lambda code, **_: ("[]", None, code),
        extract_payload=lambda raw: (raw, [], None),
    )

    brief = manager.coder_plan_view()["coder_brief"]
    assert brief["combination_strategy"] == "join"
    assert brief["joins"][0]["keys"] == {
        "left.csv": "PermitNumber",
        "right.csv": "PermitNumber",
    }
    assert manager.coder_plan_view()["runtime_checklist"]["joins"]


def test_result_adapter_preserves_single_row_without_expected_type(tmp_path):
    state, manager = _agentic_tools(tmp_path)
    manager.evaluation_result_type = "number"
    value, adaptations = manager._adapt_structured_result([{"average": 5.5}])
    assert value == [{"average": 5.5}]
    assert adaptations == []


def test_plan_view_separates_missing_selection_brief_from_runtime_fallback(tmp_path):
    (tmp_path / "table.csv").write_text("value\n1\n", encoding="utf-8")
    state = CoderState()
    manager = CoderTools(
        state,
        tables=["table.csv"],
        csv_dir=tmp_path,
        run_dir=tmp_path,
        evaluation_result_type="number",
        selection_plan={},
        resolve_code=lambda code, *_: (code, None),
        execute_code=lambda code, **_: ("1", None, code),
        extract_payload=lambda raw: (raw, 1, None),
    )
    view = manager.coder_plan_view()
    assert view["selection_brief_status"] == "missing"
    assert view["effective_coder_brief_status"] == "executable_with_obligations"
    assert view["effective_coder_brief_source"] == "runtime_fallback"
    policy = view["plan_completion_policy"]
    assert policy["mode"] == "soft_computational_completion"
    assert policy["completion_is_inferred_from_code"] is True
    assert any("no computational brief" in item for item in policy["obligations"])


def test_minimal_discovery_fallback_allows_runtime_completion(tmp_path):
    (tmp_path / "table.csv").write_text("value\n1\n", encoding="utf-8")
    state = CoderState()
    manager = CoderTools(
        state,
        tables=["table.csv"],
        csv_dir=tmp_path,
        run_dir=tmp_path,
        evaluation_result_type="number",
        selection_plan={
            "requirement_coverage": {},
            "table_roles": {"table.csv": "primary selected source"},
            "combination_strategy": "single_table",
            "uncovered_requirements": [],
            "recovered_from_existing_discovery_context": True,
        },
        resolve_code=lambda code, *_: (code, None),
        execute_code=lambda code, **_: ("1", None, code),
        extract_payload=lambda raw: (raw, 1, None),
    )

    view = manager.coder_plan_view()
    assert view["status"] == "executable_with_obligations"
    assert view["semantic_plan_locked"] is True
    assert view["coder_brief"]["source"] == "runtime_fallback"
    assert view["coder_brief"]["selected_columns"] == {"table.csv": ["value"]}
    assert any(
        "no computational brief" in obligation
        for obligation in view["plan_completion_policy"]["obligations"]
    )


def test_plan_completion_policy_requires_final_correlation_without_shape_mandate(tmp_path):
    (tmp_path / "closings.csv").write_text(
        "Year,Closing Count\n2020,10\n2021,12\n", encoding="utf-8"
    )
    state = CoderState()
    manager = CoderTools(
        state,
        tables=["closings.csv"],
        csv_dir=tmp_path,
        run_dir=tmp_path,
        evaluation_result_type="number",
        question="Is there a correlation between year and total case closings?",
        selection_plan={
            "coder_brief": {
                "tables": ["closings.csv"],
                "selected_columns": {"closings.csv": ["Year", "Closing Count"]},
                "filters": [],
                "temporal_filters": [],
                "dimensions": [{"table": "closings.csv", "column": "Year"}],
                "measures": [
                    {
                        "table": "closings.csv",
                        "operation": "sum",
                        "columns": ["Closing Count"],
                    }
                ],
                "joins": [],
                "ordering": ["Year"],
                "limit": None,
                "output_columns": [],
                "result_type": "number",
            }
        },
        resolve_code=lambda code, *_: (code, None),
        execute_code=lambda code, **_: ("1", None, code),
        extract_payload=lambda raw: (raw, 1, None),
    )

    policy = manager.coder_plan_view()["plan_completion_policy"]
    assert any("requested correlation" in item for item in policy["obligations"])
    # Output shape is no longer prescribed: no scalar-only obligation.
    assert not any("one scalar number" in item for item in policy["obligations"])
    final_contract = manager.coder_plan_view()["final_result_contract"]
    assert final_contract["derived_operations"] == ["correlation"]
    assert final_contract["mode"] == "soft_semantic_shape"


def test_soft_final_contract_accepts_aliases_and_equivalent_numeric_measures(tmp_path):
    state, manager = _agentic_tools(
        tmp_path,
        question="Give total protected length and high identifier count for each borough.",
    )
    state.analysis_contract.update(
        {
            "group_by": ["borough"],
            "measures": ["total protected street length", "unusually high identifier count"],
        }
    )

    warnings = manager._validate_final_result_contract(
        [{"boro": "Brooklyn", "protected_len": 12.5, "high_id_segments": 3}]
    )

    assert warnings == []


def test_soft_final_contract_blocks_only_clear_derived_shape_contradictions(tmp_path):
    state, manager = _agentic_tools(
        tmp_path,
        question="How strongly do the two measures correlate?",
    )
    assert manager._validate_final_result_contract([{"borough": "Brooklyn", "value": 3}]) == [
        "final_contract_correlation_requires_one_numeric_value"
    ]
    assert manager._validate_final_result_contract([{"correlation": 0.75}]) == []


def test_soft_final_contract_accepts_coordinate_aliases(tmp_path):
    _state, manager = _agentic_tools(
        tmp_path,
        question="Where is the geographic center of these properties?",
    )
    assert (
        manager._validate_final_result_contract([{"center_lat": 40.6, "center_lng": -74.1}]) == []
    )


def test_operation_trace_infers_plan_completion_from_executed_code(tmp_path):
    (tmp_path / "table.csv").write_text("value\n1\n", encoding="utf-8")
    state, manager = _agentic_tools(tmp_path)
    state.structured_result = 0.8

    trace = manager._build_operation_trace("result = frame['a'].corr(frame['b'])")

    assert trace["inferred_plan_completion"] == {
        "added_operations": ["correlation"],
        "final_result_type": "float",
        "source": "executed_code",
    }


def test_dataset_edition_year_is_classified_from_metadata(tmp_path):
    (tmp_path / "hydro.csv").write_text("subcode\nA\n", encoding="utf-8")
    state = CoderState()
    manager = CoderTools(
        state,
        tables=["hydro.csv"],
        csv_dir=tmp_path,
        run_dir=tmp_path,
        evaluation_result_type="table",
        question="Using the 2024 hydrography dataset, count features by subcode.",
        table_metadata={"hydro.csv": {"title": "2024 hydrography dataset"}},
        selection_plan={},
        resolve_code=lambda code, *_: (code, None),
        execute_code=lambda code, **_: ("[]", None, code),
        extract_payload=lambda raw: (raw, [], None),
    )
    temporal = manager.coder_plan_view()["temporal_requirement_classification"]
    assert temporal["status"] == "metadata_period_match"
    assert temporal["edition_years"] == ["2024"]


def test_analysis_contract_treats_dataset_edition_year_as_provenance(tmp_path):
    state, manager = _agentic_tools(
        tmp_path,
        question=(
            "Using the 2024 NYC GIS hydrography dataset, how many features "
            "are there for each subcode?"
        ),
    )
    state.analysis_contract = {}

    payload = json.loads(
        manager.set_analysis_contract(
            filters=[],
            measures=["feature count"],
            group_by=["subcode"],
            distinct_counts=[],
            joins=[],
            ordering="none",
            limit=None,
            output_columns=["subcode", "feature_count"],
        )
    )

    assert payload["ok"] is True
    assert manager._requested_filter_years(manager.question) == set()


def test_december_boundaries_year_is_dataset_edition_and_id_filter_is_blocked(tmp_path):
    table = tmp_path / "table.csv"
    pd.DataFrame(
        {
            "PFA21CD": ["E23000021", "E23000035"],
            "PFA21NM": ["Leicestershire", "Devon & Cornwall"],
            "Shape__Length": [342682.0, 2317115.0],
        }
    ).to_csv(table, index=False)
    state, manager = _agentic_tools(
        tmp_path,
        question=(
            "Which police force area has the longest perimeter according to "
            "the December 2021 boundaries?"
        ),
    )
    assert manager._requested_filter_years(manager.question) == set()

    response = json.loads(
        manager.run_analysis(
            "import pandas as pd\n"
            "df = pd.read_csv('table.csv')\n"
            "df = df[df['PFA21CD'].astype(str).str.contains('21')]\n"
            "print(df['Shape__Length'].max())"
        )
    )

    assert response["status"] == "revision_required"
    assert response["all_problems"][0]["category"] == "dataset_edition_row_filter"
    assert state.run_count == 0


def test_contract_code_warnings_are_non_blocking_advisories(tmp_path):
    state, manager = _agentic_tools(
        tmp_path,
        execute=lambda code, **_kwargs: (
            '[{"borough":"Manhattan","partner_count":3},'
            '{"borough":"Brooklyn","partner_count":2},'
            '{"borough":"Queens","partner_count":1}]',
            None,
            code,
        ),
    )
    state.analysis_contract = {
        "filters": ["year = 2023"],
        "measures": ["distinct partner count"],
        "group_by": ["borough"],
        "distinct_counts": ["partner"],
        "joins": [],
        "ordering": "descending",
        "limit": 3,
        "output_columns": ["borough", "partner_count"],
    }
    manager.evaluation_result_type = "table"
    manager.extract_payload = lambda raw: (raw, json.loads(raw), None)

    manager.run_code("year = 2023\nprint('result')")
    inspection = json.loads(manager.inspect_result())

    advisories = inspection["profile"]["contract_advisories"]
    assert "contract_distinct_count_missing_in_code" in advisories
    assert "contract_limit_missing_in_code: 3" in advisories
    assert "contract_distinct_count_missing_in_code" in inspection["profile"]["coverage_warnings"]
    assert "contract_limit_missing_in_code: 3" in inspection["profile"]["coverage_warnings"]
    assert inspection["state"] == "needs_revision"


def test_contract_blocks_unrequested_distinct_and_quantile_assumptions(tmp_path):
    state, manager = _agentic_tools(
        tmp_path,
        question="How does average duration differ for short, medium, and long segments?",
        execute=lambda code, **_kwargs: (
            '[{"length_category":"short","avg_duration":2}]',
            None,
            code,
        ),
    )
    state.analysis_contract = {
        "filters": [],
        "measures": ["average duration"],
        "group_by": ["length category"],
        "distinct_counts": [],
        "joins": [],
        "ordering": "none",
        "limit": None,
        "output_columns": ["length_category", "avg_duration"],
    }
    manager.evaluation_result_type = "table"
    manager.extract_payload = lambda raw: (raw, json.loads(raw), None)

    manager.run_code(
        "bucket = pd.qcut(df['length'], 3)\n"
        "df = df.drop_duplicates()\n"
        "result = df.groupby(bucket).agg(avg_duration=('duration', 'mean'))\n"
        "print(result)"
    )
    inspection = json.loads(manager.inspect_result())
    warnings = inspection["profile"]["coverage_warnings"]
    advisories = inspection["profile"]["contract_advisories"]

    assert any(item.startswith("unsupported_distinct_semantics:") for item in advisories)
    assert any(item.startswith("unsupported_bucket_assumption:") for item in warnings)
    assert inspection["state"] == "needs_revision"


def test_heuristic_distinct_and_time_warnings_are_not_preflight_blockers(tmp_path):
    state, manager = _agentic_tools(tmp_path)
    state.contract_code_warnings = [
        "unsupported_distinct_semantics: drop_duplicates",
        "time_range_check: requested year 2020 is not evident in code",
        "contract_grouping_missing_in_code",
    ]

    assert manager._blocking_contract_code_warnings() == ["contract_grouping_missing_in_code"]


def test_contract_result_blocks_missing_columns_order_and_duplicate_groups(tmp_path):
    state, manager = _agentic_tools(
        tmp_path,
        execute=lambda code, **_kwargs: (
            '[{"borough":"Queens","score":1},{"borough":"Queens","score":3}]',
            None,
            code,
        ),
    )
    state.analysis_contract = {
        "filters": [],
        "measures": ["score"],
        "group_by": ["borough"],
        "distinct_counts": [],
        "joins": [],
        "ordering": "score descending",
        "limit": 2,
        "output_columns": ["borough", "score", "count"],
    }
    manager.evaluation_result_type = "table"
    manager.extract_payload = lambda raw: (raw, json.loads(raw), None)

    manager.run_code("print('result')")
    inspection = json.loads(manager.inspect_result())
    warnings = inspection["profile"]["coverage_warnings"]

    assert inspection["profile"]["correction_required"] is True
    assert any(item.startswith("contract_result_missing_output_column: count") for item in warnings)
    assert "contract_result_duplicate_group_keys: borough" in warnings
    assert "contract_result_order_mismatch: score is not descending" not in warnings
    assert "applied_explicit_ordering" in state.result_adaptations
    assert inspection["allowed_actions"] == ["run_analysis", "reject_data"]


def test_contract_result_blocks_all_non_finite_measure_values(tmp_path):
    state, manager = _agentic_tools(
        tmp_path,
        execute=lambda code, **_kwargs: ('[{"district":"A","ratio":NaN}]', None, code),
    )
    state.analysis_contract = {
        "filters": [],
        "measures": ["ratio"],
        "group_by": ["district"],
        "distinct_counts": [],
        "joins": [],
        "ordering": "none",
        "limit": None,
        "output_columns": ["district", "ratio"],
    }
    manager.evaluation_result_type = "table"
    manager.extract_payload = lambda raw: (raw, json.loads(raw), None)

    manager.run_code("print('result')")
    inspection = json.loads(manager.inspect_result())

    assert "contract_result_all_non_finite: ratio" in inspection["profile"]["coverage_warnings"]


def test_inspection_maps_contract_to_code_and_result_evidence(tmp_path):
    state, manager = _agentic_tools(
        tmp_path,
        execute=lambda code, **_kwargs: (
            '[{"borough":"Manhattan","average_cases":4.5},'
            '{"borough":"Queens","average_cases":3.0}]',
            None,
            code,
        ),
    )
    state.analysis_contract = {
        "filters": ["year = 2020"],
        "measures": ["average cases"],
        "group_by": ["borough"],
        "distinct_counts": [],
        "joins": [],
        "ordering": "none",
        "limit": None,
        "output_columns": ["borough", "average_cases"],
    }
    manager.evaluation_result_type = "table"
    manager.extract_payload = lambda raw: (raw, json.loads(raw), None)

    manager.run_code(
        "year = 2020\n"
        "result = df.groupby('borough').agg(average_cases=('cases', 'mean'))\n"
        "print(result)"
    )
    inspection = json.loads(manager.inspect_result())
    evidence = state.contract_evidence

    grouping = next(row for row in evidence if row["kind"] == "grouping")
    measure = next(row for row in evidence if row["kind"] == "measure")
    assert grouping["code_evidence"]
    assert grouping["result_evidence"] == ["borough"]
    assert measure["code_evidence"] == ["mean aggregation found"]
    assert measure["result_evidence"] == ["average_cases"]
    assert "contract_evidence" not in inspection["profile"]
    assert inspection["profile"]["correction_required"] is False


def test_inspection_accepts_structured_semantic_contract_items(tmp_path):
    state, manager = _agentic_tools(
        tmp_path,
        execute=lambda code, **_kwargs: ('{"value": 4.5}', None, code),
    )
    state.analysis_contract.update(
        {
            "filters": [{"column": "year", "operator": "equals", "value": "2020"}],
            "measures": [{"output": "average_cases", "operation": "mean", "columns": ["cases"]}],
            "group_by": [{"column": "borough", "output": "borough"}],
            "joins": [{"left": "events", "right": "boroughs", "on": ["borough_id"]}],
        }
    )
    manager.extract_payload = lambda raw: (raw, {"value": 4.5}, None)

    manager.run_code(
        "year = 2020\n"
        "joined = events.merge(boroughs, on='borough_id')\n"
        "result = joined.groupby('borough').agg(average_cases=('cases', 'mean'))\n"
        "print(result)"
    )
    inspection = json.loads(manager.inspect_result())

    assert inspection["ok"] is True
    assert any(row["kind"] == "join" for row in state.contract_evidence)


def test_missing_contract_evidence_is_specific_and_objective_code_gap_blocks(tmp_path):
    state, manager = _agentic_tools(tmp_path)
    state.analysis_contract["group_by"] = ["borough"]

    manager.run_code("print(42)")
    inspection = json.loads(manager.inspect_result())

    advisories = state.contract_evidence_advisories
    assert any(
        "No explicit code or result evidence for grouping requirement 'borough'" in advisory
        for advisory in advisories
    )
    assert not any(
        str(advisory).startswith("No explicit ")
        for advisory in inspection["profile"]["contract_advisories"]
    )
    assert inspection["profile"]["correction_required"] is True
    assert "contract_grouping_missing_in_code" in inspection["profile"]["coverage_warnings"]


def test_contract_accepts_school_year_encoded_in_column_name(tmp_path):
    _state, manager = _agentic_tools(tmp_path)

    for year in ("2016", "2017"):
        assert manager._code_represents_year(
            "df['SY1617 TOTAL REMOVALS/SUSPENSIONS']", year, {"2016", "2017"}
        )

    assert not manager._code_represents_year(
        "df['SY1516 TOTAL REMOVALS/SUSPENSIONS']", "2017", {"2016", "2017"}
    )


def test_contract_accepts_named_pandas_mean_aggregation(tmp_path):
    state, manager = _agentic_tools(tmp_path)
    state.analysis_contract["measures"] = ["average elevation"]

    warnings = manager._validate_contract_code(
        "df.groupby('SUB_CODE').agg(avg_elevation=('ELEVATION', 'mean'))"
    )

    assert "contract_average_missing_in_code" not in warnings


def test_frequent_semantic_error_checks_block_objective_gaps(tmp_path):
    state, manager = _agentic_tools(
        tmp_path,
        question=(
            "Which top five borough categories had the most distinct jobs from 2018 to 2020?"
        ),
    )
    state.analysis_contract.update(
        {
            "filters": ["2018 to 2020"],
            "distinct_counts": ["jobs"],
            "group_by": ["borough"],
            "limit": 5,
        }
    )

    manager.run_code("year = 2018\nresult = df.groupby('borough').size()\nprint(result)")
    inspection = json.loads(manager.inspect_result())
    advisories = inspection["profile"]["contract_advisories"]

    assert any(item.startswith("count_semantics_check:") for item in advisories)
    assert "time_range_check: requested year 2020 is not evident in code" in advisories
    assert "top_n_check: question requests exactly 5 ranked items" in advisories
    assert any(item.startswith("category_normalization_check:") for item in advisories)
    assert inspection["profile"]["correction_required"] is True


def test_agentic_coder_returns_structured_execution_error(tmp_path):
    state, manager = _agentic_tools(
        tmp_path,
        execute=lambda code, **_kwargs: (None, "KeyError: 'missing_total'", code),
    )

    response = manager.run_code("print(df['missing_total'])")

    assert '"category": "missing_column"' in response
    assert state.execution_error["stage"] == "execution"
    assert state.execution_error["column"] == "missing_total"
    assert state.execution_error["dedicated_technical_repair"] is True
    assert state.run_count == 0


def test_repeated_unmapped_missing_column_escalates_to_discovery(tmp_path):
    state, manager = _agentic_tools(
        tmp_path,
        execute=lambda code, **_kwargs: (None, "KeyError: 'EXPULSIONS'", code),
    )

    first = json.loads(manager.run_code("print(df['EXPULSIONS'])"))
    second = json.loads(manager.run_code("print(df['EXPULSIONS'])"))

    assert first["error"]["retryable"] is True
    assert second["error"]["retryable"] is False
    assert second["error"]["escalate_to_discovery"] is True
    assert state.lifecycle.value == "tables_insufficient"
    assert "absent from every selected table" in state.rejected_reason


def test_missing_column_error_reports_post_rename_label(tmp_path):
    state, manager = _agentic_tools(
        tmp_path,
        execute=lambda code, **_kwargs: (None, "KeyError: 'EXPULSIONS'", code),
    )

    manager.run_code(
        "result = df.rename(columns={'EXPULSIONS': 'Expulsions'})\nprint(result['EXPULSIONS'])"
    )

    assert state.execution_error["rename_hints"] == [
        {"renamed_from": "EXPULSIONS", "renamed_to": "Expulsions"}
    ]
    assert "post-rename label" in state.execution_error["repair_hint"]
    assert "source_columns" in state.execution_error
    assert "available_columns" not in state.execution_error


def test_join_error_is_enriched_with_repair_hint(tmp_path):
    state, manager = _agentic_tools(
        tmp_path,
        execute=lambda code, **_kwargs: (
            None,
            "RuntimeError: CARTESIAN_PRODUCT_DETECTED: DataFrame.merge on 'key' "
            "produced 90000 rows from left=300 rows and right=300 rows.",
            code,
        ),
    )

    manager.run_code("merged = left.merge(right, on='key')")

    assert state.execution_error["category"] == "join_error"
    assert "Aggregate each side" in state.execution_error["repair_hint"]
    assert state.execution_error["next_actions"] == [
        "aggregate_before_join",
        "verify_unique_join_keys",
    ]


def test_type_error_is_enriched_with_observed_sentinel_tokens(tmp_path):
    # "unknown" is not one of pandas' default read_csv na_values, so it
    # survives parsing as a literal string alongside numeric-looking values,
    # unlike "N/A"/"null"/"none" which pandas silently turns into real NaN.
    (tmp_path / "table.csv").write_text(
        "borough,amount\nBronx,unknown\nQueens,120\nBrooklyn,unknown\n",
        encoding="utf-8",
    )
    state, manager = _agentic_tools(
        tmp_path,
        execute=lambda code, **_kwargs: (
            None,
            "ValueError: could not convert string to float: 'unknown'",
            code,
        ),
    )

    manager.run_code("df['amount'] = df['amount'].astype(float)")

    assert state.execution_error["category"] == "type_error"
    culprits = state.execution_error["dirty_columns_detected"]
    assert "table.csv::amount" in culprits
    assert culprits["table.csv::amount"]["sentinel_tokens_observed"]["unknown"] == 2
    assert "table.csv::amount" in state.execution_error["repair_hint"]
    assert state.execution_error["next_actions"] == [
        "clean_using_observed_tokens",
        "retry_conversion",
    ]


def test_generated_missing_column_is_computational_not_discovery_failure(tmp_path):
    state, manager = _agentic_tools(
        tmp_path,
        execute=lambda code, **_kwargs: (None, "KeyError: 'TotalTons'", code),
    )

    response = json.loads(
        manager.run_code(
            "agg = df.groupby('borough').apply(lambda part: pd.Series({"
            "'TotalTons': part['value'].sum()}))\n"
            "print(agg.sort_values('TotalTons'))"
        )
    )

    assert response["error"]["generated_column"] is True
    assert "derived downstream label" in response["error"]["repair_hint"]
    assert state.rejected_reason == ""
    assert state.run_count == 0
    assert state.revision_decisions[-1]["action"] == "REPAIR_CODE"


def test_fenced_code_without_tool_call_uses_normal_run_and_inspection(tmp_path):
    state, manager = _agentic_tools(
        tmp_path,
        execute=lambda code, **_kwargs: ("__LAKEGEN_EVAL_JSON__42", None, code),
    )
    manager.evaluation_result_type = "number"
    manager.extract_payload = lambda raw: ("42", 42, None)
    response = """assistant: ```python
import json
evaluation_value = 42
print('__LAKEGEN_EVAL_JSON__' + json.dumps(evaluation_value))
```"""

    recovered = _recover_fenced_agent_code(response, manager, state)

    assert recovered is True
    assert state.run_count == 1
    assert state.inspected_version == state.result_version == 1
    assert state.lifecycle == CoderLifecycle.FINISHED
    assert state.stop_reason == "recovered_fenced_code_without_run_analysis_call"


def test_structured_rejection_without_tool_call_uses_normal_evidence_gate(tmp_path):
    (tmp_path / "table.csv").write_text("value\n1\n", encoding="utf-8")
    state, manager = _agentic_tools(tmp_path, question="What is the average maintenance code?")
    manager.inspect_table("table.csv")
    response = "assistant: " + json.dumps(
        {
            "reason": "The selected table has no maintenance-code field required by the question.",
            "missing_requirements": ["a maintenance code column"],
            "inspected_evidence": (
                "The inspected schema contains value only and does not contain a maintenance code column."
            ),
        }
    )

    recovered = _recover_structured_rejection(response, manager, state)

    assert recovered is True
    assert state.rejected_reason.startswith("The selected table")
    assert state.stop_reason == "recovered_structured_rejection_without_tool_call"


def test_structured_rejection_recovery_does_not_bypass_rejection_blockers(tmp_path):
    (tmp_path / "table.csv").write_text("borough\nBrooklyn\n", encoding="utf-8")
    state, manager = _agentic_tools(tmp_path, question="Show each borough")
    manager.inspect_table("table.csv")
    response = json.dumps(
        {
            "reason": "The selected table does not contain rows for all five boroughs.",
            "missing_requirements": ["rows for all five NYC boroughs"],
            "inspected_evidence": "The inspected sample contains only one borough and has zero-count gaps.",
        }
    )

    assert _recover_structured_rejection(response, manager, state) is False
    assert state.rejected_reason == ""


def test_structured_rejection_recovery_forwards_ban_tables(tmp_path):
    # The model can write a clean rejection JSON -- including ban_tables --
    # without ever calling the reject_data tool. That payload must still
    # split kept vs. banned tables instead of silently discarding ban_tables,
    # the same way a real reject_data(..., ban_tables=...) call would.
    state, manager = _two_table_agentic_tools(tmp_path)
    manager.inspect_table("a.csv", "Year")
    manager.inspect_table("b.csv", "Year")
    response = "assistant: " + json.dumps(
        {
            "reason": "a.csv covers part of the answer, but b.csv has no matching rows.",
            "missing_requirements": ["records for the requested organisation"],
            "inspected_evidence": (
                "a.csv has the requested measure column; b.csv's Year values never match."
            ),
            "ban_tables": {
                "b.csv": "Year values never match the requested organisation's records",
            },
        }
    )

    recovered = _recover_structured_rejection(response, manager, state)

    assert recovered is True
    assert state.rejection_keep_tables == ["a.csv"]
    assert state.rejection_skip_tables == ["b.csv"]


def test_free_text_rejection_fallback_bans_nothing(tmp_path, monkeypatch):
    from types import SimpleNamespace

    (tmp_path / "a.csv").write_text("value\n1\n", encoding="utf-8")
    (tmp_path / "b.csv").write_text("value\n1\n", encoding="utf-8")

    def fake_workflow(**kwargs):
        # The model writes a rejection as plain prose -- not valid JSON, and
        # without calling reject_data -- forcing the last-resort
        # _rejected_tables_reason fallback, where there is no structured
        # ban_tables signal at all.
        return "REJECT_TABLES: neither table has the required organisation column."

    monkeypatch.setattr("lakegen.llm.agent_runner.run_agent_workflow", fake_workflow)
    monkeypatch.setattr("lakegen.pipeline.coding.agent.reset_llm_token_usage", lambda _llm: None)
    monkeypatch.setattr("lakegen.pipeline.coding.agent.get_llm_token_usage", lambda _llm: 0)

    class PM:
        def render(self, _name, key, **kwargs):
            if key == "agentic_system_prompt":
                return "agentic only"
            return f"QUESTION={kwargs.get('question')}"

    result = write_and_run_code(
        "What is the value?",
        ["a.csv", "b.csv"],
        ["a.csv", "b.csv"],
        {},
        "runtime reasoning",
        SimpleNamespace(),
        PM(),
        tmp_path,
        max_run_calls=1,
        require_semantic_plan=False,
    )

    assert result.rejected_reason
    # No structured signal was available, so the safe default bans nothing
    # rather than excluding a table that was never actually proven irrelevant.
    assert result.rejection_skip_tables == []
    assert result.rejection_keep_tables == ["a.csv", "b.csv"]


def test_orchestrator_auto_inspects_success_when_model_stops_after_run(tmp_path, monkeypatch):
    from types import SimpleNamespace

    (tmp_path / "table.csv").write_text("value\n1\n", encoding="utf-8")
    captured_prompts = []

    def fake_workflow(**kwargs):
        captured_prompts.append((kwargs["system_prompt"], kwargs["user_prompt"]))
        by_name = {tool.metadata.name: tool for tool in kwargs["tools"]}
        if "run_analysis" in by_name:
            by_name["run_analysis"].call(
                code=("import json\nprint('__LAKEGEN_EVAL_JSON__' + json.dumps(1))")
            )
            return ""
        raise AssertionError(f"unexpected toolset: {sorted(by_name)}")

    monkeypatch.setattr("lakegen.llm.agent_runner.run_agent_workflow", fake_workflow)
    monkeypatch.setattr("lakegen.pipeline.coding.agent.reset_llm_token_usage", lambda _llm: None)
    monkeypatch.setattr("lakegen.pipeline.coding.agent.get_llm_token_usage", lambda _llm: 0)

    class PM:
        def render(self, _name, key, **kwargs):
            if key == "agentic_system_prompt":
                return "agentic only"
            return f"QUESTION={kwargs.get('question')}\n{kwargs.get('arch_reasoning')}\n{kwargs.get('tables_info')}"

    result = write_and_run_code(
        "How many records are there?",
        ["table.csv"],
        ["table.csv"],
        {"table.csv": {"title": "Runtime table"}},
        "runtime reasoning",
        SimpleNamespace(),
        PM(),
        tmp_path,
        max_run_calls=1,
        selection_plan={
            "semantic_plan": {
                "filters": [],
                "temporal_filters": [],
                "dimensions": [],
                "measures": [
                    {
                        "table": "table.csv",
                        "operation": "count_rows",
                        "columns": ["value"],
                        "distinct": False,
                    }
                ],
                "joins": [],
                "ordering": [],
                "limit": None,
                "output_columns": ["count"],
                "null_policy": "preserve nulls",
                "table_roles": {"table.csv": "facts"},
            }
        },
    )

    assert result.error is None
    assert result.coder_context_audit["inspect_result_executed"] is True
    assert result.coder_lifecycle == "finished"
    assert result.finalization_mode == "deterministic_validation"
    assert len(captured_prompts) == 1


def test_correction_turn_restates_original_question_near_the_end(tmp_path, monkeypatch):
    from types import SimpleNamespace

    (tmp_path / "table.csv").write_text("value\n1\n", encoding="utf-8")
    captured_prompts = []

    def fake_workflow(**kwargs):
        captured_prompts.append(kwargs["user_prompt"])
        by_name = {tool.metadata.name: tool for tool in kwargs["tools"]}
        by_name["run_analysis"].call(
            code="import json\nprint('__LAKEGEN_EVAL_JSON__' + json.dumps(1))"
        )
        return ""

    monkeypatch.setattr("lakegen.llm.agent_runner.run_agent_workflow", fake_workflow)
    monkeypatch.setattr("lakegen.pipeline.coding.agent.reset_llm_token_usage", lambda _llm: None)
    monkeypatch.setattr("lakegen.pipeline.coding.agent.get_llm_token_usage", lambda _llm: 0)

    class PM:
        def render(self, _name, key, **kwargs):
            if key == "agentic_system_prompt":
                return "agentic only"
            return f"QUESTION={kwargs.get('question')}\n{kwargs.get('tables_info')}"

    question = "How many records are there?"
    common_kwargs = dict(
        selection_plan={"requirements": {"result_type": "number"}},
    )

    write_and_run_code(
        question,
        ["table.csv"],
        ["table.csv"],
        {},
        "reasoning",
        SimpleNamespace(),
        PM(),
        tmp_path,
        retries=0,
        max_run_calls=1,
        **common_kwargs,
    )
    write_and_run_code(
        question,
        ["table.csv"],
        ["table.csv"],
        {},
        "reasoning",
        SimpleNamespace(),
        PM(),
        tmp_path,
        retries=1,
        error_msg="KeyError: 'value'",
        previous_code="print(1)",
        max_run_calls=1,
        **common_kwargs,
    )

    assert len(captured_prompts) == 2
    initial_prompt, correction_prompt = captured_prompts
    assert "ORIGINAL QUESTION" not in initial_prompt
    assert "ORIGINAL QUESTION" in correction_prompt
    assert question in correction_prompt.rsplit("ORIGINAL QUESTION", 1)[-1]
    assert correction_prompt.index("ORIGINAL QUESTION") > len(correction_prompt) - 700


def test_iteration_limit_preserves_latest_structured_result_with_warnings(tmp_path, monkeypatch):
    from types import SimpleNamespace

    (tmp_path / "table.csv").write_text("agency\nA\n", encoding="utf-8")

    def fake_workflow(**kwargs):
        by_name = {tool.metadata.name: tool for tool in kwargs["tools"]}
        by_name["run_analysis"].call(
            code=(
                "import pandas as pd, json\n"
                f"df = pd.read_csv({str(tmp_path / 'table.csv')!r})\n"
                "result = (df.groupby('agency').size().reset_index(name='count')\n"
                "          .sort_values('count', ascending=False).head(3))\n"
                "print('__LAKEGEN_EVAL_JSON__' + "
                "json.dumps(result.to_dict(orient='records')))"
            )
        )
        raise RuntimeError("Max iterations of 6 reached!")

    monkeypatch.setattr("lakegen.llm.agent_runner.run_agent_workflow", fake_workflow)
    monkeypatch.setattr("lakegen.pipeline.coding.agent.reset_llm_token_usage", lambda _llm: None)
    monkeypatch.setattr("lakegen.pipeline.coding.agent.get_llm_token_usage", lambda _llm: 0)

    class PM:
        def render(self, _name, key, **kwargs):
            return "agentic only" if key == "agentic_system_prompt" else "runtime prompt"

    result = write_and_run_code(
        "Show the top 3 agencies",
        ["table.csv"],
        ["table.csv"],
        {"table.csv": {"title": "Runtime table"}},
        "runtime reasoning",
        SimpleNamespace(),
        PM(),
        tmp_path,
        max_run_calls=2,
        selection_plan={
            "semantic_plan": {
                "filters": [],
                "temporal_filters": [],
                "dimensions": [{"table": "table.csv", "column": "agency"}],
                "measures": [
                    {
                        "table": "table.csv",
                        "operation": "count_rows",
                        "columns": ["agency"],
                        "distinct": False,
                    }
                ],
                "joins": [],
                "ordering": ["count descending"],
                "limit": 3,
                "output_columns": ["agency", "count"],
                "null_policy": "preserve nulls",
                "table_roles": {"table.csv": "facts"},
            }
        },
    )

    assert result.error is None
    assert result.coder_lifecycle == "finished"
    assert result.finalization_mode == "system_recovery_with_advisories"
    assert "Max iterations" in result.stop_reason


def test_coder_exposes_only_three_aggregate_tools(tmp_path):
    _state, manager = _agentic_tools(tmp_path)
    assert [tool.metadata.name for tool in manager.get_tools()] == [
        "inspect_data",
        "run_analysis",
        "reject_data",
    ]


def test_run_analysis_preserves_best_result_when_final_repair_fails(tmp_path):
    outputs = iter(
        [
            ('[{"agency":"A"}]', None),
            (None, "ValueError: final repair failed"),
        ]
    )

    def execute(code, **_kwargs):
        raw, error = next(outputs)
        return raw, error, code

    state, manager = _agentic_tools(tmp_path, execute=execute, question="Show the top 3 agencies")
    manager.evaluation_result_type = "table"
    manager.extract_payload = lambda raw: (raw, json.loads(raw), None)

    first = json.loads(manager.run_analysis("print('first')"))
    assert first["status"] == "revision_required"
    second = json.loads(manager.run_analysis("print('repair')"))
    assert second["status"] == "completed_with_warnings"
    assert second["selected_best_previous_result"] is True
    assert state.finished is True
    assert state.structured_result == [{"agency": "A"}]


def test_inspect_data_is_one_consolidated_call(tmp_path):
    (tmp_path / "table.csv").write_text("year,value\n2020,1\n", encoding="utf-8")
    state = CoderState()
    manager = CoderTools(
        state,
        tables=["table.csv"],
        csv_dir=tmp_path,
        run_dir=tmp_path,
        evaluation_result_type="number",
        selection_plan={},
        resolve_code=lambda code, *_: (code, None),
        execute_code=lambda code, **_: ("1", None, code),
        extract_payload=lambda raw: (raw, 1, None),
    )
    first = json.loads(manager.inspect_data(["table.csv"], {"table.csv": ["year", "value"]}))
    second = json.loads(manager.inspect_data(["table.csv"]))
    assert first["status"] == "inspected"
    assert second["status"] == "inspection_limit_reached"


def test_invalid_inspect_data_arguments_do_not_consume_inspection(tmp_path):
    (tmp_path / "table.csv").write_text("year,value\n2020,1\n", encoding="utf-8")
    state, manager = _agentic_tools(tmp_path)

    invalid = json.loads(manager.inspect_data(["table.csv"], {"table.csv": "year"}))
    valid = json.loads(manager.inspect_data(["table.csv"], {"table.csv": ["year"]}))

    assert invalid["status"] == "invalid_arguments"
    assert valid["status"] == "inspected"


def test_benchmark_secret_never_enters_agent_prompts(tmp_path, monkeypatch):
    from types import SimpleNamespace

    secret = "BENCHMARK_SECRET_DO_NOT_LEAK"
    (tmp_path / "table.csv").write_text("value\n1\n", encoding="utf-8")
    prompts = []

    def fake_workflow(**kwargs):
        prompts.extend([kwargs["system_prompt"], kwargs["user_prompt"]])
        return ""

    monkeypatch.setattr("lakegen.llm.agent_runner.run_agent_workflow", fake_workflow)
    monkeypatch.setattr("lakegen.pipeline.coding.agent.reset_llm_token_usage", lambda _llm: None)
    monkeypatch.setattr("lakegen.pipeline.coding.agent.get_llm_token_usage", lambda _llm: 0)

    class PM:
        def render(self, _name, key, **kwargs):
            return "safe system" if key == "agentic_system_prompt" else str(kwargs)

    result = write_and_run_code(
        "How many records are there?",
        ["table.csv"],
        ["table.csv"],
        {"table.csv": {"title": "Runtime", "reference_result": secret}},
        secret,
        SimpleNamespace(),
        PM(),
        tmp_path,
        selection_plan={
            "semantic_plan": {
                "filters": [],
                "dimensions": [],
                "measures": [],
                "joins": [],
                "output_columns": ["value"],
                "reference_code": secret,
            }
        },
        source_field_names=["SOURCE_REFERENCE_RESULT", "SOURCE_REFERENCE_CODE"],
    )

    assert secret not in "\n".join(prompts)
    assert secret not in (result.code_raw or "")
    assert result.coder_context_audit["reference_accessed_by_coder"] is False
    assert {
        "SOURCE_REFERENCE_CODE",
        "SOURCE_REFERENCE_RESULT",
        "reference_code",
        "reference_result",
    }.issubset(set(result.coder_context_audit["excluded_field_names"]))


def test_execution_error_classifier_allows_retry_for_forbidden_os_import():
    error = classify_execution_error("Security Error: forbidden code fragment 'import os'.")

    assert error["category"] == "forbidden_import"
    assert error["retryable"] is True


def test_execution_error_classifier_allows_retry_for_forbidden_sys_import():
    error = classify_execution_error(
        "Security Error: forbidden code fragment 'import sys'. Remove it completely."
    )

    assert error["category"] == "forbidden_import"
    assert error["retryable"] is True


def test_execution_error_classifier_keeps_dangerous_operations_non_retryable():
    error = classify_execution_error("Security Error: forbidden code fragment 'subprocess'.")

    assert error["category"] == "security_error"
    assert error["retryable"] is False


def test_finalization_recovery_requires_structured_latest_inspection():
    state = CoderState(
        raw_result="42",
        structured_result=42,
        result_version=1,
        inspected_version=0,
    )
    assert state.ready_for_finalization() is False

    state.inspected_version = 1
    state.lifecycle = CoderLifecycle.READY_TO_FINISH
    assert state.ready_for_finalization() is True

    state.error = "execution failed"
    assert state.ready_for_finalization() is False

    state.error = None
    state.coverage_warnings = ["coverage_shortfall"]
    assert state.ready_for_finalization() is False


def test_recovery_finalizes_only_warning_free_latest_inspection(tmp_path):
    state, manager = _agentic_tools(tmp_path)
    manager.evaluation_result_type = "number"
    manager.extract_payload = lambda raw: ("42", 42, None)

    assert '"ok": true' in manager.run_code("print(42)")
    inspection = json.loads(manager.inspect_result())
    assert inspection["state"] == "ready_to_finish"

    manager.recover_finish("Agent exhausted its protocol budget after inspection.")

    assert state.finished is True
    assert state.lifecycle == CoderLifecycle.FINISHED
    assert state.finalization_mode == "system_recovery"
    assert state.review["semantic_self_review"] == "not_available"


def test_recovery_does_not_override_explicit_needs_revision(tmp_path):
    state, manager = _agentic_tools(tmp_path)
    manager.evaluation_result_type = "table"
    manager.question = "Show the top 3 agencies"
    manager.extract_payload = lambda raw: (raw, [{"agency": "A"}], None)

    manager.run_code("print('one item')")
    inspection = json.loads(manager.inspect_result())

    assert inspection["state"] == "needs_revision"
    try:
        manager.recover_finish("Must not recover a warned result.")
    except ValueError as exc:
        assert "warning-free" in str(exc)
    else:
        raise AssertionError("Recovery must reject a result that needs revision")
    assert state.finished is False


def test_degraded_recovery_preserves_inspected_result_and_warnings(tmp_path):
    state, manager = _agentic_tools(tmp_path)
    manager.evaluation_result_type = "table"
    manager.question = "Show the top 3 agencies"
    manager.extract_payload = lambda raw: (raw, [{"agency": "A"}], None)

    manager.run_code("print('one item')")
    inspection = json.loads(manager.inspect_result())
    assert inspection["state"] == "needs_revision"

    manager.recover_degraded_finish("Correction budget exhausted.")

    assert state.finished is True
    assert state.finalization_mode == "system_recovery_with_advisories"
    assert state.review["coverage_warnings"]


def test_contract_semantic_checks_block_objective_plan_usage_gaps(tmp_path):
    state, manager = _agentic_tools(tmp_path)
    manager.tables = ["events.csv", "boroughs.csv"]
    manager.selection_plan = {"combination_strategy": "join"}
    state.analysis_contract["group_by"] = ["borough"]

    manager.run_code("print(42)  # events.csv")
    inspection = json.loads(manager.inspect_result())
    advisories = inspection["profile"]["contract_advisories"]

    assert "contract_grouping_missing_in_code" in advisories
    assert "selected_tables_not_loaded_in_code: boroughs.csv" in advisories
    assert "selection_strategy_not_evident_in_code: join" in advisories
    assert inspection["profile"]["correction_required"] is True


def test_coverage_counts_nested_top_five_as_five_semantic_items(tmp_path):
    _state, manager = _agentic_tools(tmp_path, question="Show the top 5 agencies")
    requirements, warnings, facts = manager._coverage({"top_5": ["A", "B", "C", "D", "E"]})

    assert facts["semantic_item_count"] == 5
    assert "return 5 ranked semantic items" in requirements
    assert warnings == []


def test_top_n_ignores_unrelated_number_words(tmp_path):
    _state, manager = _agentic_tools(
        tmp_path,
        question=(
            "Which top five districts have the highest combined values across "
            "the two disciplinary measures?"
        ),
    )
    requirements, warnings, facts = manager._coverage([{"district": item} for item in range(5)])

    assert facts["expected_ranked_items"] == 5
    assert requirements == ["return 5 ranked semantic items"]
    assert warnings == []


def test_coverage_recognizes_nyc_borough_codes(tmp_path):
    _state, manager = _agentic_tools(tmp_path, question="Show the result for each borough")
    requirements, warnings, facts = manager._coverage(
        [{"BORO": code, "value": 1} for code in ["K", "M", "Q", "R", "X"]]
    )

    assert "cover all five NYC boroughs, including valid zero-count groups" in requirements
    assert set(facts["boroughs_present"]) == {
        "bronx",
        "brooklyn",
        "manhattan",
        "queens",
        "staten island",
    }
    assert warnings == []


def test_coverage_problem_blocks_finish_but_allows_corrected_run(tmp_path):
    outputs = iter(
        [
            ('[{"name": "A"}]', [{"name": "A"}]),
            (
                '[{"name": "A"}, {"name": "B"}, {"name": "C"}]',
                [{"name": "A"}, {"name": "B"}, {"name": "C"}],
            ),
        ]
    )

    def execute(code, **_kwargs):
        raw, _structured = next(outputs)
        return "__PAYLOAD__" + raw, None, code

    state, manager = _agentic_tools(
        tmp_path, execute=execute, question="Which three agencies have the most?"
    )
    manager.evaluation_result_type = "table"
    manager.extract_payload = lambda raw: (
        raw.removeprefix("__PAYLOAD__"),
        json.loads(raw.removeprefix("__PAYLOAD__")),
        None,
    )
    manager.run_code("print('first')")
    first = json.loads(manager.inspect_result())
    assert first["profile"]["correction_required"] is True
    try:
        manager.finish_code(
            "verified",
            "verified",
            "verified",
            "verified",
            "verified",
            {},
            "Only one item was returned and requires correction.",
        )
    except ValueError as exc:
        assert "correct the code" in str(exc)
    else:
        raise AssertionError("coverage warning should block finish_code")

    assert '"ok": true' in manager.run_code(
        "result = df.sort_values('score', ascending=False).head(3)\nprint(result)"
    )
    second = json.loads(manager.inspect_result())
    assert second["profile"]["correction_required"] is False
    requirement = state.coverage_requirements[0]
    payload = manager.finish_code(
        "verified",
        "verified",
        "verified",
        "verified",
        "verified",
        {requirement: "Three items are present."},
        "The corrected result contains all three ranked agencies.",
    )
    assert payload.startswith("FINAL_PAYLOAD:")


def test_inspect_table_is_limited_and_returns_exact_load_command(tmp_path):
    (tmp_path / "table.csv").write_text(
        "Borough,Created Date\nManhattan,2024-01-01\nBrooklyn,2024-02-01\n",
        encoding="utf-8",
    )
    _state, manager = _agentic_tools(tmp_path)

    first = json.loads(manager.inspect_table("table.csv", "Borough,Created Date"))
    second = json.loads(manager.inspect_table("table.csv", "Borough"))

    assert first["ok"] is True
    assert first["columns"] == ["Borough", "Created Date"]
    assert "pd.read_csv" in first["load_command"]
    assert second["ok"] is True
    assert second["cached_sample"] is True
    assert "run_analysis" in second["next_action"]


def test_inspect_table_accepts_exact_selected_absolute_path(tmp_path):
    table = tmp_path / "table.csv"
    table.write_text("Borough,Value\nBrooklyn,1\n", encoding="utf-8")
    state, manager = _agentic_tools(tmp_path)

    response = json.loads(manager.inspect_table(str(table), "Borough"))

    assert response["ok"] is True
    assert response["table"] == "table.csv"
    assert state.inspected_tables == {"table.csv"}


def test_inspect_table_profiles_new_columns_from_same_cached_sample(tmp_path):
    (tmp_path / "table.csv").write_text(
        "Borough,Year,Value\nManhattan,2023,1\nBrooklyn,2024,2\n",
        encoding="utf-8",
    )
    state, manager = _agentic_tools(tmp_path)

    first = json.loads(manager.inspect_table("table.csv", "Borough"))
    second = json.loads(manager.inspect_table("table.csv", "Year"))

    assert first["cached_sample"] is False
    assert second["cached_sample"] is True
    assert "Year" in second["requested_column_profiles"]
    assert state.table_profiled_columns["table.csv"] == {"Borough", "Year"}


def test_reject_tables_requires_evidence_and_returns_structured_marker(tmp_path):
    (tmp_path / "table.csv").write_text("Year\n2020\n", encoding="utf-8")
    state, manager = _agentic_tools(tmp_path)
    manager.inspect_table("table.csv", "Year")

    response = manager.reject_tables(
        "The selected table cannot answer the requested 2023 question.",
        ["records for year 2023"],
        "The cached Year profile contains only the value 2020.",
    )

    assert response.startswith("REJECT_TABLES:")
    assert state.rejected_reason.startswith("The selected table")
    assert state.rejection_details["missing_requirements"] == ["records for year 2023"]


def _two_table_agentic_tools(tmp_path):
    (tmp_path / "a.csv").write_text("Year\n2020\n", encoding="utf-8")
    (tmp_path / "b.csv").write_text("Year\n2020\n", encoding="utf-8")
    state = CoderState()
    state.plan_validation = {
        "valid": True,
        "locked": False,
        "status": "verified",
        "revised_after_runtime_inspection": True,
    }
    manager = CoderTools(
        state,
        tables=["a.csv", "b.csv"],
        csv_dir=tmp_path,
        run_dir=tmp_path / "run",
        evaluation_result_type=None,
        resolve_code=lambda code, _tables, _csv_dir: (code, None),
        execute_code=lambda code, **_kwargs: ("value: 42", None, code),
        extract_payload=lambda raw: (raw, None, None),
        require_semantic_plan=False,
        require_analysis_manifest=False,
    )
    return state, manager


def test_reject_tables_splits_keep_and_skip_with_justification(tmp_path):
    state, manager = _two_table_agentic_tools(tmp_path)
    manager.inspect_table("a.csv", "Year")
    manager.inspect_table("b.csv", "Year")

    response = manager.reject_tables(
        "a.csv covers part of the answer, but b.csv has no matching rows.",
        ["records for the requested organisation"],
        "a.csv has the requested measure column; b.csv's Year values never match.",
        ban_tables={"b.csv": "Year values never match the requested organisation's records"},
    )

    assert response.startswith("REJECT_TABLES:")
    # Only the explicitly-banned table is excluded; the other selected table
    # is kept by default, even without an explicit endorsement.
    assert state.rejection_keep_tables == ["a.csv"]
    assert state.rejection_skip_tables == ["b.csv"]


def test_reject_tables_rejects_unjustified_ban_tables(tmp_path):
    state, manager = _two_table_agentic_tools(tmp_path)
    manager.inspect_table("a.csv", "Year")
    manager.inspect_table("b.csv", "Year")

    with pytest.raises(ValueError, match="concrete evidence"):
        manager.reject_tables(
            "Neither table contains the requested organisation.",
            ["records for the requested organisation"],
            "Both tables lack the requested organisation entirely.",
            ban_tables={"a.csv": "bad"},
        )


def test_reject_data_forwards_ban_tables_to_reject_tables(tmp_path):
    state, manager = _two_table_agentic_tools(tmp_path)
    manager.inspect_table("a.csv", "Year")
    manager.inspect_table("b.csv", "Year")

    manager.reject_data(
        "a.csv covers part of the answer, but b.csv has no matching rows.",
        ["records for the requested organisation"],
        "a.csv has the requested measure column; b.csv's Year values never match.",
        ban_tables={"b.csv": "Year values never match the requested organisation's records"},
    )

    assert state.rejection_keep_tables == ["a.csv"]
    assert state.rejection_skip_tables == ["b.csv"]


def test_reject_tables_blocks_year_column_claim_when_metadata_has_period(tmp_path):
    (tmp_path / "table.csv").write_text("Value\n1\n", encoding="utf-8")
    state = CoderState()
    manager = CoderTools(
        state,
        tables=["table.csv"],
        csv_dir=tmp_path,
        run_dir=tmp_path / "run",
        evaluation_result_type=None,
        question="How many records were there in fiscal year 2023?",
        table_metadata={"table.csv": {"title": "Fiscal Year 2023 records"}},
        resolve_code=lambda code, _tables, _csv_dir: (code, None),
        execute_code=lambda code, **_kwargs: ("1", None, code),
        extract_payload=lambda raw: (raw, None, None),
    )
    manager.inspect_table("table.csv")

    try:
        manager.reject_tables(
            "The selected table cannot answer the fiscal year 2023 question.",
            ["a fiscal year column for 2023"],
            "The inspected schema does not contain a dedicated fiscal year column.",
        )
    except ValueError as exc:
        assert "rejection_not_proven" in str(exc)
    else:
        raise AssertionError("Metadata-backed periods must block table rejection")
    assert state.rejected_reason == ""
    assert state.lifecycle == CoderLifecycle.NEEDS_REVISION


def test_reject_tables_blocks_year_column_for_dataset_edition(tmp_path):
    (tmp_path / "table.csv").write_text("sub_code,elevation\n1,2\n", encoding="utf-8")
    state, manager = _agentic_tools(
        tmp_path,
        question="Using the 2024 NYC GIS hydrography dataset, summarize each subcode.",
    )
    manager.inspect_table("table.csv")

    with pytest.raises(ValueError, match="rejection_not_proven"):
        manager.reject_tables(
            "The selected hydrography table cannot be filtered to 2024.",
            ["a year or date column for 2024"],
            "The inspected schema does not contain a year or date column.",
        )

    assert state.rejected_reason == ""


def test_reject_tables_blocks_missing_borough_rows_as_insufficient_evidence(tmp_path):
    (tmp_path / "table.csv").write_text("Borough,Value\nBrooklyn,1\nQueens,2\n", encoding="utf-8")
    state, manager = _agentic_tools(tmp_path, question="Show each borough")
    manager.inspect_table("table.csv", "Borough")

    try:
        manager.reject_tables(
            "The selected table contains only two boroughs rather than all five.",
            ["rows for all five NYC boroughs"],
            "The Borough profile contains only Brooklyn and Queens in the sample.",
        )
    except ValueError as exc:
        assert "rejection_not_proven" in str(exc)
    else:
        raise AssertionError("Missing borough rows alone must not reject tables")
    assert state.rejected_reason == ""


def test_proven_missing_essential_column_is_not_blocked_by_other_temporal_columns(tmp_path):
    (tmp_path / "table.csv").write_text("Year,Value\n2023,1\n", encoding="utf-8")
    state, manager = _agentic_tools(
        tmp_path,
        question="How many records did each agency report in 2023?",
    )
    manager.inspect_table("table.csv", "Year")

    response = manager.reject_tables(
        "The required agency column is missing from the selected schema.",
        ["an agency column"],
        "The inspected schema contains only Year and Value and does not contain an agency column.",
    )

    assert response.startswith("REJECT_TABLES:")


def test_diagnostic_output_is_retryable_and_not_inspectable_as_result(tmp_path):
    state, manager = _agentic_tools(
        tmp_path,
        execute=lambda code, **_kwargs: ("Columns: ['A', 'B']", None, code),
    )
    manager.evaluation_result_type = "table"
    manager.extract_payload = lambda raw: (raw, None, "missing payload")

    response = json.loads(manager.run_code("print('columns')"))

    assert response["ok"] is False
    assert response["error"]["category"] == "diagnostic_output"
    assert state.raw_result is None
    assert json.loads(manager.inspect_result())["ok"] is False


def test_runtime_analysis_manifest_enriches_operation_trace(tmp_path):
    (tmp_path / "table.csv").write_text("group,value\na,1\nb,2\n", encoding="utf-8")
    manifest = {
        "used_tables": ["table.csv"],
        "used_columns": ["group", "value"],
        "filters": [{"column": "value", "rows_before": 2, "rows_after": 2}],
        "grouping": ["group"],
        "aggregations": ["sum(value)"],
        "joins": [],
        "ordering": "value descending",
        "limit": 2,
        "output_columns": ["group", "value"],
        "result_type": "table",
    }
    raw = (
        "__LAKEGEN_ANALYSIS_MANIFEST__" + json.dumps(manifest) + "\n"
        "__LAKEGEN_EVAL_JSON__"
        + json.dumps([{"group": "b", "value": 2}, {"group": "a", "value": 1}])
    )
    state, manager = _agentic_tools(tmp_path, execute=lambda code, **_: (raw, None, code))
    manager.require_analysis_manifest = True
    manager.evaluation_result_type = "table"
    manager.extract_payload = lambda value: (
        '[{"group":"b","value":2},{"group":"a","value":1}]',
        [{"group": "b", "value": 2}, {"group": "a", "value": 1}],
        None,
    )
    response = json.loads(manager.run_code("print('runtime payload')"))
    assert response["ok"] is True
    assert state.operation_trace["manifest_provided"] is True
    assert state.operation_trace["filter_steps"][0]["rows_before"] == 2
    assert state.operation_trace["grouping_columns"] == ["group"]


def test_missing_analysis_manifest_is_retryable_protocol_failure(tmp_path):
    (tmp_path / "table.csv").write_text("value\n42\n", encoding="utf-8")
    state, manager = _agentic_tools(tmp_path)
    manager.require_analysis_manifest = True
    response = json.loads(manager.run_code("print(42)"))
    assert response["ok"] is False
    assert response["error"]["category"] == "manifest_missing"
    assert state.raw_result is None


def test_partial_analysis_manifest_is_rejected_with_diagnostics(tmp_path):
    raw = '__LAKEGEN_ANALYSIS_MANIFEST__{"used_tables":["table.csv"]}\n__LAKEGEN_EVAL_JSON__42'
    state, manager = _agentic_tools(tmp_path, execute=lambda code, **_: (raw, None, code))
    manager.require_analysis_manifest = True
    response = json.loads(manager.run_code("print('table.csv')"))
    assert response["ok"] is False
    assert response["error"]["category"] == "manifest_invalid"
    assert "missing required field: aggregations" in response["error"]["diagnostics"]


def test_run_code_rejects_hallucinated_table_path_with_allowed_command(tmp_path):
    (tmp_path / "table.csv").write_text("value\n42\n", encoding="utf-8")
    state, manager = _agentic_tools(tmp_path)

    response = json.loads(
        manager.run_code("import pandas as pd\ndf = pd.read_csv('/wrong/table.csv')\nprint(df)")
    )

    assert response["error"]["category"] == "invalid_table_path"
    assert "table.csv" in response["error"]["allowed_load_commands"][0]
    assert state.finished is False


def test_column_resolver_preserves_exact_names_and_normalizes_generated_aliases():
    columns = [
        "AGENCY EXPENDITURES",
        "Construction_Year",
        "FISCAL YEAR",
        "AGENCY NAME",
        "TOTAL AMOUNT",
    ]

    assert resolve_column_name("agency_expenditures", columns) == "AGENCY EXPENDITURES"
    assert resolve_column_name("construction year", columns) == "Construction_Year"
    assert resolve_column_name("fiscal_year", columns) == "FISCAL YEAR"
    assert resolve_column_name("agency_name", columns) == "AGENCY NAME"
    assert resolve_column_name("total_amount", columns) == "TOTAL AMOUNT"
    assert resolve_column_name("agy_nm", columns) is None


def test_generated_code_preflight_rewrites_column_contexts_and_validates_required():
    result = resolve_generated_code_columns(
        "required_col = 'construction_year'\n"
        "required = {'agency_name', 'total_amount'}\n"
        "out = df.groupby('agency_name')['total_amount'].sum()\n",
        ["Construction_Year", "AGENCY NAME", "TOTAL AMOUNT"],
    )

    assert "Construction_Year" in result.code
    assert "AGENCY NAME" in result.code
    assert "TOTAL AMOUNT" in result.code
    assert result.unresolved_required == ()

    invalid = resolve_generated_code_columns("required_cols = {'invented_metric'}", ["Real Metric"])
    assert invalid.unresolved_required == ("invented_metric",)


def test_preflight_rejects_unresolved_read_without_consuming_execution(tmp_path):
    (tmp_path / "table.csv").write_text("value\n1\n", encoding="utf-8")
    state, manager = _agentic_tools(tmp_path)
    manager.resolve_code = _resolve_and_validate_columns

    response = json.loads(manager.run_code("print(df['invented_metric'])"))

    assert response["error"]["category"] == "column_resolution_error"
    assert response["execution_consumed"] is False
    assert state.run_count == 0


def test_series_mapping_keys_are_recognized_as_generated_columns():
    code = "result = pd.Series({'TotalTons': df['value'].sum()})"

    assert generated_column_names(code) == {"TotalTons"}
    resolution = resolve_generated_code_columns(code, ["value"])
    assert resolution.unresolved_required == ()


def test_generated_columns_do_not_fail_source_column_preflight():
    result = resolve_generated_code_columns(
        "df['year'] = df['Issue Date'].str[:4]\n"
        "summary = df.groupby('Borough').agg(total_permits=('Permit ID', 'size'))\n"
        "required_cols = {'Issue Date', 'Borough', 'year', 'total_permits'}\n",
        ["Issue Date", "Borough", "Permit ID"],
    )

    assert result.unresolved_required == ()


def test_unread_generated_looking_column_still_fails_preflight():
    result = resolve_generated_code_columns(
        "required_cols = {'total_permits'}\nout = df.groupby('Borough')['total_permits'].sum()\n",
        ["Borough", "Permit ID"],
    )

    assert result.unresolved_required == ("total_permits",)


def test_preflight_accepts_labels_the_program_writes():
    # Programs the preflight refused in the OrQA benchmark runs (2026-12-04), reduced: each reads only labels it
    # writes itself, so none may be refused as a missing source column.
    columns = ["dateobserved", "laeq_d", "laeq_n", "status", "value", "k", "Agency Name"]
    programs = {
        "dict rows read back": "rows = []\nfor s, d in tables.items():\n"
        "    rows.append({'street': s, 'diff': d['laeq_d'].mean() - d['laeq_n'].mean()})\n"
        "res = pd.DataFrame(rows)\nbest = res.sort_values('diff')['street'].iloc[0]\n",
        "plain dict results": "out = [{'delta': 1.0, 'sensor': 'a'}]\n"
        "top = max(out, key=lambda r: r['delta'])\nprint(top['sensor'])\n",
        "function returns a record": "def f(d):\n    return {'mes': 1, 'laeq_mes': d['laeq_d'].max()}\n"
        "r = f(df)\nprint(r['mes'], r['laeq_mes'])\n",
        "merge suffixes": "m = a.merge(b, on='k', suffixes=('_2022', '_2025'))\n"
        "m['increase'] = m['value_2025'] - m['value_2022']\n",
        "default merge suffixes": "m = a.merge(b, on='k')\nprint(m['value_x'] - m['value_y'])\n",
        "join suffixes": "m = a.join(b, lsuffix='_cadiz', rsuffix='_carles')\nprint(m['laeq_d_cadiz'])\n",
        "f-string label": "rates = pd.DataFrame()\nfor y in (2012, 2013):\n"
        "    rates[f'rate_{y}'] = df['value']\nprint(rates['rate_2012'])\n",
        "rename lambda": "e = df.rename(columns=lambda c: f'Exec_{c}')\nprint(e['Exec_Agency Name'])\n",
        "rename mapping variable": "names = {'value': 'per100k'}\nd = df.rename(columns=names)\n"
        "print(d['per100k'])\n",
        "pivoted data values": "p = df[df['status'].isin(['New', 'Updated'])]"
        ".pivot(index='k', columns='status', values='value')\nprint(p['New'] - p['Updated'])\n",
        "columns of a constructor": "t = pd.DataFrame(data, columns=['street', 'mean'])\nprint(t['mean'])\n",
        "merge indicator": "m = a.merge(b, on='k', how='outer', indicator=True)\nprint(m['_merge'])\n",
    }
    for label, code in programs.items():
        result = resolve_generated_code_columns(code, columns)
        assert result.unresolved_required == (), label


def test_preflight_still_refuses_source_columns_the_program_never_writes():
    columns = ["dateobserved", "laeq_d", "value", "k"]
    programs = {
        "read inside a record": (
            "rows = [{'mean': df['invented_metric'].mean()}]\n",
            "invented_metric",
        ),
        "agg mapping key": (
            "spec = {'invented_metric': 'mean'}\nout = df.agg(spec)\nprint(df['invented_metric'])\n",
            "invented_metric",
        ),
        "astype mapping key": (
            "df = df.astype({'invented_metric': float})\nprint(df['invented_metric'])\n",
            "invented_metric",
        ),
        "rename source key": (
            "d = df.rename(columns={'invented_metric': 'x'})\nprint(df['invented_metric'])\n",
            "invented_metric",
        ),
        "suffix on a missing stem": (
            "m = a.merge(b, on='k', suffixes=('_a', '_b'))\nprint(m['invented_a'])\n",
            "invented_a",
        ),
    }
    for label, (code, missing) in programs.items():
        result = resolve_generated_code_columns(code, columns)
        assert result.unresolved_required == (missing,), label


def test_code_generator_schema_uses_exact_file_columns_not_solr_field_aliases():
    frame = pd.DataFrame({"Mbps Bandwidth": [10], "Construction Year": [2020]})

    labels = _exact_column_labels(frame)

    assert labels[0].startswith("Mbps Bandwidth(")
    assert labels[1].startswith("Construction Year(")
    assert all("mbps_bandwidth" not in label for label in labels)


def test_coder_context_levels_control_table_metadata(tmp_path):
    table = tmp_path / "table.csv"
    table.write_text("City,Population\nBologna,390000\n", encoding="utf-8")

    full = _build_coder_tables_info([table.name], tmp_path, CoderContextLevel.FULL)
    schema_only = _build_coder_tables_info([table.name], tmp_path, CoderContextLevel.SCHEMA_ONLY)
    minimal = _build_coder_tables_info([table.name], tmp_path, CoderContextLevel.MINIMAL)

    assert "LOAD:" in full and "Columns (2):" in full and "Sample:" in full
    assert "Bologna" in full
    assert "LOAD:" in schema_only and "Columns (2):" in schema_only
    assert "Sample:" not in schema_only and "Bologna" not in schema_only
    assert "LOAD:" in minimal
    assert "Columns" not in minimal and "Sample:" not in minimal


def test_coder_context_adds_bounded_resource_and_column_semantics(tmp_path):
    table = tmp_path / "projects.csv"
    table.write_text(
        "sip_year,end_date,Shape_Leng\n2016,2017-01-02,100\n",
        encoding="utf-8",
    )
    metadata = {
        table.name: {
            "title": "Vision Zero Street Improvement Projects",
            "publisher": "NYC Department of Transportation",
            "resource_name": "Street Improvement Projects.csv",
            "description": "Project corridors and their program years.",
            "columns": [
                {"name": "sip_year", "description": "Street Improvement Project program year."},
                {"name": "end_date", "description": "Recorded project end date."},
            ],
        }
    }

    context = _build_coder_tables_info([table.name], tmp_path, CoderContextLevel.FULL, metadata)

    assert "Resource title: Vision Zero" in context
    assert "Publisher: NYC Department of Transportation" in context
    assert "Resource name: Street Improvement Projects.csv" in context
    assert "sip_year: Street Improvement Project program year." in context
    assert "Temporal ambiguity: sip_year, end_date" in context


def test_inspect_table_exposes_requested_column_metadata_and_ambiguity(tmp_path):
    (tmp_path / "table.csv").write_text(
        "sip_year,end_date,value\n2016,2017-01-02,1\n", encoding="utf-8"
    )
    metadata = {
        "table.csv": {
            "title": "Projects",
            "description": "Program-year project records.",
            "columns": [
                {"name": "sip_year", "description": "Official program year."},
                {"name": "end_date", "description": "Operational end date."},
            ],
        }
    }
    _state, manager = _agentic_tools(tmp_path, table_metadata=metadata)

    payload = json.loads(manager.inspect_table("table.csv", "sip_year,end_date"))

    assert payload["resource_metadata"]["title"] == "Projects"
    assert (
        payload["requested_column_profiles"]["sip_year"]["metadata_description"]
        == "Official program year."
    )
    assert payload["semantic_ambiguities"]["temporal_columns"] == ["sip_year", "end_date"]


def test_keyerror_message_points_at_stale_label_after_rename():
    from lakegen.pipeline.coding.agent import _execute_code

    code = (
        "import pandas as pd\n"
        "df = pd.DataFrame({'Entity': ['A'], 'Amount': [1]})\n"
        "top = df.rename(columns={'Entity': 'entity'})\n"
        "print(top['Entity'].iloc[0])\n"
    )
    _out, error, _code = _execute_code(code)

    assert "AT THE FAILING LINE" in error
    assert "Failing line 4: `print(top['Entity'].iloc[0])`" in error
    assert "maps 'Entity' to ['entity']" in error
    assert "use the EXACT column name" not in error


def test_full_file_profile_marks_snapshot_stamps_and_presence_flags(tmp_path):
    from lakegen.pipeline.coding.agent import _temporal_value_profile

    path = tmp_path / "t.parquet"
    pd.DataFrame(
        {
            "Dataset_Da": ["2023/05/16 00:00:00+00"] * 4,
            "DEFECT": ["OpenDefect", None, None, "OpenDefect"],
            "Unit": ["SL"] * 4,
        }
    ).to_parquet(path)

    text = "\n".join(_temporal_value_profile(path, ["Dataset_Da", "DEFECT", "Unit"]))

    assert "Dataset_Da: every row = '2023/05/16 00:00:00+00' (snapshot/edition date stamp" in text
    assert "DEFECT: only non-null value is 'OpenDefect', 2/4 rows null (presence flag" in text
    assert "Unit: every row = 'SL' (constant" in text


def test_numeric_codes_reported_only_when_outside_column_range():
    from lakegen.pipeline.coding.tools.quality.data_quality import profile_column_quality

    assert profile_column_quality(pd.Series([10, 50, 999, 2000, 1500000, 70, 30])) is None
    flagged = profile_column_quality(pd.Series([3, 5, 8, 2, 4, -1, -1, 6, 7]))
    assert flagged["possible_missing_codes"] == {"-1": 2}


def test_snapshot_stamp_years_detects_constant_date_columns(tmp_path):
    from lakegen.pipeline.coding.tools.quality.data_quality import snapshot_stamp_years

    path = tmp_path / "t.parquet"
    pd.DataFrame(
        {
            "Dataset_Da": ["2023/05/16 00:00:00+00"] * 3,
            "date_licen": ["2001/01/02", None, "2019/03/04"],
        }
    ).to_parquet(path)

    assert snapshot_stamp_years(path) == {"2023"}


def test_advisory_brief_prompt_is_opt_in():
    from lakegen.llm.prompts import PromptManager

    pm = PromptManager()
    strict = pm.render("code_generator", "agentic_system_prompt")
    advisory = pm.render("code_generator", "agentic_system_prompt", brief_advisory=True)

    assert "exact runtime columns, explicit question filters" in strict
    assert "proposals to verify" not in strict
    assert "proposals to verify against the question and the data evidence" in advisory


def test_auto_repair_patches_only_the_failing_post_rename_reference():
    from lakegen.pipeline.coding.agent import _execute_code

    code = (
        "import pandas as pd\n"
        "df = pd.DataFrame({'Entity': ['A', 'B'], 'Amount': [1, 5]})\n"
        "agg = df.groupby('Entity', as_index=False)['Amount'].sum()\n"
        "agg = agg.rename(columns={'Entity': 'entity'})\n"
        "row = agg.iloc[agg['Amount'].idxmax()]\n"
        "print(row['Entity'])\n"
    )
    _out, error, clean = _execute_code(code)
    patched = CoderTools._auto_repair_renamed_column(clean, error)

    assert patched is not None
    assert "print(row['entity'])" in patched
    assert "groupby('Entity'" in patched
    out, retry_error, _ = _execute_code(patched)
    assert retry_error is None and out == "B"


def test_auto_repair_declines_without_rename_evidence():
    error = "FATAL ERROR: KeyError for column 'X'. Failing line 2: `y = df['X']`."
    assert CoderTools._auto_repair_renamed_column("df = 1\ny = df['X']", error) is None


def test_the_coder_hands_its_placeholder_the_whole_text_so_far(monkeypatch):
    """The agent streams pieces; the placeholder, like the keyword writer's, is given the whole text."""
    from types import SimpleNamespace

    from lakegen.llm import agent_runner
    from lakegen.pipeline.coding.agent import _run_coder_agent

    def run_agent_workflow(*, emit_stream, **_kwargs):
        for piece in ("I will", " ", " ", "", "\n**tool #1**\n"):
            emit_stream(piece)
        return "done"

    monkeypatch.setattr(agent_runner, "run_agent_workflow", run_agent_workflow)
    shown = []
    placeholder = SimpleNamespace(markdown=shown.append)

    response, exhausted = _run_coder_agent(
        object(),
        "system",
        "user",
        state=SimpleNamespace(),
        manager=SimpleNamespace(get_tools=list),
        stream_placeholder=placeholder,
        cancel_check=None,
    )

    assert (response, exhausted) == ("done", False)
    assert shown == ["I will", "I will ", "I will  ", "I will  \n**tool #1**\n"]


def test_the_coder_tool_blocks_name_the_tool_without_a_phase():
    from types import SimpleNamespace

    from lakegen.llm.agent_activity import format_phase2_tool_call, format_phase2_tool_result

    call = SimpleNamespace(tool_name="run_analysis", tool_kwargs={"code": "print(1)"})
    result = SimpleNamespace(
        tool_name="run_analysis", tool_output=SimpleNamespace(content="1", is_error=False)
    )
    unknown = SimpleNamespace(tool_name="peek", tool_kwargs={})

    assert "**Tool #3: Run analysis**\n- Tool: `run_analysis`" in format_phase2_tool_call(call, 3)
    assert "**Tool #3 result**\n- Tool: `run_analysis`\n- Status: `done`" in (
        format_phase2_tool_result(result, 3)
    )
    assert "**Tool #4: peek**" in format_phase2_tool_call(unknown, 4)
    assert "Phase 2" not in format_phase2_tool_call(call, 3) + format_phase2_tool_result(result, 3)
