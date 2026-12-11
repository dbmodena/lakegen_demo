"""Deterministic functional evaluation for generated data-analysis code."""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter, defaultdict, deque
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from itertools import chain, combinations, pairwise
from typing import Any

EVALUATION_MARKER = "__LAKEGEN_EVAL_JSON__"
_FLOAT_REL_TOL = 1e-6
_FLOAT_ABS_TOL = 1e-8
_ORDER_WORDS = re.compile(
    r"\b(sorted|ordered|order|ascending|descending|top|highest|lowest|rank(?:ed)?)\b",
    re.IGNORECASE,
)
_ORDER_NOT_REQUIRED = re.compile(r"\border\s+(?:is\s+)?not\s+required\b", re.IGNORECASE)
# The one column of a plain list of values read as records. Columns are mapped by
# normalized name before value, so the name must not normalize like a real column
# (``value``, ``item``): the result's own column of that name would take it.
_LIST_ITEM_COLUMN = "__lakegen_list_item__"


def evaluation_output_instruction() -> str:
    """Require complete structured output without prescribing its shape."""
    return (
        "\n\n[FUNCTIONAL EVALUATION OUTPUT — REQUIRED]\n"
        "This run is part of an end-to-end API experiment. Compute the answer "
        "normally, but preserve the "
        "COMPLETE, untruncated answer in a JSON-serializable value named "
        "`evaluation_value`. Include every quantity and identifying field the "
        "question asks for. Convert a DataFrame with "
        "`dataframe.to_dict(orient='records')` and NumPy scalar values with `.item()` when "
        "needed. Your final and only print must be exactly equivalent to:\n"
        f"`print('{EVALUATION_MARKER}' + json.dumps(evaluation_value, default=str))`\n"
        "Import `json`. Do not truncate, summarize, round, or hardcode "
        "`evaluation_value`.\n"
    )


def extract_evaluation_payload(stdout: str) -> tuple[str, Any | None, str | None]:
    """Extract the marked JSON value and return clean output, value, and error."""
    marker_position = stdout.rfind(EVALUATION_MARKER)
    if marker_position < 0:
        return stdout, None, "structured evaluation marker was not emitted"

    prefix = stdout[:marker_position].rstrip()
    encoded = stdout[marker_position + len(EVALUATION_MARKER) :].strip()
    try:
        value = json.loads(encoded)
    except json.JSONDecodeError as exc:
        return stdout, None, f"invalid structured evaluation JSON: {exc}"

    if isinstance(value, list) and len(value) > 10:
        clean = f"Total items: {len(value)}\n" + json.dumps(
            value[:5], ensure_ascii=False, default=str
        )
    else:
        clean = json.dumps(value, ensure_ascii=False, default=str)
    if prefix:
        clean = f"{prefix}\n{clean}"
    return clean, value, None


def _normalized_column(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).casefold())


def _order_required(description: str) -> bool:
    return bool(_ORDER_WORDS.search(description) and not _ORDER_NOT_REQUIRED.search(description))


def _is_null(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float):
        return math.isnan(value)
    return False


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool) or _is_null(value):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        stripped = value.strip().replace(",", "")
        negative = stripped.startswith("(") and stripped.endswith(")")
        if negative:
            stripped = stripped[1:-1].strip()
        stripped = re.sub(r"^[€£$]\s*", "", stripped)
        if stripped.endswith("%"):
            stripped = stripped[:-1].strip()
        try:
            number = float(stripped)
            return -number if negative else number
        except ValueError:
            return None
    return None


def _numeric_candidates(value: Any) -> list[float]:
    """Return lossless numeric interpretations for common result formats."""
    number = _numeric(value)
    if number is None:
        return []
    candidates = [number]
    if isinstance(value, str) and value.strip().endswith("%"):
        candidates.append(number / 100.0)
    return candidates


def _values_equal(
    left: Any,
    right: Any,
    *,
    rel_tol: float = _FLOAT_REL_TOL,
    abs_tol: float = _FLOAT_ABS_TOL,
) -> bool:
    if _is_null(left) or _is_null(right):
        return _is_null(left) and _is_null(right)
    left_numbers = _numeric_candidates(left)
    right_numbers = _numeric_candidates(right)
    if left_numbers and right_numbers:
        return any(
            math.isclose(
                left_number,
                right_number,
                rel_tol=rel_tol,
                abs_tol=abs_tol,
            )
            for left_number in left_numbers
            for right_number in right_numbers
        )
    return str(left).strip() == str(right).strip()


def _records(value: Any, expected_columns: Sequence[str]) -> list[dict[str, Any]] | None:
    """A value as records, or None when it has no record shape.

    A list of records, a mapping of equal-length columns and a single mapping
    are records already. A list of plain values is one column: named
    ``_LIST_ITEM_COLUMN`` when no column is expected (a reference read on its
    own), else the one expected column, which also takes a lone scalar.

    Args:
        value: The reference or result value.
        expected_columns: The reference's columns; empty when reading the reference.

    Returns:
        The records, or None.
    """
    if isinstance(value, Mapping):
        if value and all(isinstance(item, (list, tuple)) for item in value.values()):
            lengths = {len(item) for item in value.values()}
            if len(lengths) == 1:
                return [
                    {str(column): values[index] for column, values in value.items()}
                    for index in range(next(iter(lengths)))
                ]
        return [dict(value)]
    if not isinstance(value, list):
        if len(expected_columns) == 1:
            return [{expected_columns[0]: value}]
        return None
    if not value:
        return []
    if all(isinstance(item, Mapping) for item in value):
        return [dict(item) for item in value]
    if len(expected_columns) == 1:
        return [{expected_columns[0]: item} for item in value]
    if not expected_columns and not any(isinstance(item, (Mapping, list, tuple)) for item in value):
        return [{_LIST_ITEM_COLUMN: item} for item in value]
    return None


def _single_value(value: Any) -> tuple[Any, bool]:
    """Return a scalar candidate and whether it is unambiguously single-valued."""
    if isinstance(value, Mapping):
        if len(value) == 1:
            return _single_value(next(iter(value.values())))
        return value, False
    if isinstance(value, list):
        if len(value) == 1:
            return _single_value(value[0])
        return value, False
    return value, True


def _column_map(expected_columns: Sequence[str], actual_columns: Sequence[str]) -> dict[str, str]:
    actual_by_normalized = {_normalized_column(column): column for column in actual_columns}
    return {
        expected: actual_by_normalized[_normalized_column(expected)]
        for expected in expected_columns
        if _normalized_column(expected) in actual_by_normalized
    }


def _value_multisets_equal(left: Sequence[Any], right: Sequence[Any]) -> bool:
    """Compare column values without relying on row order."""
    if len(left) != len(right):
        return False
    keys = _row_keys(
        [(left, right, None, (_FLOAT_REL_TOL, _FLOAT_ABS_TOL))], len(left) * len(right)
    )
    if keys is not None:
        return Counter(keys[0]) == Counter(keys[1])
    unmatched = set(range(len(right)))
    for left_value in left:
        match = next(
            (index for index in sorted(unmatched) if _values_equal(left_value, right[index])),
            None,
        )
        if match is None:
            return False
        unmatched.remove(match)
    return True


def _semantic_column_map(
    expected_rows: Sequence[Mapping[str, Any]],
    actual_rows: Sequence[Mapping[str, Any]],
    expected_columns: Sequence[str],
    actual_columns: Sequence[str],
) -> dict[str, str]:
    """Resolve exact names first, then unique value-equivalent aliases."""
    mapping = _column_map(expected_columns, actual_columns)
    remaining_expected = [column for column in expected_columns if column not in mapping]
    used_actual = set(mapping.values())
    remaining_actual = [column for column in actual_columns if column not in used_actual]
    if not remaining_expected or len(remaining_expected) > len(remaining_actual):
        return mapping

    candidates: dict[str, list[str]] = {}
    for expected_column in remaining_expected:
        expected_values = [row.get(expected_column) for row in expected_rows]
        candidates[expected_column] = [
            actual_column
            for actual_column in remaining_actual
            if _value_multisets_equal(
                expected_values,
                [row.get(actual_column) for row in actual_rows],
            )
        ]
        if not candidates[expected_column]:
            return mapping

    solutions: list[dict[str, str]] = []

    def search(index: int, current: dict[str, str], used: set[str]) -> None:
        if len(solutions) > 1:
            return
        if index == len(remaining_expected):
            solutions.append(dict(current))
            return
        expected_column = remaining_expected[index]
        for actual_column in candidates[expected_column]:
            if actual_column in used:
                continue
            current[expected_column] = actual_column
            used.add(actual_column)
            search(index + 1, current, used)
            used.remove(actual_column)
            current.pop(expected_column, None)

    search(0, {}, set())
    if len(solutions) == 1:
        mapping.update(solutions[0])
    return mapping


def _rows_equal(
    expected: Mapping[str, Any],
    actual: Mapping[str, Any],
    columns: Mapping[str, str],
    tolerances: Mapping[str, tuple[float, float]] | None = None,
) -> bool:
    return all(
        _values_equal(
            expected.get(expected_column),
            actual.get(actual_column),
            rel_tol=(tolerances or {}).get(expected_column, (_FLOAT_REL_TOL, _FLOAT_ABS_TOL))[0],
            abs_tol=(tolerances or {}).get(expected_column, (_FLOAT_REL_TOL, _FLOAT_ABS_TOL))[1],
        )
        for expected_column, actual_column in columns.items()
    )


# Pairing equal values. The comparisons below pair each reference value (or row) with the first
# unmatched result value equal to it; comparing pair by pair costs the product of their counts,
# which a result of 278,230 rows (TARGET's bird_406) turned into days. Numbers are equal within
# a tolerance, so values cannot simply be hashed. But when every value of a column is null, text
# or a single number, and no two of the column's distinct numbers lie within its tolerance, two
# values are equal exactly when their keys are: the pairing then runs on dictionaries, in linear
# time, with the same pairs as before. Other columns are still compared pair by pair while that
# stays under _COMPARISON_BUDGET; beyond it, their numbers are rounded to the tolerance's digits
# and the evaluation says ``approximate_matching``.
_COMPARISON_BUDGET = 5_000_000
_KEYED_COMPARISON_BUDGET = 20_000_000
_APPROXIMATE_COLUMN_SETS = 64
_approximated: ContextVar[bool] = ContextVar("lakegen_code_approximated", default=False)

Key = tuple[Any, ...]
# A column to key: its reference values, its result values, the lenient scale it is compared
# at (None: ``_values_equal``), and its numeric tolerance (rel, abs).
_KeyColumn = tuple[Sequence[Any], Sequence[Any], float | None, tuple[float, float]]


def _key(value: Any, side: int, index: int, scale: float | None) -> Key | None:
    """A value's key under ``_values_equal`` (scale None) or ``_cell_match`` at ``scale``.

    Args:
        value: The value.
        side: 0 for a reference value, 1 for a result value (the scale applies to the reference).
        index: The value's position, which keeps a value that equals nothing apart.
        scale: The lenient scale, or None.

    Returns:
        The key, or None when the value has none (not null, text or a single number).
    """
    if scale is None or scale == 1.0:
        if _is_null(value):
            return ("null",)
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            return None
        numbers = _numeric_candidates(value)
        if len(numbers) > 1 or (numbers and math.isnan(numbers[0])):
            return None
        if numbers:
            return ("n", numbers[0])
        text = str(value).strip()
        return ("s", text if scale is None else text.casefold())
    number = _numeric(value)
    if number is None or math.isnan(number):
        return ("none", side, index)
    return ("n", number * scale if side == 0 else number)


def _rounded(number: float, tolerance: tuple[float, float]) -> float:
    """A number rounded to the digits its relative tolerance keeps."""
    rel, absolute = tolerance
    if not math.isfinite(number):
        return number
    if abs(number) <= absolute:
        return 0.0
    digits = 15 if rel <= 0 else min(15, max(1, round(-math.log10(rel))))
    return float(f"{number:.{digits}g}")


def _rounded_key(
    value: Any, side: int, index: int, scale: float | None, tolerance: tuple[float, float]
) -> Key:
    """An approximate key for any value: ``_key`` with numbers rounded (``_rounded``)."""
    if scale is None or scale == 1.0:
        if _is_null(value):
            return ("null",)
        numbers = _numeric_candidates(value)
        if numbers and not math.isnan(numbers[0]):
            return ("n", _rounded(numbers[0], tolerance))
        text = str(value).strip()
        return ("s", text.casefold() if scale == 1.0 and isinstance(value, str) else text)
    number = _numeric(value)
    if number is None or math.isnan(number):
        return ("none", side, index)
    return ("n", _rounded(number * scale if side == 0 else number, tolerance))


def _exact_keys(column: _KeyColumn) -> tuple[list[Key], list[Key]] | None:
    """A column's keys when equal keys mean equal values (see above), else None."""
    left, right, scale, tolerance = column
    keys: tuple[list[Key], list[Key]] = ([], [])
    for side, values in enumerate((left, right)):
        for index, value in enumerate(values):
            key = _key(value, side, index, scale)
            if key is None:
                return None
            keys[side].append(key)
    numbers = sorted({key[1] for key in chain(*keys) if key[0] == "n"})
    rel, absolute = tolerance
    # Twice the tolerance: no two distinct numbers, adjacent or not, are within it.
    if any(math.isclose(a, b, rel_tol=2 * rel, abs_tol=2 * absolute) for a, b in pairwise(numbers)):
        return None
    return keys


def _row_keys(
    columns: Sequence[_KeyColumn], comparisons: int
) -> tuple[list[Key], list[Key]] | None:
    """The rows' keys over ``columns`` (one key per column), when they can stand for the rows.

    Args:
        columns: The columns compared, each a ``_KeyColumn``.
        comparisons: What comparing the rows pair by pair would cost.

    Returns:
        The reference rows' and result rows' keys: exact ones, or rounded ones (and the
        evaluation marked approximate) for the columns without exact keys when the pair by
        pair comparison would pass ``_COMPARISON_BUDGET``; None when the rows are to be
        compared pair by pair.
    """
    found = [_exact_keys(column) for column in columns]
    if any(keys is None for keys in found):
        if comparisons <= _COMPARISON_BUDGET:
            return None
        _approximated.set(True)
        for position, (left, right, scale, tolerance) in enumerate(columns):
            if found[position] is None:
                found[position] = (
                    [_rounded_key(v, 0, i, scale, tolerance) for i, v in enumerate(left)],
                    [_rounded_key(v, 1, i, scale, tolerance) for i, v in enumerate(right)],
                )
    return (
        list(zip(*(keys[0] for keys in found if keys), strict=True)),
        list(zip(*(keys[1] for keys in found if keys), strict=True)),
    )


def _strict_key_columns(
    reference_rows: Sequence[Mapping[str, Any]],
    actual_rows: Sequence[Mapping[str, Any]],
    columns: Mapping[str, str],
    tolerances: Mapping[str, tuple[float, float]],
) -> list[_KeyColumn]:
    """The mapped columns as ``_rows_equal`` compares them."""
    return [
        (
            [row.get(expected) for row in reference_rows],
            [row.get(actual) for row in actual_rows],
            None,
            tolerances.get(expected, (_FLOAT_REL_TOL, _FLOAT_ABS_TOL)),
        )
        for expected, actual in columns.items()
    ]


def _first_equal_pairs(left: Sequence[Key], right: Sequence[Key]) -> list[tuple[int, int]]:
    """Each left key paired with the first unpaired right position holding the same key."""
    positions: defaultdict[Key, deque[int]] = defaultdict(deque)
    for position, key in enumerate(right):
        positions[key].append(position)
    pairs = []
    for position, key in enumerate(left):
        waiting = positions.get(key)
        if waiting:
            pairs.append((position, waiting.popleft()))
    return pairs


def _keys_contained(left: Sequence[Key], right: Sequence[Key]) -> bool:
    """Whether every left key finds a right key of its own (a multiset inside another)."""
    available = Counter(right)
    for key in left:
        if available[key] <= 0:
            return False
        available[key] -= 1
    return True


def _contract_tolerances(contract: Mapping[str, Any]) -> dict[str, tuple[float, float]]:
    configured = contract.get("numeric_tolerances", {})
    if not isinstance(configured, Mapping):
        return {}
    result: dict[str, tuple[float, float]] = {}
    for column, value in configured.items():
        if not isinstance(value, Mapping):
            continue
        try:
            result[str(column)] = (
                float(value.get("rel", _FLOAT_REL_TOL)),
                float(value.get("abs", _FLOAT_ABS_TOL)),
            )
        except (TypeError, ValueError):
            continue
    return result


def _requirement_checks(
    *,
    type_match: bool,
    expected_columns: Sequence[str],
    mapped_columns: Mapping[str, str],
    expected_count: int,
    actual_count: int,
    order_required: bool,
    order_correct: bool,
    contract: Mapping[str, Any],
) -> dict[str, bool]:
    """Return stable, machine-readable structural requirement checks."""
    required = contract.get("required_columns")
    if not isinstance(required, list):
        dimensions = contract.get("required_dimensions", [])
        measures = contract.get("required_measures", [])
        required = [
            *(dimensions if isinstance(dimensions, list) else []),
            *(measures if isinstance(measures, list) else []),
        ]
    required_columns = [str(column) for column in required] or list(expected_columns)
    # Serialization shape is diagnostic (`result_type_match`), not a semantic
    # requirement. Content that is lost because columns/rows are absent remains
    # covered by the checks below.
    checks = {
        "required_columns": all(column in mapped_columns for column in required_columns),
        "row_count": expected_count == actual_count,
    }
    if order_required:
        checks["ordering"] = order_correct
    limit = contract.get("limit")
    if isinstance(limit, int) and limit >= 0:
        checks["limit"] = actual_count == min(limit, expected_count)
    return checks


_LENIENT_SCALES = (1.0, 100.0, 0.01)
_LENIENT_MAX_SCALAR_LEAVES = 8


def _scaled_equal(expected: Any, actual: Any, scale: float) -> bool:
    if scale == 1.0:
        return _values_equal(expected, actual)
    expected_number, actual_number = _numeric(expected), _numeric(actual)
    if expected_number is None or actual_number is None:
        return False
    return math.isclose(
        expected_number * scale,
        actual_number,
        rel_tol=_FLOAT_REL_TOL,
        abs_tol=_FLOAT_ABS_TOL,
    )


def _text_equal(expected: Any, actual: Any) -> bool:
    if _values_equal(expected, actual):
        return True
    if isinstance(expected, str) and isinstance(actual, str):
        return expected.strip().casefold() == actual.strip().casefold()
    return False


def _scalar_leaves(value: Any) -> list[Any]:
    if isinstance(value, Mapping):
        return [leaf for item in value.values() for leaf in _scalar_leaves(item)]
    if isinstance(value, (list, tuple)):
        return [leaf for item in value for leaf in _scalar_leaves(item)]
    return [value]


def _lenient_row_candidates(value: Any) -> list[list[dict[str, Any]]]:
    """Record-shaped views of a result, including tables nested in a wrapper."""
    views: list[list[dict[str, Any]]] = []
    rows = _records(value, [])
    if rows:
        views.append(rows)
    if isinstance(value, Mapping):
        for item in value.values():
            if isinstance(item, (list, Mapping)):
                views.extend(_lenient_row_candidates(item))
    return views


def _lenient_rows_align(
    reference_rows: Sequence[Mapping[str, Any]],
    actual_rows: Sequence[Mapping[str, Any]],
    mapping: Mapping[str, tuple[str, float]],
) -> bool:
    """Whether every reference row finds its own result row, cell by cell under ``mapping``."""
    keys = _row_keys(
        [
            (
                [row.get(column) for row in reference_rows],
                [row.get(actual) for row in actual_rows],
                scale,
                (_FLOAT_REL_TOL, _FLOAT_ABS_TOL),
            )
            for column, (actual, scale) in mapping.items()
        ],
        len(reference_rows) * len(actual_rows),
    )
    if keys is not None and mapping:
        return _keys_contained(*keys)
    unmatched = set(range(len(actual_rows)))
    for expected_row in reference_rows:
        match = next(
            (
                index
                for index in sorted(unmatched)
                if all(
                    _cell_match(expected_row.get(column), actual_rows[index].get(actual), scale)
                    for column, (actual, scale) in mapping.items()
                )
            ),
            None,
        )
        if match is None:
            return False
        unmatched.remove(match)
    return True


def _lenient_table_match(
    reference_rows: Sequence[Mapping[str, Any]],
    actual_rows: Sequence[Mapping[str, Any]],
) -> bool:
    """Same rows and every reference column present, up to names and x100 scale."""
    if len(reference_rows) != len(actual_rows):
        return False
    expected_columns = list(reference_rows[0])
    actual_columns = list(dict.fromkeys(c for row in actual_rows for c in row))
    options: dict[str, list[tuple[str, float]]] = {}
    for expected_column in expected_columns:
        expected_values = [row.get(expected_column) for row in reference_rows]
        options[expected_column] = [
            (actual_column, scale)
            for actual_column in actual_columns
            for scale in _LENIENT_SCALES
            if _multiset_match(
                expected_values, [row.get(actual_column) for row in actual_rows], scale
            )
        ]
        if not options[expected_column]:
            return False

    def search(index: int, mapping: dict[str, tuple[str, float]], used: set[str]) -> bool:
        if index == len(expected_columns):
            return _lenient_rows_align(reference_rows, actual_rows, mapping)
        column = expected_columns[index]
        for actual_column, scale in options[column]:
            if actual_column in used:
                continue
            mapping[column] = (actual_column, scale)
            used.add(actual_column)
            if search(index + 1, mapping, used):
                return True
            used.remove(actual_column)
            mapping.pop(column)
        return False

    return search(0, {}, set())


def _cell_match(expected: Any, actual: Any, scale: float) -> bool:
    return _scaled_equal(expected, actual, scale) or (
        scale == 1.0 and _text_equal(expected, actual)
    )


def _multiset_match(expected: Sequence[Any], actual: Sequence[Any], scale: float) -> bool:
    keys = _row_keys(
        [(expected, actual, scale, (_FLOAT_REL_TOL, _FLOAT_ABS_TOL))], len(expected) * len(actual)
    )
    if keys is not None:
        return _keys_contained(*keys)
    unmatched = set(range(len(actual)))
    for value in expected:
        match = next((i for i in sorted(unmatched) if _cell_match(value, actual[i], scale)), None)
        if match is None:
            return False
        unmatched.remove(match)
    return True


def lenient_result_match(
    expected_result_type: str, reference_result: Any, actual_result: Any
) -> bool:
    """Content-level match that ignores serialization, labels and % scaling.

    Diagnostic companion to the strict metrics: a table must contain every
    reference column (extra columns allowed) with the same row set; a single
    reference value may appear among a small result's scalar leaves.

    Args:
        expected_result_type: The reference's result type; ``number`` and
            ``text`` are compared as a single value.
        reference_result: The benchmark's reference result.
        actual_result: The generated structured result.

    Returns:
        Whether the result contains the reference's content.
    """
    if actual_result is None:
        return False
    reference_rows = _records(reference_result, [])
    single_reference = str(expected_result_type).casefold() in {"number", "text"} or (
        reference_rows is not None and len(reference_rows) == 1 and len(reference_rows[0]) == 1
    )
    if single_reference:
        expected_value, _ = _single_value(reference_result)
        if isinstance(expected_value, (Mapping, list)):
            return False
        leaves = _scalar_leaves(actual_result)
        if len(leaves) > _LENIENT_MAX_SCALAR_LEAVES:
            return False
        return any(
            _cell_match(expected_value, leaf, scale) for leaf in leaves for scale in _LENIENT_SCALES
        )
    if not reference_rows:
        return False
    return any(
        _lenient_table_match(reference_rows, rows)
        for rows in _lenient_row_candidates(actual_result)
    )


def evaluate_code_result(
    *,
    expected_result_type: str,
    reference_result: Any,
    actual_result: Any,
    expected_description: str = "",
    evaluation_contract: Mapping[str, Any] | None = None,
    reference_alternatives: Sequence[Any] = (),
) -> dict[str, Any]:
    """Compare a structured generated result with the benchmark reference.

    The strict comparison decides the match; ``lenient_result_match`` is
    added as a diagnostic. A reference with tied rows has several equally
    correct answers: the result is compared with the reference and with each
    of ``reference_alternatives``, and the best comparison is kept (an exact
    match, then a representation-equivalent one, then a lenient one).
    ``matched_reference`` says which: ``"reference"`` or ``"alternative_<i>"``.

    Args:
        expected_result_type: The reference's result type (number, table, list).
        reference_result: The benchmark's reference result.
        actual_result: The generated structured result.
        expected_description: The benchmark's description, read for ordering words.
        evaluation_contract: The evaluation contract, if any.
        reference_alternatives: The other answers the benchmark accepts, each
            shaped like ``reference_result``.

    Returns:
        The best evaluation, as ``_evaluate_code_result_strict`` returns it, with
        ``lenient_result_match``, ``matched_reference`` and
        ``reference_alternative_count``; ``approximate_matching`` when a result too
        large to compare value by value was paired on rounded numbers (see ``_row_keys``).
    """
    alternatives = list(reference_alternatives or ())
    approximated = _approximated.set(False)

    def compare(label: str, reference: Any) -> dict[str, Any]:
        evaluation = _evaluate_code_result_strict(
            expected_result_type=expected_result_type,
            reference_result=reference,
            actual_result=actual_result,
            expected_description=expected_description,
            evaluation_contract=evaluation_contract,
        )
        evaluation["lenient_result_match"] = lenient_result_match(
            expected_result_type, reference, actual_result
        )
        evaluation["matched_reference"] = label
        return evaluation

    def rank(evaluation: Mapping[str, Any]) -> tuple[bool, bool, bool]:
        return (
            bool(evaluation.get("exact_result_match")),
            bool(evaluation.get("representation_equivalent_match")),
            bool(evaluation.get("lenient_result_match")),
        )

    best = compare("reference", reference_result)
    for index, alternative in enumerate(alternatives):
        if rank(best)[0]:
            break
        evaluation = compare(f"alternative_{index}", alternative)
        if rank(evaluation) > rank(best):
            best = evaluation
    best["reference_alternative_count"] = len(alternatives)
    if _approximated.get():
        best["approximate_matching"] = True
    _approximated.reset(approximated)
    return best


def matched_reference(
    evaluation: Mapping[str, Any], reference_result: Any, reference_alternatives: Sequence[Any]
) -> Any:
    """The reference an evaluation was decided against (see ``evaluate_code_result``).

    Args:
        evaluation: The evaluation, with its ``matched_reference`` label.
        reference_result: The benchmark's reference result.
        reference_alternatives: The other answers the benchmark accepts.

    Returns:
        The matched alternative, or ``reference_result``.
    """
    label = str(evaluation.get("matched_reference") or "")
    if label.startswith("alternative_"):
        index = int(label.split("_", 1)[1])
        if 0 <= index < len(reference_alternatives):
            return reference_alternatives[index]
    return reference_result


def _numeric_errors(
    expected_numbers: Sequence[float], actual_numbers: Sequence[float]
) -> tuple[float | None, float | None, float | None, float | None]:
    """Absolute, relative, squared and squared relative error of the closest pair.

    Args:
        expected_numbers: The reference value's numeric readings.
        actual_numbers: The result value's numeric readings.

    Returns:
        The four errors of the closest expected/actual pair; None where there
        is no pair, and the squared errors None when they would overflow.
    """
    numeric_pairs = [
        (expected, actual) for expected in expected_numbers for actual in actual_numbers
    ]
    best_pair = min(
        numeric_pairs,
        key=lambda pair: abs(pair[1] - pair[0]),
        default=None,
    )
    absolute_error = abs(best_pair[1] - best_pair[0]) if best_pair is not None else None
    relative_error = (
        absolute_error / abs(best_pair[0])
        if absolute_error is not None and best_pair is not None and best_pair[0] != 0
        else absolute_error
    )
    squared_error = (
        absolute_error * absolute_error
        if absolute_error is not None
        and math.isfinite(absolute_error)
        and absolute_error <= math.sqrt(float("1.7976931348623157e308"))
        else None
    )
    squared_relative_error = (
        relative_error * relative_error
        if relative_error is not None
        and math.isfinite(relative_error)
        and relative_error <= math.sqrt(float("1.7976931348623157e308"))
        else None
    )
    return absolute_error, relative_error, squared_error, squared_relative_error


def _evaluate_number_result(
    reference_result: Any, actual_result: Any, contract: Mapping[str, Any], result_type: str
) -> dict[str, Any]:
    """Compare a single-number result with the reference number.

    Args:
        reference_result: The benchmark's reference result.
        actual_result: The generated structured result.
        contract: The evaluation contract; its ``value`` tolerance applies.
        result_type: The result type the evaluation reports.

    Returns:
        The evaluation: type and value match, and the numeric errors.
    """
    expected_value, _reference_scalar_shaped = _single_value(reference_result)
    expected_numbers = _numeric_candidates(expected_value)
    if not expected_numbers:
        return {
            "applicable": False,
            "reason": "number reference_result must contain one numeric value",
        }
    actual_value, scalar_shaped = _single_value(actual_result)
    actual_numbers = _numeric_candidates(actual_value)
    actual_number = actual_numbers[0] if actual_numbers else None
    scalar_tolerance = _contract_tolerances(contract).get("value", (_FLOAT_REL_TOL, _FLOAT_ABS_TOL))
    numeric_match = _values_equal(
        expected_value,
        actual_value,
        rel_tol=scalar_tolerance[0],
        abs_tol=scalar_tolerance[1],
    )
    absolute_error, relative_error, squared_error, squared_relative_error = _numeric_errors(
        expected_numbers, actual_numbers
    )
    type_match = scalar_shaped and actual_number is not None
    requirement_checks = {"numeric_value": numeric_match}
    return {
        "applicable": True,
        "expected_result_type": result_type,
        "result_type_match": type_match,
        "numeric_match": numeric_match,
        "exact_result_match": type_match and numeric_match,
        "representation_equivalent_match": numeric_match,
        "numeric_absolute_error": (
            round(absolute_error, 12) if absolute_error is not None else None
        ),
        "numeric_relative_error": (
            round(relative_error, 12) if relative_error is not None else None
        ),
        "numeric_squared_error": squared_error,
        "numeric_squared_relative_error": squared_relative_error,
        "requirement_checks": requirement_checks,
        "requirement_pass_rate": round(
            sum(requirement_checks.values()) / len(requirement_checks), 6
        ),
    }


def _unshaped_result_evaluation(
    result_type: str, reference_rows: Sequence[Mapping[str, Any]], expected_description: str
) -> dict[str, Any]:
    """The evaluation of a result that has no record shape: every match and score zero.

    Args:
        result_type: The result type, ``list`` or ``table``.
        reference_rows: The reference's records.
        expected_description: The benchmark's description, read for ordering words.

    Returns:
        The evaluation, with item scores for a list and row/column scores for a table.
    """
    if result_type == "list":
        return {
            "applicable": True,
            "expected_result_type": result_type,
            "result_type_match": False,
            "exact_result_match": False,
            "representation_equivalent_match": False,
            "item_precision": 0.0,
            "item_recall": 0.0,
            "item_f1": 0.0,
            "order_required": _order_required(expected_description),
            "order_correct": False,
            "expected_item_count": len(reference_rows),
            "actual_item_count": None,
        }
    return {
        "applicable": True,
        "expected_result_type": result_type,
        "result_type_match": False,
        "exact_result_match": False,
        "representation_equivalent_match": False,
        "column_precision": 0.0,
        "column_recall": 0.0,
        "column_f1": 0.0,
        "row_precision": 0.0,
        "row_recall": 0.0,
        "row_f1": 0.0,
        "cell_accuracy": 0.0,
        "order_required": _order_required(expected_description),
        "order_correct": False,
        "expected_row_count": len(reference_rows),
        "actual_row_count": None,
    }


def _f1(precision: float, recall: float) -> float:
    """The harmonic mean of precision and recall, 0 when both are 0."""
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _matched_row_pairs(
    reference_rows: Sequence[Mapping[str, Any]],
    actual_rows: Sequence[Mapping[str, Any]],
    columns: Mapping[str, str],
    key_columns: Sequence[str],
    tolerances: Mapping[str, tuple[float, float]],
) -> list[tuple[int, int]]:
    """Pair each reference row with the first unmatched result row equal on every mapped column.

    Args:
        reference_rows: The reference's records.
        actual_rows: The result's records.
        columns: The reference column mapped to each result column.
        key_columns: The contract's key columns; mapped ones narrow the candidates first.
        tolerances: The numeric tolerances per reference column.

    Returns:
        The (reference index, result index) pairs; none when no column is mapped.
    """
    unmatched_actual = set(range(len(actual_rows)))
    matched_pairs: list[tuple[int, int]] = []
    if not columns:
        return matched_pairs
    keys = _row_keys(
        _strict_key_columns(reference_rows, actual_rows, columns, tolerances),
        len(reference_rows) * len(actual_rows),
    )
    if keys is not None:
        # Rows equal on every column share their key; the key columns narrow nothing further.
        return _first_equal_pairs(*keys)
    for expected_index, expected_row in enumerate(reference_rows):
        candidates = sorted(unmatched_actual)
        mapped_keys = {column: columns[column] for column in key_columns if column in columns}
        if mapped_keys:
            candidates = [
                index
                for index in candidates
                if _rows_equal(expected_row, actual_rows[index], mapped_keys, tolerances)
            ]
        for actual_index in candidates:
            if _rows_equal(expected_row, actual_rows[actual_index], columns, tolerances):
                matched_pairs.append((expected_index, actual_index))
                unmatched_actual.remove(actual_index)
                break
    return matched_pairs


def _order_correct(
    reference_rows: Sequence[Mapping[str, Any]],
    actual_rows: Sequence[Mapping[str, Any]],
    columns: Mapping[str, str],
    tolerances: Mapping[str, tuple[float, float]],
) -> bool:
    """Whether the result rows equal the reference rows position by position."""
    return (
        len(reference_rows) == len(actual_rows)
        and bool(columns)
        and all(
            _rows_equal(expected, actual, columns, tolerances)
            # The length check above makes both sides equal.
            for expected, actual in zip(reference_rows, actual_rows, strict=True)
        )
    )


def _approximate_cell_matches(
    left_keys: Sequence[Key], right_keys: Mapping[int, Key], width: int
) -> int:
    """Equal cells of leftover rows too many to compare pair by pair, approximately.

    The rows are paired greedily on ever smaller sets of columns (all but one, then fewer,
    at most ``_APPROXIMATE_COLUMN_SETS`` sets), each through a dictionary; a pair counts its
    equal cells. Like the exact pairing, each reference row takes one result row.

    Args:
        left_keys: The leftover reference rows' keys, in order.
        right_keys: The leftover result rows' keys, by row.
        width: The number of mapped columns.

    Returns:
        The equal cells of the pairs.
    """
    left = list(range(len(left_keys)))
    right = sorted(right_keys)
    column_sets = [
        columns for size in range(width - 1, 0, -1) for columns in combinations(range(width), size)
    ][:_APPROXIMATE_COLUMN_SETS]
    cells = 0
    for columns in column_sets:
        if not left or not right:
            break
        positions: defaultdict[Key, deque[int]] = defaultdict(deque)
        for row in right:
            positions[tuple(right_keys[row][column] for column in columns)].append(row)
        unpaired, used = [], set()
        for row in left:
            waiting = positions.get(tuple(left_keys[row][column] for column in columns))
            if not waiting:
                unpaired.append(row)
                continue
            partner = waiting.popleft()
            used.add(partner)
            cells += sum(a == b for a, b in zip(left_keys[row], right_keys[partner], strict=True))
        left, right = unpaired, [row for row in right if row not in used]
    return cells


def _keyed_cell_matches(
    left_keys: Sequence[Key],
    right_keys: Mapping[int, Key],
    remaining_actual: set[int],
    width: int,
    comparisons: int,
) -> int:
    """``_unmatched_cell_matches`` on the leftover rows' keys (``_row_keys``).

    Args:
        left_keys: The leftover reference rows' keys, in order.
        right_keys: The leftover result rows' keys, by row.
        remaining_actual: The leftover result rows, the set ``_unmatched_cell_matches``
            iterates: its order breaks the ties, so it is iterated the same way.
        width: The number of mapped columns.
        comparisons: What comparing the rows pair by pair costs.

    Returns:
        The equal cells of the greedily paired rows (each reference row takes the first
        remaining result row with the most equal cells); beyond the budget, each column's
        rows paired as ``_approximate_cell_matches`` does, the evaluation marked approximate.
    """
    if comparisons > _KEYED_COMPARISON_BUDGET:
        _approximated.set(True)
        return _approximate_cell_matches(left_keys, right_keys, width)
    matching_cells = 0
    for key in left_keys:
        if not remaining_actual:
            break
        best_actual, best_score = -1, -1
        for actual_index in remaining_actual:
            score = sum(a == b for a, b in zip(key, right_keys[actual_index], strict=True))
            if score > best_score:
                best_actual, best_score = actual_index, score
                if score == width:
                    break
        matching_cells += best_score
        remaining_actual.remove(best_actual)
    return matching_cells


def _unmatched_cell_matches(
    reference_rows: Sequence[Mapping[str, Any]],
    actual_rows: Sequence[Mapping[str, Any]],
    columns: Mapping[str, str],
    tolerances: Mapping[str, tuple[float, float]],
    matched_pairs: Sequence[tuple[int, int]],
) -> int:
    """Matching cells of the rows left unpaired, each reference row taking its best remaining result row.

    Args:
        reference_rows: The reference's records.
        actual_rows: The result's records.
        columns: The reference column mapped to each result column.
        tolerances: The numeric tolerances per reference column.
        matched_pairs: The rows already paired on every column.

    Returns:
        The number of equal cells between the greedily paired leftover rows; beyond
        ``_KEYED_COMPARISON_BUDGET``, the equal cells of each column counted as multisets
        (the evaluation then says ``approximate_matching``).
    """
    matching_cells = 0
    matched_expected = {expected for expected, _actual in matched_pairs}
    matched_actual = {actual for _expected, actual in matched_pairs}
    remaining_actual = set(range(len(actual_rows))) - matched_actual
    left = [index for index in range(len(reference_rows)) if index not in matched_expected]
    if not columns or not left or not remaining_actual:
        return 0
    width = len(columns)
    comparisons = len(left) * len(remaining_actual) * width
    right = sorted(remaining_actual)
    keys = _row_keys(
        _strict_key_columns(
            [reference_rows[index] for index in left],
            [actual_rows[index] for index in right],
            columns,
            tolerances,
        ),
        comparisons,
    )
    if keys is not None:
        right_keys = dict(zip(right, keys[1], strict=True))
        return _keyed_cell_matches(keys[0], right_keys, remaining_actual, width, comparisons)
    for expected_index, expected_row in enumerate(reference_rows):
        if expected_index in matched_expected or not remaining_actual:
            continue
        best_actual = None
        best_score = -1
        for actual_index in remaining_actual:
            score = sum(
                _values_equal(
                    expected_row.get(expected_column),
                    actual_rows[actual_index].get(actual_column),
                    rel_tol=tolerances.get(expected_column, (_FLOAT_REL_TOL, _FLOAT_ABS_TOL))[0],
                    abs_tol=tolerances.get(expected_column, (_FLOAT_REL_TOL, _FLOAT_ABS_TOL))[1],
                )
                for expected_column, actual_column in columns.items()
            )
            if score > best_score:
                best_actual = actual_index
                best_score = score
        if best_actual is not None:
            matching_cells += best_score
            remaining_actual.remove(best_actual)
    return matching_cells


def _evaluate_code_result_strict(
    *,
    expected_result_type: str,
    reference_result: Any,
    actual_result: Any,
    expected_description: str = "",
    evaluation_contract: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare a structured generated result with the benchmark reference.

    A number is compared as one value. A list or table is compared as
    records: columns are mapped by name, then by unique value-equivalent
    aliases; rows are paired on every mapped column (narrowed by the
    contract's key columns first) without regard to order, and ordering is
    checked separately when the contract or description asks for it.

    Args:
        expected_result_type: The reference's result type (number, table, list).
        reference_result: The benchmark's reference result.
        actual_result: The generated structured result.
        expected_description: The benchmark's description, read for ordering words.
        evaluation_contract: The evaluation contract (result kind, key columns,
            tolerances, ordering, limit, required columns), if any.

    Returns:
        The evaluation: whether it applies, the exact and representation-
        equivalent matches, the scores and the requirement checks.
    """
    contract = dict(evaluation_contract or {})
    result_type = str(contract.get("result_kind") or expected_result_type).casefold()
    if result_type not in {"number", "table", "list"}:
        return {
            "applicable": False,
            "reason": f"unsupported expected_result_type {expected_result_type!r}",
        }

    if result_type == "number":
        return _evaluate_number_result(reference_result, actual_result, contract, result_type)

    reference_rows = _records(reference_result, [])
    if reference_rows is None or not reference_rows:
        return {
            "applicable": False,
            "reason": "reference_result is empty or not record-shaped",
        }
    expected_columns = list(reference_rows[0])

    actual_rows = _records(actual_result, expected_columns)
    if actual_rows is None:
        return _unshaped_result_evaluation(result_type, reference_rows, expected_description)

    actual_columns = list(dict.fromkeys(column for row in actual_rows for column in row))
    columns = _semantic_column_map(reference_rows, actual_rows, expected_columns, actual_columns)
    key_columns = contract.get("key_columns", [])
    if not isinstance(key_columns, list):
        key_columns = []
    key_columns = [str(column) for column in key_columns]
    tolerances = _contract_tolerances(contract)
    matched_column_count = len(columns)
    column_precision = matched_column_count / len(actual_columns) if actual_columns else 0.0
    column_recall = matched_column_count / len(expected_columns)
    column_f1 = _f1(column_precision, column_recall)

    matched_pairs = _matched_row_pairs(
        reference_rows, actual_rows, columns, key_columns, tolerances
    )
    matched_rows = len(matched_pairs)
    row_precision = matched_rows / len(actual_rows) if actual_rows else 0.0
    row_recall = matched_rows / len(reference_rows)
    row_f1 = _f1(row_precision, row_recall)

    if result_type == "list":
        order_required = bool(contract.get("ordering")) or _order_required(expected_description)
        order_correct = _order_correct(reference_rows, actual_rows, columns, tolerances)
        type_match = isinstance(actual_result, list)
        strict_schema_match = len(expected_columns) == len(actual_columns) == len(columns)
        representation_equivalent = (
            len(expected_columns) == len(columns)
            and len(reference_rows) == len(actual_rows) == matched_rows
            and (order_correct or not order_required)
        )
        exact_match = type_match and strict_schema_match and representation_equivalent
        checks = _requirement_checks(
            type_match=type_match,
            expected_columns=expected_columns,
            mapped_columns=columns,
            expected_count=len(reference_rows),
            actual_count=len(actual_rows),
            order_required=order_required,
            order_correct=order_correct,
            contract=contract,
        )
        return {
            "applicable": True,
            "expected_result_type": result_type,
            "result_type_match": type_match,
            "exact_result_match": exact_match,
            "representation_equivalent_match": representation_equivalent,
            "item_precision": round(row_precision, 6),
            "item_recall": round(row_recall, 6),
            "item_f1": round(row_f1, 6),
            "order_required": order_required,
            "order_correct": order_correct,
            "expected_item_count": len(reference_rows),
            "actual_item_count": len(actual_rows),
            "requirement_checks": checks,
            "requirement_pass_rate": round(sum(checks.values()) / len(checks), 6),
        }

    comparable_cells = len(reference_rows) * len(expected_columns)
    matching_cells = matched_rows * len(columns) + _unmatched_cell_matches(
        reference_rows, actual_rows, columns, tolerances, matched_pairs
    )
    cell_accuracy = matching_cells / comparable_cells if comparable_cells else 0.0

    order_required = bool(contract.get("ordering")) or _order_required(expected_description)
    order_correct = _order_correct(reference_rows, actual_rows, columns, tolerances)
    all_expected_columns_match = len(expected_columns) == matched_column_count
    strict_schema_match = len(expected_columns) == len(actual_columns)
    all_rows_match = len(reference_rows) == len(actual_rows) == matched_rows
    representation_equivalent = (
        all_expected_columns_match and all_rows_match and (order_correct or not order_required)
    )

    type_match = isinstance(actual_result, (list, Mapping))
    exact_match = type_match and strict_schema_match and representation_equivalent

    checks = _requirement_checks(
        type_match=type_match,
        expected_columns=expected_columns,
        mapped_columns=columns,
        expected_count=len(reference_rows),
        actual_count=len(actual_rows),
        order_required=order_required,
        order_correct=order_correct,
        contract=contract,
    )
    return {
        "applicable": True,
        "expected_result_type": result_type,
        "result_type_match": type_match,
        "exact_result_match": exact_match,
        "representation_equivalent_match": representation_equivalent,
        "column_precision": round(column_precision, 6),
        "column_recall": round(column_recall, 6),
        "column_f1": round(column_f1, 6),
        "row_precision": round(row_precision, 6),
        "row_recall": round(row_recall, 6),
        "row_f1": round(row_f1, 6),
        "cell_accuracy": round(cell_accuracy, 6),
        "order_required": order_required,
        "order_correct": order_correct,
        "expected_row_count": len(reference_rows),
        "actual_row_count": len(actual_rows),
        "column_aliases": {
            expected: actual
            for expected, actual in columns.items()
            if _normalized_column(expected) != _normalized_column(actual)
        },
        "ignored_actual_columns": [
            column for column in actual_columns if column not in set(columns.values())
        ],
        "key_columns": key_columns,
        "requirement_checks": checks,
        "requirement_pass_rate": round(sum(checks.values()) / len(checks), 6),
    }


def unavailable_code_evaluation(reason: str) -> dict[str, Any]:
    """The evaluation record of a run that cannot be evaluated, with the reason."""
    return {"applicable": False, "reason": reason, "attempts": []}


def _robust_stats(applicable: Sequence[Mapping[str, Any]], key: str) -> dict[str, float | None]:
    """Median, 90th and 95th percentile of a key's finite values, all None when there are none."""
    values = sorted(
        float(item[key])
        for item in applicable
        if item.get(key) is not None and math.isfinite(float(item[key]))
    )
    if not values:
        return {"median": None, "p90": None, "p95": None}

    def percentile(fraction: float) -> float:
        index = fraction * (len(values) - 1)
        low, high = math.floor(index), math.ceil(index)
        if low == high:
            return values[low]
        return values[low] + (values[high] - values[low]) * (index - low)

    return {
        "median": round(statistics.median(values), 6),
        "p90": round(percentile(0.90), 6),
        "p95": round(percentile(0.95), 6),
    }


def _disposition(item: Mapping[str, Any]) -> str:
    """An evaluation's disposition; without one, not evaluated, correct or incorrect from the exact match."""
    explicit = item.get("evaluation_disposition")
    if explicit:
        return str(explicit)
    if not int(item.get("attempt_count") or 0):
        return "not_evaluated"
    return "correct" if item.get("exact_result_match") else "incorrect"


def _revision_regression_rate(revision_outcomes: Mapping[str, int]) -> float | None:
    """The share of regressions among the comparable revisions, None when there are none."""
    comparable = sum(
        revision_outcomes.get(outcome, 0)
        for outcome in (
            "regression",
            "improvement",
            "stable_correct",
            "stable_incorrect",
        )
    )
    if not comparable:
        return None
    return round(revision_outcomes.get("regression", 0) / comparable, 6)


def summarize_code_evaluations(
    results: Sequence[Mapping[str, Any]],
    *,
    coder_context_level: str | None = None,
) -> dict[str, Any]:
    """Aggregate per-query code evaluation records for a completed API batch.

    Rates and means are over the applicable evaluations only; a rate is 0
    and a mean None when there are none.

    Args:
        results: The batch's entries, each holding its query ``result``.
        coder_context_level: The coder-context variant to read; the
            query's own ``code_evaluation`` when None.

    Returns:
        The batch's code metrics: counts, success and match rates, attempt
        and score means, numeric error statistics, error categories,
        dispositions, revision outcomes and semantic-judge totals.
    """
    evaluations = []
    for entry in results:
        query_result = entry.get("result", {})
        if coder_context_level is None:
            evaluation = query_result.get("code_evaluation", {})
        else:
            evaluation = (
                query_result.get("coder_context_experiment", {})
                .get("variants", {})
                .get(coder_context_level, {})
                .get("code_evaluation", {})
            )
        evaluations.append(evaluation)
    applicable = [item for item in evaluations if item.get("applicable")]
    total = len(evaluations)
    count = len(applicable)

    def rate(key: str) -> float:
        return round(sum(bool(item.get(key)) for item in applicable) / count, 6) if count else 0.0

    def mean(key: str) -> float | None:
        values = [float(item[key]) for item in applicable if item.get(key) is not None]
        return round(sum(values) / len(values), 6) if values else None

    def finite_mean(key: str) -> float | None:
        values = [
            float(item[key])
            for item in applicable
            if item.get(key) is not None and math.isfinite(float(item[key]))
        ]
        return sum(values) / len(values) if values else None

    def exact_rate_for_type(result_type: str) -> float | None:
        typed = [item for item in applicable if item.get("expected_result_type") == result_type]
        if not typed:
            return None
        return round(
            sum(bool(item.get("exact_result_match")) for item in typed) / len(typed),
            6,
        )

    errors = Counter(
        str(item.get("error_category")) for item in applicable if item.get("error_category")
    )
    type_counts = Counter(
        str(item.get("expected_result_type"))
        for item in applicable
        if item.get("expected_result_type")
    )
    dispositions = Counter(_disposition(item) for item in applicable)
    revision_outcomes = Counter(
        str(item.get("revision_outcome") or "not_recorded") for item in applicable
    )
    supported_count = sum(
        bool(item.get("supported_correct", item.get("exact_result_match"))) for item in applicable
    )
    numeric_comparable_count = sum(
        item.get("expected_result_type") == "number"
        and item.get("numeric_absolute_error") is not None
        for item in applicable
    )
    numeric_mse_count = sum(
        item.get("expected_result_type") == "number"
        and item.get("numeric_squared_error") is not None
        for item in applicable
    )
    numeric_case_count = type_counts.get("number", 0)
    judged = [item for item in applicable if item.get("semantic_judge_used")]
    semantic_outcomes = Counter(
        str(item.get("semantic_correctness") or "unknown") for item in judged
    )
    hardcoding_risks = Counter(
        str(item.get("semantic_judge_hardcoding_risk") or "unknown") for item in judged
    )
    mean_squared_error = finite_mean("numeric_squared_error")
    mean_squared_relative_error = finite_mean("numeric_squared_relative_error")
    return {
        "batch_case_count": total,
        "applicable_case_count": count,
        "non_applicable_case_count": total - count,
        "generation_success_rate": rate("generation_success"),
        "execution_success_rate": rate("execution_success"),
        "any_attempt_execution_success_rate": rate("any_attempt_execution_success"),
        "final_execution_success_rate": rate("final_execution_success"),
        "structured_output_rate": rate("structured_output_valid"),
        "result_type_match_rate": rate("result_type_match"),
        "format_compliance_rate": rate("format_compliance"),
        "exact_result_match_rate": rate("exact_result_match"),
        "representation_equivalent_match_rate": rate("representation_equivalent_match"),
        "lenient_result_match_rate": rate("lenient_result_match"),
        "supported_result_rate": round(supported_count / count, 6) if count else 0.0,
        "ambiguous_result_rate": round(dispositions.get("completed_with_warnings", 0) / count, 6)
        if count
        else 0.0,
        "pass_at_1": rate("pass_at_1"),
        "success_within_3": rate("success_within_3"),
        "semantic_pass_at_1": rate("semantic_pass_at_1"),
        "semantic_success_within_3": rate("semantic_success_within_3"),
        "mean_attempts": mean("attempt_count"),
        "mean_generation_attempts": mean("generation_attempt_count"),
        "mean_execution_attempts": mean("execution_attempt_count"),
        "mean_column_f1": mean("column_f1"),
        "mean_row_f1": mean("row_f1"),
        "mean_cell_accuracy": mean("cell_accuracy"),
        "mean_item_f1": mean("item_f1"),
        "mean_numeric_absolute_error": mean("numeric_absolute_error"),
        "mean_numeric_relative_error": mean("numeric_relative_error"),
        "numeric_case_count": numeric_case_count,
        "numeric_comparable_count": numeric_comparable_count,
        "numeric_mse_count": numeric_mse_count,
        "numeric_comparable_rate": round(numeric_comparable_count / numeric_case_count, 6)
        if numeric_case_count
        else None,
        "mean_numeric_squared_error": mean_squared_error,
        "root_mean_numeric_squared_error": (
            math.sqrt(mean_squared_error) if mean_squared_error is not None else None
        ),
        "mean_numeric_squared_relative_error": mean_squared_relative_error,
        "root_mean_numeric_squared_relative_error": (
            math.sqrt(mean_squared_relative_error)
            if mean_squared_relative_error is not None
            else None
        ),
        "numeric_absolute_error_robust": _robust_stats(applicable, "numeric_absolute_error"),
        "numeric_relative_error_robust": _robust_stats(applicable, "numeric_relative_error"),
        "mean_requirement_pass_rate": mean("requirement_pass_rate"),
        "case_count_by_result_type": dict(sorted(type_counts.items())),
        "exact_result_match_rate_by_type": {
            result_type: exact_rate_for_type(result_type)
            for result_type in ("number", "table", "list")
        },
        "error_categories": dict(sorted(errors.items())),
        "evaluation_dispositions": dict(sorted(dispositions.items())),
        "revision_outcomes": dict(sorted(revision_outcomes.items())),
        "revision_regression_rate": _revision_regression_rate(revision_outcomes),
        "semantic_judge_case_count": sum(
            bool(item.get("semantic_judge_used")) for item in applicable
        ),
        "semantic_judge_total_tokens": sum(
            int(item.get("semantic_judge_tokens") or 0) for item in applicable
        ),
        "semantic_judge_parse_success_rate": (
            round(
                sum(
                    bool(item.get("semantic_judge_parse_success"))
                    for item in applicable
                    if item.get("semantic_judge_used")
                )
                / sum(bool(item.get("semantic_judge_used")) for item in applicable),
                6,
            )
            if any(item.get("semantic_judge_used") for item in applicable)
            else None
        ),
        "semantic_judge_outcomes": dict(sorted(semantic_outcomes.items())),
        "semantic_judge_hardcoding_risks": dict(sorted(hardcoding_risks.items())),
        "semantic_judge_downgrade_count": sum(
            bool(item.get("semantic_judge_downgraded")) for item in judged
        ),
        "semantic_judge_downgrade_rate": (
            round(
                sum(bool(item.get("semantic_judge_downgraded")) for item in judged) / len(judged), 6
            )
            if judged
            else None
        ),
        "semantic_judge_mean_evidence_coverage": (
            round(
                sum(float(item.get("semantic_judge_evidence_coverage") or 0.0) for item in judged)
                / len(judged),
                6,
            )
            if judged
            else None
        ),
        "semantic_judge_verified_requirement_count": sum(
            int(item.get("semantic_judge_verified_requirement_count") or 0) for item in judged
        ),
        "semantic_judge_failed_requirement_count": sum(
            int(item.get("semantic_judge_failed_requirement_count") or 0) for item in judged
        ),
        "semantic_judge_unknown_requirement_count": sum(
            int(item.get("semantic_judge_unknown_requirement_count") or 0) for item in judged
        ),
        "semantic_judge_blocking_objection_count": sum(
            int(item.get("semantic_judge_blocking_objection_count") or 0) for item in judged
        ),
    }
