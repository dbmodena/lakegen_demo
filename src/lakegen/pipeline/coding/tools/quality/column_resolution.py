"""Resolve generated column aliases against exact table schemas."""

from __future__ import annotations

import ast
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field


def _tokens(value: str) -> list[str]:
    normalized = unicodedata.normalize("NFKD", str(value)).casefold()
    return re.findall(r"[a-z0-9]+", normalized)


def _key(value: str) -> str:
    return "".join(_tokens(value))


def resolve_column_name(requested: str, available: Iterable[str]) -> str | None:
    """Return the unique exact schema name matching a generated name.

    Matching is deterministic: exact, case-insensitive, punctuation-insensitive,
    with spaces/underscores/punctuation ignored. Semantic aliases and
    abbreviations are deliberately not guessed. Ambiguous matches are rejected.

    Args:
        requested: The column name the generated code uses.
        available: The exact column names of the schema.

    Returns:
        The one schema name the requested name matches, or None when none or
        several do.
    """
    names = list(dict.fromkeys(str(name) for name in available))
    if requested in names:
        return requested
    strategies = (
        lambda value: value.casefold(),
        lambda value: _key(value),
    )
    for strategy in strategies:
        wanted = strategy(requested)
        matches = [name for name in names if strategy(name) == wanted]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            return None
    return None


@dataclass(frozen=True)
class ColumnResolutionResult:
    """Generated code with its column literals rewritten to the schema's exact names.

    Attributes:
        code: The rewritten code (the original when nothing was replaced).
        replacements: Each replaced literal mapped to its exact name.
        unresolved_required: Required column literals that match no schema name
            and that the code does not create itself.
    """

    code: str
    replacements: Mapping[str, str]
    unresolved_required: tuple[str, ...]


_COLUMN_METHODS = {
    "agg",
    "drop",
    "drop_duplicates",
    "dropna",
    "groupby",
    "melt",
    "merge",
    "pivot",
    "pivot_table",
    "set_index",
    "sort_values",
}
_COLUMN_KEYWORDS = {
    "by",
    "columns",
    "id_vars",
    "index",
    "left_on",
    "on",
    "right_on",
    "subset",
    "values",
    "value_vars",
}


class _ColumnLiteralResolver(ast.NodeTransformer):
    def __init__(
        self,
        available: Sequence[str],
        generated: set[str] | None = None,
        templates: Sequence[re.Pattern[str]] = (),
    ) -> None:
        self.available = available
        self.generated = generated or set()
        self.templates = tuple(templates)
        self.replacements: dict[str, str] = {}
        self.unresolved_required: set[str] = set()

    def _created(self, name: str) -> bool:
        return name in self.generated or any(t.fullmatch(name) for t in self.templates)

    def _replace_constant(self, node: ast.Constant, *, required: bool = False) -> ast.Constant:
        if not isinstance(node.value, str):
            return node
        resolved = resolve_column_name(node.value, self.available)
        if resolved is not None and resolved != node.value:
            self.replacements[node.value] = resolved
            return ast.copy_location(ast.Constant(value=resolved), node)
        if required and resolved is None and not self._created(node.value):
            self.unresolved_required.add(node.value)
        return node

    def _replace_value(self, node: ast.AST, *, required: bool = False) -> ast.AST:
        if isinstance(node, ast.Constant):
            return self._replace_constant(node, required=required)
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            node.elts = [self._replace_value(item, required=required) for item in node.elts]
        return node

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        self.generic_visit(node)
        required = any(
            isinstance(target, ast.Name)
            and re.search(r"(?:required|source|input)?_?col(?:umn)?s?$", target.id, re.I)
            for target in node.targets
        )
        if required:
            node.value = self._replace_value(node.value, required=True)
        return node

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        self.generic_visit(node)
        node.slice = self._replace_value(node.slice, required=True)
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        method = node.func.attr if isinstance(node.func, ast.Attribute) else ""
        if method in _COLUMN_METHODS:
            node.args = [self._replace_value(arg, required=True) for arg in node.args]
            for keyword in node.keywords:
                if keyword.arg in _COLUMN_KEYWORDS:
                    keyword.value = self._replace_value(keyword.value, required=True)
        return node


def resolve_generated_code_columns(
    code: str,
    schemas: Mapping[str, Sequence[str]] | Sequence[str],
) -> ColumnResolutionResult:
    """Rewrite recognizable dataframe column literals to their exact names."""
    if isinstance(schemas, Mapping):
        available = list(
            dict.fromkeys(column for columns in schemas.values() for column in map(str, columns))
        )
    else:
        available = list(dict.fromkeys(map(str, schemas)))
    tree = ast.parse(code)
    generated, templates = _created_column_names(tree, available)
    resolver = _ColumnLiteralResolver(available, generated, templates)
    resolved = resolver.visit(tree)
    ast.fix_missing_locations(resolved)
    rewritten = ast.unparse(resolved) if resolver.replacements else code
    return ColumnResolutionResult(
        code=rewritten,
        replacements=dict(sorted(resolver.replacements.items())),
        unresolved_required=tuple(sorted(resolver.unresolved_required)),
    )


def _generated_column_names(tree: ast.AST) -> set[str]:
    """Collect explicit dataframe columns created by the generated program.

    This deliberately recognizes only unambiguous write contexts. Merely using
    a string in a read, groupby, filter, or required-column declaration never
    makes it generated and therefore cannot bypass source-schema validation.

    Args:
        tree: The parsed program.

    Returns:
        The column labels the program writes.
    """
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            names.update(_assigned_column_names(node))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            names.update(_call_column_names(node))
    return names


def _assigned_column_names(node: ast.Assign | ast.AnnAssign | ast.AugAssign) -> set[str]:
    """The string labels an assignment writes by subscript: ``df["label"] = ...``."""
    names: set[str] = set()
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    for target in targets:
        if (
            isinstance(target, ast.Subscript)
            and isinstance(target.slice, ast.Constant)
            and isinstance(target.slice.value, str)
        ):
            names.add(target.slice.value)
    return names


def _call_column_names(node: ast.Call) -> set[str]:
    """The labels a method call creates: Series keys, assign/agg keywords, reset_index names, rename targets."""
    names: set[str] = set()
    method = node.func.attr
    if method == "Series" and node.args and isinstance(node.args[0], ast.Dict):
        names.update(
            key.value
            for key in node.args[0].keys
            if isinstance(key, ast.Constant) and isinstance(key.value, str)
        )
    if method in {"assign", "agg", "aggregate"}:
        names.update(keyword.arg for keyword in node.keywords if keyword.arg is not None)
    elif method == "reset_index":
        for keyword in node.keywords:
            if (
                keyword.arg == "name"
                and isinstance(keyword.value, ast.Constant)
                and isinstance(keyword.value.value, str)
            ):
                names.add(keyword.value.value)
    elif method == "rename":
        for keyword in node.keywords:
            if keyword.arg != "columns" or not isinstance(keyword.value, ast.Dict):
                continue
            names.update(
                value.value
                for value in keyword.value.values
                if isinstance(value, ast.Constant) and isinstance(value.value, str)
            )
    return names


def generated_column_names(code: str) -> set[str]:
    """Return explicit derived labels created by generated analysis code."""
    return _generated_column_names(ast.parse(code))


# Labels the source-column preflight must also count as created by the program. The preflight refused valid code
# that writes its results as dicts and reads them back, names merge suffixes, pivots data values into columns or
# writes f-string labels (OrQA benchmark runs, 2026-12-04: 1,978 of 2,001 refused attempts; Qwen lost ≈ 32% of the
# Valencia questions to it). Only write contexts count, as in `_generated_column_names`: a string the program merely
# reads never becomes created. Kept apart from `generated_column_names`, which the KeyError repair also uses, so this
# changes the preflight and nothing else.
_MERGES = {"merge", "merge_asof", "merge_ordered"}
# Calls whose dict argument is keyed by labels that must already exist (a read, not a write):
# ``df.agg({"col": "mean"})``, ``df.astype({"col": float})``, ``rename(columns={"old": "new"})``...
_MAPPING_READERS = {
    "agg",
    "aggregate",
    "apply",
    "astype",
    "fillna",
    "map",
    "mask",
    "replace",
    "rename",
    "round",
    "transform",
    "update",
    "where",
}
_MAPPING_KEYWORDS = {"converters", "dtype"}
# Calls that turn data values into labels (columns, index or dict keys): a string the program also uses as a data
# value (compared with a column, listed in isin, produced by np.where...) may then be read back as a label.
_VALUE_LABELLERS = {
    "crosstab",
    "get_dummies",
    "groupby",
    "pivot",
    "pivot_table",
    "set_index",
    "to_dict",
    "transpose",
    "unstack",
    "value_counts",
}
# Labels pandas itself writes for these calls.
_IMPLICIT_LABELS = {
    "describe": {
        "count",
        "mean",
        "std",
        "min",
        "25%",
        "50%",
        "75%",
        "max",
        "unique",
        "top",
        "freq",
    },
    "reset_index": {"index", "level_0"},
    "value_counts": {"count", "proportion"},
}
_NAME_KEYWORDS = ("name", "names", "var_name", "value_name")
_NAMING_CALLS = {
    "to_frame",
    "Series",
    "reset_index",
    "rename_axis",
    "melt",
    "value_counts",
    "concat",
}
_LABEL_CALLS = {"rename", "to_frame", "rename_axis", "set_axis"}


def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    if isinstance(node.func, ast.Name):
        return node.func.id
    return ""


def _keywords(node: ast.Call) -> dict[str, ast.expr]:
    return {keyword.arg: keyword.value for keyword in node.keywords if keyword.arg}


def _label_parts(node: ast.AST) -> tuple[set[str], list[ast.JoinedStr]]:
    """The string constants and f-strings of a label or a list/tuple/set of labels."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value}, []
    if isinstance(node, ast.JoinedStr):
        return set(), [node]
    labels: set[str] = set()
    fstrings: list[ast.JoinedStr] = []
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        for item in node.elts:
            more, more_f = _label_parts(item)
            labels |= more
            fstrings += more_f
    return labels, fstrings


def _template(node: ast.JoinedStr, prefix: str = "") -> re.Pattern[str] | None:
    """An f-string label as a pattern, optionally after a fixed prefix.

    Args:
        node: The f-string.
        prefix: Fixed text the label starts with, before the f-string.

    Returns:
        The pattern, or None when the f-string's fixed text is under 3
        characters and there is no prefix (it would match anything).
    """
    fixed = ""
    pattern = re.escape(prefix)
    for part in node.values:
        if isinstance(part, ast.Constant) and isinstance(part.value, str):
            fixed += part.value
            pattern += re.escape(part.value)
        else:
            pattern += ".+"
    if len(fixed) < 3 and not prefix:
        return None
    return re.compile(pattern, re.S)


def _data_values(tree: ast.AST) -> set[str]:
    """String constants used as data values: compared, listed in ``isin``, produced by ``np.where``/``np.select``."""
    values: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and all(
            isinstance(op, (ast.Eq, ast.NotEq, ast.In, ast.NotIn)) for op in node.ops
        ):
            for side in [node.left, *node.comparators]:
                values |= _label_parts(side)[0]
        elif isinstance(node, ast.Call) and _call_name(node) in {"isin", "where", "select"}:
            for arg in node.args:
                values |= _label_parts(arg)[0]
    return values


def _mapping_reads(tree: ast.AST) -> set[int]:
    """The dicts (by node id) that key existing labels for a call, also through a variable."""
    dicts: set[int] = set()
    names: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        reader = _call_name(node) in _MAPPING_READERS
        values = [
            keyword.value for keyword in node.keywords if reader or keyword.arg in _MAPPING_KEYWORDS
        ]
        for value in values + (list(node.args) if reader else []):
            if isinstance(value, (ast.Dict, ast.Call)):
                dicts.add(id(value))
            elif isinstance(value, ast.Name):
                names.add(value.id)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id in names for target in node.targets
        ):
            dicts.add(id(node.value))
    return dicts


@dataclass
class _CreatedLabels:
    """What a program writes as labels, gathered by `_created_column_names`."""

    names: set[str] = field(default_factory=set)
    fstrings: list[ast.JoinedStr] = field(default_factory=list)
    suffixes: set[str] = field(default_factory=set)
    suffix_fstrings: list[ast.JoinedStr] = field(default_factory=list)
    affixes: set[tuple[str, str]] = field(default_factory=set)
    labels_values: bool = False

    def add(self, found: tuple[set[str], list[ast.JoinedStr]]) -> None:
        self.names.update(found[0])
        self.fstrings.extend(found[1])

    def add_suffixes(self, node: ast.AST) -> None:
        found, found_f = _label_parts(node)
        self.suffixes |= found
        self.suffix_fstrings += found_f


def _rename_labels(tree: ast.AST, created: _CreatedLabels) -> None:
    """The new names of a ``rename``: mapping values (also through a variable) and lambda results."""
    mapping_names: set[str] = set()
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and _call_name(node) == "rename"):
            continue
        for value in [
            *node.args,
            *(k.value for k in node.keywords if k.arg in {"columns", "index", "mapper"}),
        ]:
            if isinstance(value, ast.Dict):
                for label in value.values:
                    created.add(_label_parts(label))
            elif isinstance(value, ast.Name):
                mapping_names.add(value.id)
            elif isinstance(value, ast.Lambda):
                created.fstrings.extend(
                    n for n in ast.walk(value.body) if isinstance(n, ast.JoinedStr)
                )
                created.add(_label_parts(value.body))
            else:
                created.add(_label_parts(value))
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Dict)
            and any(isinstance(t, ast.Name) and t.id in mapping_names for t in node.targets)
        ):
            for label in node.value.values:
                created.add(_label_parts(label))


def _merge_labels(node: ast.Call, method: str, created: _CreatedLabels) -> None:
    """The suffixes and the indicator column a merge or join writes."""
    keywords = _keywords(node)
    if method in _MERGES:
        if "suffixes" in keywords:
            created.add_suffixes(keywords["suffixes"])
        else:
            created.suffixes |= {"_x", "_y"}
        flag = keywords.get("indicator")
        if isinstance(flag, ast.Constant) and flag.value is True:
            created.names.add("_merge")
        elif flag is not None:
            created.add(_label_parts(flag))
    elif method == "join":
        for keyword in ("lsuffix", "rsuffix"):
            if keyword in keywords:
                created.add_suffixes(keywords[keyword])


def _call_labels(node: ast.Call, read_dicts: set[int], created: _CreatedLabels) -> None:
    """The labels one call writes."""
    method = _call_name(node)
    keywords = _keywords(node)
    created.labels_values |= method in _VALUE_LABELLERS
    created.names |= _IMPLICIT_LABELS.get(method, set())
    if method == "dict" and id(node) not in read_dicts:
        created.names.update(keywords)
    if method in {"DataFrame", "from_records", "from_dict"} and "columns" in keywords:
        created.add(_label_parts(keywords["columns"]))
    if method == "Series" and "index" in keywords:
        created.add(_label_parts(keywords["index"]))
    if method in _LABEL_CALLS - {"rename"} and node.args:
        created.add(_label_parts(node.args[0]))
    if method in _NAMING_CALLS:
        for keyword in _NAME_KEYWORDS:
            if keyword in keywords:
                created.add(_label_parts(keywords[keyword]))
    if method in {"add_prefix", "add_suffix"} and node.args:
        for affix in _label_parts(node.args[0])[0]:
            created.affixes.add((affix, "") if method == "add_prefix" else ("", affix))
    _merge_labels(node, method, created)


def _node_labels(node: ast.AST, read_dicts: set[int], created: _CreatedLabels) -> None:
    """The labels one node writes: dict keys, ``.columns = [...]``, ``df[f"..."] = ...``, ``.T``, calls."""
    if isinstance(node, ast.Dict) and id(node) not in read_dicts:
        for key in node.keys:
            if key is not None:
                created.add(_label_parts(key))
    elif isinstance(node, ast.Attribute) and node.attr == "T":
        created.labels_values = True
    elif isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Attribute) and target.attr == "columns":
                created.add(_label_parts(node.value))
            if isinstance(target, ast.Subscript) and isinstance(target.slice, ast.JoinedStr):
                created.fstrings.append(target.slice)
    elif isinstance(node, ast.Call):
        _call_labels(node, read_dicts, created)


def _created_column_names(
    tree: ast.AST, available: Sequence[str]
) -> tuple[set[str], list[re.Pattern[str]]]:
    """Every label the program creates, for the source-column preflight.

    Besides `_generated_column_names`: the keys of every dict the program
    builds (literal or ``dict(key=...)``: rows, records, results read back by
    ``row["key"]``), except a dict that keys existing labels for a call such as
    ``agg``/``astype``/``rename``/``dtype=``; the labels of ``columns=`` of a
    frame constructor, ``Series(index=...)``, ``.columns = [...]``,
    ``set_axis``, ``name=``/``names=``, a positional ``to_frame``/
    ``rename_axis`` label, the new names of a ``rename`` (mapping values, also
    through a variable, or lambda results) and ``melt`` var/value names; the
    columns merge and join suffixes, ``add_prefix``/``add_suffix`` and
    ``merge(indicator=...)`` make; the labels pandas writes for ``describe``,
    ``reset_index`` and ``value_counts``; when the program turns data values
    into labels (groupby, pivot, unstack, crosstab, get_dummies, set_index,
    to_dict, ``.T``), the strings it uses as data values; and f-string labels
    in these write contexts and in ``df[f"..."] = ...``, as patterns.

    Args:
        tree: The parsed program.
        available: The exact column names of the selected tables.

    Returns:
        The created labels, and the patterns of its f-string labels.
    """
    created = _CreatedLabels(names=_generated_column_names(tree))
    read_dicts = _mapping_reads(tree)
    _rename_labels(tree, created)
    for node in ast.walk(tree):
        _node_labels(node, read_dicts, created)
    names = created.names
    if created.labels_values:
        names |= _data_values(tree)
    stems = set(map(str, available)) | names
    suffixes = created.suffixes - {""}
    names |= {stem + suffix for stem in stems for suffix in suffixes}
    names |= {prefix + stem + suffix for stem in stems for prefix, suffix in created.affixes}
    templates = [t for t in (_template(f) for f in created.fstrings) if t is not None]
    templates += [
        t
        for fstring in created.suffix_fstrings
        for stem in stems
        if (t := _template(fstring, prefix=stem)) is not None
    ]
    return names, templates
