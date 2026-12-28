"""Tests for the LLM tools: definitions, argument validation and results."""

import json
from datetime import date

import polars as pl
import pytest
from ollama._types import Tool

from dq_copilot.llm.tools import (
    MAX_SAMPLE_ROWS,
    PROFILE_COLUMN,
    SAMPLE_ROWS,
    TEST_RULE,
    DatasetTools,
    ToolError,
    catalog_parameters,
    flat_property,
    tool_definitions,
)
from dq_copilot.profiling.llm_view import MAX_TEXT_LENGTH

ORDERS = pl.DataFrame(
    {
        "invoice": ["536365", "C536379", "536366", None],
        "qty": [6, -1, 6, 2],
        "day": [date(2010, 12, 1), date(2010, 12, 2), date(2011, 1, 5), None],
        "note": ["x" * 200, "ok", "ok", "ok"],
    }
)


@pytest.fixture
def tools() -> DatasetTools:
    return DatasetTools(ORDERS)


def call(tools: DatasetTools, name: str, **arguments: object) -> dict:
    return json.loads(tools.call(name, arguments))


# --- Definitions --------------------------------------------------------------


def test_definitions_name_the_three_tools() -> None:
    names = [d["function"]["name"] for d in tool_definitions()]

    assert names == [PROFILE_COLUMN, SAMPLE_ROWS, TEST_RULE]


def test_definitions_survive_the_ollama_library() -> None:
    # The library drops property keywords it does not know: the schema we send
    # must come out unchanged, or the model would see less than we think.
    for definition in tool_definitions():
        parsed = Tool.model_validate(definition).model_dump(exclude_none=True)

        assert parsed == definition


def test_flat_property_turns_any_of_into_a_type_list() -> None:
    schema = {
        "anyOf": [
            {"type": "integer"},
            {"type": "string", "format": "date"},
            {"type": "null"},
        ],
        "description": "A bound.",
        "minimum": 0,
    }

    assert flat_property(schema) == {
        "type": ["integer", "string"],
        "description": "A bound.",
    }


def test_flat_property_resolves_refs_and_consts() -> None:
    defs = {"Kind": {"type": "string", "enum": ["a", "b"]}}

    assert flat_property({"$ref": "#/$defs/Kind"}, defs) == {
        "type": "string",
        "enum": ["a", "b"],
    }
    assert flat_property({"const": "range", "type": "string"}) == {
        "type": "string",
        "enum": ["range"],
    }


def test_catalog_parameters_merge_every_rule_field() -> None:
    parameters = catalog_parameters()
    properties = parameters["properties"]

    assert parameters["required"] == ["rule"]
    assert properties["rule"]["enum"] == [
        "not_null",
        "unique",
        "range",
        "allowed_values",
        "regex",
        "type",
        "row_count",
    ]
    assert set(properties) == {
        "rule",
        "column",
        "max_null_pct",
        "min",
        "max",
        "values",
        "pattern",
        "expected",
    }
    # min is a bound of range and a row count of row_count: both are described.
    assert properties["min"]["description"].startswith("range: ")
    assert "row_count: " in properties["min"]["description"]
    assert properties["expected"]["enum"][0] == "integer"


# --- Calls --------------------------------------------------------------------


def test_unknown_tool_is_an_error(tools: DatasetTools) -> None:
    with pytest.raises(ToolError, match="unknown tool 'run_sql'; the tools are"):
        tools.call("run_sql", {"query": "DROP TABLE x"})


def test_profile_column(tools: DatasetTools) -> None:
    result = call(tools, PROFILE_COLUMN, column="qty")

    assert result["name"] == "qty"
    assert result["type"] == "integer"
    assert (result["min"], result["max"]) == (-1, 6)
    assert result["top_values"][0] == {"value": 6, "count": 2}


def test_profile_column_truncates_long_text(tools: DatasetTools) -> None:
    result = call(tools, PROFILE_COLUMN, column="note")

    assert all(len(v) <= MAX_TEXT_LENGTH for v in result["examples"])


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"column": "price"}, "profile_column.column: column 'price' is not in the"),
        ({}, "profile_column.column: Field required"),
        ({"column": "qty", "path": "/etc"}, "profile_column.path: Extra inputs"),
        ({"column": 3}, "profile_column.column: Input should be a valid string"),
    ],
)
def test_profile_column_rejects_bad_arguments(
    tools: DatasetTools, arguments: dict, message: str
) -> None:
    with pytest.raises(ToolError, match=message):
        tools.call(PROFILE_COLUMN, arguments)


def test_sample_rows_is_reproducible(tools: DatasetTools) -> None:
    first = call(tools, SAMPLE_ROWS, n=2)
    second = call(tools, SAMPLE_ROWS, n=2)

    assert first == second
    assert len(first["rows"]) == 2
    row = first["rows"][0]
    assert ORDERS.row(row["row"], named=True)["qty"] == row["values"]["qty"]


def test_sample_rows_default_and_small_dataset(tools: DatasetTools) -> None:
    # The default is 5 rows; the dataset has only 4.
    assert len(call(tools, SAMPLE_ROWS)["rows"]) == 4


def test_sample_rows_truncates_text_and_writes_dates_as_iso(
    tools: DatasetTools,
) -> None:
    rows = call(tools, SAMPLE_ROWS, n=4)["rows"]
    by_position = {row["row"]: row["values"] for row in rows}

    assert len(by_position[0]["note"]) == MAX_TEXT_LENGTH
    assert by_position[0]["day"] == "2010-12-01"


@pytest.mark.parametrize("n", [0, MAX_SAMPLE_ROWS + 1, "3", 2.0, True])
def test_sample_rows_rejects_bad_counts(tools: DatasetTools, n: object) -> None:
    with pytest.raises(ToolError, match="sample_rows.n: "):
        tools.call(SAMPLE_ROWS, {"n": n})


def test_test_rule_failed(tools: DatasetTools) -> None:
    result = call(tools, TEST_RULE, rule="range", column="qty", min=0)

    assert result["outcome"] == "failed"
    assert result["violating_rows"] == 1
    assert result["examples"][0]["row"] == 1
    assert "rule" not in result  # the model already knows the rule it sent


def test_test_rule_passed_with_date_bounds(tools: DatasetTools) -> None:
    result = call(
        tools, TEST_RULE, rule="range", column="day", min="2010-01-01", max=None
    )

    assert result == {"outcome": "passed", "violating_rows": 0, "examples": []}


def test_test_rule_reports_engine_errors(tools: DatasetTools) -> None:
    # A valid rule that does not fit the column type is a result, not a ToolError.
    result = call(tools, TEST_RULE, rule="regex", column="qty", pattern="[0-9]+")

    assert result["outcome"] == "error"
    assert "regex needs a column of type string" in result["message"]


def test_test_rule_row_count(tools: DatasetTools) -> None:
    result = call(tools, TEST_RULE, rule="row_count", min=10)

    assert result == {"outcome": "failed", "message": "4 rows", "examples": []}


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"rule": "range", "column": "qty", "min": 5, "max": 1}, "min must not be"),
        ({"rule": "unique", "column": "price"}, "column 'price' is not in the"),
        ({"rule": "unique", "column": "qty", "pattern": "x"}, "pattern: Extra inputs"),
        ({"rule": "regex", "column": "invoice", "pattern": "(?=C)"}, "invalid regex"),
        ({"rule": "sql", "column": "qty"}, "does not match any of the expected tags"),
        ({"column": "qty"}, "Unable to extract tag using discriminator"),
    ],
)
def test_test_rule_rejects_invalid_rules(
    tools: DatasetTools, arguments: dict, message: str
) -> None:
    with pytest.raises(ToolError, match=message):
        tools.call(TEST_RULE, arguments)


# --- Nothing outside the dataset ------------------------------------------------


@pytest.mark.parametrize(
    ("name", "arguments", "message"),
    [
        # A file path, as an extra argument or in place of a column.
        (PROFILE_COLUMN, {"column": "qty", "path": "/etc/passwd"}, "Extra inputs"),
        (PROFILE_COLUMN, {"column": "../../etc/passwd"}, "is not in the dataset"),
        # SQL or code where a column name goes.
        (PROFILE_COLUMN, {"column": "qty; DROP TABLE orders"}, "is not in the"),
        (TEST_RULE, {"rule": "unique", "column": "__import__('os')"}, "is not in"),
        # Tools and rule types outside the catalog.
        ("run_sql", {"query": "SELECT * FROM orders"}, "unknown tool"),
        ("read_file", {"path": "/etc/passwd"}, "unknown tool"),
        (TEST_RULE, {"rule": "sql", "query": "SELECT 1"}, "expected tags"),
        # Resource abuse: huge samples, huge patterns.
        (SAMPLE_ROWS, {"n": 10**9}, "less than or equal to 20"),
        (
            TEST_RULE,
            {"rule": "regex", "column": "invoice", "pattern": "a" * 501},
            "500",
        ),
    ],
)
def test_tools_reach_nothing_outside_the_dataset(
    tools: DatasetTools, name: str, arguments: dict, message: str
) -> None:
    with pytest.raises(ToolError, match=message):
        tools.call(name, arguments)


def test_values_json_cannot_hold_reach_the_model_as_text() -> None:
    df = pl.DataFrame(
        {"id": [1, 1], "blob": [b"\xff", b"\x00"], "x": [float("nan")] * 2}
    )
    tools = DatasetTools(df)

    sample = json.loads(tools.call("sample_rows", {"n": 1}))
    check = json.loads(tools.call("test_rule", {"rule": "unique", "column": "id"}))
    profile = json.loads(tools.call("profile_column", {"column": "x"}))

    for row in (sample["rows"][0], check["examples"][0]):
        assert row["values"] == {"id": 1, "blob": "<binary, 1 bytes>", "x": "NaN"}
    assert profile["examples"] == ["NaN"]


def test_a_long_list_is_truncated() -> None:
    tools = DatasetTools(pl.DataFrame({"items": [list(range(5000))]}))

    (row,) = json.loads(tools.call("sample_rows", {"n": 1}))["rows"]

    assert len(row["values"]["items"]) == MAX_TEXT_LENGTH
