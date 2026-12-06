"""Tools the LLM can call to look at a dataset before proposing rules.

The model only chooses a tool by name and writes its arguments; the code that
runs is ours and never derives from its text. The arguments are LLM output like
any other, so each call is validated by Pydantic before anything runs: the
column must exist, the number of rows is limited, a rule to test must be a valid
rule of the catalog.

- ``profile_column``: a longer profile of one column (more frequent values and
  examples than the dataset profile in the prompt).
- ``sample_rows``: a few rows drawn at random, with a fixed seed.
- ``test_rule``: run one catalog rule and report how many rows violate it.

Every result is compact JSON, with long text truncated as in the LLM view.

The tool definitions follow the Ollama format. Their parameter schemas are
derived from the Pydantic models, then flattened: the ``ollama`` library keeps
only ``type``, ``items``, ``description`` and ``enum`` for each property and
silently drops the rest (``anyOf``, ``$ref``, ``const``, bounds). Limits the
schema cannot carry are stated in the descriptions; Pydantic still enforces
every one of them (see D27).
"""

import json
from collections.abc import Callable, Mapping
from typing import Any, get_args

import polars as pl
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    ValidationError,
    ValidationInfo,
    field_validator,
)

from dq_copilot.llm.propose import RULE_ADAPTER
from dq_copilot.llm.retry import describe_error
from dq_copilot.profiling.llm_view import MAX_TEXT_LENGTH, column_view, shorten
from dq_copilot.profiling.profile import profile_column
from dq_copilot.rules.engine import Example, row_index_name, run_rule
from dq_copilot.rules.models import COLUMNS_CONTEXT, Rule, check_column_in_context

PROFILE_COLUMN = "profile_column"
SAMPLE_ROWS = "sample_rows"
TEST_RULE = "test_rule"

DETAIL_TOP_K = 20
DETAIL_EXAMPLES = 10
DEFAULT_SAMPLE_ROWS = 5
MAX_SAMPLE_ROWS = 20
SAMPLE_SEED = 0
TEST_RULE_EXAMPLES = 3

# Keywords of a property schema that survive the ``ollama`` library.
KEPT_KEYWORDS = ("type", "items", "description", "enum")

ToolDefinition = dict[str, Any]


class ToolError(Exception):
    """A tool call that cannot run: unknown tool or invalid arguments.

    The message is written for the model, so it can correct the call.
    """


class ToolArgs(BaseModel):
    """Arguments of a tool call: unknown fields are an error, as for rules."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class ProfileColumnArgs(ToolArgs):
    """Arguments of ``profile_column``."""

    column: str = Field(min_length=1, description="Name of the column to profile.")

    @field_validator("column")
    @classmethod
    def check_column_exists(cls, column: str, info: ValidationInfo) -> str:
        return check_column_in_context(column, info)


class SampleRowsArgs(ToolArgs):
    """Arguments of ``sample_rows``."""

    n: StrictInt = Field(
        default=DEFAULT_SAMPLE_ROWS,
        ge=1,
        le=MAX_SAMPLE_ROWS,
        description=f"Number of rows, from 1 to {MAX_SAMPLE_ROWS}.",
    )


class RuleCheck(BaseModel):
    """What ``test_rule`` returns: the rule's result without the rule itself."""

    model_config = ConfigDict(frozen=True)

    outcome: str
    violating_rows: int | None = None
    examples: list[Example] = []
    message: str | None = None


class SampleRows(BaseModel):
    """What ``sample_rows`` returns."""

    model_config = ConfigDict(frozen=True)

    rows: list[Example]


def _short_example(example: Example) -> Example:
    values = {k: shorten(v, MAX_TEXT_LENGTH) for k, v in example.values.items()}
    return Example(row=example.row, values=values)


# --- Flat parameter schemas for Ollama ---------------------------------------


def _resolve(schema: Mapping[str, Any], defs: Mapping[str, Any]) -> Mapping[str, Any]:
    """Follow a ``$ref`` to the definition it points to."""
    ref = schema.get("$ref")
    if ref is None:
        return schema
    return {
        **defs[ref.split("/")[-1]],
        **{k: v for k, v in schema.items() if k != "$ref"},
    }


def flat_property(
    schema: Mapping[str, Any], defs: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """One property schema with only the keywords the ``ollama`` library keeps.

    ``anyOf`` becomes a list of types (``null`` left out: an argument can always
    be omitted), ``const`` becomes a one-value ``enum``, and a ``$ref`` is
    replaced by its definition. Other keywords are dropped.
    """
    defs = defs or {}
    schema = _resolve(schema, defs)
    flat: dict[str, Any] = {}
    options = schema.get("anyOf")
    if options is not None:
        types: list[str] = []
        for option in options:
            option_type = flat_property(option, defs).get("type")
            for name in option_type if isinstance(option_type, list) else [option_type]:
                if name not in (None, "null") and name not in types:
                    types.append(name)
        flat["type"] = types[0] if len(types) == 1 else types
    elif "type" in schema:
        flat["type"] = schema["type"]
    if "const" in schema:
        flat["enum"] = [schema["const"]]
    if "enum" in schema:
        flat["enum"] = list(schema["enum"])
    if "items" in schema:
        flat["items"] = flat_property(schema["items"], defs)
    if "description" in schema:
        flat["description"] = schema["description"]
    return {key: flat[key] for key in KEPT_KEYWORDS if key in flat}


def flat_parameters(model: type[BaseModel]) -> dict[str, Any]:
    """Flat parameter schema of a tool whose arguments are one Pydantic model."""
    schema = model.model_json_schema()
    defs = schema.get("$defs", {})
    return {
        "type": "object",
        "properties": {
            name: flat_property(prop, defs)
            for name, prop in schema["properties"].items()
        },
        "required": schema.get("required", []),
    }


def catalog_parameters() -> dict[str, Any]:
    """Flat parameter schema of ``test_rule``: every catalog field in one object.

    A nested rule object would not survive the flattening (it is a union of
    models), so the fields of all rule types are merged. Each description says
    which rule types use the field; Pydantic then validates the call as the
    rule its ``rule`` field names, so a field of another type is an error.
    """
    rule_models: tuple[type[BaseModel], ...] = get_args(get_args(Rule)[0])
    names: list[str] = []
    merged: dict[str, dict[str, Any]] = {}
    users: dict[str, dict[str, list[str]]] = {}  # field -> description -> rules
    for model in rule_models:
        schema = model.model_json_schema()
        defs = schema.get("$defs", {})
        rule_name = schema["properties"]["rule"]["const"]
        names.append(rule_name)
        for field, prop in schema["properties"].items():
            if field == "rule":
                continue
            flat = flat_property(prop, defs)
            description = flat.pop("description", "")
            users.setdefault(field, {}).setdefault(description, []).append(rule_name)
            current = merged.setdefault(field, {})
            _merge_types(current, flat)
    properties: dict[str, Any] = {
        "rule": {
            "type": "string",
            "enum": names,
            "description": "Type of rule to test; the other fields depend on it.",
        }
    }
    for field, flat in merged.items():
        parts = [
            f"{', '.join(rules)}: {description}"
            for description, rules in users[field].items()
        ]
        properties[field] = {**flat, "description": " ".join(parts)}
    return {"type": "object", "properties": properties, "required": ["rule"]}


def _merge_types(target: dict[str, Any], flat: Mapping[str, Any]) -> None:
    """Merge the type, enum and items of a field used by several rule types."""
    for key, value in flat.items():
        if key == "type":
            old = target.get("type")
            old_types = [] if old is None else old if isinstance(old, list) else [old]
            new_types = value if isinstance(value, list) else [value]
            types = old_types + [t for t in new_types if t not in old_types]
            target["type"] = types[0] if len(types) == 1 else types
        else:
            target.setdefault(key, value)


def _definition(
    name: str, description: str, parameters: dict[str, Any]
) -> ToolDefinition:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters,
        },
    }


def tool_definitions() -> list[ToolDefinition]:
    """The tools in the Ollama format, ready for the ``tools`` argument of chat."""
    return [
        _definition(
            PROFILE_COLUMN,
            "Detailed profile of one column: type, nulls, distinct values, range, "
            f"up to {DETAIL_TOP_K} most frequent values "
            f"and {DETAIL_EXAMPLES} examples.",
            flat_parameters(ProfileColumnArgs),
        ),
        _definition(
            SAMPLE_ROWS,
            "A few rows of the dataset drawn at random, each with its position "
            "(from 0) and its values.",
            flat_parameters(SampleRowsArgs),
        ),
        _definition(
            TEST_RULE,
            "Run one rule of the catalog on the dataset and return its outcome "
            "(passed, failed or error), the number of violating rows and up to "
            f"{TEST_RULE_EXAMPLES} violating rows. Write dates as YYYY-MM-DD and "
            "datetimes as YYYY-MM-DDTHH:MM:SS.",
            catalog_parameters(),
        ),
    ]


# --- Running the tools --------------------------------------------------------


class DatasetTools:
    """Run the tool calls of the model on one dataset.

    Only this DataFrame is reachable: the tools take no path and no code, only a
    column name, a row count or a catalog rule.
    """

    def __init__(self, df: pl.DataFrame) -> None:
        self._df = df
        self._context = {COLUMNS_CONTEXT: df.columns}
        self._handlers: dict[str, Callable[[str], str]] = {
            PROFILE_COLUMN: self._profile_column,
            SAMPLE_ROWS: self._sample_rows,
            TEST_RULE: self._test_rule,
        }

    def call(self, name: str, arguments: Mapping[str, Any]) -> str:
        """Validate the arguments, run the tool and return its result as JSON.

        Raises ``ToolError``, with a message for the model, if the tool does not
        exist or its arguments are invalid.
        """
        handler = self._handlers.get(name)
        if handler is None:
            known = ", ".join(self._handlers)
            raise ToolError(f"unknown tool {name!r}; the tools are {known}")
        try:
            # Through JSON, as for rules: the same strict checks apply.
            return handler(json.dumps(dict(arguments)))
        except ValidationError as error:
            raise ToolError(
                "; ".join(
                    describe_error(e, name) for e in error.errors(include_url=False)
                )
            ) from None

    def _profile_column(self, arguments: str) -> str:
        args = ProfileColumnArgs.model_validate_json(arguments, context=self._context)
        profile = profile_column(self._df[args.column], DETAIL_TOP_K, DETAIL_EXAMPLES)
        return column_view(profile).model_dump_json(exclude_none=True)

    def _sample_rows(self, arguments: str) -> str:
        args = SampleRowsArgs.model_validate_json(arguments, context=self._context)
        n = min(args.n, self._df.height)
        index = row_index_name(self._df)
        sample = self._df.with_row_index(index).sample(n, seed=SAMPLE_SEED)
        rows = []
        for row in sample.iter_rows(named=True):
            position = row.pop(index)
            rows.append(_short_example(Example(row=position, values=row)))
        return SampleRows(rows=rows).model_dump_json()

    def _test_rule(self, arguments: str) -> str:
        # Null fields are the ones the model left empty: drop them, so a field
        # of another rule type set to null is not an error.
        fields = {k: v for k, v in json.loads(arguments).items() if v is not None}
        rule = RULE_ADAPTER.validate_json(json.dumps(fields), context=self._context)
        result = run_rule(self._df, rule, TEST_RULE_EXAMPLES)
        check = RuleCheck(
            outcome=result.outcome,
            violating_rows=result.violating_rows,
            examples=[_short_example(e) for e in result.examples],
            message=result.message,
        )
        return check.model_dump_json(exclude_none=True)
