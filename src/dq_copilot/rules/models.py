"""Pydantic models for the rule catalog.

A rule file (written by hand or proposed by the LLM) is JSON like::

    {"rules": [{"rule": "not_null", "column": "CustomerID", "max_null_pct": 5}]}

The ``rule`` field selects the model (a discriminated union), so each rule type
validates only its own parameters. Unknown fields are rejected: a typo or an
invented parameter is an error, never silently ignored. Values are checked
strictly, because lax conversion would change their meaning without an error
(JSON ``true`` would become ``1``, the string ``"12"`` would become a 1970 date).

Rules proposed by the LLM are validated with the dataset's column names as
validation context (``{COLUMNS_CONTEXT: [...]}``), so an invented or misspelled
column is a validation error the model can correct. Without context (a
hand-written file) the column is not checked here; the engine reports it.
"""

from datetime import date, datetime
from pathlib import Path
from typing import Annotated, Literal, Self

import polars as pl
from pydantic import (
    AllowInfNan,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    Strict,
    StrictBool,
    StrictInt,
    StrictStr,
    ValidationInfo,
    WithJsonSchema,
    field_validator,
    model_validator,
)

from dq_copilot.logical_types import LogicalType

MAX_PATTERN_LENGTH = 500
COLUMNS_CONTEXT = "columns"

StrictFiniteFloat = Annotated[float, Strict(), AllowInfNan(False)]


def _parse_iso_temporal(value: object) -> object:
    """Turn an ISO date or datetime string into a date or datetime.

    Only ``YYYY-MM-DD`` and ``YYYY-MM-DDTHH:MM[:SS]`` are accepted; any other
    string is an error. Numbers are left to the numeric types.
    """
    if not isinstance(value, str):
        return value
    try:
        parsed = (
            date.fromisoformat(value)
            if len(value) == len("YYYY-MM-DD")
            else datetime.fromisoformat(value)
        )
    except ValueError:
        raise ValueError(
            "expected a number, an ISO date (YYYY-MM-DD) "
            "or an ISO datetime (YYYY-MM-DDTHH:MM:SS)"
        ) from None
    if isinstance(parsed, datetime) and parsed.tzinfo is not None:
        raise ValueError(
            "datetimes with a time zone are not supported; "
            "write YYYY-MM-DDTHH:MM:SS with no offset and no Z"
        )
    return parsed


# The default schema of a datetime is "format": "date-time" (RFC 3339), which
# Ollama turns into a grammar where a time zone is mandatory: the model could
# only write "...Z", which the validator above rejects. The schema states what
# is accepted instead: a datetime with no time zone (see D23).
NAIVE_DATETIME_SCHEMA = {
    "type": "string",
    "pattern": "^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}(:[0-9]{2})?$",
}

Bound = Annotated[
    StrictInt
    | StrictFiniteFloat
    | Annotated[datetime, Strict(), WithJsonSchema(NAIVE_DATETIME_SCHEMA)]
    | Annotated[date, Strict()],
    BeforeValidator(_parse_iso_temporal),
]

AllowedValue = StrictBool | StrictInt | StrictFiniteFloat | StrictStr


def anchor(pattern: str) -> str:
    """Anchor a pattern at both ends, so it must match the whole value."""
    return f"^(?:{pattern})$"


def _bound_kind(value: object) -> str:
    """Group bounds that can be compared with each other."""
    if isinstance(value, datetime):
        return "datetime"
    if isinstance(value, date):
        return "date"
    return "number"


def _check_min_max(rule: "RangeRule | RowCountRule") -> None:
    if rule.min is None and rule.max is None:
        raise ValueError("set at least one of min and max")
    if rule.min is not None and rule.max is not None:
        if _bound_kind(rule.min) != _bound_kind(rule.max):
            raise ValueError("min and max must both be numbers, dates or datetimes")
        if rule.min > rule.max:
            raise ValueError("min must not be greater than max")


def check_column_in_context(column: str, info: ValidationInfo) -> str:
    """Reject a column missing from the dataset, if the context lists its columns.

    Shared by the rules and the arguments of the LLM tools, so an invented column
    gets the same message the model can act on.
    """
    columns = (info.context or {}).get(COLUMNS_CONTEXT)
    if columns is not None and column not in columns:
        names = ", ".join(repr(name) for name in columns)
        raise ValueError(
            f"column {column!r} is not in the dataset; its columns are {names}"
        )
    return column


class BaseRule(BaseModel):
    """Settings shared by every rule.

    ``rule`` is declared here so that it is the first field of every rule type;
    each subclass narrows it to its own literal. The order matters: Ollama turns
    the JSON schema into a grammar that fixes the order of the properties, and
    the model writes ``rule`` first (see D22).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    rule: str


class ColumnRule(BaseRule):
    """A rule that checks one column."""

    column: str = Field(min_length=1, description="Name of the column to check.")

    @field_validator("column")
    @classmethod
    def check_column_exists(cls, column: str, info: ValidationInfo) -> str:
        return check_column_in_context(column, info)


class NotNullRule(ColumnRule):
    """The column has no nulls, or at most ``max_null_pct`` percent of them."""

    rule: Literal["not_null"]
    max_null_pct: StrictFiniteFloat = Field(
        default=0.0, ge=0, le=100, description="Highest accepted null percentage."
    )


class UniqueRule(ColumnRule):
    """No non-null value appears more than once."""

    rule: Literal["unique"]


class RangeRule(ColumnRule):
    """Every non-null value is between ``min`` and ``max``, both included."""

    rule: Literal["range"]
    min: Bound | None = Field(default=None, description="Lowest accepted value.")
    max: Bound | None = Field(default=None, description="Highest accepted value.")

    @model_validator(mode="after")
    def check_bounds(self) -> Self:
        _check_min_max(self)
        return self


class AllowedValuesRule(ColumnRule):
    """Every non-null value is one of ``values``."""

    rule: Literal["allowed_values"]
    values: list[AllowedValue] = Field(min_length=1, description="The accepted values.")


class RegexRule(ColumnRule):
    """Every non-null value matches ``pattern`` as a whole.

    The pattern uses the syntax of the Polars regex engine (Rust ``regex``): no
    look-around and no backreferences, but matching always runs in linear time,
    so no pattern can hang the program (ReDoS).
    """

    rule: Literal["regex"]
    pattern: str = Field(
        min_length=1,
        max_length=MAX_PATTERN_LENGTH,
        description="Regular expression the whole value must match.",
    )

    @property
    def full_pattern(self) -> str:
        """The pattern anchored at both ends, as the engine runs it."""
        return anchor(self.pattern)

    @field_validator("pattern")
    @classmethod
    def check_compiles(cls, pattern: str) -> str:
        # Compile with the same engine that will run the rule. The pattern must
        # also compile alone: "a)|(?:b" is valid only once anchored, where it
        # closes the group of the anchor and escapes it.
        try:
            for candidate in (pattern, anchor(pattern)):
                pl.Series([""], dtype=pl.String).str.contains(candidate)
        except pl.exceptions.ComputeError as error:
            raise ValueError(f"invalid regex for the Polars engine: {error}") from None
        return pattern


class TypeRule(ColumnRule):
    """The column holds values of the expected logical type."""

    rule: Literal["type"]
    expected: LogicalType = Field(description="Expected logical type.")


class RowCountRule(BaseRule):
    """The dataset has between ``min`` and ``max`` rows, both included."""

    rule: Literal["row_count"]
    min: StrictInt | None = Field(default=None, ge=0, description="Fewest rows.")
    max: StrictInt | None = Field(default=None, ge=0, description="Most rows.")

    @model_validator(mode="after")
    def check_bounds(self) -> Self:
        _check_min_max(self)
        return self


Rule = Annotated[
    NotNullRule
    | UniqueRule
    | RangeRule
    | AllowedValuesRule
    | RegexRule
    | TypeRule
    | RowCountRule,
    Field(discriminator="rule"),
]


class RuleSet(BaseModel):
    """A list of rules for one dataset."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rules: list[Rule]


def load_rules(path: Path) -> RuleSet:
    """Read and validate a JSON rule file."""
    return RuleSet.model_validate_json(path.read_text("utf-8-sig"))
